"""Ring all-reduce over raw TCP sockets. No torch.distributed, no MPI.

The algorithm every distributed trainer sits on, built from first
principles: N workers in a ring, each holding a gradient buffer of size D.

Phase 1, reduce-scatter: the buffer is cut into N chunks; for N-1 steps,
each worker sends one chunk clockwise and adds the chunk arriving from
counter-clockwise into its own buffer. After N-1 steps, every worker owns
one chunk that holds the FULL sum across workers.

Phase 2, all-gather: for N-1 more steps, the completed chunks travel the
ring until everyone has every summed chunk.

Total bytes moved per worker: 2 * D * (N-1)/N, the bandwidth-optimal bound,
which is exactly why this algorithm won.
"""

import socket
import struct
import threading
import time

import numpy as np

BASE_PORT = 29500


def _send_msg(sock, payload: bytes):
    sock.sendall(struct.pack("<Q", len(payload)) + payload)


def _exchange(out_sock, in_sock, payload: bytes) -> bytes:
    """Send and receive CONCURRENTLY. With blocking sockets, every worker
    calling sendall at once deadlocks as soon as messages outgrow the kernel
    socket buffers (all senders full, no one receiving). A sender thread
    guarantees the ring always drains. This bug cost an afternoon; the test
    that caught it is test_ring.py with n=100_003."""
    sender = threading.Thread(target=_send_msg, args=(out_sock, payload))
    sender.start()
    data = _recv_msg(in_sock)
    sender.join()
    return data


def _recv_msg(sock) -> bytes:
    header = _recv_exact(sock, 8)
    (n,) = struct.unpack("<Q", header)
    return _recv_exact(sock, n)


def _recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        part = sock.recv(min(1 << 20, n - len(buf)))
        if not part:
            raise ConnectionError("peer closed mid-message")
        buf.extend(part)
    return bytes(buf)


class Ring:
    """One worker's view of the ring: a listening socket for the counter-
    clockwise neighbor and an outgoing connection to the clockwise one."""

    def __init__(self, rank, world, base_port=BASE_PORT, host="127.0.0.1"):
        self.rank = rank
        self.world = world
        # accept from rank-1, connect to rank+1 (mod world)
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind((host, base_port + rank))
        self.server.listen(1)

        next_port = base_port + (rank + 1) % world
        self.out = None
        for attempt in range(400):  # the neighbor may not be up yet
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            try:
                sock.connect((host, next_port))
            except ConnectionRefusedError:
                sock.close()
                time.sleep(0.05)
                continue
            # Guard against TCP self-connection: connecting to a not-yet-bound
            # port in the OS's ephemeral range can make the kernel pick THAT
            # port as the source, and simultaneous-connect semantics happily
            # connect the socket to itself. The ring then never forms and
            # everyone hangs in accept(). Detect it and retry.
            if sock.getsockname() == sock.getpeername():
                sock.close()
                time.sleep(0.05)
                continue
            self.out = sock
            break
        if self.out is None:
            raise ConnectionError(f"rank {rank} could not reach {next_port}")
        self.inn, _ = self.server.accept()
        self.inn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def close(self):
        for s in (self.out, self.inn, self.server):
            try:
                s.close()
            except OSError:
                pass

    # ------------------------------------------------------------ collectives

    def all_reduce(self, buf: np.ndarray) -> dict:
        """In-place ring all-reduce (sum). Returns transfer stats."""
        flat = buf.reshape(-1)
        n, w = len(flat), self.world
        bounds = [(i * n) // w for i in range(w + 1)]
        chunks = [(bounds[i], bounds[i + 1]) for i in range(w)]
        sent_bytes = 0
        t0 = time.perf_counter()

        # reduce-scatter: after step s, chunk (rank - s) holds partial sums
        for step in range(w - 1):
            send_idx = (self.rank - step) % w
            recv_idx = (self.rank - step - 1) % w
            a, b = chunks[send_idx]
            payload = flat[a:b].tobytes()
            incoming = _exchange(self.out, self.inn, payload)
            sent_bytes += len(payload)
            ra, rb = chunks[recv_idx]
            flat[ra:rb] += np.frombuffer(incoming, dtype=flat.dtype)

        # all-gather: circulate the completed chunks
        for step in range(w - 1):
            send_idx = (self.rank + 1 - step) % w
            recv_idx = (self.rank - step) % w
            a, b = chunks[send_idx]
            payload = flat[a:b].tobytes()
            incoming = _exchange(self.out, self.inn, payload)
            sent_bytes += len(payload)
            ra, rb = chunks[recv_idx]
            flat[ra:rb] = np.frombuffer(incoming, dtype=flat.dtype)

        return {"bytes_sent": sent_bytes, "seconds": time.perf_counter() - t0}

    def all_reduce_naive(self, buf: np.ndarray) -> dict:
        """The strawman: everyone circulates their FULL buffer around the ring
        (N-1 hops of D bytes each way of accumulation). Bandwidth-suboptimal
        by a factor approaching N/2; measured here so the ring's win is a
        number, not a claim."""
        flat = buf.reshape(-1)
        acc = flat.copy()
        outgoing = flat.copy()
        sent_bytes = 0
        t0 = time.perf_counter()
        for _ in range(self.world - 1):
            payload = outgoing.tobytes()
            incoming = _exchange(self.out, self.inn, payload)
            sent_bytes += len(payload)
            outgoing = np.frombuffer(incoming, dtype=flat.dtype).copy()
            acc += outgoing
        flat[:] = acc
        return {"bytes_sent": sent_bytes, "seconds": time.perf_counter() - t0}

    def broadcast(self, buf: np.ndarray, root=0):
        """Ring broadcast: root pushes, everyone else receives and forwards."""
        flat = buf.reshape(-1)
        if self.rank == root:
            _send_msg(self.out, flat.tobytes())
        else:
            data = np.frombuffer(_recv_msg(self.inn), dtype=flat.dtype)
            flat[:] = data
            # forward unless the next hop is the root (who already has it)
            if (self.rank + 1) % self.world != root:
                _send_msg(self.out, flat.tobytes())
