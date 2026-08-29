"""Ring collective correctness: N real processes, real sockets, exact sums.

Every test spawns actual OS processes that talk TCP; nothing is simulated.
"""

import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np


def _worker_allreduce(rank, world, n, port, q, naive=False):
    from gradmesh.ring import Ring
    ring = Ring(rank, world, base_port=port)
    rng = np.random.default_rng(rank)
    buf = rng.standard_normal(n).astype(np.float32)
    contribution = buf.copy()
    stats = ring.all_reduce_naive(buf) if naive else ring.all_reduce(buf)
    ring.close()
    q.put((rank, contribution, buf, stats["bytes_sent"]))


def run_world(world, n, port, naive=False):
    q = mp.Queue()
    procs = [mp.Process(target=_worker_allreduce, args=(r, world, n, port, q, naive))
             for r in range(world)]
    for p in procs:
        p.start()
    results = [q.get() for _ in range(world)]
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0, "a worker crashed"
    contributions = {r: c for r, c, _, _ in results}
    expected = sum(contributions[r] for r in range(world))
    return results, expected


def test_allreduce_exact():
    for world in [2, 3, 4, 5]:
        for n in [10, 1000, 100_003]:  # including a size not divisible by world
            port = 21000 + world * 200 + (n % 97) * 2
            results, expected = run_world(world, n, port)
            for rank, _, out, _ in results:
                # atol matters: ring reduction adds in a different ORDER than the
                # reference sum, and float32 non-associativity leaves ~1e-7
                # absolute noise on near-zero elements. Same reason PyTorch
                # DDP does not promise bitwise-equal gradients across world
                # sizes.
                np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5,
                                           err_msg=f"world={world} n={n} rank={rank}")
        print(f"  ok  all-reduce exact at world={world} (n=10, 1K, 100K+3)")


def test_bandwidth_optimality():
    world, n = 4, 1_000_000
    results, _ = run_world(world, n, 23000)
    ring_bytes = results[0][3]
    optimal = 2 * n * 4 * (world - 1) / world  # 2 D (N-1)/N in bytes
    assert abs(ring_bytes - optimal) / optimal < 0.01, (ring_bytes, optimal)

    results_naive, expected = run_world(world, n, 23500, naive=True)
    for rank, _, out, _ in results_naive:
        np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)
    naive_bytes = results_naive[0][3]
    print(f"  ok  bytes per worker: ring {ring_bytes / 1e6:.1f}MB (bandwidth-"
          f"optimal bound) vs naive {naive_bytes / 1e6:.1f}MB "
          f"({naive_bytes / ring_bytes:.2f}x more traffic)")


if __name__ == "__main__":
    mp.set_start_method("spawn")
    test_allreduce_exact()
    test_bandwidth_optimality()
    print("all ring tests passed")
