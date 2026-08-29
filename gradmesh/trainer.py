"""Data-parallel training on the ring: N processes, one model, summed grads.

The model is a two-layer MLP with hand-written gradients (NumPy only), so the
whole distributed stack in this repo is inspectable top to bottom. Every
worker computes gradients on its shard of the global batch, the ring averages
them, everyone applies the identical update. With the same global batches,
world=N must reproduce world=1 exactly (up to float32 reduction order), and
the parity test holds it to that.
"""

import time

import numpy as np

from .ring import Ring


class MLP:
    """784-256-10 classifier, manual forward/backward, deterministic init."""

    def __init__(self, seed=0, dims=(784, 256, 10)):
        rng = np.random.default_rng(seed)
        d0, d1, d2 = dims
        self.w1 = (rng.standard_normal((d0, d1)) / np.sqrt(d0)).astype(np.float32)
        self.b1 = np.zeros(d1, dtype=np.float32)
        self.w2 = (rng.standard_normal((d1, d2)) / np.sqrt(d1)).astype(np.float32)
        self.b2 = np.zeros(d2, dtype=np.float32)

    def params(self):
        return [self.w1, self.b1, self.w2, self.b2]

    def loss_and_grads(self, x, y):
        z1 = x @ self.w1 + self.b1
        h = np.maximum(z1, 0.0)
        logits = h @ self.w2 + self.b2
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        p = e / e.sum(axis=1, keepdims=True)
        n = len(x)
        loss = -np.log(p[np.arange(n), y] + 1e-12).mean()

        dlogits = p
        dlogits[np.arange(n), y] -= 1.0
        dlogits /= n
        dw2 = h.T @ dlogits
        db2 = dlogits.sum(axis=0)
        dh = dlogits @ self.w2.T
        dz1 = dh * (z1 > 0)
        dw1 = x.T @ dz1
        db1 = dz1.sum(axis=0)
        return loss, [dw1, db1, dw2, db2]


def flatten(arrs):
    return np.concatenate([a.reshape(-1) for a in arrs])


def unflatten(flat, like):
    out, i = [], 0
    for a in like:
        out.append(flat[i : i + a.size].reshape(a.shape))
        i += a.size
    return out


def train(rank, world, data, steps, global_batch=256, lr=0.1, base_port=21000,
          seed=0, log=None):
    """One worker's training loop. data = (x, y) full arrays; every worker
    holds the full set and shards each batch by index, so the GLOBAL batch
    sequence is identical at every world size: that is what makes exact
    parity testable."""
    x, y = data
    model = MLP(seed=seed)
    ring = Ring(rank, world, base_port=base_port) if world > 1 else None
    shard = global_batch // world
    rng = np.random.default_rng(12345)  # same batch stream at every world size

    losses, comm_s, comp_s = [], 0.0, 0.0
    t_start = time.perf_counter()
    for step in range(steps):
        idx = rng.integers(0, len(x), global_batch)  # global batch, all ranks agree
        mine = idx[rank * shard : (rank + 1) * shard]

        t0 = time.perf_counter()
        loss, grads = model.loss_and_grads(x[mine], y[mine])
        comp_s += time.perf_counter() - t0

        flat = flatten(grads)
        if ring is not None:
            t0 = time.perf_counter()
            ring.all_reduce(flat)
            comm_s += time.perf_counter() - t0
            flat /= world
        for p, g in zip(model.params(), unflatten(flat, model.params())):
            p -= lr * g
        losses.append(float(loss))
        if log and step % 50 == 0:
            log.write(f"rank {rank} step {step} loss {loss:.4f}\n")
            log.flush()

    wall = time.perf_counter() - t_start
    if ring is not None:
        ring.close()
    return {
        "params": [p.copy() for p in model.params()],
        "losses": losses, "wall_s": wall,
        "comm_s": comm_s, "comp_s": comp_s,
        "examples_per_s": steps * shard / wall,
    }
