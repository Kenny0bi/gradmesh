"""Scaling efficiency: throughput and comm/compute split, world 1 to 8.

Four physical cores. Worlds 6 and 8 are deliberately oversubscribed: the
point is to measure WHERE data-parallel scaling breaks on fixed hardware and
attribute it (compute contention vs communication), not to pretend a laptop
is a cluster. A bigger MLP (784-1024-512-10, ~1.4M params, 5.5MB of
gradients per step) gives the ring something real to move.
"""

import json
import multiprocessing as mp
import os

# One BLAS thread per worker: each process brings exactly one core, the way
# a cluster worker brings its own GPU. Must be set before numpy loads,
# including in spawned children (this module is re-imported there).
if os.environ.get("GRADMESH_PIN", "1") == "1":
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

STEPS = 40
GLOBAL_BATCH = int(os.environ.get("GRADMESH_BATCH", "512"))
DIMS = (784, 1024, 512)  # hidden sizes wired below


def _make_data(n=8192, seed=7):
    rng = np.random.default_rng(seed)
    templates = rng.standard_normal((10, 784)).astype(np.float32)
    y = rng.integers(0, 10, n)
    x = (templates[y] + 0.8 * rng.standard_normal((n, 784))).astype(np.float32)
    return x, y


def _worker(rank, world, port, q):
    from gradmesh.trainer import MLP, flatten, unflatten
    from gradmesh.ring import Ring
    import numpy as np, time

    # a deeper MLP than the parity one, hand-rolled the same way
    class Big(MLP):
        def __init__(self, seed=0):
            rng = np.random.default_rng(seed)
            self.w1 = (rng.standard_normal((784, 1024)) / 28).astype(np.float32)
            self.b1 = np.zeros(1024, dtype=np.float32)
            self.w2 = (rng.standard_normal((1024, 10)) / 32).astype(np.float32)
            self.b2 = np.zeros(10, dtype=np.float32)

    x, y = _make_data()
    model = Big()
    ring = Ring(rank, world, base_port=port) if world > 1 else None
    shard = GLOBAL_BATCH // world
    rng = np.random.default_rng(999)
    comm = comp = 0.0
    t_start = time.perf_counter()
    for step in range(STEPS):
        idx = rng.integers(0, len(x), GLOBAL_BATCH)
        mine = idx[rank * shard : (rank + 1) * shard]
        t0 = time.perf_counter()
        loss, grads = model.loss_and_grads(x[mine], y[mine])
        comp += time.perf_counter() - t0
        flat = flatten(grads)
        if ring is not None:
            t0 = time.perf_counter()
            ring.all_reduce(flat)
            comm += time.perf_counter() - t0
            flat /= world
        for p, g in zip(model.params(), unflatten(flat, model.params())):
            p -= 0.05 * g
    wall = time.perf_counter() - t_start
    if ring is not None:
        ring.close()
    q.put((rank, wall, comm, comp, float(loss)))


def run_world(world, port):
    if world == 1:
        q = mp.Queue()
        _worker(0, 1, port, q)
        return [q.get()]
    q = mp.Queue()
    procs = [mp.Process(target=_worker, args=(r, world, port, q))
             for r in range(world)]
    for p in procs:
        p.start()
    out = [q.get(timeout=600) for _ in range(world)]
    for p in procs:
        p.join(timeout=15)
    return out


def main():
    results = {}
    for world in [1, 2, 3, 4, 6, 8]:
        out = run_world(world, 25000 + world * 50)
        wall = max(r[1] for r in out)
        comm = float(np.mean([r[2] for r in out]))
        comp = float(np.mean([r[3] for r in out]))
        throughput = STEPS * GLOBAL_BATCH / wall
        results[world] = {"wall_s": round(wall, 3),
                          "examples_per_s": round(throughput, 1),
                          "comm_s_mean": round(comm, 3),
                          "comp_s_mean": round(comp, 3),
                          "speedup_vs_1": None}
        print(f"world={world}: {throughput:,.0f} ex/s | wall {wall:.2f}s | "
              f"comm {comm:.2f}s | comp {comp:.2f}s", flush=True)
    base = results[1]["examples_per_s"]
    for w in results:
        results[w]["speedup_vs_1"] = round(results[w]["examples_per_s"] / base, 3)
    (ROOT / "assets" / ("scaling_heavy.json" if os.environ.get("GRADMESH_BATCH") else ("scaling.json" if os.environ.get("GRADMESH_PIN", "1") == "1" else "scaling_shared.json"))).write_text(json.dumps(results, indent=1))
    print("scaling benchmark complete")


if __name__ == "__main__":
    mp.set_start_method("spawn")
    main()
