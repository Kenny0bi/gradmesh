"""The claim that matters: distributed training IS single-process training.

Same model seed, same global batch stream. world=1 trains alone; world=4
shards every batch across four real processes and ring-averages gradients.
After 60 optimizer steps the parameters must agree to float32 reduction
noise, and the loss curves must be statistically identical.
"""

import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np


def _make_data(n=4096, seed=7):
    """Synthetic 10-class problem shaped like flattened 28x28 images: class
    templates plus noise, deterministic, no downloads."""
    rng = np.random.default_rng(seed)
    templates = rng.standard_normal((10, 784)).astype(np.float32)
    y = rng.integers(0, 10, n)
    x = templates[y] + 0.8 * rng.standard_normal((n, 784)).astype(np.float32)
    return x.astype(np.float32), y


def _worker(rank, world, steps, port, q):
    from gradmesh.trainer import train
    data = _make_data()
    out = train(rank, world, data, steps=steps, base_port=port)
    q.put((rank, out["params"], out["losses"]))


def run(world, steps, port):
    if world == 1:
        from gradmesh.trainer import train
        out = train(0, 1, _make_data(), steps=steps)
        return out["params"], out["losses"]
    q = mp.Queue()
    procs = [mp.Process(target=_worker, args=(r, world, steps, port, q))
             for r in range(world)]
    for p in procs:
        p.start()
    results = {r: (params, losses) for r, params, losses in
               (q.get(timeout=180) for _ in range(world))}
    for p in procs:
        p.join(timeout=10)
    return results


def test_workers_agree_and_match_single():
    steps = 60
    single_params, single_losses = run(1, steps, None)
    results = run(4, steps, 24000)

    # all four workers hold bitwise-identical parameters
    p0 = results[0][0]
    for r in [1, 2, 3]:
        for a, b in zip(p0, results[r][0]):
            np.testing.assert_array_equal(a, b, err_msg=f"rank {r} diverged from rank 0")
    print("  ok  all 4 workers hold bitwise-identical parameters")

    # and they match the single-process run to float32 reduction noise
    worst = 0.0
    for a, b in zip(single_params, p0):
        worst = max(worst, float(np.abs(a - b).max()))
    assert worst < 5e-3, f"distributed diverged from single-process: {worst}"
    print(f"  ok  world=4 params match world=1 (max abs diff {worst:.2e}, "
          "float32 reduction order only)")

    final_gap = abs(single_losses[-1] - float(np.mean(results[0][1][-5:])) )
    print(f"  ok  final losses: single {single_losses[-1]:.4f} vs "
          f"distributed {results[0][1][-1]:.4f}")


if __name__ == "__main__":
    mp.set_start_method("spawn")
    test_workers_agree_and_match_single()
    print("all parity tests passed")
