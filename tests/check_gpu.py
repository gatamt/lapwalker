"""Checks the engine on the GPU against the same source compiled for the CPU in float.

    python tests/check_gpu.py build/<task> [--worlds 512] [--ticks 100] [--seed 0]

Both start from the same random states as in check_physics.py, with the same joint torques held, and run
tick by tick. The GPU and the CPU round float arithmetic a little differently (fused multiply-adds, math
functions), so the two drift apart slowly. A world where a contact starts or ends one tick apart on the
two drifts faster. The test prints after 1, 10 and all ticks the median and the largest difference of
the state over the worlds, and in how many worlds the number of contacts differs.

It passes when every world agrees to 1e-4 after one tick and the median stays below 1e-3 to the end.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_physics import random_states  # noqa: E402
from engine import Build, CpuEngine, MetalEngine  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the GPU engine against the CPU float build.")
    parser.add_argument("build", help="a build folder made by tools/build.py")
    parser.add_argument("--worlds", type=int, default=512)
    parser.add_argument("--ticks", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    build = Build(args.build)
    m = build.model()
    states = random_states(m, build, args.worlds, np.random.default_rng(args.seed))
    params = build.params(m, args.worlds).astype(np.float32)
    gpu, cpu = MetalEngine(build, params), CpuEngine(build, params, double=False)
    for eng in (gpu, cpu):
        for name, column in (("QPOS", 0), ("QVEL", 1), ("QFRC", 2)):
            eng.state(name)[:] = np.array([s[column] for s in states])
        eng.state("QACC_WS")[:] = 0
    report = sorted({1, min(10, args.ticks), args.ticks})
    first = median = None
    print(f"{args.worlds} worlds from random states, GPU against CPU float; difference of qpos and qvel "
          "relative to 1 + the largest value:")
    for tick in range(1, args.ticks + 1):
        gpu.run(1)
        cpu.run(1)
        if tick not in report:
            continue
        a = np.c_[gpu.state("QPOS"), gpu.state("QVEL")].astype(np.float64)
        b = np.c_[cpu.state("QPOS"), cpu.state("QVEL")].astype(np.float64)
        err = np.abs(a - b).max(axis=1) / (1 + np.abs(b).max(axis=1))
        err[~np.isfinite(err)] = np.inf
        contacts = int((gpu.count("NCON") != cpu.count("NCON")).sum())
        print(f"  after {tick:4d} ticks: median {np.median(err):.1e}, 90 % {np.quantile(err, 0.9):.1e}, "
              f"largest {err.max():.1e}; another number of contacts in {contacts} worlds")
        first = err.max() if first is None else first
        median = np.median(err)
    gpu.close()
    ok = first < 1e-4 and median < 1e-3
    print("PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
