"""Measures how fast the engine and the trainer run on this Mac, next to MuJoCo on the same Mac's CPU.

    python tools/benchmark.py build/<task> [--worlds 1024,4096,16384,65536] [--ticks 200] [--robots 4096]

Three measurements, one after the other. Nothing else should use the GPU while they run.

1. The engine alone on the GPU: physics ticks per second for each world count in --worlds, from the GPU's own
   start and end time of the kernel. One tick advances one world by one timestep.
2. MuJoCo on every CPU core: the same model, start states and joint torques, stepped by mujoco.rollout with
   one thread per core, timed by the wall clock. MuJoCo computes in double precision, the GPU in float.
3. The whole training: samples (robot steps) per second of mjm_train, simulation and learning together, as
   the trainer prints them. The median over the iterations after the first two.

The start states are those of tests/check_physics.py: robots just touching the floor in random poses with
random joint torques held, so every world has contacts to solve from the first tick on.
"""

from __future__ import annotations

import argparse
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
from mujoco import rollout

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from check_physics import random_states  # noqa: E402
from engine import Build, MetalEngine  # noqa: E402


def machine() -> str:
    def run(*command: str) -> str:
        return subprocess.run(command, capture_output=True, text=True).stdout.strip()

    sysctl = lambda name: run("sysctl", "-n", name)  # noqa: E731
    gpu = re.search(r"Total Number of Cores: (\d+)", run("system_profiler", "SPDisplaysDataType"))
    return (f"{sysctl('machdep.cpu.brand_string')}, {sysctl('hw.perflevel0.physicalcpu')} performance and "
            f"{sysctl('hw.perflevel1.physicalcpu')} efficiency CPU cores, {gpu.group(1) if gpu else 'unknown'}-core GPU, "
            f"{int(sysctl('hw.memsize')) / 2 ** 30:.0f} GB memory, macOS {run('sw_vers', '-productVersion')}")


def tiled(states: list, count: int) -> list:
    """`count` states from a smaller set, repeated: the same work for every world count."""
    return [states[k % len(states)] for k in range(count)]


def gpu_rate(build: Build, m, states: list, ticks: int) -> float:
    params = build.params(m, len(states)).astype(np.float32)
    engine = MetalEngine(build, params)

    def load():
        for name, column in (("QPOS", 0), ("QVEL", 1), ("QFRC", 2)):
            engine.state(name)[:] = np.array([s[column] for s in states])
        engine.state("QACC_WS")[:] = 0

    load()
    engine.run(5)  # the first run builds the pipeline and fills the caches
    load()
    seconds = engine.run(ticks)
    engine.close()
    return len(states) * ticks / seconds


def mujoco_rate(m, states: list, ticks: int, threads: int) -> float:
    spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
    size = mujoco.mj_stateSize(m, spec)
    d = mujoco.MjData(m)
    initial = np.empty((len(states), size))
    for k, (qpos, qvel, _) in enumerate(states):
        d.qpos[:], d.qvel[:] = qpos, qvel
        mujoco.mj_getState(m, d, initial[k], spec)
    torques = np.array([s[2] for s in states])[:, None, :]  # held: one control row for every step
    datas = [mujoco.MjData(m) for _ in range(threads)]
    # rollout returns every step's state: the ticks go in chunks so that buffer stays near 200 MB
    chunk = max(1, min(ticks, int(2e8 / (len(states) * size * 8))))
    out = np.empty((len(states), chunk, size))
    options = dict(control_spec=mujoco.mjtState.mjSTATE_QFRC_APPLIED, persistent_pool=True)
    rollout.rollout(m, datas, initial, torques, nstep=chunk, state=out, **options)  # starts the thread pool
    start = time.perf_counter()
    state, done = initial, 0
    while done < ticks:
        rollout.rollout(m, datas, state, torques, nstep=chunk, state=out, **options)
        state = out[:, -1].copy()
        done += chunk
    seconds = time.perf_counter() - start
    rollout.shutdown_persistent_pool()
    return len(states) * done / seconds


def training_rate(build: Build, robots: int, iterations: int) -> tuple[float, float]:
    """Samples per second and seconds per iteration of a short training without any output files."""
    command = [str(build.path / "mjm_train"), "--data", str(build.path), "--robots", str(robots), "--iterations", str(iterations)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"mjm_train failed:\n{result.stdout}\n{result.stderr}")
    rates = [float(x) for x in re.findall(r"([0-9.]+) samples/s", result.stdout)]
    if len(rates) < 3:
        raise SystemExit(f"mjm_train printed {len(rates)} iterations, need at least 3:\n{result.stdout}")
    rate = statistics.median(rates[2:])
    return rate, robots * build.task_layout["training"]["steps"] / rate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("build", help="a build folder made by tools/build.py")
    parser.add_argument("--worlds", default="1024,4096,16384,65536", help="world counts for the physics measurements")
    parser.add_argument("--ticks", type=int, default=200, help="physics ticks per measurement")
    parser.add_argument("--threads", type=int, default=os.cpu_count(), help="MuJoCo's threads (default: every core)")
    parser.add_argument("--robots", default="4096", help="robot counts for the training measurement")
    parser.add_argument("--iterations", type=int, default=12, help="iterations per training measurement")
    parser.add_argument("--skip-training", action="store_true")
    args = parser.parse_args()
    build = Build(args.build)
    m = build.model()
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION  # the engine has no actuators: joint torques only
    print(f"machine: {machine()}")
    print(f"task {build.task_layout['name']}: {m.nbody - 1} bodies, {m.nv - 6} hinges, timestep {m.opt.timestep * 1000:g} ms\n")

    base = random_states(m, build, 1024, np.random.default_rng(0))
    print(f"physics ticks per second (MuJoCo {mujoco.__version__} with {args.threads} threads)")
    print(f"{'worlds':>8} {'GPU engine':>14} {'MuJoCo CPU':>14} {'GPU / CPU':>10}")
    for worlds in (int(w) for w in args.worlds.split(",")):
        states = tiled(base, worlds)
        gpu = gpu_rate(build, m, states, args.ticks)
        cpu = mujoco_rate(m, states, args.ticks, args.threads)
        print(f"{worlds:>8} {gpu:>14,.0f} {cpu:>14,.0f} {gpu / cpu:>9.1f}x", flush=True)

    if not args.skip_training:
        print("\ntraining: simulation and learning together")
        steps = build.task_layout["training"]["steps"]
        for robots in (int(r) for r in args.robots.split(",")):
            rate, seconds = training_rate(build, robots, args.iterations)
            print(f"  {robots} robots: {rate:,.0f} samples per second, {seconds:.2f} s per iteration of {robots} x {steps} steps, "
                  f"{rate * build.task_layout['policy_ticks']:,.0f} physics ticks per second", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
