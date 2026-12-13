"""Build everything a training needs from a task description.

    python tools/build.py examples/walk/walk.json [--out build/walk]

Steps: check and compile the model, compile the task, draw the randomized worlds, write the start states, export
the robot for the app, then compile the Metal kernels, the trainer and the test libraries. The build folder
(build/<task name> unless --out says otherwise) then holds:

    mjm_model.h, mjt_task_model.h       the generated headers the C sources are compiled against
    layout.json, task_layout.json       the same offsets and names, for the Python tools and tests
    task.json                           the task with its base files merged in (the trainer reads it)
    mf.bin, mi.bin                      the model's shared tables
    worlds.bin, robots.bin              each world's own numbers, and each world's randomized values
    world_nominal.bin, robot_nominal.bin    the unchanged model (evaluation and self-test)
    bank.bin                            start states, one qpos per row
    viewer/                             the robot's geometry for the app
    mjm_train.metallib, mjm_train       the kernels and the trainer
    mjm_engine.metallib, lib*.dylib     the physics kernel and the CPU builds, for the tests
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from compile_model import compile_model, load_model, model_notes, model_problems, world_params, write  # noqa: E402
from compile_task import RANDOMIZE, TaskError, compile_task, load_task  # noqa: E402
from export_viewer import export  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
METAL_STD = "metal3.1"


def run(cmd: list[str]) -> None:
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        sys.stderr.write(result.stdout + result.stderr)
        raise SystemExit(f"build: this command failed:\n  {' '.join(cmd)}")


def draw_worlds(m, compiled: dict, randomize: dict, count: int, seed: int, nominal: bool):
    """count worlds with their randomized values drawn uniformly; MuJoCo derives what depends on them (mj_setConst)."""
    rng = np.random.default_rng(seed)
    names = [k for k in randomize if k != "worlds"]
    values = np.array([[RANDOMIZE[k][1] if nominal else rng.uniform(*randomize[k]) for k in names] for _ in range(count)])
    values = values.reshape(count, len(names))
    data = mujoco.MjData(m)
    mass, inertia, friction = m.body_mass.copy(), m.body_inertia.copy(), m.geom_friction.copy()
    params = np.zeros((count, compiled["layout"]["sizes"]["NP"]))
    for k in range(count):
        v = dict(zip(names, values[k]))
        m.body_mass[:] = mass * v.get("mass_scale", 1.0)
        m.body_inertia[:] = inertia * v.get("mass_scale", 1.0)
        m.geom_friction[:] = friction
        m.geom_friction[:, 0] = friction[:, 0] * v.get("friction_scale", 1.0)
        mujoco.mj_setConst(m, data)
        params[k] = world_params(compiled, m)
    m.body_mass[:], m.body_inertia[:], m.geom_friction[:] = mass, inertia, friction
    mujoco.mj_setConst(m, data)
    return params.astype(np.float32), values.astype(np.float32)


def start_states(task: dict, compiled: dict) -> np.ndarray:
    """The bank of start states: the task's file of qpos rows, or just the home pose."""
    nq = compiled["layout"]["sizes"]["NQ"]
    if not task.get("start_states"):
        return np.asarray([compiled["layout"]["home"]], dtype=np.float32)
    bank = np.load(task["start_states"])
    if bank.ndim != 2 or bank.shape[1] != nq or len(bank) == 0:
        raise SystemExit(f"build: {task['start_states']} must hold rows of {nq} numbers (qpos), it has shape {bank.shape}")
    return bank.astype(np.float32)


def trainer_running(out: Path) -> bool:
    """Whether the trainer of this build folder runs now, also when it was started by a relative path."""
    binary = (out / "mjm_train").resolve()
    try:
        listing = subprocess.run(["ps", "-axo", "pid=,comm="], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return False
    for line in listing.splitlines():
        pid, _, command = line.strip().partition(" ")
        path = Path(command)
        if path.name != "mjm_train":
            continue
        if not path.is_absolute():  # relative to the directory the trainer was started in
            cwd = subprocess.run(["lsof", "-a", "-d", "cwd", "-p", pid, "-Fn"], capture_output=True, text=True).stdout
            folder = next((l[1:] for l in cwd.splitlines() if l.startswith("n")), None)
            if folder is None:
                continue
            path = Path(folder) / path
        if path.resolve() == binary:
            return True
    return False


def compile_sources(out: Path, nact: int, tests: bool) -> None:
    include = [f"-I{out}", f"-I{ROOT / 'engine'}", f"-I{ROOT / 'task'}"]
    metal = ["xcrun", "-sdk", "macosx", "metal", f"-std={METAL_STD}", "-O3", "-fno-fast-math", *include, f"-DMJL_NACT={nact}", "-c"]
    airs = []
    for name in ("mjm_task_kernel", "mjl_learn"):
        airs.append(str(out / f"{name}.air"))
        run(metal + [str(ROOT / "kernels" / f"{name}.metal"), "-o", airs[-1]])
    run(["xcrun", "-sdk", "macosx", "metallib", *airs, "-o", str(out / "mjm_train.metallib")])
    clang = ["xcrun", "clang++", "-std=c++17", "-O3", "-Wall", "-Wno-unused-function", *include]
    run(clang + ["-fobjc-arc", str(ROOT / "trainer" / "mjm_train.mm"), "-framework", "Metal", "-framework", "MetalPerformanceShaders",
                 "-framework", "Foundation", "-framework", "Accelerate", "-lz", "-o", str(out / "mjm_train")])
    if not tests:
        return
    run(metal + [str(ROOT / "kernels" / "mjm_kernel.metal"), "-o", str(out / "mjm_kernel.air")])
    run(["xcrun", "-sdk", "macosx", "metallib", str(out / "mjm_kernel.air"), "-o", str(out / "mjm_engine.metallib")])
    shared = ["-shared", "-fPIC"]
    run(clang + shared + ["-DMJM_DOUBLE", str(ROOT / "testlib" / "mjm_cpu.cpp"), "-o", str(out / "libmjm_f64.dylib")])
    run(clang + shared + [str(ROOT / "testlib" / "mjm_cpu.cpp"), "-o", str(out / "libmjm_f32.dylib")])
    run(clang + shared + [str(ROOT / "testlib" / "mjm_task_cpu.cpp"), "-o", str(out / "libmjt_f32.dylib")])
    run(clang + shared + ["-fobjc-arc", str(ROOT / "testlib" / "mjm_metal.mm"), "-framework", "Metal", "-framework", "Foundation",
                          "-o", str(out / "libmjm_metal.dylib")])


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a training from a task description.")
    parser.add_argument("task", help="the task's JSON file")
    parser.add_argument("--out", help="the build folder (default: build/<task name>)")
    parser.add_argument("--seed", type=int, default=1, help="seed for the randomized worlds")
    parser.add_argument("--no-tests", action="store_true", help="skip the test libraries")
    args = parser.parse_args()
    started = time.time()
    try:
        task = load_task(args.task)
    except TaskError as error:
        print(f"task: {error}")
        return 1
    final = Path(args.out) if args.out else ROOT / "build" / task["name"]
    if trainer_running(final):
        print(f"build: the trainer of {final} is running. Build into another folder with --out, or stop it first")
        return 1
    # the build goes into a folder next to the old one and replaces it only when everything worked,
    # so a failed build leaves the last good one as it was
    out = final.with_name(final.name + ".new")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    done = False
    try:
        done = build(task, out, args.seed, not args.no_tests)
    finally:
        if not done:
            shutil.rmtree(out, ignore_errors=True)
    if not done:
        return 1
    old = final.with_name(final.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if final.exists():
        final.rename(old)
    out.rename(final)
    shutil.rmtree(old, ignore_errors=True)
    print(f"built {final} in {time.time() - started:.0f} s")
    return 0


def build(task: dict, out: Path, seed: int, tests: bool) -> bool:
    """Everything of one build, written into `out`. False after a problem it has printed."""
    notes: list[str] = []
    m = load_model(task["model"], notes)
    problems = model_problems(m)
    if problems:
        print(f"{task['model']}: {len(problems)} problem(s)")
        for line in problems:
            print("  " + line)
        return False
    compiled = compile_model(m, int(task.get("max_contacts", 48)))
    try:
        tc = compile_task(task, compiled["layout"])
    except TaskError as error:
        print(f"task: {error}")
        return False
    write(compiled, out)
    (out / "mjt_task_model.h").write_text(tc["header"])
    (out / "task_layout.json").write_text(json.dumps(tc["layout"], indent=1))
    (out / "task.json").write_text(json.dumps({**task, "training": tc["layout"]["training"]}, indent=1))
    np.asarray(compiled["mf"], dtype=np.float32).tofile(out / "mf.bin")
    np.asarray(compiled["mi"], dtype=np.int32).tofile(out / "mi.bin")

    randomize = task.get("randomize", {})
    count = int(randomize.get("worlds", 1)) if len(randomize) > ("worlds" in randomize) else 1
    for name, n, nominal in (("worlds", count, False), ("world_nominal", 1, True)):
        params, values = draw_worlds(m, compiled, randomize, n, seed, nominal)
        params.tofile(out / f"{name}.bin")
        values.tofile(out / ("robots.bin" if name == "worlds" else "robot_nominal.bin"))
    bank = start_states(task, compiled)
    bank.tofile(out / "bank.bin")
    viewer = export(m, out / "viewer")

    compile_sources(out, tc["layout"]["nact"], tests)
    s, lay = compiled["layout"]["sizes"], tc["layout"]
    print(f"model: {s['NBODY'] - 1} bodies, {s['NJ']} hinges, {s['NGEOM']} geoms, {s['NPAIR']} contact pairs, "
          f"up to {s['MAXCON']} contacts")
    for note in notes + model_notes(m):
        print(f"  note: {note}")
    print(f"task: {lay['nobs']} observations (+{lay['npriv']} for the critic), {lay['nact']} actions, "
          f"{len(lay['rewards'])} reward terms, {len(lay['metrics'])} metrics")
    print(f"worlds: {count}, start states: {len(bank)}, app: {viewer['mesh']['triangles']} triangles")
    return True


if __name__ == "__main__":
    raise SystemExit(main())
