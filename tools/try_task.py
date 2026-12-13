"""Runs a task on the CPU, one robot, and prints every step: a quick look before a long training.

    python tools/try_task.py build/<task> [--steps 50] [--policy policy.npz] [--random] [--evaluation] [--seed 1]

Without --policy the actions are zero (or random with --random). With --policy the robot runs an exported
policy (tools/export_policy.py). The task's C source is the same text the GPU runs, built for the CPU, so
printf in your hooks prints here. Keep it inside #ifndef __METAL_VERSION__, because Metal has no printf.
Use it to check that rewards, episode ends and observations make sense.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import Build, CpuTask  # noqa: E402
from export_policy import act  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("build", help="a build folder made by tools/build.py")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--policy", help="an exported policy (.npz)")
    parser.add_argument("--random", action="store_true", help="uniform random actions in [-1, 1]")
    parser.add_argument("--evaluation", action="store_true", help="as the trainer's evaluation: nominal world, task's evaluation branch")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--every", type=int, default=1, help="print every n-th step")
    args = parser.parse_args()
    build = Build(args.build)
    L = build.task_layout
    task = CpuTask(build, robots=1, evaluation=args.evaluation)
    policy = dict(np.load(args.policy)) if args.policy else None
    rng = np.random.default_rng(args.seed)
    obs = task.start(seed=args.seed)
    print(f"task {L['name']}: {L['nobs']} observations (+{L['npriv']} for the critic), {L['nact']} actions, "
          f"one step = {L['policy_ticks']} ticks, episodes of {L['episode_steps']} steps")
    print("first observation:", np.array2string(obs[0, :L["nobs"]], precision=3, max_line_width=120))
    total = 0.0
    for step in range(1, args.steps + 1):
        if policy is not None:
            action = act(policy, obs[:, :L["nobs"]])
        elif args.random:
            action = rng.uniform(-1, 1, (1, L["nact"]))
        else:
            action = np.zeros((1, L["nact"]))
        obs = task.step(action)
        r = task.record()
        total += r["reward"]
        if step % args.every == 0 or r["done"]:
            ends = " FAILED" if r["failed"] else " TIMEOUT" if r["timeout"] else " BROKEN" if r["broken"] else ""
            terms = " ".join(f"{k} {v + 0.0:+.3f}" for k, v in r["terms"].items())  # + 0.0 turns -0.0 into 0.0
            metrics = " ".join(f"{k} {v:.3g}" for k, v in r["metrics"].items())
            print(f"step {step:4d}  reward {r['reward']:+.3f}{ends}  [{terms}]  [{metrics}]")
        if r["done"]:
            print(f"episode ended after {step} steps, return {total:.2f} (the robot starts a new episode)")
            total = 0.0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
