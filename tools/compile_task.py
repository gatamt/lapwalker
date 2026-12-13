"""Turn a task description (task.json) into the C header the task framework needs.

task.json names everything the trainer, the task's C file and the app share: the observation pieces, the
actions, the reward terms with their weights, the metrics, the parameters, the task's memory, the randomized
values and the training settings. compile_task writes mjt_task_model.h from it, with an offset or a number for
every name, so the C file says obs[MJT_OBS_JOINT_POS + j] and never a bare index.

Sizes may be numbers or short expressions of the model's sizes: NJ (hinges), NQ, NV, NBODY, NROBOT (randomized
values), and NACT once the actions are known, for example "3 * NJ + 7".

A task file can build on another one: {"base": "walk.json", ...} takes everything from walk.json and replaces
the keys given. "params" and "training" are merged key by key.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

# randomized values the build knows how to apply to a world's model, with their nominal value
RANDOMIZE = {
    "mass_scale": ("every body's mass and inertia times this factor", 1.0),
    "friction_scale": ("every geom's sliding friction times this factor", 1.0),
}
TRAINING_DEFAULTS = {
    "robots": 4096, "steps": 24, "iterations": 500, "minibatches": 4, "epochs": 5, "hidden": [256, 128, 64],
    "learning_rate": 1e-3, "entropy": 0.005, "gamma": 0.99, "lambda": 0.95, "clip": 0.2, "value_coef": 1.0,
    "desired_kl": 0.01, "max_grad_norm": 1.0, "initial_std": 1.0, "std_min": 0.05, "std_max": 2.0,
    "save_interval": 50, "seed": 1,
}
# every key a task file may have: a misspelt key stops the build instead of being ignored
TASK_KEYS = {"name", "about", "model", "source", "policy_ticks", "episode_steps", "max_contacts", "broken_speed",
             "start_states", "params", "memory", "observations", "actions", "rewards", "metrics", "randomize",
             "display", "status", "training"}
PIECE_KEYS = {"name", "size", "about"}
ENTRY_KEYS = {"rewards": {"name", "weight", "about"}, "metrics": {"name", "kind", "unit", "about"},
              "status": {"metric", "title", "goal", "value"}}
FRAMEWORK_FLOATS = ["ep_return"]
FRAMEWORK_INTS = ["rng_key", "rng_counter", "episode_len"]


class TaskError(Exception):
    """task.json is not complete or not consistent. The message says where."""


def c_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "_", text).upper()


def load_task(path) -> dict:
    """task.json with its base files merged in and its file names made absolute."""
    path = Path(path).resolve()
    try:
        task = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise TaskError(f"{path}: not valid JSON ({error})") from None
    for key in ("model", "source", "start_states"):
        if isinstance(task.get(key), str):
            task[key] = str((path.parent / task[key]).resolve())
    if "base" in task:
        base = load_task(path.parent / task.pop("base"))
        for key in ("params", "training"):
            if key in task:
                task[key] = {**base.get(key, {}), **task[key]}
        task = {**base, **task}
    task["file"] = str(path)
    return task


def size_of(expr, sizes: dict, where: str) -> int:
    """A size from a number or an expression of the model's sizes."""
    if isinstance(expr, bool) or not isinstance(expr, (int, str)):
        raise TaskError(f"{where}: a size must be a whole number or an expression such as \"2 * NJ\", not {expr!r}")
    operators = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
                 ast.FloorDiv: lambda a, b: a // b}

    def value_of(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.Name) and node.id in sizes:
            return sizes[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in operators:
            return operators[type(node.op)](value_of(node.left), value_of(node.right))
        raise TaskError(f"{where}: the size {expr!r} may use whole numbers, + - * // and {', '.join(sizes)}")

    if isinstance(expr, int):
        value = expr
    else:
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError:
            raise TaskError(f"{where}: cannot read the size {expr!r}") from None
        value = value_of(tree.body)
    if value < 0:
        raise TaskError(f"{where}: the size {expr!r} is negative")
    return int(value)


def pieces(items, sizes: dict, where: str, start: int = 0) -> tuple[list[dict], int]:
    """Named pieces laid end to end: each gets its offset and size."""
    if not isinstance(items, list):
        raise TaskError(f"{where}: expected a list of {{\"name\": ..., \"size\": ...}}")
    out, at = [], start
    for k, item in enumerate(items):
        if not isinstance(item, dict) or "name" not in item:
            raise TaskError(f"{where}[{k}]: every entry needs a \"name\"")
        size = size_of(item.get("size", 1), sizes, f"{where}[{k}] ({item['name']})")
        out.append({**item, "offset": at, "size": size})
        at += size
    return out, at


def check_names(entries, where: str) -> None:
    seen = set()
    for entry in entries:
        key = c_name(entry["name"])
        if not re.match(r"[A-Z_][A-Z0-9_]*$", key):
            raise TaskError(f"{where}: the name {entry['name']!r} must start with a letter")
        if key in seen:
            raise TaskError(f"{where}: the name {entry['name']!r} is used twice")
        seen.add(key)


def check_keys(task: dict) -> None:
    """Stops at a key the build does not know, in the file and in its sections."""
    def check(keys, known, where):
        unknown = sorted(set(keys) - known)
        if unknown:
            raise TaskError(f"{where}: unknown key(s) {', '.join(unknown)}. Known: {', '.join(sorted(known))}")

    check(set(task) - {"file"}, TASK_KEYS, task.get("file", "task.json"))
    observations = task.get("observations", {})
    if not isinstance(observations, dict):
        raise TaskError("observations: expected {\"actor\": [...], \"critic\": [...]}")
    check(observations, {"actor", "critic"}, "observations")
    lists = [(f"observations.{part}", observations.get(part, []), PIECE_KEYS) for part in ("actor", "critic")]
    lists += [("actions", task.get("actions", []), PIECE_KEYS)]
    lists += [(name, task.get(name, []), known) for name, known in ENTRY_KEYS.items()]
    for where, entries, known in lists:
        for k, entry in enumerate(entries if isinstance(entries, list) else []):
            if isinstance(entry, dict):
                check(entry, known, f"{where}[{k}]")
    check(task.get("display", {}), {"target", "actual", "good"}, "display")
    check(task.get("memory", {}), {"floats", "ints"}, "memory")
    metrics = {m.get("name") for m in task.get("metrics", [])}
    for k, goal in enumerate(task.get("status", [])):
        if goal.get("metric") not in metrics or goal.get("goal") not in ("below", "above") \
                or not isinstance(goal.get("value"), (int, float)):
            raise TaskError(f"status[{k}]: needs \"metric\", one of the task's metrics, a \"goal\" of \"below\" or "
                            f"\"above\" and a numeric \"value\"")


def real(value: float) -> str:
    return f"MJM_R({float(value)!r})"


def compile_task(task: dict, model_layout: dict) -> dict:
    """The header text and the task's layout (offsets and names) for a model compiled by compile_model."""
    for key in ("name", "model", "source", "policy_ticks", "episode_steps", "observations", "actions", "rewards"):
        if key not in task:
            raise TaskError(f"{task.get('file', 'task.json')}: \"{key}\" is missing")
    check_keys(task)
    ms = model_layout["sizes"]
    sizes = {"NJ": ms["NJ"], "NQ": ms["NQ"], "NV": ms["NV"], "NBODY": ms["NBODY"]}

    randomize = task.get("randomize", {})
    robot_values = [k for k in randomize if k != "worlds"]
    for key in robot_values:
        if key not in RANDOMIZE:
            raise TaskError(f"randomize: unknown value {key!r}. Known: {', '.join(RANDOMIZE)}")
        lo_hi = randomize[key]
        if not (isinstance(lo_hi, list) and len(lo_hi) == 2 and lo_hi[0] <= lo_hi[1]):
            raise TaskError(f"randomize.{key}: expected [lowest, highest]")
    sizes["NROBOT"] = len(robot_values)

    actions, nact = pieces(task["actions"], sizes, "actions")
    if nact < 1:
        raise TaskError("actions: at least one action is needed")
    sizes["NACT"] = nact
    obs = task["observations"]
    if not isinstance(obs, dict) or "actor" not in obs:
        raise TaskError("observations: expected {\"actor\": [...], \"critic\": [...]}")
    actor, nobs = pieces(obs["actor"], sizes, "observations.actor")
    critic, ncritic = pieces(obs.get("critic", []), sizes, "observations.critic", nobs)
    check_names(actor + critic, "observations")
    check_names(actions, "actions")

    memory = task.get("memory", {})
    floats, nts = pieces([{"name": k, "size": v} for k, v in memory.get("floats", {}).items()], sizes, "memory.floats",
                         len(FRAMEWORK_FLOATS))
    ints, nti = pieces([{"name": k, "size": v} for k, v in memory.get("ints", {}).items()], sizes, "memory.ints",
                       len(FRAMEWORK_INTS))
    for entry in floats + ints:
        if entry["name"] in FRAMEWORK_FLOATS + FRAMEWORK_INTS:
            raise TaskError(f"memory: the name {entry['name']!r} is the framework's own")
    check_names(floats + [{"name": n} for n in FRAMEWORK_FLOATS], "memory.floats")
    check_names(ints + [{"name": n} for n in FRAMEWORK_INTS], "memory.ints")

    rewards = task["rewards"]
    if not rewards:
        raise TaskError("rewards: at least one reward term is needed")
    for k, r in enumerate(rewards):
        if "name" not in r or not isinstance(r.get("weight"), (int, float)):
            raise TaskError(f"rewards[{k}]: every term needs a \"name\" and a numeric \"weight\"")
    check_names(rewards, "rewards")
    metrics = task.get("metrics", [])
    for k, m in enumerate(metrics):
        if "name" not in m or m.get("kind", "step") not in ("step", "episode"):
            raise TaskError(f"metrics[{k}]: every metric needs a \"name\" and a \"kind\" of \"step\" or \"episode\"")
    check_names(metrics, "metrics")

    params = task.get("params", {})
    training = {**TRAINING_DEFAULTS, **task.get("training", {})}
    unknown = set(training) - set(TRAINING_DEFAULTS)
    if unknown:
        raise TaskError(f"training: unknown setting(s) {', '.join(sorted(unknown))}")

    nq, nr, nm = ms["NQ"], len(rewards), len(metrics)
    out_fields = [("REWARD", 1), ("DONE", 1), ("TIMEOUT", 1), ("FAILED", 1), ("BROKEN", 1), ("GOOD", 1), ("EP_END", 1),
                  ("EP_LENGTH", 1), ("EP_RETURN", 1), ("TARGET", 3), ("ACTUAL", 3), ("POSE", nq), ("TERMS", nr),
                  ("METRICS", nm), ("SOLVER_ITERATIONS", 1), ("MOST_CONTACTS", 1), ("SOLVER_FLAGS", 1)]
    out_offsets, at = {}, 0
    for name, size in out_fields:
        out_offsets[name] = at
        at += size
    nout = at

    L = [f"// Generated by tools/compile_task.py from {Path(task['file']).name}. Do not edit.",
         "#ifndef MJT_TASK_MODEL_H", "#define MJT_TASK_MODEL_H", "",
         f"#define MJT_TASK_SOURCE {json.dumps(task['source'])}",
         f"#define MJT_TASK_NAME {json.dumps(task['name'])}",
         f"#define MJT_POLICY_TICKS {size_of(task['policy_ticks'], sizes, 'policy_ticks')}",
         f"#define MJT_MAX_EPISODE {size_of(task['episode_steps'], sizes, 'episode_steps')}",
         f"#define MJT_BROKEN_SPEED {real(task.get('broken_speed', 50.0))}",
         f"#define MJT_NOBS {nobs}", f"#define MJT_NPRIV {ncritic - nobs}", f"#define MJT_NCRITIC {ncritic}",
         f"#define MJT_NACT {nact}", f"#define MJT_NROBOT {len(robot_values)}", f"#define MJT_NR {nr}", f"#define MJT_NM {nm}",
         f"#define MJT_NTS {nts}", f"#define MJT_NTI {nti}", f"#define MJT_NOUT {nout}", ""]
    L.append("// observation pieces: offsets into the observation row (the critic's pieces follow the actor's)")
    L += [f"#define MJT_OBS_{c_name(p['name'])} {p['offset']}" for p in actor + critic]
    L.append("// action pieces: offsets into the action")
    L += [f"#define MJT_ACT_{c_name(p['name'])} {p['offset']}" for p in actions]
    L.append("// reward terms and metrics: indices into terms[] and metrics[]")
    L += [f"#define MJT_R_{c_name(r['name'])} {k}" for k, r in enumerate(rewards)]
    L.append(f"MJM_TABLE real mjt_reward_weight[{nr}] = {{{', '.join(real(r['weight']) for r in rewards)}}};")
    L += [f"#define MJT_M_{c_name(m['name'])} {k}" for k, m in enumerate(metrics)]
    L.append("// randomized values of each robot: indices into t.robot[]")
    L += [f"#define MJT_ROBOT_{c_name(name)} {k}" for k, name in enumerate(robot_values)]
    L.append("// the task's memory: offsets into t.ts[] (floats) and t.ti[] (ints); the first ones are the framework's")
    L += [f"#define MJT_TS_{c_name(n)} {k}" for k, n in enumerate(FRAMEWORK_FLOATS)]
    L += [f"#define MJT_TS_{c_name(p['name'])} {p['offset']}" for p in floats]
    L += [f"#define MJT_TI_{c_name(n)} {k}" for k, n in enumerate(FRAMEWORK_INTS)]
    L += [f"#define MJT_TI_{c_name(p['name'])} {p['offset']}" for p in ints]
    L.append("// parameters")
    for name, value in params.items():
        key = f"MJT_P_{c_name(name)}"
        if isinstance(value, bool):
            L.append(f"#define {key} {int(value)}")
        elif isinstance(value, int):
            L.append(f"#define {key} {value}")
        elif isinstance(value, float):
            L.append(f"#define {key} {real(value)}")
        elif isinstance(value, list) and value and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
            L.append(f"#define {key}_SIZE {len(value)}")
            L.append(f"MJM_TABLE real mjt_p_{c_name(name).lower()}[{len(value)}] = {{{', '.join(real(v) for v in value)}}};")
        else:
            raise TaskError(f"params.{name}: a parameter is a number, true or false, or a list of numbers")
    L.append("// the record of a step: offsets into out[]")
    L += [f"#define MJT_OUT_{name} {offset}" for name, offset in out_offsets.items()]
    L += ["", "#ifndef __METAL_VERSION__",
          f"static const char *const MJT_REWARD_NAMES[{nr}] = {{{', '.join(json.dumps(r['name']) for r in rewards)}}};",
          f"static const char *const MJT_METRIC_NAMES[{max(nm, 1)}] = {{{', '.join(json.dumps(m['name']) for m in metrics) or '0'}}};",
          f"static const int MJT_METRIC_EPISODE[{max(nm, 1)}] = {{{', '.join(str(int(m.get('kind') == 'episode')) for m in metrics) or '0'}}};",
          "#endif", "", "#endif", ""]

    layout = {
        "name": task["name"], "nobs": nobs, "npriv": ncritic - nobs, "ncritic": ncritic, "nact": nact, "nout": nout,
        "nts": nts, "nti": nti, "nrobot": len(robot_values), "out": out_offsets, "observations": actor + critic,
        "actions": actions, "rewards": [r["name"] for r in rewards], "metrics": metrics, "robot_values": robot_values,
        "policy_ticks": size_of(task["policy_ticks"], sizes, "policy_ticks"),
        "episode_steps": size_of(task["episode_steps"], sizes, "episode_steps"), "training": training,
    }
    return {"header": "\n".join(L), "layout": layout}


def main() -> int:
    import argparse
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from compile_model import compile_model, load_model, model_problems

    parser = argparse.ArgumentParser(description="Check a task description and print the header it gives.")
    parser.add_argument("task", help="the task's JSON file")
    args = parser.parse_args()
    try:
        task = load_task(args.task)
        model = load_model(task["model"])
        problems = model_problems(model)
        if problems:
            print("the task's model has problems (run tools/compile_model.py on it)")
            return 1
        print(compile_task(task, compile_model(model, task.get("max_contacts", 48))["layout"])["header"])
    except TaskError as error:
        print(f"task: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
