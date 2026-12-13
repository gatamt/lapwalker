"""Exports a policy the trainer saved, or brings one in from rsl_rl.

A one-time offline tool. Nothing of it runs during training.

    python tools/export_policy.py RUN/model_300.bin policy.npz     numpy arrays, for your own code
    python tools/export_policy.py RUN/model_300.bin model_300.pt   an rsl_rl 5.5 checkpoint (needs torch)
    python tools/export_policy.py model_300.pt model_300.bin       back from rsl_rl, to go on training here

The .npz file holds what running the actor needs. `act` below is the whole computation:
  obs_mean, obs_scale   x = (observation - obs_mean) * obs_scale, over the actor's inputs
  w0, b0, w1, b1, ...   x = x @ w + b, with ELU after every layer but the last. The result is the action
  action_std            the exploration noise at the end of training (a deployed policy does not use it)

A checkpoint holds both networks with Adam's moments, the action noise, the observation normalisation, the
learning rate and the iteration, so a training continues on either side from where it stopped. rsl_rl
keeps one normaliser for the actor and one for the critic. The trainer keeps one for the critic's inputs,
whose first columns are the actor's. Going to rsl_rl both are written from it. Coming back, the critic's is
kept and the tool prints how far the actor's own differed. rsl_rl stores the normalisation in float32, so a
round trip through a .pt file rounds it (about 1e-7 relative). Everything else comes back bit for bit.
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np

MAX_LAYERS = 8  # trainer/mjm_train.mm: MAX_LAYERS
HEAD = struct.Struct(f"<8s i i {MAX_LAYERS + 1}i {MAX_LAYERS + 1}i q d d")  # trainer/mjm_train.mm: CheckpointHeader
MAGIC = b"MJMPOL2\0"
NORM_EPS = 1e-2  # trainer/mjm_train.mm: Settings::normEps, as rsl_rl's EmpiricalNormalization


def read_bin(path: Path) -> dict:
    data = path.read_bytes()
    if len(data) < HEAD.size or HEAD.unpack_from(data)[0] != MAGIC:
        raise SystemExit(f"{path} is not a checkpoint of mjm_train")
    fields = HEAD.unpack_from(data)
    layers = fields[2]
    actor = list(fields[3:3 + layers + 1])
    critic = list(fields[3 + MAX_LAYERS + 1:3 + MAX_LAYERS + 1 + layers + 1])
    policy = {"iteration": fields[1], "actor": actor, "critic": critic, "adam_steps": fields[-3], "lr": fields[-2],
              "norm_count": fields[-1]}
    at = HEAD.size

    def take(count: int, kind: str) -> np.ndarray:
        nonlocal at
        values = np.frombuffer(data, kind, count, at).copy()
        at += values.nbytes
        return values

    nact, ncritic = actor[-1], critic[0]
    policy["norm_mean"], policy["norm_var"] = take(ncritic, "<f8"), take(ncritic, "<f8")
    policy["log_std"], policy["log_std_m"], policy["log_std_v"] = take(nact, "<f4"), take(nact, "<f4"), take(nact, "<f4")
    for name, size in (("actor", actor), ("critic", critic)):
        policy[name + "_layers"] = []
        for l in range(layers):
            rows, cols = size[l], size[l + 1]
            layer = {"w": take(rows * cols, "<f4").reshape(rows, cols), "b": take(cols, "<f4")}
            layer["mw"], layer["vw"] = take(rows * cols, "<f4").reshape(rows, cols), take(rows * cols, "<f4").reshape(rows, cols)
            layer["mb"], layer["vb"] = take(cols, "<f4"), take(cols, "<f4")
            policy[name + "_layers"].append(layer)
    if at != len(data):
        raise SystemExit(f"{path}: {len(data) - at} bytes left over")
    return policy


def write_bin(policy: dict, path: Path) -> None:
    layers = len(policy["actor"]) - 1
    pad = lambda sizes: list(sizes) + [0] * (MAX_LAYERS + 1 - len(sizes))  # noqa: E731
    parts = [HEAD.pack(MAGIC, policy["iteration"], layers, *pad(policy["actor"]), *pad(policy["critic"]), policy["adam_steps"],
                       policy["lr"], policy["norm_count"]),
             policy["norm_mean"].astype("<f8").tobytes(), policy["norm_var"].astype("<f8").tobytes()]
    parts += [policy[key].astype("<f4").tobytes() for key in ("log_std", "log_std_m", "log_std_v")]
    for name in ("actor", "critic"):
        for layer in policy[name + "_layers"]:
            parts += [np.ascontiguousarray(layer[key], "<f4").tobytes() for key in ("w", "b", "mw", "vw", "mb", "vb")]
    path.write_bytes(b"".join(parts))


def write_npz(policy: dict, path: Path) -> None:
    nobs = policy["actor"][0]
    arrays = {"obs_mean": policy["norm_mean"][:nobs].astype(np.float32),
              "obs_scale": (1.0 / (np.sqrt(policy["norm_var"][:nobs]) + NORM_EPS)).astype(np.float32),
              "action_std": np.exp(policy["log_std"]).astype(np.float32), "layers": np.array(len(policy["actor_layers"]))}
    for i, layer in enumerate(policy["actor_layers"]):
        arrays[f"w{i}"], arrays[f"b{i}"] = layer["w"], layer["b"]
    np.savez(path, **arrays)


def act(policy, observation: np.ndarray) -> np.ndarray:
    """The policy's action for one observation or a batch of them: what the trainer's evaluation computes."""
    x = (np.asarray(observation, dtype=np.float32) - policy["obs_mean"]) * policy["obs_scale"]
    layers = int(policy["layers"])
    for i in range(layers):
        x = x @ policy[f"w{i}"] + policy[f"b{i}"]
        if i < layers - 1:
            x = np.where(x > 0, x, np.expm1(x))
    return x


def read_pt(path: Path) -> dict:
    import torch

    saved = torch.load(path, map_location="cpu", weights_only=True)  # tensors and plain values only: no code is unpickled
    actor, critic, optimizer = saved["actor_state_dict"], saved["critic_state_dict"], saved["optimizer_state_dict"]
    layers = sum(1 for key in actor if key.startswith("mlp.") and key.endswith(".weight"))

    def sizes(state: dict) -> list[int]:
        weights = [state[f"mlp.{2 * l}.weight"] for l in range(layers)]
        return [weights[0].shape[1]] + [w.shape[0] for w in weights]

    # the optimiser's parameters in rsl_rl's order: the noise, the actor's layers, the critic's layers
    moments = [optimizer["state"][i] for i in range(len(optimizer["state"]))]
    if len(moments) != 1 + 4 * layers or moments[0]["exp_avg"].shape != actor["distribution.log_std_param"].shape:
        raise SystemExit(f"{path}: the optimiser does not hold the noise, then the actor, then the critic")
    policy = {"iteration": int(saved["iter"]), "actor": sizes(actor), "critic": sizes(critic),
              "adam_steps": int(moments[0]["step"]), "lr": float(optimizer["param_groups"][0]["lr"]),
              "norm_count": float(critic["obs_normalizer.count"]),
              "norm_mean": critic["obs_normalizer._mean"].double().numpy().ravel(),
              "norm_var": critic["obs_normalizer._var"].double().numpy().ravel(),
              "log_std": actor["distribution.log_std_param"].numpy(),
              "log_std_m": moments[0]["exp_avg"].numpy(), "log_std_v": moments[0]["exp_avg_sq"].numpy()}
    at = 1
    for name, state in (("actor", actor), ("critic", critic)):
        policy[name + "_layers"] = []
        for l in range(layers):
            weight, bias = moments[at], moments[at + 1]
            at += 2
            if weight["exp_avg"].shape != state[f"mlp.{2 * l}.weight"].shape:
                raise SystemExit(f"{path}: the optimiser's moments do not fit {name} layer {l}")
            policy[name + "_layers"].append(
                {"w": state[f"mlp.{2 * l}.weight"].numpy().T, "b": state[f"mlp.{2 * l}.bias"].numpy(),
                 "mw": weight["exp_avg"].numpy().T, "vw": weight["exp_avg_sq"].numpy().T,
                 "mb": bias["exp_avg"].numpy(), "vb": bias["exp_avg_sq"].numpy()})
    nobs = policy["actor"][0]
    own_mean = actor["obs_normalizer._mean"].double().numpy().ravel()
    own_var = actor["obs_normalizer._var"].double().numpy().ravel()
    scale = lambda var: 1.0 / (np.sqrt(var) + NORM_EPS)  # noqa: E731
    print(f"the actor's own normaliser against the critic's: means differ by up to "
          f"{np.abs((own_mean - policy['norm_mean'][:nobs]) * scale(own_var)).max():.2e} standard deviations, "
          f"scales by up to {np.abs(scale(policy['norm_var'][:nobs]) / scale(own_var) - 1.0).max():.2e} (relative)")
    return policy


def write_pt(policy: dict, path: Path) -> None:
    import torch

    def tensor(values: np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))

    def normaliser(count: int) -> dict:
        mean, var = policy["norm_mean"][:count], policy["norm_var"][:count]
        return {"obs_normalizer._mean": tensor(mean[None]), "obs_normalizer._var": tensor(var[None]),
                "obs_normalizer._std": tensor(np.sqrt(var)[None]), "obs_normalizer.count": torch.tensor(int(policy["norm_count"]))}

    step = torch.tensor(float(policy["adam_steps"]))
    states = {"actor": {**normaliser(policy["actor"][0]), "distribution.log_std_param": tensor(policy["log_std"])},
              "critic": normaliser(policy["critic"][0])}
    moments = [{"step": step.clone(), "exp_avg": tensor(policy["log_std_m"]), "exp_avg_sq": tensor(policy["log_std_v"])}]
    for name in ("actor", "critic"):
        for l, layer in enumerate(policy[name + "_layers"]):
            states[name][f"mlp.{2 * l}.weight"], states[name][f"mlp.{2 * l}.bias"] = tensor(layer["w"].T), tensor(layer["b"])
            moments.append({"step": step.clone(), "exp_avg": tensor(layer["mw"].T), "exp_avg_sq": tensor(layer["vw"].T)})
            moments.append({"step": step.clone(), "exp_avg": tensor(layer["mb"]), "exp_avg_sq": tensor(layer["vb"])})
    group = {"lr": policy["lr"], "betas": (0.9, 0.999), "eps": 1e-08, "weight_decay": 0, "amsgrad": False, "maximize": False,
             "foreach": None, "capturable": False, "differentiable": False, "fused": None, "decoupled_weight_decay": False,
             "params": list(range(len(moments)))}
    torch.save({"actor_state_dict": states["actor"], "critic_state_dict": states["critic"],
                "optimizer_state_dict": {"state": dict(enumerate(moments)), "param_groups": [group]},
                "iter": policy["iteration"], "infos": None}, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="a trainer checkpoint (.bin) or an rsl_rl checkpoint (.pt)")
    parser.add_argument("target", type=Path, help=".npz or .pt from a .bin, .bin from a .pt")
    args = parser.parse_args()
    kinds = (args.source.suffix, args.target.suffix)
    if kinds == (".bin", ".npz"):
        write_npz(read_bin(args.source), args.target)
    elif kinds == (".bin", ".pt"):
        write_pt(read_bin(args.source), args.target)
    elif kinds == (".pt", ".bin"):
        write_bin(read_pt(args.source), args.target)
    else:
        raise SystemExit("give a .bin and a .npz, a .bin and a .pt, or a .pt and a .bin")
    print(f"wrote {args.target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
