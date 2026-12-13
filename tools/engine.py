"""Python access to a build folder: the engine on the CPU and on the GPU, and the task on the CPU.

For tests and offline tools. Training itself never goes through Python.

    build = Build("build/walk")
    m = build.model()                                  # the MuJoCo model the build was made from
    cpu = CpuEngine(build, build.params(m, worlds=8))  # double precision unless double=False
    cpu.state("QPOS")[:] = ...
    cpu.run(ticks=1)
"""

from __future__ import annotations

import ctypes
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compile_model import compile_model, load_model, world_params  # noqa: E402


def _ptr(a: np.ndarray) -> ctypes.c_void_p:
    return a.ctypes.data_as(ctypes.c_void_p)


class Build:
    """A build folder made by tools/build.py."""

    def __init__(self, path):
        self.path = Path(path)
        if not (self.path / "layout.json").exists():
            raise SystemExit(f"{self.path} is not a build folder. Make one with: python tools/build.py <task.json>")
        self.layout = json.loads((self.path / "layout.json").read_text())
        self.sizes = self.layout["sizes"]
        self.task = json.loads((self.path / "task.json").read_text())
        self.task_layout = json.loads((self.path / "task_layout.json").read_text())

    def model(self):
        """The MuJoCo model the build was made from. Stops if the model file changed since the build."""
        m = load_model(self.task["model"])
        compiled = compile_model(m, self.sizes["MAXCON"])
        if not (np.array_equal(compiled["mf"], np.load(self.path / "mf.npy"))
                and np.array_equal(compiled["mi"], np.load(self.path / "mi.npy"))):
            raise SystemExit(f"{self.task['model']} changed since the build. Run tools/build.py again.")
        return m

    def params(self, m, worlds: int) -> np.ndarray:
        """The model's own world numbers in double, once per world: the nominal world without randomization."""
        return np.tile(world_params({"layout": self.layout}, m), (worlds, 1))

    def pairs(self) -> np.ndarray:
        """The contact pairs the engine tests: rows of (geom1, geom2, condim, kind)."""
        s, at = self.sizes, self.layout["I"]["PAIR"]
        return np.load(self.path / "mi.npy")[at:at + s["NPAIR"] * s["PAIR_ISIZE"]].reshape(-1, s["PAIR_ISIZE"])


class _Engine:
    """What the CPU and the GPU engine share: named views into the state and the working memory."""

    def state(self, name: str) -> np.ndarray:
        """QPOS, QVEL, QACC_WS (the solver's warm start) or QFRC (applied generalized forces)."""
        s = self.sizes
        size = {"QPOS": s["NQ"], "QVEL": s["NV"], "QACC_WS": s["NV"], "QFRC": s["NV"]}[name]
        at = self.layout["S"][name]
        return self.st[:, at:at + size]

    def work(self, name: str, size: int) -> np.ndarray:
        at = self.layout["W"][name]
        return self.ws[:, at:at + size]

    def count(self, name: str) -> np.ndarray:
        """NCON, NEFC, NLIMIT, NITER, FLAGS or NCCD of every world after the last tick."""
        return self.wi[:, self.layout["WI"][name]]

    def contacts(self, w: int) -> list[dict]:
        """World w's contacts after the last tick: geoms, depth, position, frame (normal first), friction and rows."""
        s, W, WI = self.sizes, self.layout["W"], self.layout["WI"]
        n = int(self.wi[w, WI["NCON"]])
        con = self.ws[w, W["CON"]:W["CON"] + n * s["CON_SIZE"]].reshape(n, s["CON_SIZE"]).astype(np.float64)
        ci = self.wi[w, WI["CON"]:WI["CON"] + n * s["CON_ISIZE"]].reshape(n, s["CON_ISIZE"])
        out = []
        for i in range(n):
            g1, g2, condim, kind = (int(x) for x in self._pairs[ci[i, 0]])
            out.append({"pair": int(ci[i, 0]), "geom": (g1, g2), "kind": kind, "dist": con[i, 0], "pos": con[i, 1:4],
                        "frame": con[i, 4:13], "mu": con[i, 13], "friction": con[i, 14:17], "dim": int(ci[i, 3]),
                        "row": int(ci[i, 4])})
        return out


class CpuEngine(_Engine):
    """Worlds stepped one after another on the CPU, in double (default) or float.
    The arrays are (worlds, size) numpy arrays that the engine reads and writes in place."""

    def __init__(self, build: Build, params: np.ndarray, double: bool = True):
        self.layout, self.sizes, s = build.layout, build.sizes, build.sizes
        self.lib = ctypes.CDLL(str(build.path / ("libmjm_f64.dylib" if double else "libmjm_f32.dylib")))
        self.real = np.float64 if double else np.float32
        self.n = n = len(params)
        self.mf = np.load(build.path / "mf.npy").astype(self.real)
        self.mi = np.load(build.path / "mi.npy").astype(np.int32)
        self.wp = np.ascontiguousarray(params, dtype=self.real)
        self.st = np.zeros((n, s["NST"]), self.real)
        self.ws = np.zeros((n, s["NWS"]), self.real)
        self.wi = np.zeros((n, s["NWI"]), np.int32)
        self._pairs = build.pairs()
        self.lib.mjm_run.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3
        self.lib.mjm_eval.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] + [ctypes.c_void_p] * 3

    def run(self, ticks: int = 1, stage: int = 7) -> None:
        """`ticks` ticks of every world. A stage below 7 stops each tick after it: 1 kinematics, 2 mass matrix,
        3 collision, 4 smooth forces, 5 constraint rows, 6 solver (7 integrates)."""
        self.lib.mjm_run(_ptr(self.mf), _ptr(self.mi), _ptr(self.wp), _ptr(self.st), _ptr(self.ws), _ptr(self.wi), self.n,
                         ticks, stage)

    def cost(self, qacc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The solver's cost and its gradient at the given accelerations (after run(stage=5) or later)."""
        qacc = np.ascontiguousarray(qacc, dtype=self.real)
        cost = np.zeros(self.n, self.real)
        grad = np.zeros((self.n, self.sizes["NV"]), self.real)
        self.lib.mjm_eval(_ptr(self.mf), _ptr(self.mi), _ptr(self.wp), _ptr(self.st), _ptr(self.ws), _ptr(self.wi), self.n,
                          _ptr(qacc), _ptr(cost), _ptr(grad))
        return cost, grad


class MetalEngine(_Engine):
    """All worlds stepped together on the GPU, in float. The arrays are the GPU's own shared memory."""

    def __init__(self, build: Build, params: np.ndarray):
        self.layout, self.sizes, s = build.layout, build.sizes, build.sizes
        self.lib = lib = ctypes.CDLL(str(build.path / "libmjm_metal.dylib"))
        lib.mjm_metal_create.restype = ctypes.c_void_p
        lib.mjm_metal_create.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_long, ctypes.c_void_p, ctypes.c_long,
                                         ctypes.c_int] + [ctypes.c_long] * 4
        lib.mjm_metal_error.restype = ctypes.c_char_p
        lib.mjm_metal_error.argtypes = [ctypes.c_void_p]
        lib.mjm_metal_buffer.restype = ctypes.c_void_p
        lib.mjm_metal_buffer.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.mjm_metal_run.restype = ctypes.c_double
        lib.mjm_metal_run.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 4
        lib.mjm_metal_destroy.argtypes = [ctypes.c_void_p]
        self.n = n = len(params)
        mf = np.fromfile(build.path / "mf.bin", np.float32)
        mi = np.fromfile(build.path / "mi.bin", np.int32)
        self.handle = lib.mjm_metal_create(str(build.path / "mjm_engine.metallib").encode(), _ptr(mf), mf.nbytes, _ptr(mi),
                                           mi.nbytes, n, 4 * s["NP"], 4 * s["NST"], 4 * s["NWS"], 4 * s["NWI"])
        self._check()

        def view(which, size, ctype, dtype):
            ptr = ctypes.cast(lib.mjm_metal_buffer(self.handle, which), ctypes.POINTER(ctype))
            return np.ctypeslib.as_array(ptr, shape=(n * size,)).view(dtype).reshape(n, size)

        self.wp = view(2, s["NP"], ctypes.c_float, np.float32)
        self.st = view(3, s["NST"], ctypes.c_float, np.float32)
        self.ws = view(4, s["NWS"], ctypes.c_float, np.float32)
        self.wi = view(5, s["NWI"], ctypes.c_int32, np.int32)
        self.wp[:] = params
        self._pairs = build.pairs()

    def _check(self) -> None:
        message = self.lib.mjm_metal_error(self.handle).decode()
        if message:
            raise RuntimeError(f"Metal engine: {message}")

    def run(self, ticks: int = 1, stage: int = 7, repeats: int = 1) -> float:
        """As CpuEngine.run, for all worlds at once, `repeats` times. Returns the GPU's time in seconds."""
        seconds = self.lib.mjm_metal_run(self.handle, ticks, repeats, stage, 1)
        if seconds < 0:
            self._check()
        return seconds

    def close(self) -> None:
        if self.handle:
            self.lib.mjm_metal_destroy(self.handle)
            self.handle = None


class _Arrays(ctypes.Structure):  # MjtArrays in testlib/mjm_task_cpu.cpp
    _fields_ = [(name, ctypes.c_void_p) for name in ("mf", "mi", "wp", "st", "ws", "wi", "ts", "ti", "out", "robot", "bank")]
    _fields_ += [("nbank", ctypes.c_int), ("evaluation", ctypes.c_int)]


class CpuTask:
    """The task on the CPU in float, robot after robot, as the GPU runs it. printf in the task's hooks prints here.
    Robot k gets world k of the build's randomized worlds (the nominal world in evaluation), as in training."""

    def __init__(self, build: Build, robots: int = 1, evaluation: bool = False):
        L, s = build.task_layout, build.sizes
        self.layout = L
        self.lib = ctypes.CDLL(str(build.path / "libmjt_f32.dylib"))
        prefix = ("world_nominal", "robot_nominal") if evaluation else ("worlds", "robots")
        worlds = np.fromfile(build.path / f"{prefix[0]}.bin", np.float32).reshape(-1, s["NP"])
        values = np.fromfile(build.path / f"{prefix[1]}.bin", np.float32).reshape(len(worlds), L["nrobot"])
        pick = np.arange(robots) % len(worlds)
        self.n = robots
        self.mf = np.fromfile(build.path / "mf.bin", np.float32)
        self.mi = np.fromfile(build.path / "mi.bin", np.int32)
        self.wp = np.ascontiguousarray(worlds[pick])
        self.robot = np.ascontiguousarray(values[pick]) if L["nrobot"] else np.zeros((robots, 1), np.float32)
        self.bank = np.fromfile(build.path / "bank.bin", np.float32)
        self.st = np.zeros((robots, s["NST"]), np.float32)
        self.ws = np.zeros((robots, s["NWS"]), np.float32)
        self.wi = np.zeros((robots, s["NWI"]), np.int32)
        self.ts = np.zeros((robots, max(L["nts"], 1)), np.float32)
        self.ti = np.zeros((robots, max(L["nti"], 1)), np.int32)
        self.out = np.zeros((robots, L["nout"]), np.float32)
        self.obs = np.zeros((robots, L["ncritic"]), np.float32)
        self.arrays = _Arrays(*(a.ctypes.data for a in (self.mf, self.mi, self.wp, self.st, self.ws, self.wi, self.ts, self.ti,
                                                         self.out, self.robot, self.bank)),
                              len(self.bank) // s["NQ"], int(evaluation))
        self.lib.mjt_cpu_start.argtypes = [ctypes.POINTER(_Arrays), ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_int]
        self.lib.mjt_cpu_step.argtypes = [ctypes.POINTER(_Arrays), ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]

    def start(self, seed: int = 1, random_age: bool = False) -> np.ndarray:
        """Every robot's first episode. Returns the observations (robots x critic inputs; the actor sees the first nobs)."""
        self.lib.mjt_cpu_start(ctypes.byref(self.arrays), self.n, _ptr(self.obs), seed, int(random_age))
        return self.obs.copy()

    def step(self, action: np.ndarray) -> np.ndarray:
        """One policy step of every robot. Returns the next observations. self.out holds each robot's record."""
        action = np.ascontiguousarray(np.broadcast_to(action, (self.n, self.layout["nact"])), dtype=np.float32)
        self.lib.mjt_cpu_step(ctypes.byref(self.arrays), self.n, _ptr(action), _ptr(self.obs))
        return self.obs.copy()

    def record(self, k: int = 0) -> dict:
        """Robot k's record of the last step, by name."""
        L, r = self.layout, self.out[k]
        o = L["out"]
        return {"reward": float(r[o["REWARD"]]), "done": bool(r[o["DONE"]]), "timeout": bool(r[o["TIMEOUT"]]),
                "failed": bool(r[o["FAILED"]]), "broken": bool(r[o["BROKEN"]]), "good": bool(r[o["GOOD"]]),
                "terms": {name: float(r[o["TERMS"] + i]) for i, name in enumerate(L["rewards"])},
                "metrics": {m["name"]: float(r[o["METRICS"] + i]) for i, m in enumerate(L["metrics"])},
                "target": r[o["TARGET"]:o["TARGET"] + 3].copy(), "actual": r[o["ACTUAL"]:o["ACTUAL"] + 3].copy(),
                "solver_iterations": float(r[o["SOLVER_ITERATIONS"]])}
