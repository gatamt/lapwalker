"""Checks the engine against MuJoCo on random states of your robot, stage by stage.

    python tests/check_physics.py build/<task> [--states 300] [--float] [--seed 0]

Each state is a random pose with the robot's lowest point a little below the floor (every fifth state is
lifted clear of it), random joint angles inside their limits, random velocities and random joint torques.
For every state the engine (the CPU build, in double unless --float) and MuJoCo compute one tick. The test
prints the largest difference at each stage, relative to 1 + the largest value:

  kinematics      body positions and orientations
  mass matrix     M
  smooth forces   bias forces, the forces without constraints and the acceleration they give
  contacts        for every kind of shape pair: count, depth, position and normal against MuJoCo's own contacts
  solver          the acceleration with constraints against the exact minimum of the same problem
  integration     position and velocity after the tick, MuJoCo given the engine's constraint forces

Floor contacts of meshes follow MuJoCo Warp's rule (at most 3 points), not MuJoCo C's. The test counts how
often both choose the same points and always compares the deepest one. The solver and the integrator are
checked with the engine's own contacts given to MuJoCo, so they are checked exactly whatever the contacts are.

Both solvers minimize the same convex cost with Newton's method but stop differently: MuJoCo when an
iteration improved the cost by less than the tolerance, the engine when Newton's step promises less than
that. The exact minimum is MuJoCo's answer at a tolerance of 1e-12. The test also prints how far MuJoCo
itself is from it at the model's own tolerance.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from compile_model import mix_pair  # noqa: E402
from engine import Build, CpuEngine  # noqa: E402

PLANE, CYLINDER, MESH = 0, 5, 7
SHAPE = {PLANE: "floor", CYLINDER: "cylinder", MESH: "mesh"}
D = mujoco.mjtDisableBit


def lowest_point(m, d, g: int) -> float:
    """The lowest height of a colliding geom at the current pose."""
    rot = d.geom_xmat[g].reshape(3, 3)
    if m.geom_type[g] == MESH:
        mesh = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
        return float((d.geom_xpos[g][2] + v @ rot[2]).min())
    r, h = m.geom_size[g][:2]
    axis_z = rot[2, 2]
    return float(d.geom_xpos[g][2] - h * abs(axis_z) - r * np.sqrt(max(0.0, 1 - axis_z * axis_z)))


def random_states(m, build: Build, count: int, rng) -> list:
    """(qpos, qvel, qfrc) of `count` random states."""
    L = build.layout
    d = mujoco.MjData(m)
    home = np.array(L["home"])
    lower, upper = np.array(L["joint_lower"]), np.array(L["joint_upper"])
    floor_geoms = sorted({int(p[1]) for p in build.pairs() if p[0] == L["plane"]})
    torque = 0.05 * m.body_subtreemass[1] * np.linalg.norm(m.opt.gravity) * max(m.stat.extent, 0.1)
    speed = np.r_[np.full(3, 0.5), np.full(m.nv - 3, 2.0)]
    states = []
    for k in range(count):
        q = home.copy()
        q[7:] = rng.uniform(lower, upper)
        if k % 2:  # any orientation
            quat = rng.normal(size=4)
        else:  # near upright
            axis = rng.normal(size=3)
            angle = rng.uniform(0, 0.4)
            quat = np.r_[np.cos(angle / 2), np.sin(angle / 2) * axis / np.linalg.norm(axis)]
        q[3:7] = quat / np.linalg.norm(quat)
        q[:2] = rng.uniform(-1, 1, 2)
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        low = min(lowest_point(m, d, g) for g in floor_geoms)
        q[2] -= low + (rng.uniform(0, 0.004) if k % 5 else -rng.uniform(0.01, 0.05))
        qvel = rng.normal(size=m.nv) * speed
        qfrc = np.r_[np.zeros(6), rng.normal(size=m.nv - 6) * torque]
        states.append((q, qvel, qfrc))
    return states


def kind_of(m, g1: int, g2: int) -> str:
    a, b = sorted((int(m.geom_type[g1]), int(m.geom_type[g2])))
    return f"{SHAPE[a]}-{SHAPE[b]}"


def mujoco_contacts(m, d, multiccd: bool) -> dict:
    """MuJoCo's own contacts at the current pose, by geom pair: (depth, position, normal)."""
    saved = int(m.opt.disableflags)
    m.opt.disableflags = saved | (0 if multiccd else int(D.mjDSBL_MULTICCD))
    try:
        mujoco.mj_collision(m, d)
    finally:
        m.opt.disableflags = saved
    out = defaultdict(list)
    for i in range(d.ncon):
        c = d.contact[i]
        if c.dist < 0:
            out[(int(c.geom[0]), int(c.geom[1]))].append((float(c.dist), np.array(c.pos), np.array(c.frame[:3])))
    return out


def inject(m, d, contacts: list) -> None:
    """Gives MuJoCo the engine's contacts in place of its own and solves the constraint problem again."""
    d.ncon = 0
    for c in contacts:
        g1, g2 = c["geom"]
        _, solref, solimp = mix_pair(m, g1, g2)
        f = np.maximum(m.geom_friction[g1], m.geom_friction[g2])
        con = mujoco.MjContact()
        con.dist, con.includemargin, con.dim, con.exclude = c["dist"], 0.0, c["dim"], 0
        con.pos[:], con.frame[:] = c["pos"], c["frame"]
        con.friction[:] = [f[0], f[0], f[1], f[2], f[2]]
        con.solref[:], con.solreffriction[:], con.solimp[:] = solref, 0.0, solimp
        con.geom[:], con.flex[:], con.elem[:], con.vert[:] = (g1, g2), -1, -1, -1
        if mujoco.mj_addContact(m, d, con):
            raise SystemExit("MuJoCo's contact buffer is full: raise nconmax in the model")
    mujoco.mj_makeConstraint(m, d)
    mujoco.mj_projectConstraint(m, d)
    mujoco.mj_referenceConstraint(m, d)
    mujoco.mj_fwdConstraint(m, d)


def paired(ref: list, mine: list):
    """Every point of `mine` with the nearest point of `ref`: depth difference, normal angle (deg), distance."""
    pr, pm = np.array([x[1] for x in ref]), np.array([x[1] for x in mine])
    dist = np.linalg.norm(pr[:, None] - pm[None], axis=2)
    for j in range(len(mine)):
        i = int(dist[:, j].argmin())
        angle = np.degrees(np.arccos(np.clip(np.dot(ref[i][2], mine[j][2]), -1, 1)))
        yield abs(ref[i][0] - mine[j][0]), angle, dist[i, j]


class Contacts:
    """Contacts of one kind of shape pair: the engine against MuJoCo."""

    def __init__(self):
        self.pairs = self.missing = self.extra = self.other_count = self.same_points = self.other_points = 0
        self.lone_depth = 0.0  # the deepest contact only one side has
        self.depth, self.position, self.angle, self.deepest = [], [], [], []

    def add(self, ref: list, mine: list) -> None:
        if not mine or not ref:
            self.missing += not mine
            self.extra += not ref
            self.lone_depth = max(self.lone_depth, -min(x[0] for x in (ref or mine)))
            return
        self.pairs += 1
        self.deepest.append(abs(min(x[0] for x in ref) - min(x[0] for x in mine)))
        if len(ref) != len(mine):
            self.other_count += 1
            return
        found = list(paired(ref, mine))
        if not all(dp < 1e-6 for _, _, dp in found):
            self.other_points += 1  # as many points, but not at the same places
        else:
            self.same_points += 1
            for dd, angle, dp in found:
                self.depth.append(dd)
                self.angle.append(angle)
                self.position.append(dp)

    def line(self) -> str:
        text = (f"{self.pairs} touching pairs, only MuJoCo {self.missing}, only the engine {self.extra}"
                + (f" (deepest of those {self.lone_depth * 1e6:.2f} um)" if self.missing + self.extra else ""))
        if self.pairs:
            text += (f"; same points {self.same_points}, other points {self.other_points}, "
                     f"another number of points {self.other_count}; "
                     f"deepest point differs by at most {max(self.deepest):.1e} m")
        if self.depth:
            text += (f"; same points: depth {max(self.depth):.1e} m, position {max(self.position):.1e} m, "
                     f"normal {max(self.angle):.2e} deg")
        return text


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the engine against MuJoCo on random states.")
    parser.add_argument("build", help="a build folder made by tools/build.py")
    parser.add_argument("--states", type=int, default=300)
    parser.add_argument("--float", action="store_true", help="check the float build (the GPU's arithmetic)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    build = Build(args.build)
    m = build.model()
    m.opt.disableflags |= int(D.mjDSBL_ISLAND) | int(D.mjDSBL_ACTUATION)  # the engine solves one problem and has no actuators
    d = mujoco.MjData(m)
    s, nb, nv = build.sizes, m.nbody, m.nv
    states = random_states(m, build, args.states, np.random.default_rng(args.seed))
    eng = CpuEngine(build, build.params(m, len(states)), double=not args.float)
    for k, (q, v, f) in enumerate(states):
        eng.state("QPOS")[k], eng.state("QVEL")[k], eng.state("QFRC")[k] = q, v, f
    eng.state("QACC_WS")[:] = 0
    eng.run(ticks=1)
    multiccd = bool(s["MULTICCD"])

    worst = defaultdict(float)
    contacts = defaultdict(Contacts)
    rows_differ = 0

    def note(stage, mine, ref):
        ref = np.asarray(ref, dtype=np.float64).reshape(-1)
        err = np.abs(np.asarray(mine, dtype=np.float64).reshape(-1) - ref).max() / (1 + np.abs(ref).max())
        worst[stage] = max(worst[stage], float(err))

    full = np.zeros((nv, nv))
    unit = np.eye(nv)
    for k, (q, v, f) in enumerate(states):
        d.qpos[:], d.qvel[:], d.qfrc_applied[:], d.qacc_warmstart[:] = q, v, f, 0
        mujoco.mj_forward(m, d)
        for i in range(nv):
            mujoco.mj_mulM(m, d, full[i], unit[i])
        note("kinematics", np.r_[eng.work("XPOS", 3 * nb)[k, 3:], eng.work("XMAT", 9 * nb)[k, 9:]],
             np.r_[d.xpos[1:].reshape(-1), d.xmat[1:].reshape(-1)])
        note("mass matrix", eng.work("M", nv * nv)[k], full)
        note("smooth forces", np.r_[eng.work("BIAS", nv)[k], eng.work("QFRC_SMOOTH", nv)[k], eng.work("QACC_SMOOTH", nv)[k]],
             np.r_[d.qfrc_bias, d.qfrc_smooth, d.qacc_smooth])

        mine = eng.contacts(k)
        engine_pairs = defaultdict(list)
        for c in mine:
            engine_pairs[c["geom"]].append((c["dist"], c["pos"], c["frame"][:3]))
        theirs = {True: mujoco_contacts(m, d, multiccd), False: mujoco_contacts(m, d, False)}
        for g in set(engine_pairs) | set(theirs[True]) | set(theirs[False]):
            kind = kind_of(m, *g)
            # a pair with a cylinder gets one point in the engine, so MuJoCo is asked without multiccd there
            ref = theirs[multiccd and kind == "mesh-mesh"].get(g, [])
            contacts[kind].add(ref, engine_pairs.get(g, []))

        inject(m, d, mine)
        rows_differ += int(d.nefc != eng.count("NEFC")[k])
        at_tolerance = d.qacc.copy()
        saved = m.opt.tolerance, m.opt.iterations, m.opt.ls_iterations
        m.opt.tolerance, m.opt.iterations, m.opt.ls_iterations = 1e-12, 200, 100
        mujoco.mj_fwdConstraint(m, d)
        m.opt.tolerance, m.opt.iterations, m.opt.ls_iterations = saved
        note("solver", eng.work("QACC", nv)[k], d.qacc)
        note("MuJoCo itself", at_tolerance, d.qacc)
        d.qfrc_constraint[:] = eng.work("QFRC_CON", nv)[k]
        mujoco.mj_implicit(m, d)
        note("integration", np.r_[eng.state("QPOS")[k], eng.state("QVEL")[k]], np.r_[d.qpos, d.qvel])

    double = not args.float
    limits = {"kinematics": 1e-12, "mass matrix": 1e-12, "smooth forces": 1e-10, "solver": 1e-6, "integration": 1e-12}
    if not double:
        limits = {name: 1e-4 for name in limits}
    print(f"{len(states)} random states, {'double' if double else 'float'} build, multiccd {'on' if multiccd else 'off'}; "
          "largest difference relative to 1 + the largest value:")
    failed = []
    for stage, limit in limits.items():
        ok = worst[stage] <= limit
        failed += [] if ok else [stage]
        print(f"  {stage:14s} {worst[stage]:.1e}   {'ok' if ok else 'ABOVE'} (limit {limit:g})")
        if stage == "solver":
            print(f"  {'':14s} (MuJoCo at the model's tolerance {m.opt.tolerance:g}: {worst['MuJoCo itself']:.1e} from the minimum)")
    print(f"  constraint rows: another count than MuJoCo's in {rows_differ} states")
    failed += ["constraint rows"] if rows_differ else []
    print("contacts against MuJoCo's own:")
    for kind in sorted(contacts):
        print(f"  {kind}: {contacts[kind].line()}")
    # contacts a few micrometres deep can appear on one side only: GJK and EPA stop at a tolerance
    lone = max((c.lone_depth for c in contacts.values()), default=0.0)
    if lone > (1e-5 if double else 1e-4):
        failed.append("contacts")
    print("PASSED" if not failed else "FAILED: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
