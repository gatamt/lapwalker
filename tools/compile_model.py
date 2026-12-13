"""Turn a MuJoCo model into the tables of the Metal engine.

The engine runs MuJoCo's own forward dynamics (same model, same contact law, same solver problem) for one
class of models: a single free-floating tree of hinge joints whose colliding shapes are one floor plane,
cylinders and convex meshes. `model_problems` lists everything in a model that falls outside that class, with
the element's name and what to change, so a model that compiles is a model the engine simulates fully.

Output of `compile_model`:
  header  C text: sizes, small tree tables and the offsets of every table below
  mf, mi  the model's shared tables (floats, ints), the same for every world
  layout  the same offsets as a dict, for Python
`world_params` gives the numbers that differ from world to world (mass, centre of mass, inertia, friction and
what MuJoCo derives from them).

Run it on its own to check a model:   python tools/compile_model.py robot.xml
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import mujoco
import numpy as np

JNT_NONE, JNT_FREE, JNT_HINGE = 0, 1, 2
KIND_PLANE_CYLINDER, KIND_PLANE_MESH, KIND_CONVEX = 0, 1, 2
# MuJoCo's enums as plain ints: numpy integers do not compare equal to the binding's enum objects
PLANE, CYLINDER, MESH = (int(mujoco.mjtGeom.mjGEOM_PLANE), int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_MESH))
FREE, HINGE = int(mujoco.mjtJoint.mjJNT_FREE), int(mujoco.mjtJoint.mjJNT_HINGE)
MINVAL = 1e-15  # mjMINVAL
MINIMP, MAXIMP = 1e-4, 0.9999  # mjMINIMP, mjMAXIMP
D = mujoco.mjtDisableBit
# disable flags the engine follows: either they change nothing for this model class, or the compiler applies them
ALLOWED_DISABLE = {
    "autoreset": D.mjDSBL_AUTORESET, "sensor": D.mjDSBL_SENSOR, "multiccd": D.mjDSBL_MULTICCD,
    "midphase": D.mjDSBL_MIDPHASE, "island": D.mjDSBL_ISLAND, "actuation": D.mjDSBL_ACTUATION,
    "clampctrl": D.mjDSBL_CLAMPCTRL, "eulerdamp": D.mjDSBL_EULERDAMP, "gravity": D.mjDSBL_GRAVITY,
    "filterparent": D.mjDSBL_FILTERPARENT, "spring": D.mjDSBL_SPRING, "damper": D.mjDSBL_DAMPER,
    "equality": D.mjDSBL_EQUALITY, "frictionloss": D.mjDSBL_FRICTIONLOSS, "limit": D.mjDSBL_LIMIT,
}
ALL_DISABLE = {name.removeprefix("mjDSBL_").lower(): getattr(D, name) for name in dir(D) if name.startswith("mjDSBL_")}
ALL_ENABLE = {name.removeprefix("mjENBL_").lower(): getattr(mujoco.mjtEnableBit, name)
              for name in dir(mujoco.mjtEnableBit) if name.startswith("mjENBL_")}
ALLOWED_ENABLE = {"energy"}


class Unsupported(Exception):
    """The model uses something the engine does not simulate. The message lists every problem found."""


def load_model(path, notes: list | None = None) -> mujoco.MjModel:
    """A model from an MJCF file or a compiled .mjb file.

    Bodies without a joint are merged into their parents (MuJoCo's fusestatic), which leaves the physics unchanged.
    Every tool loads models through this function, so they all see the same bodies.
    """
    path = Path(path)
    if path.suffix == ".mjb":
        return mujoco.MjModel.from_binary_path(str(path))
    spec = mujoco.MjSpec.from_file(str(path))
    before = spec.compile().nbody
    spec.compiler.fusestatic = True
    model = spec.compile()
    if notes is not None and model.nbody < before:
        notes.append(f"{before - model.nbody} body(ies) without a joint merged into their parents")
    return model


def disabled(m, flag) -> bool:
    return bool(int(m.opt.disableflags) & int(flag))


def label(m, kind: str, index: int) -> str:
    """'geom "foot"' or 'geom 3' when the element has no name."""
    obj = {"body": mujoco.mjtObj.mjOBJ_BODY, "joint": mujoco.mjtObj.mjOBJ_JOINT, "geom": mujoco.mjtObj.mjOBJ_GEOM,
           "actuator": mujoco.mjtObj.mjOBJ_ACTUATOR, "mesh": mujoco.mjtObj.mjOBJ_MESH}[kind]
    name = mujoco.mj_id2name(m, obj, int(index))
    return f'{kind} "{name}"' if name else f"{kind} {index}"


def c_name(text: str) -> str:
    """A name as a C identifier: upper case, anything else than letters and digits becomes '_'."""
    return re.sub(r"[^A-Za-z0-9]", "_", text).upper()


class Table:
    """A flat array built from named pieces; remembers where each piece starts."""

    def __init__(self, dtype):
        self.dtype, self.parts, self.offsets, self.size = dtype, [], {}, 0

    def add(self, name: str, values) -> None:
        a = np.asarray(values, dtype=self.dtype).reshape(-1)
        self.offsets[name] = self.size
        self.parts.append(a)
        self.size += a.size

    def array(self) -> np.ndarray:
        return np.concatenate(self.parts) if self.parts else np.zeros(0, self.dtype)


def layout(pieces: list[tuple[str, int]]) -> tuple[dict[str, int], int]:
    """Offsets of consecutive pieces and the total size."""
    offsets, at = {}, 0
    for name, size in pieces:
        offsets[name] = at
        at += size
    return offsets, at


def quat2mat(q) -> np.ndarray:
    out = np.zeros(9)
    mujoco.mju_quat2Mat(out, np.asarray(q, dtype=np.float64))
    return out


def clamp_solimp(s) -> np.ndarray:
    """getsolparam's limits on solimp."""
    s = np.array(s, dtype=np.float64)
    s[0] = min(MAXIMP, max(MINIMP, s[0]))
    s[1] = min(MAXIMP, max(MINIMP, s[1]))
    s[2] = max(0.0, s[2])
    s[3] = min(MAXIMP, max(MINIMP, s[3]))
    s[4] = max(1.0, s[4])
    return s


def stiffness_damping(m, solref, solimp) -> tuple[float, float]:
    """K and B of a constraint row (mj_makeImpedance), standard solref format only."""
    if not (solref[0] > 0 and solref[1] > 0):
        raise Unsupported("solref in direct format (negative values)")
    timeconst = max(float(solref[0]), 2 * m.opt.timestep)
    dmax = solimp[1]
    k = 1 / max(MINVAL, dmax * dmax * timeconst * timeconst * solref[1] * solref[1])
    b = 2 / max(MINVAL, dmax * timeconst)
    return k, b


def mix_pair(m, g1: int, g2: int):
    """Contact parameters of a geom pair (mj_contactParam), friction left to the world."""
    s1, s2 = m.geom_solmix[g1], m.geom_solmix[g2]
    mix = s1 / (s1 + s2)
    r1, r2 = m.geom_solref[g1], m.geom_solref[g2]
    solref = mix * r1 + (1 - mix) * r2
    solimp = clamp_solimp(mix * m.geom_solimp[g1] + (1 - mix) * m.geom_solimp[g2])
    condim = int(max(m.geom_condim[g1], m.geom_condim[g2]))
    return condim, solref, solimp


def colliding_pairs(m) -> list[tuple[int, int]]:
    """Every geom pair that passes MuJoCo's filters, lower geom number first."""
    return [(g1, g2) for g1 in range(m.ngeom) for g2 in range(g1 + 1, m.ngeom) if collides(m, g1, g2)]


def model_problems(m) -> list[str]:
    """Everything in the model outside the engine's model class: one line each, naming the element and the fix."""
    opt, out = m.opt, []

    def add(text):
        if text not in out:
            out.append(text)

    names = {int(v): k for k, v in vars(mujoco.mjtIntegrator).items() if k.startswith("mjINT_")}
    if int(opt.integrator) != int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST):
        add(f'option: integrator is {names.get(int(opt.integrator), opt.integrator)}. Set <option integrator="implicitfast"/>.')
    if int(opt.cone) != int(mujoco.mjtCone.mjCONE_ELLIPTIC):
        add('option: the friction cone is pyramidal. Set <option cone="elliptic"/>.')
    if int(opt.solver) != int(mujoco.mjtSolver.mjSOL_NEWTON):
        add('option: the solver is not Newton. Set <option solver="Newton"/>.')
    if opt.noslip_iterations:
        add("option: noslip_iterations is set. Remove it, the noslip solver is not supported.")
    for name, bit in ALL_ENABLE.items():
        if int(opt.enableflags) & int(bit) and name not in ALLOWED_ENABLE:
            add(f'option: the enable flag "{name}" is on. Remove it.')
    for name, bit in ALL_DISABLE.items():
        if disabled(m, bit) and name not in ALLOWED_DISABLE:
            add(f'option: the disable flag "{name}" is on. Remove it.')
    if opt.density or opt.viscosity:
        add("option: density or viscosity is set (fluid forces). Remove them.")
    if m.ntendon:
        add(f"model: {m.ntendon} tendon(s). Tendons are not supported.")
    if m.neq and not disabled(m, D.mjDSBL_EQUALITY):
        add(f'model: {m.neq} equality constraint(s). Remove them or set <flag equality="disable"/>.')
    if m.nflex:
        add("model: flexes are not supported.")
    if m.nmocap:
        add("model: mocap bodies are not supported.")
    if m.npair:
        add("model: explicit contact pairs (<contact><pair>) are not supported. Use contype and conaffinity instead.")
    if m.nv > 31:
        add(f"model: {m.nv} degrees of freedom. At most 31 are supported.")
    if opt.ccd_iterations > 1000:
        add(f"option: ccd_iterations is {opt.ccd_iterations}. At most 1000 are supported.")

    # the tree: one free root body, every other body exactly one hinge
    roots = sorted({int(r) for r in m.body_rootid[1:]})
    if m.nbody < 2:
        add("model: no moving body. Add the robot as a body with a <freejoint/> under <worldbody>.")
    elif len(roots) > 1:
        add(f"model: {len(roots)} separate bodies under <worldbody> ({', '.join(label(m, 'body', r) for r in roots)}). "
            "The engine simulates one robot: put everything under one root body.")
    elif m.nbody == 2:
        add("model: no hinge. The engine needs at least one hinge joint below the root body.")
    for b in range(1, m.nbody):
        count = int(m.body_jntnum[b])
        if count == 0:
            add(f"{label(m, 'body', b)}: no joint. Bodies without a joint are merged into their parent unless "
                "something refers to them (a sensor, a camera, an exclude). Remove the reference or merge it yourself.")
        elif count > 1:
            add(f"{label(m, 'body', b)}: {count} joints. Give each hinge its own body.")
        else:
            j = int(m.body_jntadr[b])
            kind = int(m.jnt_type[j])
            if b == 1 and kind != FREE:
                add(f"{label(m, 'body', b)}: the root body needs a free joint (<freejoint/>). Fixed-base robots are not supported.")
            if b > 1 and kind != HINGE:
                add(f"{label(m, 'joint', j)}: only hinge joints are supported below the root body.")
    for j in range(m.njnt):
        if m.jnt_stiffness[j] and not disabled(m, D.mjDSBL_SPRING):
            add(f"{label(m, 'joint', j)}: stiffness is set. Joint springs are not supported: remove it.")
        if np.any(m.jnt_margin[j]):
            add(f"{label(m, 'joint', j)}: margin is set. Remove it.")
        if m.jnt_limited[j] and not (m.jnt_solref[j][0] > 0 and m.jnt_solref[j][1] > 0):
            add(f"{label(m, 'joint', j)}: solreflimit uses the direct format (negative numbers). Use positive timeconst and dampratio.")
    for d in range(m.nv):
        j = int(m.dof_jntid[d])
        if m.dof_damping[d] and not disabled(m, D.mjDSBL_DAMPER):
            add(f"{label(m, 'joint', j)}: damping is set. Joint damping is not supported: remove it and damp in your control hook.")
        if m.dof_frictionloss[d] and not (m.dof_solref[d][0] > 0 and m.dof_solref[d][1] > 0):
            add(f"{label(m, 'joint', j)}: solreffriction uses the direct format (negative numbers).")
    for b in range(1, m.nbody):
        if m.body_gravcomp[b]:
            add(f"{label(m, 'body', b)}: gravcomp is set. Gravity compensation is not supported.")

    # shapes: one floor plane, cylinders and convex meshes; shapes that never collide are free to be anything
    pairs = colliding_pairs(m)
    colliding = sorted({g for pair in pairs for g in pair})
    floors = [g for g in colliding if int(m.geom_type[g]) == PLANE]
    if len(floors) != 1:
        add(f"model: {len(floors)} floor planes that can collide. Exactly one is needed: a plane geom in <worldbody>.")
    for g in colliding:
        kind, body = int(m.geom_type[g]), int(m.geom_bodyid[g])
        if kind == PLANE:
            if body != 0:
                add(f"{label(m, 'geom', g)}: a plane on a moving body. Planes must be fixed to the world.")
        elif kind not in (CYLINDER, MESH):
            typename = mujoco.mjtGeom(kind).name.removeprefix("mjGEOM_").lower()
            add(f"{label(m, 'geom', g)}: a {typename} that can collide. Only cylinders and convex meshes collide here. "
                'Use one of those, or set contype="0" conaffinity="0" to keep it for looks.')
        elif body == 0:
            add(f"{label(m, 'geom', g)}: fixed to the world and can collide. Only the floor plane may be fixed.")
        if m.geom_margin[g] or m.geom_gap[g]:
            add(f"{label(m, 'geom', g)}: margin or gap is set. Remove them.")
        if not m.geom_solmix[g] >= MINVAL:
            add(f"{label(m, 'geom', g)}: solmix is 0. Use a positive solmix.")
        if not (m.geom_solref[g][0] > 0 and m.geom_solref[g][1] > 0):
            add(f"{label(m, 'geom', g)}: solref uses the direct format (negative numbers). Use positive timeconst and dampratio.")
    for g1, g2 in pairs:
        if m.geom_priority[g1] != m.geom_priority[g2]:
            add(f"{label(m, 'geom', g1)} and {label(m, 'geom', g2)}: different contact priority. Give them the same priority.")
        condim = int(max(m.geom_condim[g1], m.geom_condim[g2]))
        if condim not in (3, 4):
            worst = g1 if m.geom_condim[g1] == condim else g2
            add(f'{label(m, "geom", worst)}: condim {condim}. Use condim="3" or condim="4".')
    return out


def model_notes(m) -> list[str]:
    """Things the engine handles differently from a plain MuJoCo run, worth saying when a model compiles."""
    notes = []
    if m.nu:
        notes.append(f"the model's {m.nu} actuator(s) are not used: the task's control hook writes the joint torques")
    if not disabled(m, D.mjDSBL_MULTICCD):
        cylinder_pairs = [(g1, g2) for g1, g2 in colliding_pairs(m) if PLANE not in (int(m.geom_type[g1]), int(m.geom_type[g2]))
                          and CYLINDER in (int(m.geom_type[g1]), int(m.geom_type[g2]))]
        if cylinder_pairs:
            notes.append(f"multiccd is on, and {len(cylinder_pairs)} pair(s) of shapes with a cylinder can touch. The engine gives "
                         "such a pair one contact point where MuJoCo gives several. Turn multiccd off to match MuJoCo exactly")
    return notes


def check_model(m) -> None:
    problems = model_problems(m)
    if problems:
        raise Unsupported("the model uses things the engine does not support:\n  " + "\n  ".join(problems))


def collides(m, g1: int, g2: int) -> bool:
    """MuJoCo's filters for a geom pair: bit masks, same body, parent and child, exclude list."""
    b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
    if b1 == b2:
        return False
    if not ((m.geom_contype[g1] & m.geom_conaffinity[g2]) or (m.geom_contype[g2] & m.geom_conaffinity[g1])):
        return False
    w1, w2 = int(m.body_weldid[b1]), int(m.body_weldid[b2])
    if w1 == w2:
        return False
    parent_filter = not disabled(m, D.mjDSBL_FILTERPARENT)
    if parent_filter and w1 and w2 and (m.body_weldid[m.body_parentid[w1]] == w2 or m.body_weldid[m.body_parentid[w2]] == w1):
        return False
    lo, hi = min(b1, b2), max(b1, b2)
    return ((lo << 16) + hi) not in set(int(s) for s in m.exclude_signature)


def home_qpos(m) -> np.ndarray:
    """The pose named "home" in the model's keyframes, or the model's reference pose qpos0."""
    for k in range(m.nkey):
        if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_KEY, k) == "home":
            return np.array(m.key_qpos[k], dtype=np.float64)
    return np.array(m.qpos0, dtype=np.float64)


def compile_model(m, maxcon: int = 48) -> dict:
    """The engine's tables for model m. maxcon is the most contacts a world keeps in one tick."""
    check_model(m)
    nb, nv, nq, ng = m.nbody, m.nv, m.nq, m.ngeom
    nj = nb - 2  # hinges: body b > 1 carries hinge b - 2, at qpos 7 + j and dof 6 + j

    # ---- tree
    jnt = [-1] + [int(m.body_jntadr[b]) for b in range(1, nb)]
    body_jnttype = [JNT_NONE] + [JNT_FREE] + [JNT_HINGE] * (nb - 2)
    body_qposadr = [0] + [int(m.jnt_qposadr[j]) for j in jnt[1:]]
    body_dofadr = [0] + [int(m.jnt_dofadr[j]) for j in jnt[1:]]
    dof_mask = [0] * nb  # the dofs that move a body: its own and its ancestors'
    for b in range(1, nb):
        d = int(m.body_dofadr[b]) + int(m.body_dofnum[b]) - 1
        while d >= 0:
            dof_mask[b] |= 1 << d
            d = int(m.dof_parentid[d])

    F, I = Table(np.float64), Table(np.int32)
    # the root's own frame comes from qpos; its entries here are not read (and would hold where the world stands)
    body_pos, body_quat = np.array(m.body_pos), np.array(m.body_quat)
    body_pos[1], body_quat[1] = 0.0, (1.0, 0.0, 0.0, 0.0)
    F.add("BODY_POS", body_pos)
    F.add("BODY_QUAT", body_quat)
    F.add("BODY_IMAT", [quat2mat(q) for q in m.body_iquat])
    F.add("JNT_POS", [np.zeros(3)] + [m.jnt_pos[j] for j in jnt[1:]])
    F.add("JNT_AXIS", [np.zeros(3)] + [m.jnt_axis[j] for j in jnt[1:]])
    F.add("QPOS0", [0.0, 0.0] + [m.qpos0[m.jnt_qposadr[j]] for j in jnt[2:]])
    F.add("ARMATURE", m.dof_armature)
    F.add("HOME", home_qpos(m))

    # ---- dry friction in the joints: one constraint row each, always present
    floss_dof = [] if disabled(m, D.mjDSBL_FRICTIONLOSS) else [d for d in range(nv) if m.dof_frictionloss[d] > 0]
    fl = []
    for d in floss_dof:
        solimp = clamp_solimp(m.dof_solimp[d])
        _, b = stiffness_damping(m, m.dof_solref[d], solimp)
        flat = solimp[0] == solimp[1] or solimp[2] <= MINVAL
        imp = 0.5 * (solimp[0] + solimp[1]) if flat else solimp[0]  # impedance at position 0
        fl.append([m.dof_frictionloss[d], imp, b])
    F.add("FLOSS", fl)
    I.add("FLOSS_DOF", floss_dof)

    # ---- joint limits
    lim_f, lim_i = [], []
    for j in range(m.njnt):
        if not m.jnt_limited[j] or disabled(m, D.mjDSBL_LIMIT):
            continue
        solimp = clamp_solimp(m.jnt_solimp[j])
        k, b = stiffness_damping(m, m.jnt_solref[j], solimp)
        lim_f.append([m.jnt_range[j, 0], m.jnt_range[j, 1], k, b, *solimp])
        lim_i.append([int(m.jnt_dofadr[j]), int(m.jnt_qposadr[j])])
    F.add("LIMIT", lim_f)
    I.add("LIMIT", lim_i)

    # ---- shapes
    F.add("GEOM_POS", m.geom_pos)
    F.add("GEOM_MAT", [quat2mat(q) for q in m.geom_quat])
    F.add("GEOM_SIZE", m.geom_size)
    F.add("GEOM_RBOUND", m.geom_rbound)
    F.add("GEOM_AABB", m.geom_aabb)  # bounding box in the shape's own frame: centre 3, half sizes 3
    I.add("GEOM_BODY", m.geom_bodyid)
    I.add("GEOM_MESH", m.geom_dataid)
    plane = next(g for pair in colliding_pairs(m) for g in pair if int(m.geom_type[g]) == PLANE)
    plane_mat = quat2mat(m.geom_quat[plane]).reshape(3, 3)
    F.add("PLANE", [*plane_mat[:, 2], *m.geom_pos[plane]])  # normal, a point on it

    # meshes: vertices and MuJoCo's convex-hull graph (used for hill climbing)
    graph, mesh_i = [], []
    for k in range(m.nmesh):
        adr = int(m.mesh_graphadr[k])
        gadr = -1
        if adr >= 0:
            numvert, numface = int(m.mesh_graph[adr]), int(m.mesh_graph[adr + 1])
            size = 2 + 3 * numvert + 3 * numface
            gadr = len(graph)
            graph.extend(int(x) for x in m.mesh_graph[adr:adr + size])
        mesh_i.append([int(m.mesh_vertadr[k]), int(m.mesh_vertnum[k]), gadr, int(m.mesh_polyadr[k]), int(m.mesh_polynum[k])])
    F.add("VERT", m.mesh_vert if m.nmesh else np.zeros(0))
    I.add("MESH", mesh_i if mesh_i else np.zeros(0))
    I.add("GRAPH", graph if graph else np.zeros(0))
    # where MuJoCo starts the climb along a hull: one vertex (hull-graph number) for each of 27 directions
    I.add("MESH_EXTREMA", m.mesh_extrema if m.nmesh else np.zeros(0))
    # the hulls' flat faces (polygons), for several contact points between two meshes lying face to face:
    # MuJoCo's own tables, addresses as in MuJoCo (polygons per mesh, vertices per polygon, polygons per vertex)
    F.add("POLYNORMAL", m.mesh_polynormal)
    I.add("POLYVERTADR", m.mesh_polyvertadr)
    I.add("POLYVERTNUM", m.mesh_polyvertnum)
    I.add("POLYVERT", m.mesh_polyvert)
    I.add("POLYMAPADR", m.mesh_polymapadr)
    I.add("POLYMAPNUM", m.mesh_polymapnum)
    I.add("POLYMAP", m.mesh_polymap)
    npolymax = max(4, int(m.mesh_polyvertnum.max()) if m.mesh_polyvertnum.size else 0)  # most corners of a face
    ndegmax = max(3, int(m.mesh_polymapnum.max()) if m.mesh_polymapnum.size else 0)     # most faces at a corner

    # ---- which shapes can touch: the floor against each shape, then shape against shape
    pair_f, pair_i = [], []

    def add_pair(g1, g2, kind):
        condim, solref, solimp = mix_pair(m, g1, g2)
        k, b = stiffness_damping(m, solref, solimp)
        pair_f.append([k, b, *solimp, m.geom_rbound[g1] + m.geom_rbound[g2]])
        pair_i.append([g1, g2, condim, kind])

    for g in range(ng):
        if g != plane and collides(m, plane, g):
            add_pair(plane, g, KIND_PLANE_CYLINDER if int(m.geom_type[g]) == CYLINDER else KIND_PLANE_MESH)
    nplanepair = len(pair_i)
    for g1 in range(ng):
        for g2 in range(g1 + 1, ng):
            if plane in (g1, g2) or not collides(m, g1, g2):
                continue
            a, b = (g2, g1) if m.geom_type[g1] > m.geom_type[g2] else (g1, g2)  # MuJoCo: lower type first
            add_pair(a, b, KIND_CONVEX)
    F.add("PAIR", pair_f)
    I.add("PAIR", pair_i)
    npair = len(pair_i)

    # ---- shape against shape, grouped by pair of bodies so whole groups can be skipped: per body pair the
    # shapes of each body that take part, and a block (shapes of A x shapes of B) of pair numbers, -1 = never
    by_bodies: dict[tuple[int, int], list[int]] = {}
    for k in range(nplanepair, npair):
        ga, gb = pair_i[k][0], pair_i[k][1]
        if m.geom_bodyid[ga] > m.geom_bodyid[gb]:
            ga, gb = gb, ga
        by_bodies.setdefault((int(m.geom_bodyid[ga]), int(m.geom_bodyid[gb])), []).append(k)
    bp_i, bp_geom, bp_block, self_geoms = [], [], [], {}
    for (ba, bb), ks in sorted(by_bodies.items()):
        ga = sorted({g for k in ks for g in pair_i[k][:2] if m.geom_bodyid[g] == ba})
        gb = sorted({g for k in ks for g in pair_i[k][:2] if m.geom_bodyid[g] == bb})
        block = -np.ones((len(ga), len(gb)), dtype=np.int64)
        for k in ks:
            a, b = pair_i[k][0], pair_i[k][1]
            if m.geom_bodyid[a] != ba:
                a, b = b, a
            block[ga.index(a), gb.index(b)] = k
        bp_i.append([ba, bb, len(ga), len(gb), len(bp_geom), len(bp_geom) + len(ga), len(bp_block)])
        bp_geom.extend(ga + gb)
        bp_block.extend(int(x) for x in block.reshape(-1))
        self_geoms.setdefault(ba, set()).update(ga)
        self_geoms.setdefault(bb, set()).update(gb)
    I.add("BODYPAIR", bp_i if bp_i else np.zeros(0))
    I.add("BPGEOM", bp_geom if bp_geom else np.zeros(0))
    I.add("BPBLOCK", bp_block if bp_block else np.zeros(0))
    # a sphere around each body's shapes that can touch other bodies (centre in the body's frame, radius)
    bound = np.zeros((nb, 4))
    for b, gs in self_geoms.items():
        gs = sorted(gs)
        centre = m.geom_pos[gs].mean(axis=0)
        bound[b, :3] = centre
        bound[b, 3] = max(np.linalg.norm(m.geom_pos[g] - centre) + m.geom_rbound[g] for g in gs)
    F.add("BODY_BOUND", bound)

    # ---- per-world numbers, working memory and state
    P, np_size = layout([("MASS", nb), ("IPOS", 3 * nb), ("INERTIA", 3 * nb), ("INVW", 2 * nb), ("DOFINVW", nv),
                         ("FRICTION", 3 * ng), ("SCALE", 1)])
    S, st_size = layout([("QPOS", nq), ("QVEL", nv), ("QACC_WS", nv), ("QFRC", nv)])
    con_size = 17  # dist, pos 3, frame 9, mu, friction 3
    ccd_iterations = int(m.opt.ccd_iterations)
    # as MuJoCo's mjc_ccdSize; the horizon is 24 edges there without a check, here larger and checked
    epa_maxvert, epa_maxface, epa_maxhorizon = 5 + ccd_iterations, 6 * ccd_iterations, 64
    # room for every constraint row at once: each joint's dry friction, each limit, each contact's normal and friction rows
    maxcondim = max([row[2] for row in pair_i], default=3)
    maxefc = len(floss_dof) + len(lim_i) + maxcon * maxcondim
    W, ws_size = layout([
        ("XPOS", 3 * nb), ("XQUAT", 4 * nb), ("XMAT", 9 * nb), ("XIPOS", 3 * nb), ("XANCHOR", 3 * nb), ("XAXIS", 3 * nb),
        ("COM", 3), ("CINERT", 10 * nb), ("CRB", 10 * nb), ("CDOF", 6 * nv), ("CDOFDOT", 6 * nv), ("CVEL", 6 * nb),
        ("CACC", 6 * nb), ("CFRC", 6 * nb), ("M", nv * nv), ("LM", nv * nv), ("H", nv * nv),
        ("BIAS", nv), ("QFRC_SMOOTH", nv), ("QACC_SMOOTH", nv), ("QACC", nv), ("MA", nv), ("GRAD", nv), ("SEARCH", nv),
        ("MV", nv), ("QFRC_CON", nv),
        ("CON", con_size * maxcon),
        ("EFC_J", (maxefc - len(floss_dof)) * nv), ("EFC_AREF", maxefc), ("EFC_D", maxefc), ("EFC_JAREF", maxefc), ("EFC_JV", maxefc),
        ("EFC_FORCE", maxefc),
        ("GPOS", 3 * ng), ("BCEN", 3 * nb),
        # scratch of the shape-against-shape test (one pair at a time): the expanding polytope ...
        ("EPA_VERT", 9 * epa_maxvert), ("EPA_PR", 3 * epa_maxface), ("EPA_NORM2", epa_maxface),
        # ... and the face clipping that gives several contact points
        ("MC_POLY", 6 * npolymax), ("MC_CLIP", 6 * npolymax), ("MC_PN", 3 * npolymax), ("MC_PD", npolymax),
        ("MC_N1", 3 * ndegmax), ("MC_N2", 3 * ndegmax), ("MC_END", 3 * ndegmax), ("MC_FACE1", 3 * npolymax),
        ("MC_FACE2", 3 * npolymax),
    ])
    con_isize = 5  # pair, body 1, body 2, dimension, first constraint row
    WI, wi_size = layout([("NCON", 1), ("NEFC", 1), ("NLIMIT", 1), ("NITER", 1), ("FLAGS", 1), ("NCCD", 1),
                          ("CON", con_isize * maxcon), ("STATE", maxefc),
                          ("EPA_VIDX", 2 * epa_maxvert), ("EPA_FACE", 5 * epa_maxface), ("EPA_MAP", epa_maxface),
                          ("EPA_HORIZON", 2 * epa_maxhorizon), ("EPA_STACK", epa_maxface),
                          ("MC_IDX1", ndegmax), ("MC_IDX2", ndegmax)])

    sizes = {
        "NBODY": nb, "NQ": nq, "NV": nv, "NGEOM": ng, "NMESH": m.nmesh, "NFLOSS": len(floss_dof), "NLIMIT": len(lim_i),
        "NPLANEPAIR": nplanepair, "NPAIR": npair, "MAXCON": maxcon, "MAXEFC": maxefc, "CON_SIZE": con_size,
        "CON_ISIZE": con_isize, "PAIR_FSIZE": 8, "PAIR_ISIZE": 4, "MESH_ISIZE": 5, "NBODYPAIR": len(bp_i),
        "BODYPAIR_ISIZE": 7, "NPOLYMAX": npolymax, "NDEGMAX": ndegmax, "CCD_ITERATIONS": ccd_iterations,
        "EPA_MAXVERT": epa_maxvert, "EPA_MAXFACE": epa_maxface, "EPA_MAXHORIZON": epa_maxhorizon,
        "NP": np_size, "NST": st_size, "NWS": ws_size,
        "NWI": wi_size, "NMF": F.size, "NMI": I.size,
        "JNT_NONE": JNT_NONE, "JNT_FREE": JNT_FREE, "JNT_HINGE": JNT_HINGE,
        "KIND_PLANE_CYLINDER": KIND_PLANE_CYLINDER, "KIND_PLANE_MESH": KIND_PLANE_MESH, "KIND_CONVEX": KIND_CONVEX,
        "ITERATIONS": int(m.opt.iterations), "LS_ITERATIONS": int(m.opt.ls_iterations),
        "NJ": nj, "MULTICCD": 0 if disabled(m, D.mjDSBL_MULTICCD) else 1,
    }
    gravity = np.zeros(3) if disabled(m, D.mjDSBL_GRAVITY) else np.array(m.opt.gravity)
    reals = {
        "TIMESTEP": m.opt.timestep, "GRAVITY_X": gravity[0], "GRAVITY_Y": gravity[1],
        "GRAVITY_Z": gravity[2], "IMPRATIO": m.opt.impratio, "TOLERANCE": m.opt.tolerance,
        "CCD_TOLERANCE": m.opt.ccd_tolerance,
    }
    tables = {
        "body_parent": [int(x) for x in m.body_parentid], "body_jnttype": body_jnttype, "body_qposadr": body_qposadr,
        "body_dofadr": body_dofadr, "body_dofmask": dof_mask, "dof_parent": [int(x) for x in m.dof_parentid],
        "dof_body": [int(x) for x in m.dof_bodyid],
    }
    # each hinge's range: the limit when the joint is limited, otherwise one turn
    hinges = jnt[2:]
    limited = [int(bool(m.jnt_limited[j])) for j in hinges]
    lower = [float(m.jnt_range[j, 0]) if m.jnt_limited[j] else -np.pi for j in hinges]
    upper = [float(m.jnt_range[j, 1]) if m.jnt_limited[j] else np.pi for j in hinges]
    if not nj:  # C has no empty arrays
        limited, lower, upper = [0], [0.0], [0.0]
    names = {
        "bodies": [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or f"body{b}" for b in range(nb)],
        "joints": [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint{j}" for j in hinges],
        "geoms": [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}" for g in range(ng)],
    }

    lines = ["// Generated by tools/compile_model.py. Do not edit.", "#ifndef MJM_MODEL_H", "#define MJM_MODEL_H"]
    lines += [f"#define MJM_{k} {v}" for k, v in sizes.items()]
    lines += [f"#define MJM_{k} MJM_R({float(v)!r})" for k, v in reals.items()]
    for prefix, offsets in (("F", F.offsets), ("I", I.offsets), ("P", P), ("S", S), ("W", W), ("WI", WI)):
        lines += [f"#define MJM_{prefix}_{k} {v}" for k, v in offsets.items()]
    for name, values in tables.items():
        lines.append(f"MJM_TABLE int mjm_{name}[{len(values)}] = {{{', '.join(str(v) for v in values)}}};")
    lines.append("// the hinges in the order of the action and of qpos[7:]; ranges in radians")
    lines.append(f"MJM_TABLE int mjm_joint_limited[{len(limited)}] = {{{', '.join(str(v) for v in limited)}}};")
    for name, values in (("joint_lower", lower), ("joint_upper", upper)):
        lines.append(f"MJM_TABLE real mjm_{name}[{len(values)}] = {{{', '.join(f'MJM_R({v!r})' for v in values)}}};")
    # names as numbers: MJM_BODY_<NAME> is a body number, MJM_JOINT_<NAME> a hinge number (0 is the first hinge)
    seen = set()
    for kind, items in (("BODY", names["bodies"]), ("JOINT", names["joints"]), ("GEOM", names["geoms"])):
        for index, name in enumerate(items):
            macro = f"MJM_{kind}_{c_name(name)}"
            if macro not in seen:
                seen.add(macro)
                lines.append(f"#define {macro} {index}")
    lines.append("#ifndef __METAL_VERSION__")
    lines.append(f"static const char *const MJM_JOINT_NAMES[{max(nj, 1)}] = {{{', '.join(json.dumps(n) for n in names['joints']) or '0'}}};")
    lines.append("#endif")
    lines.append("#endif")

    return {
        "header": "\n".join(lines) + "\n", "mf": F.array(), "mi": I.array(),
        "layout": {"sizes": sizes, "reals": {k: float(v) for k, v in reals.items()}, "F": F.offsets, "I": I.offsets,
                   "P": P, "S": S, "W": W, "WI": WI, "tables": tables, "plane": plane, "names": names,
                   "joint_lower": lower[:nj], "joint_upper": upper[:nj], "home": home_qpos(m).tolist()},
    }


def world_params(compiled: dict, m) -> np.ndarray:
    """One world's own numbers, in the order of the P offsets."""
    L = compiled["layout"]
    P, n = L["P"], L["sizes"]["NP"]
    out = np.zeros(n)
    nb, nv, ng = m.nbody, m.nv, m.ngeom
    out[P["MASS"]:P["MASS"] + nb] = m.body_mass
    out[P["IPOS"]:P["IPOS"] + 3 * nb] = m.body_ipos.reshape(-1)
    out[P["INERTIA"]:P["INERTIA"] + 3 * nb] = m.body_inertia.reshape(-1)
    out[P["INVW"]:P["INVW"] + 2 * nb] = m.body_invweight0.reshape(-1)
    out[P["DOFINVW"]:P["DOFINVW"] + nv] = m.dof_invweight0
    out[P["FRICTION"]:P["FRICTION"] + 3 * ng] = m.geom_friction.reshape(-1)
    out[P["SCALE"]] = 1 / (m.stat.meaninertia * max(1, nv))
    return out


def same_shared_tables(compiled: dict, m) -> bool:
    """True if another world's model gives the same shared tables (only its own numbers differ)."""
    other = compile_model(m, compiled["layout"]["sizes"]["MAXCON"])
    return (other["header"] == compiled["header"] and np.allclose(other["mf"], compiled["mf"], rtol=1e-6, atol=1e-9)
            and np.array_equal(other["mi"], compiled["mi"]))


def write(compiled: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "mjm_model.h").write_text(compiled["header"])
    np.save(out_dir / "mf.npy", compiled["mf"])
    np.save(out_dir / "mi.npy", compiled["mi"])
    (out_dir / "layout.json").write_text(json.dumps(compiled["layout"], indent=1))


def main() -> int:
    parser = argparse.ArgumentParser(description="Check a MuJoCo model against the engine's model class and compile it.")
    parser.add_argument("model", help="the model: an MJCF .xml file or a compiled .mjb file")
    parser.add_argument("--out", help="write the engine's tables into this folder")
    parser.add_argument("--max-contacts", type=int, default=48, help="the most contacts a world keeps in one tick")
    args = parser.parse_args()
    notes: list[str] = []
    model = load_model(args.model, notes)
    problems = model_problems(model)
    if problems:
        print(f"{args.model}: {len(problems)} problem(s)")
        for line in problems:
            print("  " + line)
        return 1
    result = compile_model(model, args.max_contacts)
    if args.out:
        write(result, Path(args.out))
    s = result["layout"]["sizes"]
    print(f"{args.model}: supported. {s['NBODY'] - 1} bodies, {s['NJ']} hinges, {s['NGEOM']} geoms, "
          f"{s['NPLANEPAIR']} floor pairs, {s['NPAIR'] - s['NPLANEPAIR']} shape pairs, multiccd {'on' if s['MULTICCD'] else 'off'}")
    for note in notes + model_notes(model):
        print("  note: " + note)
    return 0


if __name__ == "__main__":
    sys.exit(main())
