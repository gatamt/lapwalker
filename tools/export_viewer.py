"""Export a model's geometry and kinematics for the training app.

The app draws thousands of robots at once and moves their parts on the GPU with the same forward kinematics as
MuJoCo. It needs, per body, the offset from its parent, the hinge's anchor, axis and reference angle, and the
shapes in the body's frame. This tool writes them from the MuJoCo model:

  model.json   bodies, joints, the home pose and, per shape, a box around it (drawn for robots far away)
  mesh.bin     every visible shape as triangles in its body's frame: float32 positions, int8 normals,
               colour and body bytes, uint32 indices (model.json says where each part starts)

Shapes in groups 0, 1 and 2 are drawn (what MuJoCo's viewer shows by default), the floor is not.

    python tools/export_viewer.py robot.xml --out build/viewer
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from compile_model import load_model  # noqa: E402

G = mujoco.mjtGeom


def quat_mat(q) -> np.ndarray:
    out = np.zeros(9)
    mujoco.mju_quat2Mat(out, np.asarray(q, dtype=np.float64))
    return out.reshape(3, 3)


def cylinder(radius: float, half: float, segments: int = 24):
    """Triangles of a closed cylinder along z: smooth sides, flat caps."""
    a = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    ring = np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], 1)
    pos, nrm, idx = [], [], []
    for z in (-half, half):  # the side, as two rings with outward normals
        pos.append(ring * radius + [0, 0, z])
        nrm.append(ring)
    for i in range(segments):
        j = (i + 1) % segments
        idx += [[i, j, segments + j], [i, segments + j, segments + i]]
    for sign in (-1, 1):  # the caps, each a fan around its centre
        base = sum(len(p) for p in pos)
        pos.append(np.vstack([[0, 0, sign * half], ring * radius + [0, 0, sign * half]]))
        nrm.append(np.tile([0, 0, sign], (segments + 1, 1)))
        for i in range(segments):
            j = (i + 1) % segments
            idx.append([base, base + 1 + i, base + 1 + j] if sign > 0 else [base, base + 1 + j, base + 1 + i])
    return np.vstack(pos), np.vstack(nrm).astype(float), np.array(idx)


def box(half):
    """Triangles of a box with flat faces."""
    pos, nrm, idx = [], [], []
    for axis in range(3):
        for sign in (-1, 1):
            u, v = [(axis + 1) % 3, (axis + 2) % 3]
            corners = []
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                c = np.zeros(3)
                c[axis], c[u], c[v] = sign * half[axis], a * half[u], b * half[v]
                corners.append(c)
            base = len(pos)
            pos += corners
            n = np.zeros(3)
            n[axis] = sign
            nrm += [n] * 4
            idx += [[base, base + 1, base + 2], [base, base + 2, base + 3]] if sign > 0 else \
                   [[base, base + 2, base + 1], [base, base + 3, base + 2]]
    return np.array(pos), np.array(nrm), np.array(idx)


def ellipsoid(radii, rings: int = 12, segments: int = 24, stretch: float = 0.0):
    """Triangles of an ellipsoid, or of a capsule when stretch (half the straight length) is given."""
    pos, nrm = [], []
    for i in range(rings + 1):
        theta = np.pi * i / rings
        for k in range(segments + 1):
            phi = 2 * np.pi * k / segments
            n = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
            p = n * radii
            p[2] += stretch if i <= rings // 2 else -stretch
            pos.append(p)
            m = n / np.maximum(np.asarray(radii, dtype=float), 1e-9)
            nrm.append(m / np.linalg.norm(m))
    idx = []
    for i in range(rings):
        for k in range(segments):
            a, b = i * (segments + 1) + k, (i + 1) * (segments + 1) + k
            idx += [[a, b, a + 1], [a + 1, b, b + 1]]
    return np.array(pos), np.array(nrm), np.array(idx)


def mesh(m, mesh_id: int):
    """The mesh's own triangles with MuJoCo's normals, three vertices per triangle."""
    vadr, fadr, nadr = m.mesh_vertadr[mesh_id], m.mesh_faceadr[mesh_id], m.mesh_normaladr[mesh_id]
    faces = m.mesh_face[fadr:fadr + m.mesh_facenum[mesh_id]]
    normals = m.mesh_facenormal[fadr:fadr + m.mesh_facenum[mesh_id]]
    pos = m.mesh_vert[vadr + faces.reshape(-1)]
    nrm = m.mesh_normal[nadr + normals.reshape(-1)]
    return pos, nrm, np.arange(len(pos)).reshape(-1, 3)


def shape(m, g: int):
    """A geom's triangles in its own frame, or None when it is not drawn."""
    t, size = int(m.geom_type[g]), m.geom_size[g]
    if t == G.mjGEOM_CYLINDER:
        return cylinder(size[0], size[1])
    if t == G.mjGEOM_BOX:
        return box(size)
    if t == G.mjGEOM_SPHERE:
        return ellipsoid([size[0]] * 3)
    if t == G.mjGEOM_CAPSULE:
        return ellipsoid([size[0]] * 3, stretch=size[1])
    if t == G.mjGEOM_ELLIPSOID:
        return ellipsoid(size)
    if t == G.mjGEOM_MESH:
        return mesh(m, int(m.geom_dataid[g]))
    return None


def colour(m, g: int) -> np.ndarray:
    rgba = m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g]
    return np.asarray(rgba, dtype=float)


def export(m, out_dir: Path, groups=(0, 1, 2)) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    nb = m.nbody
    bodies = []
    for b in range(1, nb):  # the app's body i is MuJoCo's body i + 1; the world is not drawn
        j = int(m.body_jntadr[b])
        hinge = int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_HINGE)
        bodies.append({
            "name": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or f"body{b}",
            "parent": int(m.body_parentid[b]) - 1,
            "pos": [float(x) for x in m.body_pos[b]] if b > 1 else [0.0, 0.0, 0.0],
            "quat": [float(x) for x in m.body_quat[b]] if b > 1 else [1.0, 0.0, 0.0, 0.0],
            "joint": b - 2 if hinge else None,  # the hinge's number: qpos[7 + joint]
            "anchor": [float(x) for x in m.jnt_pos[j]] if hinge else [0.0, 0.0, 0.0],
            "axis": [float(x) for x in m.jnt_axis[j]] if hinge else [0.0, 0.0, 1.0],
            "ref": float(m.qpos0[m.jnt_qposadr[j]]) if hinge else 0.0,
        })

    positions, normals, extra, indices, boxes = [], [], [], [], []
    count = 0
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        if b == 0 or int(m.geom_group[g]) not in groups or colour(m, g)[3] == 0:
            continue
        tri = shape(m, g)
        if tri is None:
            continue
        p, n, i = tri
        rot = quat_mat(m.geom_quat[g])
        p = p @ rot.T + m.geom_pos[g]
        n = n @ rot.T
        rgb = np.clip(np.round(colour(m, g)[:3] * 255), 0, 255)
        positions.append(p.astype(np.float32))
        normals.append(np.clip(np.round(n * 127), -127, 127).astype(np.int8))
        extra.append(np.tile([*rgb, b - 1], (len(p), 1)).astype(np.uint8))
        indices.append((i + count).astype(np.uint32))
        count += len(p)
        centre, half = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
        boxes.append({"body": b - 1, "centre": [float(x) for x in rot @ centre + m.geom_pos[g]],
                      "quat": [float(x) for x in m.geom_quat[g]], "half": [float(x) for x in half],
                      "colour": [round(float(c), 3) for c in colour(m, g)[:3]]})
    if not positions:
        raise SystemExit("export_viewer: the model has no visible shapes on its bodies")
    pos = np.vstack(positions)
    nrm = np.vstack(normals)
    nrm4 = np.zeros((len(nrm), 4), np.int8)
    nrm4[:, :3] = nrm
    ext = np.vstack(extra)
    idx = np.concatenate([i.reshape(-1) for i in indices])
    parts, blob = {}, bytearray()
    for name, array in (("position_f32x3", pos), ("normal_i8x4", nrm4), ("colour_body_u8x4", ext), ("index_u32", idx)):
        parts[name] = [len(blob), int(array.size)]
        blob += np.ascontiguousarray(array).tobytes()
        blob += b"\0" * (-len(blob) % 4)
    (out_dir / "mesh.bin").write_bytes(bytes(blob))

    # how far the robot reaches from its root at home, for the camera and the spacing of the field
    data = mujoco.MjData(m)
    data.qpos[:] = m.key_qpos[m.key("home").id] if any(
        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_KEY, k) == "home" for k in range(m.nkey)) else m.qpos0
    mujoco.mj_kinematics(m, data)
    reach = 0.0
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != 0:
            reach = max(reach, float(np.linalg.norm(data.geom_xpos[g] - data.qpos[:3]) + m.geom_rbound[g]))
    model = {
        "format": 1,
        "bodies": bodies,
        "joints": [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.body_jntadr[b])) or f"joint{b - 2}" for b in range(2, nb)],
        "home": [float(x) for x in data.qpos],
        "reach": reach,
        "boxes": boxes,
        "mesh": {"file": "mesh.bin", "bytes": len(blob), "vertices": int(len(pos)), "triangles": int(len(idx) // 3), **parts},
    }
    (out_dir / "model.json").write_text(json.dumps(model, indent=1))
    return model


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Export a model's geometry and kinematics for the training app.")
    parser.add_argument("model", help="an MJCF .xml file or a compiled .mjb file")
    parser.add_argument("--out", required=True, help="folder for model.json and mesh.bin")
    args = parser.parse_args()
    model = export(load_model(args.model), Path(args.out))
    print(f"{len(model['bodies'])} bodies, {model['mesh']['triangles']} triangles, reach {model['reach']:.2f} m")


if __name__ == "__main__":
    main()
