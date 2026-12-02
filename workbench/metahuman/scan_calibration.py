"""Register an exported full rig to the metric scan, then serialize the measured rest fit."""

import json
from pathlib import Path

import numpy as np

from . import dna_bake
from .groom import smooth


def iris_ring(points, surface):
    ids = np.concatenate(surface.faces)
    uv_radius = np.linalg.norm(surface.uv - 0.5, axis=1)
    return points[np.unique(ids[abs(uv_radius - 0.15) < 0.016])]


def register_pose(root, performer, donor, curves):
    """Use eye correspondences to initialize robust rigid exterior registration."""
    from .cage_project import rigid

    root = Path(root)
    reg = json.loads((root / "lookdev/registration.json").read_text())
    original = reg.get(
        "ue_registration", {k: reg[k] for k in ("rotation", "translation")}
    )
    cfg = json.loads((root / "pass.json").read_text())
    if cfg.get("locked_audit"):
        survey = json.loads((Path(cfg["locked_audit"]) / "native.json").read_text())
        if cfg["source_sha256"] != survey["sha256"]:
            raise ValueError("Upper-face calibration belongs to a different scan")
        measured = survey["landmarks"]
        reader_space = performer.rt.to_blender
        points = []
        targets = []
        for key, role in (("468","eyeRight"),("473","eyeLeft")):
            eye = performer.parts[role]
            points.append(np.mean(iris_ring(eye.rest @ reader_space, eye),axis=0))
            targets.append(measured[key])
        # The editable Character exposes its subnasale handle in authoring
        # coordinates (right, forward, up in cm). Use it directly, since a
        # nearest vertex on an unregistered template is not a correspondence.
        editable = json.loads((root / "reopen-ue.json").read_text())
        subnasale = np.array(editable["landmarks"][65])[[1,0,2]] * 0.01
        points.append(subnasale)
        targets.append(measured["2"])
        a,b = np.array(points),np.array(targets)
        rot, trans = rigid(a,b)
        reg.update(ue_registration=original,rotation=rot.tolist(),translation=trans.tolist(),
                   rigid_anchor_ids=[468,473,2],
                   rigid_anchor_residual_mm=(1000*np.linalg.norm(a @ rot+trans-b,axis=1)).tolist())
        (root / "lookdev/registration.json").write_text(json.dumps(reg,indent=2))
        return reader_space @ rot,trans
    base = performer.rt.to_blender @ np.asarray(original["rotation"])
    origin = np.asarray(original["translation"])
    skin = performer.parts["head"].rest @ base + origin
    offsets = []
    for side, role in (("l", "eyeLeft"), ("r", "eyeRight")):
        iris = iris_ring(
            performer.parts[role].rest @ base + origin, performer.parts[role]
        )
        offsets.append(
            np.median(curves["crv_iris_" + side], axis=0) - np.median(iris, axis=0)
        )
    rot, trans = np.eye(3), np.mean(offsets, axis=0)
    domain = (skin[:, 2] > 0.015) & (skin[:, 2] < 0.238)
    tri = performer.tri["head"]
    a, b, c = skin[tri].transpose(1, 0, 2)
    normal = np.zeros_like(skin)
    for ids in tri.T:
        np.add.at(normal, ids, np.cross(b - a, c - a))
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    sample = np.flatnonzero(domain)[::4]
    for _ in range(18):
        moving = skin[sample] @ rot + trans
        hits = [donor.find_nearest(v) for v in moving]
        target = np.asarray([h[0] for h in hits])
        facing = np.sum(normal[sample] @ rot * np.asarray([h[1] for h in hits]), axis=1)
        err = np.linalg.norm(target - moving, axis=1)
        good = (facing > 0.75) & (err <= np.quantile(err, 0.75))
        if good.sum() < 300:
            raise ValueError("Insufficient exterior correspondences for registration")
        rot, trans = rigid(skin[sample][good], target[good])
    reg.update(
        ue_registration=original,
        rotation=(np.asarray(original["rotation"]) @ rot).tolist(),
        translation=(origin @ rot + trans).tolist(),
        scan_rigid_translation_m=trans.tolist(),
        exterior_p50_mm=float(np.median(err[good]) * 1000),
    )
    (root / "lookdev/registration.json").write_text(json.dumps(reg, indent=2))
    return base @ rot, origin @ rot + trans


def neck_fit(head, triangles, donor, scan_points):
    """Fit single-valued neck sections, then register the overhanging chin in 3D."""
    from mathutils.bvhtree import BVHTree
    from .dna_bake import fair

    skin = BVHTree.FromPolygons(head.tolist(), triangles.tolist(), all_triangles=True)
    low = np.quantile(scan_points[:, 2], 0.003)
    ring = scan_points[scan_points[:, 2] < low + 0.004, :2]
    axis = (ring.min(0) + ring.max(0)) / 2
    angles = np.linspace(-np.pi, np.pi, 129)
    # Above the chin the anterior ray can hit neck, submental skin and jaw.
    # A radius ratio across those multiple walls creates a fold under the chin.
    top = 0.34 * low
    heights = np.linspace(low + 0.001, top, 24)
    ratios = np.ones((len(heights), len(angles)))
    for j, z in enumerate(heights):
        for i, a in enumerate(angles):
            ray = np.array([np.cos(a), np.sin(a), 0])
            origin = np.r_[axis, z] + ray * 0.4
            samples = [tree.ray_cast(origin, -ray)[0] for tree in (donor, skin)]
            if all(v is not None for v in samples):
                donor_radius, rig_radius = [
                    np.linalg.norm(np.asarray(q)[:2] - axis) for q in samples
                ]
                ratios[j, i] = donor_radius / max(0.01, rig_radius)
    ids = np.flatnonzero(head[:, 2] < 0)
    radial = head[ids, :2] - axis
    phase = (
        (np.arctan2(radial[:, 1], radial[:, 0]) + np.pi)
        * (len(angles) - 1)
        / (2 * np.pi)
    )
    h = np.clip((head[ids, 2] - heights[0]) / (heights[-1] - heights[0]), 0, 1) * (
        len(heights) - 1
    )
    i, j = (
        np.minimum(phase.astype(int), len(angles) - 2),
        np.minimum(h.astype(int), len(heights) - 2),
    )
    x, y = phase - i, h - j
    scale = (1 - y) * ((1 - x) * ratios[j, i] + x * ratios[j, i + 1]) + y * (
        (1 - x) * ratios[j + 1, i] + x * ratios[j + 1, i + 1]
    )
    head[ids, :2] += radial * ((scale - 1) * smooth(head[ids, 2] / top))[:, None]
    region = smooth((0.039 - head[:, 2]) / 0.018) * smooth((head[:, 2] - low) / 0.01)
    selected = np.flatnonzero(region)
    for _ in range(12):
        a, b, c = head[triangles].transpose(1, 0, 2)
        normals = np.zeros_like(head)
        for axis in triangles.T:
            np.add.at(normals, axis, np.cross(b - a, c - a))
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        hits = [donor.find_nearest(v) for v in head[selected]]
        dest = np.array([h[0] for h in hits])
        facing = np.sum(normals[selected] * np.asarray([h[1] for h in hits]), axis=1)
        move = dest - head[selected]
        w = (
            region[selected]
            * smooth((facing - 0.3) / 0.5)
            * smooth((0.014 - np.linalg.norm(move, axis=1)) / 0.005)
        )
        disp = np.zeros_like(head)
        disp[selected] = w[:, None] * move
        head += region[:, None] * fair(disp, triangles, 3) * 0.6


def fit(root):
    from ..face_fit import points
    from .scan_fit import resources
    from .cage_project import prepare

    root = Path(root)
    cfg = json.loads((root / "pass.json").read_text())
    dna = json.loads((root / "rig-ue.json").read_text())["dna"]
    if cfg.get("inherit_scan_frame"):
        from .native_frame import prepare as fixed_frame

        if cfg.get("geometry_policy") != "native-rest":
            raise ValueError("A fixed scan frame requires an untouched native DNA export")
        p, curves = fixed_frame(root, dna, cfg)
    else:
        prepare(cfg["bindings"], dna, root, solved_template=root / "solved-template.fbx",
                registration_only=True)
        root, p, scan, tree, curves = resources(root)
        basis, origin = register_pose(root, p, tree, curves)
    np.savez(root / "scan-landmarks.npz", **curves)
    if cfg.get("geometry_policy") == "native-rest":
        # Rigid registration lives in the renderer's coordinate transform.
        # Keep UE's serialized mesh, joint rest transforms and all correctives.
        import shutil
        from ..trials import fingerprint

        output = root / "veteran_head.dna"
        shutil.copyfile(dna, output)
        np.savez_compressed(root / "pose-topology.npz", **p.tri)
        if fingerprint(output) != fingerprint(Path(dna)):
            raise ValueError("Native rest DNA copy differs from its UE export")
        lip = np.concatenate([v for k, v in curves.items() if k.startswith("crv_lip_") and "inner" in k])
        (root / "anatomy.json").write_text(json.dumps({
            "lips": lip.tolist(),
            "brows": [curves["crv_brow_lower_" + side].tolist() for side in ("l", "r")],
        }))
        (root / "rest-fit.json").write_text(json.dumps({
            "policy": "native-rest", "source_dna_sha256": fingerprint(output),
            "post_conformance_max_mm": 0.0, "head_vertices": len(p.parts["head"].rest),
        }, indent=2))
        return
    rt, reader = p.rt, p.rt.reader
    inverse = np.linalg.inv(basis)
    neutral = {k: s.rest @ basis + origin for k, s in p.parts.items()}
    geom = {k: v.copy() for k, v in neutral.items()}
    eyes = []
    shifts = {}
    for side, role in (("l", "eyeLeft"), ("r", "eyeRight")):
        eye = neutral[role]
        radius = np.ptp(eye[:, 1]) / 2
        measured = np.median(curves["crv_iris_" + side], axis=0)
        shift = measured - np.median(iris_ring(eye, p.parts[role]), axis=0)
        shifts[role] = shift
        for k in ("head", "eyeshell", "eyeEdge", "cartilage", "eyelashes"):
            dist = np.linalg.norm(neutral[k] - eye.mean(0), axis=1) / radius
            geom[k] += smooth((2.8 - dist) / 1.25)[:, None] * shift
        geom[role] = dna_bake.straight(eye + shift, p.parts[role])
        eyes.append(geom[role])
    src = points(scan)
    scan.data.calc_loop_triangles()
    faces = np.empty((len(scan.data.loop_triangles), 3), "i4")
    scan.data.loop_triangles.foreach_get("vertices", faces.ravel())
    lip = np.concatenate(
        [v for k, v in curves.items() if k.startswith("crv_lip_") and "inner" in k]
    )
    head = geom["head"]
    delta, weight = dna_bake.project(
        head, p.tri["head"], eyes, lip, src, faces, tree=tree
    )
    head += delta
    fold = dna_bake.hood_relief(head, p.tri["head"], eyes, src, faces, donor=tree)
    head += fold
    # Transport the lips as a pair using template correspondence; retain the
    # contact between the dry margins and the separation of their inner walls.
    from mathutils.bvhtree import BVHTree

    face_tree = BVHTree.FromPolygons(
        head.tolist(), p.tri["head"].tolist(), all_triangles=True
    )
    close = np.array([face_tree.find_nearest(v)[0] for v in lip])
    displacement = np.median(lip - close, axis=0)
    radii = np.maximum(np.ptp(lip, axis=0) * 0.5, [0.012, 0.020, 0.005])
    field = smooth(
        2.0 - np.linalg.norm((head - np.median(lip, axis=0)) / radii, axis=1)
    )[:, None]
    head += displacement * field
    neck_fit(head, p.tri["head"], tree, src)
    joints = rt.neutral[:, :3].copy()
    bind = rt.global_joints(rt.evaluate({})[0])
    for side, role in (("L", "eyeLeft"), ("R", "eyeRight")):
        idx = next(
            i
            for i in range(len(bind))
            if reader.getJointName(i) == "FACIAL_" + side + "_Eye"
        )
        joints[idx] += np.linalg.solve(
            bind[rt.parents[idx], :3, :3], shifts[role] @ inverse
        )
    vertices = {
        i: (geom[reader.getMeshName(i).split("_")[0]] - origin) @ inverse
        for i in reader.getMeshIndicesForLOD(0)
    }
    output = root / "conformed-rest.dna"
    temp = output.with_suffix(".pending.dna")
    dna_bake.write_native(temp, reader, vertices, joints, [], {})
    temp.replace(output)
    (root / "anatomy.json").write_text(
        json.dumps(
            {
                "lips": lip.tolist(),
                "brows": [
                    curves["crv_brow_lower_" + side].tolist() for side in ("l", "r")
                ],
            }
        )
    )
    (root / "rest-fit.json").write_text(
        json.dumps(
            {
                "version": rt.version,
                "head_vertices": len(head),
                "direct_fit_vertices": int((weight > 0).sum()),
                "hood_max_mm": float(1000 * np.linalg.norm(fold, axis=1).max()),
                "mouth_shift_mm": (1000 * displacement).tolist(),
                "socket_mm": {k: (1000 * v).tolist() for k, v in shifts.items()},
            },
            indent=2,
        )
    )
