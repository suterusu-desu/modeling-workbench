"""Carry a fixed photographic frame and indexed skin measurements across a native UE sculpt."""

import json
from pathlib import Path
from shutil import copyfile

import numpy as np


def prepare(root, dna, cfg):
    from mathutils.bvhtree import BVHTree

    from ..concept_lock import export_object
    from ..face_fit import points
    from ..strand_binding import triangle_feet
    from .calibration import NativePerformer
    from .smoke import _mesh

    prior = Path(cfg["floor"])
    if (
        cfg["source_sha256"]
        != json.loads((prior / "pass.json").read_text())["source_sha256"]
    ):
        raise ValueError("A fixed scan frame requires the identical registered donor")
    dst = root / "lookdev"
    dst.mkdir(exist_ok=True)
    for name in ("registration.json", "receiver.npy", "scan-pbr.json"):
        copyfile(prior / "lookdev" / name, dst / name)
    rig = NativePerformer(cfg["bindings"], dna, root)
    target = _mesh(rig.parts["head"], rig.rt, dst)
    head = rig.rest["head"]
    target.data.vertices.foreach_set("co", head.astype("f4").ravel())
    target.data.update()
    export_object(target, dst / "surface.npz")
    with np.load(prior / "lookdev/surface.npz") as data:
        verts, tri = data["xyz"], data["triangles"]
    if verts.shape != head.shape or not np.allclose(points(target), head, atol=1e-7):
        raise ValueError("Native rest and the indexed surface disagree")
    tree = BVHTree.FromPolygons(verts.tolist(), tri.tolist(), all_triangles=True)
    with np.load(prior / "scan-landmarks.npz") as data:
        curves = dict(data)
    for name, curve in curves.items():
        if name.startswith(("crv_lip_", "pt_lip_", "pt_mouth_corner_")):
            indices = np.asarray([tree.find_nearest(p)[2] for p in curve])
            corners = tri[indices]
            _, bary = triangle_feet(curve, verts[corners])
            curves[name] = np.einsum("ij,ijk->ik", bary, head[corners])
    return rig, curves


def profile_gaps(skin):
    """Count uncovered pixels bracketed by lip tissue along the same scanline."""
    from_left = np.maximum.accumulate(skin, axis=1)
    from_right = np.maximum.accumulate(skin[:, ::-1], axis=1)[:, ::-1]
    return int(np.count_nonzero(from_left & from_right & ~skin))


def seal_profile(vertices, triangles, source, curves, camera, box, limit_mm):
    """Bring the two inner lip rolls into profile contact while preserving their dry borders."""
    from heapq import heapify, heappop, heappush
    from mathutils.bvhtree import BVHTree
    from mathutils.kdtree import KDTree

    from ..layer_review import contact_pairs, guarded_displacement

    edges = triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    graph = [[] for _ in vertices]
    for (a, b), length in zip(edges, lengths):
        graph[a].append((b, length))
        graph[b].append((a, length))
    tree = KDTree(len(source))
    for i, point in enumerate(source):
        tree.insert(point, i)
    tree.balance()
    seeds = [np.unique([tree.find(point)[1] for point in curve]) for curve in curves]
    width = np.ptp(vertices[seeds[1], 1])
    center = np.mean([vertices[idx, 1].mean() for idx in seeds])
    roll = []
    for seed in seeds:
        distance = np.full(len(vertices), np.inf)
        distance[seed] = 0
        queue = [(0.0, i) for i in seed]
        heapify(queue)
        while queue:
            prior, i = heappop(queue)
            if prior > distance[i]:
                continue
            for j, length in graph[i]:
                new = prior + length
                if new < distance[j] and new < width * 0.35:
                    distance[j] = new
                    heappush(queue, (new, j))
        roll.append(np.exp(-((distance / (0.094 * width)) ** 2)))
    weight = (roll[1] - roll[0]) * np.exp(
        -(((vertices[:, 1] - center) / (0.355 * width)) ** 4)
    )
    weight[abs(weight) < 1e-5] = 0
    faces = triangles[np.any(weight[triangles] != 0, axis=1)]
    inherited = contact_pairs(vertices, faces)

    x0, y0, x1, y1 = box
    yy, xx = np.mgrid[y0:y1, x0:x1]
    matrix = np.asarray(camera["projection"])
    plane = (np.column_stack((xx.ravel(), yy.ravel())) - matrix[:, 3]) @ np.linalg.pinv(
        matrix[:, :3]
    ).T
    toward = np.asarray(camera["toward_camera"])
    origins = (
        plane + (np.max(vertices @ toward) + 0.1 - plane @ toward)[:, None] * toward
    )

    def holes(surface):
        tree = BVHTree.FromPolygons(
            surface.tolist(), triangles.tolist(), all_triangles=True
        )
        skin = np.array(
            [tree.ray_cast(p, -toward)[2] is not None for p in origins]
        ).reshape(xx.shape)
        return profile_gaps(skin)

    initial = holes(vertices)
    candidate = vertices.copy()
    attempts = []
    for mm in np.linspace(0, limit_mm, 14):
        candidate[:, 2] = vertices[:, 2] + weight * mm / 1000
        safe, clearance = guarded_displacement(
            vertices, candidate, faces, inherited_pairs=inherited
        )
        count = holes(safe)
        attempts.append(
            dict(
                mm=round(float(mm), 4),
                background_pixels=count,
                collision_limited_vertices=clearance["limited_vertices"],
            )
        )
        if count == 0:
            return safe, dict(
                before_pixels=initial, after_pixels=count, attempts=attempts
            )
    raise ValueError(
        f"Profile inner lip closure exceeds the configured displacement: {attempts}"
    )


def regional_target(root):
    """Use the editable lower-face solve only within its anatomical support on the previous rest."""
    from .calibration import NativePerformer

    root = Path(root)
    cfg = json.loads((root / "pass.json").read_text())
    floor = Path(cfg["floor"])
    # The regional export replaces the public DNA. Keep the landmark solve as
    # the source for repeat runs so its deltas are applied exactly once.
    sculpt_dna = root / "landmark-solve/veteran_head.dna"
    if not sculpt_dna.is_file():
        sculpt_dna.parent.mkdir(exist_ok=True)
        copyfile(root / "veteran_head.dna", sculpt_dna)
    before = NativePerformer(cfg["bindings"], floor / "veteran_head.dna", floor)
    after = NativePerformer(cfg["bindings"], sculpt_dna, root)
    with np.load(floor / "scan-landmarks.npz") as lm:
        nasal_base = min(lm["crv_nostril_" + s + "_loop"][:, 2].min() for s in "lr")
        lip_top = max(lm["crv_lip_upper_outer_" + s][:, 2].max() for s in "lr")
        ear = min(
            abs(lm[k][:, 1]).min()
            for k in ("crv_ear_outer_helix_l", "ear_outer_helix_r")
        )

    def fade(x):
        t = np.clip(x, 0, 1)
        return t * t * (3 - 2 * t)

    x, y, z = before.rest["head"].T
    blend = (
        fade((nasal_base - 0.004 - z) / max(0.003, nasal_base - lip_top - 0.005))
        * fade((ear - 0.003 - abs(y)) / 0.011)
        * fade((x + 0.020) / 0.025)
    )
    targets = {}
    for role in ("head", "eyeLeft", "eyeRight"):
        base = before.parts[role].rest
        localized = (
            (base + blend[:, None] * (after.parts[role].rest - base))
            if role == "head"
            else base
        )
        profile = cfg.get("inner_lip_profile")
        if role == "head" and profile:
            with np.load(floor / "scan-landmarks.npz") as marks:
                curves = [
                    np.vstack([marks[f"crv_lip_{side}_inner_{half}"] for half in "lr"])
                    for side in ("upper", "lower")
                ]
            registered = localized @ before.basis + before.origin
            sealed, receipt = seal_profile(
                registered,
                before.tri["head"],
                before.rest["head"],
                curves,
                profile["camera"],
                profile["box"],
                profile["limit_mm"],
            )
            localized += (sealed - registered) @ np.linalg.inv(before.basis)
            (root / "lip-profile-solve.json").write_text(json.dumps(receipt, indent=2))
        targets[role] = localized[:, [0, 2, 1]].tolist()
    (root / "regional-fit.json").write_text(json.dumps(targets, separators=(",", ":")))
    np.save(root / "lower-face-support.npy", blend.astype("f4"))
