"""Reopen a baked rig and compare its native output and its photographed cage in one frame."""

import hashlib
import json
from pathlib import Path

import numpy as np


def verify(bindings, dna, root):
    from .calibration import NativePerformer
    from .performance import eye_axis
    from .smoke import run

    root = Path(root)
    p = NativePerformer(bindings, dna, root)
    result = {}
    for key, inputs in [
        ("neutral", {}),
        ("jaw-open", {"CTRL_expressions.jawOpen": 0.45}),
    ] + [
        ("look-" + dir, {"CTRL_expressions.eyeLook" + dir + s: 0.35 for s in "LR"})
        for dir in ("Left", "Right")
    ]:
        geom, _, _ = p.evaluate(inputs)
        result[key] = {
            k: eye_axis(geom[k], p.parts[k]).tolist() for k in ("eyeLeft", "eyeRight")
        }
        if key == "neutral":
            result["iris_coverage"] = p.aperture(geom)
    result["sha256"] = hashlib.sha256(Path(dna).read_bytes()).hexdigest()
    (root / "native-optics.json").write_text(json.dumps(result, indent=2))
    run(
        bindings,
        dna,
        root,
        root / "rig-verification",
        frames=[0],
        resolution=128,
        samples=1,
    )


def prepare(bindings, dna, root, archive, baselines, *, groom=True):
    from .calibration import NativePerformer
    from .measure import poses, regions
    from .cage_groom import bind

    root = Path(root)
    p = NativePerformer(bindings, dna, root)
    geometry = p.evaluate({})[0]
    poses(bindings, dna, root)
    if groom:
        receipt = bind(root, geometry["head"], p.tri["head"])
        (root / "groom.json").write_text(json.dumps(receipt, indent=2))
    regions(bindings, dna, root, archive, baselines=baselines)
    verify(bindings, dna, root)


def lash_contacts(bindings, dna, root, showcase):
    """Compare distinct central lash cards near their roots on the same closed pose."""
    from mathutils.bvhtree import BVHTree
    from .groom import trim
    from .runtime import Runtime, Surface
    from .smoke import _mesh
    from ..layer_review import tessellate

    root, showcase = Path(root), Path(showcase)
    rt = Runtime(bindings, dna)
    roles = {
        rt.reader.getMeshName(i).split("_")[0]: Surface(rt.reader, i)
        for i in rt.reader.getMeshIndicesForLOD(0)
    }
    s = roles["eyelashes"]
    raw = np.load(showcase / "poses/neutral.npz")
    head_tri = tessellate(
        roles["head"].rest, np.array(roles["head"].faces, dtype=object)
    )[0]
    triangles = tessellate(s.rest, np.array(s.faces, dtype=object))[0]
    legacy_trim = trim(_mesh(s, rt, root), raw["eyelashes"], raw["head"], head_tri)
    owner = list(range(len(s.rest)))

    def find(i):
        while owner[i] != i:
            owner[i] = owner[owner[i]]
            i = owner[i]
        return i

    for face in s.faces:
        for v in face[1:]:
            owner[find(v)] = find(face[0])
    islands = np.array([find(t[0]) for t in triangles])
    result = {}
    for key, path in [("Showcase", showcase), ("Canonical", root)]:
        pose = np.load(path / "poses/40.npz")
        xyz = pose["eyelashes"]
        if key == "Showcase":
            xyz = legacy_trim(xyz)
        mids = xyz[triangles].mean(1)
        skin = BVHTree.FromPolygons(
            pose["head"].tolist(), head_tri.tolist(), all_triangles=True
        )
        central = np.zeros(len(mids), bool)
        for side in ("eyeLeft", "eyeRight"):
            eye = pose[side]
            center = eye.mean(0)
            radius = np.ptp(eye[:, 1]) / 2
            central |= abs(mids[:, 1] - center[1]) < 0.65 * radius
        near = np.zeros(len(mids), bool)
        near[central] = [skin.find_nearest(p)[3] < 0.0015 for p in mids[central]]
        tree = BVHTree.FromPolygons(
            xyz.tolist(), triangles.tolist(), all_triangles=True
        )
        pairs = [
            (a, b)
            for a, b in tree.overlap(tree)
            if a < b and near[a] and near[b] and islands[a] != islands[b]
        ]
        result[key] = {
            "central_root_triangle_pairs": len(pairs),
            "central_root_card_pairs": len(
                {tuple(sorted((islands[a], islands[b]))) for a, b in pairs}
            ),
        }
    (root / "lash-contacts.json").write_text(json.dumps(result, indent=2))


def export_neutral_surface(bindings, dna, pose, destination):
    """Read LOD0 topology and its approved neutral positions for camera-locked materials."""
    import bpy
    from .runtime import Runtime, Surface
    from .smoke import _mesh
    from ..concept_lock import export_object

    rt = Runtime(bindings, dna)
    head = next(
        i
        for i in rt.reader.getMeshIndicesForLOD(0)
        if rt.reader.getMeshName(i).startswith("head_")
    )
    obj = _mesh(Surface(rt.reader, head), rt, Path(destination).parent)
    with np.load(pose) as data:
        obj.data.vertices.foreach_set("co", data["head"].astype("f4").ravel())
    obj.data.update()
    bpy.context.view_layer.update()
    export_object(obj, destination)
