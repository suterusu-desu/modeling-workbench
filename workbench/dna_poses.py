"""Evaluate and audit Veteran's LOD0 motion in the measured capture coordinate system."""

import json
from pathlib import Path

import numpy as np

from .dna_runtime import Runtime, Surface, controls


def expressions():
    return {
        label: {"CTRL_expressions." + key: value for key, value in inputs.items()}
        for label, inputs in {
            "gentle-smile": {
                "mouthCornerPullL": 0.33,
                "mouthCornerPullR": 0.33,
                "eyeCheekRaiseL": 0.09,
                "eyeCheekRaiseR": 0.09,
            },
            "jaw-open": {"jawOpen": 0.45},
            "brow-furrow": {"browDownL": 0.48, "browDownR": 0.48},
            **{
                "gaze-" + k.lower(): {"eyeLook" + k + side: 0.35 for side in "LR"}
                for k in ("Up", "Down", "Left", "Right")
            },
        }.items()
    }


def poses(bindings, dna, root, *, performer=None):
    from mathutils.bvhtree import BVHTree
    from .layer_review import contact_pairs, tessellate

    root = Path(root)
    out = root / "poses"
    out.mkdir(exist_ok=True)
    rt = Runtime(bindings, dna)
    reg = json.loads((root / "lookdev/registration.json").read_text())
    r, t = np.array(reg["rotation"]), np.array(reg["translation"])
    parts = {
        rt.reader.getMeshName(i).split("_")[0]: Surface(rt.reader, i)
        for i in rt.reader.getMeshIndicesForLOD(0)
    }
    inv = np.linalg.inv(rt.global_joints(rt.evaluate({})[0]))
    map_names = [
        rt.reader.getAnimatedMapName(i) for i in range(rt.reader.getAnimatedMapCount())
    ]
    triangles = {
        k: tessellate(s.rest, np.asarray(s.faces, dtype=object))[0]
        for k, s in parts.items()
        if k in ("head", "eyeLeft", "eyeRight")
    }
    report = {}
    last, previous = None, None
    manifest = {}
    for name, raw in (
        [("neutral", {})]
        + [(str(f), controls(f)) for f in range(105)]
        + list(expressions().items())
    ):
        if raw == last:
            manifest[name] = previous
            continue
        if performer is None:
            output = rt.evaluate(raw)
            skel = rt.global_joints(output[0]) @ inv
            geom = {
                k: (s.deform(skel, output[2]) @ rt.to_blender @ r + t).astype("f4")
                for k, s in parts.items()
            }
        else:
            geom, output, _ = performer.evaluate(raw)
        head = geom["head"]
        tri = triangles["head"]
        pairs = contact_pairs(head, tri)
        skin = BVHTree.FromPolygons(head.tolist(), tri.tolist(), all_triangles=True)
        centers = head[tri].mean(1)
        orbital = np.zeros(len(tri), bool)
        contacts = {}
        for eye in ("eyeLeft", "eyeRight"):
            globe = geom[eye]
            eye_tri = triangles[eye]
            center = np.mean(globe, 0)
            radius = np.max(np.linalg.norm(globe - center, axis=1))
            orbital |= (np.linalg.norm(centers - center, axis=1) < radius * 1.6) & (
                centers[:, 0] > center[0]
            )
            overlap = np.array(
                skin.overlap(
                    BVHTree.FromPolygons(
                        globe.tolist(), eye_tri.tolist(), all_triangles=True
                    )
                ),
                int,
            ).reshape(-1, 2)
            # The DNA eyeball includes posterior geometry inside the socket. Report both the
            # complete globe and the anterior third, which contains the transparent corneal dome.
            anterior = globe[eye_tri].mean(1)[:, 0] > (
                globe[:, 0].min() + 2 * np.ptp(globe[:, 0]) / 3
            )
            contacts[eye] = {
                "globe_triangle_pairs": len(overlap),
                "anterior_triangle_pairs": int(anterior[overlap[:, 1]].sum()),
            }
        report[name] = {
            "head_self_pairs": len(pairs),
            "orbital_self_pairs": int(orbital[pairs].all(1).sum()),
            **contacts,
        }
        np.savez(out / (name + ".npz"), **geom, weights=output[3])
        manifest[name] = name
        previous, last = name, raw
    (out / "poses.json").write_text(
        json.dumps(
            {"poses": manifest, "maps": map_names, "fps": 200, "contacts": report},
            indent=2,
        )
    )


def regions(bindings, dna, root, archive):
    from mathutils.bvhtree import BVHTree
    from .skin_gate import regions as masks
    from .layer_review import tessellate
    from .surface_visibility import areas, weighted_percentile
    from .dna_runtime import Runtime, Surface

    root = Path(root)
    rt = Runtime(bindings, dna)
    s = Surface(rt.reader, rt.reader.getMeshIndicesForLOD(0)[0])
    head = np.load(root / "poses/neutral.npz")["head"]
    tri = tessellate(head, np.asarray(s.faces, dtype=object))[0]
    tree = BVHTree.FromPolygons(head.tolist(), tri.tolist(), all_triangles=True)
    d = np.load(archive)
    frame = np.array(json.loads((root / "input/export.json").read_text())["frame"])

    def transform(p):
        return p @ frame[:3, :3].T + frame[:3, 3]

    source = transform(d["source"])
    faces = d["observed"]
    pos = source[faces].mean(1)
    area, _ = areas(source, faces)
    visible = transform(d["p"])
    ict = BVHTree.FromPolygons(visible.tolist(), d["tri"].tolist(), all_triangles=True)
    # Compute observed-source to fitted-skin distances. Reuse anatomical assignment
    # from the previously registered ICT carrier, independently of the DNA surface.
    hits = np.array(
        [(ict.find_nearest(x)[2], tree.find_nearest(x)[3] * 1000) for x in pos]
    )
    labels = masks(d["rest"][d["tri"]].mean(1)[hits[:, 0].astype(int)], d["lm"])
    report = {}
    for label, mask in labels.items():
        values, weights = hits[mask, 1], area[mask]
        report[label] = {
            "samples": len(values),
            "p50_mm": float(weighted_percentile(values, weights, 0.50)),
            "p95_mm": float(weighted_percentile(values, weights, 0.95)),
        }
    (root / "lookdev/regions.json").write_text(json.dumps(report, indent=2))
