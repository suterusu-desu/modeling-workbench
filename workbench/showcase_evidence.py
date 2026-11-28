"""Measure the optical axis and palpebral aperture from the actual reviewed meshes."""

import json
from pathlib import Path
import numpy as np
from .dna_runtime import Runtime, Surface
from .showcase_pose import eye_axis
from .layer_review import tessellate


def eyes(bindings, dna, pilot, showcase):
    from mathutils.bvhtree import BVHTree

    rt = Runtime(bindings, dna)
    parts = {
        rt.reader.getMeshName(i).split("_")[0]: Surface(rt.reader, i)
        for i in rt.reader.getMeshIndicesForLOD(0)
        if rt.reader.getMeshName(i).startswith(("head_", "eyeLeft_", "eyeRight_"))
    }
    tri = {
        k: tessellate(s.rest, np.asarray(s.faces, dtype=object))[0]
        for k, s in parts.items()
    }
    report = {}
    for label, root in (("before", Path(pilot)), ("after", Path(showcase))):
        meta = json.loads((root / "poses/poses.json").read_text())
        report[label] = {}
        for pose in ("neutral", "jaw-open", "gaze-left", "gaze-right"):
            f = np.load(root / "poses" / (meta["poses"][pose] + ".npz"))
            skin = BVHTree.FromPolygons(
                f["head"].tolist(), tri["head"].tolist(), all_triangles=True
            )
            measure = {}
            for k in ("eyeLeft", "eyeRight"):
                p = f[k]
                s = parts[k]
                uvr = np.linalg.norm(s.uv - 0.5, axis=1)
                ix = np.concatenate(s.faces)
                pupil = p[np.unique(ix[uvr < uvr.min() + 0.02])].mean(0)
                ring = p[np.unique(ix[abs(uvr - 0.15) < 0.016])]
                eye = BVHTree.FromPolygons(
                    p.tolist(), tri[k].tolist(), all_triangles=True
                )
                ys = []
                zs = []
                for y in np.linspace(p[:, 1].min(), p[:, 1].max(), 110):
                    for z in np.linspace(p[:, 2].min(), p[:, 2].max(), 110):
                        a = skin.ray_cast((1, y, z), (-1, 0, 0))[3]
                        b = eye.ray_cast((1, y, z), (-1, 0, 0))[3]
                        if b is not None and (a is None or b < a):
                            ys.append(y)
                            zs.append(z)
                ys = np.array(ys)
                zs = np.array(zs)
                at = abs(ys - pupil[1]) < 0.0004
                cover = (ring[:, 2].max() - zs[at].max()) / np.ptp(ring[:, 2])
                measure[k] = {
                    "yaw_pitch_deg": eye_axis(p, s).tolist(),
                    "iris_covered_fraction": float(cover),
                    "pupil_fraction_across_visible_globe": float(
                        (pupil[1] - ys.min()) / np.ptp(ys)
                    ),
                }
            report[label][pose] = measure
    (Path(showcase) / "optical-verification.json").write_text(
        json.dumps(report, indent=2)
    )
