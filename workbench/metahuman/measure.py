"""Evaluate and audit the character's LOD0 motion in the measured capture coordinate system."""

import json
from pathlib import Path

import numpy as np

from ..layer_review import tessellate
from .media import margin_error
from .performance import eye_axis
from .runtime import Runtime, Surface, controls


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

    from ..layer_review import contact_pairs, tessellate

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


def regions(bindings, dna, root, archive, *, baselines=()):
    from mathutils.bvhtree import BVHTree

    from ..layer_review import tessellate
    from ..skin_gate import regions as masks
    from ..surface_visibility import areas, weighted_percentile
    from .runtime import Runtime, Surface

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
    tags = np.array([ict.find_nearest(x)[2] for x in pos])
    labels = masks(d["rest"][d["tri"]].mean(1)[tags], d["lm"])

    def measure_tree(surface):
        distances = np.array([surface.find_nearest(x)[3] * 1000 for x in pos])
        return {
            label: {
                "samples": int(mask.sum()),
                "p50_mm": float(weighted_percentile(distances[mask], area[mask], 0.50)),
                "p95_mm": float(weighted_percentile(distances[mask], area[mask], 0.95)),
            }
            for label, mask in labels.items()
        }

    report = measure_tree(tree)
    (root / "lookdev/regions.json").write_text(json.dumps(report, indent=2))
    if baselines:
        table = {}
        for label, path in baselines:
            neutral = np.load(path)["head"]
            baseline = BVHTree.FromPolygons(
                neutral.tolist(), tri.tolist(), all_triangles=True
            )
            table[label] = measure_tree(baseline)
        table["Canonical"] = report
        (root / "lookdev/region-comparison.json").write_text(
            json.dumps(table, indent=2)
        )


def measure(bindings, dna, root, references):
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    from ..layer_review import tessellate
    from .runtime import Runtime, Surface

    root, references = Path(root), Path(references)
    poses = root / "poses"
    meta = json.loads((poses / "poses.json").read_text())
    neutral = np.load(poses / "neutral.npz")
    rt = Runtime(bindings, dna)
    parts = {
        rt.reader.getMeshName(i).split("_")[0]: Surface(rt.reader, i)
        for i in rt.reader.getMeshIndicesForLOD(0)
    }

    def tree(role):
        points = neutral[role]
        tri = tessellate(points, np.asarray(parts[role].faces, dtype=object))[0]
        return BVHTree.FromPolygons(
            points.tolist(), tri.tolist(), all_triangles=True
        ), tri

    skin, tri = tree("head")
    eye, _ = tree("eyeLeft")
    points = neutral["eyeLeft"]
    ymin, ymax = points[:, 1].min(), points[:, 1].max()
    zmin, zmax = points[:, 2].min(), points[:, 2].max()

    def ray(surface, y, z):
        return surface.ray_cast(Vector((1, y, z)), Vector((-1, 0, 0)))

    hosts, weights = [], []
    for y in np.linspace(ymin, ymax, 141):
        previous = None
        for z in np.linspace(zmax, zmin, 161):
            s = ray(skin, y, z)
            g = ray(eye, y, z)
            if g[0] is not None and (s[0] is None or g[3] < s[3]):
                if previous is not None:
                    hit, _, idx, _ = previous
                    face = tri[idx]
                    a, b, c = neutral["head"][face]
                    uv = np.linalg.lstsq(
                        np.stack((b - a, c - a), axis=1), np.array(hit) - a, rcond=None
                    )[0]
                    hosts.append(face)
                    weights.append([1 - sum(uv), *uv])
                break
            previous = s if s[0] is not None else None
    if len(hosts) < 30:
        raise ValueError("Insufficient frontal lid/globe boundary")
    host, weights = np.array(hosts), np.array(weights)
    matrix = np.linalg.inv(
        json.loads((root / "input/export.json").read_text())["frame"]
    )

    def line(label):
        head = np.load(poses / (meta["poses"][label] + ".npz"))["head"]
        world = np.einsum("ijk,ij->ik", head[host], weights)
        return world @ matrix[:3, :3].T + matrix[:3, 3]

    np.savez(
        poses / "upper-margin.npz", **{str(f): line(str(f)) for f in range(24, 41)}
    )


def compare(root, references):
    from .media import margin_error
    from .runtime import controls

    root, references = Path(root), Path(references)
    lines = np.load(root / "poses/upper-margin.npz")
    cameras = json.loads((references / "cameras.json").read_text())
    report = {}
    for clip in sorted(references.glob("ref-blink-*/motion.npz")):
        track = np.load(clip)
        profile = "left" in clip.parent.name
        scale, offset = cameras["profile" if profile else "front"]
        camera = dict(scale=scale, offset=offset)
        rows = []
        for i, h in enumerate(track["phases"]):
            f = min(
                range(24, 41),
                key=lambda j: abs(controls(j)["CTRL_expressions.eyeBlinkL"] - h),
            )
            curve = lines[str(f)]
            # Endpoints are sorted by anatomical leftward position.
            result = margin_error(
                curve,
                np.arange(len(curve)),
                camera,
                track["x"],
                track["curves"][i, 0],
                profile=profile,
            )
            result.update(
                target_phase=float(h),
                dna_frame=f,
                reference_frame=int(track["indices"][i]),
            )
            rows.append(result)
        report[clip.parent.name] = rows
    (root / "lookdev/curves.json").write_text(json.dumps(report, indent=2))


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


def fit(root, refs):
    root, refs = Path(root), Path(refs)
    lines = np.load(root / "poses/upper-margin.npz")
    cameras = json.loads((refs / "cameras.json").read_text())
    costs = {}
    for f in range(32, 41):
        u = controls(f)["CTRL_expressions.eyeBlinkL"]
        if u > 0.75:
            continue
        errors = []
        for track in refs.glob("ref-blink-*/motion.npz"):
            a = np.load(track)
            profile = "left" in track.parent.name
            scale, offset = cameras["profile" if profile else "front"]
            line = lines[str(f)]
            result = margin_error(
                line,
                np.arange(len(line)),
                dict(scale=scale, offset=offset),
                a["x"],
                a["curves"][2, 0],
                profile=profile,
            )
            errors.append(result["mae_px"])
        costs[u] = float(np.mean(errors))
    best = min(costs, key=costs.get)
    file = root / "calibration.json"
    data = json.loads(file.read_text())
    data["half_phase_advance"] = min(0.245, max(0, best - 0.5))
    data["half_phase_fit_cost_px"] = costs
    file.write_text(json.dumps(data, indent=2))
