"""Track the upper lid as material points and project into the measured reference cameras."""

import json
from pathlib import Path

import numpy as np


def measure(bindings, dna, root, references):
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from .dna_runtime import Runtime, Surface
    from .layer_review import tessellate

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
    from .dna_runtime import controls
    from .video_parity import margin_error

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
