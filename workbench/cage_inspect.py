"""Native Blender nearest-surface measurements and registered portrait pair."""

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from pathlib import Path

from . import face_fit, inspect, seamless_head


def regions(p):
    x, y, z = p.T
    side = np.abs(x)
    masks = {
        "lid region": (side > 0.013)
        & (side < 0.055)
        & (z > 0.020)
        & (z < 0.047)
        & (y < -0.060),
        "brows": (side > 0.012)
        & (side < 0.060)
        & (z >= 0.047)
        & (z < 0.069)
        & (y < -0.051),
        "bridge and alae": (side < 0.026) & (z > -0.024) & (z < 0.041) & (y < -0.086),
        "lips": (side < 0.037) & (z > -0.058) & (z < -0.019) & (y < -0.088),
        "cheeks": (side > 0.031)
        & (side < 0.070)
        & (z > -0.039)
        & (z < 0.017)
        & (y < -0.041),
        "jaw": (z > -0.090) & (z <= -0.049) & (y < 0.001),
        "ears": (side > 0.068) & (y > -0.040) & (z > -0.041) & (z < 0.050),
    }
    masks["head above collar"] = z > -0.085
    return masks


def stats(distances, mask, mm):
    d = distances[mask] * mm
    if not len(d):
        raise ValueError("Empty anatomical evidence region")
    return dict(
        samples=len(d),
        p95_mm=float(np.percentile(d, 95)),
        max_mm=float(d.max()),
        over_half_mm=int(np.count_nonzero(d >= 0.5)),
    )


def measure(out, job):
    folder = Path(job["cage"])
    arrays = np.load(folder / "seed.npz")
    rest, quads = arrays["rest"], arrays["quads"]
    fitted = np.load(folder / "fitted.npy")
    skin = bpy.data.objects["Wrapped skin"]
    actual = face_fit.points(skin).astype("f4")
    from mathutils.kdtree import KDTree

    index = KDTree(len(actual))
    for i, v in enumerate(actual):
        index.insert(Vector(v), i)
    index.balance()
    error = max(index.find(Vector(v))[2] for v in fitted)
    if len(actual) != len(fitted) or error > 1.0e-6:
        raise ValueError(
            f"Native neutral differs from cage output: {len(actual)}/{len(fitted)}, max {error:g}"
        )
    diameters = []
    for side in ("L", "R"):
        p = face_fit.points(bpy.data.objects["Globe." + side])
        center = (p.max(0) + p.min(0)) / 2
        diameters.append(float(2 * np.median(np.linalg.norm(p - center, axis=1))))
    mm = 24 / np.mean(diameters)
    scan = seamless_head.registered_scan(job["guide"])
    master = BVHTree.FromObject(scan, bpy.context.evaluated_depsgraph_get())
    local, world = scan.matrix_world.inverted(), scan.matrix_world
    # Use Blender's native tessellation: a nonplanar quad's two diagonals
    # can give different surface distances around the ears and eyelids.
    with np.load(folder.parent / "skin-maps/receiver.npz") as receiver:
        tris = quads.ravel()[receiver["tri"]]
    tree = BVHTree.FromPolygons(fitted.tolist(), tris.tolist(), all_triangles=True)
    samples = np.vstack((fitted, fitted[tris].mean(1)))
    ref = np.vstack((rest, rest[tris].mean(1)))
    distances = np.array(
        [
            (world @ master.find_nearest(local @ Vector(p))[0] - Vector(p)).length
            for p in samples
        ]
    )
    forward = {name: stats(distances, m, mm) for name, m in regions(ref).items()}
    # All original vertices contribute, including source lash/beard relief.
    # Report the collar separately from source points assigned to craniofacial
    # triangles. An open ICT mouth/eye has no skin inside its aperture.
    src = face_fit.points(scan)
    hit = np.array([tree.find_nearest(Vector(p))[2:] for p in src])
    owner = hit[:, 0].astype(int)
    canon = rest[tris].mean(1)[owner]
    reverse = {name: stats(hit[:, 1], m, mm) for name, m in regions(canon).items()}
    # The raw Tripo eye surface fills the photographed opening. Measure it
    # separately against the real globe/cornea without discarding its samples
    # from the conservative skin-only nearest-surface diagnostics above.
    ocular = {}
    import json

    curves = json.loads((folder / "master.json").read_text()).get("apertures", {})
    for side, pair in curves.items():
        upper, lower = map(np.asarray, pair)
        x, y, z = src.T
        lo, hi = upper[0, 0], upper[-1, 0]
        eye = bpy.data.objects["Globe." + side]
        pole = eye.matrix_world.translation
        visible = (
            (x > lo)
            & (x < hi)
            & (y < pole.y)
            & (z <= np.interp(x, upper[:, 0], upper[:, 1]))
            & (z >= np.interp(x, lower[:, 0], lower[:, 1]))
        )
        if not visible.any():
            raise ValueError("Measured pupil aperture has no source surface")
        distances = []
        for prefix in ("Globe.", "Cornea."):
            optic = bpy.data.objects[prefix + side]
            xyz = face_fit.points(optic)
            eye_tree = BVHTree.FromPolygons(
                xyz.tolist(), [list(f.vertices) for f in optic.data.polygons]
            )
            distances.append(
                np.array([eye_tree.find_nearest(Vector(v))[3] for v in src[visible]])
            )
        d = np.minimum(*distances)
        ocular[side] = stats(d, np.ones(len(d), dtype=bool), mm)
    limit = 0.5
    exceed = (
        max(t["max_mm"] for view in (forward, reverse) for t in view.values()) >= limit
    )
    # Native blend retains visibility properties that glTF does not encode.
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH":
            obj.hide_render = obj.name not in (
                "Wrapped skin",
                "Mouth cavity and dentition",
                "Globe.L",
                "Globe.R",
                "Cornea.L",
                "Cornea.R",
            ) and not obj.name.startswith("Lid waterline")
    target = np.asarray(job["target"])
    width = job["width"]
    bounds = {
        "bounds": [(target - 0.65 * width).tolist(), (target + 0.65 * width).tolist()]
    }
    view = dict(
        target=target.tolist(), width=width, azimuth=0, elevation=0, studio=True
    )
    d = out / "fitted"
    d.mkdir(exist_ok=True)
    inspect.render(d, bounds, view=view, turntable=False)
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH":
            obj.hide_render = obj != scan
    d = out / "master"
    d.mkdir(exist_ok=True)
    inspect.render(d, bounds, view=view, turntable=False)
    return dict(
        status="hold: distance exceeds limit" if exceed else "awaiting visual review",
        threshold_mm=limit,
        scale_basis="24 mm globe diameter, mean measured native globes",
        units_to_mm=float(mm),
        globe_diameters=diameters,
        fitted_to_master=forward,
        master_to_fitted=reverse,
        raw_eye_to_optical_surface=ocular,
        raw_sample_count=len(src),
        fitted_sample_count=len(samples),
    )
