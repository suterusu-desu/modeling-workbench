"""Native Blender nearest-surface measurements and registered portrait pair."""

import json

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from pathlib import Path

from . import face_fit, inspect, seamless_head


from .skin_gate import regions, passed, LIMITS
from .surface_visibility import areas, weighted_percentile


def stats(distances, mask, mm, points=None, weights=None, limit=LIMITS["p95_mm"]):
    d = distances[mask] * mm
    if not len(d):
        raise ValueError("Empty anatomical evidence region")
    return dict(
        **(
            {"worst_world": points[np.flatnonzero(mask)[np.argmax(d)]].tolist()}
            if points is not None
            else {}
        ),
        samples=len(d),
        sample_p95_mm=float(np.percentile(d, 95)),
        p95_mm=float(np.percentile(d, 95))
        if weights is None
        else weighted_percentile(d, weights[mask], 0.95),
        max_mm=float(d.max()),
        over_p95_limit=int(np.count_nonzero(d > limit)),
    )


def measure(out, job):
    limit = float(job.get("limit_mm", LIMITS["p95_mm"]))
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("Invalid regional tolerance")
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
    with np.load(out / "outer-support.npz") as support:
        src = support["raw"]
        raw_faces = support["raw_faces"]
        raw_valid = support["raw_valid"]
        outer = support["outer"]
        visible = support["visible_outer"]
    master = BVHTree.FromPolygons(src.tolist(), raw_faces.tolist(), all_triangles=True)
    with np.load(folder.parent / "skin-maps/receiver.npz") as receiver:
        all_tri = quads.ravel()[receiver["tri"]]
        tris = all_tri[visible]
    tree = BVHTree.FromPolygons(fitted.tolist(), tris.tolist(), all_triangles=True)
    vertices = np.unique(tris)
    samples = np.vstack((fitted[vertices], fitted[tris].mean(1)))
    ref = np.vstack((rest[vertices], rest[tris].mean(1)))
    area, mass = areas(fitted, tris)
    measure = np.r_[mass[vertices], area] * 0.5
    distances = np.array([master.find_nearest(Vector(p))[3] for p in samples])
    lm = arrays["landmark_rest"]
    forward = {
        name: stats(distances, m, mm, samples, measure, limit)
        for name, m in regions(ref, lm).items()
    }
    raw_area, raw_mass = areas(src, raw_faces)
    raw_outer = np.vstack((src[raw_valid], src[raw_faces].mean(1)))
    raw_weights = np.r_[raw_mass[raw_valid], raw_area] * 0.5
    hit = np.array([tree.find_nearest(Vector(p))[2:] for p in raw_outer])
    owner = hit[:, 0].astype(int)
    canon = rest[tris].mean(1)[owner]
    reverse = {
        name: stats(hit[:, 1], m, mm, raw_outer, raw_weights, limit)
        for name, m in regions(canon, lm).items()
    }
    tris = all_tri[outer]
    contacts_tree = BVHTree.FromPolygons(
        fitted.tolist(), tris.tolist(), all_triangles=True
    )
    overlaps = contacts_tree.overlap(contacts_tree)
    region_masks = regions(rest[tris].mean(1), lm)
    counts = {name: 0 for name in region_masks}
    intersecting = set()
    for i, j in overlaps:
        if i >= j or np.isin(tris[i], tris[j]).any():
            continue
        intersecting.update((i, j))
    for name, m in region_masks.items():
        counts[name] = (
            int(np.count_nonzero(m[list(intersecting)])) if intersecting else 0
        )
    # Compare front-visible original eye geometry to the actual optical surfaces
    # separately. Recess walls and overlying lashes are present in the raw GLB.
    ocular = {}
    optic_contacts = {}
    curves = json.loads((folder / "master.json").read_text())["apertures"]
    local = scan.matrix_world.inverted()
    world = scan.matrix_world
    raw_tree = BVHTree.FromObject(scan, bpy.context.evaluated_depsgraph_get())
    for side, (upper, lower) in curves.items():
        upper, lower = map(np.asarray, (upper, lower))
        points = []
        for x in np.linspace(upper[0, 0], upper[-1, 0], 63)[1:-1]:
            lo, hi = [np.interp(x, line[:, 0], line[:, 1]) for line in (lower, upper)]
            for z in np.linspace(lo, hi, 17)[1:-1]:
                location = raw_tree.ray_cast(
                    local @ Vector((x, -1, z)), local.to_3x3() @ Vector((0, 1, 0))
                )[0]
                if location is not None:
                    points.append(world @ location)
        distances = []
        for prefix in ("Globe.", "Cornea."):
            optic = bpy.data.objects[prefix + side]
            ot = BVHTree.FromPolygons(
                face_fit.points(optic).tolist(),
                [list(f.vertices) for f in optic.data.polygons],
            )
            distances.append([ot.find_nearest(v)[3] for v in points])
            if job.get("raw_visible"):
                optic_contacts[prefix + side] = len(contacts_tree.overlap(ot))
        d = np.minimum(*distances)
        ocular[side] = stats(d, np.ones(len(d), dtype=bool), mm)
    exceed = not passed((forward, reverse), limit) or bool(intersecting)
    # Native blend retains visibility properties that glTF does not encode.
    if job.get("portraits", True):
        portraits(out, job, scan)
    return dict(
        status="hold: distance exceeds limit" if exceed else "awaiting visual review",
        threshold_mm={"p95_mm": limit},
        intersecting_exterior_triangles=len(intersecting),
        self_intersection_by_region=counts,
        mask_version="visible-area-raw-skin-v1" if job.get("raw_visible") else "visible-area-filtered-skin-v3"
        if job["filtered"]
        else "raw-master-legacy",
        skin_quads=len(quads),
        texture_size=[
            list(bpy.data.images[n.image.name].size)
            for n in skin.data.materials[0].node_tree.nodes
            if n.type == "TEX_IMAGE"
        ],
        sampling="Visible exterior triangle area, half at centroids and half at vertices; 56 outward views",
        scale_basis="24 mm globe diameter, mean measured native globes",
        units_to_mm=float(mm),
        globe_diameters=diameters,
        fitted_to_master=forward,
        master_to_fitted=reverse,
        raw_eye_to_optical_surface=ocular,
        exterior_optical_triangle_pairs=optic_contacts,
        raw_sample_count=len(src),
        fitted_sample_count=len(samples),
    )


def portraits(out, job, scan):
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
