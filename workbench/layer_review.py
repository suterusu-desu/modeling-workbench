"""Evaluate layered ICT skin in Blender's own tessellation."""

import numpy as np


def tessellate(points, quads):
    import bpy

    mesh = bpy.data.meshes.new("Measure native skin")
    try:
        mesh.from_pydata(points.tolist(), [], quads.tolist())
        mesh.calc_loop_triangles()
        faces = np.empty(len(mesh.loop_triangles) * 3, "i4")
        owners = np.empty(len(mesh.loop_triangles), "i4")
        mesh.loop_triangles.foreach_get("vertices", faces)
        mesh.loop_triangles.foreach_get("polygon_index", owners)
        return faces.reshape(-1, 3), owners
    finally:
        bpy.data.meshes.remove(mesh)


def contact_pairs(p, t):
    from mathutils.bvhtree import BVHTree

    tree = BVHTree.FromPolygons(p.tolist(), t.tolist(), all_triangles=True)
    pairs = np.asarray(tree.overlap(tree), int).reshape(-1, 2)
    pairs = pairs[pairs[:, 0] < pairs[:, 1]]
    if not len(pairs):
        return pairs
    shared = (t[pairs[:, 0], :, None] == t[pairs[:, 1], None, :]).any(axis=(1, 2))
    return pairs[~shared]


def inspect_shape(path, output):
    data = np.load(path)
    p, q = data["p"], data["q"]
    t, owners = tessellate(p, q)
    exterior = data["exterior"][owners]
    pairs = contact_pairs(p, t)
    report = {
        "exterior_pairs": int(exterior[pairs].all(1).sum()),
        "exterior_lining_pairs": int((exterior[pairs].sum(1) == 1).sum()),
        "lining_pairs": int((~exterior[pairs]).all(1).sum()),
    }
    np.savez(output, tri=t, owners=owners, pairs=pairs, **report)
    return report


def distances(archive, output, *, witness=None, witness_region="outer eyelids"):
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from .skin_gate import regions
    from .surface_visibility import areas
    from .cage_inspect import stats
    import json

    d = np.load(archive)
    p, t, rest, lm = d["p"], d["tri"], d["rest"], d["lm"]
    ref = d["source"]
    mm = float(d["mm"])

    def tree(p, t):
        return BVHTree.FromPolygons(p.tolist(), t.tolist(), all_triangles=True)

    def samples(v, tri):
        area, mass = areas(v, tri)
        i = np.unique(tri)
        return np.vstack((v[i], v[tri].mean(1))), np.r_[mass[i], area] / 2, i

    carrier = tree(p, t)
    a, w, i = samples(p, t)
    masks = regions(np.vstack((rest[i], rest[t].mean(1))), lm)
    result = {}
    audit = {}
    for label in ("observed", "under_hair"):
        ref_t = d[label]
        if not len(ref_t):
            result[label + "_to_skin"] = {}
            continue
        b, v, _ = samples(ref, ref_t)
        if witness is None:
            hits = np.array([carrier.find_nearest(Vector(x))[2:] for x in b])
        else:
            def nearest(x):
                pt, normal, face, distance = carrier.find_nearest(Vector(x))
                return (*pt, face, distance)
            samples_hit = np.array([nearest(x) for x in b])
            hits = samples_hit[:,3:]

        mask = regions(rest[t].mean(1)[hits[:, 0].astype(int)], lm)
        if witness is not None:
            lid = mask[witness_region]
            audit.update({label+"_points": b[lid], label+"_mm": hits[lid,1]*mm, label+"_weight":v[lid],
                          label+"_nearest_face":t[hits[lid,0].astype(int)],label+"_closest":samples_hit[lid,:3]})
        result[label + "_to_skin"] = {
            k: stats(hits[:, 1], m, mm, b, v, 0.30)
            for k, m in mask.items()
            if m.any() and v[m].sum() > 0
        }
    target = tree(ref, np.vstack((d["observed"], d["under_hair"])))
    if witness is not None:
        nearest = [target.find_nearest(Vector(x)) for x in a]
        ds=np.array([value[3] for value in nearest])
        closest=np.array([value[0][:] for value in nearest])
    else:
        ds = np.array([target.find_nearest(Vector(x))[3] for x in a])
    if witness is not None:
        lid=masks[witness_region]
        ids=np.vstack((np.repeat(i[:,None],3,axis=1),t))
        audit.update(receiver_points=a[lid],receiver_mm=ds[lid]*mm,receiver_weight=w[lid],receiver_indices=ids[lid],receiver_closest=closest[lid])
        np.savez(witness,**audit)
    result["skin_to_target"] = {
        k: stats(ds, m, mm, a, w, 0.30) for k, m in masks.items()
    }
    with open(output, "w") as f:
        json.dump(result, f, indent=2)
    return result


def optics(points, triangles):
    from mathutils.bvhtree import BVHTree
    from .reopen_poses import evaluated

    skin = BVHTree.FromPolygons(points.tolist(), triangles.tolist(), all_triangles=True)
    report = {}
    for side in ("L", "R"):
        for prefix in ("Cornea.", "Globe."):
            name = prefix + side
            p, t = evaluated(name)
            tree = BVHTree.FromPolygons(p.tolist(), t.tolist(), all_triangles=True)
            report[name] = len(skin.overlap(tree))
    return report


def guarded_displacement(base, goal, triangles, *, obstacles=(), inherited_pairs=()):
    """Backtrack a local skin correction on intersecting faces until its measured shell is clear."""
    from mathutils.bvhtree import BVHTree

    obstacle_trees = [
        BVHTree.FromPolygons(v.tolist(), f.tolist(), all_triangles=True)
        for v, f in obstacles
    ]
    inherited = {tuple(pair) for pair in inherited_pairs}
    start = np.asarray(base, float)
    delta = np.asarray(goal, float) - start
    scale = np.ones(len(start))
    history = []
    for _ in range(40):
        current = start + scale[:, None] * delta
        pairs = contact_pairs(current, triangles)
        if inherited:
            pairs = np.asarray(
                [p for p in pairs if tuple(p) not in inherited], dtype=int
            ).reshape(-1, 2)
        touched = pairs.ravel().tolist()
        collisions = 0
        if obstacle_trees:
            shell = BVHTree.FromPolygons(
                current.tolist(), triangles.tolist(), all_triangles=True
            )
            for obstacle in obstacle_trees:
                overlaps = shell.overlap(obstacle)
                touched.extend(i for i, _ in overlaps)
                collisions += len(overlaps)
        history.append(len(pairs) + collisions)
        if not touched:
            return current, dict(
                contact_history=history, limited_vertices=int((scale < 1).sum())
            )
        vertices = np.unique(triangles[touched])
        if not np.any(scale[vertices, None] * delta[vertices]):
            raise ValueError("Contact already present in baseline")
        scale[vertices] *= 0.5
        scale[scale < 1e-6] = 0
    raise ValueError("Contact-limited displacement did not converge")
