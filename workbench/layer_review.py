"""Tessellation and self-contact of native polygon meshes."""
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
