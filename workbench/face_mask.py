"""Graft the expressive front patch onto the scan's own stationary perimeter."""

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from . import face_fit as fit


def components(faces):
    pending = set(faces)
    while pending:
        group = set()
        todo = [pending.pop()]
        while todo:
            f = todo.pop()
            group.add(f)
            for e in f.edges:
                for near in e.link_faces:
                    if near in pending:
                        pending.remove(near)
                        todo.append(near)
        yield group


def outline(edges):
    """Traverse the largest simple boundary (ignoring the lips and eyelid apertures)."""
    edges = set(edges)
    loops = []
    while edges:
        e = edges.pop()
        ring = [e.verts[0]]
        v = e.verts[1]
        while v != ring[0]:
            ring.append(v)
            nxt = next((a for a in v.link_edges if a in edges), None)
            if nxt is None:
                break
            edges.remove(nxt)
            v = nxt.other_vert(v)
        if v == ring[0] and len(ring) > 2:
            loops.append(ring)
    if not loops:
        raise ValueError("No closed facial graft perimeter")
    return max(
        loops,
        key=lambda ring: sum(
            (v.co - ring[i - 1].co).length for i, v in enumerate(ring)
        ),
    )


def default_rows(xyz, lm, scale):
    floor = xyz[:, 2].min()
    height = np.ptp(xyz[:, 2])
    cx = (xyz[:, 0].max() + xyz[:, 0].min()) / 2
    x = (lm[:, 0] - cx) / height
    z = (lm[:, 2] - floor) / height
    left = min(x[36], x[45])
    right = max(x[36], x[45])
    mid = (left + right) / 2
    half = (right - left) / 2
    brow = max(z[19], z[24])
    base = z[8] + 0.007 * scale / height
    mouth = z[57]
    eye = (z[36] + z[45]) / 2
    return [
        [a, mid - half * w, mid + half * w]
        for a, w in sorted(
            [
                (base, 0.24),
                (mouth - 0.006 * scale / height, 0.75),
                (z[33], 1.1),
                (eye, 1.18),
                (brow + 0.006 * scale / height, 1.07),
                (brow + 0.016 * scale / height, 0.36),
            ]
        )
    ]


def graft(source, facial, pos, lm, height, options, bake):
    # A row-wise silhouette follows the visible skin between hairline and jawline.
    # Each row is (world height, left, right), normalized to the character bounds.
    xyz = fit.points(source)
    cx = (xyz[:, 0].min() + xyz[:, 0].max()) * 0.5
    floor = xyz[:, 2].min()
    rows = np.array(options["mask_rows"], float)
    if (
        rows.ndim != 2
        or rows.shape[1] != 3
        or len(rows) < 4
        or np.any(np.diff(rows[:, 0]) <= 0)
        or np.any(rows[:, 1] >= rows[:, 2])
    ):
        raise ValueError("Invalid skin mask contour")
    mid_y = np.mean(pos[lm[[0, 16]], 1])

    def normalized(p):
        z = (p[2] - floor) / height
        left, right = (np.interp(z, rows[:, 0], rows[:, i]) for i in (1, 2))
        return z, ((p[0] - cx) / height - (left + right) / 2) / max(
            (right - left) / 2, 1e-6
        )

    def inside(p, factor=1.0):
        z, x = normalized(p)
        return rows[0, 0] < z < rows[-1, 0] and abs(x) < factor and p[1] < mid_y

    def clean(bm):
        bmesh.ops.delete(
            bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS"
        )

    # Merge only coincident UV splits around the working patch. UVs stay per corner.
    surf = bmesh.new()
    surf.from_mesh(source.data)
    matrix = source.matrix_world
    verts = [v for v in surf.verts if inside(matrix @ v.co, 1.35)]
    bmesh.ops.remove_doubles(surf, verts=verts, dist=height * 1e-7)
    keep = set(f for f in surf.faces if inside(matrix @ f.calc_center_median()))
    if not keep:
        raise ValueError("Mask missed source")
    cut = max(components(keep), key=len)
    # Disconnected overhanging locks survive the cut and never enter the bake scene.
    border = outline(
        e
        for e in {e for f in cut for e in f.edges}
        if sum(f in cut for f in e.link_faces) == 1
    )
    boundary_src = [matrix @ v.co for v in border]
    joint = options["head_bone"]
    source_head = source.vertex_groups.get(joint)
    if source_head:
        layer = surf.verts.layers.deform.verify()
        for vertex in border:
            vertex[layer].clear()
            vertex[layer][source_head.index] = 1.0
    source_faces = len(surf.faces)
    surf.faces.index_update()
    face_ids = {f.index for f in cut}
    skin_bm = surf.copy()
    skin_bm.faces.index_update()
    skin_bm.faces.ensure_lookup_table()
    bmesh.ops.delete(
        skin_bm,
        geom=[f for f in skin_bm.faces if f.index not in face_ids],
        context="FACES",
    )
    clean(skin_bm)
    proxy = source.copy()
    proxy.data = source.data.copy()
    bpy.context.collection.objects.link(proxy)
    skin_bm.to_mesh(proxy.data)
    skin_bm.free()
    proxy.name = "Scan skin only"
    # Preserve all protected source faces, with their original 3-D positions and UVs.
    bmesh.ops.delete(surf, geom=list(cut), context="FACES")
    clean(surf)
    surf.to_mesh(source.data)
    surf.free()
    lookup = BVHTree.FromPolygons(
        fit.points(proxy).tolist(), [list(f.vertices) for f in proxy.data.polygons]
    )
    bm = bmesh.new()
    bm.from_mesh(facial.data)
    bm.verts.ensure_lookup_table()
    keep = [
        f
        for f in bm.faces
        if f.material_index == 0 and inside(f.calc_center_median(), 0.955)
    ]
    region = max(components(keep), key=len)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f not in region], context="FACES")
    clean(bm)
    ring = outline(e for e in bm.edges if e.is_boundary)
    face_origin = np.mean(np.asarray([v.co[:] for v in ring]), axis=0)
    # Blend the final two surface rings onto scan skin and fade all morph displacement
    # to zero before the seam. Mouth, lid and brow controls stay local to the mask.
    from mathutils.kdtree import KDTree

    tree = KDTree(len(ring))
    for i, v in enumerate(ring):
        tree.insert(v.co, i)
    tree.balance()
    shape_layers = list(bm.verts.layers.shape.values())
    for v in bm.verts:
        dist = tree.find(v.co)[2]
        if dist >= height * 0.006:
            continue
        t = np.clip(dist / (height * 0.006), 0, 1)
        t = t * t * (3 - 2 * t)
        base = v.co.copy()
        near = lookup.find_nearest(base)[0]
        if near is None:
            continue
        rest = base.lerp(near, float(1 - t))
        for layer in shape_layers:
            v[layer] = rest + (v[layer] - base) * t
        v.co = rest

    # Add a narrow annulus with the actual scan's rim coordinates. Zipper
    # triangulation handles dissimilar tessellations without poles or neck cuts.
    def phase(p):
        return np.arctan2(p[2] - face_origin[2], p[0] - face_origin[0])

    def ordered(seq, co):
        angles = np.unwrap([phase(co(v)) for v in seq] + [phase(co(seq[0]))])
        if angles[-1] < angles[0]:
            seq = list(reversed(seq))
        start = min(range(len(seq)), key=lambda i: phase(co(seq[i])))
        return seq[start:] + seq[:start]

    inner = ordered(ring, lambda v: v.co)
    outer = ordered([bm.verts.new(p) for p in boundary_src], lambda v: v.co)
    # All rim vertices are carried by the original head joint.
    deform = bm.verts.layers.deform.verify()
    head = facial.vertex_groups[joint].index
    for v in outer:
        for layer in shape_layers:
            v[layer] = v.co
        v[deform][head] = 1.0

    def length(seq):
        points = np.asarray([v.co[:] for v in seq])
        lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
        return np.r_[0, np.cumsum(lengths) / sum(lengths)]

    a, b = length(inner), length(outer)
    i = j = 0
    uv = bm.loops.layers.uv.active
    rim_uv = {v: next(l[uv].uv.copy() for l in v.link_loops) for v in inner}
    for v in outer:
        n = min(inner, key=lambda u: (u.co - v.co).length_squared)
        rim_uv[v] = rim_uv[n].copy()
    while i < len(inner) or j < len(outer):
        u, v = inner[i % len(inner)], outer[j % len(outer)]
        if i < len(inner) and (j == len(outer) or a[i + 1] < b[j + 1]):
            i += 1
            poly = (u, v, inner[i % len(inner)])
        else:
            j += 1
            poly = (u, v, outer[j % len(outer)])
        f = bm.faces.new(poly)
        f.smooth = True
        for l in f.loops:
            l[uv].uv = rim_uv[l.vert]
    bm.normal_update()
    bm.to_mesh(facial.data)
    bm.free()
    facial.data.update()
    # Occluded bangs, scalp, ears, collar and neck are absent from this bake.
    # A reduced UV chart may span several source islands. For a multipart assembly,
    # sample its original bare bust in the same fitted coordinates.
    if guide := options.get("source_skin"):
        from .blender import load_asset
        from pathlib import Path
        from mathutils import Matrix

        before = set(bpy.context.scene.objects)
        load_asset(Path(guide["path"]))
        imported = set(bpy.context.scene.objects) - before
        high = next(
            (o for o in imported if o.type == "MESH" and o.name == guide["mesh"]), None
        )
        if high is None:
            raise ValueError("Could not locate the registered high-detail bare skin")
        world = (
            Matrix.Translation(Vector(guide["translation"]))
            @ Matrix.Scale(float(guide["scale"]), 4)
            @ high.matrix_world
        )
        high.parent = None
        high.matrix_world = world
        for item in imported - {high}:
            bpy.data.objects.remove(item, do_unlink=True)
        patch = bmesh.new()
        patch.from_mesh(high.data)
        bmesh.ops.delete(
            patch,
            geom=[
                f
                for f in patch.faces
                if not inside(world @ f.calc_center_median(), 1.25)
            ],
            context="FACES",
        )
        clean(patch)
        patch.to_mesh(high.data)
        patch.free()
        if not high.data.polygons:
            raise ValueError("The high-detail skin guide missed the facial mask")
        bpy.data.objects.remove(proxy, do_unlink=True)
        proxy = high
        bpy.context.view_layer.update()
    maps = bake(
        proxy,
        facial,
        int(options.get("texture_size", 4096)),
        bool(options.get("front_landmarks")),
    )
    bpy.data.objects.remove(proxy, do_unlink=True)
    return {
        "source_faces": source_faces,
        "removed_front_faces": len(face_ids),
        "stationary_rim_vertices": len(outer),
        "maps": maps,
    }
