"""Bind tapered brow hairs, lash-card tips and feathered hidden-skin masks to the DNA head."""

import json
from pathlib import Path

import numpy as np


def anatomy(root, fit):
    root = Path(root)
    guide = json.loads(Path(fit).read_text())["landmarks"]
    m = np.array(json.loads((root / "input/export.json").read_text())["frame"])
    points = np.array([guide[str(i)] for i in range(68)]) @ m[:3, :3].T + m[:3, 3]
    (root / "anatomy.json").write_text(
        json.dumps(
            {
                "brows": [points[17:22].tolist(), points[22:27].tolist()],
                "lips": points[60:68].tolist(),
            }
        )
    )


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def silhouette(line, y):
    order = np.argsort(abs(line[:, 1]))
    x = abs(line[order, 1])
    # A smooth low-degree arc through the registered brow landmarks.
    t = (np.abs(y) - x[0]) / (x[-1] - x[0])
    z = np.polynomial.Polynomial.fit((x - x[0]) / (x[-1] - x[0]), line[order, 2], 3)(t)
    return t, z


def masks(root, vertices, *, include_brows=True):
    guides = json.loads((Path(root) / "anatomy.json").read_text())
    x, y, z = vertices.T
    lip = np.array(guides["lips"])
    middle = np.median(lip, axis=0)
    # Inner mucosa lies behind the projected mouth seam and becomes visible
    # through jaw opening. The lateral fade preserves the exterior commissure.
    centers = np.linspace(lip[:, 1].min(), lip[:, 1].max(), 17)
    ridge = np.array(
        [
            np.quantile(
                x[(abs(y - c) < 0.003) & (abs(z - middle[2]) < 0.008) & (x > 0.08)],
                0.93,
            )
            for c in centers
        ]
    )
    depth = np.interp(y, centers, ridge) - x
    inner = np.maximum(
        smooth((depth - 0.002) / 0.002),
        smooth((0.0028 - abs(z - middle[2] + 0.001)) / 0.0016),
    )
    mouth = (
        smooth((0.033 - abs(y - middle[1])) / 0.009)
        * smooth((0.008 - abs(z - middle[2])) / 0.004)
        * smooth((x - 0.065) / 0.012)
        * inner
    )
    # Native profile camera projects the upper concha and canal onto this ellipse.
    # Both marked defects are internal to the pinna; feather before the helix.
    ear = smooth(
        (1.35 - np.hypot((x + 0.002) / 0.013, (z - 0.103) / 0.020)) / 0.36
    ) * smooth((abs(y) - 0.060) / 0.010)
    if not include_brows:
        return 1 - np.maximum(ear, mouth), mouth
    brow = np.zeros(len(x))
    for line in np.array(guides["brows"]):
        u, zc = silhouette(line, y)
        mask = (
            (np.sign(y) == np.sign(line[0, 1]))
            * smooth((u + 0.12) / 0.11)
            * smooth((1.12 - u) / 0.12)
        )
        brow = np.maximum(
            brow,
            mask * smooth((0.012 - abs(z - zc)) / 0.0045) * smooth((x - 0.061) / 0.014),
        )
    return 1 - np.maximum.reduce([ear, mouth, brow]), mouth


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def hair(root, skin, tri):
    import bpy
    from mathutils.bvhtree import BVHTree

    root = Path(root)
    tree = BVHTree.FromPolygons(skin.tolist(), tri.tolist(), all_triangles=True)
    rng = np.random.default_rng(47609)
    hosts = []
    coeff = []
    faces = []
    colors = []
    for line in np.array(json.loads((root / "anatomy.json").read_text())["brows"]):
        lo, hi = min(abs(line[:, 1])), max(abs(line[:, 1]))
        sign = np.sign(line[0, 1])
        for _ in range(1150):
            u = rng.beta(1.5, 1.65)
            y = sign * (lo + u * (hi - lo))
            _, zc = silhouette(line, y)
            spread = 0.0010 + 0.00105 * np.sin(np.pi * u)
            z = zc + np.clip(rng.normal(0, spread), -2.1 * spread, 2.1 * spread)
            length = rng.uniform(0.003, 0.0065) * (1 - 0.35 * u)
            slope = 0.95 * (1 - u) ** 2 + 0.12 + rng.normal(0, 0.16)
            centers = []
            normals = []
            ids = []
            for f in np.linspace(0, 1, 5):
                yy = y + sign * f * length
                _, arc = silhouette(line, yy)
                zz = z + arc - zc + length * (f * slope - f * f * 0.35)
                hit, n, idx, _ = tree.ray_cast((1, yy, zz), (-1, 0, 0))
                if hit is None:
                    break
                centers.append(
                    np.array(hit)
                    + np.array(n) * (0.000045 + 0.00042 * np.sin(np.pi * f * 0.85))
                )
                normals.append(n)
                ids.append(tri[idx])
            if len(ids) != 5:
                continue
            centers = np.array(centers)
            normals = np.array(normals)
            tangent = unit(np.gradient(centers, axis=0))
            side = unit(np.cross(normals, tangent))
            base = len(hosts)
            tone = rng.choice(4, p=[0.42, 0.35, 0.18, 0.05])
            radius = rng.uniform(0.000042, 0.000072)
            for j, face in enumerate(ids):
                a, b, c = skin[face]
                e = b - a
                h = c - a
                basis = np.column_stack((e, h, unit(np.cross(e, h))))
                for angle in (0, 2 * np.pi / 3, 4 * np.pi / 3):
                    v = centers[j] + radius * (1 - 0.94 * (j / 4) ** 1.4) * (
                        np.cos(angle) * side[j] + np.sin(angle) * normals[j]
                    )
                    hosts.append(face)
                    coeff.append(np.linalg.solve(basis, v - a))
                if j:
                    for i in range(3):
                        l = base + 3 * (j - 1)
                        k = (i + 1) % 3
                        faces.append([l + i, l + k, l + k + 3, l + i + 3])
                        colors.append(tone)
    hosts = np.array(hosts)
    coeff = np.array(coeff)
    mesh = bpy.data.meshes.new("Tapered eyebrow fibers")
    mesh.from_pydata(np.zeros((len(hosts), 3)).tolist(), [], faces)
    obj = bpy.data.objects.new(mesh.name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    for rgb in (
        (0.024, 0.013, 0.009),
        (0.044, 0.027, 0.018),
        (0.076, 0.046, 0.027),
        (0.14, 0.11, 0.078),
    ):
        mat = bpy.data.materials.new("Brow fiber")
        mat.use_nodes = True
        bs = mat.node_tree.nodes.get("Principled BSDF")
        bs.inputs["Base Color"].default_value = (*rgb, 1)
        bs.inputs["Roughness"].default_value = 0.48
        mesh.materials.append(mat)
    mesh.polygons.foreach_set("material_index", np.array(colors, "i4"))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))

    def update(points):
        a, b, c = points[hosts].transpose(1, 0, 2)
        e, h = b - a, c - a
        verts = (
            a
            + e * coeff[:, :1]
            + h * coeff[:, 1:2]
            + unit(np.cross(e, h)) * coeff[:, 2:]
        )
        mesh.vertices.foreach_set("co", verts.astype("f4").ravel())
        mesh.update()

    return update


def trim(lashes, rest, skin, tri, *, separate_roots=False):
    """Shorten the original cards toward their nearest embedded root on each connected strip."""
    import bmesh
    from mathutils.bvhtree import BVHTree

    from ..face_mask import components

    mesh = bmesh.new()
    mesh.from_mesh(lashes.data)
    mesh.verts.ensure_lookup_table()
    tree = BVHTree.FromPolygons(skin.tolist(), tri.tolist(), all_triangles=True)
    host = np.arange(len(rest))
    amount = np.zeros(len(rest))
    strips = []
    for group in components(mesh.faces):
        verts = np.array(sorted({v.index for face in group for v in face.verts}))
        dist = np.array([tree.find_nearest(rest[i])[3] for i in verts])
        roots = verts[dist <= np.quantile(dist, 0.20)]
        strips.append((verts, roots, rest[roots].mean(0)))
        # Root association in the anatomical lateral direction keeps the full fan.
        for i, d in zip(verts, dist):
            root = roots[
                np.argmin(
                    np.linalg.norm((rest[roots] - rest[i]) * [0.45, 1.8, 1], axis=1)
                )
            ]
            host[i] = root
            amount[i] = 0.37 * smooth((d - 0.0006) / 0.002)
    mesh.free()
    shift = np.zeros_like(rest)
    if separate_roots:
        # Preserve the ordered fan. Separate neighboring embedded roots along the lid.
        for sign in (-1, 1):
            group = sorted(
                (row for row in strips if row[2][1] * sign > 0),
                key=lambda row: row[2][1],
            )
            for left, right in zip(group, group[1:]):
                if np.linalg.norm(left[2] - right[2]) < 0.00065:
                    move = 0.5 * max(0, 0.00055 - (right[2][1] - left[2][1]))
                    shift[left[0], 1] -= move
                    shift[right[0], 1] += move
    return lambda points: points + (points[host] - points) * amount[:, None] + shift
