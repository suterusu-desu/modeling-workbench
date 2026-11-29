"""Sample fiber roots and pigment from a registered cage and bind them to LOD0 skin."""

import json
from pathlib import Path

import numpy as np

from .groom import unit


def sample(root, observed_archive=None, *, support_only=False):
    from scipy.ndimage import gaussian_filter
    from ..skin_transfer import scanned_surface, lookup

    root = Path(root)
    config = json.loads((root / "lookdev/source-registration.json").read_text())
    xyz, normals, faces, uv, maps = scanned_surface(config)
    relief = None
    if observed_archive is not None:
        import hashlib

        with np.load(observed_archive) as labels:
            observed = labels["observed"]
            carrier = labels["source"]
            if len(carrier) == 2 * len(xyz):
                # The measured under-hair envelope shares the raw position indices.
                # Its separation records actual projecting whiskers on the scan.
                frame = np.array(
                    json.loads((root / "input/export.json").read_text())["frame"]
                )
                relief = np.linalg.norm(
                    (carrier[: len(xyz)] - carrier[len(xyz) :]) @ frame[:3, :3].T,
                    axis=1,
                )
            if not np.array_equal(carrier[: len(xyz)], xyz):
                raise ValueError("Observed support uses different source positions")

            def packed(tri):
                return (
                    np.ascontiguousarray(np.sort(tri, axis=1), dtype="<i4")
                    .view("V12")
                    .ravel()
                )

            if not np.isin(packed(observed), packed(faces)).all():
                raise ValueError(
                    "An observed support triangle does not belong to the scan"
                )
        np.savez_compressed(
            root / "observed-cage.npz",
            source=xyz,
            observed=observed,
            relief=(np.zeros(len(xyz)) if relief is None else relief).astype("f4"),
        )
        provenance = dict(
            glb=config["path"],
            sha256=hashlib.sha256(Path(config["path"]).read_bytes()).hexdigest(),
            vertices=len(xyz),
            triangles=len(faces),
            observed_triangles=len(observed),
        )
        (root / "cage-source.json").write_text(json.dumps(provenance, indent=2))
    if support_only:
        return
    image = maps[0]
    frame = np.array(json.loads((root / "input/export.json").read_text())["frame"])
    xyz = xyz @ frame[:3, :3].T + frame[:3, 3]
    lip = np.median(json.loads((root / "anatomy.json").read_text())["lips"], axis=0)
    guides = np.array(json.loads((root / "anatomy.json").read_text())["brows"])
    a, b, c = xyz[faces].transpose(1, 0, 2)
    co = (a + b + c) / 3
    area_norm = np.cross(b - a, c - a)
    area = np.linalg.norm(area_norm, axis=1)
    n = unit(area_norm)
    tex = uv[faces].mean(1)
    # Local contrast isolates dark individual strands within each anatomical field.
    gray = image @ np.array([0.2126, 0.7152, 0.0722], dtype="f4")
    low = gaussian_filter(gray, 12)
    value = lookup(gray[:, :, None], tex)[:, 0]
    contrast = lookup(low[:, :, None], tex)[:, 0] - value
    color = lookup(image, tex) / 255.0
    x, y, z = co.T
    signed = y - lip[1]
    brow = np.zeros(len(co), bool)
    for line in guides:
        line = line[np.argsort(line[:, 1])]
        center = np.interp(y, line[:, 1], line[:, 2])
        brow |= (
            (y > line[0, 1] - 0.0015)
            & (y < line[-1, 1] + 0.0015)
            & (abs(z - center) < 0.011)
            & (x > np.interp(y, line[:, 1], line[:, 0]) - 0.007)
        )
    brow &= n[:, 0] > -0.15
    beard = (
        (z < lip[2] + 0.012)
        & (z > lip[2] - 0.076)
        & (x > lip[0] - 0.10)
        & (n[:, 0] > -0.45)
    )
    inner = (abs(signed) < 0.032) & (abs(z - lip[2]) < 0.0035)
    beard &= ~inner
    mustache = (
        beard & (z >= lip[2] + 0.002) & (abs(signed) < 0.044) & (x > lip[0] - 0.022)
    )
    goatee = beard & (z < lip[2] - 0.003) & (abs(signed) < 0.022) & (x > lip[0] - 0.018)
    rng = np.random.default_rng(2701)
    positions = []
    colors = []
    kinds = []
    protrusion = (
        np.mean(relief[faces], axis=1) if relief is not None else np.zeros(len(faces))
    )
    for kind, active, count in [
        (0, brow, 3850),
        (1, mustache, 6000),
        (1, goatee, 4500),
        (1, beard & ~mustache & ~goatee, 22000),
    ]:
        pigment = np.clip((contrast - 1.5) / 22, 0, 1) * np.clip(
            (145 - value) / 70, 0, 1
        )
        projection = np.clip((protrusion - 0.00008) / 0.0011, 0, 1)
        dark = np.clip((148 - value) / 82, 0, 1)
        score = area * active * dark**2 * (0.7 * pigment + 0.45 * projection) ** 1.3
        if kind == 0:
            score = area * active * dark**3 * (0.25 + pigment + projection)
        candidates = np.flatnonzero(score > 0)
        selected = rng.choice(
            candidates,
            min(count, len(candidates)),
            replace=False,
            p=score[candidates] / score[candidates].sum(),
        )
        u = rng.random((len(selected), 2))
        u[u.sum(1) > 1] = 1 - u[u.sum(1) > 1]
        pos = (
            a[selected]
            + (b[selected] - a[selected]) * u[:, :1]
            + (c[selected] - a[selected]) * u[:, 1:]
        )
        positions.append(
            pos
        )  # Estimate fiber pigment from local dark texels to avoid sampling the skin
        # underneath a sculpted spike. Preserve the measured channel ratios.
        from scipy.ndimage import minimum_filter

        if not colors:
            dark_field = minimum_filter(gray, size=7)
        darkness = lookup(dark_field[:, :, None], tex[selected])[:, 0] / np.maximum(
            value[selected], 1
        )
        colors.append(color[selected] * darkness[:, None])
        kinds.extend([kind] * len(selected))
    np.savez_compressed(
        root / "groom-roots.npz",
        positions=np.vstack(positions),
        color=np.vstack(colors),
        kind=kinds,
    )


def bind(root, skin, tri):
    from mathutils.bvhtree import BVHTree

    root = Path(root)
    sample = np.load(root / "groom-roots.npz")
    tree = BVHTree.FromPolygons(skin.tolist(), tri.tolist(), all_triangles=True)
    hits = [tree.find_nearest(p) for p in sample["positions"]]
    dist = np.array([h[3] for h in hits])
    keep = dist < 0.005
    hosts = tri[[h[2] for h in hits]][keep]
    pos = np.array([h[0] for h in hits])[keep]
    color = sample["color"][keep]
    kind = sample["kind"][keep]
    if (root / "poses/40.npz").is_file():
        closed = np.load(root / "poses/40.npz")["head"]
        travel = np.linalg.norm(closed[hosts].mean(1) - skin[hosts].mean(1), axis=1)
        seated = (kind != 0) | (travel < 0.002)
        pos, color, kind, hosts = (
            pos[seated],
            color[seated],
            kind[seated],
            hosts[seated],
        )
    else:
        seated = np.ones(len(hosts), bool)
    a, b, c = skin[hosts].transpose(1, 0, 2)
    n = unit(np.cross(b - a, c - a))
    matrix = np.stack([b - a, c - a, n], axis=2)
    valid = abs(np.linalg.det(matrix)) > 1e-14
    a, pos, n, matrix, hosts, color, kind = [
        v[valid] for v in [a, pos, n, matrix, hosts, color, kind]
    ]
    rng = np.random.default_rng(371)
    side = np.sign(pos[:, 1])
    brow = kind == 0
    axis = np.column_stack([0.1 * side, side, rng.normal(0.06, 0.22, len(pos))])
    axis[~brow] = np.c_[
        rng.normal(0.05, 0.18, (~brow).sum()),
        0.23 * side[~brow] + rng.normal(0, 0.19, (~brow).sum()),
        -np.ones((~brow).sum()),
    ]
    mouth = np.mean(json.loads((root / "anatomy.json").read_text())["lips"], axis=0)
    mustache = (~brow) & (pos[:, 2] > mouth[2]) & (abs(pos[:, 1] - mouth[1]) < 0.04)
    axis[mustache, 1] = 0.8 * side[mustache]
    axis[mustache, 2] = -0.56
    axis = unit(axis - n * (axis * n).sum(1)[:, None])
    across = unit(np.cross(axis, n))
    length = np.where(
        brow,
        rng.uniform(0.0028, 0.0052, len(pos)),
        rng.uniform(0.00045, 0.0028, len(pos)),
    )
    radius = rng.uniform(0.000036, 0.000062, len(pos))
    length[mustache] *= 1.28
    points = []
    for t in (0.0, 0.48, 1.0):
        center = pos + length[:, None] * (
            axis * t
            + n
            * (
                0.035
                + t * np.where(brow, 0.18, 0.54)[:, None]
                + 0.09 * np.sin(t * np.pi)
            )
        )
        r = radius * (1 - 0.96 * t)
        for angle in (0.0, 2 * np.pi / 3, 4 * np.pi / 3):
            points.append(
                center + (np.cos(angle) * across + np.sin(angle) * n) * r[:, None]
            )
    bary = np.linalg.solve(matrix, (pos - a)[:, :, None])[:, :, 0]
    tangent = unit(matrix[:, :, 0])
    axes = np.stack([tangent, np.cross(n, tangent), n], axis=2)
    coeff = np.einsum("nji,nkj->nki", axes, np.stack(points, axis=1) - pos[:, None, :])
    np.savez_compressed(
        root / "groom.npz",
        bary=bary[:, :2],
        hosts=hosts,
        coeff=coeff.astype("f4"),
        color=color.astype("f4"),
        kind=kind,
    )
    return {
        "brow_fibers": int((kind == 0).sum()),
        "beard_fibers": int((kind == 1).sum()),
        "max_root_projection_mm": float(dist[keep].max() * 1000),
    }


def strands(root):
    import bpy

    data = np.load(Path(root) / "groom.npz")
    hosts, coef, bary = data["hosts"], data["coeff"], data["bary"]
    affine = bool(data["affine"]) if "affine" in data else False
    mesh = bpy.data.meshes.new("Cage-sampled facial fibers")
    offsets = np.arange(len(hosts))[:, None, None] * 9
    quad = np.array(
        [
            [j * 3 + i, j * 3 + (i + 1) % 3, (j + 1) * 3 + (i + 1) % 3, (j + 1) * 3 + i]
            for j in range(2)
            for i in range(3)
        ]
    )
    mesh.from_pydata(
        np.zeros((len(hosts) * 9, 3)).tolist(),
        [],
        (quad + offsets).reshape(-1, 4).tolist(),
    )
    obj = bpy.data.objects.new(mesh.name, mesh)
    bpy.context.collection.objects.link(obj)
    pigment = mesh.color_attributes.new(
        name="Pigment", type="FLOAT_COLOR", domain="POINT"
    )
    rgb = data["color"]
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    pigment.data.foreach_set(
        "color",
        np.repeat(np.c_[linear, np.ones(len(rgb))], 9, axis=0).astype("f4").ravel(),
    )
    mat = bpy.data.materials.new("Scan hair pigment")
    mat.use_nodes = True
    tree = mat.node_tree
    bs = tree.nodes.get("Principled BSDF")
    attr = tree.nodes.new("ShaderNodeVertexColor")
    attr.layer_name = pigment.name
    tree.links.new(attr.outputs["Color"], bs.inputs["Base Color"])
    bs.inputs["Roughness"].default_value = 0.55
    mesh.materials.append(mat)
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))

    def move(xyz):
        pts = fiber_vertices(xyz, hosts, bary, coef, affine=affine)
        mesh.vertices.foreach_set("co", pts.astype("f4").ravel())
        mesh.update()

    return obj, move


def fiber_vertices(xyz, hosts, bary, coef, *, affine=False):
    """Reconstruct strand vertices in the moving triangle's authored basis."""
    a, b, c = xyz[hosts].transpose(1, 0, 2)
    center = a + bary[:, :1] * (b - a) + bary[:, 1:2] * (c - a)
    n = unit(np.cross(b - a, c - a))
    tangent = unit(b - a)
    basis = np.stack([tangent, np.cross(n, tangent), n], axis=2)
    if affine:
        basis = np.stack([b - a, c - a, n], axis=2)
    pts = center[:, None, :] + np.einsum("nij,nkj->nki", basis, coef)
    return pts


def clean_footprint(root):
    """Feather across the sides and short cast shadows of measured fused scan hairs."""
    from PIL import Image
    from scipy.ndimage import maximum_filter, gaussian_filter

    root = Path(root)
    with Image.open(root / "lookdev/scan-hair.png") as im:
        mask = np.asarray(im.getchannel("R"), dtype="f4") / 255
    # A one-millimetre neighborhood at facial UV density covers the source
    # shaft sides that share the same projected texel footprint as the root.
    expanded = maximum_filter(mask, size=19)
    support = np.maximum(mask, gaussian_filter(expanded, 4))
    Image.fromarray(np.uint8(np.rint(255 * support))).save(
        root / "lookdev/skin-hair-mask.png"
    )

    manifest = root / "lookdev/pbr.json"
    report = json.loads(manifest.read_text())
    for key in ("scan-hair", "skin-hair-mask"):
        report["maps"][key] = str(root / "lookdev" / (key + ".png"))
    manifest.write_text(json.dumps(report, indent=2))
