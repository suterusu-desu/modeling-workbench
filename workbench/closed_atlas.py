"""Transfer closed-pose source PBR through the evaluated ICT lid UVs at atlas resolution."""

import numpy as np
from pathlib import Path
from PIL import Image
from .skin_transfer import (
    scanned_surface,
    lookup,
    cast,
    EmbreeScene,
    TriangleMesh,
    unit,
)
from .fitting.registration import apply_registration


def bake(guide, registration, receiver, corner_weights, neutral_maps, dest, *, source_points=None, source_normals=None, lash_charts=(), upper_charts=(), upper_material=None):
    import json

    p, n, faces, uv, images = scanned_surface(guide)
    p = apply_registration(p, registration).astype("f4")
    n = n @ np.asarray(registration["rotation"]).T
    if source_points is not None:
        if source_points.shape != p.shape or source_normals is None or source_normals.shape != n.shape:
            raise ValueError("Aligned donor positions and normals must match the source mesh")
        p, n = source_points.astype("f4"), source_normals
    chart_counts = dict(masked=0, underlying=0, adjacent=0)
    scene = EmbreeScene()
    geo = TriangleMesh(scene, p, faces)
    dest = Path(dest)
    dest.mkdir(exist_ok=True)
    maps = [
        np.asarray(Image.open(Path(neutral_maps) / (k + ".png"))).copy()
        for k in ("albedo", "normal", "metallic-roughness")
    ]
    size = maps[0].shape[0]
    if any(v.shape != (size, size, 3) for v in maps):
        raise ValueError("Expected equal square RGB atlases")
    data = np.load(receiver)
    tri = data["tri"]
    if len(corner_weights) != len(data["uv"]):
        raise ValueError("Unbound lid chart")
    active = corner_weights[tri].max(1) > 0
    uvpos = np.c_[data["uv"], np.zeros(len(data["uv"]))].astype("f4")
    domain = EmbreeScene()
    uvmesh = TriangleMesh(domain, uvpos, np.ascontiguousarray(tri[active]))
    pos = data["pos"]
    norm = data["normal"]
    tan = data["tangent"]
    sign = data["sign"]
    coverage = 0
    solid = 0
    for row in range(0, size, 32):
        yi, xi = np.mgrid[row : min(row + 32, size), :size]
        org = np.c_[
            (xi.ravel() + 0.5) / size, 1 - (yi.ravel() + 0.5) / size, np.ones(xi.size)
        ]
        h, b, _ = cast(domain, org, np.broadcast_to([0, 0, -1], org.shape))
        sel = h >= 0
        if not sel.any():
            continue
        hit = tri[active][h[sel]]
        weights = b[sel]

        def interp(arr):
            return np.einsum("ij,ijk->ik", weights, arr[hit])

        xyz = interp(pos)
        dn = unit(interp(norm))
        dt = unit(interp(tan))
        sg = interp(sign[:, None])
        strength = interp(corner_weights[:, None])
        if upper_charts:
            from .lash_transfer import upper_skin_origins
            upper = None if upper_material is None else interp(upper_material[:, None]).ravel() >= .5
            ori = upper_skin_origins(xyz, upper_charts, upper)
        else:
            ori = xyz.copy()
        ori[:, 1] = p[:, 1].min() - np.ptp(p[:, 1])
        src, bc, _ = cast(scene, ori, np.broadcast_to([0, 1, 0], ori.shape))
        if np.any(src < 0):
            raise ValueError("Deformed lid UV misses source")
        if lash_charts:
            from .lash_transfer import skin_hits
            src, bc, counts = skin_hits(scene, ori, np.broadcast_to([0, 1, 0],ori.shape), src, bc,
                                        lash_charts, p, faces, uv, images[0])
            for name,value in counts.items():
                chart_counts[name] += value
        ids = faces[src]
        st = uv[ids]
        tex = np.einsum("ij,ijk->ik", bc, st)
        sn = unit(np.einsum("ij,ijk->ik", bc, n[ids]))
        e, f = p[ids[:, 1]] - p[ids[:, 0]], p[ids[:, 2]] - p[ids[:, 0]]
        a, buv = st[:, 1] - st[:, 0], st[:, 2] - st[:, 0]
        hand = np.where(a[:, 0] * buv[:, 1] - a[:, 1] * buv[:, 0] >= 0, 1.0, -1.0)[
            :, None
        ]
        sta = unit((e * buv[:, 1, None] - f * a[:, 1, None]) * hand)
        sta = unit(sta - sn * (sn * sta).sum(1)[:, None])
        sbit = unit(np.cross(sn, sta)) * (-hand)
        detail = lookup(images[1], tex) / 127.5 - 1
        nws = unit(
            sta * detail[:, 0, None]
            + sbit * detail[:, 1, None]
            + sn * detail[:, 2, None]
        )
        db = unit(np.cross(dn, dt)) * np.sign(sg)
        dnorm = unit(np.c_[(nws * dt).sum(1), (nws * db).sum(1), (nws * dn).sum(1)])
        y, x = yi.ravel()[sel], xi.ravel()[sel]
        for k, new in enumerate(
            (lookup(images[0], tex), (dnorm + 1) * 127.5, lookup(images[2], tex))
        ):
            maps[k][y, x] = (
                np.rint(maps[k][y, x] * (1 - strength) + strength * new)
                .clip(0, 255)
                .astype("u1")
            )
        coverage += len(x)
        solid += int((strength >= 0.999).sum())
    for name, values in zip(
        ("albedo", "normal", "metallic-roughness"), maps, strict=True
    ):
        Image.fromarray(values).save(dest / (name + ".png"))
    report = dict(
        atlas_size=size, covered_lid_texels=coverage, fully_source_texels=solid, lash_exclusion=chart_counts
    )
    (dest / "coverage.json").write_text(json.dumps(report, indent=2))
    return report
