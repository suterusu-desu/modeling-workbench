"""Scalp UV contact and axial flow estimated on native LOD0 triangles."""

import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.special import expit

from ..skin_transfer import cast
from ..strand_binding import unit
from .geometry import fit_views
from .projection import Mesh, crop_box, project, read_json


def atlas(head, uv, size):
    flat = uv.reshape(-1, 2)
    index = np.arange(len(flat), dtype="i4").reshape(-1, 3)
    uv_scene = Mesh(np.column_stack((flat, np.zeros(len(flat)))), index)
    y, x = np.mgrid[:size, :size]
    o = np.column_stack(
        ((x.ravel() + 0.5) / size, 1 - (y.ravel() + 0.5) / size, np.ones(x.size))
    )
    ids, bary, _ = cast(uv_scene.scene, o, np.broadcast_to([0.0, 0.0, -1.0], o.shape))
    good = ids >= 0
    ids = ids[good]
    bary = bary[good]
    vs = head.xyz[head.tri]
    cross = np.cross(vs[:, 1] - vs[:, 0], vs[:, 2] - vs[:, 0])
    normals = np.zeros_like(head.xyz)
    for k in range(3):
        np.add.at(normals, head.tri[:, k], cross)
    xyz = np.einsum("ni,nij->nj", bary, vs[ids])
    n = unit(np.einsum("ni,nij->nj", bary, unit(normals)[head.tri[ids]]))
    # Pseudoinverse of the physical edges maps tangent displacement to surface UV.
    natural = np.linalg.pinv(
        np.stack((vs[:, 1] - vs[:, 0], vs[:, 2] - vs[:, 0]), axis=-1), rcond=0.00001
    )
    jac = np.stack((uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]), axis=-1) @ natural
    return good.reshape(size, size), ids, xyz, n, jac


def scalar_sample(arr, xy):
    return map_coordinates(
        arr, xy.T[::-1], order=1, mode="constant", cval=0, prefilter=False
    )


def ridge_flow(head, uv, ridge):
    """UV tangent of the intrinsic distance from measured parting follicles."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree

    tri = head.tri
    edge = np.unique(
        np.sort(
            np.concatenate([tri[:, [0, 1]], tri[:, [0, 2]], tri[:, [1, 2]]]), axis=1
        ),
        axis=0,
    )
    a, b = edge.T
    length = np.linalg.norm(head.xyz[a] - head.xyz[b], axis=1)
    graph = csr_matrix(
        (np.r_[length, length], (np.r_[a, b], np.r_[b, a])), shape=(len(head.xyz),) * 2
    )
    source = np.unique(cKDTree(head.xyz).query(ridge)[1])
    dist = dijkstra(graph, indices=source, min_only=True, directed=False)
    d = dist[tri]
    ok = np.isfinite(d).all(axis=1)
    out = np.zeros((len(tri), 2))
    e = head.xyz[tri[ok, 1:]] - head.xyz[tri[ok, :1]]
    grad = np.einsum("nij,nj->ni", np.linalg.pinv(e), d[ok, 1:] - d[ok, :1])
    # Resolve the 3-D tangent in the native triangle coordinates, then in UV.
    coeff = np.einsum("nij,nj->ni", np.linalg.pinv(e.transpose(0, 2, 1)), grad)
    out[ok] = np.einsum("ni,nij->nj", coeff, uv[ok, 1:] - uv[ok, :1])
    return np.arctan2(out[:, 1], out[:, 0])


def fringe_evidence(rgb, mask, px_per_m, span):
    """Measure fine dark stubble immediately below a connected lateral hair margin."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f4")
    r = max(2, round(0.055 * span * px_per_m))
    # Compare to nearby lit skin at the same height, keeping naturally dark
    # fibers in a warm skin pixel that the solid-hair silhouette excludes.
    smooth = cv2.GaussianBlur(gray, (0, 0), max(0.7, r * 0.09))
    light = cv2.dilate(
        smooth, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, r + 1))
    )
    shade = np.clip((light - smooth - 6) / 35, 0, 1)
    rgb = rgb.astype(float)
    skin = expit(((rgb[:, :, 0] - rgb[:, :, 2]) - 7) / 4)
    y = np.arange(len(mask))[:, None]
    near = cv2.dilate(mask.astype("u1"), np.ones((1, max(3, r // 2)), "u1")).astype(
        bool
    )
    above = np.maximum.accumulate(np.where(near, y, -100000), axis=0)
    drop = (y - above) / max(1, px_per_m * span * 0.102)
    taper = np.exp(-1.15 * drop)
    return cv2.GaussianBlur(
        (shade * skin * taper * (~mask)).astype("f4"), (0, 0), max(0.6, r * 0.07)
    )


def lateral_skin_region(head, xyz, span):
    # At each height, the outermost lateral head samples locate the pinna and
    # temporal crest. Only continue the photographed stubble on the adjacent skin.
    levels = np.linspace(head.xyz[:, 2].min(), head.xyz[:, 2].max(), 72)
    rows = []
    for level in levels:
        slab = head.xyz[np.abs(head.xyz[:, 2] - level) < span * 0.028]
        if len(slab) < 5:
            continue
        outer = np.abs(slab[:, 1])
        breadth = np.quantile(outer, 0.97)
        ridge = slab[outer >= breadth, 0]
        rows.append([level, breadth, np.median(ridge)])
    z, b, x = np.asarray(rows).T
    side = np.abs(xyz[:, 1]) / np.maximum(0.001, np.interp(xyz[:, 2], z, b))
    fore = xyz[:, 0] - np.interp(xyz[:, 2], z, x)
    return np.clip((side - 0.7) / 0.17, 0, 1) * np.exp(
        -(((fore / span - 0.16) / 0.16) ** 4)
    )


def pinna_exposure(head, xyz, span, cameras, folder):
    """Find exposed projecting folds from side depth relief and visible skin evidence.

    A profile photograph sees skin over the ear even where rear views see hair
    draped behind it. Propagate that observation through the thickness of the
    raised fold. The temple stays on the smoother underlying lateral cranium.
    """
    exposure = np.zeros(len(xyz))
    for name in ("left", "right"):
        cam = cameras[name]
        box = crop_box(cam, head.xyz, margin=0.02)
        ids, z = head.raster(cam, box)
        inside = ids >= 0
        if not inside.any():
            continue
        nearest = distance_transform_edt(
            ~inside, return_distances=False, return_indices=True
        )
        z = z[tuple(nearest)].astype("f4")
        px = np.linalg.norm(np.asarray(cam["projection"])[0, :3])
        r = max(3, round(0.09 * span * px))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        base = cv2.morphologyEx(z, cv2.MORPH_OPEN, kernel)
        relief = z - base
        x0, y0, x1, y1 = box
        mask = (
            np.asarray(Image.open(folder / "refs" / (name + "_mask.png")))[y0:y1, x0:x1]
            > 127
        )
        # Seed only local protrusions with a direct bare-skin witness. Join the
        # helix to the adjacent antihelix with a short physical support radius.
        skin = (~mask) & inside
        evidence = np.clip((relief - 0.009 * span) / (0.024 * span), 0, 1) * skin
        spread = max(1, round(0.015 * span * px))
        evidence = cv2.dilate(
            evidence.astype("f4"),
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (spread * 2 + 1, spread * 2 + 1)
            ),
        )
        evidence = cv2.GaussianBlur(evidence, (0, 0), max(0.7, 0.005 * span * px))
        mirror = xyz.copy()
        mid = np.mean(np.quantile(head.xyz[:, 1], [0.02, 0.98]))
        mirror[:, 1] = 2 * mid - xyz[:, 1]
        for station in (xyz, mirror):
            xy = project(cam, station) - box[:2]
            near = np.clip(
                (
                    station @ cam["toward_camera"]
                    - scalar_sample(base, xy)
                    + 0.008 * span
                )
                / (0.012 * span),
                0,
                1,
            )
            exposure = np.maximum(exposure, near * scalar_sample(evidence, xy))
    return exposure


def bake(folder, size=1024, *, render_overlays=True):
    folder = Path(folder)
    geom = np.load(folder / "geometry.npz")
    head = Mesh(geom["xyz"], geom["triangles"])
    hair = Mesh(geom["hair_xyz"], geom["hair_tri"])
    cams = read_json(folder / "cameras.json")
    valid, ids, xyz, normal, jac = atlas(head, geom["uv"], size)
    # Rays leave the true skin surface rather than a proxy hemisphere. A second
    # reverse ray includes parts that touch just under skin at registration precision.
    outward, _, gap = cast(hair.scene, xyz + 0.00008 * normal, normal)
    inward, _, back = cast(hair.scene, xyz + 0.00008 * normal, -normal)
    # Scale contact decay with the real volume for characters of different size.
    span = np.ptp(hair.xyz, axis=0).max()
    distance = np.where(outward >= 0, gap, np.inf)
    distance = np.minimum(
        distance, np.where((inward >= 0) & (back < 0.018 * span), back, np.inf)
    )
    contact = np.exp(-np.square(np.minimum(distance / span, 1) / 0.115))
    # Separate microscopic gaps between original sculpted fibers from the
    # macroscopic evidence that this patch of scalp carries follicles.
    grid = np.zeros(valid.shape, "f4")
    grid[valid] = contact
    sigma = max(1.0, size * 0.0028)
    blurred = cv2.GaussianBlur(grid, (0, 0), sigma) / np.maximum(
        cv2.GaussianBlur(valid.astype("f4"), (0, 0), sigma), 1e-7
    )
    contact = blurred[valid]
    vote = np.zeros(len(ids))
    total = vote.copy()
    cx = vote.copy()
    sy = vote.copy()
    flow_weight = vote.copy()
    sideburn = np.zeros(len(ids))
    photos = read_json(folder / "case.json")["references"]
    for name in fit_views(folder):
        cam = cams[name]
        projection = np.asarray(cam["projection"])
        toward = unit(np.asarray(cam["toward_camera"]))
        box = crop_box(cam, hair.xyz, margin=0.25)
        x0, y0, x1, y1 = box
        head_id, z = head.raster(cam, box)
        xy = project(cam, xyz) - box[:2]
        x, y = np.rint(xy).astype(int).T
        in_frame = (x >= 0) & (x < x1 - x0) & (y >= 0) & (y < y1 - y0)
        x = x.clip(0, x1 - x0 - 1)
        y = y.clip(0, y1 - y0 - 1)
        ndot = normal @ toward
        visible = in_frame & (head_id[y, x] >= 0) & (xyz @ toward >= z[y, x] - 0.0025)
        weight = visible * np.maximum(0, ndot) ** 2
        prefix = folder / "refs" / name
        mask = (
            np.asarray(Image.open(str(prefix) + "_mask.png").convert("L"))[y0:y1, x0:x1]
            > 127
        )
        sdf = distance_transform_edt(mask) - distance_transform_edt(~mask)
        scale = np.linalg.norm(projection[0, :3])
        coverage = expit(scalar_sample(sdf, xy) / max(1.0, 0.0013 * scale))
        if name in ("left", "right"):
            rgb = np.asarray(Image.open(photos[name]).convert("RGB"))[y0:y1, x0:x1]
            fringe = fringe_evidence(rgb, mask, scale, span)
            sideburn = np.maximum(sideburn, scalar_sample(fringe, xy) * weight)
        vote += weight * coverage
        total += weight
        conf = np.load(str(prefix) + "_confidence.npy")[y0:y1, x0:x1]
        theta = np.load(str(prefix) + "_orientation.npy")[y0:y1, x0:x1]
        # Axial-field interpolation avoids vectors cancelling across 0 / pi.
        c = scalar_sample(np.cos(2 * theta) * conf, xy)
        s = scalar_sample(np.sin(2 * theta) * conf, xy)
        theta = 0.5 * np.arctan2(s, c)
        plane = (
            np.column_stack((np.cos(theta), np.sin(theta)))
            @ np.linalg.pinv(projection[:, :3]).T
        )
        tangent = (
            plane
            - toward[None, :]
            * (np.sum(normal * plane, axis=1) / np.maximum(ndot, 0.07))[:, None]
        )
        uvdir = np.einsum("nij,nj->ni", jac[ids], unit(tangent))
        angle = np.arctan2(uvdir[:, 1], uvdir[:, 0])
        reliability = weight * np.hypot(c, s) * coverage
        cx += reliability * np.cos(2 * angle)
        sy += reliability * np.sin(2 * angle)
        flow_weight += reliability
    photo = np.divide(vote, total, out=np.zeros_like(vote), where=total > 0)
    # Good frontal or lateral evidence controls the hairline. On the hidden
    # superior crown rely on physical cap contact with low photographic confidence.
    visibility = 1 - np.exp(-5 * total)
    density = visibility * photo * (0.24 + 0.76 * contact) + (1 - visibility) * contact
    # Original volume support excludes hanging silhouette below the actual nape.
    density *= np.clip(
        (xyz[:, 2] - hair.xyz[:, 2].min() + span * 0.012) / (span * 0.040), 0, 1
    )
    density = np.maximum(density, sideburn * lateral_skin_region(head, xyz, span))
    ear = pinna_exposure(head, xyz, span, cams, folder)
    density *= 1 - ear
    field = np.zeros((size, size), "f4")
    field[valid] = density
    if read_json(folder / "case.json").get("scan_carve"):
        from .coverage_deficit import follicle_transition, scalp_interior

        support = np.zeros_like(field)
        support[valid] = (visibility * photo + (1 - visibility) * contact) * (1 - ear)
        field = follicle_transition(field, support, valid)
        canopy, shadow = scalp_interior(field, support, valid)
        for name, value in (("canopy-support", canopy), ("root-shadow", shadow)):
            Image.fromarray(np.rint(value.clip(0, 1) * 255).astype("u1")).save(
                folder / (name + ".png")
            )
    flow = np.zeros((size, size, 3), "f4")
    ax = ridge_flow(
        head, geom["uv"], np.asarray(read_json(folder / "parting.json")["points_m"])
    )[ids]
    observed = np.hypot(cx, sy)
    # Only carry the intrinsic direction through poorly observed scalp. Preserve
    # the measured confidence so a caller can distinguish observed from inferred.
    weight = 0.12 * np.clip(1 - observed / 0.24, 0, 1) * density
    flow[valid] = np.stack(
        (
            cx + weight * np.cos(2 * ax),
            sy + weight * np.sin(2 * ax),
            observed.clip(0, 1),
        ),
        axis=1,
    )
    mag = np.hypot(flow[:, :, 0], flow[:, :, 1])
    flow[:, :, :2] /= np.maximum(mag[:, :, None], 1e-7)
    np.save(folder / "scalp-flow-uv.npy", flow)
    Image.fromarray(np.uint8(np.clip(field, 0, 1) * 255 + 0.5)).save(
        folder / "hairline_density.png"
    )
    color = cv2.applyColorMap(np.uint8(field * 255), cv2.COLORMAP_VIRIDIS)[
        :, :, ::-1
    ].copy()
    color[~valid] = [28, 30, 32]
    draw = ImageDraw.Draw(sheet := Image.fromarray(color))
    step = max(10, size // 68)
    for y in range(step // 2, size, step):
        for x in range(step // 2, size, step):
            c, s, w = flow[y, x]
            if w > 0.08 and field[y, x] > 0.15:
                a = 0.5 * np.arctan2(s, c)
                dx, dy = 0.34 * step * np.cos(a), -0.34 * step * np.sin(a)
                draw.line(
                    (x - dx, y - dy, x + dx, y + dy), fill=(227, 235, 245), width=1
                )
    sheet.save(folder / "hairline-density-uv.png")
    info = {
        "size": size,
        "observed_views": list(fit_views(folder)),
        "uv_convention": "image y down, UV v up; scalp-flow-uv stores cos(2 theta), sin(2 theta), confidence",
        "method": "outward original-volume contact, camera visibility and reference mask signed distances on the actual skin UV atlas",
        "covered_texels": int(valid.sum()),
        "density_above_half": int((field > 0.5).sum()),
        "geodesic_flow_texels": int(((density > 0.15) & (observed < 0.08)).sum()),
        "flow_supported_texels": int((flow[:, :, 2] > 0.08).sum()),
    }
    (folder / "density.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    if render_overlays:
        overlays(folder)
    return info


def overlays(folder, heldout=False):
    from .review import panel

    folder = Path(folder)
    cams = read_json(folder / ("cameras-heldout.json" if heldout else "cameras.json"))
    spec = read_json(folder / "case.json")
    g = np.load(folder / "geometry.npz")
    head = Mesh(g["xyz"], g["triangles"])
    uv = g["uv"]
    ridge = np.asarray(read_json(folder / "parting.json")["points_m"])
    density = np.asarray(Image.open(folder / "hairline_density.png")) / 255.0
    for name in ("front-left",) if heldout else fit_views(folder):
        cam = cams[name]
        box = crop_box(cam, g["hair_xyz"])
        x0, y0, x1, y1 = box
        photo = Image.open(spec["references"][name]).convert("RGB").crop(tuple(box))
        mat = np.asarray(cam["projection"])
        toward = np.asarray(cam["toward_camera"])
        y, x = np.mgrid[y0:y1, x0:x1]
        xy = np.column_stack((x.ravel(), y.ravel()))
        origin = (xy - mat[:, 3]) @ np.linalg.pinv(mat[:, :3]).T + 0.8 * toward
        ids, bary, _ = cast(head.scene, origin, np.broadcast_to(-toward, origin.shape))
        hit = ids >= 0
        uvhit = np.einsum("ni,nij->nj", bary[hit], uv[ids[hit]])
        xyuv = np.stack(
            (
                uvhit[:, 0] * density.shape[1] - 0.5,
                (1 - uvhit[:, 1]) * density.shape[0] - 0.5,
            ),
            axis=-1,
        )
        values = np.zeros(len(ids))
        values[hit] = scalar_sample(density, xyuv)
        values = values.reshape(y.shape)
        alpha = (0.63 * values)[:, :, None]
        overlay = Image.fromarray(
            np.uint8(np.asarray(photo) * (1 - alpha) + np.array([36, 203, 174]) * alpha)
        )
        # White contour reports the half-density boundary. The observed/inferred
        # crest is orange where visible from this bearing.
        lines = cv2.findContours(
            np.uint8(values >= 0.5), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0]
        out = np.asarray(overlay).copy()
        cv2.drawContours(out, lines, -1, (220, 244, 236), 1, cv2.LINE_AA)
        overlay = Image.fromarray(out)
        draw = ImageDraw.Draw(overlay)
        _, depth = head.raster(cam, box)
        pts = project(cam, ridge) - box[:2]
        for i, (a, b) in enumerate(itertools.pairwise(pts)):
            px, py = np.rint((a + b) / 2).astype(int)
            if (
                0 <= px < x1 - x0
                and 0 <= py < y1 - y0
                and ((ridge[i] + ridge[i + 1]) / 2) @ toward >= depth[py, px] - 0.003
            ):
                draw.line(
                    (tuple(a), tuple(b)),
                    fill=(255, 164, 60),
                    width=max(1, (x1 - x0) // 400),
                )
        colored = cv2.applyColorMap(np.uint8(values * 255), cv2.COLORMAP_VIRIDIS)[
            :, :, ::-1
        ].copy()
        colored[~hit.reshape(y.shape)] = [47, 50, 53]
        label = {"face": "front", "front-left": "three-quarter"}.get(name, name)
        panel(
            folder / f"hairline-overlay-{label}.png",
            [photo, overlay, Image.fromarray(colored)],
            ["Reference", "Skin density / part", "Follicle density"],
        )
