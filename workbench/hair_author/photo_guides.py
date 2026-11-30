"""Fit rooted scalp guides to the observed six-view hair volume and axial flow fields."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, distance_transform_edt, map_coordinates
from scipy.spatial import cKDTree

from ..likeness_audit.audit import VIEWS, read, save
from ..strand_binding import transport, unit


def envelope(xyz, center, angles=160, heights=260):
    """Cylindrical height/radius statistics; horizontal coordinates wrap at the rear."""
    d = xyz[:, :2] - center
    theta = np.mod(np.arctan2(d[:, 1], d[:, 0]), 2 * np.pi) * angles / (2 * np.pi)
    index = theta.astype(int) % angles
    radius = np.linalg.norm(d, axis=1)
    limits = []
    for i in range(angles):
        sel = np.abs((index - i + angles // 2) % angles - angles // 2) <= 2
        r = radius[sel]
        z = xyz[sel, 2]
        if not len(z):
            raise ValueError("Empty angular section of the hair volume")
        # Only non-axial evidence can establish the lower edge of an outer curtain.
        limits.append(np.quantile(z[r > np.quantile(r, 0.25)], [0.012, 0.997]))
    limits = gaussian_filter(np.asarray(limits), (1.25, 0), mode="wrap")
    h = (
        (xyz[:, 2] - limits[index, 0])
        / np.maximum(0.01, limits[index, 1] - limits[index, 0])
        * (heights - 1)
    ).clip(0, heights - 1)
    surf = np.full((angles, heights), -np.inf)
    np.maximum.at(surf, (index, h.astype(int)), radius)
    trip = np.tile(surf, (3, 1))
    missing = ~np.isfinite(trip)
    ij = distance_transform_edt(missing, return_distances=False, return_indices=True)
    smooth = gaussian_filter(trip[tuple(ij)], (1.5, 2.0), mode="nearest")[
        angles : 2 * angles
    ]
    return limits, smooth


def initialize(stock, shell, volume):
    center = np.median(stock[:, 0, :2], axis=0)
    field, step = volume["signed"], float(volume["step"])
    ij = np.array(np.nonzero((np.abs(field) < step * 0.85) & (volume["visible"] > 0))).T
    hull = volume["origin"] + step * ij
    limits, source = envelope(shell, center)
    fitted, target = envelope(hull, center)
    d = stock[:, :, :2] - center
    a = (np.arctan2(d[:, :, 1], d[:, :, 0]) % (2 * np.pi)) * len(limits) / (2 * np.pi)
    i = a.astype(int) % len(limits)
    h = ((stock[:, :, 2] - limits[i, 0]) / (limits[i, 1] - limits[i, 0])).clip(0, 1)
    xy = np.stack((a, h * (source.shape[1] - 1)))
    orig = map_coordinates(source, xy, order=1, mode="grid-wrap")
    new = map_coordinates(target, xy, order=1, mode="grid-wrap")
    lifted = stock.copy()
    lifted[:, :, :2] += unit(d) * (new - orig)[:, :, None]
    lifted[:, :, 2] += ((1 - h) * fitted[i, 0] + h * fitted[i, 1]) - (
        (1 - h) * limits[i, 0] + h * limits[i, 1]
    )
    progress = np.sqrt(np.linspace(0, 1, stock.shape[1]))[None, :, None]
    return (stock + (lifted - stock) * progress).astype("f4")


def fit(case, out, iterations=110):
    import torch
    import torch.nn.functional as F
    from .projection import Mesh

    out = Path(out)
    case = read(case) if not isinstance(case, dict) else case
    base = Path(case["baseline_hair"])
    cams = read(case["cameras"])
    xyz = np.load(case["neutral"])["head"]
    with np.load(base / "geometry.npz") as g, np.load(base / "bound.npz") as pack:
        tri = g["triangles"]
        skin = Mesh(xyz, tri)
        stock = transport(
            pack["Guides"], pack["Guides_host"], pack["Guides_bind"], g["xyz"], xyz, tri
        )
        shell = g["hair_xyz"][::3]
    tensor = lambda a: torch.as_tensor(a, device="cuda", dtype=torch.float32)
    with np.load(out / "photo-volume.npz") as vol:
        seed = initialize(stock, shell, vol)
        from .photo_locks import outer_paths

        with np.load(base / "bound.npz") as meta:
            seed, observed_view = outer_paths(
                base, cams, vol, seed, stock, meta["Guides_layer"]
            )
        fields = []
        for view in VIEWS:
            k = "face" if view == "front" else view
            c = cams[k]
            p = np.asarray(c["projection"])
            ref = base / "refs"
            m = np.asarray(Image.open(ref / (k + "_mask.png")).convert("L")) > 127
            angle = np.nan_to_num(np.load(ref / (k + "_orientation.npy")))
            weight = np.nan_to_num(np.load(ref / (k + "_confidence.npy"))) * m
            ax = np.stack(
                [
                    gaussian_filter(weight * f, 3)
                    for f in (np.cos(2 * angle), np.sin(2 * angle))
                ]
            )
            sdf = cv2.distanceTransform(
                m.astype("u1"), cv2.DIST_L2, 5
            ) - cv2.distanceTransform((~m).astype("u1"), cv2.DIST_L2, 5)
            target_z = vol[view]
            head_z = skin.raster(c, (0, 0, m.shape[1], m.shape[0]))[1]
            data = np.stack(
                (
                    sdf / float(c["pixel_scale_per_m"]),
                    *ax,
                    np.nan_to_num(target_z, nan=-1),
                    np.where(np.isfinite(head_z), head_z, -1),
                )
            ).astype("f4")
            # Stratify samples across the visible interior and around the boundary.
            yy, xx = np.mgrid[6 : m.shape[0] : 13, 6 : m.shape[1] : 13]
            valid = m[yy, xx] & np.isfinite(target_z[yy, xx])
            yy, xx = yy[valid], xx[valid]
            edge = np.column_stack(
                np.nonzero((sdf >= 1) & (sdf <= 1.5) & np.isfinite(target_z))
            )[::13]
            target = np.concatenate((np.stack((xx, yy), axis=1), edge[:, ::-1]))
            fields.append(
                (
                    tensor(p),
                    tensor(c["toward_camera"]),
                    tensor(data)[None],
                    tensor(target),
                    float(c["pixel_scale_per_m"]),
                )
            )
    basepath = tensor(seed)
    controls = torch.zeros((len(stock), 3, 8), device="cuda", requires_grad=True)
    opt = torch.optim.Adam([controls], lr=0.00085)
    travel = torch.linspace(0, 1, stock.shape[1], device="cuda")[None, :, None]

    def curves():
        change = F.interpolate(
            controls, size=stock.shape[1], mode="linear", align_corners=True
        ).transpose(1, 2)
        return basepath + change * torch.clamp(travel * 6, max=1)

    ref_len = torch.linalg.vector_norm(torch.diff(basepath, dim=1), dim=-1).clamp_min(
        0.001
    )
    hist = []
    nearest = {}
    for step in range(iterations + 1):
        q = curves()
        dv = torch.diff(q, dim=1)
        loss = 0
        for view, (P, d, field, target, scale) in enumerate(fields):
            pix = q @ P[:, :3].T + P[:, 3]
            h, w = field.shape[-2:]
            norm = pix * pix.new_tensor([2 / (w - 1), 2 / (h - 1)]) - 1
            a = F.grid_sample(
                field, norm[None], align_corners=True, padding_mode="border"
            )[0].permute(1, 2, 0)
            depth = q @ d
            seen = depth.detach() > a[:, :, 4].detach() - 0.0004
            # A surface-facing guide may extend beyond the old scan. Only the
            # photographic masks and visible native skin constrain its exterior.
            outside = (-a[:, :, 0] - 0.00045).relu()
            loss += ((outside * 100).square() * seen).mean() * 10
            direction = F.normalize(torch.diff(pix, dim=1), dim=-1)
            x, y = direction.unbind(-1)
            ax = a[:, 1:, 1:3]
            projected = ax[:, :, 0] * (x * x - y * y) + ax[:, :, 1] * 2 * x * y
            facing = (
                seen[:, 1:]
                * (depth[:, 1:].detach() > a[:, 1:, 3].detach() - 0.016)
                * (a[:, 1:, 0].detach() > 0)
            )
            loss += ((ax.norm(dim=-1) - projected) * facing).mean() * 0.65
            if step % 7 == 0 or step == iterations:
                eligible = seen[:, 2:] & (
                    depth[:, 2:].detach() > a[:, 2:, 3].detach() - 0.030
                )
                ii, jj = torch.where(eligible)
                jj += 2
                if not len(ii):
                    raise ValueError("No exterior guides project into a reference")
                cloud = pix[ii, jj].detach().cpu().numpy()
                idx = cKDTree(cloud).query(target.cpu().numpy())[1]
                nearest[view] = (ii[idx], jj[idx])
            ii, jj = nearest[view]
            gap = torch.linalg.vector_norm((pix[ii, jj] - target) / scale, dim=-1)
            loss += ((gap - 0.0007).relu() * 100).square().mean() * 2.8
        length = torch.linalg.vector_norm(dv, dim=-1)
        loss += ((length - ref_len) * 100).square().mean() * 1.5
        loss += torch.diff(q, n=2, dim=1).mul(100).square().mean() * 2.2
        loss += torch.diff(controls, n=2, dim=2).mul(100).square().mean() * 0.36
        departure = (q - basepath).mul(100).square().mean(dim=(1, 2))
        loss += (departure * tensor(np.where(observed_view >= 0, 2.6, 0.12))).mean()
        if step % 10 == 0:
            hist.append([step, float(loss.detach().cpu())])
        if step < iterations:
            opt.zero_grad()
            loss.backward()
            opt.step()
    result = curves().detach().cpu().numpy()
    if (
        np.max(np.abs(result[:, 0] - stock[:, 0])) > 1e-6
        or not np.isfinite(result).all()
    ):
        raise ValueError("Guide optimization lost its root constraints")
    np.savez_compressed(
        out / "photo-guides.npz",
        points=result,
        original=stock,
        initialized=seed,
        source_view=observed_view,
    )
    save(
        out / "photo-guides.json",
        dict(
            device=torch.cuda.get_device_name(),
            count=len(result),
            stations=result.shape[1],
            history=hist,
            fitting_views=list(VIEWS),
            maximum_tip_departure_from_scan_mm=float(
                np.linalg.norm(result[:, -1] - stock[:, -1], axis=1).max() * 1000
            ),
        ),
    )
