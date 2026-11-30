"""Optimize registered follicle admission from projected physical area in all six views."""

from pathlib import Path

import numpy as np
from PIL import Image

from ..strand_binding import GROUPS
from ..likeness_audit.audit import VIEWS, read, save
from .projection import Mesh


def fit(case, folder, images, scale=5):
    import torch

    folder = Path(folder)
    images = Path(images)
    case = read(case)
    refs = Path(case["baseline_hair"]) / "refs"
    cams = read(case["cameras"])
    tensor = lambda x: torch.as_tensor(x, device="cuda", dtype=torch.float32)
    with np.load(folder / "geometry.npz") as g:
        skin = Mesh(g["xyz"], g["triangles"])
    with np.load(folder / "bound.npz") as data:
        q = tensor(np.concatenate([data[k] for k in GROUPS[:-1]]))
        r = tensor(np.concatenate([data[k + "_radius"] for k in GROUPS[:-1]]))
    n, len_q = q.shape[:2]
    operators = []
    for name, file in VIEWS.items():
        key = "face" if name == "front" else name
        c = cams[key]
        P = tensor(c["projection"])
        axis = tensor(c["toward_camera"])
        target = np.asarray(Image.open(refs / (key + "_mask.png")).convert("L")) > 127
        matte = (
            np.asarray(Image.open(images / (file + "-alpha.png")).getchannel("A")) > 127
        )
        h, w = target.shape
        H, W = (h + scale - 1) // scale, (w + scale - 1) // scale

        def reduce(im):
            # Use exact box area; partial boundary cells include background.
            return (
                np.pad(im, ((0, H * scale - h), (0, W * scale - w)))
                .reshape(H, scale, W, scale)
                .mean((1, 3))
            )

        head = tensor(skin.raster(c, (0, 0, w, h))[1])
        keys = []
        vals = []
        for start in range(0, n, 2048):
            p = q[start : start + 2048]
            xy = p @ P[:, :3].T + P[:, 3]
            z = p @ axis
            ds = torch.linalg.vector_norm(torch.diff(xy, dim=1), dim=2)
            count = torch.ceil(ds / (scale * 0.8)).long().clamp(1, 120)
            idx = torch.repeat_interleave(
                torch.arange(count.numel(), device="cuda"), count.flatten()
            )
            f = (
                torch.arange(len(idx), device="cuda")
                - (count.flatten().cumsum(0) - count.flatten())[idx]
                + 0.5
            ) / count.flatten()[idx]
            row = idx // (len_q - 1)
            j = idx % (len_q - 1)
            uv = xy[row, j] + (xy[row, j + 1] - xy[row, j]) * f[:, None]
            at = z[row, j] + (z[row, j + 1] - z[row, j]) * f
            xp, yp = uv.round().long().T
            sel = (
                (xp >= 0)
                & (yp >= 0)
                & (xp < w)
                & (yp < h)
                & (at > head[yp.clamp(0, h - 1), xp.clamp(0, w - 1)] - 0.0001)
            )
            x = xp[sel] // scale
            y = yp[sel] // scale
            i = row[sel] + start
            rad = r[i, j[sel]]
            area = (
                2
                * rad
                * c["pixel_scale_per_m"]
                * ds.flatten()[idx[sel]]
                / count.flatten()[idx[sel]]
            ) / scale**2
            keyid = (y * W + x) * n + i
            unique, inv = torch.unique(keyid, return_inverse=True)
            values = torch.zeros(len(unique), device="cuda").scatter_add_(0, inv, area)
            keys.append(unique)
            vals.append(values)
        idx = torch.cat(keys)
        val = torch.cat(vals)
        M = (
            torch.sparse_coo_tensor(torch.stack((idx // n, idx % n)), val, (H * W, n))
            .coalesce()
            .to_sparse_csr()
        )
        Mt = M.transpose(0, 1).to_sparse_csr()
        truth = tensor(reduce(target)).ravel()
        observed = tensor(reduce(matte)).ravel()
        mass = M @ torch.ones(n, device="cuda")
        calibrated = (
            -torch.log1p(-observed.clamp(max=0.998)) / mass.clamp_min(0.02)
        ).clamp(0.15, 3.5)
        operators.append((M, Mt, calibrated, truth, mass))
    # Optical depth is additive for independently admitted shafts in a pixel.
    # Minimize both wasted area and uncovered hair; compare actual Cycles
    # mattes after the projection, which is a surrogate at subpixel scale.
    a = torch.ones(n, device="cuda", requires_grad=True)
    opt = torch.optim.Adam([a], lr=0.045)
    for i in range(68):
        grad = torch.zeros_like(a)
        for M, Mt, gain, target, mass in operators:
            with torch.no_grad():
                cover = M @ a * gain
                through = torch.exp(-cover)
                p = 1 - through
                e = (p - target) * torch.where(p > target, 1.7, 1.0) * gain * through
                # Removing saturated opaque off-target bundles must still have
                # a gradient when a dozen physical fibres cover a single pixel.
                e += 0.045 * (1 - target) ** 4 / torch.sqrt(1 + mass)
                grad += Mt @ e
        opt.zero_grad()
        a.grad = grad - 0.06 - 0.8 * float(max(0, 0.82 - a.detach().mean().item()))
        opt.step()
        with torch.no_grad():
            a.clamp_(0, 1)
    weight = a.detach().cpu().numpy()
    keep = weight > 0.35
    # Limit thinning to a quarter, preserving a complete underlying scalp coat.
    cap = np.quantile(weight, 0.23)
    keep |= weight >= cap
    np.save(folder / "photo-admission.npy", keep)
    save(
        folder / "occupancy-fit.json",
        dict(
            device=torch.cuda.get_device_name(),
            source_curves=n,
            admitted=int(keep.sum()),
            pixels_per_cell=scale,
            fit_on=list(VIEWS),
            retention_fraction=float(keep.mean()),
        ),
    )
