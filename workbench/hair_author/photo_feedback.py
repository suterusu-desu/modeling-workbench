"""Fit a smooth root-fixed 3D correction from measured native-render silhouette residuals."""

from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from .projection import Mesh
from ..likeness_audit.audit import VIEWS, read, save


def contour(mask, blur):
    smooth = (gaussian_filter(mask.astype("f4"), blur) > 0.49).astype("u1")
    polygons = cv2.findContours(smooth, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
    return np.concatenate([p[::3, 0] for p in polygons if cv2.arcLength(p, True) > 35])


def refine(case, folder, images):
    import torch
    import torch.nn.functional as F

    folder = Path(folder)
    images = Path(images)
    case = read(case)
    cams = read(case["cameras"])
    refs = Path(case["baseline_hair"]) / "refs"
    with np.load(folder / "geometry.npz") as geo:
        head = Mesh(geo["xyz"], geo["triangles"])
    with np.load(folder / "follicles.npz") as f:
        payload = dict(f)
    guides = payload["guides"]
    rows = []
    counts = {}
    offset = 0
    # Use evaluated, posed-neutral shafts, including the interpolation, feather
    # and trimming performed by the actual Blender graph.
    with np.load(folder / "bound.npz") as fibers:
        from ..strand_binding import GROUPS

        for k in GROUPS[:-1]:
            p = fibers[k]
            family = payload["family"][offset : offset + len(p)]
            offset += len(p)
            p = p[::4]
            family = family[::4]
            st = np.linspace(0, p.shape[1] - 1, (p.shape[1] - 1) * 3 + 1)
            lo = st.astype(int)
            hi = (lo + 1).clip(max=p.shape[1] - 1)
            a = st - lo
            curve = p[:, lo] * (1 - a)[None, :, None] + p[:, hi] * a[None, :, None]
            rows.append(
                (
                    curve.reshape(-1, 3),
                    np.tile(st / (p.shape[1] - 1), len(p)),
                    np.repeat(family, len(st)),
                )
            )
    points, frac, family = map(np.concatenate, zip(*rows))
    tensor = lambda a: torch.as_tensor(a, device="cuda", dtype=torch.float32)
    observations = []
    for view, file in VIEWS.items():
        key = "face" if view == "front" else view
        cam = cams[key]
        P = np.asarray(cam["projection"])
        axis = cam["toward_camera"]
        ref = np.asarray(Image.open(refs / (key + "_mask.png")).convert("L")) > 127
        snap = (
            np.asarray(Image.open(images / (file + "-alpha.png")).getchannel("A")) > 127
        )
        target = contour(ref, 4)
        render = contour(snap, 4)
        head_z = head.raster(cam, (0, 0, ref.shape[1], ref.shape[0]))[1]
        uv = points @ P[:, :3].T + P[:, 3]
        pix = uv.round().astype(int)
        d = points @ axis
        x, y = pix.T
        x = x.clip(0, ref.shape[1] - 1)
        y = y.clip(0, ref.shape[0] - 1)
        cand = np.flatnonzero((frac > 0.038) & (d >= head_z[y, x] - 0.00015))
        tree = cKDTree(uv[cand])
        kt = cKDTree(target)
        kr = cKDTree(render)
        t0 = kt.query(render)[1]
        s1 = kr.query(target)[1]
        src = np.vstack((render, render[s1]))
        dst = np.vstack((target[t0], target))
        near, ii = tree.query(src, k=7)
        front = d[cand[ii]] - np.minimum(near, 10) * 0.001
        choose = front.argmax(1)
        ij = np.arange(len(near))
        j = cand[ii[ij, choose]]
        good = near[ij, choose] < 6
        j = j[good]
        delta = np.clip(dst[good] - src[good], -60, 60) / cam["pixel_scale_per_m"]
        t = frac[j]
        g = family[j]
        # Express the constraint at the guide station governing each visible
        # native shaft. Root displacement is exactly zero in all cameras.
        s = t * (guides.shape[1] - 1)
        lo = s.astype(int)
        hi = np.minimum(lo + 1, guides.shape[1] - 1)
        gxyz = (
            guides[g, lo] * (1 - (s - lo))[:, None] + guides[g, hi] * (s - lo)[:, None]
        )
        observations.append(
            (
                tensor(gxyz),
                tensor(t),
                tensor(P[:, :3] / cam["pixel_scale_per_m"]),
                tensor(delta),
            )
        )
        counts[view] = {
            "observations": len(j),
            "initial_iou": float((snap & ref).sum() / (snap | ref).sum()),
        }
    lo = tensor(guides.min((0, 1)) - 0.008)
    hi = tensor(guides.max((0, 1)) + 0.008)
    coeff = torch.zeros(1, 3, 19, 19, 19, device="cuda", requires_grad=True)

    def offsets(x, f):
        grid = (2 * (x - lo) / (hi - lo) - 1).reshape(1, 1, 1, -1, 3)
        e = (
            F.grid_sample(coeff, grid, align_corners=True, padding_mode="border")
            .reshape(3, -1)
            .T
        )
        return e * torch.clamp(f[:, None] * 4, max=1)

    opt = torch.optim.Adam([coeff], lr=0.0011)
    for epoch in range(90):
        loss = 0
        for x, f, proj, target in observations:
            e = offsets(x, f) @ proj.T - target
            loss += F.smooth_l1_loss(100 * e, torch.zeros_like(e), beta=0.15)
        loss += sum(
            torch.diff(coeff, dim=a).mul(100).square().mean() * 0.35
            + torch.diff(coeff, dim=a, n=2).mul(100).square().mean() * 1.7
            for a in (2, 3, 4)
        )
        loss += coeff.mul(100).square().mean() * 0.24
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        f = np.tile(np.linspace(0, 1, guides.shape[1]), len(guides))
        delta = (
            offsets(tensor(guides.reshape(-1, 3)), tensor(f))
            .cpu()
            .numpy()
            .reshape(guides.shape)
        )
    payload["guides"] = guides + delta
    np.savez(folder / "follicles.npz", **payload)
    save(
        folder / "silhouette-feedback.json",
        dict(
            views=counts,
            grid=list(coeff.shape[-3:]),
            max_delta_mm=float(np.linalg.norm(delta, axis=-1).max() * 1000),
            source=str(images),
        ),
    )
