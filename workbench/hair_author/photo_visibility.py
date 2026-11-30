"""Project actual tapered strand segments to native camera samples on CUDA."""

import numpy as np


def ownership(points, radius, cam, skin, device="cuda"):
    import torch

    t = lambda a: torch.as_tensor(a, device=device, dtype=torch.float32)
    pts = t(points)
    r = t(radius)
    P = t(cam["projection"])
    toward = t(cam["toward_camera"])
    h, w = skin.shape
    near = t(np.where(np.isfinite(skin), skin, -1.0)).flatten()
    depth = near.clone()
    owners = torch.full((h * w,), -1, dtype=torch.long, device=device)
    scales = cam["pixel_scale_per_m"]
    points_per = pts.shape[1]
    # Conservative pixel integration. Depth ordering uses actual metric shaft
    # samples and native facial occlusion. No photographic color enters this pass.
    for i in range(0, len(pts), 1024):
        line = pts[i : i + 1024]
        xy = line @ P[:, :3].T + P[:, 3]
        z = line @ toward
        steps = (
            torch.ceil(torch.linalg.vector_norm(torch.diff(xy, dim=1), dim=2) * 1.8)
            .long()
            .clamp(1, 192)
        )
        segments = torch.repeat_interleave(
            torch.arange(steps.numel(), device=device), steps.flatten()
        )
        origins = torch.cumsum(steps.flatten(), dim=0) - steps.flatten()
        u = (
            torch.arange(len(segments), device=device) - origins[segments] + 0.5
        ) / steps.flatten()[segments]
        curve = segments // (points_per - 1)
        j = segments % (points_per - 1)
        pos = xy[curve, j] + (xy[curve, j + 1] - xy[curve, j]) * u[:, None]
        dz = z[curve, j] + (z[curve, j + 1] - z[curve, j]) * u
        rad = r[i + curve, j] * scales
        # The foremost fibre intersecting the central reconstruction filter.
        base = pos.round().long()
        for dx, dy in ((0, 0), (0, 1), (1, 0), (0, -1), (-1, 0)):
            x = base[:, 0] + dx
            y = base[:, 1] + dy
            keep = (
                (
                    (x - pos[:, 0]).square() + (y - pos[:, 1]).square()
                    < (rad + 0.40).square()
                )
                & (x >= 0)
                & (y >= 0)
                & (x < w)
                & (y < h)
            )
            jj = torch.where(keep)[0]
            pixel = y[jj] * w + x[jj]
            d = dz[jj]
            depth.scatter_reduce_(0, pixel, d, reduce="amax", include_self=True)
            forward = (d == depth[pixel]) & (d >= near[pixel])
            owners[pixel[forward]] = i + curve[jj[forward]]
    return owners.reshape(h, w).cpu().numpy()
