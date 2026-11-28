"""Fit a measured anterior optical shell within the clearance of both eyelid endpoints."""

import numpy as np


def anterior_fit(
    optics, skin_states, master, master_faces, curves, *, follow_margin=False
):
    """Lift both optical surfaces together, holding posterior geometry and the aperture perimeter."""
    from ..skin_transfer import cast, EmbreeScene, TriangleMesh
    from ..skin_gate import inside
    from scipy.spatial import cKDTree

    upper, lower = map(np.asarray, curves)
    contour = np.vstack((upper, lower[-2:0:-1]))
    width = np.ptp(upper[:, 0])
    margin_vertices = np.vstack(
        [
            a + (b - a) * u
            for a, b in zip(contour, np.roll(contour, -1, axis=0))
            for u in np.linspace(0, 1, 24, endpoint=False)
        ]
    )
    edge = cKDTree(margin_vertices)

    def depth(v, t, o):
        sc = EmbreeScene()
        keep = TriangleMesh(sc, v.astype("f4"), t.astype("i4"))
        h, _, d = cast(sc, o, np.broadcast_to([0, 1, 0], o.shape))
        y = o[:, 1] + d
        y[h < 0] = np.nan
        return y

    result = {}
    for name, (p, t) in optics.items():
        xz = p[:, [0, 2]]
        mask = inside(xz, contour)
        y0 = p[:, 1].min() - width
        orig = p.copy()
        orig[:, 1] = y0
        depths = [depth(v, f, orig) for v, f in optics.values()]
        shell = np.fmin.reduce(depths)
        src = depth(master, master_faces, orig)
        # Keep the measured surface behind the closed skin, including a native precision margin.
        closed = depth(*skin_states[1], orig)
        clearance = np.finfo("f4").eps * max(np.max(abs(p)), 1.0) * 32
        front = np.maximum(src, closed + clearance)
        shift = np.minimum(np.nan_to_num(front - shell), 0.0)
        edge_distance = edge.query(xz)[0]
        height = np.max(upper[:, 1] - np.interp(upper[:, 0], lower[:, 0], lower[:, 1]))
        w = np.clip(edge_distance / (height / 2), 0, 1)
        w *= w * (3 - 2 * w)
        # The front cap may move. Its far side retains its own curvature.
        depth_weight = np.clip(
            1 - (p[:, 1] - shell) / max(np.ptp(p[:, 1]) / 2, 1e-8), 0, 1
        )
        if follow_margin:
            # Carry the measured anterior shift through the visible perimeter, fading
            # over the first mesh edge behind it. A half-aperture taper darkens the
            # sclera by leaving the optical cap buried at the medial and lateral ends.
            length = np.median(np.linalg.norm(p[t[:, 0]] - p[t[:, 1]], axis=1))
            idx = np.flatnonzero(mask & np.isfinite(src) & np.isfinite(shell))
            if not len(idx):
                raise ValueError("The optical cap misses the measured aperture")
            nearest = idx[cKDTree(xz[idx]).query(xz)[1]]
            shift = np.where(mask, shift, shift[nearest])
            w = np.where(
                mask, 1.0, np.clip(1 - edge_distance / max(length, 1e-9), 0, 1)
            )
            w *= w * (3 - 2 * w)
            neutral = depth(*skin_states[0], orig)
            stop = np.where(neutral < shell, neutral + clearance, -np.inf)
            stop = np.fmax(stop, closed + clearance)
            shift = np.minimum(0.0, np.fmax(shift, stop - shell))
        delta = np.nan_to_num(w * depth_weight) * shift * (1 if follow_margin else mask)
        q = p.copy()
        q[:, 1] += delta
        result[name] = q
    return result


def scleral_target(globe, triangles, cornea, goal):
    """Seat exposed sclera while preserving the complete accepted corneal footprint."""
    low, high = cornea[:, [0, 2]].min(0), cornea[:, [0, 2]].max(0)
    center = (low + high) / 2
    radius = (high - low) / 2
    radial = np.linalg.norm((globe[:, [0, 2]] - center) / radius, axis=1)
    edge = np.median(
        np.linalg.norm(globe[triangles[:, 0]] - globe[triangles[:, 1]], axis=1)
    )
    weight = np.clip((radial - 1) * radius.min() / edge, 0, 1)
    weight *= weight * (3 - 2 * weight)
    return globe + (goal - globe) * weight[:, None]
