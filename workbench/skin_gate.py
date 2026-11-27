"""Comparable exterior tissues for the neutral cage measurement."""

import numpy as np

REGIONS = (
    "forehead",
    "brows",
    "outer eyelids",
    "nose bridge/alae",
    "cheeks",
    "outer lip vermilion",
    "jawline",
    "ears",
)
LIMITS = {"p95_mm": 0.40}


def passed(views, limit=LIMITS["p95_mm"]):
    return len(views) == 2 and all(
        set(view) == set(REGIONS)
        and all(
            row["samples"] > 0
            and 0 <= row["p95_mm"] <= limit
            and np.isfinite(row["max_mm"])
            and row["max_mm"] >= row["p95_mm"]
            for row in view.values()
        )
        for view in views
    )


def inside(points, polygon):
    """Even/odd containment in the registered frontal plane."""
    x, z = points.T
    mask = np.zeros(len(points), bool)
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        if a[1] != b[1]:
            mask ^= ((a[1] > z) != (b[1] > z)) & (
                x < (b[0] - a[0]) * (z - a[1]) / (b[1] - a[1]) + a[0]
            )
    return mask


def regions(p, canonical_lm):
    x, y, z = p.T
    side = abs(x)
    mouth = inside(p[:, [0, 2]], canonical_lm[48:60][:, [0, 2]])
    # Material support follows the mandibular contour from each angle of
    # the jaw to the chin. A horizontal slab also labels the anterior neck
    # as jaw and misses the lateral rami above the level of the lips.
    jaw_distance = np.full(len(p), np.inf)
    for a, b in zip(canonical_lm[1:15], canonical_lm[2:16]):
        edge = b - a
        t = np.clip(np.einsum("ij,j->i", p - a, edge) / np.dot(edge, edge), 0, 1)
        jaw_distance = np.minimum(
            jaw_distance, np.linalg.norm(p - (a + t[:, None] * edge), axis=1)
        )
    jaw_band = 0.42 * np.linalg.norm(canonical_lm[8] - canonical_lm[57])
    submental = (
        (side < 0.038) & (y < -0.073) & (z < canonical_lm[8, 2] + 0.005) & (z > -0.088)
    )
    return {
        "forehead": (side < 0.065) & (z >= 0.069) & (z < 0.109) & (y < -0.040),
        "outer eyelids": (side > 0.013)
        & (side < 0.055)
        & (z > 0.020)
        & (z < 0.047)
        & (y < -0.060),
        "brows": (side > 0.012)
        & (side < 0.060)
        & (z >= 0.047)
        & (z < 0.069)
        & (y < -0.051),
        "nose bridge/alae": (side < 0.026) & (z > -0.024) & (z < 0.041) & (y < -0.086),
        "outer lip vermilion": mouth & (y < -0.073),
        "cheeks": (side > 0.031)
        & (side < 0.070)
        & (z > -0.039)
        & (z < 0.017)
        & (y < -0.041),
        "jawline": ((jaw_distance < jaw_band) | submental) & ~mouth,
        "ears": (side > 0.068) & (y > -0.040) & (z > -0.041) & (z < 0.050),
    }


def interior_quads(rest, q, level):
    from .cage_fit import aperture_rings, boundary_loops

    e = np.sort(np.stack((q, np.roll(q, -1, axis=1)), axis=-1).reshape(-1, 2), axis=1)
    edges, n = np.unique(e, axis=0, return_counts=True)
    interior = np.zeros(len(q), bool)
    for loop in boundary_loops(edges[n == 1]):
        height = rest[loop, 2].mean()
        if height < -0.10:
            continue
        rings = aperture_rings(loop, q, (2 if height > 0 else 7) * (2**level))
        inside_ring = np.zeros(len(rest), bool)
        inside_ring[np.concatenate(rings[:-1])] = True
        interior |= inside_ring[q].any(1)
    return interior


def master_support(points, faces, colors, landmarks, curves):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    # Trace connected dark neutral fabric from the base of the original bust.
    # The beard/skin above the jaw can also be dark; color alone is insufficient.
    rgba = colors.astype(float)
    candidate = (
        (rgba[:, 0] < 1.14 * rgba[:, 2])
        | ((rgba.max(1) < 66) & (np.ptp(rgba, axis=1) < 15))
    ) & (points[:, 2] < landmarks[8, 2] + 0.047)
    subset = faces[candidate[faces].all(1)]
    xyz, inv = np.unique(points[subset].reshape(-1, 3), axis=0, return_inverse=True)
    tri = inv.reshape(-1, 3)
    a = tri.ravel()
    b = np.roll(tri, -1, axis=1).ravel()
    _, labels = connected_components(
        coo_matrix(
            (np.ones(len(a), dtype=bool), (a, b)), shape=(len(xyz), len(xyz))
        ).tocsr(),
        directed=False,
    )
    seed = labels[xyz[:, 2] < xyz[:, 2].min() + 0.004]
    cloth = xyz[np.isin(labels, np.unique(seed))]
    if not len(cloth):
        raise ValueError("Raw collar has no connected base")
    center = (cloth[:, :2].max(0) + cloth[:, :2].min(0)) / 2

    def polar(v):
        xy = v[:, :2] - center
        return np.arctan2(xy[:, 1], xy[:, 0]), np.linalg.norm(xy, axis=1)

    a, r = polar(cloth)
    stations = np.linspace(-np.pi, np.pi, 96, endpoint=False)
    top = []
    radius = []
    for th in stations:
        band = abs(np.angle(np.exp(1j * (a - th)))) < np.pi / 48
        if not band.any():
            raise ValueError("Incomplete raw collar circumference")
        h = np.quantile(cloth[band, 2], 0.995)
        top.append(h)
        radius.append(np.quantile(r[band & (cloth[:, 2] > h - 0.009)], 0.99))

    def below(v):
        ang, rho = polar(v)
        return (v[:, 2] <= np.interp(ang, stations, top, period=2 * np.pi)) & (
            rho <= np.interp(ang, stations, radius, period=2 * np.pi) + 0.001
        )

    # Also omit exposed exterior fabric lower on the bell-shaped bust.
    from scipy.spatial import cKDTree

    angle, _ = polar(points)
    under_rim = points[:, 2] <= np.interp(angle, stations, top, period=2 * np.pi)
    # At the shoulder/flare the garment can extend beyond the radius of its
    # upper rim. Preserve protruding warm chin skin while excluding that cloth.
    cloth_mask = below(points) | (under_rim & candidate)
    check = np.flatnonzero(candidate & ~cloth_mask)
    if len(check):
        cloth_mask[check] |= cKDTree(cloth).query(points[check])[0] < 1e-7
    eyes = {}
    for side, (up, low) in curves.items():
        polygon = np.vstack((up, np.asarray(low)[-2:0:-1]))
        eyes[side] = inside(points[:, [0, 2]], polygon) & (
            points[:, 1] < landmarks[27, 1] + 0.012
        )
    return cloth_mask, eyes, below


def prepare(path, src, faces, uv, image, guide, seed, corner_tri, filtered=False):
    from .skin_transfer import lookup

    base = seed["rest"]
    q = seed["quads"]
    lm = seed["landmarks"]
    internal = interior_quads(base, q, int(seed.get("subdivision_level", 0)))
    collar, eyes, below = master_support(
        src, faces, lookup(image, uv), lm, guide["apertures"]
    )
    source_valid = ~collar.copy()
    for mask in eyes.values():
        source_valid &= ~mask
    aperture_vertices = int((~source_valid & ~collar).sum())
    raw_faces = faces[source_valid[faces].all(1)]
    p = np.load(path.parent / "master-cage/fitted.npy")
    tri = q.ravel()[corner_tri]
    outer = ~internal[corner_tri[:, 0] // 4] & ~below(p[tri].mean(1))
    if filtered:
        from .surface_visibility import exposed

        mm = 0.001 * np.linalg.norm(lm[45] - lm[36]) / 0.092
        scan_visible = exposed(src, faces, mm)
        use = source_valid[faces].all(1) & scan_visible
        raw_faces = faces[use]
        source_valid[:] = False
        source_valid[raw_faces.ravel()] = True
        native_visible = exposed(p, tri, mm)
    else:
        scan_visible = np.ones(len(faces), bool)
        native_visible = np.ones(len(tri), bool)
    np.savez(
        path / "outer-support.npz",
        visible_outer=outer & native_visible,
        raw=src,
        raw_faces=raw_faces,
        outer=outer,
        raw_valid=source_valid,
        **{"eye_" + k: v for k, v in eyes.items()},
    )
    return {
        "hidden_master_triangles": int((~scan_visible).sum()),
        "hidden_fitted_outer_triangles": int((outer & ~native_visible).sum()),
        "raw_below_collar": int(collar.sum()),
        "raw_aperture": aperture_vertices,
        "ict_posterior_lip_and_lid_quads": int(internal.sum()),
        "ict_exterior_triangles": int(outer.sum()),
        "ict_occluded_collar_triangles": int(
            (~outer & ~internal[corner_tri[:, 0] // 4]).sum()
        ),
    }


def require_geometry(measurement):
    raw = measurement.get("mask_version") == "visible-area-raw-skin-v1"
    if raw:
        folds = measurement.get("frontal_exterior_folds", {})
        optics = measurement.get("exterior_optical_triangle_pairs", {})
        if (set(folds) != {"outer eyelids", "outer lip vermilion"}
                or any(row.get("double_hits") != 0 or not row.get("samples") for row in folds.values())
                or set(optics) != {"Globe.R", "Globe.L", "Cornea.R", "Cornea.L"}
                or any(v != 0 for v in optics.values())):
            raise ValueError("Raw cage has unresolved fold or optical clearance evidence")
    if (
        (not raw and measurement.get("mask_version") != "visible-area-filtered-skin-v3")
        or measurement.get("status") != "awaiting visual review"
        or measurement.get("skin_quads") != 44576
        or measurement.get("intersecting_exterior_triangles") != 0
        or not passed(
            (
                measurement.get("fitted_to_master", {}),
                measurement.get("master_to_fitted", {}),
            ), 0.30 if raw else LIMITS["p95_mm"]
        )
    ):
        raise ValueError(
            "Visible outer skin has not passed the registered neutral cage gate"
        )
