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
