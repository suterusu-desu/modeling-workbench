"""Extract registered character-specific expression targets in a single neutral topology."""

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

FAMILIES = {
    "smile": (
        "mouthSmileLeft",
        "mouthSmileRight",
        "cheekSquintLeft",
        "cheekSquintRight",
    ),
    "scowl": ("browDownLeft", "browDownRight", "noseSneerLeft", "noseSneerRight"),
    "surprise": ("browInnerUp", "browOuterUpLeft", "browOuterUpRight"),
    "jawOpen": ("jawOpen",),
    "funnel": ("mouthFunnel", "mouthPucker"),
    "sad": ("browInnerUp", "mouthFrownLeft", "mouthFrownRight"),
    "hardSquint": ("eyeSquintLeft", "eyeSquintRight", "eyeBlinkLeft", "eyeBlinkRight"),
}
COMBOS = {
    "laugh": ("smile", "jawOpen"),
    "angryShout": ("scowl", "jawOpen"),
    "openOh": ("funnel", "jawOpen"),
}
ZONES = {
    "surprise": "forehead",
    "scowl": "glabella-nose",
    "smile": "crow-feet-nasolabial",
}


def point_set(value):
    points = np.asarray(value, dtype=float)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not len(points)
        or not np.all(np.isfinite(points))
    ):
        raise ValueError("Expected finite 3D points")
    return points


def rigid_transform(moving, fixed):
    moving, fixed = point_set(moving), point_set(fixed)
    if (
        moving.shape != fixed.shape
        or len(fixed) < 3
        or np.linalg.matrix_rank(moving - moving.mean(0)) < 2
    ):
        raise ValueError("Rigid registration needs distributed corresponding anchors")
    a, b = moving.mean(0), fixed.mean(0)
    u, _, vt = np.linalg.svd((moving - a).T @ (fixed - b))
    proper = np.eye(3)
    proper[-1, -1] = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ proper @ u.T
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = b - rotation @ a
    return matrix


def transform(x, matrix):
    return np.asarray(x) @ matrix[:3, :3].T + matrix[:3, 3]


def lock_cranium(moving, fixed, moving_anchors, fixed_anchors, tolerance):
    """ICP on supplied cranium/ears/bridge samples. All distances use neutral units."""
    moving, fixed = point_set(moving), point_set(fixed)
    matrix = rigid_transform(moving_anchors, fixed_anchors)
    tree = cKDTree(fixed)
    for _ in range(40):
        x = transform(moving, matrix)
        dist, idx = tree.query(x)
        good = dist <= np.quantile(dist, 0.85)
        step = rigid_transform(x[good], fixed[idx[good]])
        matrix = step @ matrix
        if np.max(np.abs(step - np.eye(4))) < 1e-8:
            break
    x = transform(moving, matrix)
    residuals = np.r_[tree.query(x)[0], cKDTree(x).query(fixed)[0]]
    anchor_error = np.linalg.norm(
        transform(moving_anchors, matrix) - fixed_anchors, axis=1
    )
    if (
        not np.isfinite(tolerance)
        or tolerance <= 0
        or max(np.quantile(residuals, 0.95), anchor_error.max()) > tolerance
    ):
        raise ValueError(
            "Rigid cranium, ears or nasal bridge exceed the registration tolerance"
        )
    return matrix, float(np.quantile(residuals, 0.95))


def anatomical_mask(canonical, family):
    """Muscle influence in ICT's neutral metre coordinate frame, independent of pose."""
    x, y, z = point_set(canonical).T

    def oval(cx, cy, cz, rx, ry, rz):
        distance = np.sqrt(
            ((abs(x) - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 + ((z - cz) / rz) ** 2
        )
        t = np.clip((1 - distance) * 3, 0, 1)
        return t * t * (3 - 2 * t)

    cheeks = oval(0.042, -0.084, -0.013, 0.043, 0.052, 0.056)
    lips = oval(0.010, -0.103, -0.037, 0.053, 0.044, 0.041)
    eyes = oval(0.037, -0.090, 0.038, 0.042, 0.034, 0.033)
    brow = oval(0.029, -0.080, 0.058, 0.048, 0.047, 0.046)
    jaw = oval(0.026, -0.078, -0.057, 0.063, 0.083, 0.054)
    masks = {
        "smile": np.maximum.reduce([cheeks, lips, eyes]),
        "scowl": np.maximum(brow, cheeks),
        "surprise": brow,
        "jawOpen": np.maximum(lips, jaw),
        "funnel": lips,
        "sad": np.maximum(lips, brow),
        "hardSquint": np.maximum(eyes, cheeks),
    }
    if family in COMBOS:
        a, b = COMBOS[family]
        result = np.maximum(masks[a], masks[b])
    else:
        result = masks[family].copy()
    result[
        (abs(x) > 0.074)
        | (z > 0.111)
        | (y > 0.010)
        | ((abs(x) < 0.009) & (z > 0.025) & (z < 0.046))
    ] = 0
    return result


def wrap_target(
    neutral,
    canonical,
    feature_ids,
    feature_targets,
    family,
    *,
    rest_maps,
    pose_maps,
    accepted_depth,
    stationary,
    window,
    cell,
    knot_spacing,
    accuracy,
    placement_error,
):
    """Transfer a registered pose change, measured against its own rest variants.

    Input charts are in the accepted neutral frame, after cranium registration.
    Feature correspondences carry tangential motion. Only the depth change that
    exceeds run disagreement and placement uncertainty drives the normal field.
    """
    from .fitting.guide_synthesis import pose_change, change_band, fit_depth_field

    neutral = point_set(neutral)
    mask = anatomical_mask(canonical, family)
    if len(mask) != len(neutral):
        raise ValueError("Canonical and accepted neutral topology must correspond")
    ids = np.asarray(feature_ids, dtype=int)
    targets = point_set(feature_targets)
    if (
        ids.ndim != 1
        or len(ids) != len(targets)
        or len(ids) < 4
        or np.any(ids < 0)
        or np.any(ids >= len(neutral))
        or len(np.unique(ids)) != len(ids)
    ):
        raise ValueError("Supply measured homologous feature correspondences")
    signal = pose_change(
        rest_maps,
        pose_maps,
        stationary,
        reference=accepted_depth,
        window=window,
        cell=cell,
    )
    change = signal["change"]
    uncertainty = change_band(
        signal["spread"],
        change,
        cell=cell,
        position_uncertainty=placement_error,
        accuracy=accuracy,
    )["band"]
    credible = np.sign(change) * np.maximum(0.0, np.abs(change) - uncertainty)
    y, x = np.indices(change.shape)
    chart = np.stack(
        (window[0] + (x + 0.5) * cell, window[2] + (y + 0.5) * cell), axis=-1
    )
    good = np.isfinite(credible)
    in_chart = (
        (neutral[:, 0] >= window[0])
        & (neutral[:, 0] <= window[1])
        & (neutral[:, 2] >= window[2])
        & (neutral[:, 2] <= window[3])
        & (mask > 0)
    )
    if not in_chart.any():
        raise ValueError("Active facial tissue is outside the registered guide window")
    depth = fit_depth_field(
        chart[good],
        credible[good],
        box=window,
        knots=knot_spacing,
        bending=0.002,
        evaluate_at=neutral[in_chart][:, [0, 2]],
    )
    delta = np.zeros_like(neutral)
    fixed = np.flatnonzero(mask == 0)
    fixed = np.setdiff1d(fixed[:: max(1, len(fixed) // 64)], ids)
    controls = np.r_[ids, fixed]
    xy = np.vstack(((targets - neutral[ids])[:, [0, 2]], np.zeros((len(fixed), 2))))
    points, unique = np.unique(neutral[controls], axis=0, return_index=True)
    delta[:, [0, 2]] = RBFInterpolator(points, xy[unique], kernel="linear", degree=0)(
        neutral
    )
    delta[in_chart, 1] = depth["evaluated"]
    return delta * mask[:, None], signal["public_metrics"]


def fit_actor_guide(subject, companion, feature_ids, feature_targets, family, **charts):
    """Entry point for transferring a generated guide after both neutral reviews."""
    from .tripo import digest

    masters = set()
    for folder in map(Path, (subject, companion)):
        out = folder / "overlay"
        measurement = json.loads((out / "measurement.json").read_text())
        master = json.loads((folder / "master-cage/master.json").read_text())
        if (
            digest(master["guide"]["path"]) != measurement["master_sha256"]
            or digest(folder / "seamless.blend") != measurement["native_fitted_scene"]
            or digest(folder / "master-cage/fitted.npy") != measurement["fitted_sha256"]
            or digest(folder / "master-cage/seed.npz") != measurement["seed_sha256"]
        ):
            raise ValueError("Neutral changed after cage measurement")
        regions = {
            "lid region",
            "brows",
            "bridge and alae",
            "lips",
            "cheeks",
            "jaw",
            "ears",
            "head above collar",
        }
        if (
            measurement.get("status") != "awaiting visual review"
            or any(
                not regions.issubset(measurement[key])
                for key in ("fitted_to_master", "master_to_fitted")
            )
            or any(
                not (0 <= region["max_mm"] < 0.5)
                for key in ("fitted_to_master", "master_to_fitted")
                for region in measurement[key].values()
            )
        ):
            raise ValueError("Neutral exceeds the cage distance limit")
        expected = (
            "front.png",
            "three-quarter.png",
            "left.png",
            "right.png",
            "master-vs-fit.png",
            "corrected-vs-fit.png",
        )
        for name in expected:
            if digest(out / name) != measurement["evidence_sha256"][name]:
                raise ValueError("Neutral evidence changed after measurement")
        review = json.loads((out / "visual-review.json").read_text())
        if (
            review.get("status") != "accepted"
            or review.get("defects") != []
            or review.get("measurement_sha256") != digest(out / "measurement.json")
        ):
            raise ValueError("Neutral is awaiting native-resolution visual acceptance")
        masters.add(measurement["master_sha256"])
    if len(masters) != 2:
        raise ValueError("The pilot needs both distinct protagonists")
    cage = Path(subject) / "master-cage"
    neutral = np.load(cage / "fitted.npy")
    with np.load(cage / "seed.npz") as seed:
        canonical = seed["rest"]
    return wrap_target(
        neutral, canonical, feature_ids, feature_targets, family, **charts
    )


def coefficients(weight):
    w = float(weight)
    if not 0 <= w <= 1:
        raise ValueError("Expression weight must be between zero and one")
    return 1 - abs(2 * w - 1), max(0, 2 * w - 1)


def combo_residual(neutral, combo, peak_a, peak_b):
    return (
        np.asarray(combo)
        - np.asarray(peak_a)
        - np.asarray(peak_b)
        + np.asarray(neutral)
    )


def wrinkle_delta(neutral_normal, peak_normal, zone):
    """Encode the signed change of tangent slopes as a neutral-centred normal."""
    a = np.asarray(neutral_normal, dtype=np.float32)
    b = np.asarray(peak_normal, dtype=np.float32)
    zone = np.asarray(zone, dtype=np.float32)
    if a.shape != b.shape or a.shape[-1] != 3 or zone.shape != a.shape[:-1]:
        raise ValueError(
            "Wrinkle normals and anatomical zone must share the registered UV atlas"
        )
    slopes = (
        b[..., :2] / np.maximum(b[..., 2:], 0.08)
        - a[..., :2] / np.maximum(a[..., 2:], 0.08)
    ) * zone[..., None]
    v = np.concatenate((slopes, np.ones_like(slopes[..., :1])), axis=-1)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def riglogic(families, combos, wrinkles, jaw_reference):
    return {
        "schema": "workbench.facs-riglogic.v1",
        "space": "glTF local POSITION deltas",
        "families": {
            name: {
                "mid": name + "_50",
                "peak": name + "_100",
                "controls": FAMILIES[name],
            }
            for name in families
        },
        "mid_weight": "1 - abs(2*w - 1)",
        "peak_weight": "max(0,2*w-1)",
        "combos": {
            name: {
                "morph": name + "_residual",
                "controls": COMBOS[name],
                "weight": "w_a*w_b",
            }
            for name in combos
        },
        "jaw_reference": jaw_reference,
        "wrinkle_zones": wrinkles,
        "wrinkle_evaluation": "slope = n.xy/n.z + sum(w_i * detail_i.xy/detail_i.z); normalize(float3(slope,1))",
        "secondary_channels": "Add independent ICT asymmetry and secondary motion after subtracting any matching bilateral ICT contribution.",
    }
