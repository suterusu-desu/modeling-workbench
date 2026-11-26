"""ARKit shape and native motion measurements, adapted from legacy-v1."""

import numpy as np


def _paths(X):
    """Distance of each moving vertex's path (poses X: samples, vertices, 3) from its straight chord, share of its
    travel, and vertices whose progress along the chord falls back by more than 2 %."""
    chord = X[-1] - X[0]
    length = np.linalg.norm(chord, axis=1)
    movers = length > 0.2 * max(float(length.max()), 1e-300)
    if not movers.any():
        return {
            "deviation": 0.0,
            "reversals": 0.0,
            "movers": 0,
            "share_over_10_percent": 0.0,
            "overshoot": 0.0,
        }
    off = X[:, movers] - X[0, movers]
    c = chord[movers]
    L = length[movers]
    progress = np.einsum("gnk,nk->gn", off, c) / L**2
    deviation = (np.linalg.norm(off - progress[..., None] * c[None], axis=2) / L).max(
        axis=0
    )
    fall = (progress[:-1] - progress[1:]).max(axis=0)
    return {
        "deviation": float(deviation.max()),
        "reversals": float(np.count_nonzero(fall > 0.02)),
        "movers": int(movers.sum()),
        "share_over_10_percent": float(np.mean(deviation > 0.1)),
        "overshoot": float(progress.max() - 1),
    }


def run_face_audit(
    names,
    jaw_samples,
    hinge,
    lip_profiles,
    protected_travel,
    tooth_intrusion,
    width,
    accepted_shapes,
):
    if not np.isfinite(width) or width <= 0:
        raise ValueError("A measured mouth width is required")
    jaws = np.asarray(jaw_samples, float)
    source = jaws[0]
    if jaws.ndim != 3 or len(jaws) < 3 or len(source) < 4:
        raise ValueError(
            "Need samples of rigid lower teeth through the complete jaw travel"
        )
    rows = {}

    def check(name, observed, limit):
        observed = float(observed)
        rows[name] = {
            "observed": observed,
            "maximum": limit,
            "passed": bool(np.isfinite(observed) and observed <= limit),
        }

    check("missing_arkit_shapes", len(set(accepted_shapes) - set(names)), 0)
    residual = axis_error = 0.0
    for target in jaws[1:]:
        a = source - source.mean(0)
        b = target - target.mean(0)
        u, _, vt = np.linalg.svd(a.T @ b)
        u[:, -1] *= np.linalg.det(u @ vt)
        R = u @ vt
        t = target.mean(0) - source.mean(0) @ R
        residual = max(
            residual,
            float(np.linalg.norm(source @ R + t - target, axis=1).max()) / width,
        )
        axis_error = max(axis_error, np.linalg.norm(hinge @ R + t - hinge) / width)
    check("jaw_rigid_residual", residual, 1e-4)
    check("jaw_hinge_position", axis_error, 1e-4)
    check(
        "jaw_travel_missing",
        float(np.max(np.linalg.norm(jaws[-1] - source, axis=1)) < 0.08 * width),
        0,
    )
    check("path_reversals", _paths(jaws)["reversals"], 0)
    check("still_travel_share", max(protected_travel), 1e-4)
    check("teeth_behind_lips", max(tooth_intrusion) / width, 0.002)
    check("lips_cross", max(0.0, -min(np.min(s) for s in lip_profiles)) / width, 0.007)
    check("neutral_lip_contact", np.max(abs(lip_profiles[0])) / width, 0.012)
    return {
        "passed": all(r["passed"] for r in rows.values()),
        "unit": "mouth width unless count",
        "checks": rows,
    }
