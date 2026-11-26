"""Minimal bounded blendshape carriers from legacy-v1."""

import numpy as np

BASES = {
    "main": lambda s: s,
    "mid": lambda s: 4 * s * (1 - s),
    "early": lambda s: 6.75 * s * (1 - s) ** 2,
    "late": lambda s: 6.75 * s**2 * (1 - s),
}
SETS = (("main",), ("main", "mid"), ("main", "early", "late"))
TIMING = {
    "close": 0.083,
    "hold": 0.033,
    "open": 0.217,
}  # seconds; eased, as a reference avatar's blink clip


def _phases(phases):
    s = np.asarray(phases, float)
    if (
        s.ndim != 1
        or len(s) < 2
        or s[0] != 0.0
        or s[-1] != 1.0
        or np.any(np.diff(s) <= 0)
    ):
        raise ValueError("Phases must rise from 0 (rest) to 1 (the end pose)")
    return s


def _fit(D, s, names):
    """Main shape = end pose; correctives by least squares on what it misses. Returns shapes and per-phase errors."""
    main = D[-1]
    miss = D - s[:, None, None] * main
    shapes = {"main": main}
    extra = [n for n in names if n != "main"]
    if extra:
        B = np.stack([BASES[n](s) for n in extra], axis=1)  # (phases, correctives)
        coef, *_ = np.linalg.lstsq(B, miss.reshape(len(s), -1), rcond=None)
        for n, c in zip(extra, coef):
            shapes[n] = c.reshape(main.shape)
        miss = miss - np.einsum("pk,knd->pnd", B, coef.reshape(len(extra), *main.shape))
    return shapes, np.linalg.norm(miss, axis=2).max(axis=1)


def evaluate(rest, shapes, s, drivers=None):
    """Positions of a baked object at main-shape weight s; each shape's weight follows its driver (`drivers` maps a
    shape name to its driver, as a bake's `drivers` does; shapes named after a driver need no mapping)."""
    out = np.asarray(rest, float) + 0.0
    for n, delta in shapes.items():
        out = out + BASES[(drivers or {}).get(n, n)](float(s)) * delta
    return out


def _clearance(rest, shapes, obstacle, centre, samples, angular_radius_degrees):
    from .motion_paths import keep_clearance

    obs = np.asarray(obstacle, float)
    c = obs.mean(axis=0) if centre is None else np.asarray(centre, float)
    gap = lambda P: (
        np.linalg.norm(P - c, axis=1)
        - keep_clearance(
            P, obs, c, -1.0, angular_radius_degrees=angular_radius_degrees
        )["envelope"]
    )
    start = gap(np.asarray(rest, float))
    follow = np.isfinite(start) & (start >= 0)
    worst, at = np.inf, None
    for s in samples:
        g = gap(evaluate(rest, shapes, s))[follow]
        g = g[np.isfinite(g)]
        if len(g) and g.min() < worst:
            worst, at = float(g.min()), float(s)
    return {
        "closest": None if at is None else worst,
        "at_weight": at,
        "followed_points": int(follow.sum()),
    }


def bake_shapes(
    objects,
    phases,
    *,
    tolerance,
    name="blink",
    obstacles=None,
    samples=41,
    max_shapes=3,
    angular_radius_degrees=2.0,
):
    """The fewest shapes that carry every object's motion within `tolerance` (largest vertex distance).

    `objects`: {object: (rest (N, 3), poses (phases, N, 3))}, the poses at the given `phases`. `obstacles`:
    {object: {'obstacle': (M, 3) points, 'centre': optional}} for the clearance report between phases. Returns
    `shapes` ({object: {shape name: delta}}), `drivers` ({shape name: driver}), the chosen set's `per_phase_error` and
    `max_error`, every candidate set's errors and clearance, and whether the chosen set meets the tolerance.
    """
    s = _phases(phases)
    if not objects:
        raise ValueError("At least one object to bake is required")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("The tolerance must be a positive distance")
    data = {}
    for obj, (rest, poses) in objects.items():
        R = np.asarray(rest, float)
        P = np.asarray(poses, float)
        if (
            R.ndim != 2
            or R.shape[1] != 3
            or P.shape != (len(s), *R.shape)
            or not np.isfinite(P).all()
        ):
            raise ValueError(
                f"Object {obj!r} needs finite poses of every rest vertex at every phase"
            )
        if np.abs(P[0] - R).max() > 1e-9:
            raise ValueError(
                f"Object {obj!r}: the pose at phase 0 must be the rest pose"
            )
        data[obj] = (R, P - R)
    dense = np.linspace(0.0, 1.0, int(samples))
    candidates, chosen = [], None
    for names in SETS:
        if len(names) > max_shapes:
            break
        row = {"drivers": list(names), "objects": {}}
        fitted = {}
        for obj, (R, D) in data.items():
            shapes, err = _fit(D, s, names)
            fitted[obj] = shapes
            entry = {
                "max_error": float(err.max()),
                "per_phase_error": dict(zip(map(float, s), map(float, err))),
            }
            if obstacles and obj in obstacles:
                o = obstacles[obj]
                entry["clearance"] = _clearance(
                    R,
                    shapes,
                    o["obstacle"],
                    o.get("centre"),
                    dense,
                    angular_radius_degrees,
                )
            row["objects"][obj] = entry
        row["max_error"] = max(e["max_error"] for e in row["objects"].values())
        row["within_tolerance"] = row["max_error"] <= tolerance
        candidates.append(row)
        if row["within_tolerance"] and chosen is None:
            chosen = (row, fitted)
    if chosen is None:
        chosen = (candidates[-1], fitted)
    row, fitted = chosen
    label = lambda n: name if n == "main" else f"{name}_{n}"
    return {
        "shapes": {
            obj: {label(n): delta for n, delta in shapes.items()}
            for obj, shapes in fitted.items()
        },
        "drivers": {label(n): n for n in row["drivers"]},
        "shape_count": len(row["drivers"]),
        "within_tolerance": row["within_tolerance"],
        "tolerance": float(tolerance),
        "max_error": row["max_error"],
        "objects": row["objects"],
        "candidates": candidates,
        "objective": "Main shape = the end pose; correctives fitted by least squares on the remaining motion, driven "
        "by bumps of the main weight that vanish at 0 and 1",
        "limits": "Errors at the sampled phases; clearance sampled between them from the obstacle envelope. The "
        "shipped look still needs the clip played in the target engine.",
    }


def clip_curve(drivers, *, timing=None, fps=60):
    """Keyframes of one eased blink: close, hold, open. Each shape's weight follows its driver of the main weight."""
    t = {**TIMING, **(timing or {})}
    if min(t["close"], t["open"]) <= 0 or t["hold"] < 0 or not 1 <= fps <= 240:
        raise ValueError(
            "Close and open need positive durations, hold a nonnegative one, fps 1..240"
        )
    ease = lambda u: u * u * (3 - 2 * u)
    total = t["close"] + t["hold"] + t["open"]
    frames = []
    for k in range(int(round(total * fps)) + 1):
        time = min(k / fps, total)
        if time <= t["close"]:
            w = ease(time / t["close"])
        elif time <= t["close"] + t["hold"]:
            w = 1.0
        else:
            w = 1 - ease(min((time - t["close"] - t["hold"]) / t["open"], 1.0))
        frames.append(
            {
                "frame": k,
                "time": time,
                "weight": w,
                "weights": {shape: float(BASES[d](w)) for shape, d in drivers.items()},
            }
        )
    return {"fps": fps, "timing": t, "frames": frames}
