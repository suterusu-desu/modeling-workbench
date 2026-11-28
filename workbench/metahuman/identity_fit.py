"""Fit native orbital envelopes to independently measured frontal and profile margins."""

import copy
import json

import numpy as np

from .identity_review import margins, rgb


def solve(case, root, evaluate):
    views = ("eye-front", "eye-right", "eye-profile")
    config = case["identity_measurements"]["margins"]

    def heights(folder):
        result = []
        for key in views:
            cfg = config[key]
            upper, lower = margins(
                rgb(folder / (key + ".png")),
                cfg["x"],
                cfg["bands"]["default"],
                key == "eye-profile",
            )
            result.append(lower - upper)
        return np.asarray(result)

    observed = heights(root / "portraits/source/neutral")
    base = case["portrait_registration"]
    sites = ("eyeLeft", "eyeRight")
    if not np.isclose(
        base["eyeLeft"]["translation_m"][0], base["eyeRight"]["translation_m"][0]
    ):
        raise ValueError("A shared sagittal calibration needs a common starting depth")
    # Use millimeters for depth and fractional scale for aperture. Both
    # sides share the measured sagittal displacement.
    start = np.array(
        [base[k]["aperture_scale"] for k in sites]
        + [1000 * base[sites[0]]["translation_m"][0]]
    )
    bounds = np.array([0.12, 0.12, 0.70])
    trials = []

    def trial(x):
        recipe = copy.deepcopy(case)
        for i, key in enumerate(sites):
            fit = recipe["portrait_registration"][key]
            fit["aperture_scale"] = float(x[i])
            fit["translation_m"][0] = float(x[2] / 1000)
        evaluate(recipe)
        residual = heights(root / "fit-probe") - observed
        trials.append(
            dict(
                parameters=x.tolist(),
                residual_px=residual.tolist(),
                registration=recipe["portrait_registration"],
            )
        )
        (root / "identity-fit.json").write_text(
            json.dumps({"observed_px": observed.tolist(), "trials": trials}, indent=2)
        )
        return residual

    x = start.copy()
    r = trial(x)
    if np.max(abs(r)) > 0.80:
        # Frontal margins depend on the ipsilateral aperture. Measure the
        # coupled left/profile response and the shared sagittal derivative.
        step = np.array([0.04, 0.04, 0.30])
        ds = (trial(x + step * [1, 1, 0]) - r) / step[0]
        dx = (trial(x + step * [0, 0, 1]) - r) / step[2]
        J = np.array([[ds[0], 0, dx[0]], [0, ds[1], dx[1]], [ds[2], 0, dx[2]]])
        for _ in range(5):
            update = np.linalg.lstsq(J, -r, rcond=0.001)[0]
            proposed = np.clip(x + update, start - bounds, start + bounds)
            displacement = proposed - x
            if np.linalg.norm(displacement) < 1e-5:
                break
            new = trial(proposed)
            if np.max(abs(new)) <= 0.80:
                break
            # Secant update from the actual native-DNA render, always baked
            # from the DCC export. Preserve the best point for the next step.
            J += np.outer(new - r - J @ displacement, displacement) / (
                displacement @ displacement
            )
            best = min(trials, key=lambda row: max(map(abs, row["residual_px"])))
            x, r = np.array(best["parameters"]), np.array(best["residual_px"])
    best = min(trials, key=lambda row: max(map(abs, row["residual_px"])))
    passed = max(map(abs, best["residual_px"])) <= 1.0
    report = dict(
        observed_px=observed.tolist(), trials=trials, selected=best, passed=passed
    )
    (root / "identity-fit.json").write_text(json.dumps(report, indent=2))
    return report
