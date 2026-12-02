"""Triangulate photographed features in frozen cameras independently of any fitted head."""

from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from ..tripo_workflow import packs


def minimax(cameras, observations):
    matrices = np.array([cameras[k]["projection"] for k in observations])
    a = matrices[:, :, :3]
    y = np.array(list(observations.values())) - matrices[:, :, 3]
    p = np.linalg.lstsq(a.reshape(-1, 3), y.ravel(), rcond=None)[0]

    # A left-null-space witness gives a certified lower bound irrespective of
    # the numerical convergence of the optional minimax optimum.
    def errors(x):
        return np.einsum("vij,j->vi", a, x) - y

    e = errors(p)
    bound = (e**2).sum() / max(np.linalg.norm(e, axis=1).sum(), 1e-12)
    x = np.r_[p * 1000, np.linalg.norm(e, axis=1).max()]
    fit = minimize(
        lambda t: t[3],
        x,
        method="SLSQP",
        bounds=[(None, None)] * 3 + [(0, None)],
        constraints=[
            dict(
                type="ineq",
                fun=lambda t: t[3] - np.linalg.norm(errors(t[:3] / 1000), axis=1),
            )
        ],
        options=dict(ftol=1e-8, maxiter=150),
    )
    return dict(
        lower_bound_px=float(bound),
        best_max_px=float(np.linalg.norm(errors(fit.x[:3] / 1000), axis=1).max()),
        positions=observations,
        per_view_px=dict(
            zip(observations, np.linalg.norm(errors(fit.x[:3] / 1000), axis=1).tolist())
        ),
    )


def audit(root):
    root = Path(root)
    cams = packs.read(root / "studio-cameras.json")
    marks = packs.read(root / "landmark-observations.json")
    faces = ("front", "front-left", "front-right")
    result = {}
    for key, index in (
        ("screen-left commissure", 61),
        ("screen-right commissure", 291),
        ("center lower lip", 17),
        ("chin", 152),
        ("screen-left outer canthus", 33),
        ("screen-right outer canthus", 263),
        ("left iris", 468),
        ("right iris", 473),
        ("nasal base", 2),
    ):
        result[key] = minimax(cams, {v: marks[v]["ref"][index] for v in faces})
    packs.write(
        root / "photographic-consistency.json",
        dict(
            method="image observations alone, same frozen cameras",
            limits="conditional on traced landmarks and camera estimates; not a bound on different calibrations",
            features=result,
        ),
    )
    return result
