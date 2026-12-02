"""Intrinsic heat flow on a triangle mesh (Crane, Weischedel & Wardetzky, 2013)."""

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve


def field(vertices, triangles, seeds):
    """Distance in mesh units; disconnected components without sources get infinity."""
    v = np.asarray(vertices, dtype=float)
    t = np.asarray(triangles)
    p = v[t]
    cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    double = np.linalg.norm(cross, axis=1)
    valid = double > 1e-14
    grad = np.zeros((len(t), 3, 3))
    grad[valid] = np.cross(
        cross[valid, None, :], (np.roll(p, -1, axis=1) - np.roll(p, -2, axis=1))[valid]
    ) / (-(double[valid, None, None] ** 2))
    area = double * 0.5
    mass = np.bincount(t.ravel(), weights=np.repeat(area / 3, 3), minlength=len(v))
    elem = np.einsum("fik,fjk,f->fij", grad, grad, area)
    i = np.broadcast_to(t[:, :, None], elem.shape)
    j = np.broadcast_to(t[:, None, :], elem.shape)
    K = coo_matrix(
        (elem.ravel(), (i.ravel(), j.ravel())), shape=(len(v), len(v))
    ).tocsr()
    _, component = connected_components(K, directed=False)
    seed = np.zeros(len(v), bool)
    seed[np.asarray(seeds, int)] = True
    active = (mass > 0) & np.isin(component, component[seed])
    step = np.mean(np.linalg.norm(p[valid, 1] - p[valid, 0], axis=1)) ** 2
    u = np.zeros(len(v))
    u[active] = spsolve(
        (diags(mass) + step * K)[active][:, active], (mass * seed)[active]
    )
    desc = -np.einsum("fi,fij->fj", u[t], grad)
    mag = np.linalg.norm(desc, axis=1)
    desc /= np.maximum(mag[:, None], 1e-30)
    rhs = np.bincount(
        t.ravel(),
        weights=(area[:, None] * np.einsum("fij,fj->fi", grad, desc)).ravel(),
        minlength=len(v),
    )
    free = active & ~seed
    phi = np.zeros(len(v))
    phi[free] = spsolve(K[free][:, free], rhs[free])
    phi[~active] = np.inf
    flow = np.einsum("fi,fij->fj", np.where(np.isfinite(phi[t]), phi[t], 0), grad)
    flow /= np.maximum(np.linalg.norm(flow, axis=1, keepdims=True), 1.0e-12)
    return phi, flow


def smooth(t):
    x = np.clip(t, 0, 1)
    return x * x * (3 - 2 * x)


def distribution(distance):
    """Normalized overlapping population probabilities, metres positive into hair."""
    baby = 1 - smooth((distance - 0.0004) / 0.006)
    terminal = smooth((distance - 0.005) / 0.009)
    return np.stack((baby, (1 - baby) * (1 - terminal), (1 - baby) * terminal), axis=-1)
