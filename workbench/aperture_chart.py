"""Untangle an exterior aperture in projection with minimum displacement and measured depth."""

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve


def unfold(points, quads, faces, *, pins=None, iterations=350):
    """Find a nearby orientation-preserving planar chart for each selected convex quad.

    The objective holds the chart near its fitted embedding, penalizes edge strain,
    and progressively enforces each oriented corner. Keeping all four corners
    positive makes the result independent of the renderer's chosen diagonal.
    """
    chosen = quads[np.unique(faces)]
    ids, local = np.unique(chosen, return_inverse=True)
    q = local.reshape(-1, 4)
    corners = np.concatenate([np.roll(q, -i, axis=1)[:, :3] for i in range(4)])
    a, b, c = corners.T
    edges = np.unique(
        np.sort(np.c_[q.ravel(), np.roll(q, -1, axis=1).ravel()], axis=1), axis=0
    )
    u, v = edges.T
    scale = np.median(np.linalg.norm(points[ids[u]] - points[ids[v]], axis=1))
    base = (points[ids][:, [0, 2]] - points[ids[0], [0, 2]]) / scale
    xyz = points[ids] / scale
    norm = np.linalg.norm(np.cross(xyz[b] - xyz[a], xyz[c] - xyz[a]), axis=1).clip(
        np.finfo("f4").eps
    )
    minimum = np.sqrt(np.finfo("f4").eps)
    multipliers = np.zeros(len(corners))
    n = len(ids)

    def scatter(i, values):
        return np.column_stack(
            [np.bincount(i, weights=t, minlength=n) for t in values.T]
        )

    def area(x):
        e, f = x[b] - x[a], x[c] - x[a]
        return (e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]) / norm

    def energy(flat):
        x = flat.reshape(-1, 2)
        disp = x - base
        de = disp[u] - disp[v]
        residual = minimum - area(x)
        weights = np.maximum(0, multipliers + penalty * residual)
        value = 0.5 * (np.sum(disp**2) + np.sum(de**2) + (weights @ weights) / penalty)
        deriv = -weights / norm
        ga = deriv[:, None] * (x[b] - x[c])[:, ::-1] * [1, -1]
        gb = deriv[:, None] * (x[c] - x[a])[:, ::-1] * [1, -1]
        grad = (
            disp
            + scatter(u, de)
            - scatter(v, de)
            + scatter(a, ga)
            + scatter(b, gb)
            - scatter(c, ga + gb)
        )
        grad[locked] = 0
        return value, grad.ravel()

    x = base.copy()
    locked = np.zeros(n, bool)
    if pins is not None:
        pin_ids, coordinates = pins
        bound = np.isin(pin_ids, ids)
        local_pins = np.searchsorted(ids, pin_ids[bound])
        locked[local_pins] = True
        x[local_pins] = (coordinates[bound] - points[ids[0], [0, 2]]) / scale
    for penalty in (1.0, 10.0, 100.0, 1000.0, 10000.0):
        result = minimize(
            energy,
            x.ravel(),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=iterations, ftol=1e-13, gtol=1e-8, maxcor=8),
        )
        x = result.x.reshape(-1, 2)
        residual = minimum - area(x)
        if (residual <= minimum * 0.5).all():
            break
        multipliers = np.maximum(0, multipliers + penalty * residual)
    # Project remaining violated half-spaces one triangle at a time.
    # The signed area is linear in each individual vertex with the others fixed.
    for _ in range(iterations * 4):
        bad = np.flatnonzero(area(x) < minimum / 2)
        if not len(bad):
            break
        for fi in bad:
            ix = corners[fi]
            if locked[ix].all():
                continue
            z = x[ix]
            gradients = (np.roll(z, -1, axis=0) - np.roll(z, -2, axis=0))[:, ::-1] * [
                1,
                -1,
            ]
            gradients[locked[ix]] = 0
            k = int(np.argmax(np.sum(gradients**2, axis=1)))
            den = gradients[k] @ gradients[k]
            signed = (z[1, 0] - z[0, 0]) * (z[2, 1] - z[0, 1]) - (z[1, 1] - z[0, 1]) * (
                z[2, 0] - z[0, 0]
            )
            if den > 0 and signed < minimum * norm[fi]:
                x[ix[k]] += ((minimum * norm[fi] - signed) / den) * gradients[k]
    delta = np.zeros_like(points, dtype=float)
    delta[ids[:, None], [0, 2]] = (x - base) * scale
    # Extend the boundary displacement into its adjacent lining using a harmonic
    # extension. The remainder of the head stays at its own original coordinates.
    all_edges = np.unique(
        np.sort(np.c_[quads.ravel(), np.roll(quads, -1, axis=1).ravel()], axis=1),
        axis=0,
    )
    i, j = np.vstack((all_edges, all_edges[:, ::-1])).T
    graph = coo_matrix(
        (
            1
            / np.maximum(
                np.linalg.norm(points[i] - points[j], axis=1), np.finfo(float).eps
            ),
            (i, j),
        ),
        shape=(len(points),) * 2,
    ).tocsr()
    from scipy.sparse.csgraph import dijkstra

    layers = dijkstra(graph, unweighted=True, indices=ids, min_only=True)
    # A Dirichlet boundary on the following ring preserves unaffected surfaces.
    free = layers == 1
    lap = diags(np.asarray(graph.sum(1)).ravel()) - graph
    delta[free] = spsolve(
        lap[free][:, free].tocsc(), -lap[free][:, ~free] @ delta[~free]
    )
    return points + delta, dict(
        negative_corners_before=int((area(base) <= 0).sum()),
        negative_corners_after=int((area(x) <= 0).sum()),
        max_chart_travel=float(np.max(np.linalg.norm(delta, axis=1))),
    )


def aperture_pins(rest, quads, landmarks, apertures, region, subdivision=1):
    from .cage_fit import aperture_rings, boundary_loops, rim_coordinates

    e = np.sort(np.c_[quads.ravel(), np.roll(quads, -1, axis=1).ravel()], axis=1)
    edges, counts = np.unique(e, axis=0, return_counts=True)
    all_ids = []
    all_xz = []
    for loop in boundary_loops(edges[counts == 1]):
        height = rest[loop, 2].mean()
        if height < -0.10 or (height > 0) != (region == "outer eyelids"):
            continue
        if height > 0:
            curves = apertures["L" if rest[loop, 0].mean() > 0 else "R"]
            depth = 2
        else:
            curves = [
                landmarks[path][:, [0, 2]]
                for path in ([60, 61, 62, 63, 64], [60, 67, 66, 65, 64])
            ]
            depth = 7
        rim = aperture_rings(loop, quads, depth * 2**subdivision)[-1]
        ids, xz = rim_coordinates(rim, rest, curves)
        all_ids.append(ids)
        all_xz.append(xz)
    return np.concatenate(all_ids), np.vstack(all_xz)


def line_apertures(points, rest, quads, subdivision=1):
    """Extend measured exterior crests posteriorly along their original material columns."""
    from .cage_fit import boundary_loops, aperture_rings

    e = np.sort(np.c_[quads.ravel(), np.roll(quads, -1, axis=1).ravel()], axis=1)
    edges, counts = np.unique(e, axis=0, return_counts=True)
    out = points.copy()
    for loop in boundary_loops(edges[counts == 1]):
        h = rest[loop, 2].mean()
        if h < -0.10:
            continue
        depth = (2 if h > 0 else 7) * 2**subdivision
        path = np.asarray(aperture_rings(loop, quads, depth)[::-1])
        crest = path[0]
        scale = np.ptp(points[crest, 0]) / np.ptp(rest[crest, 0])
        length = scale * np.linalg.norm(np.diff(rest[path], axis=0), axis=2).cumsum(0)
        for layer, distance in zip(path[1:], length, strict=True):
            out[layer] = out[crest]
            out[layer, 1] += distance
    return out


def harmonic_join(points, rest, quads, conflict, rings):
    """Recover a regular local embedding inside a contact's fixed material boundary."""
    e = np.unique(
        np.sort(np.c_[quads.ravel(), np.roll(quads, -1, axis=1).ravel()], axis=1),
        axis=0,
    )
    i, j = np.vstack((e, e[:, ::-1])).T
    w = 1 / np.maximum(np.linalg.norm(rest[i] - rest[j], axis=1), np.finfo(float).eps)
    graph = coo_matrix((w, (i, j)), shape=(len(points),) * 2).tocsr()
    from scipy.sparse.csgraph import dijkstra

    level = dijkstra(graph, unweighted=True, indices=np.unique(conflict), min_only=True)
    free = level <= rings
    lap = diags(graph.sum(1).A.ravel()) - graph
    x = points.copy()
    x[free] = spsolve(lap[free][:, free].tocsc(), -lap[free][:, ~free] @ points[~free])
    return x
