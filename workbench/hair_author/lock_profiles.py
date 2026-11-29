"""Measure cross-sections on original triangles and bind their centerlines to true scalp."""

import colorsys

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from ..strand_binding import rooted, unit
from .envelopes import directions
from .lock_graph import adjacency


def resample(points, stations):
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if distance[-1] < 1.0e-8:
        raise ValueError("Degenerate measured lock wire")
    at = np.linspace(0, distance[-1], stations)
    return np.column_stack([np.interp(at, distance, v) for v in points.T]), distance, at


def face_partition(mesh, xyz, tri, nodes):
    corner = mesh.vertex_nodes[tri]
    choices = nodes[corner]
    majority = np.where(
        choices[:, 0] == choices[:, 1],
        choices[:, 0],
        np.where(choices[:, 1] == choices[:, 2], choices[:, 1], choices[:, 0]),
    )
    no_vote = (
        (choices[:, 0] != choices[:, 1])
        & (choices[:, 0] != choices[:, 2])
        & (choices[:, 1] != choices[:, 2])
    )
    f = tri[no_vote]
    nearest = np.argmin(
        np.linalg.norm(xyz[f] - xyz[f].mean(1, keepdims=True), axis=2), axis=1
    )
    majority[no_vote] = choices[no_vote][np.arange(len(f)), nearest]
    return majority.astype("i4")


def contour(xyz, edges, level):
    """Intersect source triangle edges with an intrinsic level set; deduplicate shared edges."""
    samples = []
    for first, second in ((0, 1), (1, 2), (2, 0)):
        i, j = edges[:, first], edges[:, second]
        hit = (i < level) != (j < level)
        if not np.any(hit):
            continue
        ratio = (level - i[hit]) / (j[hit] - i[hit])
        samples.append(
            xyz[hit, first] + ratio[:, None] * (xyz[hit, second] - xyz[hit, first])
        )
    if not samples:
        return None
    p = np.concatenate(samples)
    # Source topology/UV seam duplication should not bias the cross-section.
    return np.unique(np.round(p, 7), axis=0)


def cross_sections(vertices, triangles, scalar, stations=20):
    xv = vertices[triangles]
    levels = scalar[triangles]
    lo, hi = np.quantile(levels, [0.005, 0.995])
    if hi - lo < 1e-7:
        raise ValueError("Collapsed geodesic section")
    samples = []
    for t in np.linspace(lo, hi, stations):
        cross = contour(xv, levels, t)
        if cross is None or len(cross) < 3:
            # Unconnected measured fragments may skip a level. Use the nearest real faces.
            take = np.argsort(np.abs(levels.mean(1) - t))[: min(8, len(levels))]
            cross = xv[take].reshape(-1, 3)
        samples.append(cross)
    center = np.array([np.median(p, axis=0) for p in samples])
    center = gaussian_filter1d(center, 1.05, axis=0, mode="nearest")
    return center, samples


def profile_axes(points, sections, origin, resolution):
    lateral, depth = directions(points, origin)
    widths, thickness, twist = [], [], []
    for p, c, l, d in zip(points, sections, lateral, depth):
        cross = np.column_stack(((c - p) @ l, (c - p) @ d))
        _, axes = np.linalg.eigh(np.cov(cross.T))
        extent = np.ptp(np.quantile(cross @ axes, [0.02, 0.98], axis=0), axis=0)
        widths.append(max(resolution * 0.025, extent[1]))
        thickness.append(max(resolution * 0.025, extent[0]))
        twist.append(np.arctan2(axes[1, 1], axes[0, 1]))
    return np.column_stack(
        (
            np.array(widths) * 1000,
            np.array(thickness) * 1000,
            np.unwrap(2 * np.array(twist)) / 2,
        )
    )


def measure_proximal_envelopes(locks, labels, vertices, tri, graph):
    """Cut the overlying measured patch where an assigned branch is hidden by an overlap.

    Beneath such an overlap the visible envelope is observable but the hidden
    branch's own width is not. Record the envelope and its ownership explicitly.
    """
    visible = graph.measure_vertices[tri].all(1)
    ids = np.flatnonzero(visible)
    centroids = vertices[tri[ids]].mean(1)
    locator = cKDTree(centroids)
    order = ids[np.argsort(labels[ids], kind="stable")]
    groups = np.split(
        order, np.cumsum(np.bincount(labels[ids], minlength=len(locks)))[:-1]
    )
    for lock in locks:
        p = np.asarray(lock["points_m"])
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        proximal = np.flatnonzero(arc * 1000 < lock["proximal_continuation_mm"])
        observed = np.full(len(p), lock["lock_id"], int)
        tangent = unit(np.gradient(p, axis=0))
        lateral, depth = directions(p, graph.origin)
        for at in proximal:
            nearest = locator.query(p[at])[1]
            source = labels[ids[nearest]]
            triangles = vertices[tri[groups[source]]]
            center = centroids[nearest]
            signed = (triangles - center) @ tangent[at]
            section = contour(triangles, signed, 0.0)
            if section is None or len(section) < 3:
                continue
            # A transverse plane can intersect a second turn of the same curl.
            # Flood only the local intersection chain closest to this station.
            local = cKDTree(section)
            pair = local.query_pairs(graph.cell * 0.9, output_type="ndarray")
            if len(pair):
                _, cc = connected_components(
                    adjacency(pair[:, 0], pair[:, 1], np.ones(len(pair)), len(section))
                )
                section = section[cc == cc[local.query(center)[1]]]
            if len(section) < 3:
                continue
            observed[at] = source
            plane = np.column_stack(
                ((section - center) @ lateral[at], (section - center) @ depth[at])
            )
            _, axes = np.linalg.eigh(np.cov(plane.T))
            extent = np.ptp(np.quantile(plane @ axes, [0.02, 0.98], axis=0), axis=0)
            lock["width_mm"][at] = round(
                float(max(graph.cell * 0.025, extent[1]) * 1000), 4
            )
            lock["thickness_mm"][at] = round(
                float(max(graph.cell * 0.025, extent[0]) * 1000), 4
            )
            lock["twist_rad"][at] = float(np.arctan2(axes[1, 1], axes[0, 1]))
        lock["twist_rad"] = (
            (np.unwrap(2 * np.array(lock["twist_rad"])) / 2).round(6).tolist()
        )
        lock["section_patch"] = observed.tolist()


def upstream_tree(graph, sources=None):
    a, b = graph.edges.T
    length = np.linalg.norm(graph.points[a] - graph.points[b], axis=1)
    return dijkstra(
        adjacency(a, b, length, len(graph.points)),
        indices=np.flatnonzero(graph.distance < 1.0e-10)
        if sources is None
        else sources,
        min_only=True,
        return_predecessors=True,
    )[1]


def measured_lock(
    lock_id,
    vertices,
    triangles,
    scalar,
    graph,
    parent,
    tree,
    scalp,
    scalp_route,
    floor,
    stations=20,
):
    center, sections = cross_sections(vertices, triangles, scalar, stations)
    profiles = profile_axes(center, sections, graph.origin, graph.cell)
    # Recover the proximal continuation on the real mesh where a lock disappears
    # under an overlapping lock. Neck/ear/forehead endpoints are not valid roots.
    i = tree.query(center[0])[1]
    upstream = [graph.points[i]]
    length = np.linalg.norm(np.diff(center, axis=0), axis=1).sum()
    # The measured fringe can descend past the ear. Find its shortest actual
    # on-volume continuation to a scalp-bearing region. Following the crown
    # geodesic back around a disconnected curl would add a spurious lap.
    while upstream[-1][2] < floor and scalp_route[i] >= 0:
        i = scalp_route[i]
        step = graph.points[i]
        length += np.linalg.norm(step - upstream[-1])
        upstream.append(step)
    while parent[i] >= 0 and length < 0.052:
        i = parent[i]
        step = graph.points[i]
        length += np.linalg.norm(step - upstream[-1])
        upstream.append(step)
    upstream = np.asarray(upstream[::-1])
    if len(upstream) > 2:
        upstream = gaussian_filter1d(upstream, 1.05, axis=0, mode="nearest")
    host, foot, bary = scalp.nearest(upstream[:1])
    bind = np.r_[bary[0, 1:], 0.0]
    foot = rooted(scalp.vertices, scalp.faces, host, bind[None, :])
    # Endpoint, skin and measured volume may be separated by centimeters. Join
    # continuously along the scalp-to-volume band before the measured stations.
    raw = np.vstack((foot, upstream, center))
    pts, s, knots = resample(raw, stations)
    pts[0] = foot[0]
    measured = np.column_stack(
        [np.interp(knots, s[-len(center) :], v) for v in profiles.T]
    )
    hue = (lock_id * 0.6180339887498949 + 0.07) % 1
    role = (
        "nape"
        if center[-1, 2] < np.quantile(graph.points[:, 2], 0.22)
        and center[-1, 0] < graph.origin[0]
        else "main"
    )
    return {
        "lock_id": int(lock_id),
        "role": role,
        "rgba": [*colorsys.hsv_to_rgb(hue, 0.68, 0.94), 1.0],
        "points_m": pts.tolist(),
        "width_mm": measured[:, 0].round(4).tolist(),
        "thickness_mm": measured[:, 1].round(4).tolist(),
        "twist_rad": measured[:, 2].round(6).tolist(),
        "_HOST": int(host[0]),
        "_BIND": bind.tolist(),
        "face_count": len(triangles),
        "profile_source": "2–98% ranges of original triangles cut at each intrinsic distance contour",
        "proximal_continuation_mm": round(float(s[-len(center)] * 1000), 3),
    }
