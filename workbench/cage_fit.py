"""Constrain a welded ICT neutral in the registered, immutable scan frame."""

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator, RBFInterpolator
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from .fitting.guide_fitting import triangle_sections, closest_on_segments
from .fitting.metric_fitting import surface_fem_metric, rigid_deform
from .fitting.ordered_fitting import _disk, _safe_fraction
from .tripo import digest
from .skin_transfer import (
    scanned_surface,
    cast,
    EmbreeScene,
    TriangleMesh,
    nearest_triangle,
)


def boundary_loops(edges):
    links = {}
    for a, b in edges:
        links.setdefault(a, []).append(b)
        links.setdefault(b, []).append(a)
    if any(len(n) != 2 for n in links.values()):
        raise ValueError("ICT aperture boundary branches")
    pending = set(links)
    while pending:
        loop = [min(pending)]
        while True:
            others = [p for p in links[loop[-1]] if len(loop) == 1 or p != loop[-2]]
            nxt = others[0]
            if nxt == loop[0]:
                break
            loop.append(nxt)
        pending.difference_update(loop)
        yield np.asarray(loop)


def rim_coordinates(loop, rest, contour):
    """Match the two arcs by material order, sharing exact measured canthi/corners."""
    loop = np.roll(loop, -np.argmin(rest[loop, 0]))
    split = np.argmax(rest[loop, 0])
    paths = (loop[: split + 1], np.r_[loop[0], loop[: split - 1 : -1]])
    upper, lower = sorted(paths, key=lambda path: rest[path, 2].mean(), reverse=True)
    result = {}
    for path, curve in zip((upper, lower), contour, strict=True):
        curve = np.asarray(curve)
        curve = curve[np.argsort(curve[:, 0])]
        param = np.r_[
            0.0, np.cumsum(np.linalg.norm(np.diff(rest[path], axis=0), axis=1))
        ]
        x = curve[0, 0] + (curve[-1, 0] - curve[0, 0]) * param / param[-1]
        z = PchipInterpolator(curve[:, 0], curve[:, 1])(x)
        result.update(zip(path, np.column_stack((x, z)), strict=True))
    return np.asarray(list(result)), np.asarray(list(result.values()))


def aperture_rings(loop, quads, count):
    """Follow the material columns from posterior seam to exterior lip/lid."""
    owners = {}
    for j, q in enumerate(quads):
        for k in range(4):
            edge = tuple(sorted((q[k], q[(k + 1) % 4])))
            owners.setdefault(edge, []).append(j)
    rings = [np.asarray(loop)]
    visited = set()
    for _ in range(count):
        current = rings[-1]
        outer = np.full(len(current), -1)
        for k, (a, b) in enumerate(zip(current, np.roll(current, -1))):
            available = set(owners[tuple(sorted((a, b)))]) - visited
            if len(available) != 1:
                raise ValueError("Aperture strip does not have a unique adjacent quad")
            fi = available.pop()
            q = quads[fi]
            i = np.flatnonzero(q == a)[0]
            order = 1 if q[(i + 1) % 4] == b else -1
            outer[k] = q[(i - order) % 4]
            visited.add(fi)
        if len(np.unique(outer)) != len(outer):
            raise ValueError("Aperture strip branches before the visible crest")
        rings.append(outer)
    return rings


def aperture_constraints(loop, quads, rest, curves, scene, master, depth):
    layers = aperture_rings(loop, quads, depth)
    ids, xz = rim_coordinates(layers[-1], rest, curves)
    table = dict(zip(ids, xz, strict=True))
    coords = np.array([table[i] for i in layers[-1]])
    hit, parents = front_hits(scene, coords, master[:, 1].min() - 0.02)
    if np.any(parents < 0):
        raise ValueError("Measured aperture misses the master")
    # The posterior wet rim sits just behind the visible crest. Extrude the
    # actual material columns inward. Projecting every strip to photographed
    # skin folds the lining out over the eyeball or lips.
    width = np.ptp(coords[:, 0])
    center = coords.mean(0)
    result = {}
    for j, ring in enumerate(reversed(layers)):
        t = j / depth
        target = hit.copy()
        target[:, 1] += t * width * (0.073 if depth == 2 else 0.13)
        target[:, 0] += t * (center[0] - coords[:, 0]) * 0.012
        # Leave the inner lining behind the exterior so only the rolled edge
        # is visible from the front.
        target[:, 2] += t * (coords[:, 1] - center[1]) * 0.055
        result.update(zip(ring, target, strict=True))
    return result


def front_hits(scene, xz, start):
    rays = np.zeros((len(xz), 3), dtype="f4")
    rays[:, [0, 2]] = xz
    rays[:, 1] = start
    directions = np.zeros_like(rays)
    directions[:, 1] = 1.0
    ids, _, depth = cast(scene, rays, directions)
    return rays + directions * depth[:, None], ids


def section_locks(vertices, triangles, landmarks, seed, rest):
    z = vertices[triangles, 2]
    low, high = z.min(1), z.max(1)
    eligible = rest[:, 2] > -0.080
    nearest = cKDTree(seed[eligible])
    index = np.flatnonzero(eligible)
    locked = {}
    for station in np.unique(
        landmarks[[8, 19, 24, 27, 29, 30, 31, 35, 39, 42, 48, 54], 2]
    ):
        faces = np.flatnonzero((low <= station) & (high >= station))
        local, ids = np.unique(triangles[faces], return_inverse=True)
        section = triangle_sections(
            vertices[local], ids.reshape(-1, 3), station, axis=2
        )
        segments = section["segments"]
        if not len(segments):
            raise ValueError("Landmark plane misses master cage")
        # Choose ICT material stations already near this plane, never pull a
        # remote ear/lip vertex across a gap in the section.
        _, owner = nearest.query(segments.mean(1))
        for i in np.unique(index[owner]):
            if abs(seed[i, 2] - station) > 0.00020:
                continue
            target, seg = closest_on_segments(seed[i], segments)
            if np.linalg.norm(target - seed[i]) < 0.004:
                locked[int(i)] = (target, int(faces[section["triangles"][seg]]))
    return locked


def nasal_chart(rest, quads, seed, scene, source, canonical_lm, lm):
    """Flatten the connected nasal material disk before lifting it onto the scan.

    A frontal photograph of the donor is not a chart: the donor nostrils
    occlude their sidewalls. Giving overlapping layers that same photograph's
    coordinates folds the skin at both alae.
    """
    from .fitting.source_coverage import _edges

    with np.load(Path(__file__).parent / "ict/light.npz") as template:
        base = template["basis"]
        corners = template["corners"][: len(quads) * 4]
        if not np.array_equal(base[corners], rest[quads].reshape(-1, 3)):
            raise ValueError("Chart corner identity differs from the ICT neutral")
        corner_uv = template["uv"][template["texcoords"][: len(corners)]].reshape(
            -1, 4, 2
        )
    chart = corner_uv.mean(1)
    half_width = 0.11 - 0.057 * smooth_ramp((chart[:, 1] - 0.64) / 0.055)
    selected = (
        (abs(chart[:, 0] - 0.5) < half_width)
        & (chart[:, 1] > 0.52)
        & (chart[:, 1] < 0.73)
    )
    faces = quads[selected]
    tris = np.vstack((faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]))
    ids, local = np.unique(tris, return_inverse=True)
    local = local.reshape(-1, 3)
    vertices = rest[ids]
    material = np.zeros((len(rest), 2))
    material[quads.ravel()] = corner_uv.reshape(-1, 2)
    chart_uv = material[ids]
    ring = _disk(local, chart_uv, "ICT nose UV chart")
    _, _, owners = _edges(local)
    _, correspondence = cKDTree(rest).query(canonical_lm)
    samples = np.r_[27:36, 39, 42, 51]
    xy = material[correspondence[samples]]
    affine = np.linalg.lstsq(
        np.column_stack((xy, np.ones(len(xy)))), lm[samples][:, [0, 2]], rcond=None
    )[0]
    uv = np.column_stack((chart_uv, np.ones(len(chart_uv)))) @ affine
    e = np.array(sorted(owners))
    src, dst = np.vstack((e, e[:, ::-1])).T
    weight = 1 / np.linalg.norm(chart_uv[src] - chart_uv[dst], axis=1)
    adj = coo_matrix((weight, (src, dst)), shape=(len(ids), len(ids))).tocsr()
    lap = diags(np.asarray(adj.sum(1)).ravel()) - adj
    free = np.setdiff1d(np.arange(len(ids)), ring)

    def areas(chart):
        xy = chart[local]
        a, b = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
        return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]

    base_area = areas(uv)
    if np.min(base_area) <= 1e-15:
        raise ValueError("Nonpositive nose chart, measured outer boundary needs repair")
    # Recover landmark placement without leaving the feasible component of
    # the chart. The outer ring remains pinned to the surrounding face.
    _, pins = cKDTree(vertices).query(canonical_lm[27:36])
    pins, where = np.unique(pins, return_index=True)
    fixed = np.union1d(ring, pins)
    delta = np.zeros_like(uv)
    delta[pins] = lm[27:36][where][:, [0, 2]] - uv[pins]
    inner = np.setdiff1d(free, pins)
    delta[inner] = spsolve(lap[inner][:, inner], -lap[inner][:, fixed] @ delta[fixed])
    full = areas(uv + delta)
    half = areas(uv + 0.5 * delta)
    quadratic = 2 * (full + base_area - 2 * half)
    fraction = _safe_fraction(quadratic, full - base_area - quadratic, 0.98 * base_area)
    uv += fraction * delta
    lifted, parents = front_hits(scene, uv, source[:, 1].min() - 0.02)
    if np.any(parents < 0):
        raise ValueError("Cage does not support the nasal disk")
    return ids, lifted, len(faces), fraction, float(areas(uv).min())


def smooth_ramp(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def chart_targets(rest, tri, p, scene, src, source_faces, canonical_lm, lm, ear_charts):
    """Lift continuous frontal and lateral material charts onto their matching
    master charts. Preserve self-occluded depth inside nostrils and ear folds.
    """
    canonical = EmbreeScene()
    _geometry = TriangleMesh(canonical, rest.astype("f4"), tri.astype("i4"))
    # Distinct front crests and outer lip borders determine an image-space
    # warp. Do not index an inner lid/bag vertex to a painted source eyeball.
    chosen = np.r_[17:60]
    xy = canonical_lm[chosen][:, [0, 2]]
    scale = np.linalg.norm(lm[45] - lm[36]) / np.linalg.norm(
        canonical_lm[45] - canonical_lm[36]
    )
    warp = RBFInterpolator(
        xy, lm[chosen][:, [0, 2]], kernel="thin_plate_spline", smoothing=2e-5
    )
    face_weight = (
        smooth_ramp((-0.067 - rest[:, 1]) / 0.018)
        * smooth_ramp((0.045 - abs(rest[:, 0])) / 0.018)
        * smooth_ramp((rest[:, 2] + 0.027) / 0.016)
        * smooth_ramp((0.052 - rest[:, 2]) / 0.016)
    )
    ids = np.flatnonzero(face_weight > 0)
    refs, ok = front_hits(canonical, rest[ids][:, [0, 2]], rest[:, 1].min() - 0.02)
    target, found = front_hits(
        scene, warp(rest[ids][:, [0, 2]]), src[:, 1].min() - 0.02
    )
    good = (ok >= 0) & (found >= 0)
    target[:, 1] += scale * np.maximum(0.0, rest[ids, 1] - refs[:, 1])
    p[ids[good]] += face_weight[ids[good], None] * (target[good] - p[ids[good]])
    locks = []
    for side, label in ((-1, "R"), (1, "L")):
        if label in ear_charts:
            from .ear_chart import transfer

            ids, target, boundary, _ = transfer(
                rest, tri, src, source_faces, side, ear_charts[label], boundary_loops
            )
            # Blend the external scalp ring while locking the complete cartilage.
            distance = cKDTree(rest[ids[boundary]]).query(rest[ids])[0]
            weight = smooth_ramp(distance / 0.007)
            p[ids] += weight[:, None] * (target - p[ids])
            locks.extend(ids[weight == 1])
    return p, np.asarray(locks, dtype=int)


def refine_surface(
    rest, tri, p, master, source_faces, hard, protected, landmarks, scale
):
    """Alternate intrinsic ARAP and bidirectional local correspondences.

    The reverse term draws the helix out to uncovered portions of the cage.
    A nearest-point-only projection can collapse an ear onto the temple.
    """
    tree = cKDTree(master[source_faces].mean(1))
    eligible = master[(master[:, 2] > landmarks[8, 2])][::5]
    hold = np.zeros(len(rest), dtype=bool)
    hold[list(hard)] = True
    active = rest[:, 2] > -0.079
    for weight in (0.09, 0.20, 0.45, 0.90, 2.0):
        ids, bc = nearest_triangle(p, master, source_faces, tree)
        closest = np.einsum("ij,ijk->ik", bc, master[source_faces[ids]])
        wanted = p.copy()
        wanted[active] = closest[active]
        # Reconstruct the pull from dense unmatched master samples in both
        # lateral ear regions, constrained to the local head neighbourhood.
        reverse = cKDTree(p)
        dist, index = reverse.query(eligible, workers=2)
        good = (
            (abs(rest[index, 0]) > 0.065)
            & (rest[index, 1] > -0.036)
            & (rest[index, 2] > -0.045)
            & (rest[index, 2] < 0.058)
            & (dist < 0.020 * scale)
        )
        counts = np.bincount(index[good], minlength=len(p))
        delta = np.column_stack(
            [
                np.bincount(
                    index[good],
                    weights=(eligible[good] - p[index[good]])[:, j],
                    minlength=len(p),
                )
                for j in range(3)
            ]
        )
        wanted += 0.9 * delta / counts.clip(1)[:, None]
        wanted[protected] = p[protected]
        w = np.full(len(p), weight)
        w[~active] = 2.0
        p = rigid_deform(
            rest * scale,
            p,
            tri,
            hold,
            units="registered units",
            frame="ICT to master",
            relative_area_tolerance=1e-11,
            iterations=8,
            tolerance=1e-8,
            targets=wanted,
            target_weights=w,
        )["deformed"]
    return p


def fit(folder):
    folder = Path(folder)
    config = json.loads((folder / "master.json").read_text())
    guide = config["guide"]
    if digest(guide["path"]) != config["sha256"]:
        raise ValueError("Master cage SHA-256 differs from the accepted source")
    src, _, faces, _, images = scanned_surface(guide)
    if any(im.shape[:2] != (4096, 4096) for im in images[:2]):
        raise ValueError("Master color/normal dimensions changed")
    del images
    scene = EmbreeScene()
    _master = TriangleMesh(scene, src, faces)
    arrays = np.load(folder / "seed.npz")
    rest, start, q = arrays["rest"], arrays["start"], arrays["quads"]
    target = arrays["closest"].copy()
    lm = arrays["landmarks"]
    tri = np.vstack((q[:, [0, 1, 2]], q[:, [0, 2, 3]]))
    fem = surface_fem_metric(
        rest,
        tri,
        units="ICT metres",
        frame="canonical ICT",
        relative_area_tolerance=1e-11,
    )
    K = coo_matrix(
        (fem["stiffness_values"], (fem["stiffness_rows"], fem["stiffness_columns"])),
        shape=(len(rest), len(rest)),
    ).tocsr()
    p, ear_ids = chart_targets(
        rest,
        tri,
        target.copy(),
        scene,
        src,
        faces,
        arrays["landmark_rest"],
        lm,
        config.get("ear_charts", {}),
    )
    ids, lifted, chart_size, fraction, min_area = nasal_chart(
        rest, q, p, scene, src, arrays["landmark_rest"], lm
    )
    p[ids] = lifted
    target = p.copy()
    locks = section_locks(src, faces, lm, p, rest)
    hard = {}
    for loop in boundary_loops(fem["boundary_edges"]):
        if rest[loop, 2].mean() < -0.10:
            hard.update(zip(loop, start[loop], strict=True))
            continue
        if rest[loop, 2].mean() > 0:
            i = 36 if rest[loop, 0].mean() < 0 else 42
            curves = config.get("apertures", {}).get("R" if i == 36 else "L")
            if curves is None:
                curves = [
                    lm[np.array(j) + i][:, [0, 2]] for j in ([0, 1, 2, 3], [0, 5, 4, 3])
                ]
        else:
            curves = [
                lm[j][:, [0, 2]].copy()
                for j in ([60, 61, 62, 63, 64], [60, 67, 66, 65, 64])
            ]
        depth = 2 if rest[loop, 2].mean() > 0 else 7
        hard.update(aperture_constraints(loop, q, rest, curves, scene, src, depth))
    hard.update({i: v for i, (v, _) in locks.items() if i not in hard})
    hard.update(zip(ids, lifted, strict=True))
    hard.update(zip(ear_ids, p[ear_ids], strict=True))
    held = np.array(sorted(hard))
    fixed = np.array([hard[i] for i in held]) - p[held]
    # Penalize spatial changes in displacement in the true intrinsic surface
    # metric. Dirichlet elimination preserves material anchors exactly.
    w = fem["lumped_mass"] / np.median(fem["lumped_mass"])
    A = K * 0.12 + diags(w)
    free = np.setdiff1d(np.arange(len(p)), held)
    move = np.zeros_like(p)
    move[held] = fixed
    move[free] = spsolve(
        A[free][:, free], (w[:, None] * (target - p))[free] - A[free][:, held] @ fixed
    )
    p += move
    reference_scale = np.linalg.norm(lm[45] - lm[36]) / np.linalg.norm(
        arrays["landmark_rest"][45] - arrays["landmark_rest"][36]
    )
    # Preserve the ordered bridge disk through each global solve.
    p = refine_surface(rest, tri, p, src, faces, hard, ids, lm, reference_scale)
    np.save(folder / "fitted.npy", p)
    np.savez(
        folder / "section-locks.npz",
        vertices=list(locks),
        source_triangles=[j for _, j in locks.values()],
        targets=[v for v, _ in locks.values()],
    )
    receipt = dict(
        master_sha256=config["sha256"],
        master_triangles=len(faces),
        section_anchors=len(locks),
        ear_profile_locks=len(ear_ids),
        nasal_disk_quads=chart_size,
        nasal_step_fraction=fraction,
        minimum_projected_double_area=min_area,
        aperture_and_collar_vertices=len(fem["boundary_vertices"]),
    )
    (folder / "constraints.json").write_text(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    import sys

    fit(sys.argv[1])
