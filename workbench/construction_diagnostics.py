"""Native surface and mechanism measurements from legacy-v1."""
import numpy as np

def validate(arrays):
    co, tri = arrays['co'], arrays['tri']
    if co.ndim != 2 or co.shape[1] != 3 or not np.isfinite(co).all():
        raise ValueError('Coordinates must be finite XYZ rows')
    if tri.ndim != 2 or tri.shape[1] != 3 or tri.dtype.kind not in 'iu':
        raise ValueError('Topology must be integer triangle rows')
    if tri.size and (tri.min() < 0 or tri.max() >= len(co)):
        raise ValueError('Triangle index outside this geometry')

def _points(value):
    points = np.asarray(value, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not 0 < len(points) <= 100000 or not np.isfinite(points).all():
        raise ValueError('Expected 1..100000 finite XYZ samples in one declared frame')
    return points

def triangle_stretches(reference, deformed, triangles):
    """Principal stretches of each triangle's map from reference to deformed, in the triangles' own planes.

    Returns (largest, smallest, normal_dot): singular values of the 2x2 map between orthonormal
    frames of the corresponding triangles, and the cosine between their unit normals. A collapsed
    deformed triangle gives smallest 0; a degenerate reference triangle refuses.
    """
    before, after = _points(reference), _points(deformed)
    tri = np.asarray(triangles)
    validate(dict(co=before, tri=tri))
    if before.shape != after.shape or not 0 < len(tri) <= 100000:
        raise ValueError('Matching points and 1..100000 triangles are required')
    tri = tri.astype(np.int64)

    def frames(points):
        p = points[tri]; a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        normal = np.cross(a, b); length = np.linalg.norm(normal, axis=1)
        return a, b, normal, length

    a0, b0, n0, l0 = frames(before)
    if not np.isfinite(l0).all() or np.any(l0 <= 1e-300) or np.any(l0 <= 1e-12 * np.maximum(np.sum(a0*a0, 1), np.sum(b0*b0, 1))):
        raise ValueError('Degenerate reference triangles do not define a material metric')
    u = a0 / np.linalg.norm(a0, axis=1, keepdims=True); v = np.cross(n0 / l0[:, None], u)
    reference_2d = np.stack([np.c_[np.sum(a0*u, 1), np.zeros(len(tri))], np.c_[np.sum(b0*u, 1), np.sum(b0*v, 1)]], axis=2)
    a1, b1, n1, l1 = frames(after)
    au = np.linalg.norm(a1, axis=1); safe = np.where(au > 0, au, 1.)
    u1 = a1 / safe[:, None]
    v1 = np.where((l1 > 0)[:, None], np.cross(np.where((l1 > 0)[:, None], n1 / np.where(l1 > 0, l1, 1.)[:, None], 0.), u1), 0.)
    deformed_2d = np.stack([np.c_[np.sum(a1*u1, 1), np.sum(a1*v1, 1)], np.c_[np.sum(b1*u1, 1), np.sum(b1*v1, 1)]], axis=2)
    mapping = deformed_2d @ np.linalg.inv(reference_2d)
    singular = np.linalg.svd(mapping, compute_uv=False)
    cosine = np.where(l1 > 0, np.sum(n0 * n1, 1) / (l0 * np.where(l1 > 0, l1, 1.)), 0.)
    return singular[:, 0], singular[:, 1], cosine

def local_reversals(reference, deformed, triangles):
    """Triangles whose deformed normal opposes their neighbourhood's best-fit rotation of the reference normal.

    Each vertex gets the proper rotation that best maps its reference 1-ring edge vectors onto
    the deformed ones (the local step of as-rigid-as-possible fitting); a triangle uses the
    rotation fitted to its three vertices' rings together. Material that turns coherently, a
    closing lid margin rolling past 90 degrees or a patch turned over rigidly, is not flagged:
    only triangles flipped relative to their own surroundings are (pleats, tucks, a vertex
    pushed through its neighbours). A wide flap folded back over a crease is flagged along the
    crease, not in its interior, because a mirror image of a flat patch is a half turn; measure
    the crease lines themselves with `compare_bends`.
    """
    before, after = _points(reference), _points(deformed)
    tri = np.asarray(triangles).astype(np.int64)
    edges = np.unique(np.sort(np.r_[tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], axis=1), axis=0)
    covariance = np.zeros((len(before), 3, 3))
    for a, b in ((0, 1), (1, 0)):
        i, j = edges[:, a], edges[:, b]
        np.add.at(covariance, i, np.einsum('ki,kj->kij', after[j] - after[i], before[j] - before[i]))
    joint = covariance[tri[:, 0]] + covariance[tri[:, 1]] + covariance[tri[:, 2]]
    u, _, vt = np.linalg.svd(joint)
    fix = np.ones((len(tri), 3)); fix[:, 2] = np.where(np.linalg.det(u @ vt) < 0, -1., 1.)
    rotation = u @ (fix[:, :, None] * vt)
    n0 = np.cross(before[tri[:, 1]] - before[tri[:, 0]], before[tri[:, 2]] - before[tri[:, 0]])
    n1 = np.cross(after[tri[:, 1]] - after[tri[:, 0]], after[tri[:, 2]] - after[tri[:, 0]])
    return np.einsum('ki,ki->k', np.einsum('kij,kj->ki', rotation, n0), n1) < 0

def _polyline_gap(points, line):
    a, b = line[:-1], line[1:]; ab = b - a; length2 = np.maximum((ab * ab).sum(1), 1e-300)
    t = np.clip(np.einsum('msk,sk->ms', points[:, None, :] - a[None], ab) / length2[None], 0, 1)
    return np.linalg.norm(points[:, None, :] - (a[None] + t[..., None] * ab[None]), axis=-1).min(axis=1)

def closing_edges(reference, poses, moving, facing, *, pivot=None, axis=None, parts=3, against='rest'):
    """How an edge closes onto a facing edge through a motion, before judging its shading.

    `reference` is the open pose (N, 3); `poses` the motion at increasing phases (P, N, 3), the last one closed;
    `moving` and `facing` index the two edges (for a blink the upper and lower lid margins), each ordered along the
    edge. The questions are the ones a viewer asks of a blink: does the facing side stay where it rests, does the whole
    edge close at one rate, and does it turn like a lid or morph between keys?

    `against` picks the line the moving edge closes onto: 'rest', the facing edge where it rests, or 'pose', the facing
    edge where it is at the same pose. They agree while the facing edge stays still. Use 'pose' when the design moves the
    facing edge (a lower lid whose middle rises to meet the upper): measured against the rest line, a lid closing at one
    rate onto a risen edge reads as a spread. The facing edge's own travel is reported either way.

    Per pose:
    - `facing_travel_max` and `facing_travel_share`: the largest displacement of a facing-edge point from the reference,
      absolute and as a share of the rest opening (median gap from the moving edge to the facing edge at rest).
    - `closure`: each moving-edge point's closed share of its gap to the facing line, 1 - gap / rest gap, as min /
      median / max, the spread between its 10th and 90th percentiles, and the median of each of `parts` stretches along
      the edge. One rate gives equal shares; a corner that closes first (a zipper) shows a high share at one end and a
      wide spread.
    - With `pivot` and `axis` (the hinge the lid should turn on): `turn_share`, each moving point's turn about the axis
      as a share of its turn at the last pose, and `roll_deviation`, how far the moving edge lies from where one roll
      at the median share would put it (`motion_paths.path_positions`). Material that moves on separate paths and
      timings, or is pushed by stacked corrections, deviates; a lid that turns as one piece does not.
    At the last pose `seam_to_facing` gives the moving edge's distance to the facing line (0 where the closed seam lies
    on it); with `against='rest'` it is also reported under its earlier name, `seam_to_facing_rest`.
    """
    rest = _points(reference)
    seq = np.asarray(poses, dtype=np.float64)
    if seq.ndim != 3 or seq.shape[1:] != rest.shape or not len(seq) or not np.isfinite(seq).all():
        raise ValueError('Poses must be finite positions of every reference point, at least one pose')
    mv, fc = (np.asarray(x) for x in (moving, facing))
    for name, idx in (('moving', mv), ('facing', fc)):
        if (idx.ndim != 1 or idx.dtype.kind not in 'iu' or len(idx) < 2 or idx.min() < 0 or idx.max() >= len(rest)
                or len(np.unique(idx)) != len(idx)):
            raise ValueError(f'The {name} edge needs at least two distinct ordered point indices')
    if type(parts) is not int or not 1 <= parts <= len(mv):
        raise ValueError('Parts must be an integer from 1 to the number of moving-edge points')
    if (pivot is None) != (axis is None):
        raise ValueError('Give both a pivot and an axis, or neither')
    if against not in ('rest', 'pose'):
        raise ValueError("against must be 'rest' or 'pose'")
    line = rest[fc]
    gap0 = _polyline_gap(rest[mv], line)
    opening = float(np.median(gap0))
    if opening <= 1e-12:
        raise ValueError('The edges touch at rest; there is no opening to close')
    open_ok = gap0 > 1e-9 * max(opening, 1.)
    stretches = np.array_split(np.arange(len(mv)), parts)
    hinge = None
    if pivot is not None:
        from .fitting.motion_paths import hinge_change, path_positions
        total = hinge_change(rest[mv], seq[-1][mv], pivot, axis)['turn']
        turning = np.abs(total) > 1e-6
        hinge = (total, turning, path_positions, hinge_change)

    def stats(values):
        v = values[np.isfinite(values)]
        if not len(v):
            return None
        return {'min': float(v.min()), 'median': float(np.median(v)), 'max': float(v.max()),
                'spread_p10_p90': float(np.quantile(v, .9) - np.quantile(v, .1)),
                'parts_median': [float(np.median(values[p][np.isfinite(values[p])])) if np.isfinite(values[p]).any()
                                 else None for p in stretches]}
    rows = []
    for g, pose in enumerate(seq):
        travel = np.linalg.norm(pose[fc] - rest[fc], axis=1)
        gap = _polyline_gap(pose[mv], line if against == 'rest' else pose[fc])
        closure = np.where(open_ok, 1 - gap / np.where(open_ok, gap0, 1), np.nan)
        row = {'pose': g, 'facing_travel_max': float(travel.max()), 'facing_travel_share': float(travel.max() / opening),
               'closure': stats(closure)}
        if hinge is not None:
            total, turning, path_positions, hinge_change = hinge
            turn = hinge_change(rest[mv], pose[mv], pivot, axis)['turn']
            share = np.where(turning, turn / np.where(turning, total, 1), np.nan)
            row['turn_share'] = stats(share)
            m = float(np.clip(np.nanmedian(share), 0, 1)) if np.isfinite(share).any() else 0.
            rolled = path_positions(rest[mv], seq[-1][mv], np.full(len(mv), m), pivot=pivot, axis=axis)['positions']
            dev = np.linalg.norm(pose[mv] - rolled, axis=1)
            row['roll_deviation'] = {'median_share_used': m, 'max': float(dev.max()), 'median': float(np.median(dev)),
                                     'share_of_opening_max': float(dev.max() / opening)}
        rows.append(row)
    seam = {'max': float(gap.max()), 'median': float(np.median(gap)), 'share_of_opening_max': float(gap.max() / opening)}
    rows[-1]['seam_to_facing'] = seam
    inner = rows[:-1] if len(rows) > 1 else rows
    summary = {'rest_opening_median': opening, 'against': against,
               'facing_travel_share_max': max(r['facing_travel_share'] for r in rows),
               'closure_spread_max': max((r['closure']['spread_p10_p90'] for r in inner if r['closure']), default=None),
               'seam_to_facing_share_max': seam['share_of_opening_max']}
    if against == 'rest':
        rows[-1]['seam_to_facing_rest'] = dict(seam)
        summary['seam_to_facing_rest_share_max'] = seam['share_of_opening_max']
    if hinge is not None:
        summary['roll_deviation_share_max'] = max(r['roll_deviation']['share_of_opening_max'] for r in rows)
    return {'poses': rows, 'summary': summary, 'revision': _revision(rest, seq, mv, fc),
            'objective': "Facing-edge travel, the moving edge's closed share of its gap to the facing line (rest or "
                         'pose), and optionally its turn about a hinge and distance from one roll, per pose',
            'limits': 'Edge measures only: the lid body between the edges, its shading and the corners need section_turns, '
                      'compare_bends and matched renders. Gaps are to the polyline through the ordered facing points. A '
                      'deliberate difference in rate or a moving facing side is a design choice these numbers cannot '
                      'make.'}

def line_depth(points, corner_a, corner_b, *, up=None, across=None):
    """How deep a line sags below the straight line between its two corners, in a view plane.

    `points` are the line's points, 3D or 2D (a line traced from a drawing), and `corner_a`, `corner_b` the two corners
    (for an eye, where the lids meet). Heights are measured along `up` and positions along `across` (defaults: z and x
    for 3D, (0, 1) and (1, 0) for 2D; for image pixels, whose rows run down, pass up=(0, -1)). Returns the largest sag
    below the corner line, the corner distance in the view plane, their ratio (`depth_share`, the scale-free depth used
    to compare a model with a drawing or an avatar) and each point's sag (0 above the line).
    """
    P = np.asarray(points, float); a, b = np.asarray(corner_a, float), np.asarray(corner_b, float)
    d = P.shape[1] if P.ndim == 2 else 0
    if d not in (2, 3) or not len(P) or a.shape != (d,) or b.shape != (d,) or not np.isfinite(P).all() \
            or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Points and both corners need matching finite 2D or 3D coordinates')
    u = np.asarray(up if up is not None else ((0., 0., 1.) if d == 3 else (0., 1.)), float)
    x = np.asarray(across if across is not None else ((1., 0., 0.) if d == 3 else (1., 0.)), float)
    if u.shape != (d,) or x.shape != (d,) or np.linalg.norm(u) < 1e-12 or np.linalg.norm(x) < 1e-12:
        raise ValueError('Up and across need nonzero vectors of the same dimension as the points')
    u, x = u / np.linalg.norm(u), x / np.linalg.norm(x)
    (xa, ha), (xb, hb) = (a @ x, a @ u), (b @ x, b @ u)
    if abs(xb - xa) < 1e-12:
        raise ValueError('The corners coincide across the view')
    line = ha + (P @ x - xa) * (hb - ha) / (xb - xa)
    sag = np.clip(line - P @ u, 0, None)
    width = float(np.hypot(xb - xa, hb - ha))
    return {'depth': float(sag.max()), 'width': width, 'depth_share': float(sag.max() / width), 'sag': sag,
            'deepest': int(sag.argmax()),
            'limits': 'A projected measure in the chosen view plane; it does not follow the line in depth.'}

import hashlib
def _revision(*arrays):
    h = hashlib.sha256()
    for array in arrays:
        h.update(str(array.shape).encode('ascii'))
        h.update(str(array.dtype).encode('ascii'))
        h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()

def front_fold_rays(vertices, triangles, pitch, *, witnesses=False):
    """Count frontal samples crossing two distinct outward-facing sheets of a material patch."""
    from .skin_transfer import EmbreeScene, TriangleMesh, cast
    p = np.asarray(vertices, dtype="f4")
    tri = np.asarray(triangles, dtype="i4")
    if not len(tri) or not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("Need an exterior patch and a positive sample pitch")
    corners = p[tri]
    front = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])[:, 1] < 0
    if not front.any():
        raise ValueError("Patch has no frontal surface")
    tri = tri[front]
    patch = p[tri.ravel()]
    lo, hi = patch.min(0), patch.max(0)
    x, z = np.meshgrid(np.arange(lo[0] + pitch/2, hi[0], pitch), np.arange(lo[2] + pitch/2, hi[2], pitch))
    if not x.size:
        raise ValueError("Sample pitch exceeds patch dimensions")
    origin = np.c_[x.ravel(), np.full(x.size, lo[1] - pitch), z.ravel()].astype("f4")
    direction = np.broadcast_to([0, 1, 0], origin.shape)
    scene = EmbreeScene()
    mesh = TriangleMesh(scene, p, np.ascontiguousarray(tri))
    face, _, depth = cast(scene, origin, direction)
    take = face >= 0
    second = origin[take].copy()
    second[:, 1] += depth[take]
    epsilon = np.finfo("f4").eps * max(np.max(abs(patch[:, 1])), float(np.ptp(patch[:, 1])), pitch) * 32
    second[:, 1] += epsilon
    next_face, _, extra = cast(scene, second, direction[take])
    multiple = (next_face >= 0) & (next_face != face[take])
    pairs = np.column_stack((face[take][multiple], next_face[multiple]))
    return dict(**({"triangle_pairs": np.flatnonzero(front)[pairs]} if witnesses else {}),
                samples=int(take.sum()), double_hits=int(multiple.sum()), pitch_world=float(pitch),
                max_separation_world=float(extra[multiple].max() + epsilon) if multiple.any() else 0.0)
