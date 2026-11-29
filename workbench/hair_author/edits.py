"""Transactional edits of measured macro-lock guides and their source triangle labels."""

import colorsys
import copy
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path

import numpy as np


def read_state(folder):
    folder = Path(folder)
    raw = (folder / "locks.json").read_bytes()
    doc = json.loads(raw)
    filename = doc["face_labels"]
    path = (folder / filename).resolve(strict=True)
    if not path.is_relative_to(folder.resolve()) or path.suffix != ".npy":
        raise ValueError("Face labels must be a local NPY in the authoring folder")
    data = path.read_bytes()
    labels = np.load(io.BytesIO(data), allow_pickle=False)
    if labels.ndim != 1 or labels.dtype.kind != "i":
        raise ValueError("Expected signed integer per-polygon lock IDs")
    digest = hashlib.sha256(raw + data)
    with (folder / "geometry.npz").open("rb") as geom:
        digest.update(hashlib.file_digest(geom, "sha256").digest())
    return doc, labels, digest.hexdigest()


def arc(points):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


def protected_count(p, mm=40.0):
    """Include the far endpoint of the cubic segment intersecting the protected arc."""
    return min(len(p), int(np.searchsorted(arc(p), mm * 0.001)) + 1)


def station_hash(p):
    return hashlib.sha256(np.asarray(p, "<f8").tobytes()).hexdigest()


def default_controls(p):
    length = np.linalg.norm(np.diff(p, axis=0), axis=1)
    tangent = np.gradient(p, axis=0)
    tangent /= np.maximum(1e-15, np.linalg.norm(tangent, axis=1)[:, None])
    return {
        "co": p.copy(),
        "left": p - tangent * np.r_[0.0, length][:, None] / 3.0,
        "right": p + tangent * np.r_[length, 0.0][:, None] / 3.0,
    }


def stored_controls(lock):
    p = points(lock["points_m"])
    saved = lock.get("edit_curve", {})
    if saved.get("station_sha256") == station_hash(p):
        return {k: np.asarray(saved[k], float) for k in ("co", "left", "right")}
    return default_controls(p)


def spline_samples(lock, steps=6):
    """Evaluate the editable native cubic at Blender's display resolution."""
    c = stored_controls(lock)
    u = np.arange(steps)[:, None] / steps
    a, b = c["co"][:-1, None], c["right"][:-1, None]
    d, e = c["left"][1:, None], c["co"][1:, None]
    points = (
        (1 - u) ** 3 * a + 3 * u * (1 - u) ** 2 * b + 3 * u**2 * (1 - u) * d + u**3 * e
    )
    return np.vstack((points.reshape(-1, 3), c["co"][-1]))


def root_hold(points, mm):
    if not 30 <= mm <= 50:
        raise ValueError("Protected root arc must be 30 to 50 mm")
    d = arc(points) * 1000 - mm
    q = np.clip(d / max(mm / 3, 1.0), 0, 1)
    return q * q * (3 - 2 * q)


def profile(value, n, positive=True):
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        array = np.full(n, array.item())
    if (
        array.shape != (n,)
        or not np.isfinite(array).all()
        or (positive and (array <= 0).any())
    ):
        raise ValueError(
            "Station profile requires finite per-station values and positive dimensions"
        )
    return array.tolist()


def points(value):
    p = np.asarray(value, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError("Expected finite root-to-tip XYZ stations")
    return p


def resample(p, n):
    d = arc(p)
    if d[-1] <= 1e-8:
        raise ValueError("A centerline must have nonzero length")
    return np.column_stack(
        [np.interp(np.linspace(0, d[-1], n), d, axis) for axis in p.T]
    )


def atomic(path, data):
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".hair-", delete=False
    ) as file:
        tmp = Path(file.name)
        try:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        except BaseException:
            file.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def bind_root(lock, p, mesh):
    from ..strand_binding import triangle_feet

    triangles = mesh["xyz"][mesh["triangles"]]
    feet, bary = triangle_feet(np.broadcast_to(p[0], (len(triangles), 3)), triangles)
    valid = (
        np.linalg.norm(
            np.cross(
                triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
            ),
            axis=1,
        )
        > 1e-14
    )
    dist = np.where(valid, np.linalg.norm(feet - p[0], axis=1), np.inf)
    i = int(np.argmin(dist))
    if not np.isfinite(dist[i]):
        raise ValueError("No nondegenerate host triangles")
    p += (feet[i] - p[0]) * (1 - root_hold(p, 40.0))[:, None]
    lock["_HOST"] = i
    lock["_BIND"] = [*bary[i, 1:].tolist(), 0.0]
    lock["points_m"] = p.tolist()


def measure_region(lock, mask, mesh, new=False):
    """Recover station centers and transverse sections from reassigned source faces."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial import cKDTree

    from .lock_profiles import profile_axes

    tr = mesh["hair_tri"][mask]
    if not len(tr):
        return
    p = points(lock["points_m"])
    surface = mesh["hair_xyz"][np.unique(tr)]
    _, bin_id = cKDTree(p).query(surface)
    tangent = np.gradient(p, axis=0)
    tangent /= np.maximum(1e-12, np.linalg.norm(tangent, axis=1)[:, None])
    centers = []
    sections = []
    occupied = []
    for k in range(len(p)):
        band = surface[bin_id == k]
        if len(band) < 3:
            continue
        center = np.mean(band, axis=0)
        shift = center - p[k]
        centers.append(shift - np.dot(shift, tangent[k]) * tangent[k])
        sections.append(band)
        occupied.append(k)
    if not occupied:
        if new:
            raise ValueError(
                "Split selection has insufficient area for a separate measured lock"
            )
        return
    stations = np.arange(len(p))

    def interp(data):
        return gaussian_filter1d(np.interp(stations, occupied, data), 0.8)

    delta = np.column_stack([interp(c) for c in np.asarray(centers).T])
    out = p + delta * (1.0 if new else root_hold(p, 40.0)[:, None])
    lock.pop("edit_curve", None)
    lock.pop("exterior_measurement_faces", None)
    lock["profile_source"] = (
        "2–98% transverse source vertex ranges in the edited station bands"
    )
    nearest = np.abs(stations[:, None] - np.array(occupied)[None, :]).argmin(1)
    profile_data = profile_axes(
        out, [sections[j] for j in nearest], mesh["hair_xyz"].mean(0), 0.002
    )
    for key, values in zip(("width_mm", "thickness_mm", "twist_rad"), profile_data.T):
        lock[key] = values.tolist()
    if new:
        bind_root(lock, out, mesh)
    else:
        lock["points_m"] = out.tolist()


def face_ids(op, labels):
    ids = np.asarray(op["face_ids"])
    if (
        ids.ndim != 1
        or not len(ids)
        or ids.dtype.kind not in "iu"
        or ids.min() < 0
        or ids.max() >= len(labels)
    ):
        raise ValueError("Face selection must contain valid source polygon indices")
    return np.unique(ids)


def color(idx):
    return [*colorsys.hsv_to_rgb((idx * 0.61803398875) % 1, 0.73, 0.93), 1.0]


def change(doc, labels, mesh, op):
    kind = op["op"]
    locks = {int(v["lock_id"]): v for v in doc["locks"]}
    doc["next_lock_id"] = max(
        max(locks, default=-1) + 1, int(doc.get("next_lock_id", 0))
    )
    if kind == "batch":
        for child in op["operations"]:
            change(doc, labels, mesh, child)
        return
    if kind == "separate-contours":
        from .section_occupancy import separate

        separate(doc, labels, mesh, op)
        return
    if kind == "add-wisp":
        p = points(op["points_m"])
        if not 16 <= len(p) <= 24:
            p = resample(p, 20)
        k = doc["next_lock_id"]
        doc["next_lock_id"] += 1
        lock = {"lock_id": k, "role": "hero_wisp", "rgba": color(k), "face_count": 0}
        if "trace" in op:
            lock["trace"] = copy.deepcopy(op["trace"])
        for name, default in (
            ("width_mm", 1.0),
            ("thickness_mm", 0.4),
            ("twist_rad", 0.0),
        ):
            lock[name] = profile(op.get(name, default), len(p), name != "twist_rad")
        bind_root(lock, p, mesh)
        doc["locks"].append(lock)
        return
    idx = int(op["lock_id"])
    if idx not in locks:
        raise ValueError(f"Unknown lock {idx}")
    lock = locks[idx]
    p = points(lock["points_m"])
    if kind in {"bend", "wire"}:
        anchor = float(op.get("anchor_mm", lock.get("root_anchor_mm", 40.0)))
        hold = root_hold(p, anchor)
        stop = protected_count(p, anchor)
        hold[:stop] = 0.0
        before = stored_controls(lock)
        if kind == "bend":
            k = int(op.get("station", len(p) - 1))
            delta = np.asarray(op["delta_mm"], dtype=float)
            if (
                not 0 <= k < len(p)
                or delta.shape != (3,)
                or not np.isfinite(delta).all()
            ):
                raise ValueError("Bend requires a station and finite XYZ delta_mm")
            width = float(op.get("falloff_mm", max(5, arc(p)[-1] * 250)))
            if not np.isfinite(width) or width <= 0:
                raise ValueError("Bend falloff must be positive")
            station_arc = arc(p)
            influence = (
                np.exp(-0.5 * ((station_arc - station_arc[k]) * 1000 / width) ** 2)
                * hold
            )
            new = p + influence[:, None] * delta * 0.001
        else:
            new = points(op["points_m"])
            if new.shape != p.shape:
                raise ValueError(
                    "Changing the number of editor control stations requires resampling"
                )
            new = p + (new - p) * hold[:, None]
        if kind == "wire" and "curve" in op:
            control = {k: points(op["curve"][k]) for k in before}
            if any(v.shape != p.shape for v in control.values()):
                raise ValueError("Bezier control count does not match stations")
        else:
            a, b = default_controls(p), default_controls(new)
            control = {k: before[k] + (b[k] - a[k]) for k in before}
        for key in control:
            control[key][:stop] = before[key][:stop]
        lock["points_m"] = new.tolist()
        lock["root_anchor_mm"] = anchor
        lock["edit_curve"] = {k: v.tolist() for k, v in control.items()}
        lock["edit_curve"]["station_sha256"] = station_hash(new)
    elif kind == "reprofile":
        if not any(key in op for key in ("width_mm", "thickness_mm", "twist_rad")):
            raise ValueError("Supply a width, thickness or twist profile")
        for key in ("width_mm", "thickness_mm", "twist_rad"):
            if key in op:
                lock[key] = profile(op[key], len(p), key != "twist_rad")
    elif kind == "prune":
        labels[labels == idx] = -1
        doc["locks"].remove(lock)
    elif kind == "merge":
        sources = set(map(int, op["source_ids"])) - {idx}
        if not sources or not sources.issubset(locks):
            raise ValueError(
                "Merge requires distinct existing source and destination locks"
            )
        # Include wire-only wisps in the merged representative axis.
        ordered = [lock, *[locks[k] for k in sorted(sources)]]
        shape = np.mean(
            [resample(points(entry["points_m"]), len(p)) for entry in ordered], axis=0
        )
        lock["points_m"] = (p + (shape - p) * root_hold(p, 40.0)[:, None]).tolist()
        lock.pop("edit_curve", None)
        labels[np.isin(labels, list(sources))] = idx
        doc["locks"] = [
            entry for entry in doc["locks"] if entry["lock_id"] not in sources
        ]
        measure_region(lock, labels == idx, mesh)
    elif kind == "split":
        chosen = face_ids(op, labels)
        if np.any(labels[chosen] != idx) or len(chosen) >= np.count_nonzero(
            labels == idx
        ):
            raise ValueError("Split needs a proper subset of the source lock's faces")
        k = doc["next_lock_id"]
        doc["next_lock_id"] += 1
        sub = copy.deepcopy(lock)
        sub.update(lock_id=k, rgba=color(k))
        labels[chosen] = k
        measure_region(sub, labels == k, mesh, new=True)
        measure_region(lock, labels == idx, mesh)
        doc["locks"].append(sub)
    elif kind == "reassign":
        ids = face_ids(op, labels)
        affected = set(labels[ids].tolist()) | {idx}
        labels[ids] = idx
        for k in affected & locks.keys():
            if k != idx and not np.any(labels == k):
                raise ValueError(
                    "Reassignment would empty a source lock. Use merge or prune for the whole region."
                )
            measure_region(locks[k], labels == k, mesh)
    else:
        raise ValueError(f"Unknown lock operation {kind!r}")
    if kind in {"prune", "merge", "split", "reassign"}:
        keys, counts = np.unique(labels, return_counts=True)
        sizes = dict(zip(keys, counts))
        for entry in doc["locks"]:
            entry["face_count"] = int(sizes.get(entry["lock_id"], 0))


def apply_edit(folder, operation):
    """Apply an atomic manifest edit. A stale UI or failed batch never publishes."""
    from filelock import FileLock

    folder = Path(folder).resolve(strict=True)
    if not (folder / "locks.json").is_file():
        raise ValueError("Expected a decomposed hair authoring folder")
    with FileLock(str(folder / "locks.edit.lock"), timeout=5):
        doc, labels, old = read_state(folder)
        if operation.get("expected_revision", old) != old:
            raise ValueError(
                "Locked guides changed on disk. Reload the manifest before syncing."
            )
        prior = labels.copy()
        with np.load(folder / "geometry.npz", allow_pickle=False) as src:
            mesh = {k: src[k] for k in ("hair_tri", "hair_xyz", "triangles", "xyz")}
        if len(prior) != len(mesh["hair_tri"]):
            raise ValueError("Label count differs from the source mesh polygon count")
        change(doc, labels, mesh, operation)
        if not np.array_equal(prior, labels):
            buf = io.BytesIO()
            np.save(buf, labels, allow_pickle=False)
            data = buf.getvalue()
            name = f"face-labels.{hashlib.sha256(data).hexdigest()[:20]}.npy"
            if not (folder / name).exists():
                atomic(folder / name, data)
            doc["face_labels"] = name
        data = (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode("utf8")
        atomic(folder / "locks.json", data)
        return {
            "locks": len(doc["locks"]),
            "revision": read_state(folder)[2],
            "face_labels": doc["face_labels"],
        }
