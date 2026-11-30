"""Refine registered, editable guide wires before their immutable holdout evaluation."""

import copy
import hashlib
import io
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from ..strand_binding import Surface, rooted, unit
from ..strand_clearance import Probe
from .decomposition import qualify_wires, read_fields
from .edits import arc, atomic, read_state, spline_samples
from .envelopes import constrain, loft
from .fitting import qualify
from .geometry import FIT_VIEWS, HOLDOUT_VIEWS, digest
from .lock_graph import flow_metric, surface_graph
from .lock_profiles import measured_lock, upstream_tree
from .projection import Mesh, crop_box, load_field, project, read_json
from .review import iou
from .section_occupancy import branches, choose_tracks


def write_json(path, value):
    atomic(path, json.dumps(value, indent=2, allow_nan=False).encode())


def stage(folder, baseline):
    if baseline.resolve() == folder.resolve() or folder.resolve().is_relative_to(
        baseline.resolve()
    ):
        raise ValueError("Phase 2 requires a separate output directory")
    folder.mkdir(exist_ok=True, parents=True)
    doc, labels, revision = read_state(baseline)
    for name in (
        "geometry.npz",
        "parting.json",
        "hairline_density.png",
        "appearance-calibration.json",
        "scalp-flow-uv.npy",
        "hairline-density-uv.png",
        "cameras.json",
        "density.json",
        "geometry-registration.json",
    ):
        src, dst = baseline / name, folder / name
        if dst.is_symlink() or dst.exists() and dst.samefile(src):
            raise ValueError(f"Shared mutable input: {dst}")
        if not dst.exists() or digest(src) != digest(dst):
            shutil.copy2(src, dst)
    (folder / "refs").mkdir(exist_ok=True)
    copy_views(baseline, folder, FIT_VIEWS)
    settings = folder / "stage-settings.json"
    case = read_json(baseline / "case.json")
    if settings.exists():
        case.update(read_json(settings))
    write_json(folder / "case.json", case)
    return doc, labels, revision


def copy_views(baseline, folder, views):
    for name in views:
        for suffix in ("_mask.png", "_orientation.npy", "_confidence.npy"):
            src = baseline / "refs" / (name + suffix)
            dst = folder / "refs" / (name + suffix)
            if dst.is_symlink() or dst.exists() and dst.samefile(src):
                raise ValueError("Reference field cannot share a mutable source")
            if not dst.exists() or digest(dst) != digest(src):
                shutil.copy2(src, dst)


def bends(p):
    """Turn and signed progress through a local geodesic neighborhood (retains broad S curves)."""
    e = np.diff(np.asarray(p, float), axis=0)
    units = unit(e)
    turning = np.degrees(np.arccos(np.clip((units[:-1] * units[1:]).sum(1), -1, 1)))
    window = unit(gaussian_filter1d(e, 2, axis=0, mode="nearest"))
    progress = (units * window).sum(1)
    return turning, progress


def curvature(locks):
    rows = []
    for lock in locks:
        a, forward = bends(lock["points_m"])
        rows.append(
            {
                "lock_id": lock["lock_id"],
                "turn_max_deg": float(a.max()),
                "abrupt_turns": int((a > 70).sum()),
                "switchbacks": int((a > 90).sum()),
                "backward_steps": int((forward <= 0).sum()),
            }
        )
    return {
        "turn_max_deg": max(r["turn_max_deg"] for r in rows),
        **{
            k: sum(r[k] for r in rows)
            for k in ("abrupt_turns", "switchbacks", "backward_steps")
        },
        "locks": rows,
    }


def fair(points, fields=(), photo_fit=True):
    """Bending-energy fairing with fixed follicles/tips and four-view axial tangent constraints."""
    p = np.asarray(points, float)
    n = len(p)
    # Uniform intrinsic sampling prevents a short, densely sampled tail from becoming a pivot.
    measure = arc(p)
    target = np.linspace(0, measure[-1], n)
    source = np.column_stack([np.interp(target, measure, c) for c in p.T])
    first = np.diff(np.eye(n), axis=0)
    second = np.diff(first, axis=0)
    eye = np.eye(3)
    x = source.copy()
    for penalty in (0.9, 2.5, 8, 28, 90):
        A = [np.eye(n * 3), np.sqrt(penalty) * np.kron(second, eye)]
        b = [source.ravel(), np.zeros((n - 2) * 3)]
        for field in fields if photo_fit else ():
            # Axial texture direction defines a 3-D plane for each tangent.
            # Weight only visible supported midpoints on the original patch.
            _, weight, _, _ = field.sample(x)
            uv = project(field.camera, 0.5 * (x[1:] + x[:-1])) - field.box[:2]
            ci, ri = np.rint(uv).astype(int).T
            h, w = field.mask.shape
            ci, ri = ci.clip(0, w - 1), ri.clip(0, h - 1)
            angle = 0.5 * np.arctan2(field.sin[ri, ci], field.cos[ri, ci])
            m = unit(np.asarray(field.camera["projection"])[:, :3])
            plane = -np.sin(angle)[:, None] * m[0] + np.cos(angle)[:, None] * m[1]
            rows = first[:, :, None] * plane[:, None, :]
            A.append(
                (rows * np.sqrt(3.0 * weight.mean(1))[:, None, None]).reshape(
                    n - 1, n * 3
                )
            )
            b.append(np.zeros(n - 1))
        mat = np.vstack(A)
        rhs = np.concatenate(b) - mat[:, :3] @ p[0] - mat[:, -3:] @ p[-1]
        x = np.vstack(
            (
                p[0],
                np.linalg.lstsq(mat[:, 3:-3], rhs, rcond=None)[0].reshape(-1, 3),
                p[-1],
            )
        )
        angles, forward = bends(x)
        if max(angles) < 59 and min(forward) > 0.15:
            break
    return x, target, measure


def fair_lock(lock, fields):
    p = np.asarray(lock["points_m"])
    if lock.get("trace"):
        # Distal stations are picked source pixels: fair only the occluded lead-in.
        tr = lock["trace"]
        observed = np.asarray(tr.get("pixels", []))
        cam = (
            fields[FIT_VIEWS.index(tr["view"])].camera
            if fields and tr.get("view") in FIT_VIEWS
            else None
        )
        if cam and len(observed) > 1:
            proj = project(cam, p)
            nearest = np.linalg.norm(proj - observed[0], axis=1).argmin()
            if nearest >= 3:
                n = min(len(p), nearest + 2)
                x, _, _ = fair(p[:n])
                p[: n - 1] = x[:-1]
            a, progress = bends(p)
            if max(a) < 68 and min(progress) > 0:
                lock["points_m"] = p.tolist()
                return
    x, target, measure = fair(p, fields, not bool(lock.get("trace")))
    for key in ("width_mm", "thickness_mm", "twist_rad"):
        v = np.asarray(lock[key])
        if key == "twist_rad":
            v = np.unwrap(2 * v) / 2
        lock[key] = np.interp(target, measure, v).tolist()
    lock["points_m"] = x.tolist()
    lock.pop("edit_curve", None)


def divide_patches(doc, labels, g, folder, scalp):
    """Use separated native sections as ridge seeds, then measure all owned outer faces anew."""
    v, t = g["hair_xyz"], g["hair_tri"]
    origin = np.asarray(doc["profile_frame"]["origin_m"])
    graph = surface_graph(
        v, t, np.asarray(read_json(folder / "parting.json")["points_m"]), scalp=scalp
    )
    metric, _ = flow_metric(graph, read_fields(folder), True)
    tree = cKDTree(graph.points)
    parent = upstream_tree(graph)
    floor = np.quantile(graph.points[:, 2], 0.55)
    routes = upstream_tree(graph, np.flatnonzero(graph.points[:, 2] >= floor))
    edges = graph.distance[graph.vertex_nodes]
    exposed = graph.measure_vertices[t].all(1)
    eligible = []
    for l in doc["locks"]:
        p = np.asarray(l["points_m"])
        if (
            l.get("section_parent_id") is not None
            or l["role"] not in ("main", "nape")
            or not l.get("face_count")
        ):
            continue
        # Training geometry alone decides whether the crown or rear is over-wide.
        if p[-1, 0] > origin[0] and p[-1, 2] < origin[2]:
            continue
        widths = np.asarray(l["width_mm"])[arc(p) > 0.035]
        if len(widths):
            eligible.append((float(np.percentile(widths, 85)), l))
    cut = np.percentile([w for w, _ in eligible], 72)
    receipt = []
    for width, l in sorted(eligible, key=lambda row: -row[0]):
        if width < cut:
            break
        idx = l["lock_id"]
        rows = np.flatnonzero(labels == idx)
        original = t[rows]
        sets = choose_tracks(
            branches(l, v, original, origin), np.array(l["points_m"]), 3
        )
        seed_kind = "separated physical contours"
        if len(sets) < 2:
            nodes = np.unique(graph.vertex_nodes[t[rows[exposed[rows]]]])
            sets = ridge_tracks(nodes, graph) if len(nodes) >= 12 else []
            seed_kind = "persistent transverse surface relief crests"
        if len(sets) < 2:
            continue
        site = np.unique(graph.vertex_nodes[original])
        active = metric[site][:, site]
        local_tree = cKDTree(graph.points[site])
        dist = []
        for track in sets:
            centers = np.array([s[0] for _, s in track])
            seed = np.unique(local_tree.query(centers)[1])
            dist.append(dijkstra(active, indices=seed, min_only=True))
        distance = np.stack(dist)
        owned = np.argmin(distance, axis=0)
        # Unconnected interior caps inherit the nearest supported exterior ridge.
        valid = np.isfinite(distance.min(0))
        if not valid.all():
            owned[~valid] = owned[valid][
                cKDTree(graph.points[site[valid]]).query(graph.points[site[~valid]])[1]
            ]
        vertex_labels = owned[np.searchsorted(site, graph.vertex_nodes[original])]
        face_owner = np.array(
            [(vertex_labels == i).sum(1) for i in range(len(sets))]
        ).argmax(0)
        groups = [rows[face_owner == i] for i in range(len(sets))]
        if min(np.sum(exposed[group]) for group in groups) < max(
            55, 0.07 * np.sum(exposed[rows])
        ):
            continue
        new = []
        ids = [idx] + list(
            range(doc["next_lock_id"], doc["next_lock_id"] + len(groups) - 1)
        )
        for key, group in zip(ids, groups):
            observed = group[exposed[group]]
            out = measured_lock(
                key, v, t[observed], edges, graph, parent, tree, scalp, routes, floor
            )
            out.update(
                role=l["role"],
                face_count=len(group),
                exterior_measurement_faces=len(observed),
                section_parent_id=idx,
                phase2_source="Anisotropic surface watershed from " + seed_kind,
            )
            new.append(out)
        for key, group in zip(ids, groups):
            labels[group] = key
        doc["locks"] = [
            new[0] if old["lock_id"] == idx else old for old in doc["locks"]
        ] + new[1:]
        doc["next_lock_id"] = max(ids) + 1
        receipt.append(
            {
                "source": idx,
                "children": ids,
                "ridge_seed": seed_kind,
                "section_lengths": [len(s) for s in sets],
                "source_faces": [len(g) for g in groups],
            }
        )
    return receipt, graph


def prove_geometry(doc, g, exterior=None):
    head = Mesh(g["xyz"], g["triangles"])
    scalp = Surface(g["xyz"], g["triangles"])
    probe = Probe(Path(tempfile.gettempdir()) / "workbench-clearance")
    locks = doc["locks"]
    # Exact follicle triangle, station, swept-wire, native cubic and full macro shell.
    rows = []
    total = {}
    for count in sorted({len(l["points_m"]) for l in locks}):
        group = [l for l in locks if len(l["points_m"]) == count]
        hosts = np.array([l["_HOST"] for l in group])
        bind = np.array([l["_BIND"] for l in group])
        roots = rooted(scalp.vertices, scalp.faces, hosts, bind)
        p = np.array([l["points_m"] for l in group])
        rows.extend(np.linalg.norm(roots - p[:, 0], axis=1) * 1000)
        for kind, points in (
            ("core", p),
            ("editable_cubic", np.array([spline_samples(l) for l in group])),
        ):
            view_check = exterior(group) if exterior is not None else None
            _, counts = qualify(
                probe, points, hosts, scalp.vertices, scalp.faces, view_check
            )
            dest = total.setdefault(kind, {})
            for key, val in counts.items():
                dest[key] = dest.get(key, 0) + int(val)
    envelope = constrain(locks, doc["profile_frame"]["origin_m"], head, probe)
    return {
        "root_max_mm": float(max(rows)),
        "detached_roots": int(np.sum(np.array(rows) > 0.001)),
        "profiles": envelope,
        **total,
    }


def measure(folder, docs, names, cameras, hair, head, plates=None):
    """Exactly reproduce the complete photograph IoU and visible-angle Gate 1 estimator."""
    from .review import color, draw_wires, panel

    tubes = [
        loft(d["locks"], np.percentile(hair.xyz, [2, 98], axis=0).mean(0))[0]
        for d in docs
    ]
    stats = [{} for _ in docs]
    refs = read_json(folder / "case.json")["references"]
    for name in names:
        field = load_field(folder, name, cameras[name], hair, head)
        full = (
            np.asarray(Image.open(folder / "refs" / (name + "_mask.png")).convert("L"))
            >= 128
        )
        extra = int(full.sum() - field.mask.sum())
        if plates is not None:
            source = Image.open(refs[name]).convert("RGB").crop(tuple(field.box))
            images = [source]
            titles = ["Original reference"]
        for stats_doc, doc, tube in zip(stats, docs, tubes):
            ids, z = tube.raster(field.camera, field.box)
            visible = (ids >= 0) & (z >= field.head_depth)
            errors = []
            for l in doc["locks"]:
                err, w, _, _ = field.sample(np.asarray(l["points_m"]))
                errors.extend(np.degrees(err[w > 0.12]).tolist())
            stats_doc[name] = {
                "iou": iou(visible, field.mask, extra),
                "orientation_deg": float(np.median(errors)) if errors else None,
                "visible_samples": len(errors),
            }
            if plates is not None:
                overlay = color(source, visible, np.array([50, 175, 163]), 0.36)
                palette = {
                    l["lock_id"]: np.uint8(np.array(l["rgba"][:3]) * 255)
                    for l in doc["locks"]
                }
                images.append(
                    draw_wires(
                        overlay,
                        doc["locks"],
                        field.camera,
                        field.box,
                        field.head_depth,
                        palette,
                    )
                )
                rgb = np.zeros((*field.mask.shape, 3), np.uint8)
                rgb[visible & field.mask] = (120, 123, 126)
                rgb[visible & ~field.mask] = (45, 159, 229)
                rgb[field.mask & ~visible] = (238, 151, 62)
                images.append(Image.fromarray(rgb))
                titles += ["Profiles and guide wires", "Silhouette difference"]
        if plates is not None:
            plates.mkdir(exist_ok=True, parents=True)
            panel(plates / (name + ".png"), images, titles)
    return stats


def write_manifest(folder, doc, labels):
    buffer = io.BytesIO()
    np.save(buffer, labels, allow_pickle=False)
    data = buffer.getvalue()
    name = "face-labels." + hashlib.sha256(data).hexdigest()[:20] + ".npy"
    atomic(folder / name, data)
    doc["face_labels"] = name
    write_json(folder / "locks.json", doc)
    return digest(folder / "locks.json"), read_state(folder)[2]


def prepare_canopy(folder, baseline):
    before, labels, revision = stage(folder, baseline)
    doc = copy.deepcopy(before)
    g = dict(np.load(folder / "geometry.npz"))
    scalp = Surface(g["xyz"], g["triangles"])
    print("Measuring persistent crown and rear cross-sections", flush=True)
    splits, graph = divide_patches(doc, labels, g, folder, scalp)
    print(
        "Fairing",
        len(doc["locks"]),
        "lock wires over",
        len(splits),
        "split patches",
        flush=True,
    )
    hair, head = Mesh(g["hair_xyz"], g["hair_tri"]), Mesh(g["xyz"], g["triangles"])
    cams = read_json(folder / "cameras.json")
    fields = [load_field(folder, n, cams[n], hair, head) for n in FIT_VIEWS]
    for l in doc["locks"]:
        fair_lock(l, fields)
    geo_before = geodesic_progress(before, read_state(baseline)[1], g, graph)
    geo = geodesic_progress(doc, labels, g, graph, correct=True)
    qualify_wires(doc["locks"], scalp)
    for l in doc["locks"]:
        p = np.array(l["points_m"])
        for _ in range(4):
            sharp = np.flatnonzero(bends(p)[0] > 65) + 1
            if not len(sharp):
                break
            p[sharp] = 0.6 * p[sharp] + 0.2 * (p[sharp - 1] + p[sharp + 1])
        l["points_m"] = p.tolist()
    qualify_wires(doc["locks"], scalp)
    geo_final = geodesic_progress(doc, labels, g, graph)
    clearance = prove_geometry(doc, g)
    receipt = {
        "input_revision": revision,
        "split_patches": splits,
        "before": curvature(before["locks"]),
        "after": curvature(doc["locks"]),
        "clearance": clearance,
        "geodesic_before": geo_before,
        "geodesic_correction": geo,
        "geodesic": geo_final,
    }
    folder.joinpath("canopy-study").mkdir(exist_ok=True)
    # This is an unfrozen training witness; public gates cannot synthesize from it.
    write_json(folder / "canopy-study" / "canopy.json", doc)
    np.save(folder / "canopy-study" / "face-labels.npy", labels)
    write_json(folder / "canopy-study" / "canopy-report.json", receipt)
    stats = measure(
        folder, [before, doc], FIT_VIEWS, cams, hair, head, folder / "canopy-study"
    )
    write_json(folder / "canopy-study" / "training.json", stats)
    return receipt


def improvement(before, after):
    rows = {}
    for name, control in before.items():
        current = after[name]
        iou_delta = current["iou"] - control["iou"]
        degree_delta = current["orientation_deg"] - control["orientation_deg"]
        rows[name] = {
            "before": control,
            "after": current,
            "iou_delta": iou_delta,
            "orientation_delta_deg": degree_delta,
            "improved": bool(iou_delta > 0 and degree_delta < 0),
        }
    return rows


def intrinsic_field(points, graph, tree, ids):
    near, off = tree.query(points, k=min(len(ids), 36))
    samples = graph.points[ids[off]]
    values = graph.distance[ids[off]]
    sigma = graph.cell * 1.8
    weight = np.exp(-(near**2 - near[:, :1] ** 2) / (2 * sigma * sigma))
    weight /= weight.sum(1, keepdims=True)
    d = (values * weight).sum(1)
    gradient = np.sum(
        (values - d[:, None])[:, :, None]
        * (samples - points[:, None])
        * weight[:, :, None],
        axis=1,
    ) / (sigma * sigma)
    return d, gradient


def geodesic_progress(doc, labels, g, graph, correct=False):
    """Measure intrinsic progress on each lock's *own* original exterior faces.

    A wire sits inside a volume. Projecting it onto the globally closest hair surface
    would jump to overlapping locks. Use a compact, differentiable local footprint
    at the contracted mesh's spatial resolution on the assigned native sheet.
    """
    from scipy.optimize import isotonic_regression

    tri = g["hair_tri"]
    exposed = graph.measure_vertices[tri].all(1)
    order = np.flatnonzero(exposed)
    by_label = np.argsort(labels[order], kind="stable")
    order = order[by_label]
    bounds = np.searchsorted(labels[order], np.arange(max(labels) + 2))
    rows = []
    for lock in doc["locks"]:
        idx = lock["lock_id"]
        if idx + 1 >= len(bounds):
            continue
        ids = np.unique(graph.vertex_nodes[tri[order[bounds[idx] : bounds[idx + 1]]]])
        if len(ids) < 8:
            continue
        tree = cKDTree(graph.points[ids])
        p = np.asarray(lock["points_m"]).copy()
        valid = arc(p) >= lock.get("proximal_continuation_mm", 40) * 0.001
        if valid.sum() < 3:
            continue
        original = p.copy()
        first = np.flatnonzero(valid)[0]
        # Early part, hidden under the overlapping source clump, has no measured
        # section of this label. Its 3-D turn / positive tangent gate still applies.
        for turn in range(16):
            values, gradient = intrinsic_field(p, graph, tree, ids)
            s = values[first:]
            worst = float(np.max(np.maximum.accumulate(s) - s))
            if turn == 0:
                before = worst
            if not correct or worst <= graph.cell * 1.5:
                break
            reserve = arc(p)[first:] * 0.08
            target = isotonic_regression(s - reserve).x + reserve
            error = np.zeros(len(p))
            error[first:] = target - s
            move = (
                gradient
                * (error / np.maximum(np.sum(gradient**2, axis=1), 0.09))[:, None]
            )
            move *= np.minimum(
                1, 0.004 / np.maximum(1e-12, np.linalg.norm(move, axis=1))
            )[:, None]
            correction = gaussian_filter1d(move, 0.6, axis=0, mode="nearest")
            correction[: max(1, first - 1)] = 0
            if turn == 15:
                break
            p += correction
        if correct:
            lock["points_m"] = p.tolist()
        rows.append(
            {
                "lock_id": idx,
                "before_mm": round(before * 1000, 4),
                "after_mm": round(worst * 1000, 4),
                "max_move_mm": round(
                    float(np.linalg.norm(p - original, axis=1).max() * 1000), 4
                ),
            }
        )
    tolerance = 2 * graph.cell * 1000
    return {
        "cell_mm": float(graph.cell * 1000),
        "resolution_mm": float(tolerance),
        "unresolved": int(sum(r["after_mm"] > tolerance for r in rows)),
        "max_backward_mm": max(r["after_mm"] for r in rows),
        "locks": rows,
    }


def matched_volume_panels(folder, doc, labels, g):
    from .review import falsecolors, studio_camera

    hair = Mesh(g["hair_xyz"], g["hair_tri"])
    head = Mesh(g["xyz"], g["triangles"])
    palette = np.zeros((max(l["lock_id"] for l in doc["locks"]) + 1, 3), np.uint8)
    for lock in doc["locks"]:
        palette[lock["lock_id"]] = np.asarray(lock["rgba"][:3]) * 255
    cameras = read_json(folder / "cameras.json")
    for name in ("top", "left", "back"):
        cam = studio_camera(hair.xyz, [0, 0, 1]) if name == "top" else cameras[name]
        falsecolors(
            folder / ("locks-falsecolor-" + name + ".png"),
            hair,
            head,
            doc["locks"],
            labels,
            palette,
            cam,
        )


def frozen_report(folder, baseline, stamp):
    if (
        digest(folder / "locks.json") != stamp["frozen_sha256"]
        or read_state(folder)[2] != stamp["frozen_revision"]
    ):
        raise ValueError(
            "Frozen guides or face assignments changed after the qualification snapshot"
        )
    before, _, baseline_revision = read_state(baseline)
    if baseline_revision != stamp["baseline_revision"]:
        raise ValueError(
            "Approved baseline differs from the recorded qualification input"
        )
    existing = folder / "refinement-report.json"
    if existing.exists():
        report = read_json(existing)
        if report.get("frozen_revision") == stamp["frozen_revision"]:
            if not (folder / "heldout-residuals.json").exists():
                residuals(folder, baseline)
            return report
    doc, _, _ = read_state(folder)
    g = dict(np.load(folder / "geometry.npz"))
    # Validation cameras and fields are first read only after the durable frozen
    # manifest. A restart reuses this exact candidate; no holdout-driven selection.
    copy_views(baseline, folder, HOLDOUT_VIEWS)
    cams = read_json(baseline / "cameras-heldout.json")
    write_json(folder / "cameras-heldout.json", cams)
    old, new = measure(
        folder,
        [before, doc],
        HOLDOUT_VIEWS,
        cams,
        Mesh(g["hair_xyz"], g["hair_tri"]),
        Mesh(g["xyz"], g["triangles"]),
        folder / "refinement-views",
    )
    holdout = improvement(old, new)
    report = {
        **stamp,
        "heldout": holdout,
        "qualified": all(v["improved"] for v in holdout.values()),
    }
    write_json(existing, report)
    residuals(folder, baseline)
    return report


def training_candidate(folder, baseline):
    """Author and qualify a candidate without access to the validation views."""
    from .coverage import cover
    from .fringe import add_front_support
    from .wisps import verify_wisps

    folder = Path(folder).resolve()
    baseline = Path(baseline or folder.parent / "phase1").resolve(strict=True)
    if (folder / "refinement-freeze.json").exists():
        raise ValueError("This evaluation already has a frozen candidate")
    canopy = prepare_canopy(folder, baseline)
    study = folder / "canopy-study"
    doc = read_json(study / "canopy.json")
    labels = np.load(study / "face-labels.npy")
    g = dict(np.load(folder / "geometry.npz"))
    before, _, baseline_revision = read_state(baseline)
    if baseline_revision != canopy["input_revision"]:
        raise ValueError("Approved baseline changed during refinement")
    print("Fitting frontal hairline and photo-traced wisps", flush=True)
    doc["locks"], labels, fringe = add_front_support(
        doc["locks"], labels, g, folder, evidence=folder / "fringe-final"
    )
    doc["next_lock_id"] = max(l["lock_id"] for l in doc["locks"]) + 1
    # No corrective retouch to photo traces after their authoring; do prove both
    # lines and editable cubics together with the fitted macro envelopes.
    doc, coverage = cover(folder, doc, g)
    clearance = prove_geometry(doc, g)
    bends_after = curvature(doc["locks"])
    cams = read_json(folder / "cameras.json")
    train = improvement(
        *measure(
            folder,
            [before, doc],
            FIT_VIEWS,
            cams,
            Mesh(g["hair_xyz"], g["hair_tri"]),
            Mesh(g["xyz"], g["triangles"]),
            folder / "refinement-views",
        )
    )
    matched_volume_panels(folder, doc, labels, g)
    frozen_sha256, frozen_revision = write_manifest(folder, doc, labels)
    wisps = verify_wisps(folder)
    prerequisites = {
        "training": all(row["improved"] for row in train.values()),
        "persistent_source_splits": bool(canopy["split_patches"]),
        "ordered_wires": not any(
            bends_after[k] for k in ("switchbacks", "backward_steps", "abrupt_turns")
        ),
        "intrinsic_flow": not canopy["geodesic"]["unresolved"],
        "attached": clearance["detached_roots"] == 0,
        "clear_wire_and_cubic": not any(
            value
            for kind in ("core", "editable_cubic")
            for value in clearance[kind].values()
        ),
        "clear_profiles": not clearance["profiles"]["crossings_after"]
        and not clearance["profiles"]["interior_vertices"],
        "observed_fringe": 3 <= wisps["lock_count"] <= 4,
    }
    detail = {
        "baseline_revision": baseline_revision,
        "frozen_sha256": frozen_sha256,
        "frozen_revision": frozen_revision,
        "lock_count": len(doc["locks"]),
        "prerequisites": prerequisites,
        "clearance": clearance,
        "switchbacks": {
            "before": canopy["before"],
            "after": bends_after,
            "intrinsic_before": canopy["geodesic_before"],
            "intrinsic_after": canopy["geodesic"],
        },
        "splits": canopy["split_patches"],
        "fringe": fringe,
        "coverage": coverage,
        "training": train,
        "traced_wisps": wisps["lock_count"],
        "evaluation": "Four training cameras only before freeze; entire pixel-grid silhouette IoU and native three-samples-per-segment visible axial orientation, as at Gate 1.",
    }
    if not all(prerequisites.values()):
        report = {**detail, "heldout": {}, "qualified": False}
        write_json(folder / "training-hold.json", report)
        raise ValueError(
            "Pre-freeze qualification failed: "
            + ", ".join(k for k, v in prerequisites.items() if not v)
        )
    write_json(folder / "training-candidate.json", detail)
    return detail


def refine(folder, baseline=None):
    """Freeze one qualified training candidate and open untouched validation photographs once."""
    folder = Path(folder).resolve()
    baseline = Path(baseline or folder.parent / "phase1").resolve(strict=True)
    frozen = folder / "refinement-freeze.json"
    if frozen.exists():
        return frozen_report(folder, baseline, read_json(frozen))
    detail = training_candidate(folder, baseline)
    return freeze_candidate(folder, baseline, detail)


def freeze_candidate(folder, baseline, detail):
    frozen = folder / "refinement-freeze.json"
    if frozen.exists():
        return frozen_report(folder, baseline, read_json(frozen))
    if (
        not all(detail["prerequisites"].values())
        or detail["frozen_revision"] != read_state(folder)[2]
    ):
        raise ValueError("Only the currently measured training candidate can be frozen")
    write_json(frozen, detail)
    print("Frozen training-qualified geometry. Opening held-out cameras.", flush=True)
    return frozen_report(folder, baseline, detail)


def ridge_tracks(nodes, graph):
    """Follow distinct relief maxima through several transverse sections of a connected shell."""
    from scipy.optimize import linear_sum_assignment
    from scipy.signal import find_peaks

    p = graph.points[nodes]
    intrinsic = graph.distance[nodes]
    low, high = np.quantile(intrinsic, [0.08, 0.92])
    if high - low < graph.cell * 8:
        return []
    tracks = []
    active = []
    for k, level in enumerate(np.linspace(low, high, 9)):
        band = np.abs(intrinsic - level) <= max(graph.cell * 1.8, (high - low) / 12)
        xyz = p[band]
        if len(xyz) < 12:
            active = []
            continue
        mean = xyz.mean(0)
        radial = unit(mean - graph.origin)
        # Transverse principal direction in the tangent plane; subtract the
        # broad skull/shell curvature before finding convex hair-ridge peaks.
        centered = xyz - mean
        planar = centered - np.outer(centered @ radial, radial)
        direction = np.linalg.eigh(planar.T @ planar)[1][:, -1]
        lateral = planar @ direction
        lo, hi = np.quantile(lateral, [0.025, 0.975])
        step = graph.cell * 0.8
        bins = np.arange(lo, hi, step)
        if len(bins) < 10:
            active = []
            continue
        height = np.linalg.norm(xyz - graph.origin, axis=1)
        pos = []
        relief = []
        for w in bins:
            local = np.abs(lateral - w) < step
            if local.any():
                ring = xyz[local]
                h = height[local]
                top = h >= np.median(h)
                pos.append(np.median(ring[top], axis=0))
                relief.append(float(np.quantile(h, 0.72)))
            else:
                pos.append([np.nan] * 3)
                relief.append(np.nan)
        relief = np.array(relief)
        pos = np.asarray(pos)
        use = np.isfinite(relief)
        if use.sum() < 8:
            active = []
            continue
        relief = np.interp(bins, bins[use], relief[use])
        profile = gaussian_filter1d(relief, 0.65) - gaussian_filter1d(relief, 2.5)
        # Require topographic prominence at least a quarter voxel and several
        # voxels of transverse separation to avoid facet noise.
        peaks, _ = find_peaks(profile, prominence=graph.cell * 0.26, distance=3)
        points = [pos[i] for i in peaks if np.isfinite(pos[i]).all()]
        current = []
        used = set()
        if points and active:
            target = np.asarray(points)
            aim = np.array(
                [
                    t[-1][1][0] if len(t) == 1 else 2 * t[-1][1][0] - t[-2][1][0]
                    for t in active
                ]
            )
            distance = np.linalg.norm(aim[:, None] - target, axis=2)
            for i, j in zip(*linear_sum_assignment(distance)):
                if distance[i, j] > max(4 * graph.cell, (high - low) * 0.22):
                    continue
                active[i].append((k, (target[j],)))
                current.append(active[i])
                used.add(j)
        for j, pt in enumerate(points):
            if j not in used:
                t = [(k, (pt,))]
                current.append(t)
                tracks.append(t)
        active = current
    candidates = sorted(
        [
            t
            for t in tracks
            if len(t) >= 3 and arc(np.array([x[1][0] for x in t]))[-1] >= graph.cell * 5
        ],
        key=len,
        reverse=True,
    )
    selected = []
    for tr in candidates:
        at = {k: v[0] for k, v in tr}
        if any(
            len(matched := [np.linalg.norm(at[k] - v[0]) for k, v in prior if k in at])
            < 2
            or np.median(matched) < 3 * graph.cell
            for prior in selected
        ):
            continue
        selected.append(tr)
        if len(selected) == 3:
            break
    return selected


def residuals(folder, baseline):
    """Explain the frozen validation silhouette change at the original pixel scale."""
    from scipy.ndimage import find_objects, label

    from .review import panel

    frozen = read_json(folder / "refinement-freeze.json")
    candidate, _, revision = read_state(folder)
    control, _, earlier = read_state(baseline)
    if revision != frozen["frozen_revision"] or earlier != frozen["baseline_revision"]:
        raise ValueError(
            "Residual diagnostics require the exact frozen control and candidate"
        )
    with np.load(folder / "geometry.npz") as g:
        hair, head = Mesh(g["hair_xyz"], g["hair_tri"]), Mesh(g["xyz"], g["triangles"])
    origin = np.percentile(hair.xyz, [2, 98], axis=0).mean(0)
    tubes = [loft(d["locks"], origin)[0] for d in (control, candidate)]
    cameras = read_json(folder / "cameras-heldout.json")
    sources = read_json(folder / "case.json")["references"]
    report = {}
    for name in HOLDOUT_VIEWS:
        cam = cameras[name]
        box = crop_box(cam, hair.xyz)
        x0, y0, x1, y1 = box
        full = (
            np.asarray(Image.open(folder / "refs" / (name + "_mask.png")).convert("L"))
            >= 128
        )
        target = full[y0:y1, x0:x1]
        extra = int(full.sum() - target.sum())
        _, head_z = head.raster(cam, box)
        masks = []
        scores = []
        for tube in tubes:
            idx, z = tube.raster(cam, box)
            mask = (idx >= 0) & (z >= head_z)
            masks.append(mask)
            scores.append(
                {
                    "correct_hair_px": int((mask & target).sum()),
                    "missing_hair_px": int((~mask & target).sum()) + extra,
                    "excess_hair_px": int((mask & ~target).sum()),
                    "iou": iou(mask, target, extra),
                }
            )
        old, new = masks
        change = old != new
        lost = change & (old == target)
        gained = change & (new == target)
        connected, n = label(lost, structure=np.ones((3, 3), np.uint8))
        sizes = np.bincount(connected.ravel(), minlength=n + 1)
        areas = find_objects(connected)
        regions = []
        for idx in np.argsort(-sizes[1:])[:3] + 1:
            ys, xs = areas[idx - 1]
            patch = connected[ys, xs] == idx
            regions.append(
                {
                    "pixels": int(sizes[idx]),
                    "bbox_xyxy": [
                        int(x0 + xs.start),
                        int(y0 + ys.start),
                        int(x0 + xs.stop),
                        int(y0 + ys.stop),
                    ],
                    "new_excess_px": int((patch & new[ys, xs]).sum()),
                }
            )
        photo = Image.open(sources[name]).convert("RGB").crop(tuple(box))
        overlay = np.asarray(photo).copy()
        overlay[lost] = [236, 83, 72]
        overlay[gained] = [43, 188, 150]
        panel(
            folder / "refinement-views" / (name + "-classification-change.png"),
            [photo, Image.fromarray(overlay)],
            [
                "Original photograph",
                "Red = lost / green = gained correct mask classifications",
            ],
        )
        report[name] = {
            "phase1": scores[0],
            "phase2": scores[1],
            "gained_correct_px": int(gained.sum()),
            "lost_correct_px": int(lost.sum()),
            "largest_regression_components": regions,
        }
    write_json(
        folder / "heldout-residuals.json",
        {"frozen_revision": revision, "views": report},
    )
    return report
