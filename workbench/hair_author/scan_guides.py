"""Seat photo-visible wisps outside the native facial surface before freezing guides."""

import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..strand_binding import Surface
from .decomposition import qualify_wires
from .edits import atomic
from .fields import save_json
from .fringe import _clear_visible_surface
from .geometry import digest
from .projection import Mesh, project
from .refinement import curvature, fair_lock, prove_geometry
from .edits import spline_samples


def forehead_bands(locks, camera, skin_depth, photo_mask, markers):
    """Length of contiguous, horizontally directed wire on visible bare upper forehead."""
    from scipy.ndimage import distance_transform_edt

    eyes = np.array([markers["pupil_left"], markers["pupil_right"]])
    span = np.linalg.norm(eyes[1] - eyes[0])
    mid = eyes.mean(0)[0]
    brow = float(markers["brow"][1])
    outside = distance_transform_edt(~photo_mask)
    rows = []
    for lock in locks:
        p = spline_samples(lock, steps=16)
        uv = project(camera, p)
        xy = np.rint(uv).astype(int).clip(0, np.array(photo_mask.shape[::-1]) - 1)
        x, y = xy.T
        vis = (p @ camera["toward_camera"]) >= skin_depth[y, x] - 0.0001
        area = (
            vis & (abs(x - mid) < 0.77 * span) & (y >= brow - 0.78 * span) & (y <= brow)
        )
        skin = area & (outside[y, x] > 3)
        delta = np.diff(uv, axis=0)
        horizontal = abs(delta[:, 1]) <= np.tan(np.radians(25)) * abs(delta[:, 0])
        active = skin[:-1] & skin[1:] & horizontal
        runs = np.split(
            np.flatnonzero(active),
            np.flatnonzero(np.diff(np.flatnonzero(active)) > 1) + 1,
        )
        worst = max((np.sum(abs(delta[idx, 0])) for idx in runs), default=0.0)
        rows.append(dict(lock=lock["lock_id"], max_run_px=float(worst)))
    threshold = float(span * 0.12)
    return dict(
        band_min_length_px=threshold,
        worst_px=max(r["max_run_px"] for r in rows),
        bands=[r for r in rows if r["max_run_px"] >= threshold],
    )


def exterior_witness(mesh, directions):
    """Resolve ambiguous closest-normal signs with five outward/inward ray pairs.

    All outward rays must escape. Each reverse ray must first hit front-facing
    skin, placing the sample in front of a measured exterior surface. This
    never removes a physical shaft crossing or finite-radius contact.
    """
    from ..skin_transfer import cast
    from ..strand_binding import unit

    directions = np.array(directions)

    def certify(points, signed):
        rows, cols = np.nonzero(
            (signed < 0) & (np.linalg.norm(directions, axis=1)[:, None] > 0.9)
        )
        if not len(rows):
            return signed
        normals = unit(directions[rows])
        axes = np.eye(3)[np.argmin(abs(normals), axis=1)]
        side = unit(np.cross(normals, axes)) * 0.04
        up = np.cross(normals, side)
        ok = np.ones(len(rows), bool)
        pos = points[rows, cols]
        for off in (0, side, -side, up, -up):
            direction = unit(normals + off)
            outward, _, _ = cast(mesh.scene, pos, direction)
            near, _, distance = cast(mesh.scene, pos, -direction)
            tri = mesh.xyz[mesh.tri[near]]
            n = unit(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
            ok &= (
                (outward < 0)
                & (near >= 0)
                & (distance > 0.00035)
                & ((n * direction).sum(1) > 0.05)
            )
        result = signed.copy()
        result[rows[ok], cols[ok]] = abs(signed[rows[ok], cols[ok]])
        return result

    return certify


def trace_directions(locks, cameras):
    return np.array(
        [
            cameras[l["trace"]["view"]]["toward_camera"]
            if l.get("trace")
            else [0, 0, 0]
            for l in locks
        ]
    )


def guide_motion_plate(folder, case, pose, curves, locks, surface):
    from ..metahuman.scan_portraits import camera_frame
    from .cameras import axes

    floor = Path(case["floor"])
    source = floor / "renders/full/overcast" / pose / "front.png"
    im = Image.open(source).convert("RGBA")
    plate = Image.new("RGB", im.size, (204, 204, 204))
    plate.paste(im, mask=im.getchannel("A"))
    center, width = camera_frame(floor)
    basis, toward = axes(0)
    matrix = basis * im.width / width
    cam = dict(
        projection=np.c_[matrix, np.array(im.size) * 0.5 - matrix @ center],
        toward_camera=toward,
    )
    _, depth = surface.raster(cam, (0, 0, *im.size))
    marked = plate.copy()
    pen = ImageDraw.Draw(marked)
    for points, lock in zip(curves, locks, strict=True):
        uv = project(cam, points)
        pix = np.rint(uv).astype(int).clip(0, np.array(im.size) - 1)
        visible = points @ toward >= depth[pix[:, 1], pix[:, 0]] - 0.0001
        for j in np.flatnonzero(visible[:-1] & visible[1:]):
            pen.line(
                [tuple(p) for p in uv[j : j + 2]],
                fill=(236, 153, 66) if lock.get("trace") else (47, 198, 176),
                width=2,
            )
    both = Image.new("RGB", (im.width * 2, im.height), (204, 204, 204))
    both.paste(plate)
    both.paste(marked, (im.width, 0))
    both.save(folder / "motion" / (pose + "-guides.png"))


def posed_guides(folder, *, plates=False):
    """Check every editable guide against each complete native posed head including both pinnae."""
    import tempfile
    from ..strand_binding import frame, rooted, transport
    from ..strand_clearance import Probe
    from .fitting import qualify

    folder = Path(folder)
    case = json.loads((folder / "case.json").read_text())
    report = json.loads((folder / "motion/replay.json").read_text())
    doc = json.loads((folder / "locks.json").read_text())
    locks = doc["locks"]
    host = np.asarray([l["_HOST"] for l in locks])
    bind = np.asarray([l["_BIND"] for l in locks])
    curves = np.array([spline_samples(l) for l in locks])
    probe = Probe(Path(tempfile.gettempdir()) / "workbench-clearance")
    proofs = {}
    with np.load(case["rest"]) as g:
        for pose in ("head-turn-35", "speech", "blink"):
            if pose not in report["poses"]:
                raise ValueError("Missing native replay pose: " + pose)
            file = Path(case["floor"]) / "poses" / (pose + ".npz")
            with np.load(file) as archive:
                skin = archive["head"]
            p = transport(curves, host, bind, g["xyz"], skin, g["triangles"])
            delta = np.linalg.norm(
                p[:, 0] - rooted(skin, g["triangles"], host, bind), axis=1
            )
            toward = trace_directions(
                locks, json.loads((folder / "cameras.json").read_text())
            )
            tri = g["triangles"][host]
            rotations = frame(g["xyz"][tri]).transpose(0, 2, 1) @ frame(skin[tri])
            surface = Mesh(skin, g["triangles"])
            if plates:
                guide_motion_plate(folder, case, pose, p, locks, surface)
            witness = exterior_witness(
                surface, np.einsum("ni,nij->nj", toward, rotations)
            )
            _, raw = qualify(probe, p, host, skin, g["triangles"])
            bad, stats = qualify(probe, p, host, skin, g["triangles"], witness)
            stats["exterior_ray_certificates"] = (
                raw["interior_stations"] - stats["interior_stations"]
            )
            proofs[pose] = dict(
                **stats,
                detached_roots=int((delta > 0.000001).sum()),
                max_root_um=float(delta.max() * 1e6),
                affected_guides=[locks[i]["lock_id"] for i in np.flatnonzero(bad)],
                pose_sha256=digest(file),
            )
    result = dict(
        scope="editable guide cubics",
        native_runtime=report["version"],
        dna_sha256=digest(case["dna"]),
        locks_sha256=digest(folder / "locks.json"),
        poses=proofs,
    )
    save_json(folder / "motion/guide-clearance.json", result)
    return result


def seat_posed_traces(locks, cams, case, rest):
    """Fit only the contacting part of a photographed wisp in its binding frame."""
    import tempfile
    from ..skin_transfer import cast
    from ..strand_binding import frame, rooted
    from ..strand_clearance import Probe, check
    from .envelopes import signed_stations

    probe = Probe(Path(tempfile.gettempdir()) / "workbench-clearance")
    skins = [rest.xyz]
    with np.load(case["native_poses"]) as poses:
        skins.extend(poses[name] for name in poses)
    targets = [Mesh(v, rest.tri) for v in skins]
    original = {}
    for lock in locks:
        if not lock.get("trace"):
            continue
        p = np.array(lock["points_m"])
        original[lock["lock_id"]] = p.copy()
        host = np.array([lock["_HOST"]])
        bind = np.array([lock["_BIND"]])
        tri = rest.tri[host]
        view = np.asarray(cams[lock["trace"]["view"]]["toward_camera"])
        for _ in range(8):
            curve = spline_samples(lock)
            shift = np.zeros(len(p))
            for mesh in targets:
                rot = frame(rest.xyz[tri])[0].T @ frame(mesh.xyz[tri])[0]
                direction = view @ rot
                moved = (
                    rooted(mesh.xyz, rest.tri, host, bind)[0] + (curve - curve[0]) @ rot
                )
                bad, _ = check(
                    probe,
                    moved[None],
                    np.full((1, len(curve)), 0.00002),
                    host,
                    mesh.xyz,
                    rest.tri,
                )
                signed = signed_stations(probe, moved[None], mesh.xyz, rest.tri)
                signed = exterior_witness(mesh, [direction])(moved[None], signed)[0]
                stations = np.flatnonzero((signed[1:] < -0.00005) | bad[0]) + 1
                if not len(stations):
                    continue
                delta = np.tile(direction, (len(stations), 1))
                hit, _, ray = cast(mesh.scene, moved[stations] + 0.5 * delta, -delta)
                required = np.where(
                    hit >= 0, np.maximum(0.00035, 0.5 - ray + 0.00065), 0.00035
                )
                if required.max() > 0.018:
                    raise ValueError(
                        f"Trace {lock['lock_id']} would leave its source by over 18 mm"
                    )
                centers = stations * (len(p) - 1) / (len(curve) - 1)
                influence = np.exp(
                    -0.5 * ((np.arange(len(p))[:, None] - centers) / 1.1) ** 2
                )
                shift = np.maximum(shift, (influence * required * 1.18).max(1))
            if not shift.any():
                break
            shift[0] = 0
            p += shift[:, None] * view
            lock["points_m"] = p.tolist()
    return {
        l["lock_id"]: float(
            np.max(
                np.linalg.norm(np.array(l["points_m"]) - original[l["lock_id"]], axis=1)
            )
            * 1000
        )
        for l in locks
        if l["lock_id"] in original
    }


def finish(folder, *, active=False):
    folder = Path(folder)
    if active:
        from .edits import read_state

        doc, labels, _ = read_state(folder)
    else:
        doc = json.loads((folder / "measured-guides.json").read_text())
        labels = np.load(folder / "measured-labels.npy")
    if (
        digest(folder / "geometry.npz")
        != doc["decomposition"]["inputs"]["geometry_sha256"]
    ):
        raise ValueError("Measured guides refer to another geometry")
    cams = json.loads((folder / "cameras.json").read_text())
    case = json.loads((folder / "case.json").read_text())
    with np.load(folder / "geometry.npz") as g:
        skin = Mesh(g["xyz"], g["triangles"])
        surface = Surface(skin.xyz, skin.tri)
        depths = {}
        for lock in doc["locks"]:
            fair_lock(lock, [])
            trace = lock.get("trace")
            if trace:
                import tempfile
                from ..strand_clearance import Probe
                from .fitting import qualify

                name = trace["view"]
                cam = cams[name]
                probe = Probe(Path(tempfile.gettempdir()) / "workbench-clearance")
                p = spline_samples(lock)[None]
                host = np.array([lock["_HOST"]])
                witness = exterior_witness(skin, [cam["toward_camera"]])
                bad, _ = qualify(probe, p, host, skin.xyz, skin.tri, witness)
                if not bad.any():
                    continue
                if name not in depths:
                    box = (0, 0, *cam["size"])
                    depths[name] = (skin.raster(cam, box)[1], box)
                _clear_visible_surface(lock, cam, *depths[name])
        witness = exterior_witness(skin, trace_directions(doc["locks"], cams))
        doc["wire_clearance"] = qualify_wires(doc["locks"], surface, witness)
        # Collision seating can change near-station curvature at the apex of a
        # short ribbon. Fair only the affected lock, parametrized by arc length.
        from .refinement import bends

        for lock in doc["locks"]:
            if max(bends(lock["points_m"])[0]) > 70:
                fair_lock(lock, [])
        motion_shift = seat_posed_traces(doc["locks"], cams, case, skin)
        doc["wire_clearance"] = qualify_wires(doc["locks"], surface, witness)
        proof = prove_geometry(
            doc,
            g,
            exterior=lambda group: exterior_witness(
                skin, trace_directions(group, cams)
            ),
        )
        curv = curvature(doc["locks"])
        # Compare exposed sections on the photograph in its original grid.
        plates = []
        for name in case["training_views"]:
            im = Image.open(case["references"][name]).convert("RGB")
            layer = im.copy()
            pen = ImageDraw.Draw(layer)
            cam = cams[name]
            if name not in depths:
                box = (0, 0, *cam["size"])
                depths[name] = (skin.raster(cam, box)[1], box)
            depth, _ = depths[name]
            for lock in doc["locks"]:
                p = spline_samples(lock)
                line = project(cam, p)
                uv = np.rint(line).astype(int).clip(0, np.array(depth.shape[::-1]) - 1)
                visible = p @ cam["toward_camera"] >= depth[uv[:, 1], uv[:, 0]] - 0.0001
                for j in np.flatnonzero(visible[1:] & visible[:-1]):
                    pen.line(
                        [tuple(x) for x in line[j : j + 2]],
                        fill=(255, 159, 66) if lock.get("trace") else (43, 203, 190),
                        width=2,
                    )
            layer.thumbnail((280, 280))
            plates.append(layer)
        sheet = Image.new("RGB", (len(plates) * 280, 280), (36, 37, 40))
        for i, plate in enumerate(plates):
            sheet.paste(plate, (280 * i, 0))
        sheet.save(folder / "guide-wires.png")
        source_pack = Path(case["references"]["face"]).parent.parent
        marks = json.loads((source_pack / "normalization.json").read_text())["views"][
            "front"
        ]["after"]
        bands = forehead_bands(
            doc["locks"],
            cams["face"],
            depths["face"][0],
            np.array(Image.open(folder / "refs/face_mask.png")) > 0,
            marks,
        )
    payload = io.BytesIO()
    np.save(payload, labels, allow_pickle=False)
    atomic(folder / doc["face_labels"], payload.getvalue())
    save_json(folder / "locks.json", doc)
    report = dict(
        geometry=proof,
        curvature=curv,
        forehead=bands,
        motion_trace_adjustment_mm=motion_shift,
        locks_sha256=digest(folder / "locks.json"),
    )
    save_json(folder / "guide-measurement.json", report)
    return report
