"""Build independent wet ribbon families on a registered sculpt, with surface-bound roots."""

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ..strand_binding import unit
from ..tripo_workflow import packs
from .finalist_relief import photographed_flow, ridges
from .projection import Mesh, project
from .scalp_coverage import undercoat


def author(root, sublocks=20, shafts=43):
    root = Path(root)
    cfg = packs.read(root / "case.json")
    src = Path(cfg["bakeoff"])
    floor = Path(cfg["floor"])
    dst = root / "ridge"
    dst.mkdir(exist_ok=True)
    if (
        cfg.get("rebind_previous")
        or packs.sha(src / "hair-cage-v2.glb") != cfg["cage_sha"]
    ):
        raise ValueError("Ribbon guides require the pinned new sculpt")
    rng = np.random.default_rng(78134)
    with np.load(floor / "lookdev/surface.npz") as disk:
        mesh = Mesh(disk["xyz"], disk["triangles"])
    with np.load(src / "cage/carved/geometry.npz") as disk:
        hair, tri = disk["hair_xyz"], disk["hair_tri"]
    lm = np.load(floor / "scan-landmarks.npz")
    cams = packs.read(root / "studio-cameras.json")
    center = np.array([-0.027, 0, 0.146])
    skin, peaks, relief = ridges(hair[::3], center)
    flow, confidence = photographed_flow(root, src, Path(cfg["pack"]), hair, tri, skin)
    from .ribbon_traces import recover

    traces = packs.read(cfg["crest_traces"])
    if traces["source_sha256"] != cfg["cage_sha"]:
        raise ValueError("Lock traces belong to a different clay sculpt")
    trace_cameras = packs.read(src / "cage/carved/cameras.json")
    guides = recover(traces, trace_cameras, hair, tri, skin, peaks, flow, confidence)
    from scipy.interpolate import PchipInterpolator

    from .finalist_locks import triangulate

    # The long foreground wisps are free of the clay mannequin. Recover their depth
    # from the two photographed projections and seat their middle arc on the new crest.
    fringe = []
    for observed in packs.read(cfg["lock_traces"]):
        if not observed["over_forehead"]:
            continue
        line = triangulate(cams, observed["views"])
        arc = np.r_[0, np.linalg.norm(np.diff(line, axis=0), axis=1).cumsum()]
        u = np.linspace(0, 1, guides.shape[1])
        line = PchipInterpolator(arc / arc[-1], line)(u)
        d, ii = cKDTree(peaks).query(line)
        line += (peaks[ii] - line) * (0.55 * np.exp(-((d / 0.013) ** 2)) * (1 - u**2))[
            :, None
        ]
        fringe.append(line)
    if fringe:
        guides = np.concatenate((guides, fringe))
    polished = cfg.get("scalp_contour_polish", False)
    if polished:
        from .contour_locks import (
            style_guides,
            ribbon_side,
            seat_nape,
            feather,
            profile_edges,
            scatter_margin_roots,
            fair_crown,
        )

        redirected = style_guides(
            guides, len(fringe), cams["right"], lm["ear_outer_helix_r"]
        )
        region = cfg.get("crown_fairing")
        faired = (
            fair_crown(guides, cams[region["view"]], region["box_px"]) if region else []
        )
    count = len(guides)
    angles = np.arctan2(guides[:, -1, 1] - center[1], guides[:, -1, 0] - center[0])
    faces = mesh.xyz[mesh.tri]
    centers = faces.mean(1)
    normal = unit(np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]))
    rays = unit(centers - center)
    yaw = np.arctan2(rays[:, 1], rays[:, 0])
    minimum = 0.048 + 0.1215 * np.clip((np.cos(yaw) + 0.40) / 1.32, 0, 1)
    allowed = (
        (centers[:, 2] > minimum)
        & ((normal * rays).sum(1) > 0.03)
        & (abs(centers[:, 1]) < 0.108)
    )
    for key in ("crv_ear_outer_helix_l", "ear_outer_helix_r"):
        pts = lm[key]
        lo, hi = pts.min(0), pts.max(0)
        allowed &= ~(
            (centers[:, 1] * pts[:, 1].mean() > 0)
            & (centers[:, 0] > lo[0] - 0.003)
            & (centers[:, 0] < hi[0] + 0.003)
            & (centers[:, 2] < hi[2] + 0.005)
        )
    import cv2
    from PIL import Image

    target = np.array(Image.open(src / "cage/carved/refs/front_mask.png").convert("L"))
    x, y = (
        project(cams["front"], centers)
        .round()
        .astype(int)
        .clip(0, np.array(target.shape[::-1]) - 1)
        .T
    )
    inner_forehead = (centers[:, 0] > 0.032) & (np.abs(centers[:, 1]) < 0.064)
    edge = cv2.dilate(target, np.ones((7, 7), "u1"))
    allowed &= ~inner_forehead | (edge[y, x] > 0)
    candidates = np.flatnonzero(allowed)
    tree = cKDTree(centers[candidates])
    station = np.linspace(0, 1, guides.shape[1])
    count_sub = count * sublocks
    parent = np.repeat(np.arange(count), sublocks)
    # Order sub-ribbons across each macro crest; individual shafts converge around
    # their own centreline, retaining the space between neighbouring sub-ribbons.
    ordinal = np.tile(np.arange(sublocks) - (sublocks - 1) / 2, count)
    spread = rng.uniform(0.00085, 0.00145, count)[parent]
    phase = rng.uniform(-np.pi, np.pi, count_sub)
    q = guides[parent]
    out = unit(q - center)
    side = unit(np.cross(out, unit(np.gradient(q, axis=1))))
    if polished:
        side = ribbon_side(q, center)
    across = ordinal[:, None] * spread[:, None] * (
        1 - 0.70 * station**1.5
    ) + 0.0015 * np.sin(phase[:, None] + station * 4.4)
    height = 0.0013 * np.cos(phase[:, None] + station * 3.8)
    rails = q + side * across[:, :, None] + out * height[:, :, None]
    if polished and fringe:
        # Leave isolated photo wisps at cheek level. The body of the adjoining
        # temple fall follows the upper-helix sweep.
        for family in range(count - len(fringe), count):
            if family == redirected:
                continue
            ids = np.flatnonzero(parent == family)
            stream = ids[(np.arange(len(ids)) % 5) != 0]
            t = np.clip((station - 0.24) / 0.55, 0, 1)
            steer = (t * t * (3 - 2 * t))[None, :, None]
            rails[stream] += steer * (guides[redirected] - guides[family])[None]
    u = station[None, :]
    taper = u * u * (3 - 2 * u)
    radius = rng.uniform(0.00060, 0.00180, count_sub)
    cohesion = rng.uniform(0.90, 0.96, count_sub)
    end = rng.uniform(0.72, 1.0, count_sub)
    if fringe:
        end[parent >= count - len(fringe)] = rng.uniform(
            0.88, 1, len(end[parent >= count - len(fringe)])
        )

    def sample(paths, frac):
        sample_at = np.clip(frac * (paths.shape[1] - 1), 0, paths.shape[1] - 1)
        lo = np.minimum(sample_at.astype(int), paths.shape[1] - 2)
        portion = (sample_at - lo)[:, :, None]
        row = np.arange(len(paths))[:, None]
        return paths[row, lo] * (1 - portion) + paths[row, lo + 1] * portion

    areas = np.linalg.norm(
        np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]), axis=1
    )

    def bind(query):
        # Projecting outside the permitted scalp onto its nearest triangle edge
        # stacks whole locks on the same line. Sample actual scalp area near each
        # guide instead, then grow the fibre into the measured shaft direction.
        dist, nearest = tree.query(query, k=min(48, len(candidates)))
        ids = candidates[nearest]
        excess = dist**2 - dist[:, :1] ** 2
        prob = areas[ids] * np.exp(-excess / (2 * 0.0055**2))
        roll = rng.random(len(query)) * prob.sum(1)
        h = ids[
            np.arange(len(ids)),
            (prob.cumsum(1) < roll[:, None]).sum(1).clip(0, ids.shape[1] - 1),
        ]
        weights = rng.dirichlet([1.0, 1.0, 1.0], len(h))
        return h, np.einsum("ij,ijk->ik", weights, faces[h]), weights

    bundle = np.arange(count_sub).repeat(shafts)

    def shafts_on_rails(bundle):
        n = len(bundle)
        starts = 0.42 * rng.beta(0.95, 2.4, n)
        stop = np.clip(end[bundle] + rng.normal(0, 0.014, n), 0.62, 1)
        frac = starts[:, None] + (stop - starts)[:, None] * u
        axis = sample(rails[bundle], frac)
        radial = unit(axis - center)
        lateral = unit(np.cross(radial, unit(np.gradient(axis, axis=1))))
        if polished:
            lateral = ribbon_side(axis, center)
        theta = rng.uniform(0, np.pi * 2, n)
        free = radius[bundle] * np.sqrt(rng.random(n))
        offset = (
            np.cos(theta)[:, None, None] * lateral
            + 0.38 * np.sin(theta)[:, None, None] * radial
        ) * free[:, None, None]
        line = axis + offset
        h, roots, bc = bind(line[:, 0])
        entry = roots - line[:, 0]
        line += entry[:, None] * ((1 - u) ** 4.3)[:, :, None]
        line += radial * (0.0012 * np.sin(np.pi * u) * np.exp(-4 * u))[:, :, None]
        line[:, 0] = roots
        return line, h, bc, -offset * cohesion[bundle, None, None] * taper[:, :, None]

    size = len(bundle)
    pos = np.empty((size, len(station), 3), "f4")
    clump = np.empty_like(pos)
    hosts = np.empty(size, "i4")
    bc = np.empty((size, 3), "f4")
    for ids in np.array_split(np.arange(size), 12):
        pos[ids], hosts[ids], bc[ids], clump[ids] = shafts_on_rails(bundle[ids])
    # Sparse arcing hero fibres rise away from the common shell then return to it.
    main_fly = np.zeros(size, bool)
    rows = rng.choice(
        np.flatnonzero(pos[:, 0, 2] > np.median(pos[:, 0, 2])),
        84 if polished else 520,
        replace=False,
    )
    if polished:
        from scipy.ndimage import gaussian_filter1d

        smoothed = gaussian_filter1d(pos[rows], 1.9, axis=1, mode="nearest")
        smoothed += (pos[rows, :1] - smoothed[:, :1]) * (1 - u[:, :, None]) ** 3
        pos[rows] = smoothed
    main_fly[rows] = True
    pos[rows] += (
        unit(pos[rows] - center)
        * rng.uniform(0.005, 0.011 if polished else 0.018, (len(rows), 1, 1))
        * np.sin(np.pi * u)[:, :, None] ** 1.1
    )
    # Sparse nape ribbons curl as a group. Preserve distinct bundle labels to the tips.
    order = np.argsort(rails[:, -1, 2] + np.maximum(0, rails[:, -1, 0] + 0.06))
    chosen = []
    for i in order:
        if (
            not chosen
            or np.linalg.norm(rails[chosen, -1] - rails[i, -1], axis=1).min() > 0.006
        ):
            chosen.append(i)
        if len(chosen) == 28:
            break
    # Extend the selected locks to the measured nape envelope in the rear camera.
    # The inside of each J bends sideways, then returns upward just at its tip.
    cam = cams["back"]
    matrix = np.asarray(cam["projection"])[:, :3]
    inverse = np.linalg.pinv(matrix)
    back_mask = (
        np.asarray(Image.open(src / "cage/carved/refs/back_mask.png").convert("L"))
        > 127
    )
    bottom = back_mask.shape[0] - 1 - np.argmax(back_mask[::-1], axis=0)
    target_x = np.linspace(
        np.quantile(np.where(back_mask)[1], 0.12),
        np.quantile(np.where(back_mask)[1], 0.88),
        len(chosen),
    )
    chosen = np.asarray(chosen)[np.argsort(project(cam, rails[chosen, -1])[:, 0])]
    for ribbon, x in zip(chosen, target_x, strict=True):
        ids = np.flatnonzero(bundle == ribbon)
        x += rng.uniform(-8, 8)
        y = np.median(bottom[int(x) - 3 : int(x) + 4]) + rng.uniform(-6, 8)
        tip = np.array([x, y])
        final = project(cam, pos[ids, -1])
        offset = tip - final.mean(0)
        tau = np.clip((station - 0.52) / 0.48, 0, 1)
        ease = tau**2 * (3 - 2 * tau)
        side = 1 if rng.random() < 0.5 else -1
        loop = np.stack(
            [side * 20 * np.sin(np.pi * tau) ** 2, 15 * np.sin(np.pi * tau) ** 2],
            axis=1,
        )
        pixel_shift = offset[None, None, :] * ease[None, :, None] + loop[None]
        pixel_shift = (
            pixel_shift
            + ((final.mean(0) - final) * 0.86)[:, None, :] * ease[None, :, None]
        )
        pos[ids] += pixel_shift @ inverse.T
        pos[ids] += (
            unit(pos[ids] - center) * (0.0025 * np.sin(np.pi * tau))[None, :, None]
        )
        # Shafts stop independently along the hook. Collapsing every endpoint at
        # the same image coordinate leaves a blunt transverse cut on the neck.
        length = rng.uniform(0.90, 1.0, len(ids))[:, None] * station[None, :]
        pos[ids] = sample(pos[ids], length)
        clump[ids] = sample(clump[ids], length)
    # A clay crest may sit inside the photographic crown even after registration.
    # Lift only free posterior shafts, bounded by the measured photo envelope.
    lift_mm = cfg.get("posterior_crown_lift_mm", 0)
    if lift_mm:
        if not 0 <= lift_mm <= 7:
            raise ValueError("Posterior crown lift exceeds the approved 7 mm envelope")
        profile = cams["left"]
        width, height = profile["size"]
        matte = (
            np.asarray(Image.open(src / "cage/carved/refs/left_mask.png").convert("L"))
            > 127
        )
        edge = matte.argmax(0)
        for ids in np.array_split(np.arange(len(pos)), 12):
            xy = project(profile, pos[ids])
            cols = np.rint(xy[:, :, 0]).astype(int).clip(0, width - 1)
            posterior = np.clip((xy[:, :, 0] / width - 0.36) / 0.15, 0, 1)
            upper = np.clip((0.38 - xy[:, :, 1] / height) / 0.15, 0, 1)
            room = (xy[:, :, 1] - edge[cols]) / profile["pixel_scale_per_m"]
            height_m = (
                np.minimum(lift_mm / 1000, np.maximum(0, room))
                * posterior
                * upper
                * matte.any(0)[cols]
            )
            pos[ids, :, 2] += height_m * (1 - np.exp(-15 * station))[None, :]
    if polished:
        profiles = profile_edges(cams, src / "cage/carved/refs")
        strata = 0.29 + 0.69 * ((bundle * 0.61803398875) % 1)
        seat_nape(
            pos,
            mesh,
            lm["ear_outer_helix_r"],
            station,
            profiles=profiles,
            layers=strata,
        )
        scattered = scatter_margin_roots(
            pos, hosts, bc, mesh, cams["front"], target, rng
        )
    feather_rows = []
    raw = {"HairMain": (pos, hosts, bc, clump, bundle)}
    # Seed the part and nape directly on native triangles underneath the canopy.
    for name, selection, n in (
        ("BabyHairFront", centers[:, 0] > -0.058, 16500),
        ("BabyHairBack", centers[:, 0] <= -0.058, 32000),
    ):
        line, h, b, lock = undercoat(
            mesh,
            faces,
            np.flatnonzero(allowed & selection),
            center,
            guides,
            cams,
            src,
            rng,
            n,
            feather_hairline=True,
        )
        if polished and name == "BabyHairFront":
            feather_rows = feather(mesh, line, h, b, faces, cams["front"], target, rng)
        if name == "BabyHairBack":
            root_px = project(cam, line[:, 0])
            lateral = (root_px[:, 0] > target_x.min() - 32) & (
                root_px[:, 0] < target_x.max() + 32
            )
            depth_band = np.clip(
                (root_px[:, 1] - 0.58 * back_mask.shape[0])
                / (0.12 * back_mask.shape[0]),
                0,
                1,
            )
            fringe_rows = np.flatnonzero(lateral & (rng.random(n) < 0.78 * depth_band))
            xy = root_px[fringe_rows]
            nearest_hook = np.abs(xy[:, 0, None] - target_x[None, :]).argmin(1)
            hook_x = target_x[nearest_hook]
            target_y = bottom[hook_x.astype(int)]
            stop = rng.beta(2.6, 1.9, len(xy))
            span = np.minimum(
                (target_y - xy[:, 1]).clip(0) * stop, 0.048 * cam["pixel_scale_per_m"]
            )
            toward_x = (hook_x - xy[:, 0]) * 0.85 + rng.normal(0, 3, len(xy))
            s = station[None, :]
            sway = (
                11
                * np.sin(1.9 * np.pi * s + nearest_hook[:, None] * 1.8)
                * np.sin(np.pi * s)
            )
            arc = np.stack([toward_x[:, None] * s + sway, span[:, None] * s], axis=2)
            if polished:
                # End each small tuft on a shared curved rail. Stagger termination
                # along its arc instead of interpolating a different straight fan for each shaft.
                jitter = rng.normal(0, 1.4, len(xy))
                t = s * rng.uniform(0.84, 1.0, len(xy))[:, None]
                ease = t * t * (3 - 2 * t)
                sign = np.where(nearest_hook % 2, 1, -1)
                distance = np.clip(
                    target_y - xy[:, 1], 0, 0.050 * cam["pixel_scale_per_m"]
                )
                dx = (hook_x + jitter - xy[:, 0])[:, None] * ease
                dx += sign[:, None] * 17 * t**2 * (2 * t - 1)
                dy = distance[:, None] * (1.28 * t - 0.28 * t**2) - 19 * t**6
                arc = np.stack([dx, dy], axis=2)
            path = line[fringe_rows, :1] + arc @ inverse.T
            # Follow the posterior neck relief at the photographed depth; this
            # short transition is underneath the exposed three-tier canopy.
            screen = project(cam, path).round().astype(int)
            _, depth = mesh.raster(cam, (0, 0, *cam["size"]))
            col, row = np.moveaxis(screen.clip(0, np.asarray(cam["size"]) - 1), -1, 0)
            view_dir = np.asarray(cam["toward_camera"])
            shift = depth[row, col] - (path @ view_dir)
            valid = np.isfinite(shift)
            lift = np.where(
                valid, shift.clip(-0.03, 0.03) + 0.0025 * np.sin(np.pi * s), 0
            )
            path += lift[:, :, None] * view_dir * (1 - np.exp(-14 * s))[:, :, None]
            line[fringe_rows] = path
        if polished and name == "BabyHairBack":
            strata = 0.045 + 0.62 * ((h * 0.61803398875) % 1)
            seat_nape(
                line,
                mesh,
                lm["ear_outer_helix_r"],
                station,
                profiles=profiles,
                layers=strata,
            )
        if polished and name == "BabyHairBack" and cfg.get("nape_interior_traces"):
            from .contour_locks import fill_profile_locks

            interior_locks = fill_profile_locks(
                line, lock, mesh, cams, cfg["nape_interior_traces"], rng
            )
        raw[name] = (line, h, b, np.zeros_like(line), lock * sublocks)
    disk = {}
    recs = {}
    for name, (p, h, b, delta, labels) in raw.items():
        if name != "HairMain":
            stations = 10 if polished and name == "BabyHairBack" else 9
            short = np.rint(np.linspace(0, p.shape[1] - 1, stations)).astype(int)
            p, delta = p[:, short], delta[:, short]
        gauge_station = np.linspace(0, 1, p.shape[1])[None, :]
        n = len(p)
        rr = rng.uniform(42e-6, 58e-6, (n, 1))
        tip = rng.uniform(20e-6, 28e-6, (n, 1))
        if polished and name == "BabyHairFront":
            rr[feather_rows] *= 0.49
            tip[feather_rows] *= 0.33
        disk[name] = p.astype("f4")
        disk[name + "_clump"] = delta.astype("f4")
        for key in ("side", "out"):
            disk[name + "_" + key] = np.zeros_like(p, "f4")
        for key in ("phase", "wisp", "amplitude", "nape"):
            disk[name + "_" + key] = np.zeros(p.shape[:2], "f4")
        disk[name + "_host"] = h.astype("i4")
        disk[name + "_bind"] = np.c_[b[:, 1:], np.zeros(n)].astype("f4")
        disk[name + "_lock"] = labels.astype("i4")
        disk[name + "_radius"] = (rr + (tip - rr) * gauge_station**1.35).astype("f4")
        recs[name] = {
            "strands": n,
            "flyaways": int(main_fly.sum()) if name == "HairMain" else 0,
        }
    np.savez(dst / "input.npz", **disk)
    np.savez(
        dst / "guides.npz",
        points=guides,
        angle=angles,
        subribbons=rails,
        hook_subribbons=chosen,
        hero_fibre_indices=rows,
    )
    packs.write(
        dst / "construction.json",
        {
            "locks": count,
            "maximum_posterior_crown_lift_mm": lift_mm,
            "sub_bundles": sublocks,
            "sub_ribbons": count_sub,
            "groups": recs,
            "stations": len(station),
            "cage_sha256": cfg["cage_sha"],
            "crest_samples": len(peaks),
            "crest_median_mm": float(np.median(relief) * 1000),
            "flow_support_fraction": float(np.mean(confidence > 0.25)),
            "photo_views": 5,
            **(
                {"interior_nape_fibres": interior_locks}
                if polished and cfg.get("nape_interior_traces")
                else {}
            ),
            **(
                {
                    "redirected_temple_guide": int(redirected),
                    "faired_profile_guides": faired,
                    "photographic_hairline_roots": len(feather_rows),
                    "redistributed_primary_roots": scattered,
                }
                if polished
                else {}
            ),
            "nape_hooks": len(chosen),
            "tip_convergence": [float(cohesion.min()), float(cohesion.max())],
            "ribbon_radius_mm": (
                np.array([radius.min(), radius.max()]) * 1000
            ).tolist(),
            "root_radius_um": [42, 58],
            "tip_radius_um": [20, 28],
        },
    )
