"""Reconstruct an observed lock across native photographs and test it against the scalp."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.optimize import minimize

from ..likeness_audit.audit import digest, read, save
from .projection import Mesh, project


def reconstruct(observed, cameras, depths):
    """Triangulate landmarks, fair their depth, and enforce visibility of the visible shaft."""
    P = np.array([c["projection"] for c in cameras])
    dots = np.array([c["toward_camera"] for c in cameras])
    observations = np.asarray(observed, float)
    n = observations.shape[1]
    if n < 4 or observations.shape != (len(cameras), n, 2) or len(cameras) < 2:
        raise ValueError(
            "A section needs ordered corresponding samples in at least two views"
        )
    if not np.isfinite(observations).all() or np.any(
        np.linalg.norm(np.diff(observations, axis=1), axis=2) < 1
    ):
        raise ValueError(
            "The marked shaft requires distinct finite photographic samples"
        )
    fit, _, rank, _ = np.linalg.lstsq(
        P[:, :, :3].reshape(-1, 3),
        (observations - P[:, None, :, 3]).transpose(0, 2, 1).reshape(-1, n),
        rcond=None,
    )
    if rank != 3:
        raise ValueError("Coincident cameras cannot recover a strand in depth")

    # Parameterize in millimetres to condition the contact term for the optimizer.
    def projection(mm):
        q = mm.reshape(n, 3) / 1000
        return q, q @ P[:, :, :3].transpose(0, 2, 1) + P[:, None, :, 3]

    def clearance(mm):
        q, pix = projection(mm)
        gaps = []
        for i, depth in enumerate(depths):
            near = map_coordinates(
                depth, pix[i, :, ::-1].T, order=1, mode="constant", cval=-1
            )
            gaps.append(1000 * (q @ dots[i] - near) - 2)
        return np.concatenate(gaps)

    def objective(mm):
        q, pix = projection(mm)
        terms = [(pix - observations).ravel()]
        # The samples follow the same lock but have unequal projected spacing.
        ds = np.linalg.norm(np.diff(observations, axis=1), axis=2).mean(0)
        tangent = np.diff(q, axis=0) / np.maximum(ds[:, None], 1)
        terms.append((26000 * np.diff(tangent, axis=0)).ravel())
        return np.square(np.concatenate(terms)).mean()

    solution = minimize(
        objective,
        1000 * fit.T.ravel(),
        method="SLSQP",
        constraints=[dict(type="ineq", fun=clearance)],
        options=dict(maxiter=180, ftol=1e-6),
    )
    if not solution.success or clearance(solution.x).min() < -0.02:
        raise ValueError("No skin-clear reconstruction converged for the traced shaft")
    return solution.x.reshape(n, 3) / 1000, fit.T


def section_density(image, observed, stations, radius_px):
    """Measure transverse dark shafts against the adjacent photographed skin."""
    center = PchipInterpolator(stations, observed)(np.linspace(0, stations[-1], 40))
    tangent = np.gradient(center, axis=0)
    lateral = tangent[:, [1, 0]] * [1, -1]
    lateral /= np.maximum(np.linalg.norm(lateral, axis=1, keepdims=True), 1e-9)
    x = np.arange(-radius_px, radius_px + 1)
    samples = center[:, None] + x[None, :, None] * lateral[:, None]
    red = map_coordinates(
        np.asarray(image.convert("RGB"), dtype=float)[:, :, 0],
        samples.reshape(-1, 2).T[::-1],
        order=1,
        mode="nearest",
    ).reshape(len(center), -1)
    skin = np.percentile(red, 89, axis=1, keepdims=True)
    alpha = np.clip(((skin - red) / np.maximum(skin - 27, 24) - 0.10) / 0.90, 0, 0.96)
    mass = -np.log1p(-alpha)
    return x, lateral, gaussian_filter1d(mass, 1.1, axis=0)


def fit(case, folder, tracing, *, install=False):
    folder, tracing = Path(folder), Path(tracing)
    spec, doc = read(case), read(tracing)
    cams = read(spec["cameras"])
    views = list(doc["observations"])
    labels = ["face" if v == "front" else v for v in views]
    cameras = [cams[k] for k in labels]
    paths = [Path(spec["pack"]) / "normalized" / (v + ".png") for v in views]
    if any(
        digest(p) != doc["photo_sha256"][v] for v, p in zip(views, paths, strict=True)
    ):
        raise ValueError("Lock observations differ from registered photographs")
    with np.load(folder / "geometry.npz") as g:
        mesh = Mesh(g["xyz"], g["triangles"])
    depths = []
    for c, path in zip(cameras, paths, strict=True):
        with Image.open(path) as image:
            depth = mesh.raster(c, (0, 0, *image.size))[1]
        depths.append(np.where(np.isfinite(depth), depth, -1).astype("f8"))
    obs = np.array([doc["observations"][v] for v in views], float)
    q, unconstrained = reconstruct(obs, cameras, depths)
    out = folder / "traced-section"
    out.mkdir(exist_ok=True)
    report = {}
    for i, (v, c, path) in enumerate(zip(views, cameras, paths, strict=True)):
        xy = project(c, q)
        initial = project(c, unconstrained)
        near = map_coordinates(depths[i], initial.T[::-1], order=1)
        separation = unconstrained @ c["toward_camera"] - near
        image = Image.open(path).convert("RGB")
        pen = ImageDraw.Draw(image)
        for points, color in ((obs[i], "#f49438"), (xy, "#25c1db")):
            pen.line([tuple(p) for p in points], fill=color, width=2)
        image.save(out / (v + ".png"))
        report[v] = dict(
            constrained_landmark_error_px=np.linalg.norm(xy - obs[i], axis=1).tolist(),
            unconstrained_skin_depth_mm=(1000 * separation).tolist(),
        )
    with np.load(folder / "follicles.npz") as f:
        data = dict(f)
    with np.load(folder / "fiber-metadata.npz") as f:
        meta = dict(f)
    guides = data["guides"].copy()
    end = guides.shape[1] // 2
    delta = guides[:, 3:end] - q[0]
    hit = np.linalg.norm(delta, axis=2)
    j = hit.argmin(1) + 3
    dist = hit.min(1)
    occupied = np.bincount(data["family"], minlength=len(guides)) > 0
    families = np.flatnonzero((dist < 0.018) & (meta["Guides_layer"] == 1) & occupied)
    if not len(families):
        raise ValueError("No rooted main lock reaches the observed proximal section")
    lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    t = np.linspace(0, 1, 40)
    curve = PchipInterpolator(lengths, q)(lengths[-1] * t)
    count = np.bincount(data["family"], minlength=len(guides))
    source = cameras[0]
    inv = np.linalg.pinv(np.asarray(source["projection"])[:, :3])
    scale = source["pixel_scale_per_m"]
    with Image.open(paths[0]) as im:
        x, side, mass = section_density(
            im, obs[0], lengths, max(4, round(0.0075 * scale))
        )
    side_world = side @ inv.T
    total = mass.sum(1)
    cdf = np.cumsum(mass, axis=1) / np.maximum(total[:, None], 1e-8)
    order = np.argsort(project(source, guides[families, j[families]]) @ side[0])
    families = families[order]
    sizes = count[families]
    ranks = (np.cumsum(sizes) - sizes / 2) / max(1, sizes.sum())
    # Optical depth is additive for coarse physical shafts at native resolution.
    # Unrepresented pigment has already been excluded by the bare-skin pedestal.
    selected = np.isin(data["family"], families)
    width = 2 * np.median(data["root_radius"][selected]) * scale
    survival = np.minimum.accumulate(np.clip(total / (width * sizes.sum()), 0, 1))
    rng = np.random.default_rng(571)
    for k, rank in zip(families, ranks, strict=True):
        proximal = guides[k, : j[k] + 1]
        # Keep a band of rooted locks. Carry their local offset into the marked
        # centreline, converging to independently staggered distal endpoints.
        offset = proximal[-1] - curve[0]
        transverse = np.array(
            [np.interp(rank, row, x) if row[-1] > 0 else 0 for row in cdf]
        )
        spread = gaussian_filter1d(transverse, 1.7)[:, None] * side_world
        distal = (
            curve
            + offset * np.exp(-6 * t[:, None])
            + spread * (1 - np.exp(-6 * t[:, None]))
        )
        seg = np.vstack((proximal, distal[1:]))
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))]
        guides[k] = np.column_stack(
            [np.interp(np.linspace(0, arc[-1], guides.shape[1]), arc, s) for s in seg.T]
        )
        fibers = np.flatnonzero(data["family"] == k)
        quantile = rng.uniform(0, 1, len(fibers))
        last = np.clip((survival[:, None] >= quantile).sum(0) - 1, 0, len(t) - 1)
        # Convert visible-section distance to the complete root-to-tip arc.
        cutoff = arc[len(proximal) - 1 + last] / arc[-1]
        data["finish"][fibers] = np.minimum(data["finish"][fibers], cutoff)
    from .photo_fair import fair

    guides[families] = fair(guides[families])[0]
    np.savez(out / "proposal.npz", family=families, guides=guides[families], center=q)
    save(
        out / "section.json",
        dict(
            source_sha256=digest(tracing),
            views=report,
            families=len(families),
            follicles=int(np.isin(data["family"], families).sum()),
            optical_depth_by_station=total.tolist(),
            continuing_fraction=survival.tolist(),
            applied=install,
        ),
    )
    if install:
        data["guides"] = guides
        meta["Guides"] = guides
        np.savez(folder / "follicles.npz", **data)
        np.savez(folder / "fiber-metadata.npz", **meta)


def trial(case, control, destination, observations):
    """Recertify a local guide edit while retaining the control optics and unrelated roots."""
    import shutil
    from ..metahuman.photo_pass import native
    from .photo_pass import physical_correction
    from .photo_pigment import match_control
    from .photo_release import release
    from .export import export

    base, out = Path(control).resolve(), Path(destination).resolve()
    if base == out or base.is_relative_to(out):
        raise ValueError("The section trial needs a separate destination")
    out.mkdir(parents=True, exist_ok=True)
    for name in (
        "geometry.npz",
        "native-poses.npz",
        "follicles.npz",
        "fiber-metadata.npz",
        "photo-admission.npy",
        "case.json",
        "groom-contract.json",
        "appearance-calibration.json",
        "portrait-cameras.json",
        "locks.json",
        "photo-guides.npz",
        "root-shadow.png",
    ):
        shutil.copy2(base / name, out / name)
    shutil.copytree(base / "scalp-lookdev", out / "scalp-lookdev", dirs_exist_ok=True)
    config = read(out / "case.json")
    config.update(
        rest=str(out / "geometry.npz"),
        native_poses=str(out / "native-poses.npz"),
        groom_contract=str(out / "groom-contract.json"),
    )
    save(out / "case.json", config)
    fit(case, out, observations, install=True)
    target = out / "traced-section/observations.json"
    if Path(observations).resolve() != target.resolve():
        shutil.copy2(observations, target)
    with (
        np.load(out / "follicles.npz") as f,
        np.load(out / "traced-section/proposal.npz") as p,
    ):
        changed = np.isin(f["family"], p["family"])
    # The previous visibility decision only applies to the old position.
    # Preserve it outside the edit, and measure the rebuilt section on a native matte.
    np.save(
        out / "photo-admission.npy", np.load(base / "photo-admission.npy") | changed
    )
    expr = "from workbench.hair_author.photo_nodes import synthesize; synthesize(sys.argv[-1],seat={})"
    native(expr.format(False), [out], out)
    physical_correction(out)
    native(expr.format(True), [out], out)
    release(out)
    match_control(base, out)
    export(out)
    native(
        "from workbench.hair_author.photo_release import reopen;reopen(sys.argv[-1],materials=True)",
        [out],
        out,
    )
    mask = np.load(out / "native-admission.npz")["mask"]
    save(
        out / "section-trial.json",
        dict(
            control=str(base),
            traced=int(changed.sum()),
            retained=int((changed & mask).sum()),
            observations_sha256=digest(observations),
        ),
    )


def compare(case, control, folder, observations):
    """Compare the same native pixels before and after restoring the observed forelock."""
    import cv2
    from ..likeness_audit.audit import VIEWS
    from ..likeness_audit.features import rgb

    spec, tracing = read(case), read(observations)
    cams = read(spec["cameras"])
    folder, control = Path(folder), Path(control)
    results = {}
    for view, coords in tracing["observations"].items():
        curve = np.asarray(coords, dtype="i4")
        filename = VIEWS[view] + ".png"
        original = Path(spec["pack"]) / "normalized" / (view + ".png")
        if digest(original) != tracing["photo_sha256"][view]:
            raise ValueError("Section source does not match the measured trace")
        images = [
            rgb(p)
            for p in (
                original,
                control / "overcast" / filename,
                folder / "overcast" / filename,
            )
        ]
        scale = cams["face" if view == "front" else view]["pixel_scale_per_m"]
        radius = round(scale * 0.0075)
        mask = np.zeros(images[0].shape[:2], "u1")
        cv2.polylines(mask, [curve], False, 1, 2 * radius + 1)
        chosen = mask.astype(bool)
        before, after = [
            float(np.abs(a[chosen].astype("f4") - images[0][chosen]).mean())
            for a in images[1:]
        ]
        lo = np.maximum(0, curve.min(0) - 2 * radius)
        hi = np.minimum(images[0].shape[1::-1], curve.max(0) + 2 * radius + 1)
        strip = np.concatenate(
            [a[lo[1] : hi[1], lo[0] : hi[0]] for a in images], axis=1
        )
        Image.fromarray(strip).save(
            folder / "traced-section" / (view + "-comparison.png")
        )
        results[view] = dict(
            original_sha256=digest(original),
            initial_mae=before,
            final_mae=after,
            measured_pixels=int(chosen.sum()),
            native_box=[*lo.tolist(), *hi.tolist()],
        )
    save(folder / "traced-section/comparison.json", results)
