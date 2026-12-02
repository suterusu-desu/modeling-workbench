"""Carry approved portrait strands and UV materials onto a new native MetaHuman rest."""

from pathlib import Path
from shutil import copy2

import numpy as np

from ..strand_binding import Surface, transport
from ..tripo_workflow import packs


def surfaces(root):
    cfg = packs.read(root / "case.json")
    prior = Path(cfg["previous"])
    old = Path(packs.read(prior / "case.json")["floor"])
    with (
        np.load(old / "lookdev/surface.npz") as a,
        np.load(Path(cfg["floor"]) / "lookdev/surface.npz") as b,
    ):
        va, ta, vb, tb = (a["xyz"], a["triangles"], b["xyz"], b["triangles"])

        # Compare the full set of vertex/UV corner pairs. Quad tessellation can choose a different diagonal.
        def mapping(data):
            return np.unique(
                np.column_stack(
                    (
                        data["triangles"].ravel(),
                        np.rint(data["uv"].reshape(-1, 2) * 1e6).astype(int),
                    )
                ),
                axis=0,
            )

        if va.shape != vb.shape or not np.array_equal(mapping(a), mapping(b)):
            raise ValueError("Portrait transfer needs the same indexed LOD0 UV layout")
    return prior, va, ta, vb, tb


def prepare(root):
    root = Path(root)
    cfg = packs.read(root / "case.json")
    floor = Path(cfg["floor"])
    prior, *_ = surfaces(root)
    # Fixed native photographic frame from the editable FBX, expressed in scan world.
    setup = packs.read(floor / "sculpt-photography.json")
    fixed = packs.read(floor / "photography-inspect/cameras.json")
    registration = packs.read(floor / "lookdev/registration.json")
    origin = np.array(registration["translation"])
    # In metric scan space, (anterior,lateral,up) maps to FBX (lateral,-anterior,up).
    into_fbx = np.array(registration["rotation"]).T @ np.array(
        [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    )
    camera_source = prior / "face-cameras.json"
    if not camera_source.is_file():
        camera_source = prior / "studio-cameras.json"
    cameras = packs.read(camera_source)
    audit = {}
    for view, cam in cameras.items():
        if view == "back":
            old_register = packs.read(
                Path(packs.read(prior / "case.json")["floor"])
                / "lookdev/registration.json"
            )
            transform = np.array(registration["rotation"]).T @ np.array(
                old_register["rotation"]
            )
            P = np.array(cam["projection"])
            basis = P[:, :3] @ transform.T
            shift = (
                P[:, 3]
                + P[:, :3] @ np.array(old_register["translation"])
                - basis @ origin
            )
            direction = np.array(cam["toward_camera"]) @ transform.T
            method = "Carried rear camera through rigid scan frames; posterior scale underconstrained"
        else:
            yaw, pitch = np.radians(setup["views"][view]["angles"])
            forward = np.array(
                [
                    np.sin(yaw) * np.cos(pitch),
                    -np.cos(yaw) * np.cos(pitch),
                    np.sin(pitch),
                ]
            )
            right = np.array([np.cos(yaw), np.sin(yaw), 0])
            screen = np.stack([right, -np.cross(forward, right)])
            scale = fixed[view]["px_per_m"]
            basis = scale * screen @ into_fbx.T
            shift = np.array(fixed[view]["translation_px"]) - basis @ origin
            direction = forward @ into_fbx.T
            method = "Camera fixed on the pre-rig eyes, nose and lip seal"
            cam["pixel_scale_per_m"] = scale
        cam.update(
            projection=np.column_stack([basis, shift]).tolist(),
            toward_camera=direction.tolist(),
            yaw_deg=float(np.degrees(np.arctan2(direction[1], direction[0]))),
            pitch_deg=float(np.degrees(np.arcsin(direction[2]))),
        )
        for key in ("outline_median_residual_px", "landmark_residual_px"):
            cam.pop(key, None)
        audit[view] = dict(
            method=method,
            fit_residual_px=fixed[view]["fit_residual_px"] if view in fixed else None,
            px_per_mm=cam["pixel_scale_per_m"] * 0.001,
            projection=cam["projection"],
        )
    packs.write(root / "studio-cameras.json", cameras)
    packs.write(root / "registration-audit.json", audit)
    dst = root / "lookdev"
    dst.mkdir(exist_ok=True)
    sources = {}
    for f in (prior / "lookdev").iterdir():
        if f.suffix in (".png", ".npy", ".json") and f.name not in (
            "transfer.json",
            "polish.json",
        ):
            copy2(f, dst / f.name)
            sources[f.name] = packs.sha(f)
    packs.write(
        dst / "transfer.json",
        dict(
            source=str(prior / "lookdev"),
            uv_corner_pairs_verified=True,
            source_files=sources,
        ),
    )
    packs.write(
        dst / "polish.json",
        dict(
            floor=cfg["dna_sha256"],
            method="Approved atlas in unchanged native UV coordinates",
            neck_transition="broader lower oblique fade",
        ),
    )
    # Give the previous groom the same physical cameras through its own rig registration.
    old_reg = packs.read(
        Path(packs.read(prior / "case.json")["floor"]) / "lookdev/registration.json"
    )
    old_to_new = np.array(old_reg["rotation"]).T @ np.array(registration["rotation"])
    offset = origin - np.array(old_reg["translation"]) @ old_to_new
    from .split_registration import through_rigid_registration

    controls = {
        name: through_rigid_registration(cam, old_to_new, offset)
        for name, cam in cameras.items()
    }
    packs.write(root / "prior-cameras.json", controls)
    return cfg


def binds(mesh, points):
    ids, feet, bary = mesh.nearest(points)
    return ids, feet, np.column_stack([bary[:, 1:], np.zeros(len(ids))]).astype("f4")


def scalp(root):
    root = Path(root)
    prior, va, ta, vb, tb = surfaces(root)
    dst = root / "ridge"
    dst.mkdir(exist_ok=True)
    mesh = Surface(vb, tb)
    cfg = packs.read(root / "case.json")
    rng = np.random.default_rng(47603)

    def fade(x):
        t = np.clip(x, 0, 1)
        return t * t * (3 - 2 * t)

    def silhouette(line):
        x, y, z = line.transpose(2, 0, 1)
        front = fade((x - 0.028) / 0.042) * fade((0.077 - np.abs(y)) / 0.025)
        hairline = front * fade((0.235 - z) / 0.045) * fade((z - 0.155) / 0.026)
        crown = fade((z - 0.204) / 0.050) * (
            1 - 0.5 * fade((np.abs(y) - 0.015) / 0.055)
        )
        crest = fade((y - 0.038) / 0.037) * fade((z - 0.203) / 0.040)
        line[:, :, 2] += 0.007 * crown - 0.0045 * hairline - 0.002 * crest
        return line

    with np.load(prior / "ridge/input.npz") as source:
        data = dict(source)
    srcmesh = Surface(va, ta)
    for name in ("HairMain", "BabyHairFront", "BabyHairBack"):
        h, b = data[name + "_host"], data[name + "_bind"]
        line = transport(data[name], h, b, va, vb, ta)
        line = silhouette(line)
        # Seat each relocated root before clearance and keep the lift at midshaft and tips.
        h, feet, b = binds(mesh, line[:, 0])
        u = np.linspace(0, 1, line.shape[1])
        line += (feet - line[:, 0])[:, None] * (1 - u[None, :, None]) ** 3
        rear = fade((-line[:, -1, 0] - 0.045) / 0.052) * fade(
            (0.131 - line[:, -1, 2]) / 0.060
        )
        end = fade((u - 0.62) / 0.38)
        locks = data[name + "_lock"]
        rail = np.sin(locks * 0.72 + np.arange(len(locks)) % 11 * 0.45)
        line[:, :, 1] += 0.0021 * (rear * rail)[:, None] * end
        data[name], data[name + "_host"], data[name + "_bind"] = (
            line.astype("f4"),
            h.astype("i4"),
            b,
        )
    # Seat a sparse underlayer below the lifted part, using only existing front-rooted shafts.
    from .projection import project

    cam = packs.read(root / "studio-cameras.json")["front"]
    pixels = project(cam, data["HairMain"][:, 0])
    lo, hi = np.array(cfg["part_window"])
    candidates = np.flatnonzero(
        np.all((pixels >= lo - [12, 4]) & (pixels <= hi + [12, 22]), axis=1)
    )
    if not len(candidates):
        raise ValueError("The marked part has no bound root support")
    take = rng.choice(candidates, min(650, len(candidates)), replace=False)
    reps = data["HairMain"][take].copy()
    offset = rng.normal(0, 0.0012, (len(take), 3))
    offset[:, 2] -= 0.0015
    ids, feet, bary = binds(mesh, reps[:, 0] + offset)
    reps += (feet - reps[:, 0])[:, None]
    reps = feet[:, None] + 0.78 * (reps - feet[:, None])
    for k in [s for s in data if s == "HairMain" or s.startswith("HairMain_")]:
        extra = {"HairMain": reps, "HairMain_host": ids, "HairMain_bind": bary}.get(
            k, data[k][take]
        )
        data[k] = np.concatenate([data[k], extra.astype(data[k].dtype)])
    np.savez(dst / "input.npz", **data)
    with np.load(prior / "ridge/guides.npz") as guides:
        line = guides["points"]
        h, foot, b = binds(srcmesh, line[:, 0])
        transported = transport(line, h, b, va, vb, ta) + (line[:, 0] - foot)[:, None]
        np.savez(
            dst / "guides.npz", points=silhouette(transported), angle=guides["angle"]
        )
    info = packs.read(prior / "ridge/construction.json")
    info["groups"]["HairMain"]["strands"] = len(data["HairMain"])
    info.update(
        source_groom=str(prior),
        part_underlayer_added=len(take),
        target_crown_lift_mm=7,
        target_hairline_drop_mm=4.5,
    )
    packs.write(dst / "construction.json", info)


def facial_groups(root, *, preserve=()):
    from ..metahuman.finalist_bristles import contour_height

    root = Path(root)
    prior, va, ta, vb, tb = surfaces(root)
    mesh, old = Surface(vb, tb), Surface(va, ta)
    previous_floor = Path(packs.read(prior / "case.json")["floor"])
    with np.load(previous_floor / "scan-landmarks.npz") as lm:
        lips = []
        for part in ("upper", "lower"):
            contour = np.vstack([lm[f"crv_lip_{part}_outer_{s}"] for s in "lr"])
            h, feet, b = binds(old, contour)
            new = (
                transport(contour[:, None, :], h, b, va, vb, ta)[:, 0] + contour - feet
            )
            lips.append(new)
    result = {}
    rng = np.random.default_rng(64592)
    with np.load(prior / "facial-hair/attachment.npz") as file:
        for key in file.files:
            if not key.endswith("_host"):
                continue
            name = key[:-5]
            line = transport(file[name], file[key], file[name + "_bind"], va, vb, ta)
            h, feet, b = binds(mesh, line[:, 0])
            line += (feet - line[:, 0])[:, None]
            radius = file[name + "_radius"].copy()
            if name in preserve:
                result[name] = line.astype('f4'), radius, h, b
                continue
            x, y, z = feet.T
            if name == "Brows" and packs.read(root / "case.json").get(
                "transfer_facial_groups"
            ):
                inner = np.flatnonzero(abs(y) < np.quantile(abs(y), 0.49))
                chosen = rng.choice(inner, len(inner) // 3, replace=False)
                delta = np.zeros((len(chosen), 3))
                delta[:, 2] = -rng.uniform(0.0003, 0.0011, len(chosen))
                hh, base, bb = binds(mesh, feet[chosen] + delta)
                extension = base[:, None] + 0.91 * (line[chosen] - feet[chosen, None])
                line, radius, h, b = (
                    np.concatenate((a, extra))
                    for a, extra in (
                        (line, extension),
                        (radius, 0.92 * radius[chosen]),
                        (h, hh),
                        (b, bb),
                    )
                )
            if name in ("Moustache", "JawStubble"):
                wing = (
                    np.clip((abs(y) - 0.011) / 0.012, 0, 1)
                    if name == "Moustache"
                    else np.clip((0.058 - x) / 0.028, 0, 1)
                )
                variation = rng.uniform(-0.32, 0.23, len(x)) * wing
                line = feet[:, None] + (line - feet[:, None]) * (
                    1 + variation[:, None, None]
                )
                radius *= 1 + variation[:, None]
            if name == "Goatee":
                below = contour_height(lips[1], y) - z
                selected = np.flatnonzero(
                    (abs(y) < 0.010) & (below > 0.003) & (below < 0.011)
                )
                if len(selected):
                    ix = rng.choice(selected, max(1, len(selected) // 3), replace=False)
                    offset = rng.normal(0, 0.00048, (len(ix), 3))
                    offset[:, 2] += 0.00070
                    ih, base, ib = binds(mesh, feet[ix] + offset)
                    extra = base[:, None] + 0.88 * (line[ix] - feet[ix, None])
                    line, radius, h, b = [
                        np.concatenate((a, bb))
                        for a, bb in (
                            (line, extra),
                            (radius, 0.88 * radius[ix]),
                            (h, ih),
                            (b, ib),
                        )
                    ]
            result[name] = line.astype("f4"), radius, h, b
    return result, lips
