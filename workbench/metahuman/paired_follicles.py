"""Measure registered photographic pigment and transfer follicles onto the locked head UVs."""

from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree, Delaunay
from ..hair_author.fields import gabor_field
from ..hair_author.density import atlas
from ..hair_author.projection import Mesh, project
from ..likeness_audit.features import Landmarks, rgb
from ..strand_binding import unit
from ..tripo_workflow import packs

GROUPS = ("Moustache", "Goatee", "JawStubble", "Sideburns", "Brows", "Eyelashes")


def correspondence(points, target, donor):
    """Piecewise linear material correspondence, preserving the audit camera."""
    target, donor = np.asarray(target, float), np.asarray(donor, float)
    dt = Delaunay(target)
    ix = dt.find_simplex(points)
    t = dt.transform[ix]
    b = np.einsum("nij,nj->ni", t[:, :2], points - t[:, 2])
    out = np.einsum("ni,nij->nj", np.c_[b, 1 - b.sum(1)], donor[dt.simplices[ix]])
    out[ix < 0] = points[ix < 0]
    return out


def properties(image):
    return cv2.cvtColor(image.astype("f4") / 255, cv2.COLOR_RGB2LAB)


def exposed_skin(photo):
    lab = cv2.cvtColor(photo, cv2.COLOR_RGB2LAB)
    return (lab[:, :, 1] > 133) & (lab[:, :, 2] > 134) & (lab[:, :, 0] > 61)


def visible_length(support, angle, pitch):
    """Measure continuous optical support in either direction along the photographic shaft axis."""
    y, x = np.indices(support.shape, dtype="f4")
    dx, dy = np.cos(angle), np.sin(angle)
    extent = np.zeros_like(x)
    for sign in (-1, 1):
        persistent = (support > 0.035).astype("f4")
        for step in range(1, 7):
            value = cv2.remap(
                support.astype("f4"),
                x + sign * step * dx,
                y + sign * step * dy,
                cv2.INTER_LINEAR,
            )
            persistent *= np.clip(
                (value - 0.25 * support) / np.maximum(0.04, 0.35 * support), 0, 1
            )
            extent += persistent
    return (1000 / pitch) * (1 + extent) * np.clip(support / 0.055, 0, 1)


def measured(root):
    root = Path(root)
    cfg = packs.read(root / "case.json")
    clean, hair = map(Path, (cfg["clean"], cfg["haired"]))
    original = packs.read(clean / "epipolar-audit.json")
    matched = packs.read(hair / "epipolar-audit.json")
    margin = np.array(matched["clean_origin_px"])
    annotations = packs.read(root / "photo-samples.json")
    visibility = packs.read(root / "visible-face.json")
    observations = packs.read(root / "material-correspondences.json")
    if observations["source_sha256"] != matched["source_sha256"]:
        raise ValueError("Material correspondences were measured on another photograph")
    head_marks = packs.read(Path(cfg["head"]) / "landmark-residuals.json")
    folder = root / "fields"
    folder.mkdir(exist_ok=True)
    net = Landmarks()
    try:
        for v, examples in annotations.items():
            if (
                packs.sha(clean / (v + ".png")) != original["views"][v]["sha256"]
                or packs.sha(hair / (v + ".png")) != matched["views"][v]["sha256"]
            ):
                raise ValueError(
                    "Photographic slice no longer matches its signed sheet"
                )
            a, b = rgb(clean / (v + ".png")), rgb(hair / (v + ".png"))
            am = {
                k: np.array(p) + margin
                for k, p in original["views"][v]["normalized_xy"].items()
            }
            bm = matched["views"][v]["normalized_xy"]
            st = head_marks[v]["stations"]
            # Attach textures in feature coordinates, then render under the original camera.
            keys = [
                k
                for k in ("pupils", "brow", "nose_tip", "nose_base", "lip_seam", "chin")
                if k in st and k in bm
            ]
            model = [np.array(st[k]["render_xy"]) + margin for k in keys]
            photo = [bm[k] for k in keys]
            for native, measured_pixel in observations["points"][v]:
                model.append(np.asarray(native) + margin)
                photo.append(measured_pixel)
            corners = np.array(
                [
                    [0, 0],
                    [b.shape[1] - 1, 0],
                    [0, b.shape[0] - 1],
                    [b.shape[1] - 1, b.shape[0] - 1],
                ]
            )
            y, x = np.indices(b.shape[:2])
            grid = np.c_[x.ravel(), y.ravel()]
            if v.startswith("front"):
                aa, bb = net(a), net(b)
                ba, ab = bb, aa + margin
            else:
                stations = [k for k in am if k in bm and k not in ("crown", "neck_cut")]
                ba, ab = [bm[k] for k in stations], [am[k] for k in stations]
            uv = (
                correspondence(grid, np.vstack([corners, ba]), np.vstack([corners, ab]))
                - margin
            )
            src = cv2.remap(
                a,
                uv.astype("f4").reshape(*x.shape, 2),
                None,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            reg = correspondence(
                grid, np.vstack([corners, model]), np.vstack([corners, photo])
            ).reshape(*x.shape, 2)
            la, lb = properties(src), properties(b)
            delta = la - lb
            skin = np.array(examples["Skin"])
            offset = np.median(delta[skin[:, 1], skin[:, 0]], axis=0)
            d = delta - offset
            # Separate illumination drift from a dark follicle using its measured
            # optical contrast. Labels assign ownership only; they cannot create density.
            dark = d[:, :, 0]
            local = (
                cv2.morphologyEx(
                    lb[:, :, 0],
                    cv2.MORPH_CLOSE,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
                )
                - lb[:, :, 0]
            )
            pigment = np.clip((dark - 2.5) / 27, 0, 1) * np.clip(
                (dark + 0.25 * np.linalg.norm(d[:, :, 1:], axis=2) - 2) / 12, 0, 1
            )
            pigment *= np.clip(0.40 + local / 12, 0, 1)
            distance = []
            for name in (*GROUPS, "Skin", "Occluded"):
                clicks = np.array(examples[name])
                distance.append(cKDTree(clicks).query(grid)[0].reshape(x.shape))
            distance = np.stack(distance)
            posterior = np.exp(-np.clip((distance - distance.min(0)) / 5.0, 0, 50))
            posterior /= posterior.sum(0)
            valid = np.clip(1 - posterior[-1], 0, 1)
            face = np.zeros(x.shape, "u1")
            cv2.fillPoly(face, [np.array(visibility[v], "i4")], 1)
            for poly in observations["occluders"].get(v, []):
                cv2.fillPoly(face, [np.array(poly, "i4")], 0)
            visible = np.clip(cv2.distanceTransform(face, cv2.DIST_L2, 5) / 4, 0, 1)
            valid *= visible
            layers = posterior[: len(GROUPS)] * pigment * visible
            support = layers.sum(0)
            angle, confidence = gabor_field(b, support > 0.05, 0.65 * len(b))
            np.savez_compressed(
                folder / (v + ".npz"),
                density=layers.astype("f4"),
                flow=angle,
                confidence=confidence,
                valid=valid.astype("f4"),
                correspondence=reg.astype("f4"),
            )
            Image.fromarray(np.rint(255 * support).astype("u1")).save(
                folder / (v + "-photo-hair.png")
            )
            Image.fromarray(src).save(folder / (v + "-registered-clean.png"))
    finally:
        net.close()


def fields(root, size=1024):
    root = Path(root)
    cfg = packs.read(root / "case.json")
    head = Path(cfg["head"])
    cams = packs.read(root / "studio-cameras.json")
    with (
        np.load(head / "lookdev/surface.npz") as s,
        np.load(head / "poses/neutral.npz") as g,
    ):
        mesh = Mesh(g["head"], s["triangles"])
        uv = s["uv"]
    good, host, p, n, jac = atlas(mesh, uv, size)
    votes = np.zeros(len(p), "f4")
    signals = np.zeros((len(p), len(GROUPS)), "f4")
    best = np.zeros(len(p), "f4")
    direction = np.zeros_like(p)
    length_votes = np.zeros_like(signals)
    corroboration = np.zeros((2, *signals.shape), "f4")
    direct_votes = np.zeros(len(p), "f4")
    direct = np.zeros_like(signals)
    bare_observations = np.zeros(len(p), "u1")
    for v, cam in cams.items():
        file = root / "fields" / (v + ".npz")
        if not file.is_file():
            continue
        with np.load(file) as z:
            axis = np.array(cam["toward_camera"])
            w, h = cam["size"]
            xy = project(cam, p)
            x, y = np.rint(xy).astype(int).clip(0, [w - 1, h - 1]).T
            _, depth = mesh.raster(cam, (0, 0, w, h))
            weight = (
                np.maximum(0, n @ axis) ** 4
                * ((xy >= 0) & (xy < [w, h])).all(1)
                * np.clip(1 - np.abs(p @ axis - depth[y, x]) / 0.003, 0, 1)
            )
            direct_weight = weight * z["valid"][y, x]
            photo = rgb(Path(cfg["haired"]) / (v + ".png"))
            optical = z["density"].sum(0)
            reach = cv2.distanceTransform((optical < 0.06).astype("u1"), cv2.DIST_L2, 5)
            bare_observations += (
                (weight > 0.12) & exposed_skin(photo)[y, x] & (reach[y, x] > 8)
            )
            direct += direct_weight[:, None] * z["density"][:, y, x].T
            direct_votes += direct_weight
            sx, sy = (
                np.rint(z["correspondence"][y, x]).astype(int).clip(0, [w - 1, h - 1]).T
            )
            density = z["density"][:, sy, sx].T
            weight *= z["valid"][sy, sx]
            signals += weight[:, None] * density
            votes += weight
            theta = z["flow"][sy, sx]
            for group, field in enumerate(z["density"]):
                measured = visible_length(field, z["flow"], cam["pixel_scale_per_m"])
                length_votes[:, group] += weight * density[:, group] * measured[sy, sx]
            perpendicular = (
                np.c_[-np.sin(theta), np.cos(theta)]
                @ np.array(cam["projection"])[:, :3]
            )
            conf = weight * z["confidence"][sy, sx] * density.max(1)
            # Distinct visible angles support the follicle neighbourhood. A stray
            # scalp wisp or photographic shadow in a single view cannot seed a line.
            neighbourhood = np.stack(
                [
                    cv2.GaussianBlur(channel, (0, 0), 2.2)[sy, sx]
                    for channel in z["density"]
                ],
                1,
            )
            evidence = neighbourhood * np.minimum(1, weight[:, None] / 0.12)
            corroboration[1] = np.maximum(
                corroboration[1], np.minimum(corroboration[0], evidence)
            )
            corroboration[0] = np.maximum(corroboration[0], evidence)
            take = conf > best
            direction[take] = unit(np.cross(perpendicular[take], n[take]))
            best[take] = conf[take]
    lengths = length_votes / np.maximum(signals, 1e-8)
    signals /= np.maximum(votes[:, None], 0.10)
    signals *= np.clip(corroboration[1] / 0.075, 0, 1)
    # The calibrated camera supplies a second, independent observation of the
    # same pigment. Use both where skin-to-skin registration would otherwise
    # carry the entire beard below its photographed silhouette.
    direct /= np.maximum(direct_votes[:, None], 0.10)
    exposure = direct_votes / (direct_votes + votes + 1e-8)
    mixed = signals * (1 - exposure[:, None]) + direct * exposure[:, None]
    neighbourhood = (direct + signals) > 0.01
    measured = lengths > 0
    # Fill missing *length and axis measurements* from the nearest observed
    # follicle of that group. Optical density still comes only from photographs.
    for group in range(len(GROUPS)):
        donor = (
            measured[:, group]
            & (signals[:, group] > 0.04)
            & (np.linalg.norm(direction, axis=1) > 0.5)
        )
        needed = neighbourhood[:, group] & ~measured[:, group]
        if needed.any() and donor.any():
            dist, index = cKDTree(p[donor]).query(p[needed])
            dest = np.flatnonzero(needed)[dist < 0.005]
            src = np.flatnonzero(donor)[index[dist < 0.005]]
            lengths[dest, group] = lengths[src, group]
            missing = np.linalg.norm(direction[dest], axis=1) < 0.5
            direction[dest[missing]] = direction[src[missing]]
    # Color on the eyelid is not an attachment surface for lashes. Restrict
    # roots to the captured lash bed; the measured image difference controls
    # their presence, length and orientation within that anatomical domain.
    with np.load(head / "scan-landmarks.npz") as marks:
        rims = []
        upper = []
        for k in marks:
            if k.startswith("crv_eyelid_") or k.startswith("crv_outer_eyelid_edge_"):
                path = marks[k]
                if len(path) > 1:
                    line = (
                        path[:-1, None, :]
                        + np.diff(path, axis=0)[:, None, :]
                        * np.linspace(0, 1, 12)[None, :, None]
                    ).reshape(-1, 3)
                    rims.append(line)
                    upper.extend(["upper" in k] * len(line))
    from ..skin_transfer import cast

    axis = np.asarray(cams["front"]["toward_camera"])
    original_rim = np.vstack(rims)
    start = original_rim + 0.1 * axis
    face, bc, _ = cast(mesh.scene, start, np.broadcast_to(-axis, start.shape))
    hit = face >= 0
    native_rim = np.einsum("ij,ijk->ik", bc[hit], mesh.xyz[mesh.tri[face[hit]]])
    distance, nearest = cKDTree(native_rim).query(p)
    upper_lash = np.array(upper)[hit][nearest]
    blended = mixed.copy()
    # Two clearly exposed photographic views with no nearby optical support
    # veto a root. This also tests neck skin outside the labelled facial field.
    blended[bare_observations >= 2] = 0
    lash = GROUPS.index("Eyelashes")
    donors = (distance < 0.005) & (mixed[:, lash] > 0.005) & (lengths[:, lash] > 0)
    beds = (distance < 0.00095) & (n @ axis > 0.12)
    blended[:, lash] = 0
    if beds.any() and donors.any():
        # Transport the observed signal to actual attachment sites. Masking
        # the misregistered image in place would discard the measured lashes.
        bed = np.flatnonzero(beds)
        donor = np.flatnonzero(donors)
        dist, local = cKDTree(p[bed]).query(p[donor])
        accept = dist < 0.004
        donor = donor[accept]
        dest = bed[local[accept]]
        mass = mixed[donor, lash]
        sums = np.bincount(dest, weights=mass, minlength=len(p))
        weighted = np.bincount(
            dest, weights=mass * lengths[donor, lash], minlength=len(p)
        )
        filled = sums > 0
        blended[filled, lash] = 1 - np.exp(-sums[filled])
        lengths[filled, lash] = weighted[filled] / sums[filled]
        # Gabor direction at the strongest contributing observed pixel.
        order = np.argsort(mass)
        direction[dest[order]] = direction[donor[order]]
    signals = blended
    # Gabor yields an axis. Resolve its sign with gravity for beard and
    # medial-to-lateral growth for brows; the measured tangent remains intact.
    tangent = unit(np.einsum("nij,nj->ni", jac[host], direction))
    folder = root / "facial-hair/maps"
    folder.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(GROUPS):
        den = signals[:, i]
        length = lengths[:, i]
        line = direction.copy()
        sign = line[:, 1] * np.sign(p[:, 1]) if name == "Brows" else -line[:, 2]
        if name == "Eyelashes":
            sign = np.where(upper_lash, line[:, 2], -line[:, 2])
        line *= np.where(sign < 0, -1, 1)[:, None]
        uvdir = tangent * np.where(sign < 0, -1, 1)[:, None]
        uv_density = np.zeros(good.shape, "f4")
        uv_density[good] = den
        uv_length = np.zeros_like(uv_density)
        uv_length[good] = length
        uv_flow = np.zeros((*good.shape, 2), "f4")
        uv_flow[good] = uvdir
        np.savez_compressed(
            folder / (name + ".npz"),
            density=uv_density,
            length_mm=uv_length,
            flow_uv=uv_flow,
        )
        Image.fromarray(np.rint(uv_density * 65535).astype("uint16")).save(
            folder / (name + "-density.png")
        )
    np.savez_compressed(
        folder / "sampled.npz",
        host=host,
        position=p,
        normal=n,
        direction=direction,
        density=signals,
        flat=np.flatnonzero(good),
        size=size,
    )
