"""Bind photographed beard ridges to visible neutral triangles, preserving the approved brow groom."""

import json
import numpy as np


def build(project, spec, root):
    import cv2
    from PIL import Image, ImageDraw
    from scipy.spatial import cKDTree
    from ..concept_lock import ANGLES, axes, register_view, raster, unit
    from ..workspace import local

    with np.load(root / "surface.npz") as file:
        geo = dict(file)
    with np.load(local(project, spec["previous_groom"])) as file:
        old = {k: file[k][file["kind"] == 0] for k in file.files}
    replace_brows = any(v.get("brows") for v in spec["groom_references"].values())
    parts = {k: [v[:0] if replace_brows else v] for k, v in old.items()}
    history = []
    total = {}
    rng = np.random.default_rng(6481)
    for name, capture in spec["groom_references"].items():
        image = Image.open(local(project, capture["image"])).convert("RGB")
        labels = Image.new("L", image.size)
        draw = ImageDraw.Draw(labels)
        for index, polygon in enumerate(capture["polygons"]):
            label = 3 if index in capture.get("dense_zones", []) else 1
            draw.polygon([tuple(p) for p in polygon], fill=label)
        for polygon in capture.get("brows", []):
            draw.polygon([tuple(p) for p in polygon], fill=2)
        folder = root / name
        rgb, mask = register_view(
            folder,
            image,
            capture["alignment"],
            output="hair-reference.png",
            labels=np.asarray(labels),
        )
        size = rgb.shape[0]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f4")
        # Local black ridges carry follicle direction and color. A structure tensor
        # distinguishes elongated whiskers from round freckles on the same skin.
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        blur = lambda a: cv2.GaussianBlur(a, (0, 0), 2)
        xx, xy, yy = blur(gx * gx), blur(gx * gy), blur(gy * gy)
        coherence = np.hypot(xx - yy, 2 * xy) / np.maximum(xx + yy, 1)
        angle = 0.5 * np.arctan2(2 * xy, xx - yy) + np.pi / 2
        signal = cv2.morphologyEx(
            gray,
            cv2.MORPH_BLACKHAT,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        )
        strength = signal * np.sqrt(coherence)
        if spec.get("feather_px"):
            # Reduce acceptance continuously near the traced cheek/neck boundary.
            distance = cv2.distanceTransform((mask > 0).astype("u1"), cv2.DIST_L2, 3)
            strength *= np.clip(distance / spec["feather_px"], 0, 1) ** 0.5
        peaks = (
            (strength >= cv2.dilate(strength, np.ones((3, 3), "u1")))
            & (strength > spec.get("ridge_threshold", 7))
            & (mask > 0)
        )
        if "follicle_density" in spec:
            # Estimate follicle density over neighborhoods; a root need not sit
            # on the darkest pixel of a photographed shaft several pixels long.
            density = spec["follicle_density"]
            ridge = np.clip((strength - 2) / 22, 0, 1)
            contrast = np.clip((154 - gray) / 90, 0, 1) * np.sqrt(coherence)
            mass = cv2.GaussianBlur(
                np.maximum(ridge, contrast) * (mask > 0), (0, 0), 4.5
            )
            distance = cv2.distanceTransform((mask > 0).astype("u1"), cv2.DIST_L2, 3)
            feather = np.clip(distance / spec.get("feather_px", 8), 0, 1)
            rate = density * np.select(
                [mask == 2, mask == 3],
                [spec.get("brow_density_gain", 1), spec.get("beard_density_gain", 1)],
                default=1,
            )
            peaks = rng.random(mask.shape) < mass**1.5 * feather * rate
        ys, xs = np.nonzero(peaks)
        order = np.argsort(-strength[ys, xs], kind="stable")
        used = np.zeros_like(mask)
        selected = []
        for i in order:
            y, x = ys[i], xs[i]
            if used[y, x]:
                continue
            a = angle[y, x]
            spacing = (2, 1) if mask[y, x] > 1 else (4, 1)
            cv2.ellipse(
                used, (int(x), int(y)), spacing, float(np.rad2deg(a)), 0, 360, 1, -1
            )
            selected.append(i)
        ys, xs = ys[selected], xs[selected]
        idx, bc, _ = raster(
            geo,
            ANGLES[name] + spec.get("yaw_offset", 0),
            np.asarray(spec["center"]),
            spec["width"],
            size,
        )
        ix = ys * size + xs
        keep = idx[ix] >= 0
        ys, xs, ix = ys[keep], xs[keep], ix[keep]
        hosts = geo["triangles"][idx[ix]]
        bary = bc[ix]
        verts = geo["xyz"][hosts]
        pos = np.einsum("ij,ijk->ik", bary, verts)
        normal = unit(np.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0]))
        frame = axes(ANGLES[name] + spec.get("yaw_offset", 0))
        other = [
            axes(ANGLES[v] + spec.get("yaw_offset", 0))[2]
            for v in spec["groom_references"]
            if v != name
        ]
        keep = normal @ frame[2] > 0.28
        if other and "follicle_density" in spec:
            best = np.maximum(
                normal @ frame[2], np.max(normal @ np.stack(other).T, axis=1)
            )
            keep &= (
                rng.random(len(pos))
                < np.clip((normal @ frame[2]) / np.maximum(best, 0.01), 0, 1) ** 5
            )
        elif other:
            keep &= (
                normal @ frame[2] >= np.max(normal @ np.stack(other).T, axis=1) - 0.10
            )
        if history:
            keep &= cKDTree(np.vstack(history)).query(pos)[0] > 0.00040
        hosts, bary, verts, pos, normal, ys, xs = [
            a[keep] for a in (hosts, bary, verts, pos, normal, ys, xs)
        ]
        if not len(pos):
            continue
        history.append(pos)
        total[name] = len(pos)
        # Average unoriented tangents over neighboring shaft pixels. Double-angle
        # averaging preserves the pi-periodic orientation at the mouth corners.
        mass = strength * mask
        sigma = 3.5
        smooth_angle = 0.5 * np.arctan2(
            cv2.GaussianBlur(np.sin(2 * angle) * mass, (0, 0), sigma),
            cv2.GaussianBlur(np.cos(2 * angle) * mass, (0, 0), sigma),
        )
        if "follicle_density" in spec:
            # Feather fine growth directions into the wider flow of the neighboring hair.
            smooth_angle = 0.5 * np.arctan2(
                cv2.GaussianBlur(np.sin(2 * smooth_angle) * mass, (0, 0), 5.5),
                cv2.GaussianBlur(np.cos(2 * smooth_angle) * mass, (0, 0), 5.5),
            )
        a = smooth_angle[ys, xs]
        # Hair emerges down the cheek or outward from the philtrum.
        ux, uy = np.cos(a), np.sin(a)
        flip = uy < 0
        ux = np.where(flip, -ux, ux)
        uy = abs(uy)
        d = ux[:, None] * frame[0] + uy[:, None] * frame[1]
        d -= ((d * normal).sum(1) / np.maximum(0.28, normal @ frame[2]))[
            :, None
        ] * frame[2]
        brow = mask[ys, xs] == 2
        if brow.any():
            # Comb toward each temple along the surface, retaining local brow slope.
            lateral = np.sign(pos[:, 1])
            d[brow] *= np.where(d[brow, 1] * lateral[brow] < 0, -1, 1)[:, None]
        direction = unit(d)
        across = unit(np.cross(direction, normal))
        # Estimate visible shaft length along the measured ridge in the capture.
        steps = np.arange(1, 19)
        span = np.ones(len(pos))
        for sign in (-1, 1):
            sx = np.clip(
                np.rint(xs[:, None] + sign * ux[:, None] * steps).astype(int),
                0,
                size - 1,
            )
            sy = np.clip(
                np.rint(ys[:, None] + sign * uy[:, None] * steps).astype(int),
                0,
                size - 1,
            )
            band = np.zeros(sx.shape)
            for side in (-1.0, 0.0, 1.0):
                near_x = np.clip(
                    np.rint(sx - side * uy[:, None]).astype(int), 0, size - 1
                )
                near_y = np.clip(
                    np.rint(sy + side * ux[:, None]).astype(int), 0, size - 1
                )
                band = np.maximum(band, signal[near_y, near_x])
            span += np.cumprod(
                band > np.maximum(3, signal[ys, xs, None] * 0.16), axis=1
            ).sum(1)
        length = np.clip(span * spec["width"] / size, 0.0015, 0.0049)
        length[brow] = np.clip(length[brow] * 1.6, 0.003, 0.006)
        cross_section = np.zeros(len(pos))
        for offset in (-2, -1, 0, 1, 2):
            sx = np.clip(np.rint(xs - offset * uy).astype(int), 0, size - 1)
            sy = np.clip(np.rint(ys + offset * ux).astype(int), 0, size - 1)
            cross_section += np.clip(
                signal[sy, sx] / np.maximum(signal[ys, xs], 1), 0, 1
            )
        radius = np.clip(
            0.34 * cross_section * spec["width"] / size, 0.000075, 0.000135
        )
        if "follicle_density" in spec:
            radius *= np.where(mask[ys, xs] > 1, 1.04, 0.8)
            length *= rng.uniform(0.76, 1.10, len(length))
        if "follicle_density" in spec:
            # An imaged dark ridge samples the shaft. Recover the follicle half
            # a shaft back and reattach to the visible triangle on the same sheet.
            shift = (
                0.5 * length[:, None] * (direction @ frame[:2].T) * size / spec["width"]
            )
            xy = np.rint(np.c_[xs, ys] - shift).astype(int).clip(0, size - 1)
            pixels = xy[:, 1] * size + xy[:, 0]
            face = idx[pixels]
            host = geo["triangles"][np.maximum(face, 0)]
            points = geo["xyz"][host]
            weights = bc[pixels]
            root_positions = np.einsum("ij,ijk->ik", weights, points)
            same_sheet = (face >= 0) & (
                np.linalg.norm(root_positions - pos, axis=1) < length
            )
            hosts[same_sheet], bary[same_sheet] = host[same_sheet], weights[same_sheet]
            verts = geo["xyz"][hosts]
            normal = unit(
                np.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0])
            )
            direction = unit(direction - (normal * direction).sum(1)[:, None] * normal)
            across = unit(np.cross(direction, normal))
        tangent = unit(verts[:, 1] - verts[:, 0])
        basis = np.stack([tangent, np.cross(normal, tangent), normal], axis=2)
        offsets = []
        for t in (0.0, 0.48, 1.0):
            center = (
                direction * length[:, None] * t
                + normal
                * (
                    0.000025
                    + length * np.where(brow, 0.09, 0.44) * t
                    - length * np.where(brow, 0.035, 0.12) * t * t
                )[:, None]
            )
            for phi in (0, 2 * np.pi / 3, 4 * np.pi / 3):
                offsets.append(
                    center
                    + (np.cos(phi) * across + np.sin(phi) * normal)
                    * (radius * (1 - 0.95 * t))[:, None]
                )
        coeff = np.einsum("nji,nkj->nki", basis, np.stack(offsets, 1))
        # Normalize pigment against neighboring skin to remove capture irradiation.
        dark = cv2.erode(rgb, np.ones((3, 3), "u1"))[ys, xs].astype(float)
        surround = cv2.GaussianBlur(rgb, (0, 0), 7)[ys, xs].astype(float)
        pigment = np.clip((dark + 2) / (surround + 2), 0.08, 1) ** 1.6 * np.array(
            [0.36, 0.28, 0.23]
        )
        silver = rng.random(len(pos)) < 0.035
        pigment[silver] = np.clip(dark[silver] / 255 * 0.5 + 0.18, 0.18, 0.56)
        if replace_brows:
            pigment *= np.asarray(spec.get("shaft_gain", [1, 1, 1]))
        for k, value in dict(
            hosts=hosts,
            bary=bary[:, 1:],
            coeff=coeff.astype("f4"),
            kind=(~brow).astype(int),
            color=pigment.astype("f4"),
        ).items():
            parts[k].append(value)
    if not history:
        raise ValueError("No visible hair ridges in the marked concept regions")
    np.savez_compressed(
        root / "groom.npz", **{k: np.concatenate(v) for k, v in parts.items()}
    )
    result = {
        "brow_fibers": int((np.concatenate(parts["kind"]) == 0).sum()),
        "beard_fibers": int((np.concatenate(parts["kind"]) == 1).sum()),
        "captured_by_view": total,
    }
    (root / "groom.json").write_text(json.dumps(result, indent=2))
    return result


def verify(bindings, dna, root, appearance):
    """Reopen the roots and check physical strand lengths during jaw and neck movement."""
    from pathlib import Path
    from .calibration import NativePerformer
    from .cage_groom import fiber_vertices
    from .performance import FPS, performance

    root, appearance = Path(root), Path(appearance)
    current = np.load(appearance / "groom.npz")
    recipe_path = appearance / "case.json"
    recipe = json.loads(recipe_path.read_text()) if recipe_path.exists() else {}
    authored = any(
        row.get("brows") for row in recipe.get("groom_references", {}).values()
    )
    if not authored:
        with np.load(root / "groom.npz") as approved:
            for key in approved.files:
                if not np.array_equal(
                    current[key][current["kind"] == 0],
                    approved[key][approved["kind"] == 0],
                ):
                    raise ValueError(f"Approved brow binding differs in {key}")
    raw = NativePerformer(bindings, dna, root)
    if authored:
        from itertools import combinations

        faces = {
            tuple(sorted(tri))
            for face in raw.parts["head"].faces
            for tri in combinations(face, 3)
        }
        if any(tuple(sorted(host)) not in faces for host in current["hosts"]):
            raise ValueError("A strand root is not attached to a native LOD0 face")
    speech = json.loads((root / "speech.json").read_text())
    h, b, c = (current[k] for k in ("hosts", "bary", "coeff"))
    if b.min() < -1e-5 or b.sum(1).max() > 1.00001:
        raise ValueError("A strand root lies outside its host triangle")
    rows = {}
    for label, frame in (("rest", None), ("speech", 277), ("wince", 334)):
        inputs, neck = (
            ({}, None) if frame is None else performance(frame / FPS, FPS, speech)
        )
        head = raw.evaluate(inputs, neck)[0]["head"].astype("f8")
        v = fiber_vertices(head, h, b, c).reshape(len(h), 3, 3, 3).mean(2)
        a, e, f = head[h].transpose(1, 0, 2)
        point = a + (e - a) * b[:, :1] + (f - a) * b[:, 1:2]
        length = np.linalg.norm(np.diff(v, axis=1), axis=2).sum(1)
        if frame is None:
            rest = length.copy()
        rows[label] = {
            "max_length_change_um": float(np.max(abs(length - rest)) * 1e6),
            "max_root_distance_mm": float(
                np.max(np.linalg.norm(v[:, 0] - point, axis=1)) * 1000
            ),
        }
    if max(row["max_length_change_um"] for row in rows.values()) > 0.1:
        raise ValueError("A strand stretched above the numerical tolerance")
    (appearance / "strand-verification.json").write_text(
        json.dumps(
            {
                "brow_source": "photographed" if authored else "approved",
                "approved_brows_identical": None if authored else True,
                "poses": rows,
            },
            indent=2,
        )
    )
