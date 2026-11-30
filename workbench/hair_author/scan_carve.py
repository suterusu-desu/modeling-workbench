"""Carve a metric hair donor using registered skin and visibility-tested portrait masks."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage, optimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..strand_lss import LineAsset, yup
from .cameras import YAW, _outline, axes, head_window, load_photo
from .fields import save_json
from .geometry import digest
from .projection import Mesh, project
from .scan_registration import registration, scan

VIEWS = ("front", "left", "back", "right", "front-left", "front-right")


def portrait_mask(rgb, fg, window):
    c = rgb.astype("f4")
    chroma = c.max(2) - c.min(2)
    level = c.mean(2)
    neutral = (chroma < np.maximum(14, level * 0.34)) & (
        c[:, :, 0] - c[:, :, 2] < np.maximum(12, level * 0.20)
    )
    dark = fg & neutral & (level < 148)
    closed = ndimage.binary_closing(
        dark, iterations=max(2, round(window["width"] * 0.0035))
    )
    labels, count = ndimage.label(closed)
    crown = np.indices(dark.shape)[0] < window["top"] + window["width"] * 0.34
    votes = np.bincount(labels[crown & dark], minlength=count + 1)
    votes[0] = 0
    if not votes.max():
        raise ValueError("No crown-connected photographic hair support")
    return (
        ndimage.binary_fill_holes(labels == votes.argmax())
        & fg
        & (neutral | (ndimage.gaussian_filter(neutral.astype("f4"), 4) > 0.65))
    )


def portrait_camera(view, fg, window, marks, points, lm):
    height, width = fg.shape
    start = int(marks["crown"][1])
    end = int(marks["neck_cut"][1])
    rows = np.linspace(start + 0.04 * (end - start), end - 0.065 * (end - start), 65)
    rows = rows[np.any(fg[rows.astype(int)], axis=1)]
    edges = np.stack((fg.argmax(1), width - 1 - fg[:, ::-1].argmax(1)), axis=1)[
        rows.astype(int)
    ]

    def mean(key):
        return lm[key].reshape(-1, 3).mean(0)

    iris = np.stack([mean("crv_iris_r"), mean("crv_iris_l")])
    anchors = {
        "nose_base": (mean("pt_naso_lower_r") + mean("pt_naso_lower_l")) * 0.5,
        "lip_seam": mean("pt_lip_upper_inner_m"),
    }
    if view in ("front", "front-left", "front-right"):
        anchors.update(pupil_left=iris[0], pupil_right=iris[1])
    elif view in ("left", "right"):
        anchors["pupils"] = iris[int(view == "left")]
    anchors = {k: v for k, v in anchors.items() if k in marks}
    winner = None
    for yaw in (
        YAW[view] + np.array([-8.0, 0.0, 8.0])
        if view.startswith("front-")
        else [YAW[view]]
    ):
        for pitch in (-3.0, 0.0, 3.0):
            m, d = axes(yaw, pitch)
            sweep = _outline(points, m, 0.0018)
            span = np.ptp(sweep[:, 2])
            s0 = (end - start) / span
            x0 = width * 0.5 - (sweep[:, 0].min() + sweep[:, 1].max()) * 0.5 * s0
            y0 = start - sweep[0, 2] * s0
            xy = np.array(list(anchors.values())).reshape(-1, 3) @ m.T
            obs = np.array([marks[key] for key in anchors]).reshape(-1, 2)

            def residual(q):
                s, tx, ty = q
                geom = np.stack(
                    [
                        np.interp((rows - ty) / s, sweep[:, 2], sweep[:, col])
                        for col in (0, 1)
                    ],
                    1,
                )
                return np.r_[
                    ((geom * s + tx) - edges).ravel(),
                    np.tile((xy * s + [tx, ty] - obs).ravel(), 8),
                    3 * (sweep[0, 2] * s + ty - start),
                ]

            fit = optimize.least_squares(
                residual,
                [s0, x0, y0],
                bounds=(
                    [s0 * 0.8, x0 - width * 0.2, y0 - height * 0.2],
                    [s0 * 1.2, x0 + width * 0.2, y0 + height * 0.2],
                ),
                loss="soft_l1",
                f_scale=10,
            )
            if winner is None or fit.cost < winner[0]:
                s, tx, ty = fit.x
                winner = (
                    fit.cost,
                    dict(
                        projection=np.c_[m * s, [tx, ty]].tolist(),
                        toward_camera=d.tolist(),
                        pixel_scale_per_m=s,
                        head_window=window,
                        size=[width, height],
                        yaw_deg=yaw,
                        pitch_deg=pitch,
                        outline_median_residual_px=float(
                            np.median(abs(fit.fun[: len(edges) * 2]))
                        ),
                        landmark_residual_px={
                            k: float(np.linalg.norm(v))
                            for k, v in zip(anchors, xy * s + [tx, ty] - obs)
                        },
                    ),
                )
    return winner[1]


def signed_clearance(points, bare, normals, triangles, cutoff):
    """Use dense closest samples away from the cut and nearest triangle feet in the cut band."""
    from ..skin_transfer import nearest_triangle

    tree = cKDTree(bare)
    out = np.empty(len(points), dtype="f4")
    for start in range(0, len(points), 75000):
        p = points[start : start + 75000]
        _, idx = tree.query(p, workers=8)
        diff = p - bare[idx]
        out[start : start + len(p)] = np.sign(
            (diff * normals[idx]).sum(1)
        ) * np.linalg.norm(diff, axis=1)
    band = np.flatnonzero(abs(out - cutoff) < 0.001)
    centers = cKDTree(bare[triangles].mean(1))
    for block in np.array_split(band, max(1, len(band) // 16000)):
        if not len(block):
            continue
        faces, bc = nearest_triangle(points[block], bare, triangles, centers)
        tri = triangles[faces]
        delta = points[block] - (bare[tri] * bc[:, :, None]).sum(1)
        normal = (normals[tri] * bc[:, :, None]).sum(1)
        out[block] = np.sign((delta * normal).sum(1)) * np.linalg.norm(delta, axis=1)
    return out


def largest_component(tri):
    ids, inverse = np.unique(tri, return_inverse=True)
    f = inverse.reshape(-1, 3)
    ij = f[:, [0, 1, 1, 2]].reshape(-1, 2)
    adj = coo_matrix(
        (np.ones(len(ij), dtype="u1"), ij.T), shape=(len(ids), len(ids))
    ).tocsr()
    _, label = connected_components(adj, directed=False)
    areas = np.bincount(label[f[:, 0]])
    return tri[label[f[:, 0]] == areas.argmax()], len(areas) - 1


def shell_glb(path, v, t):
    asset = LineAsset()
    del asset.doc["extensionsUsed"], asset.doc["materials"]
    attrs = {"POSITION": asset.array(yup(v), bounds=True)}
    asset.doc["meshes"] = [
        {
            "name": "CarvedHair",
            "primitives": [
                {
                    "attributes": attrs,
                    "indices": asset.array(t.astype("u4").ravel(), indices=True),
                    "mode": 4,
                }
            ],
        }
    ]
    asset.doc["nodes"] = [{"mesh": 0, "name": "CarvedHair"}]
    asset.doc["scenes"][0]["nodes"] = [0]
    asset.save(path)


def raster_small(mesh, cam, scale):
    camera = {**cam, "projection": (np.array(cam["projection"]) * scale).tolist()}
    w, h = np.rint(np.array(cam["size"]) * scale).astype(int)
    return mesh.raster(camera, (0, 0, w, h))


def sheet(folder, views, cameras, points, faces, scalp):
    mesh = Mesh(points, faces)
    sheet = Image.new("RGB", (6 * 234, 3 * 252 + 34), (39, 42, 46))
    for i, (photo, mask) in enumerate(views):
        view = VIEWS[i]
        cam = cameras[view]
        scale = 234 / max(cam["size"])
        idx, depth = raster_small(mesh, cam, scale)
        _, skin_depth = raster_small(scalp, cam, scale)
        valid = (idx >= 0) & (depth >= skin_depth)
        normals = np.cross(
            points[faces[:, 1]] - points[faces[:, 0]],
            points[faces[:, 2]] - points[faces[:, 0]],
        )
        normals /= np.maximum(1e-12, np.linalg.norm(normals, axis=1, keepdims=True))
        m, toward = axes(cam["yaw_deg"], cam["pitch_deg"])
        light = 0.70 * toward - 0.45 * m[0] - 0.55 * m[1]
        lum = 115 + 100 * np.clip(normals[idx] @ light, -0.6, 1)
        clay = np.where(valid, lum, 43).astype("u1")
        size = (clay.shape[1], clay.shape[0])
        source = Image.fromarray(photo).resize(size, Image.Resampling.LANCZOS)
        tile = np.asarray(source).copy()
        target = (
            cv2.resize(mask.astype("u1"), size, interpolation=cv2.INTER_NEAREST) > 0
        )
        tile[target & ~valid] = [229, 113, 43]
        tile[valid & ~target] = [47, 182, 234]
        sheet.paste(source, (234 * i, 34))
        sheet.paste(Image.fromarray(clay).convert("RGB"), (234 * i, 286))
        sheet.paste(Image.fromarray(tile), (234 * i, 538))
        ImageDraw.Draw(sheet).text((234 * i + 5, 9), view, fill="white")
    sheet.save(folder / "carved-shell-check.png")


def carve(folder, floor, haired, pack, cutoff=0.00135):
    folder, floor, haired, pack = map(Path, (folder, floor, haired, pack))
    if any(
        folder.resolve().is_relative_to(x.resolve())
        for x in (floor, pack, haired.parent)
    ):
        raise ValueError("Carving must use a separate output folder")
    if not json.loads((pack / "qa.json").read_text())["passed"]:
        raise ValueError("Photographic reference pack failed QA")
    r = registration(folder, floor, haired)
    bare, bn, bt = scan(r["bare"], r["frame"])
    v, _, tri = scan(haired, r["frame"])
    v = (v @ np.array(r["rotation"]).T * r["unit_scale"] + r["translation_m"]).astype(
        "f4"
    )
    print("Registered both scans; measuring signed clearance", flush=True)
    dist = signed_clearance(v, bare, bn, bt, cutoff)
    full = Mesh(v, tri)
    cal = json.loads((pack / "normalization.json").read_text())["views"]
    refs = folder / "refs"
    refs.mkdir(exist_ok=True)
    photos = []
    cams = {}
    accepted = np.zeros(len(v), "f4")
    rejected = accepted.copy()
    with np.load(floor / "scan-landmarks.npz") as lm:
        for view in VIEWS:
            print("Projecting " + view, flush=True)
            rgb = load_photo(pack / "normalized" / (view + ".png"))
            fg, window = head_window(rgb)
            mask = portrait_mask(rgb, fg, window)
            cam = portrait_camera(view, fg, window, cal[view]["after"], v[::15], lm)
            cams[view] = cam
            photos.append((rgb, mask))
            Image.fromarray(mask.astype("u1") * 255).save(refs / (view + "_mask.png"))
            scale = 0.5
            _, depth = raster_small(full, cam, scale)
            uv = np.rint(project(cam, v) * scale).astype(int)
            uv = np.clip(uv, 0, np.array(depth.shape[::-1]) - 1)
            delta = depth[uv[:, 1], uv[:, 0]] - v @ np.array(cam["toward_camera"])
            visible = (delta < 0.0025) & (delta > -0.0025)
            dist_in = ndimage.distance_transform_edt(mask)
            dist_out = ndimage.distance_transform_edt(~mask)
            xy = (
                np.rint(project(cam, v))
                .astype(int)
                .clip(0, np.array(mask.shape[::-1]) - 1)
            )
            sdf = (dist_in - dist_out)[xy[:, 1], xy[:, 0]]
            accepted += visible * np.clip(0.5 + sdf / 14, 0, 1)
            rejected += visible * np.clip(0.5 - sdf / 14, 0, 1)
    # A lock has a visible outer face and a hidden underside. Resolve hidden
    # samples from nearby measured labels without filling gaps in the donor.
    above = dist > cutoff
    positive = (accepted > 0.45) & (accepted > rejected)
    negative = (rejected > 0.45) & (rejected >= accepted)
    hidden = np.flatnonzero(above & ~positive & ~negative)
    select = above & positive
    for start in range(0, len(hidden), 60000):
        if start == 0:
            pos_tree = cKDTree(v[positive][::3])
            neg_tree = cKDTree(v[negative][::3])
        indices = hidden[start : start + 60000]
        dh, _ = pos_tree.query(v[indices], distance_upper_bound=0.012, workers=8)
        ds, _ = neg_tree.query(v[indices], distance_upper_bound=0.015, workers=8)
        select[indices] = dh < ds
    provisional = tri[np.all(select[tri], axis=1)]
    selected, removed = largest_component(provisional)
    ids, indices = np.unique(selected, return_inverse=True)
    points = v[ids]
    faces = indices.reshape(-1, 3).astype("i4")
    shell_glb(folder / "hair-volume-v2.glb", points, faces)
    with np.load(floor / "lookdev/surface.npz") as head:
        sheet(folder, photos, cams, points, faces, Mesh(head["xyz"], head["triangles"]))
    save_json(folder / "cameras.json", cams)
    with np.load(floor / "lookdev/surface.npz") as head:
        np.savez(
            folder / "geometry.npz",
            **{k: head[k] for k in ("xyz", "triangles", "uv")},
            hair_xyz=points,
            hair_tri=faces,
        )
    result = dict(
        registration_sha256=digest(folder / "registration.json"),
        photos={k: digest(pack / "normalized" / (k + ".png")) for k in VIEWS},
        donor_triangles=len(tri),
        selected_triangles=len(faces),
        removed_components=removed,
        cutoff_mm=cutoff * 1000,
        minimum_vertex_clearance_mm=float(dist[ids].min() * 1000),
        shell_sha256=digest(folder / "hair-volume-v2.glb"),
    )
    save_json(folder / "carve.json", result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "floor", "donor", "photos"):
        ap.add_argument("--" + key, required=True, type=Path)
    args = ap.parse_args()
    print(json.dumps(carve(args.output, args.floor, args.donor, args.photos), indent=2))


if __name__ == "__main__":
    main()
