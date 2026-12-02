"""Fit a smooth native scan trial and publish its silhouette against fixed photographic cameras."""

import argparse
import io
from pathlib import Path

import numpy as np
from PIL import Image

from ..hair_author.projection import Mesh, project
from ..hair_author.scan_registration import scan
from ..shape_rig import read_glb
from ..skin_transfer import cast
from ..strand_validate import accessor
from ..trials import run_native
from ..tripo_workflow import packs
from ..tripo_workflow.landmarks import matte
from .crown_dome import falloff
from .upper_face_camera import RIGID, fit_camera, surface_anchors


def cameras(mesh, observations, survey):
    cams, receipts = {}, {}
    for view, seed in survey["cameras"].items():
        if view in survey["profile_correspondences"]:
            row = survey["profile_correspondences"][view]
            xyz = dict(zip(row["ids"], row["xyz"], strict=True))
            target = dict(zip(row["ids"], row["observed"], strict=True))
        else:
            obs = observations[view]
            keys = sorted(RIGID)
            xyz = dict(
                zip(
                    keys,
                    surface_anchors(mesh, seed, [obs["raw"][k] for k in keys]),
                    strict=True,
                )
            )
            target = {k: obs["ref"][k] for k in keys}
        cams[view], receipts[view] = fit_camera(seed, xyz, target)
    # Rear has no observable facial anchors. Its scale and height come from the
    # front camera. Rotate about the registered anatomical frame's vertical axis.
    front = cams["front"]
    rear = np.diag([-1.0, -1.0, 1.0])
    p = np.array(front["projection"])
    p[:, :3] = p[:, :3] @ rear
    cams["back"] = dict(
        front,
        projection=p.tolist(),
        toward_camera=(rear @ front["toward_camera"]).tolist(),
    )
    receipts["back"] = {
        "inferred": True,
        "method": "180 degree orbit of frozen front camera; no visible upper-face anchors",
    }
    return cams, receipts


def dome(mask, upper):
    y = mask.argmax(axis=0)
    return np.where(mask.any(0) & (y < upper), y, np.nan)


def ray_portrait(mesh, normal, uv, tex, cam):
    w, h = cam["size"]
    matrix = np.asarray(cam["projection"])
    axis = np.asarray(cam["toward_camera"])
    far = np.max(mesh.xyz @ axis) + 0.3
    im = np.full((h, w, 3), 204, "u1")
    mask = np.zeros((h, w), bool)
    for line in range(0, h, 48):
        yy, xx = np.mgrid[line : min(line + 48, h), :w]
        pts = np.column_stack((xx.ravel(), yy.ravel()))
        plane = (pts - matrix[:, 3]) @ np.linalg.pinv(matrix[:, :3]).T
        origin = plane + (far - plane @ axis)[:, None] * axis
        ids, b, _ = cast(mesh.scene, origin, np.broadcast_to(-axis, origin.shape))
        keep = ids >= 0
        if not keep.any():
            continue
        tri = mesh.tri[ids[keep]]
        pixel = np.einsum("ij,ijk->ik", b[keep], uv[tri]) % 1
        # Bilinear samples on the native embedded base color. Lighting remains
        # fixed in camera space for this geometry diagnostic.
        xy = pixel * [tex.shape[1], tex.shape[0]] - 0.5
        j = np.floor(xy).astype(int)
        f = xy - j
        rgb = np.zeros((len(j), 3))
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            wt = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1])
            rgb += (
                wt[:, None]
                * tex[(j[:, 1] + dy) % tex.shape[0], (j[:, 0] + dx) % tex.shape[1]]
            )
        n = np.einsum("ij,ijk->ik", b[keep], normal[tri])
        light = axis + 0.45 * np.array([0, 0, 1])
        shade = 0.80 + 0.20 * np.maximum(0, n @ (light / np.linalg.norm(light)))
        y, x = yy.ravel()[keep], xx.ravel()[keep]
        mask[y, x] = True
        im[y, x] = (rgb * shade[:, None]).clip(0, 255).astype("u1")
    return im, mask


def audit(root):
    from .portrait_overlays import dual, ghost

    root = Path(root)
    case = packs.read(root / "crown-case.json")
    src, dst, photos = map(Path, (case["source"], case["destination"], case["photos"]))
    frame = case["frame"]
    if packs.sha(src) != case["sha256"]:
        raise ValueError("Native reference checksum mismatch")
    xyz, normal, tri = scan(src, frame)
    mesh = Mesh(xyz, tri)
    cams, reg = cameras(
        mesh,
        packs.read(root / "landmark-observations.json"),
        packs.read(root / "upper-face-native.json"),
    )
    packs.write(root / "studio-cameras.json", cams)
    packs.write(root / "upper-face-registration.json", reg)
    brow = case["brow_plane_m"]
    above = xyz[xyz[:, 2] > brow]
    weights = falloff(above[:, 2], brow, above[:, 2].max())[0]
    refs = {}
    outlines = {}
    bounds = {}
    for view, cam in cams.items():
        im = np.asarray(Image.open(photos / (view + ".png")).convert("RGB"))
        _, mask = matte(im)
        xcenter = np.median(
            np.nonzero(
                mask & (np.indices(mask.shape)[0] < np.where(mask)[0].min() + 35)
            )[1]
        )
        # Fit the top arc, before the sides turn vertical. Full curves are
        # independently evaluated after Blender writes and reopens the mesh.
        brow_y = np.min(np.where(mask)[0]) + int(0.18 * mask.shape[0])
        refs[view] = (im, mask)
        outlines[view] = dome(mask, brow_y)
        bounds[view] = np.isfinite(outlines[view]) & (
            np.abs(np.arange(mask.shape[1]) - xcenter) < 0.20 * mask.shape[1]
        )
    trial = {}
    for view, cam in cams.items():
        xy = project(cam, above)
        x = np.rint(xy[:, 0]).astype(int)
        width = cam["size"][0]
        ok = (x >= 0) & (x < width)
        x = x[ok]
        y = xy[ok, 1]
        w = weights[ok]
        trial[view] = {}
        for drop in (0.0, *np.linspace(6.0, 8.0, 9)):
            value = y - w * cam["projection"][1][2] * drop / 1000
            arc = np.full(width, np.inf)
            np.minimum.at(arc, x, value)
            valid = bounds[view] & np.isfinite(arc)
            diff = arc[valid] - outlines[view][valid]
            trial[view][f"{drop:.2f}"] = float(np.sqrt(np.mean(diff**2)))
    cardinal = ("front", "left", "right", "back")
    drop = min(
        np.linspace(6.0, 8.0, 9),
        key=lambda d: sum(trial[k][f"{d:.2f}"] for k in cardinal),
    )
    expr = "import json; from workbench.metahuman.crown_dome import native; native(*json.loads(sys.argv[-1]))"
    import json

    run_native(
        None,
        expr,
        [json.dumps([str(src), str(dst), frame, brow, drop])],
        timeout=200,
        threads=4,
    )
    raw, blob = read_glb(src)
    prim = raw["meshes"][0]["primitives"][0]
    uv = accessor(raw, blob, prim["attributes"]["TEXCOORD_0"])
    mat = raw["materials"][prim["material"]]["pbrMetallicRoughness"]
    tid = raw["textures"][mat["baseColorTexture"]["index"]]["source"]
    view = raw["bufferViews"][raw["images"][tid]["bufferView"]]
    start = view.get("byteOffset", 0)
    tex = np.asarray(
        Image.open(io.BytesIO(blob[start : start + view["byteLength"]])).convert("RGB")
    )
    plates = root / "scan-plates"
    plates.mkdir(exist_ok=True)
    scores = {}
    for stage, file in (("source", src), ("crown", dst)):
        if stage == "crown":
            xyz, normal, tri = scan(file, frame)
            mesh = Mesh(xyz, tri)
        for view, cam in cams.items():
            photo, mask = refs[view]
            im, sil = ray_portrait(mesh, normal, uv, tex, cam)
            ref = outlines[view]
            curve = dome(sil, cam["size"][1])
            valid = bounds[view] & np.isfinite(curve)
            delta = curve[valid] - ref[valid]
            sco = dict(
                top_signed_px=int(np.nonzero(sil)[0].min() - np.nonzero(mask)[0].min()),
                rms_px=float(np.sqrt(np.mean(delta**2))),
                p95_px=float(np.percentile(abs(delta), 95)),
                max_px=float(max(abs(delta))),
                samples=int(valid.sum()),
                missing_columns=int((bounds[view] & ~valid).sum()),
            )
            sco["pass"] = sco["max_px"] < 2 and not sco["missing_columns"]
            scores.setdefault(view, {})[stage] = sco
            for label, img in (
                ("render", im),
                ("contour-overlay", dual(photo, mask, sil)),
                ("ghost-overlay", ghost(photo, im)),
            ):
                Image.fromarray(img).save(plates / f"{stage}-{view}-{label}.png")
    report = dict(
        selected_drop_mm=float(drop),
        per_view=scores,
        trial_dome_rms_px=trial,
        camera_anchor_uncertainty_px={
            k: np.linalg.norm(v["residual_px"], axis=1).round(2).tolist()
            for k, v in reg.items()
            if "residual_px" in v
        },
        rear_camera=reg["back"],
        gate_passed=all(scores[k]["crown"]["pass"] for k in cardinal),
    )
    packs.write(root / "crown-gate.json", report)
    return report


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("root", type=Path)
    audit(arg.parse_args().root)
