"""Register and extract a geometry-only Studio hair sculpt in fixed photographic cameras."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..tripo_workflow import packs
from .projection import Mesh, project
from .scan_carve import raster_small, shell_glb
from .scan_registration import scan


def register(points, cameras, masks):
    """Fit the front, sides and crown outlines with one rigid pose and one physical scale."""
    sample = points[:: max(1, len(points) // 24000)].astype(float)
    angles = np.linspace(0, np.pi, 19)
    directions = np.c_[np.cos(angles), -np.sin(angles)]
    axes, offsets, observed = [], [], []
    for view, cam in cameras.items():
        uv = np.argwhere(masks[view])[:, ::-1]
        hull = cv2.convexHull(uv.astype("i4"))[:, 0, :]
        proj = np.array(cam["projection"])
        axes.extend(directions @ proj[:, :3])
        offsets.extend(directions @ proj[:, 3])
        observed.extend(np.max(hull @ directions.T, axis=0))
    axes = np.array(axes)
    target = np.array(observed) - offsets
    # Re-estimate the active support vertices after each similarity update.
    state = np.zeros(7)

    def transform(p, q):
        return Rotation.from_rotvec(q[:3]).apply(p) * np.exp(q[3]) + q[4:]

    def residual(q, support):
        return np.einsum("ij,ij->i", transform(support, q), axes) - target

    for _ in range(10):
        pos = transform(sample, state)
        extreme = np.argmax(pos @ axes.T, axis=0)

        fitted = least_squares(
            residual,
            state,
            args=(sample[extreme],),
            bounds=(
                [-0.20] * 3 + [-0.35] + [-0.09] * 3,
                [0.20] * 3 + [0.35] + [0.09] * 3,
            ),
            loss="soft_l1",
            f_scale=5.0,
        )
        change = np.max(np.abs(state - fitted.x))
        state = fitted.x
        if change < 1e-5:
            break
    return transform(points, state).astype("f4"), {
        "rotation_vector": state[:3].tolist(),
        "scale": float(np.exp(state[3])),
        "translation_m": state[4:].tolist(),
        "support_errors_px": (
            np.max(transform(sample, state) @ axes.T, axis=0) - target
        ).tolist(),
    }


def extract(root, floor, camera_file, prior):
    root, floor, prior = map(Path, (root, floor, prior))
    folder = root / "cage/carved"
    refs = folder / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    cams = packs.read(camera_file)
    source = packs.read(root / "inputs.json")
    native = root / "native.glb"
    if packs.sha(native) != packs.read(root / "submission.json")["native_sha256"]:
        raise ValueError("Native Studio geometry changed")
    masks = {}
    for view in cams:
        path = prior / "refs" / (view + "_mask.png")
        image = Image.open(path).convert("L")
        image.save(refs / path.name)
        masks[view] = np.asarray(image) > 127
        if (
            packs.sha(source["views"][view]["photo"])
            != source["views"][view]["photo_sha256"]
        ):
            raise ValueError("Source photo changed")
    xyz, _, tri = scan(native, packs.read(floor / "input/export.json")["frame"])
    xyz, fit = register(xyz, cams, masks)
    mesh = Mesh(xyz, tri)
    yes = np.zeros(len(xyz), "f4")
    no = yes.copy()
    for view, cam in cams.items():
        mask = masks[view]
        _, depth = raster_small(mesh, cam, 0.5)
        uv = project(cam, xyz)
        x, y = uv.round().astype(int).clip(0, np.array(mask.shape[::-1]) - 1).T
        dx, dy = (
            (uv * 0.5).round().astype(int).clip(0, np.array(depth.shape[::-1]) - 1).T
        )
        visible = abs(depth[dy, dx] - xyz @ cam["toward_camera"]) < 0.0022
        sdf = ndimage.distance_transform_edt(mask) - ndimage.distance_transform_edt(
            ~mask
        )
        positive = np.clip(0.5 + sdf[y, x] / 12, 0, 1)
        yes += visible * positive
        no += visible * (1 - positive)
    known = yes + no > 0.5
    labels = yes > no
    hidden = np.flatnonzero(~known)
    bank = cKDTree(xyz[known][::3])
    for batch in np.array_split(hidden, max(1, len(hidden) // 70000)):
        dist, idx = bank.query(xyz[batch], workers=6)
        labels[batch] = (dist < 0.013) & labels[known][::3][idx]
    kept = tri[np.all(labels[tri], axis=1)]
    ids, indices = np.unique(kept, return_inverse=True)
    v, t = xyz[ids], indices.reshape(-1, 3).astype("i4")
    shell_glb(root / "hair-cage-v2.glb", v, t)
    with np.load(floor / "lookdev/surface.npz") as f:
        np.savez(
            folder / "geometry.npz",
            hair_xyz=v,
            hair_tri=t,
            **{k: f[k] for k in ("xyz", "triangles", "uv")},
        )
    packs.write(folder / "cameras.json", cams)
    packs.write(
        root / "registration-audit.json",
        dict(
            **fit,
            frame_source=str(camera_file),
            native_triangles=len(tri),
            hair_triangles=len(t),
            shell_sha256=packs.sha(root / "hair-cage-v2.glb"),
            native_sha256=packs.sha(native),
        ),
    )
    compare(root, floor, cams, masks, prior)


def compare(root, floor, cams, masks, prior):
    def geometry(folder):
        with np.load(folder / "geometry.npz") as f:
            return Mesh(f["hair_xyz"], f["hair_tri"])

    pair = [geometry(folder) for folder in (prior, root / "cage/carved")]
    with np.load(floor / "lookdev/surface.npz") as f:
        head = Mesh(f["xyz"], f["triangles"])
    result = {}
    names = ["front", "left", "right", "front-left", "back"]
    grid = Image.new("RGB", (4 * 290, len(names) * 316), "#222528")
    for row, view in enumerate(names):
        cam = cams[view]
        target = masks[view]
        shape = target.shape
        _, head_depth = head.raster(cam, (0, 0, *shape[::-1]))
        photo = Image.open(
            packs.read(root / "inputs.json")["views"][view]["photo"]
        ).convert("RGB")
        tiles = [photo]
        result[view] = {}
        for model, mesh in zip(("v1", "v2"), pair, strict=True):
            ids, depth = mesh.raster(cam, (0, 0, *shape[::-1]))
            hair = (ids >= 0) & (depth >= head_depth - 0.0002)
            uv = np.array(cam["projection"])[:, :3] / cam["pixel_scale_per_m"]
            light = np.array(cam["toward_camera"]) * 0.64 - uv[1] * 0.65 + uv[0] * 0.40
            xyz = mesh.xyz
            tri = mesh.tri
            normal = np.cross(
                xyz[tri[:, 1]] - xyz[tri[:, 0]], xyz[tri[:, 2]] - xyz[tri[:, 0]]
            )
            normal /= np.maximum(1e-10, np.linalg.norm(normal, axis=1, keepdims=True))
            lum = np.where(
                hair, 108 + 101 * np.maximum(0, normal[ids] @ light), 198
            ).astype("u1")
            clay = Image.fromarray(lum).convert("RGB")
            clay.save(root / "qa" / (view + "-" + model + "-clay.png"))
            tiles.append(clay)
            result[view][model] = {
                "iou": float(np.sum(hair & target) / np.sum(hair | target)),
                "mean_interior_gradient": float(
                    np.mean(
                        abs(cv2.Laplacian(lum, cv2.CV_32F))[
                            cv2.erode(hair.astype("u1"), np.ones((7, 7), "u1")) > 0
                        ]
                    )
                ),
            }
        diff = np.array(tiles[-1])
        diff[target & ~hair] = [255, 136, 27]
        diff[hair & ~target] = [40, 173, 230]
        tiles.append(Image.fromarray(diff))
        tiles[-1].save(root / "qa" / (view + "-outline.png"))
        for col, im in enumerate(tiles):
            grid.paste(
                im.resize((290, 290), Image.Resampling.LANCZOS), (col * 290, row * 316)
            )
        ImageDraw.Draw(grid).text(
            (8, row * 316 + 291),
            view + "     Photograph   /   V1   /   V2   /   silhouette difference",
            fill="white",
        )
    grid.save(root / "clay-comparison.jpg", quality=95)
    packs.write(root / "measurements.json", result)
    publish(root)


def publish(root):
    """Link native comparison plates and the measured silhouette trade-offs."""
    from html import escape

    root = Path(root)
    measurements = packs.read(root / "measurements.json")
    reg = packs.read(root / "registration-audit.json")
    rows = []
    for view, values in measurements.items():
        cells = "".join(
            f'<td><a href="qa/{view}-{name}.png">{label}</a></td>'
            for name, label in (
                ("v1-clay", "V1 clay"),
                ("v2-clay", "V2 clay"),
                ("outline", "Silhouette difference"),
            )
        )
        rows.append(
            f"<tr><td>{escape(view)}</td><td>{values['v1']['iou']:.3f}</td><td>{values['v2']['iou']:.3f}</td>{cells}</tr>"
        )
    regressed = [
        name for name, r in measurements.items() if r["v2"]["iou"] < r["v1"]["iou"]
    ]
    content = [
        '<!doctype html><meta charset="utf-8"><title>Clay hair sculpt</title><style>body{font:16px/1.5 system-ui;max-width:1200px;margin:3% auto;background:#202427;color:#eee}a{color:#aedace}td,th{padding:.3rem .8rem;text-align:left}img{max-width:100%}</style><h1>Clay hair sculpt</h1>',
        f"<p>{reg['native_triangles']:,} native triangles. The registered shell retains {reg['hair_triangles']:,}. Silhouette IoU regressed in {escape(', '.join(regressed)) or 'zero views'}.</p>",
        '<p><a href="qa/contact-sheet.jpg">Six original-art clay edits</a> · <a href="qa/measurements.json">Frame offsets</a> · <a href="native.glb">Untouched Studio mesh</a> · <a href="hair-cage-v2.glb">Registered shell</a> · <a href="registration-audit.json">Registration</a></p>',
        '<a href="clay-comparison.jpg"><img src="clay-comparison.jpg" alt="Five photographic and clay comparisons"></a><table><tr><th>View</th><th>V1 IoU</th><th>V2 IoU</th><th colspan="3">Native plates</th></tr>',
        *rows,
        "</table>",
    ]
    content.append("<h2>Native photographic alignment</h2>")
    for name in packs.read(root / "inputs.json")["views"]:
        content.append(
            f'<p>{escape(name)} · <a href="generated/{name}.png">Clay edit</a> · <a href="qa/{name}-overlay.png">50% overlay</a> · <a href="qa/{name}-diff.png">RGB difference</a> · <a href="qa/{name}-edges.png">Outline overlay</a></p>'
        )
    for path, label in (
        ("inspection.json", "Visual inspection"),
        ("rigid-sensitivity.json", "Fixed-camera sensitivity to pose and scale"),
    ):
        if (root / path).is_file():
            content.append(f'<p><a href="{path}">{label}</a></p>')
    (root / "review.html").write_text("".join(content), encoding="utf8")
