"""Fit a bounded metric rest delta to stationary facial observations on a separate DNA."""

import shutil
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ..hair_author.projection import Mesh, project
from ..likeness_audit.audit import FRONTAL, VIEWS, read, save
from ..likeness_audit.features import JAW, rgb
from ..likeness_audit.surface import bindings


def initialize(spec, out):
    out = Path(out).resolve()
    src = Path(spec["floor"]).resolve()
    if out == src or out.is_relative_to(src) or src.is_relative_to(out):
        raise ValueError("A sibling pass is required")
    out.mkdir(parents=True, exist_ok=True)
    for name in (
        "pass.json",
        "scan-landmarks.npz",
        "capture-fit.json",
        "rest-fit.json",
    ):
        if not (out / name).exists():
            shutil.copy2(src / name, out / name)
    for sub in ("input", "ue-dcc-export", "lookdev"):
        dest = out / sub
        if sub == "input":
            dest.mkdir(exist_ok=True)
            shutil.copy2(src / sub / "export.json", dest / "export.json")
        elif not dest.is_dir():
            shutil.copytree(src / sub, dest)


def project_constraints(mesh, cam, start, target):
    # At an outline, a subpixel sample can lie just outside the rendered skin.
    # Find the nearest covered ray within a local disk; preserve its pixel offset.
    start = np.asarray(start, float)
    target = np.asarray(target, float)
    ids, b = bindings(mesh, cam, start)
    for r in (2, 5, 9, 16):
        for angle in np.arange(8) * np.pi / 4:
            miss = ids < 0
            if not miss.any():
                break
            alt, new = bindings(
                mesh, cam, start[miss] + r * np.array([np.cos(angle), np.sin(angle)])
            )
            ids[miss] = alt
            b[miss] = new
    ok = ids >= 0
    return mesh.tri[ids[ok]], b[ok], (target - start)[ok]


def normals_t(torch, v, tri):
    p = v[tri]
    n = torch.linalg.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    out = torch.zeros_like(v)
    for index in tri.T:
        out = out.index_add(0, index, n)
    return torch.nn.functional.normalize(out, dim=1)


def solve(config, audit, out):
    import cv2
    import torch
    from PIL import Image

    out = Path(out)
    initialize(config, out)
    hair = Path(config["baseline_hair"])
    floor = Path(config["floor"])
    pack = Path(config["pack"])
    cams = read(hair / "portrait-cameras.json")
    traces = read(config["pinna"])
    capture = np.load(Path(audit) / "landmarks.npz")
    with np.load(floor / "lookdev/surface.npz") as geo:
        v = geo["xyz"]
        tri = geo["triangles"]
    mesh = Mesh(v, tri)
    obs = []
    light = []
    for view, name in VIEWS.items():
        if view == "back":
            continue
        key = "face" if view == "front" else view
        cam = cams[key]
        pairs = []
        if view in FRONTAL:
            src = capture[view + "_render"]
            dst = capture[view + "_photo"]
            ids = np.arange(468)
            if view == "front":
                dst = 0.35 * dst + 0.65 * capture["original_aligned"]
            shift = np.mean((dst - src)[[468, 473]], axis=0)
            pairs.append((src[ids], (dst - shift)[ids], 1.0))
            pairs.append((src[JAW], (dst - shift)[JAW], 3.0))
        t = traces[view]

        def resample(p):
            p = np.asarray(p, float)
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            return np.stack(
                [np.interp(np.linspace(0, s[-1], 36), s, c) for c in p.T], 1
            )

        pairs.append((resample(t["baseline"]), resample(t["photo"]), 1.25))
        if "baseline_jaw" in t:
            pairs.append((resample(t["baseline_jaw"]), resample(t["photo_jaw"]), 2.0))
        for a, d, w in pairs:
            ids, b, delta = project_constraints(mesh, cam, a, d)
            obs.append((ids, b, delta, np.array(cam["projection"])[:, :3], w))
        # Relative low-frequency shading observations on visible neutral skin.
        # Infer the smooth reduction in brightness only where changing the
        # surface normal has measurable leverage under the actual softbox.
        ref = rgb(pack / "normalized" / (view + ".png"))
        pic = rgb(Path(config["images"]) / (name + ".png"))

        def log_shading(im):
            y = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype("f4")
            l = np.log(np.maximum(y, 10))
            return cv2.GaussianBlur(l, (0, 0), 7) - cv2.GaussianBlur(l, (0, 0), 36)

        mask = (
            np.array(Image.open(hair / "refs" / (key + "_mask.png")).convert("L")) > 127
        )
        xy = project(cam, v)
        x, y = xy.round().astype(int).T
        ok = (x >= 0) & (y >= 0) & (x < ref.shape[1]) & (y < ref.shape[0])
        x = x.clip(0, ref.shape[1] - 1)
        y = y.clip(0, ref.shape[0] - 1)
        ray, bc = bindings(mesh, cam, xy)
        q = np.einsum("ni,nij->nj", bc, v[tri[ray.clip(0)]])
        ok &= (
            (ray >= 0)
            & (np.linalg.norm(q - v, axis=1) < 0.001)
            & ~mask[y, x]
            & (ref[y, x, 0] > 85)
            & (v[:, 2] > 0.025)
        )
        ids = np.flatnonzero(ok)[::3]
        light.append(
            (
                ids,
                (log_shading(ref) - log_shading(pic))[y[ids], x[ids]].clip(-0.12, 0.12),
                cam,
            )
        )
    device = "cuda"
    to = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
    idx = lambda x: torch.as_tensor(x, dtype=torch.long, device=device)
    rest = to(v)
    faces = idx(tri)
    normal = normals_t(torch, rest, faces).detach()
    pool = np.unique(np.vstack([o[0] for o in obs]))
    # Coarse metric controls stop single-view outlines from making local spikes.
    grid = np.floor(v[pool] / 0.0065).astype(int)
    centers = v[pool[np.unique(grid, axis=0, return_index=True)[1]]]
    dist, neigh = cKDTree(centers).query(v, k=min(16, len(centers)))
    weight = np.exp(-0.5 * (dist / 0.011) ** 2)
    weight /= np.maximum(weight.sum(1, keepdims=True), 1e-12)
    envelope = np.clip((0.039 - dist[:, 0]) / 0.020, 0, 1)
    protected = np.zeros(len(tri), bool)
    # A long interior socket polygon can span the convex globe even when
    # all its vertices lie outside the eye radius. Protect whole triangles
    # whose swept bounds overlap the eye, then fade into the external hood.
    for label in ("neutral", "blink", "speech", "jaw-open", "head-turn-35"):
        with np.load(floor / "poses" / (label + ".npz")) as pose:
            points = pose["head"][tri]
            lower, upper = points.min(1), points.max(1)
            for name in ("eyeLeft", "eyeRight"):
                eye = pose[name]
                protected |= np.all(
                    (upper >= eye.min(0) - 0.0015) & (lower <= eye.max(0) + 0.0015),
                    axis=1,
                )
    anchors = v[np.unique(tri[protected])]
    eye_dist = cKDTree(anchors).query(v)[0]
    envelope *= np.clip(eye_dist / 0.006, 0, 1)
    weight = to(weight * envelope[:, None])
    neigh = idx(neigh)
    obs = [(idx(i), to(b), to(d), to(c / 1000), w) for i, b, d, c, w in obs]
    light = [(idx(i), to(target)) for i, target, _ in light if len(i) > 16]
    # Estimate illumination derivative from the actual rig's upward-facing key.
    key = to([0, 0, 1])
    rest_faces = rest[faces]
    area = torch.linalg.cross(
        rest_faces[:, 1] - rest_faces[:, 0], rest_faces[:, 2] - rest_faces[:, 0]
    )
    area_norm = area.square().sum(1).clamp_min(1e-23)
    raw = torch.zeros((len(centers), 3), device=device, requires_grad=True)
    opt = torch.optim.Adam([raw], lr=0.16)
    edges = np.unique(
        np.sort(tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0
    )
    a, b = idx(edges.T)
    degree = torch.bincount(torch.cat([a, b]), minlength=len(rest)).clamp_min(1)[
        :, None
    ]

    def delta():
        return (weight[:, :, None] * (4.0 * raw.tanh())[neigh]).sum(1)

    def objective(d):
        data = 0
        for ids, bc, goal, c, w in obs:
            pred = (bc[:, :, None] * d[ids]).sum(1) @ c.T
            data += w * torch.nn.functional.smooth_l1_loss(pred, goal, beta=2.5)
        next_norm = normals_t(torch, rest + d * 0.001, faces)
        shading = sum(
            torch.nn.functional.smooth_l1_loss(
                0.45 * ((next_norm[i] - normal[i]) @ key), target, beta=0.025
            )
            for i, target in light
        )
        points = (rest + d * 0.001)[faces]
        oriented = (
            torch.linalg.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
            * area
        ).sum(1) / area_norm
        barrier = (
            (0.35 - oriented[area_norm > 1e-22]).relu().topk(40).values.square().mean()
        )
        lap = (
            d
            - (torch.zeros_like(d).index_add(0, a, d[b]).index_add(0, b, d[a])) / degree
        )
        return (
            data / len(obs)
            + 3.0 * lap.square().mean()
            + 0.032 * d.square().mean()
            + 2.0 * shading
            + 2 * barrier
        )

    before = float(objective(delta()).detach())
    for _ in range(140):
        opt.zero_grad()
        loss = objective(delta())
        loss.backward()
        opt.step()
    d = delta().detach().cpu().numpy() * 0.001
    a0, b0, c0 = v[tri].transpose(1, 0, 2)
    n0 = np.cross(b0 - a0, c0 - a0)
    for scale in (1, 0.85, 0.7, 0.55, 0.4, 0.25):
        a1, b1, c1 = (v + scale * d)[tri].transpose(1, 0, 2)
        n1 = np.cross(b1 - a1, c1 - a1)
        rev = int(np.sum((n0 * n1).sum(1) < 0))
        if not rev:
            break
    else:
        raise ValueError("No admissible orientation-preserving photo rest update")
    d *= scale
    np.savez(out / "photo-fit.npz", delta=d)
    save(
        out / "photo-fit.json",
        dict(
            device=torch.cuda.get_device_name(),
            vertices=len(v),
            controls=len(centers),
            views=len(VIEWS) - 1,
            before=before,
            after=float(objective(to(d * 1000)).detach()),
            orientation_step=scale,
            max_mm=float(np.linalg.norm(d, axis=1).max() * 1000),
            reversed=rev,
        ),
    )
    return d
