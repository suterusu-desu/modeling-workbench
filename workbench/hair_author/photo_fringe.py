"""Root sparse photographic fringe families through directional paths inside observed hair."""

from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .projection import Mesh
from ..likeness_audit.audit import VIEWS, read, save


def pathways(mask, angles, guide_px, eligible, deficit, budget, rng):
    """Multi-source geodesics weighted by measured axial direction on the native photograph."""
    h, w = mask.shape
    stride = 3
    small = (
        cv2.resize(
            mask.astype("f4"), (w // stride, h // stride), interpolation=cv2.INTER_AREA
        )
        > 0.21
    )
    H, W = small.shape
    index = np.arange(H * W).reshape(H, W)
    y, x = np.nonzero(small)
    ax = cv2.resize(
        np.nan_to_num(np.cos(2 * angles)).astype("f4"),
        (W, H),
        interpolation=cv2.INTER_AREA,
    )
    ay = cv2.resize(
        np.nan_to_num(np.sin(2 * angles)).astype("f4"),
        (W, H),
        interpolation=cv2.INTER_AREA,
    )
    a = []
    b = []
    cost = []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        Y = y + dy
        X = x + dx
        valid = (Y >= 0) & (Y < H) & (X >= 0) & (X < W)
        rr, cc = y[valid], x[valid]
        Y, X = Y[valid], X[valid]
        keep = small[Y, X]
        rr, cc, Y, X = rr[keep], cc[keep], Y[keep], X[keep]
        d = dx * dx + dy * dy
        flow = (ax[rr, cc] * (dx * dx - dy * dy) + ay[rr, cc] * 2 * dx * dy) / d
        a.append(index[rr, cc])
        b.append(index[Y, X])
        cost.append(d**0.5 * (1 + 4 * (1 - flow)))
    a, b, c = map(np.concatenate, (a, b, cost))
    graph = coo_matrix(
        (np.r_[c, c], (np.r_[a, b], np.r_[b, a])), shape=(H * W, H * W)
    ).tocsr()
    # These stations are part of a real rooted curve. Shortest paths retain that
    # complete proximal arc; the path never begins at a floating image pixel.
    ij = np.flatnonzero(eligible.ravel())
    pts = guide_px.reshape(-1, 2)[ij]
    ix = np.clip(np.rint(pts[:, 0] / stride).astype(int), 0, W - 1)
    iy = np.clip(np.rint(pts[:, 1] / stride).astype(int), 0, H - 1)
    use = small[iy, ix]
    ids, first = np.unique(index[iy[use], ix[use]], return_index=True)
    anchors = dict(zip(ids, ij[use][first]))
    dist, pred, source = dijkstra(
        graph, directed=False, indices=ids, min_only=True, return_predecessors=True
    )
    deficit = cv2.resize(deficit.astype("f4"), (W, H), interpolation=cv2.INTER_AREA)
    valid = (
        small
        & (deficit > 0.24)
        & (dist.reshape(H, W) > 10)
        & np.isfinite(dist.reshape(H, W))
    )
    yy, xx = np.nonzero(valid)
    order = rng.permutation(len(xx))
    spent = np.zeros_like(small, "u1")
    paths = []
    for i in order:
        x, y = xx[i], yy[i]
        if spent[y, x]:
            continue
        cur = index[y, x]
        path = [cur]
        while pred[cur] >= 0:
            cur = pred[cur]
            path.append(cur)
        if len(path) < 6:
            continue
        u, v = np.divmod(path[::-1], W)
        xy = np.stack((v, u), axis=1)
        cv2.polylines(spent, [xy.astype("i4")], False, 1, 7)
        paths.append((int(anchors[cur]), xy.astype(float) * stride + stride / 2))
        if len(paths) >= budget:
            break
    return paths


def depth_path(pixel, cam, volume, field, origin, step, head_z, anchor):
    P = np.array(cam["projection"])
    axis = np.asarray(cam["toward_camera"])
    pinv = np.linalg.pinv(P[:, :3])
    project = (pixel - P[:, 3]) @ pinv.T
    limits = (
        np.array(np.meshgrid(*[(0, n - 1) for n in field.shape])).reshape(3, -1).T
        * step
        + origin
    )
    zz = np.arange((limits @ axis).min(), (limits @ axis).max() + 0.002, 0.0018)
    pts = project[:, None, :] + zz[None, :, None] * axis
    coord = ((pts - origin) / step).reshape(-1, 3).T
    sdf = map_coordinates(field, coord, order=1, mode="constant", cval=-0.08).reshape(
        pts.shape[:2]
    )
    x, y = pixel.round().astype(int).T
    x = x.clip(0, head_z.shape[1] - 1)
    y = y.clip(0, head_z.shape[0] - 1)
    near = head_z[y, x]
    envelope = volume[y, x]
    surface = np.where(np.isfinite(envelope), envelope, np.maximum(near, anchor @ axis))
    # At a thin wisp several photo rays may disagree by pixels; keep their
    # residual soft. Native skin in front of this photo ray is a true occluder.
    cost = (np.maximum(0, -sdf - 0.00055) / 0.0025) ** 2 + (
        np.maximum(0, near[:, None] + 0.0004 - zz) / 0.0007
    ) ** 2
    cost += 0.25 * ((zz - surface[:, None]) / 0.022) ** 2
    prev = cost[0] + ((zz - anchor @ axis) / 0.0006) ** 2
    arc = np.linalg.norm(np.diff(project, axis=0), axis=1)
    back = []
    dz = (zz[:, None] - zz[None, :]) ** 2
    for i, dx in enumerate(arc, 1):
        v = prev[:, None] + dz / max(0.0017, dx * 0.8) ** 2
        best = v.argmin(0)
        back.append(best)
        prev = cost[i] + v[best, np.arange(len(zz))]
    j = prev.argmin()
    indices = [j]
    for row in reversed(back):
        j = row[j]
        indices.append(j)
    z = gaussian_filter1d(zz[indices[::-1]], 1.1)
    return project + z[:, None] * axis


def extend(case, out, images, count=640):
    case = read(case)
    out = Path(out)
    images = Path(images)
    base = Path(case["baseline_hair"])
    cams = read(case["cameras"])
    rng = np.random.default_rng(9624)
    with np.load(out / "follicles.npz") as f:
        fol = dict(f)
    with np.load(out / "fiber-metadata.npz") as f:
        meta = dict(f)
    with np.load(out / "geometry.npz") as g:
        mesh = Mesh(g["xyz"], g["triangles"])
    guides = fol["guides"]
    root = fol["root"]
    count_main = len(meta["HairMain_host"])
    tree = cKDTree(root[:count_main])
    used = np.zeros(count_main, bool)
    records = []
    summary = {}
    with np.load(out / "photo-volume.npz") as volume:
        field = volume["signed"].astype("f4")
        origin = volume["origin"]
        step = float(volume["step"])
        for name, file in VIEWS.items():
            key = "face" if name == "front" else name
            c = cams[key]
            P = np.array(c["projection"])
            axis = c["toward_camera"]
            mask = (
                np.asarray(Image.open(base / "refs" / (key + "_mask.png")).convert("L"))
                > 127
            )
            matte = (
                np.asarray(Image.open(images / (file + "-alpha.png")).getchannel("A"))
                > 127
            )
            depth = mesh.raster(c, (0, 0, mask.shape[1], mask.shape[0]))[1]
            xy = guides @ P[:, :3].T + P[:, 3]
            x, y = np.moveaxis(xy.round().astype(int), -1, 0)
            x = x.clip(0, mask.shape[1] - 1)
            y = y.clip(0, mask.shape[0] - 1)
            station = np.arange(guides.shape[1])
            eligible = (
                (guides @ axis > depth[y, x] + 0.0002)
                & mask[y, x]
                & (station >= 3)
                & (station < 15)
                & (meta["Guides_layer"][:, None] == 1)
            )
            deficits = mask & ~matte
            budget = round(
                count
                * (
                    {
                        "front": 0.22,
                        "front-left": 0.23,
                        "front-right": 0.19,
                        "left": 0.13,
                        "right": 0.13,
                        "back": 0.10,
                    }[name]
                )
            )
            paths = pathways(
                mask,
                np.load(base / "refs" / (key + "_orientation.npy")),
                xy,
                eligible,
                deficits,
                budget,
                rng,
            )
            keep = 0
            for host, path in paths:
                g, j = divmod(host, guides.shape[1])
                n = np.clip(round(len(path) / 2), 5, 23)
                pi = np.linspace(0, len(path) - 1, n)
                pix = np.stack(
                    [np.interp(pi, np.arange(len(path)), v) for v in path.T], axis=1
                )
                distal = depth_path(
                    pix, c, volume[name], field, origin, step, depth, guides[g, j]
                )
                joined = np.vstack((guides[g, : j + 1], distal[1:]))
                ds = np.r_[
                    0, np.cumsum(np.linalg.norm(np.diff(joined, axis=0), axis=1))
                ]
                if ds[-1] > 0.26 or np.max(np.diff(ds)) > 0.031:
                    continue
                q = np.stack(
                    [
                        np.interp(np.linspace(0, ds[-1], guides.shape[1]), ds, v)
                        for v in joined.T
                    ],
                    axis=1,
                )
                # Reserve a coherent tuft of actual follicles per exterior path.
                distance, ids = tree.query(q[0], k=250)
                ok = (
                    (~used[ids])
                    & (meta["HairMain_layer"][ids] == 1)
                    & (distance < 0.013)
                )
                ids = ids[ok][:26]
                if len(ids) < 4:
                    continue
                chosen = ids[0]
                used[ids] = True
                q += (root[chosen] - q[0]) * (1 - np.linspace(0, 1, len(q)))[
                    :, None
                ] ** 3
                records.append((q, ids, chosen))
                keep += 1
            summary[name] = dict(traced=len(paths), retained=keep)
    if not records:
        raise ValueError("No photo-supported fringe paths were reachable")
    fol["guides"] = np.concatenate(
        (guides, np.stack([v[0] for v in records]).astype("f4"))
    )
    selected = np.asarray([r[2] for r in records])
    for k in list(meta):
        if k.startswith("Guides_"):
            meta[k] = np.concatenate(
                (meta[k], meta["HairMain" + k[len("Guides") :]][selected])
            )
    meta["Guides"] = fol["guides"]
    meta["Guides_radius"][-len(records) :] = 85e-6 * np.linspace(
        1, 0.033, guides.shape[1]
    )
    for i, (q, ids, first) in enumerate(records, len(guides)):
        delta = root[ids] - q[0]
        fol["family"][ids] = i
        fol["macro_pull"][ids] = -delta * 0.56
        fol["medium_pull"][ids] = -delta * 0.13
        fol["micro_pull"][ids] = -delta * 0.12
        fol["finish"][ids] = rng.uniform(0.963, 1.0, len(ids))
    np.savez(out / "follicles.npz", **fol)
    np.savez(out / "fiber-metadata.npz", **meta)
    save(
        out / "photographic-fringe.json",
        dict(
            views=summary,
            bound_follicles=int(used.sum()),
            additional_guides=len(records),
        ),
    )
