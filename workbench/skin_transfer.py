"""CPU texture transfer between the original Tripo surface and the registered ICT UVs."""

from io import BytesIO
from pathlib import Path
import json

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene

from .shape_rig import read_glb


def unit(v):
    return v / np.maximum(1.0e-12, np.linalg.norm(v, axis=-1, keepdims=True))


def scanned_surface(guide):
    doc, blob = read_glb(guide["path"])
    node = next(n for n in doc["nodes"] if n.get("name") == guide["mesh"])
    if any(k in node for k in ("matrix", "rotation", "scale", "translation")) or any(
        doc["nodes"].index(node) in n.get("children", []) for n in doc["nodes"]
    ):
        raise ValueError(
            "Bake source must be registered in its original world coordinates"
        )
    primitives = doc["meshes"][node["mesh"]]["primitives"]
    if len(primitives) != 1:
        raise ValueError("Use the unsegmented bare-head primitive")

    def accessor(i):
        a = doc["accessors"][i]
        v = doc["bufferViews"][a["bufferView"]]
        dtype = {5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "u1"}[a["componentType"]]
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
        item = np.dtype(dtype).itemsize
        return np.ndarray(
            (a["count"], width),
            dtype,
            blob,
            v.get("byteOffset", 0) + a.get("byteOffset", 0),
            (v.get("byteStride", width * item), item),
        )

    def texture(ref):
        img = doc["images"][doc["textures"][ref["index"]]["source"]]
        v = doc["bufferViews"][img["bufferView"]]
        start = v.get("byteOffset", 0)
        with Image.open(BytesIO(blob[start : start + v["byteLength"]])) as im:
            return np.array(im.convert("RGB"))

    pr = primitives[0]
    attr = pr["attributes"]
    xyz = accessor(attr["POSITION"])[:, [0, 2, 1]].copy()
    normals = accessor(attr["NORMAL"])[:, [0, 2, 1]].copy()
    xyz[:, 1] *= -1
    normals[:, 1] *= -1
    xyz = np.asarray(xyz * guide["scale"] + guide["translation"], dtype="f4")
    faces = np.ascontiguousarray(accessor(pr["indices"]).reshape(-1, 3), dtype="i4")
    uv = accessor(attr["TEXCOORD_0"])
    mat = doc["materials"][pr["material"]]
    pbr = mat["pbrMetallicRoughness"]
    images = [
        texture(pbr["baseColorTexture"]),
        texture(mat["normalTexture"]),
        texture(pbr["metallicRoughnessTexture"]),
    ]
    return xyz, normals, faces, uv, images


def lookup(image, uv):
    h, w = image.shape[:2]
    coords = (uv % 1) * [w, h] - 0.5
    grid = np.floor(coords).astype(int)
    u, v = (coords - grid).T
    x, y = grid.T
    a = image[y % h, x % w] * (1 - u[:, None]) + image[y % h, (x + 1) % w] * u[:, None]
    b = (
        image[(y + 1) % h, x % w] * (1 - u[:, None])
        + image[(y + 1) % h, (x + 1) % w] * u[:, None]
    )
    return (a * (1 - v[:, None]) + b * v[:, None]).astype("f4")


def cast(scene, origin, directions):
    h = scene.run(
        np.ascontiguousarray(origin, dtype="f4"),
        np.ascontiguousarray(directions, dtype="f4"),
        output=1,
    )
    return (
        h["primID"],
        np.column_stack((1 - h["u"] - h["v"], h["u"], h["v"])),
        h["tfar"],
    )


def nearest_triangle(points, vertices, faces, tree):
    # Tripo's dense triangulation samples the scan at much finer spacing than the
    # receiver. Project to the nearest candidate triangle and clamp to its edges.
    _, index = tree.query(points, k=6, workers=2)
    best = np.full(len(points), np.inf)
    face = np.empty(len(points), dtype=np.int32)
    bc = np.zeros((len(points), 3), dtype="f4")

    def dot(a, b):
        return np.einsum("ij,ij->i", a, b)

    for fi in index.T:
        a, b, c = vertices[faces[fi]].transpose(1, 0, 2)
        ab, ac, ap = b - a, c - a, points - a
        aa, cc, abac = dot(ab, ab), dot(ac, ac), dot(ab, ac)
        abp, acp = dot(ab, ap), dot(ac, ap)
        den = np.maximum(aa * cc - abac**2, 1e-23)
        u = (cc * abp - abac * acp) / den
        v = (aa * acp - abac * abp) / den
        w = np.stack((1 - u - v, u, v), axis=1)
        inside = np.all(w >= 0, axis=1)
        dist = np.where(
            inside,
            dot(
                ap - u[:, None] * ab - v[:, None] * ac,
                ap - u[:, None] * ab - v[:, None] * ac,
            ),
            np.inf,
        )
        for k, (start, end) in enumerate(((a, b), (b, c), (c, a))):
            line = end - start
            t = np.clip(
                dot(points - start, line) / np.maximum(dot(line, line), 1e-20), 0, 1
            )
            off = points - (start + t[:, None] * line)
            edge = dot(off, off)
            good = edge < dist
            if np.any(good):
                w[good] = 0
                w[good, k] = 1 - t[good]
                w[good, (k + 1) % 3] = t[good]
                dist[good] = edge[good]
        better = dist < best
        best[better] = dist[better]
        face[better] = fi[better]
        bc[better] = w[better]
    return face, bc


def visible_correspondence(receiver, source, positions, normals, triangles, extent):
    """Pair first visible triangles along the receiver normal when its own face is exposed."""
    origins = positions + normals * extent
    directions = -normals
    own, _, _ = cast(receiver, origins, directions)
    candidates = np.flatnonzero(own == triangles)
    hit, bary, _ = cast(source, origins[candidates], directions[candidates]) if len(candidates) else (
        np.empty(0, dtype=int), np.empty((0, 3)), np.empty(0))
    seen = hit >= 0
    return candidates[seen], hit[seen], bary[seen]


def bake(folder):
    folder = Path(folder)
    config = json.loads((folder / "scan.json").read_text())
    size = config["size"]
    p, n, faces, uv, images = scanned_surface(config["guide"])
    if not all(im.shape[:2] == (4096, 4096) for im in images[:2]):
        raise ValueError(
            "Native base color and normal maps must be 4096 square for this authoring stage"
        )
    target_path = folder.parent / "master-cage" / "skin-target.npy"
    displaced = None
    if target_path.is_file():
        target = np.load(target_path, mmap_mode="r")
        if target.shape != p.shape:
            raise ValueError("Filtered scan topology differs from texture source")
        displaced = np.linalg.norm(target - p, axis=1)
    if config.get("separate_hair_faces"):
        with np.load(config["separate_hair_faces"], allow_pickle=False) as partition:
            hair = partition["hair"]
        if hair.dtype != bool or hair.shape != (len(faces),) or hair.all():
            raise ValueError("Facial hair partition differs from the source primitive")
        faces = np.ascontiguousarray(faces[~hair])
    geo = np.load(folder / "receiver.npz")
    dst, atlas, tri = geo["pos"], geo["uv"], geo["tri"]
    normal, tangent, sign = geo["normal"], geo["tangent"], geo["sign"]
    basis = geo["canonical"]
    points = np.column_stack((atlas, np.zeros(len(atlas), dtype="f4"))).astype("f4")
    domain, source = EmbreeScene(), EmbreeScene()
    _domain_mesh = TriangleMesh(domain, points, tri)
    _master_geometry = TriangleMesh(source, p, faces)
    exterior_scene = None
    if config.get("visible_source"):
        exterior_scene = EmbreeScene()
        receiver_geometry = TriangleMesh(exterior_scene, np.ascontiguousarray(dst, dtype="f4"), tri)
        extent = np.linalg.norm(np.maximum(p.max(0), dst.max(0)) - np.minimum(p.min(0), dst.min(0)))
    centroids = p[faces].mean(axis=1)
    tree = cKDTree(centroids)
    lo, hi = dst[:, 2].min(), dst[:, 2].max()
    neck_ids = np.flatnonzero(
        (centroids[:, 2] > lo - 0.02 * (hi - lo))
        & (centroids[:, 2] < lo + 0.42 * (hi - lo))
    )
    samples = lookup(images[0], uv[faces[neck_ids]].mean(1))
    neck_ids = neck_ids[
        (samples[:, 0] > 60)
        & (samples[:, 0] > 1.12 * samples[:, 2])
        & (samples[:, 0] > 1.035 * samples[:, 1])
    ]
    neck_tree = cKDTree(centroids[neck_ids]) if len(neck_ids) else None

    channels = 9 if config.get("source_pbr") else 7
    out = np.zeros((size, size, channels), dtype="u1")
    filled = np.zeros((size, size), bool)
    head_height = float(np.ptp(dst[:, 2]))
    front_y = p[:, 1].min() - 0.02
    front = np.array([0, -1, 0], dtype="f4")
    horizontal = (np.arange(size) + 0.5) / size
    for row in range(0, size, 32):
        last = min(size, row + 32)
        xx, yy = np.meshgrid(horizontal, 1 - (np.arange(row, last) + 0.5) / size)
        origins = np.column_stack((xx.ravel(), yy.ravel(), np.ones(xx.size)))
        idx, bary, _ = cast(domain, origins, np.broadcast_to([0, 0, -1], origins.shape))
        pix = np.flatnonzero(idx >= 0)
        if not len(pix):
            continue
        ids = tri[idx[pix]]
        bc = bary[pix]
        interpolate = lambda attr: np.einsum("ij,ijk->ik", bc, attr[ids])
        pos = interpolate(dst)
        ref = interpolate(basis)
        dn = unit(interpolate(normal))
        dt = unit(interpolate(tangent))
        ds = np.sign(interpolate(sign[:, None]))
        facial = (ref[:, 1] < -0.055) & (abs(ref[:, 0]) < 0.064) & (ref[:, 2] > -0.082)
        orbital = np.zeros(len(pos), dtype=bool)
        for side, rim in zip(("R", "L"), geo["eye_rims"], strict=True):
            measured = config.get("apertures", {}).get(side)
            if measured:
                upper, lower = map(np.asarray, measured)
            else:
                upper = rim[[0, 1, 2, 3]][:, [0, 2]]
                lower = rim[[0, 5, 4, 3]][:, [0, 2]]
            upper = upper[np.argsort(upper[:, 0])]
            lower = lower[np.argsort(lower[:, 0])]
            x = pos[:, 0]
            top = np.interp(x, upper[:, 0], upper[:, 1])
            bottom = np.interp(x, lower[:, 0], lower[:, 1])
            span = np.ptp(upper[:, 0])
            visible = facial & (x > upper[0, 0]) & (x < upper[-1, 0])
            in_eye = visible & (pos[:, 2] < top) & (pos[:, 2] > bottom)
            pos[in_eye, 2] = np.where(
                pos[in_eye, 2] > (top[in_eye] + bottom[in_eye]) / 2,
                top[in_eye] + 0.002 * head_height,
                bottom[in_eye] - 0.002 * head_height,
            )
            orbital |= (
                visible
                & (pos[:, 2] < top + 0.22 * span)
                & (pos[:, 2] > bottom - 0.22 * span)
            )
        fi, w = nearest_triangle(pos, p, faces, tree)
        if orbital.any():
            origins = pos[orbital].copy()
            origins[:, 1] = front_y
            # Test successive physical layers. A correct eyelash albedo on a
            # projecting bristle does not belong on the lower lid beneath it.
            receivers = np.flatnonzero(orbital)
            best = np.full(len(pos), np.inf)
            for _ in range(8):
                hits, bary, depth = cast(
                    source, origins, np.broadcast_to(-front, origins.shape)
                )
                valid = hits >= 0
                ray = np.flatnonzero(valid)
                if not len(ray):
                    break
                at = receivers[ray]
                yy = origins[ray, 1] + depth[ray]
                diff = np.abs(yy - pos[at, 1])
                source_n = unit(np.einsum("ij,ijk->ik", bary[ray], n[faces[hits[ray]]]))
                select = (diff < np.minimum(best[at], 0.015 * head_height)) & (
                    (source_n * dn[at]).sum(1) > 0.35
                )
                chosen, pick = at[select], ray[select]
                fi[chosen], w[chosen], best[chosen] = (
                    hits[pick],
                    bary[pick],
                    diff[select],
                )
                further = yy < pos[at, 1] + 0.015 * head_height
                if not further.any():
                    break
                receivers = at[further]
                origins = origins[ray[further]].copy()
                origins[:, 1] = yy[further] + 0.00012 * head_height
        if exterior_scene is not None:
            # Preserve source-facing bristle and pore samples, using an actual
            # receiver visibility test to avoid painting a separate occluder on a fold.
            at, hit, weights = visible_correspondence(exterior_scene, source, interpolate(dst),
                                                       dn, idx[pix], extent)
            fi[at], w[at] = hit, weights
        pi = pix
        corners = faces[fi]
        ok = np.ones(len(pos), dtype=bool)
        st = uv[corners]
        tex = np.einsum("ij,ijk->ik", w, st)
        color = lookup(images[0], tex)
        collar = (ref[:, 2] < -0.078) & (
            (color[:, 0] < 58) | (color[:, 0] < 1.06 * color[:, 2])
        )
        if neck_tree is not None and collar.any():
            nf, nw = nearest_triangle(pos[collar], p, faces[neck_ids], neck_tree)
            corners[collar] = faces[neck_ids[nf]]
            w[collar] = nw
            st[collar] = uv[corners[collar]]
            tex[collar] = np.einsum("ij,ijk->ik", nw, st[collar])
            color[collar] = lookup(images[0], tex[collar])
        metallic_roughness = lookup(images[2], tex)
        detail = lookup(images[1], tex) / 127.5 - 1
        sp = p[corners]
        ab, ac = sp[:, 1] - sp[:, 0], sp[:, 2] - sp[:, 0]
        s1, s2 = st[:, 1] - st[:, 0], st[:, 2] - st[:, 0]
        det = s1[:, 0] * s2[:, 1] - s1[:, 1] * s2[:, 0]
        handed = np.where(det >= 0, 1.0, -1.0)[:, None]
        sn = unit(np.einsum("ij,ijk->ik", w, n[corners]))
        sta = unit((ab * s2[:, 1, None] - ac * s1[:, 1, None]) * handed)
        sta = unit(sta - sn * (sn * sta).sum(1)[:, None])
        sbit = unit(np.cross(sn, sta)) * (-handed)
        world = unit(
            sta * detail[:, 0, None]
            + sbit * detail[:, 1, None]
            + sn * detail[:, 2, None]
        )
        target_n = dn[ok]
        target_t = dt[ok]
        target_b = unit(np.cross(target_n, target_t)) * ds[ok]
        nt = unit(
            np.column_stack(
                (
                    (world * target_t).sum(1),
                    (world * target_b).sum(1),
                    (world * target_n).sum(1),
                )
            )
        )
        if displaced is not None:
            # A removed whisker can carry a surface normal parallel to the
            # cheek. Transport its intrinsic PBR detail into the fitted skin
            # frame without embossing the removed whisker's geometric normal.
            removed = np.einsum("ij,ij->i", w, displaced[corners])
            amount = np.clip(removed / (0.0018 * head_height), 0, 1)[:, None]
            amount *= np.clip((1 - (sn * dn).sum(axis=1)[:, None]) * 2, 0, 1)
            aligned = unit(sta - dn * (dn * sta).sum(axis=1)[:, None])
            cross = unit(np.cross(dn, aligned)) * (-handed)
            transported = unit(
                aligned * detail[:, :1] + cross * detail[:, 1:2] + dn * detail[:, 2:]
            )
            local_normal = np.column_stack(
                (
                    (transported * target_t).sum(1),
                    (transported * target_b).sum(1),
                    (transported * target_n).sum(1),
                )
            )
            nt = unit(nt * (1 - amount) + local_normal * amount)
        local = out[row:last].reshape(-1, channels)
        local[pi, :3] = color.clip(0, 255).astype("u1")
        local[pi, 3:6] = np.rint((nt + 1) * 127.5).clip(0, 255).astype("u1")
        if config.get("source_pbr"):
            local[pi, 6:9] = np.rint(metallic_roughness).clip(0, 255).astype("u1")
        else:
            local[pi, 6] = metallic_roughness[:, 1].clip(0, 255).astype("u1")
        filled[row:last].reshape(-1)[pi] = True
    # Pad all island edges before mipmapping.
    nearest = distance_transform_edt(
        ~filled, return_distances=False, return_indices=True
    )
    for i in range(channels):
        plane = out[:, :, i]
        plane[~filled] = plane[nearest[0][~filled], nearest[1][~filled]]
    for name, data in (
        ("albedo", out[:, :, :3]),
        ("normal", out[:, :, 3:6]),
        ("roughness", out[:, :, 7 if channels == 9 else 6]),
    ):
        Image.fromarray(data).save(folder / (name + ".png"))
    if channels == 9:
        Image.fromarray(out[:, :, 6:9]).save(folder / "metallic-roughness.png")
    (folder / "coverage.json").write_text(
        json.dumps({"atlas_pixels": int(filled.sum()), "size": size})
    )


if __name__ == "__main__":
    import sys

    bake(sys.argv[1])

def optical_albedo(guide, apertures, optics, folder, size):
    """Sample only documented open-eye coverage into planar globe UVs from the immutable GLB."""
    from .skin_gate import inside
    from .tripo import digest
    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    p, _, faces, uv, images = scanned_surface(guide)
    scene = EmbreeScene()
    geometry = TriangleMesh(scene, p, faces)
    u = 2 * (np.arange(size) + 0.5) / size - 1
    xx, zz = np.meshgrid(u, -u)
    report = {"source_sha256": digest(guide["path"]), "size": size, "eyes": {}}
    for side, optic in optics.items():
        center, radius = np.asarray(optic["center"]), float(optic["radius"])
        if radius <= 0 or not np.isfinite(center).all():
            raise ValueError("Invalid globe registration")
        xz = np.column_stack((center[0] + radius * xx.ravel(), center[2] + radius * zz.ravel()))
        upper, lower = map(np.asarray, apertures[side])
        valid = inside(xz, np.vstack((upper, lower[-2:0:-1])))
        origins = np.zeros((int(valid.sum()), 3), "f4")
        origins[:, [0, 2]] = xz[valid]
        origins[:, 1] = p[:, 1].min() - np.ptp(p[:, 1])
        hits, bc, _ = cast(scene, origins, np.broadcast_to([0, 1, 0], origins.shape))
        if not len(hits) or np.any(hits < 0):
            raise ValueError("Measured optical aperture misses source triangles")
        tex = np.einsum("ij,ijk->ik", bc, uv[faces[hits]])
        rgba = np.zeros((size * size, 4), dtype="u1")
        rgba[valid, :3] = np.rint(lookup(images[0], tex)).astype("u1")
        rgba[valid, 3] = 255
        path = folder / ("eye-" + side + ".png")
        Image.fromarray(rgba.reshape(size, size, 4)).save(path)
        report["eyes"][side] = dict(covered_texels=len(hits), source_triangles=len(np.unique(hits)),
                                    sha256=digest(path))
    (folder / "coverage.json").write_text(json.dumps(report, indent=2))
    return report
