"""Measure imported cards and follicles against actual posed triangles, including ear folds."""

import json
import tempfile
from pathlib import Path

import numpy as np

from ..skin_transfer import EmbreeScene, TriangleMesh, cast
from ..strand_binding import frame, rooted, triangle_feet, unit
from ..strand_clearance import Probe
from .asset_scene import load_case


def rigid_fit(source, target):
    x, y = source.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((source - x).T @ (target - y))
    u[:, -1] *= np.linalg.det(u @ vt)
    rotation = u @ vt
    return rotation, y - x @ rotation


def surface(cfg):
    """Use signed pose positions with topology-matched UVs from lookdev."""
    with np.load(cfg["surface"]) as archive:
        result = {key: archive[key] for key in ("xyz", "triangles", "uv")}
    if "rest" in cfg:
        with np.load(cfg["rest"]) as neutral, np.load(cfg["topology"]) as topology:
            if (
                not np.array_equal(result["triangles"], topology["head"])
                or result["xyz"].shape != neutral["head"].shape
            ):
                raise ValueError("UV source and signed neutral have different topology")
            result["xyz"] = neutral["head"]
    return result


def read_poses(cfg, rest):
    out = {}
    for name, source in cfg["poses"].items():
        loaded = np.load(source, allow_pickle=False)
        if isinstance(loaded, np.lib.npyio.NpzFile):
            with loaded as archive:
                posed = archive["head"]
        else:
            posed = loaded
        if posed.shape != rest.shape or not np.isfinite(posed).all():
            raise ValueError(f"Invalid posed surface for {name}")
        out[name] = posed
    if "neutral" not in out or not np.allclose(out["neutral"], rest, atol=2e-7, rtol=0):
        raise ValueError("Pose topology or neutral does not match the rest surface")
    return out


def bind(probe, vertices, triangles, points):
    ids = probe.query(vertices, triangles, points[:, None]).ravel()
    face = vertices[triangles[ids]].astype(float)
    axes = np.stack(
        (face[:, 1] - face[:, 0], face[:, 2] - face[:, 0], frame(face)[:, 2]), axis=-1
    )
    affine = np.linalg.solve(axes, (points - face[:, 0])[..., None])[..., 0]
    if (
        np.linalg.norm(rooted(vertices, triangles, ids, affine) - points, axis=1).max()
        > 1e-6
    ):
        raise ValueError("Imported root binding failed at rest")
    return ids, affine.astype("f4")


class Skin:
    def __init__(self, vertices, triangles):
        self.v = np.ascontiguousarray(vertices, "f4")
        self.t = np.ascontiguousarray(triangles, "i4")
        self.scene = EmbreeScene()
        self.model = TriangleMesh(self.scene, self.v, self.t)
        self.normals = frame(self.v[self.t])[:, 2]

    def crossing(self, a, b):
        """Finite edges, two-sided surface, with endpoint tolerances in metres."""
        delta = b - a
        direction = unit(delta)
        size = np.linalg.norm(delta, axis=1)
        rows, ids, pos = [], [], []
        for start in range(0, len(a), 80000):
            sl = slice(start, start + 80000)
            ix, _, distance = cast(
                self.scene, a[sl] + 1e-6 * direction[sl], direction[sl]
            )
            hit = (ix >= 0) & (distance < size[sl] - 2e-6)
            rows.append(np.flatnonzero(hit) + start)
            ids.append(ix[hit])
            pos.append(a[sl][hit] + direction[sl][hit] * (1e-6 + distance[hit, None]))
        return np.concatenate(rows), np.concatenate(ids), np.concatenate(pos)

    def all_crossings(self, a, b):
        index, face, hits = self.crossing(a, b)
        rows, faces, positions = [index], [face], [hits]
        for _ in range(32):
            if not len(index):
                break
            # Step into the interval so an ear fold sharing the same chord is tested too.
            direction = unit(b[index] - a[index])
            alive = np.linalg.norm(b[index] - hits, axis=1) > 1e-5
            index, hits, direction = index[alive], hits[alive], direction[alive]
            if not len(index):
                break
            ix, face, hits = self.crossing(hits + direction * 4e-6, b[index])
            index = index[ix]
            rows.append(index)
            faces.append(face)
            positions.append(hits)
        else:
            raise ValueError("Unresolved repeated intersections on one interval")
        return np.concatenate(rows), np.concatenate(faces), np.vstack(positions)


def card_crossings(skin, x, tri):
    edges = np.stack((tri, np.roll(tri, -1, axis=1)), axis=-1).reshape(-1, 2)
    i, face, hit = skin.all_crossings(x[edges[:, 0]], x[edges[:, 1]])
    # A head edge can pierce the middle of a large card without crossing a card edge.
    card = Skin(x, tri)
    hedge = np.stack((skin.t, np.roll(skin.t, -1, axis=1)), axis=-1).reshape(-1, 2)
    j, cf, hhit = card.all_crossings(skin.v[hedge[:, 0]], skin.v[hedge[:, 1]])
    return np.r_[i // 3, cf], np.r_[face, j // 3], np.vstack((hit, hhit))


def signed(probe, skin, x):
    ids = probe.query(skin.v, skin.t, x[:, None]).ravel()
    feet, _ = triangle_feet(x, skin.v[skin.t[ids]])
    n = skin.normals[ids]
    return np.einsum("ij,ij->i", x - feet, n), n


def scalp_frame(v, posed, cfg):
    ids = np.asarray(
        cfg.get("rigid_vertices", np.flatnonzero(v[:, 2] > np.quantile(v[:, 2], 0.91))),
        int,
    )
    rot, shift = rigid_fit(v[ids].astype(float), posed[ids].astype(float))
    return (
        rot,
        shift,
        float(np.linalg.norm(v[ids] @ rot + shift - posed[ids], axis=1).max() * 1000),
    )


def shaft_crossings(skin, x, segments, owners):
    bad, pos, exiting, _, _ = shaft_events(skin, x, segments, owners)
    return bad, pos, len(exiting)


def shaft_events(skin, x, segments, owners):
    a, b = x[segments], x[segments + 1]
    hit, face, pos = skin.all_crossings(a, b)
    inward = np.einsum("ij,ij->i", b[hit] - a[hit], skin.normals[face]) < 0
    order = np.lexsort((np.linalg.norm(pos - a[hit], axis=1), segments[hit]))
    _, first = np.unique(owners[segments[hit[order]]], return_index=True)
    allowed = np.zeros(len(hit), bool)
    allowed[order[first]] = ~inward[order[first]]
    return (
        segments[hit[~allowed]],
        pos[~allowed],
        segments[hit[allowed]],
        segments[hit],
        inward,
    )


def audit(path, folder="geometry", label="clearance", *, select=False, swept=True):
    root, cfg = load_case(path)
    probe = Probe(Path(tempfile.gettempdir()) / "workbench-strand-probe")
    s = surface(cfg)
    v, t = s["xyz"], s["triangles"]
    poses = read_poses(cfg, v)
    out = root / ("bindings" if folder == "qualified" else "source-bindings")
    out.mkdir(exist_ok=True)
    skins = {k: Skin(p, t) for k, p in poses.items()}
    result = {}
    for layer in cfg["layers"]:
        for name in layer["objects"]:
            with np.load(root / folder / (name + ".npz")) as z:
                x = z["xyz"]
                geom = {k: z[k] for k in z.files if k != "xyz"}
            if select:
                if "tri" in geom:
                    continue
                x = x + np.load(root / "corridors" / (name + ".npy"))
            row = {}
            if "counts" in geom:
                counts = geom["counts"]
                starts = np.cumsum(counts, dtype="i8") - counts
                owner = np.repeat(np.arange(len(counts)), counts)
                ends = starts + counts - 1
                seg = np.flatnonzero(np.arange(len(x)) != ends[owner])
                h, b = bind(probe, v, t, x[starts])
                np.savez_compressed(out / (name + ".npz"), host=h, bind=b)
                retained = np.ones(len(counts), bool)
            for pose, skin in skins.items():
                rot, shift, rigid_error = scalp_frame(v, skin.v, cfg)
                if "tri" in geom:
                    moved = (x @ rot + shift).astype("f4")
                    cf, hf, _ = card_crossings(skin, moved, geom["tri"])
                    row[pose] = {
                        "intersecting_card_triangles": len(np.unique(cf)),
                        "card_skin_pairs": len(np.unique(np.c_[cf, hf], axis=0)),
                        "rigid_anchor_max_mm": rigid_error,
                    }
                    continue
                q = frame(v[t[h]]).transpose(0, 2, 1) @ frame(skin.v[t[h]])
                placed = rooted(skin.v, t, h, b)
                moved = (
                    placed[owner]
                    + np.einsum("ij,ijk->ik", x - x[starts[owner]], q[owner])
                ).astype("f4")
                hit, _, exits, events, _ = shaft_events(skin, moved, seg, owner)
                failed = np.zeros(len(counts), bool)
                failed[owner[hit]] = True
                radius_contacts = 0
                if swept:
                    # Inspect the real tapered radius of every finite segment. Preserve its
                    # one contiguous seating in skin up to its first clear exterior segment.
                    pair = np.stack((seg, seg + 1), axis=1)
                    contact = probe.query(
                        skin.v, t, moved[pair], geom["radius"][pair], seated=False
                    ).ravel()
                    depth, _ = signed(probe, skin, moved[starts])
                    last_exit = np.full(len(counts), -1)
                    last_exit[owner[exits]] = exits
                    seated = (depth <= geom["radius"][starts] + 2e-6) | (last_exit >= 0)
                    after_root = seg > last_exit[owner[seg]]
                    clear = ~contact & after_root
                    first_clear = np.full(len(counts), len(x))
                    np.minimum.at(first_clear, owner[seg[clear]], seg[clear])
                    remote = (
                        contact
                        & after_root
                        & ((seg > first_clear[owner[seg]]) | ~seated[owner[seg]])
                    )
                    radius_contacts = int(remote.sum())
                    failed[owner[seg[remote]]] = True
                    # A completely buried fibre may have no crossing at all.
                    fully_buried = (depth < -geom["radius"][starts]) & (last_exit < 0)
                    fully_buried[owner[events]] = False
                    failed |= fully_buried
                retained &= ~failed
                row[pose] = {
                    "native_root_exits": len(exits),
                    "shaft_contacts": len(hit),
                    "radius_contacts_after_emergence": radius_contacts,
                    "affected_curves": int(failed.sum()),
                    "max_binding_error_mm": float(
                        np.linalg.norm(moved[starts] - placed, axis=1).max() * 1000
                    ),
                }
            if select:
                if not retained.any():
                    raise ValueError(f"No qualified artist curves in {name}")
                np.save(root / "corridors" / (name + "-keep.npy"), retained)
            result[name] = row
            print(name, row["neutral"], flush=True)
    (root / (label + ".json")).write_text(json.dumps(result, indent=2), encoding="utf8")
    return result
