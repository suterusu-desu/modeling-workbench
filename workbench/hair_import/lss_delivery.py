"""Deploy the imported artist polylines with their original corners, radii and follicle bindings."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ..shape_rig import read_glb
from ..strand_binding import rooted
from ..strand_lss import LineAsset, MATERIAL, json_file, yup
from ..strand_validate import MAX_GROOM_SEGMENTS, accessor
from ..trials import fingerprint
from .asset_scene import load_case
from .corridors import surface
from .pigment import card_srgb


def subdivide(p, radius, count):
    """Insert collinear stations, retaining every original corner and taper sample."""
    n = len(p)
    if count < n or n < 2:
        raise ValueError("Subdivision cannot remove authored curve stations")
    if n == count:
        return p, radius
    lengths = np.linalg.norm(np.diff(p, axis=0), axis=1).astype(float)
    if lengths.sum() <= 0:
        raise ValueError("Zero-length artist strand")
    share = (count - n) * lengths / lengths.sum()
    extra = np.floor(share).astype(int)
    extra[np.argsort(extra - share, kind="stable")[: count - n - extra.sum()]] += 1
    spans = 1 + extra
    index = np.repeat(np.arange(n - 1), spans)
    step = np.arange(count - 1) - np.repeat(np.cumsum(spans) - spans, spans)
    u = (step / spans[index]).astype("f4")
    return (
        np.vstack((p[index] + (p[index + 1] - p[index]) * u[:, None], p[-1])),
        np.r_[radius[index] + (radius[index + 1] - radius[index]) * u, radius[-1]],
    )


def optical(info, explicit):
    opt = {**info.get("optics", {}), **explicit}
    if (
        not {"Melanin", "Melanin Redness", "Roughness", "Radial Roughness", "IOR"}
        <= opt.keys()
    ):
        raise ValueError(
            "Specify the imported curve pigment and roughness in the recipe"
        )
    rgb = (
        np.array(
            card_srgb(opt["Melanin"], opt["Melanin Redness"], opt["Radial Roughness"])
        )
        / 255
    )
    linear = np.where(
        rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4
    ).tolist()
    return {
        **MATERIAL,
        "baseColor": linear,
        "diffuseReflectionTint": linear,
        "melanin": opt["Melanin"],
        "melaninRedness": opt["Melanin Redness"],
        "longitudinalRoughness": opt["Roughness"],
        "azimuthalRoughness": opt["Radial Roughness"],
        "ior": opt["IOR"],
    }, opt.get("Coat", 0.0)


def guide_selection(donors, root_xyz, budget):
    """Prefer actual simulation guides. Fill spatial gaps by reusing existing artist fibres."""
    count = min(len(donors), budget)
    if count < 3:
        raise ValueError(
            "Scalp simulation needs at least three distinct source guides or fibres"
        )
    native = [i for i, d in enumerate(donors) if d[0]]
    selected = native[:count]
    if not selected:
        selected = [int(np.argmin(np.linalg.norm(root_xyz - root_xyz.mean(0), axis=1)))]
    dist = cKDTree(root_xyz[selected]).query(root_xyz)[0]
    dist[selected] = -1
    while len(selected) < count:
        pick = int(np.argmax(dist))
        selected.append(pick)
        dist = np.minimum(dist, np.linalg.norm(root_xyz - root_xyz[pick], axis=1))
        dist[pick] = -1
    return selected


def guide_points(p, r, count):
    """Sample a longer non-rendering simulation guide at uniform arc stations."""
    if len(p) <= count:
        return subdivide(p, r, count)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    take = np.r_[True, np.diff(arc) > 0]
    if take.sum() < 2:
        raise ValueError("Degenerate artist simulation guide")
    u = np.linspace(0, arc[-1], count)
    return np.column_stack(
        [np.interp(u, arc[take], axis[take]) for axis in p.T]
    ), np.interp(u, arc[take], r[take])


def emit(path, destination=None):
    root, cfg = load_case(path)
    dst = Path(destination) if destination else root / "deployment"
    dst.mkdir(exist_ok=True)
    rest = surface(cfg)
    tri = rest["triangles"]
    v = rest["xyz"]
    props = json.loads((root / "qualified/objects.json").read_text())
    mats = []
    coats = []
    items = {}
    donors = []
    roots = []
    for layer in cfg["layers"]:
        if layer["role"] == "cards":
            continue
        for i, name in enumerate(layer["objects"]):
            with np.load(root / "qualified" / (name + ".npz")) as z:
                geom = dict(z)
            with np.load(root / "bindings" / (name + ".npz")) as z:
                h, b = z["host"], z["bind"]
            n = geom["counts"]
            ss = np.cumsum(n) - n
            xyz = geom["xyz"]
            rr = geom["radius"]
            rgb, coat = optical(props[name], layer.get("optics", {}))
            idx = next(
                (i for i, (_, m) in enumerate(mats) if m == rgb and coats[i] == coat),
                len(mats),
            )
            if idx == len(mats):
                mats.append((name, rgb))
                coats.append(coat)
            tag = layer["name"] + (str(i + 1) if len(layer["objects"]) > 1 else "")
            # Clamp only the sampled *UV foot* at an edge. _BIND keeps the
            # exact affine root, including any signed native skin insertion.
            bary = np.c_[1 - b[:, :2].sum(1), b[:, :2]].clip(0, 1)
            uv = np.einsum("ij,ijk->ik", bary / bary.sum(1)[:, None], rest["uv"][h])
            record = dict(
                x=xyz,
                r=rr,
                n=n,
                st=ss,
                h=h,
                b=b,
                uv=uv,
                material=idx,
                role=layer["role"],
                tag=tag,
            )
            items[name] = record
    if not items:
        return {}
    # Some artist guide roots intentionally float in the canopy. Use guides
    # seated within the actual rendered scalp's follicle envelope for physics.
    scalp = [o for o in items.values() if o["role"] == "strands"]
    if scalp:
        extent = max(np.max(np.abs(o["b"][:, 2])) for o in scalp) + 2e-6
        for name, o in items.items():
            if o["role"] not in {"guides", "strands"}:
                continue
            native = o["role"] == "guides"
            eligible = (
                np.flatnonzero(abs(o["b"][:, 2]) <= extent)
                if native
                else np.arange(len(o["n"]))
            )
            donors.extend((native, name, int(j)) for j in eligible)
            roots.extend(o["x"][o["st"][eligible]])
    picks = (
        guide_selection(donors, np.asarray(roots), cfg.get("guide_count", 1600))
        if roots
        else []
    )
    guide_roots = np.asarray(roots)[picks] if picks else None
    tree = cKDTree(guide_roots) if picks else None
    dest = dst / "rtxcr"
    dest.mkdir(exist_ok=True)
    combined = LineAsset(mats)
    for mat, coat in zip(combined.doc["materials"], coats, strict=True):
        mat["extras"] = {"cyclesCoat": coat}
    docket = []
    first = 0
    groups = {}
    checks = {}

    def write(tag, role, rows, stations):
        nonlocal first
        curves = []
        radii = []
        host = []
        coords = []
        uv = []
        material_ids = []
        for src, j in rows:
            o = items[src]
            sl = slice(o["st"][j], o["st"][j] + o["n"][j])
            sample = guide_points if role == "guides" else subdivide
            p, r = sample(o["x"][sl], o["r"][sl], stations)
            curves.append(p)
            radii.append(r)
            host.append(o["h"][j])
            coords.append(o["b"][j])
            uv.append(o["uv"][j])
            material_ids.append(o["material"])
        curves = np.asarray(curves, "f4")
        data = {
            tag: curves,
            tag + "_radius": np.asarray(radii, "f4"),
            tag + "_host": np.asarray(host, "u4"),
            tag + "_bind": np.asarray(coords, "f4"),
            tag + "_uv": np.asarray(uv, "f4"),
        }
        mids = np.asarray(material_ids, "i4")
        bindings = None
        if role == "strands":
            distance, idx = tree.query(curves[:, 0], k=3)
            weight = 1 / np.maximum(distance, 1e-8) ** 2
            bindings = (
                idx.astype("u4"),
                (weight / weight.sum(1)[:, None]).astype("f4"),
            )
        start = 0 if role == "guides" else first
        combined.group(
            tag,
            data,
            bindings,
            portable=False,
            first_strand=start,
            material_ids=mids,
            rigid_to_host=role == "facial",
        )
        ex = LineAsset(mats)
        for mat, coat in zip(ex.doc["materials"], coats, strict=True):
            mat["extras"] = {"cyclesCoat": coat}
        ex.group(tag, data, None, portable=True, first_strand=0, material_ids=mids)
        ex.save(dest / (tag + ".gltf"))
        segments = len(rows) * (stations - 1)
        groups[tag] = {
            "strands": len(rows),
            "pointsPerStrand": stations,
            "segments": segments,
            "firstStrand": start,
            "role": role,
        }
        if role != "guides":
            first += len(rows)
        error = (
            np.linalg.norm(
                rooted(v, tri, data[tag + "_host"], data[tag + "_bind"]) - curves[:, 0],
                axis=1,
            ).max()
            * 1000
        )
        if error > 0.001:
            raise ValueError(f"{tag} has detached deployment roots")
        checks[tag] = {"root_max_mm": float(error), "native_fibres": len(rows)}
        # Reopen and compare against actual evaluated coordinates after the file is closed.
        for material in np.unique(mids):
            subset = np.flatnonzero(mids == material)
            streams = {
                "_HOST": data[tag + "_host"][subset],
                "_BIND": data[tag + "_bind"][subset],
                "_STRAND": (subset + start).astype("u4"),
            }
            if bindings:
                streams.update(
                    _GUIDES=bindings[0][subset], _GUIDE_WEIGHTS=bindings[1][subset]
                )
            docket.append(
                (
                    tag,
                    int(material),
                    hashlib.sha256(yup(curves[subset]).tobytes()).digest(),
                    hashlib.sha256(data[tag + "_radius"][subset].tobytes()).digest(),
                    stations,
                    {
                        key: hashlib.sha256(
                            np.repeat(v, stations, axis=0).tobytes()
                        ).digest()
                        for key, v in streams.items()
                    },
                )
            )

    for name, o in items.items():
        if o["role"] == "guides":
            continue
        n = o["n"]
        bins = np.array(
            sorted(
                set(
                    [
                        4,
                        8,
                        12,
                        16,
                        20,
                        24,
                        28,
                        32,
                        40,
                        48,
                        64,
                        80,
                        96,
                        128,
                        160,
                        192,
                        256,
                        *n[n > 256],
                    ]
                )
            )
        )
        assigned = bins[np.searchsorted(bins, n)]
        for k in np.unique(assigned):
            ids = np.flatnonzero(assigned == k)
            write(o["tag"] + "-" + str(k), o["role"], [(name, j) for j in ids], int(k))
    if picks:
        write("Guides", "guides", [(donors[j][1], donors[j][2]) for j in picks], 32)
    combined.save(dst / "groom.glb")
    segments = sum(row["segments"] for row in groups.values())
    if segments > MAX_GROOM_SEGMENTS:
        raise ValueError(f"Runtime segment budget exceeded: {segments}")
    doc, buf = read_glb(dst / "groom.glb")
    meshes = {m["name"]: m for m in doc["meshes"]}
    for tag, mat, positions, radii, stations, streams in docket:
        pr = next(p for p in meshes[tag]["primitives"] if p["material"] == mat)
        ix = accessor(doc, buf, pr["indices"])
        table = json.loads((dest / (tag + ".gltf")).read_text())
        blob = (dest / (tag + ".bin")).read_bytes()
        pp = next(p for p in table["meshes"][0]["primitives"] if p["material"] == mat)
        if "indices" in pp or pp["mode"] != 1 or pr["mode"] != 1:
            raise ValueError("Invalid RTXCR or Bureau line topology")
        for attr, digest in (
            ("POSITION", positions),
            ("_RADIUS", radii),
            ("TEXCOORD_0", None),
        ):
            val = accessor(doc, buf, pr["attributes"][attr])
            if (
                digest and hashlib.sha256(val.tobytes()).digest() != digest
            ) or not np.array_equal(
                val[ix], accessor(table, blob, pp["attributes"][attr])
            ):
                raise ValueError(
                    f"Exported {attr} failed artist/RTXCR readback for {tag}"
                )
        for key, expected in streams.items():
            deployed = accessor(doc, buf, pr["attributes"][key])
            if hashlib.sha256(deployed.tobytes()).digest() != expected:
                raise ValueError(f"Changed {tag} follicle binding {key}")
            if key == "_GUIDE_WEIGHTS" and not np.allclose(
                deployed[::stations].sum(1), 1, atol=1e-6
            ):
                raise ValueError("Unnormalized guide weights")
            if key == "_GUIDES" and deployed.max() >= len(picks):
                raise ValueError("Out-of-range guide index")
    contract = (
        json.loads(Path(cfg["contract"]).read_text()) if cfg.get("contract") else {}
    )
    head = {
        "mesh": "Head",
        "lod": 0,
        "trianglesSHA256": hashlib.sha256(tri.astype("<u4").tobytes()).hexdigest(),
        "triangleOrder": "native neutral Blender loop triangles",
        "binding": "p0 + e*(p1-p0) + f*(p2-p0) + n*unitNormal",
    }
    if cfg.get("dna_sha256"):
        head["dnaSHA256"] = cfg["dna_sha256"]
    if contract.get("head") and any(
        contract["head"].get(k) != head.get(k) for k in ("trianglesSHA256", "dnaSHA256")
    ):
        raise ValueError("Simulation contract is for a different head")
    manifest = {
        "schema": "bureau.groom/1",
        "geometry": "groom.glb",
        "units": "metres",
        "axis": "right-handed Y-up",
        "head": head,
        "groups": groups,
        "renderStrands": first,
        "renderSegments": sum(
            q["segments"] for q in groups.values() if q["role"] != "guides"
        ),
        "guideCount": len(picks),
        "pointsPerGuide": 32 if picks else 0,
        "guideInterpolation": "three closest artist guide follicles in scalp space, inverse squared distance",
        "nativeSimulationGuidesUsed": sum(donors[j][0] for j in picks),
        "rigidToHost": [k for k, vv in groups.items() if vv["role"] == "facial"],
        "fallbackIncluded": any(l["role"] == "cards" for l in cfg["layers"]),
        **{
            k: contract[k]
            for k in ("lod", "simulation", "collisionCapsules")
            if k in contract
        },
    }
    if picks and not all(
        k in manifest for k in ("lod", "simulation", "collisionCapsules")
    ):
        raise ValueError("Supply the signed head's simulation, capsule and LOD recipe")
    if "simulation" in manifest:
        manifest["simulation"] = dict(manifest["simulation"])
        sim = manifest["simulation"]
        basis = cfg.get("simulation_vector_axis", "Y-up")
        if basis not in {"Y-up", "Z-up"}:
            raise ValueError("Specify the incoming simulation vector axis")
        if "gravity_m_s2" in sim and basis == "Z-up":
            sim["gravity_m_s2"] = yup(np.asarray(sim["gravity_m_s2"], float)).tolist()
        sim["space"] = "head-local Y-up metres"
    if manifest["fallbackIncluded"]:
        manifest.update(fallbackMesh="Hair", fallbackFile="hair-cards.glb")
    json_file(dst / "groom.json", manifest)
    json_file(
        dst / "lss-readback.json",
        {
            "sha256": fingerprint(dst / "groom.glb"),
            "total_segments": segments,
            "groups": checks,
            "rtxcr_matches_bureau": True,
        },
    )
    return manifest
