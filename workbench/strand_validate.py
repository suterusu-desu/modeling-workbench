"""Read back the Bureau and RTXCR files and compare actual segments and root bindings."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .shape_rig import read_glb
from .strand_binding import GROUPS, rooted
from .strand_lss import MATERIAL, json_file, yup

MAX_GROOM_SEGMENTS = 2_000_000


def accessor(doc, blob, i):
    a = doc["accessors"][i]
    view = doc["bufferViews"][a["bufferView"]]
    if view["buffer"] != 0:
        raise ValueError("Unexpected external buffer")
    name = a["type"]
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[name]
    dtype = {5126: "<f4", 5125: "<u4"}[a["componentType"]]
    begin = view.get("byteOffset", 0) + a.get("byteOffset", 0)
    count = a["count"]
    if (
        count <= 0
        or begin % 4
        or begin + count * width * 4 > view.get("byteOffset", 0) + view["byteLength"]
        or begin + count * width * 4 > len(blob)
    ):
        raise ValueError("Accessor lies outside its declared buffer")
    out = np.frombuffer(blob, dtype=dtype, count=count * width, offset=begin).reshape(
        count, width
    )
    return out[:, 0] if width == 1 else out


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate(
    arm,
    rest,
    *,
    radius_bounds_um=None,
    expected_guides=None,
    materials=None,
    material_ids=None,
    patch_layers=None,
):
    arm = Path(arm)
    manifest = json.loads((arm / "groom.json").read_text(encoding="utf8"))
    if radius_bounds_um is None:
        radius_bounds_um = manifest.get("rootRadiusBoundsUm", {})
    doc, blob = read_glb(arm / manifest["geometry"])
    require(manifest["schema"] == "bureau.groom/1", "Wrong manifest version")
    require(
        manifest["head"]["trianglesSHA256"]
        == hashlib.sha256(rest["triangles"].astype("<u4").tobytes()).hexdigest(),
        "Head triangle order mismatch",
    )
    require(
        manifest["lod"]
        and manifest["simulation"]["substeps"] == 4
        and manifest["collisionCapsules"],
        "Missing simulation contract",
    )
    groups = (*patch_layers, "Guides") if patch_layers is not None else GROUPS
    require(
        [m["name"] for m in doc["meshes"]] == list(groups), "Unexpected group layout"
    )
    require(
        "NV_materials_hair" in doc["extensionsUsed"],
        "Missing fibre material declaration",
    )
    require(
        all(
            set(MATERIAL) <= set(m["extensions"]["NV_materials_hair"])
            for m in doc["materials"]
        ),
        "Incomplete fibre material",
    )
    if materials is not None:
        require(
            [m["extensions"]["NV_materials_hair"] for m in doc["materials"]]
            == [v for _, v in materials],
            "Calibrated material parameters changed",
        )
    # Older geometry predates per-file provenance. For stamped geometry,
    # require the same native head and triangle order on every exchange file.
    provenance = doc["asset"].get("extras", {})
    keys = ("dnaSHA256", "trianglesSHA256")
    if any(k in provenance for k in keys):
        require(
            all(provenance.get(k) == manifest["head"][k] for k in keys),
            "Groom head provenance mismatch",
        )
    reports = {}
    with np.load(arm / "bound.npz") as disk:
        for mesh in doc["meshes"]:
            name = mesh["name"]
            data = {
                k: disk[k] for k in disk.files if k == name or k.startswith(name + "_")
            }
            info = manifest["groups"][name]
            n, k = info["strands"], info["pointsPerStrand"]
            require(data[name].shape == (n, k, 3), "Curve count or shape changed")
            require(
                16 <= k <= (64 if patch_layers is not None else 32)
                if name == "Guides"
                else k >= 2,
                "Unexpected point count",
            )
            low, high = (radius_bounds_um or {}).get(name, (30.0, 55.0))
            require(
                np.isfinite([low, high]).all() and 0 < low <= high,
                "Invalid radius bounds",
            )
            seen = np.zeros(n, bool)
            portable = (
                name != "Guides" or manifest.get("rtxcrGuides") == "rtxcr/Guides.gltf"
            )
            if portable:
                pp = arm / "rtxcr" / (name + ".gltf")
                pure = json.loads(pp.read_text(encoding="utf8"))
                require(
                    pure["materials"] == doc["materials"],
                    "RTXCR material response differs from Bureau",
                )
                stamp = pure["asset"].get("extras", {})
                if any(k in provenance or k in stamp for k in keys):
                    require(
                        all(stamp.get(k) == manifest["head"][k] for k in keys),
                        "RTXCR head provenance mismatch",
                    )
                binary = (pp.parent / pure["buffers"][0]["uri"]).read_bytes()
                require(
                    len(binary) == pure["buffers"][0]["byteLength"],
                    "RTXCR binary length",
                )
                require(
                    len(pure["meshes"][0]["primitives"]) == len(mesh["primitives"]),
                    "RTXCR material partition mismatch",
                )
            biggest = 0.0
            for pi, pr in enumerate(mesh["primitives"]):
                attrs = {
                    key: accessor(doc, blob, i) for key, i in pr["attributes"].items()
                }
                idx = accessor(doc, blob, pr["indices"])
                require(
                    pr["mode"] == 1 and idx.dtype.kind == "u" and len(idx) % 2 == 0,
                    "Invalid LINES topology",
                )
                pos = attrs["POSITION"].reshape(-1, k, 3)
                rr = attrs["_RADIUS"].reshape(-1, k)
                ids = attrs["_STRAND"].reshape(-1, k)
                require(
                    ids.dtype == np.dtype("<u4") and np.all(ids == ids[:, :1]),
                    "Bad uint32 strand IDs",
                )
                strand = ids[:, 0].astype(int) - info["firstStrand"]
                require(
                    len(np.unique(strand)) == len(strand)
                    and np.all((strand >= 0) & (strand < n))
                    and not seen[strand].any(),
                    "Duplicate or invalid strand IDs",
                )
                seen[strand] = True
                if material_ids is not None and name in material_ids:
                    require(
                        np.all(material_ids[name][strand] == pr["material"]),
                        "Optical material assignment differs",
                    )
                for custom, suffix in (
                    ("_LAYER", "_layer"),
                    ("_ROUGHNESS", "_roughness"),
                    ("_PIGMENT", "_pigment"),
                    ("_FAMILY","_export_family"),
                ):
                    if name + suffix in data:
                        require(
                            custom in attrs
                            and np.all(
                                attrs[custom].reshape(-1, k)
                                == data[name + suffix][strand, None]
                            ),
                            "Authored strand attribute differs: " + custom,
                        )
                expected = (
                    np.arange(len(strand))[:, None] * k + np.arange(k - 1)
                ).ravel()
                require(
                    np.array_equal(idx[::2], expected)
                    and np.array_equal(idx[1::2], expected + 1),
                    "Cross-strand edge or missing segment",
                )
                require(
                    np.isfinite(pos).all()
                    and np.array_equal(pos, yup(data[name][strand])),
                    "Position or axis mismatch",
                )
                require(
                    np.isfinite(rr).all()
                    and np.all(rr > 0)
                    and np.all(np.diff(rr, axis=1) <= 0)
                    and np.all(rr[:, -1] < rr[:, 0])
                    and rr[:, 0].min() >= (low - 0.01) * 1e-6
                    and rr[:, 0].max() <= (high + 0.01) * 1e-6,
                    "Invalid physical taper",
                )
                require(
                    np.array_equal(rr, data[name + "_radius"][strand]),
                    "Radius differs from rendered strand",
                )
                h = attrs["_HOST"].reshape(-1, k)
                b = attrs["_BIND"].reshape(-1, k, 3)
                require(
                    h.dtype == np.dtype("<u4")
                    and np.all(h < len(rest["triangles"]))
                    and np.all(h == h[:, :1])
                    and np.all(b == b[:, :1]),
                    "Bad root attachment",
                )
                require(
                    np.all(b[:, :, :2] >= -1e-6)
                    and np.all(b[:, :, :2].sum(2) <= 1 + 1e-6),
                    "Root outside bound triangle",
                )
                host = h[:, 0]
                bind = b[:, 0]
                require(
                    np.array_equal(host, data[name + "_host"][strand])
                    and np.array_equal(bind, data[name + "_bind"][strand])
                    and np.all(bind[:, 2] == 0),
                    "Serialized follicles differ from their native scalp attachments",
                )
                root = yup(rooted(rest["xyz"], rest["triangles"], host, bind))
                biggest = max(
                    biggest, float(np.linalg.norm(root - pos[:, 0], axis=1).max() * 1e3)
                )
                uv = attrs["TEXCOORD_0"].reshape(-1, k, 2)
                native_uv = np.einsum(
                    "ij,ijk->ik",
                    np.c_[1 - bind[:, :2].sum(1), bind[:, :2]],
                    rest["uv"][host],
                )
                native_uv[:, 1] = 1 - native_uv[:, 1]
                require(
                    np.all(uv == uv[:, :1])
                    and np.max(abs(uv[:, 0] - native_uv)) < 1.0e-6,
                    "Invalid root UV",
                )
                if name != "Guides":
                    guides = attrs["_GUIDES"].reshape(-1, k, 3)
                    weights = attrs["_GUIDE_WEIGHTS"].reshape(-1, k, 3)
                    require(
                        guides.dtype.kind == "u"
                        and np.all(guides < manifest["guideCount"])
                        and np.all(guides == guides[:, :1]),
                        "Bad guide IDs",
                    )
                    require(
                        np.all(weights >= 0)
                        and np.max(abs(weights.sum(2) - 1)) < 1.0e-6
                        and np.all(weights == weights[:, :1]),
                        "Invalid guide interpolation",
                    )
                    if expected_guides is not None:
                        gi, gw = expected_guides[name]
                        require(
                            np.array_equal(guides[:, 0], gi[strand])
                            and np.array_equal(weights[:, 0], gw[strand]),
                            "Serialized XPBD weights differ from the bound guide families",
                        )
                if portable:
                    pr2 = pure["meshes"][0]["primitives"][pi]
                    require(
                        pr2["mode"] == 1
                        and pr2["material"] == pr["material"]
                        and "indices" not in pr2
                        and set(pr2["attributes"])
                        == {"POSITION", "_RADIUS", "TEXCOORD_0"},
                        "Unexpected RTXCR layout",
                    )
                    require(
                        pure["materials"][pr2["material"]]
                        == doc["materials"][pr["material"]],
                        "Fibre material mismatch",
                    )
                    for key, i in pr2["attributes"].items():
                        require(
                            np.array_equal(accessor(pure, binary, i), attrs[key][idx]),
                            "RTXCR segment mismatch " + key,
                        )
            require(seen.all() and biggest < 0.001, "Missing strands or detached roots")
            reports[name] = {
                "strands": n,
                "segments": n * (k - 1),
                "pointsPerCurve": k,
                "maxRestRootErrorMm": biggest,
                "renderAndDiskCentresAgree": True,
                "rtxcrReadback": portable,
            }
    render = sum(reports[g]["strands"] for g in groups[:-1])
    segments = sum(d["segments"] for d in reports.values())
    require(segments <= MAX_GROOM_SEGMENTS, "Segment budget")
    if patch_layers is None:
        require(
            50000 <= reports["HairMain"]["strands"] <= 100000
            and 50000 <= render <= 120000,
            "Curve budget",
        )
        require(1500 <= reports["Guides"]["strands"] <= 3000, "Guide budget")
    else:
        require(
            manifest["physicalLayers"]
            == [
                {"id": i, "name": k, "curves": reports[k]["strands"], "mesh": k}
                for i, k in enumerate(patch_layers)
            ],
            "Patch layer layout",
        )
        require(0 < reports["Guides"]["strands"] <= render, "Patch guide budget")
    require(
        manifest["renderStrands"] == render
        and manifest["renderSegments"] == segments - reports["Guides"]["segments"],
        "Manifest totals",
    )
    result = {
        "passed": True,
        "groups": reports,
        "totalSegmentsIncludingGuides": segments,
        "budget": 2000000,
        "groomSHA256": digest(arm / "groom.glb"),
    }
    json_file(arm / "export-check.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", type=Path)
    cli.add_argument("rest", type=Path)
    args = cli.parse_args()
    with np.load(args.rest) as rest:
        print(json.dumps(validate(args.arm, rest), indent=2))
