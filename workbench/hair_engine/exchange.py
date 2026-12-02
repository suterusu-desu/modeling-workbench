"""Build the material table and verify both encodings against the settled authoring arrays."""

from pathlib import Path
import numpy as np
from ..shape_rig import read_glb
from ..strand_lss import export, json_file, yup, head_capsule
from ..strand_validate import accessor, validate
from .fibres import LAYERS
from .registration import case, read, surfaces


def palette(cfg):
    base = read(cfg["optical_calibration"])["NV_materials_hair"]
    rows = []
    for name, longitudinal, radial, coat, reflectance, mel in [
        ("Recessed roots", 0.285, 0.34, 0.025, 0.28, 0.995),
        ("Damp shadow", 0.175, 0.215, 0.30, 0.18, 0.99),
        ("Damp lock", 0.185, 0.22, 0.38, 0.90, 0.985),
        ("Glancing lock", 0.18, 0.195, 0.36, 6.2, 0.98),
        ("Tip sheen", 0.17, 0.19, 0.38, 3.8, 0.985),
    ]:
        calibrated = cfg.get("optical_fit", {}).get(name, {})
        longitudinal = calibrated.get("roughness", longitudinal)
        radial = calibrated.get("radial", radial)
        coat = calibrated.get("coat", coat)
        reflectance *= calibrated.get("reflectance_gain", 1.0)
        if not (
            0 < longitudinal <= 1
            and 0 < radial <= 1
            and 0 <= coat <= 1
            and 0 < reflectance * max(base["baseColor"]) <= 1
        ):
            raise ValueError(
                "Optical fit outside the physical material range for " + name
            )
        # NV_materials_hair has no independent primary-lobe coat input.
        # Narrow the longitudinal lobe and retain the authored coat in extras.
        effective = longitudinal * (1.0 - 0.5 * coat)
        nv = {
            **base,
            "ior": calibrated.get("ior", base.get("ior", 1.55)),
            "baseColor": [c * reflectance for c in base["baseColor"]],
            "diffuseReflectionTint": [
                c * reflectance for c in base["diffuseReflectionTint"]
            ],
            "longitudinalRoughness": effective,
            "azimuthalRoughness": radial,
            "melanin": mel,
        }
        rows.append(
            dict(
                name=name,
                roughness=longitudinal,
                radial=radial,
                coat=coat,
                melanin=mel,
                nv=nv,
            )
        )
    return rows


def encode(root):
    root = Path(root)
    full = read(root / "case.json").get("mode") == "full-head-3d"
    if full:
        from .volume import sources, head_mesh

        cfg, _ = sources(root)
        head, uv = head_mesh(cfg)
    else:
        cfg = case(root)
        head, clay, uv = surfaces(root)
    cams = read(cfg["camera_file"])
    palette_rows = palette(cfg)
    nominal = read(root / "expansion.json").get("nominal_wet_classes")
    if nominal is None:
        from .optics import lock_classes

        with np.load(root / "ordered-sections.npz") as sections:
            nominal = lock_classes(cfg, cams, sections)
    nominal = {int(k): v for k, v in nominal.items()}
    json_file(
        root / "palette.json",
        dict(
            classes=palette_rows,
            nominal_wet_classes=nominal,
            swatch=cfg["optical_calibration"],
        ),
    )
    with np.load(root / "settled.npz") as f:
        data = dict(f)
    groups = (*LAYERS, "Guides")
    bind = {}
    mats = {}
    for i, key in enumerate(groups):
        if key + "_optical" in data:
            idx = data[key + "_optical"]
        else:
            # Older captures retain families and guide ownership but predate
            # per-filament optical classes. Recover their measured family class.
            layer_ids = (
                data["Guides_family"][:, 0]
                if key == "Guides"
                else np.full(len(data[key]), i)
            )
            idx = np.array(
                [
                    (0, nominal[int(f)], 4)[layer]
                    for layer, f in zip(layer_ids, data[key + "_lock"], strict=True)
                ]
            )
        mats[key] = idx
        data[key + "_mat"] = idx
        data[key + "_roughness"] = np.array(
            [palette_rows[j]["roughness"] for j in idx], "f4"
        )
        data[key + "_pigment"] = np.array(
            [palette_rows[j]["melanin"] for j in idx], "f4"
        )
        data[key + "_layer"] = np.full(len(idx), i, "u4")
        data[key + "_export_family"] = (
            data[key + "_lock"]
            + 10000 * (data["Guides_family"][:, 0] if key == "Guides" else i)
        ).astype("u4")
        if key in LAYERS:
            bind[key] = (data[key + "_ids"], data[key + "_weights"])
    np.savez(root / "bound.npz", **data)
    with np.load(Path(cfg["floor"]) / "scan-landmarks.npz") as lm:
        eyes = np.array(
            [lm[k].reshape(-1, 3).mean(0) for k in ("crv_iris_r", "crv_iris_l")]
        )
    contract = dict(
        dnaSHA256=cfg["dna_sha256"],
        lod=[{"minDistance_m": 0, "strandFraction": 1, "radiusScale": 1}],
        simulation={
            "solver": "Warp XPBD",
            "space": "head-local metres",
            "substeps": 4,
            "fixedStep_s": 1 / 120,
            "stretchCompliance_m_per_N": 5e-8,
            "vectorBendCompliance": 0.000035,
            "shapeCompliance": 0.00010,
            "velocityRetentionPerStep": 0.76,
            "gravity_m_s2": [0, 0, -9.81],
        },
        collisionCapsules=[head_capsule(head.xyz, head.tri, eyes)],
        guideInterpolation="Three nearest guides in the authored layer/lock/sub-ribbon family",
        physicalLayers=[
            dict(id=i, name=k, curves=len(data[k]), mesh=k)
            for i, k in enumerate(LAYERS)
        ],
    )
    extras = [
        {"coat": p["coat"], "cyclesRoughness": p["roughness"], "melanin": p["melanin"]}
        for p in palette_rows
    ]
    export(
        root,
        {"triangles": head.tri},
        contract,
        bindings=bind,
        materials=[(p["name"], p["nv"]) for p in palette_rows],
        material_ids=mats,
        groups=groups,
        material_extras=extras,
    )
    validate(
        root,
        {"xyz": head.xyz, "triangles": head.tri, "uv": uv},
        patch_layers=LAYERS,
        radius_bounds_um={k: (16, 58) for k in groups},
        expected_guides=bind,
        materials=[(p["name"], p["nv"]) for p in palette_rows],
        material_ids=mats,
    )
    doc, blob = read_glb(root / "groom.glb")
    parity = {}
    for mesh in doc["meshes"]:
        group = mesh["name"]
        portable = read(root / "rtxcr" / (group + ".gltf")) if group in LAYERS else None
        if portable:
            pblob = (root / "rtxcr" / (group + ".bin")).read_bytes()
        for j, primitive in enumerate(mesh["primitives"]):
            attr = primitive["attributes"]
            m = primitive["material"]
            index = np.flatnonzero(mats[group] == m)

            def value(key):
                return accessor(doc, blob, attr[key])

            pos = yup(data[group][index])
            k = pos.shape[1]
            if not np.array_equal(value("POSITION").reshape(pos.shape), pos):
                raise ValueError("Combined positions differ")
            if not np.array_equal(
                value("_RADIUS").reshape(-1, k), data[group + "_radius"][index]
            ):
                raise ValueError("Combined radii differ")
            for key, suffix in [
                ("_HOST", "_host"),
                ("_BIND", "_bind"),
                ("_FAMILY", "_export_family"),
                ("_LAYER", "_layer"),
                ("_ROUGHNESS", "_roughness"),
                ("_PIGMENT", "_pigment"),
            ] + (
                [("_GUIDES", "_ids"), ("_GUIDE_WEIGHTS", "_weights")]
                if portable
                else []
            ):
                observed = value(key)
                expected = data[group + suffix][index].astype(observed.dtype)
                if not np.all(
                    observed.reshape((len(index), k) + observed.shape[1:])
                    == expected[:, None]
                ):
                    raise ValueError(key + " differs")
            if (
                doc["materials"][m]["extras"] != extras[m]
                or doc["materials"][m]["extensions"]["NV_materials_hair"]
                != palette_rows[m]["nv"]
            ):
                raise ValueError("Combined optics differ")
            if portable:
                pp = portable["meshes"][0]["primitives"][j]
                if pp["material"] != m or portable["materials"] != doc["materials"]:
                    raise ValueError("Portable optics differ")
                for key in ("POSITION", "_RADIUS", "TEXCOORD_0"):
                    v = value(key)
                    expanded = v[accessor(doc, blob, primitive["indices"])]
                    if not np.array_equal(
                        expanded, accessor(portable, pblob, pp["attributes"][key])
                    ):
                        raise ValueError("Portable " + key + " differs")
        parity[group] = dict(
            strands=len(data[group]),
            materials=len(mesh["primitives"]),
            positions_radii_and_hosts_exact=True,
            portable_segment_endpoints_exact=bool(portable),
        )
    json_file(
        root / "exchange-parity.json",
        dict(
            groups=parity,
            material_table_exact=True,
            coat_mapping="Authored coat in extras; NV longitudinal roughness = Cycles roughness * (1 - coat/2).",
        ),
    )
    if full:
        return
    # Native clay subset for the private Blender inspection scene. Never include
    # this reference mesh in a scalp LSS asset.
    from .surface import Surface, project

    centroid = clay.xyz[clay.tri].mean(1)
    patches = {}
    witnesses = {}
    for key, patch in cfg["patches"].items():
        cam = cams[patch["view"]]
        xy = project(cam, centroid)
        l, t, r, b = patch["box"]
        ids = clay.tri[
            (xy[:, 0] > l - 6)
            & (xy[:, 0] < r + 6)
            & (xy[:, 1] > t - 6)
            & (xy[:, 1] < b + 6)
        ]
        vi, tri = np.unique(ids, return_inverse=True)
        patches[key + "_xyz"] = clay.xyz[vi]
        patches[key + "_tri"] = tri.reshape(-1, 3)
        cut = Surface(clay.xyz[vi], tri.reshape(-1, 3))
        ys, xs = np.mgrid[t:b:2, l:r:2]
        pixels = np.column_stack((xs.ravel(), ys.ravel()))
        source_id, _, source_points = clay.image_points(cam, pixels)
        crop_id, _, crop_points = cut.image_points(cam, pixels)
        if np.any((source_id >= 0) != (crop_id >= 0)):
            raise ValueError("Clay witness lost a source triangle")
        error = np.linalg.norm(source_points - crop_points, axis=1)
        if error.max() > 0.000002:
            raise ValueError("Reference crop changed native clay depth")
        witnesses[key] = {
            "rays": len(error),
            "maximum_depth_error_um": float(1e6 * error.max()),
        }
    np.savez(root / "clay-patches.npz", **patches)
    json_file(root / "clay-witness.json", witnesses)
