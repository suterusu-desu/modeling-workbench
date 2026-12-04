"""Private DNA, optical layers and artist groom payloads of a Bureau DNA head."""

import hashlib
import shutil
from pathlib import Path

import numpy as np

from .hero_model import Model, write_glb
from .hero_prep import write
from .trials import fingerprint


def face_files(
    root, name, head, body, dcc, look, registered, control_map, origin, packed, *, morph_floor=1e-6
):
    face = root / "face"
    maps = face / "maps"
    maps.mkdir(parents=True)
    shutil.copyfile(head, face / "head.dna")
    shutil.copyfile(body, face / "body.dna")
    table = {
        "head_basecolor": look / "skin-albedo.png",
        "head_normal": look / "normal.png",
        "head_registered_normal": look / "normal-registered.png",
        "head_native_pores": look / "native-pores.png",
        "head_native_albedo": dcc / "Maps/Head_Basecolor.png",
        "head_native_normal": dcc / "Maps/Head_Normal.png",
        "head_cavity": look / "pore-cavity.png",
        "head_roughness": look / "roughness.png",
        "head_fallback": look / "fallback-albedo.png",
        "head_observed_mask": look / "observed-skin-fill.png",
        "eyes_left": look / "eyeLeft.png",
        "eyes_right": look / "eyeRight.png",
        "head_srmf": dcc / "Maps/Head_SRMF.png",
        "eyes_normal": dcc / "Maps/Eyes_Normal.png",
        "teeth_color": dcc / "Maps/Teeth_Color.png",
        "teeth_normal": dcc / "Maps/Teeth_Normal.png",
        "eyelashes_color": dcc / "Maps/Eyelashes_Color.png",
        "body_srmf": dcc / "Maps/Body_SRMF.png",
    }
    layers = {}
    for kind, tag, stem in (
        ("normal", "wm", "Head_Normal_Animated_WM"),
        ("colour", "cm", "Head_Basecolor_Animated_CM"),
    ):
        layers[kind] = []
        for i in (1, 2, 3):
            key = f"head_{tag}{i}"
            table[key] = dcc / "Maps" / f"{stem}{i}.png"
            layers[kind].append("maps/" + key + ".png")
    from PIL import Image

    sizes = {}
    for key, source in table.items():
        embedded = packed / source.name
        if source.parent == look and not embedded.exists():
            raise ValueError(f"The signed artist scene lacks {source.name}")
        selected = embedded if embedded.exists() else source
        shutil.copyfile(selected, maps / (key + ".png"))
        with Image.open(selected) as image:
            sizes[key] = list(image.size)
    from .metahuman.lookdev import textures

    resolve = textures(dcc)
    outputs = []
    for row in registered["outputs"]:
        locator = Path(row["mask"])
        source = resolve(locator.stem)
        if source.resolve().parent != (dcc / "Masks").resolve():
            raise ValueError("Unknown DCC wrinkle mask")
        outputs.append(dict(row, mask="maps/masks/" + source.name))
    masks = sorted({r["mask"] for r in outputs})
    for rel in masks:
        if (
            Path(rel).parent.as_posix() != "maps/masks"
            or Path(rel).suffix.lower() != ".tga"
        ):
            raise ValueError("Unexpected wrinkle mask locator")
        dst = face / rel
        dst.parent.mkdir(exist_ok=True)
        material_mask = packed / dst.name
        shutil.copyfile(
            material_mask if material_mask.exists() else dcc / "Masks" / dst.name, dst
        )
    if len({r["name"] for r in outputs}) != len(outputs):
        raise ValueError("Duplicate animated map output")

    def channels(**values):
        return {k: "maps/" + v + ".png" for k, v in values.items()}

    cm = {
        "head": {
            "response": "skin",
            "animated": True,
            "maps": channels(
                albedo="head_basecolor",
                normal="head_normal",
                srmf="head_srmf",
                cavity="head_cavity",
                roughness="head_roughness",
                fallback="head_fallback",
                observed_mask="head_observed_mask",
                registered_normal="head_registered_normal",
                native_pores="head_native_pores",
            ),
        },
        "teeth": {
            "response": "standard",
            "maps": channels(albedo="teeth_color", normal="teeth_normal"),
        },
        "saliva": {"response": "wet_film", "cast_shadow": False},
        "eyeshell": {"response": "occlusion_shell"},
        "eyeEdge": {"response": "tear_film", "cast_shadow": False},
        "cartilage": {"response": "skin", "maps": "head"},
        "eyelashes": {
            "response": "strands",
            "maps": channels(albedo="eyelashes_color"),
        },
    }
    for side in ("Left", "Right"):
        cm["eye" + side] = {
            "response": "eye",
            "maps": channels(albedo="eyes_" + side.lower(), normal="eyes_normal"),
        }
    if set(cm) != set(registered["meshes"]):
        raise ValueError(
            "Native DNA mesh inventory differs from the declared materials"
        )
    write(face / "arkit-to-controls.json", control_map)
    write(
        face / (name + ".face.json"),
        {
            "format": "bureau.face/2",
            "space": "dna",
            "morph_floor": morph_floor,
            "rig": {
                "kind": "dna",
                "head": "head.dna",
                "sha256": fingerprint(head),
                "evaluation": {
                    "calculation": "sse",
                    "floating_point": "float",
                    "rotation_output": "quaternion",
                },
                "body_controls": {k: k + ".q" for k in ("neck_01", "neck_02", "head")},
                "lod": {"policy": "screen_height", "hysteresis": 0.1},
            },
            "meshes": cm,
            "animated_maps": {
                "layers": layers,
                "masks": masks,
                "outputs": outputs,
                "neutral": channels(
                    normal="head_native_normal", colour="head_native_albedo"
                ),
            },
            "control_map": "arkit-to-controls.json",
            "provenance": {
                "openriglogic": registered["runtime"],
                "control_map": origin,
            },
        },
    )
    return len(outputs), sizes


def groom_files(root, locked, top, stats, name, capture):
    from .hair_import.asset_review import read

    src = locked / "deployment"
    g = read(src / "groom.json")
    if g["head"]["dnaSHA256"] != fingerprint(root / "face/head.dna"):
        raise ValueError("Groom belongs to another head")
    dest = root / "groom"
    dest.mkdir()
    topo = np.ascontiguousarray(np.load(top)["head"], dtype="<i4")
    if hashlib.sha256(topo.tobytes()).hexdigest() != g["head"]["trianglesSHA256"]:
        raise ValueError("Native strand host triangle order changed")
    (dest / "head-triangles.i32").write_bytes(topo.tobytes())
    rot = np.array(stats["portrait_glb_to_bind_rotation"])
    off = np.array(stats["portrait_glb_to_bind_translation_m"])
    model = Model(src / g["geometry"])
    model.transform_geometry(rot, off, directions=False)
    for material in model.doc["materials"]:
        material.setdefault("extras", {}).setdefault("bureau", {})["response"] = (
            "strands"
        )
    write_glb(dest / "groom.glb", model.doc, model.bin)
    from .hair_import.card_check import array
    from .shape_rig import read_glb

    delivered, buffer = read_glb(dest / "groom.glb")
    with np.load(capture) as n:
        head = n["head_cm"].astype(float) * 0.01
        head[:, 1] -= float(n["positions"][:, 1].min())
    roots = 0
    worst = 0.0
    for mesh in delivered["meshes"]:
        for primitive in mesh["primitives"]:
            attrs = primitive["attributes"]

            def values(key, attrs=attrs):
                return array(delivered, buffer, attrs[key])

            first = np.unique(values("_STRAND").ravel(), return_index=True)[1]
            hosts = values("_HOST").ravel()[first]
            if np.any(hosts >= len(topo)):
                raise ValueError("Unresolved native groom root triangle")
            tri = head[topo[hosts]]
            edges = tri[:, 1:] - tri[:, :1]
            normal = np.cross(edges[:, 0], edges[:, 1])
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-20)
            e, f, n = values("_BIND")[first].T
            bound = (
                tri[:, 0]
                + e[:, None] * edges[:, 0]
                + f[:, None] * edges[:, 1]
                + n[:, None] * normal
            )
            worst = max(
                worst,
                float(
                    np.linalg.norm(bound - values("POSITION")[first], axis=1).max()
                    * 1000
                ),
            )
            roots += len(first)
    if worst > 0.1 or roots != g["renderStrands"] + g["guideCount"]:
        raise ValueError(
            f"Deployed groom root readback failed: {roots} roots, {worst:.6f} mm"
        )
    sim = g.get("simulation", {})
    if "gravity_m_s2" in sim:
        sim["gravity_m_s2"] = (np.asarray(sim["gravity_m_s2"]) @ rot).tolist()
    for c in g["collisionCapsules"]:
        for key in ("a", "b"):
            c[key] = (np.asarray(c[key]) @ rot + off).tolist()
    g["head"]["trianglesFile"] = "head-triangles.i32"
    g["fallbackFile"] = "../models/" + name + "-body.glb"
    g["geometry"] = "groom.glb"
    write(dest / (name + ".groom.json"), g)
    shutil.copytree(src / "atlases", root / "models/atlases")
    return {
        "render_strands": g["renderStrands"],
        "guides": g["guideCount"],
        "verified_roots": roots,
        "max_root_error_mm": worst,
        "groups": len(g["groups"]),
        "native_host_triangles": len(topo),
    }
