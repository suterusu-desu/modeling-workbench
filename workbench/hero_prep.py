"""Verify the approved wardrobe inputs and describe the actual Pass 4 bind and seam."""

import json
from pathlib import Path

from .shape_rig import read_glb
from .trials import fingerprint
from .tripo_workflow.packs import checked_originals


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


def plan(project, destination, poncho, delivered, body_dna, head_dna, *, wardrobe=None):
    project = Path(project)
    wardrobe = wardrobe or {}
    garment_slot = wardrobe.get("garment_slot", "garment-poncho")
    garment_part = wardrobe.get("garment_part", "Garment.Poncho")
    if not garment_part.startswith("Garment."):
        raise ValueError("Garment mesh part must start with 'Garment.'")
    turnaround_root = wardrobe.get("turnaround_root", "turnaround/tripo-v2")
    body_slots = wardrobe.get("body_slots", ["skin", "top", "trousers", "footwear"])
    garment_materials = wardrobe.get(
        "garment_materials",
        {"shell": "cloth", "lining": "cloth", "hardware": "standard"},
    )
    pose_gates = wardrobe.get(
        "pose_gates",
        [
            "natural shoulder width and leg length from the signed design",
            "front, left, back and right body/garment comparison",
        ],
    )
    body_source = wardrobe.get(
        "body_source",
        "native headless body; fit base clothing on the same bind skeleton",
    )
    garment_extract = wardrobe.get(
        "garment_extract",
        "Use the garment component of the high-resolution donor. Exclude its wearer and limbs.",
    )
    seam_cfg = wardrobe.get("seam", {"kind": "collar", "inside_mm": 2})
    refs = {}
    for slot in ("body", garment_slot):
        sources = checked_originals(project, slot)
        folder = project / turnaround_root / slot

        def record(name, folder=folder):
            return json.loads((folder / name).read_text(encoding="utf8"))

        qa = record("qa.json")
        art = record("visual-inspection.json")
        if not (
            qa["passed"]
            and qa["metrics_pass"]
            and qa["visual_pass"]
            and qa["normalization_sha256"] == fingerprint(folder / "normalization.json")
        ):
            raise ValueError(f"{slot} lacks its approved normalization")
        views = {}
        for view in ("front", "left", "back", "right"):
            path = folder / "normalized" / (view + ".png")
            sha = fingerprint(path)
            if not (
                sha == qa["normalized_sha256"][view] == art["normalized_sha256"][view]
            ):
                raise ValueError(f"The approved {slot}/{view} source changed")
            views[view] = {"file": str(path), "sha256": sha}
        refs[slot] = {
            "views": views,
            "design": str(sources["design"]),
            "design_sha256": fingerprint(sources["design"]),
            "ruler": str(folder / "landmark-ruler.png"),
            "material_crops": str(folder / "patches-1to1.png"),
        }
    doc, _ = read_glb(poncho)
    high = sum(
        doc["accessors"][p["indices"]]["count"] // 3
        for m in doc["meshes"]
        for p in m["primitives"]
    )
    seam = {
        "kind": seam_cfg.get("kind", "collar"),
        "inside_mm": seam_cfg.get("inside_mm", 2),
        "turn_degrees": [-70, 70],
        "tilt_degrees": [-35, 35],
        "nod_degrees": [-40, 40],
        "native_border_vertices": delivered["border_vertices"],
        "native_rest_max_mm": delivered["native_neck_border_max_mm"],
        "geometry_sweep": "pending dressed, skin-weighted collar",
        "native_attachment_max_mm": delivered["mapped_joint_error_mm"],
    }
    parts = {
        "Body": {
            "source": body_source,
            "slots": list(body_slots),
        },
        garment_part: {
            "source": "isolated garment, retopologized and skinned in the same bind space",
            "extract": garment_extract,
            "material_responses": dict(garment_materials),
        },
    }
    if delivered.get("hair_triangles", 0) > 0:
        parts["Hair"] = {"triangles": delivered["hair_triangles"], "joint": "head"}
    result = {
        "schema": "workbench.hero-wardrobe/1",
        "status": "CPU inputs verified; garment fit pending",
        "references": refs,
        "source_garment": {
            "file": str(poncho),
            "sha256": fingerprint(poncho),
            "triangles": high,
        },
        "source_poncho": {
            "file": str(poncho),
            "sha256": fingerprint(poncho),
            "triangles": high,
        },
        "body_dna": {"file": str(body_dna), "sha256": fingerprint(body_dna)},
        "head_dna": {"file": str(head_dna), "sha256": fingerprint(head_dna)},
        "axes": "metres, right-handed Y-up, +Z forward; identity scene root",
        "rig": f"{delivered['body_joints']}-joint native body bind; at most four normalized influences per vertex",
        "next_export": {
            "input": "dressed_model",
            "file": "models/<slug>-body.glb",
            "check": "Supply the clothed headless GLB to workbench export-hero in the private case. Preserve the native joint order, inverse binds and any signed hair cards.",
            "pose_gates": list(pose_gates),
        },
        "parts": parts,
        "maximum_total_triangles": 150000,
        "occupied_triangles": delivered["total_triangles"],
        "remaining_triangles": 150000 - delivered["total_triangles"],
        "collar_seam": seam,
    }
    write(destination / "pass4-export-manifest.json", result)
    inside_mm = seam["inside_mm"]
    (destination / "collar-seam.md").write_text(
        f"""# Headless body and garment collar seam

The native head and body share {seam["native_border_vertices"]} boundary vertices. Nearest corresponding bind positions differ by at most {seam["native_rest_max_mm"]:.6f} mm. The soft tissue at the base of the neck and the final garment collar still need a posed check.

Use the body's native bind and rigid DNA attachment. Keep the headless neck opening behind the collar. Evaluate signed distance to the oriented inner collar for every lower-head vertex influenced by spine_04, the clavicles or upper-arm correctives. Sweep head turn through ±70°, lateral tilt through ±35° and nod through ±40° with body skinning and DNA neck correctives active. Include neutral, both endpoints and intermediate poses. Record the worst pose, vertex, signed distance in millimetres and any garment intersection. Admission requires at least {inside_mm} mm of inward coverage throughout.

Use the same Y-up metre bind space for Body, Hair and {garment_part}. Check mapped joints within 1 mm and bone directions within 1°. Keep distinct shell, lining and hardware surfaces in distinct material slots. Render the four approved wardrobe cameras after assembly. The current pack contains the registered base body and hair. The clothed silhouette and the posed collar have pending visual sign-off.
""",
        encoding="utf8",
    )
    return result
