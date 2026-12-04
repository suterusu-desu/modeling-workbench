import json

import numpy as np
import pytest

from workbench import export_bureau
from workbench.hero_model import clean_morph, skin4
from workbench.hero_native import boundary


def test_four_weights_combine_duplicate_influences_before_pruning():
    ids, weights, discarded = skin4(
        1,
        np.zeros(6, int),
        np.array([1, 2, 3, 4, 5, 1]),
        np.array([0.1, 0.15, 0.14, 0.13, 0.28, 0.2]),
    )
    assert ids.tolist() == [[1, 5, 2, 3]]
    np.testing.assert_allclose(weights.sum(axis=1), 1)
    assert discarded == pytest.approx(0.13)
    with pytest.raises(ValueError, match="unweighted"):
        skin4(2, np.array([0]), np.array([1]), np.array([1.0]))


def test_micron_floor_matches_native_consumer_in_metres_and_retains_frame_deltas():
    position = np.array([[0, 1e-6, -1e-6], [0, 1.01e-6, 0], [0.7e-6, 0, 0], [0, 0, 0]])
    normal = np.zeros_like(position)
    normal[-1, 0] = 1e-12
    assert clean_morph(position, normal).tolist() == [False, True, False, True]
    with pytest.raises(ValueError):
        clean_morph(position, floor=float("nan"))


def test_boundary_uses_polygon_edges_without_a_diagonal_seam():
    np.testing.assert_array_equal(boundary([[0, 1, 2], [2, 1, 3]]), [0, 1, 2, 3])
    assert len(boundary([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])) == 0


def test_destinations_cannot_overlap_signed_sources_or_each_other(tmp_path):
    private = tmp_path / "private"
    private.mkdir()
    case = {
        "format": "workbench.hero-export/1",
        "slug": "test",
        "name": "Test",
        "mass_kg": 75,
        "radius_m": 0.27,
        "project": str(private),
    }
    for k in (
        "locked",
        "material_graph",
        "body_dna",
        "head_dna",
        "bindings",
        "dcc",
        "lookdev",
        "consumer",
        "poncho",
    ):
        source = private / k
        source.mkdir()
        case[k] = str(source)
    case.update(
        output=str(private / "exports" / "pack"),
        cache=str(tmp_path / "cargo"),
        prep=str(private / "wardrobe"),
    )
    file = private / "case.json"
    file.write_text(json.dumps(case))
    assert export_bureau._case(file)[1]["output"] == private / "exports" / "pack"
    for key in ("output", "cache", "prep"):
        file.write_text(json.dumps({**case, key: str(private / "locked" / "child")}))
        with pytest.raises(ValueError, match="overlaps"):
            export_bureau._case(file)


def test_inventory_detects_changed_files_and_preserves_extra_private_work(tmp_path):
    data = tmp_path / "groom.glb"
    data.write_bytes(b"private")
    recorded = export_bureau.inventory(tmp_path)
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports/file-hashes.json").write_text(json.dumps(recorded))
    assert recorded == export_bureau.inventory(tmp_path)
    (tmp_path / "my-edit.blend").write_bytes(b"private changes")
    assert recorded != export_bureau.inventory(tmp_path)


def test_provenance_and_declarations_round_trip(tmp_path):
    case = {
        "slug": "sample",
        "name": "Sample",
        "body_sha256": "b" * 64,
        "mass_kg": 75,
        "radius_m": 0.27,
    }
    stats = {
        "height": 1.75,
        "eye_height": 1.62,
        "authoring": {
            "creator": "1.0.0",
            "unreal": "5.8.4",
            "exporter": "1.0.0",
            "exported": "2026.12.01-23.30.56",
        },
    }
    export_bureau._declarations(
        tmp_path, case, stats, ["neck_01", "head"], "a" * 64, "Bureau"
    )
    licence = (tmp_path / "licenses/METAHUMAN.md").read_text()
    assert all(
        x in licence
        for x in (
            "Non-Engine Product",
            "5.8.4",
            stats["authoring"]["exported"],
            "a" * 64,
            "b" * 64,
        )
    )
    rig = json.loads((tmp_path / "rigs/sample.rig.json").read_text())
    assert rig["forward"] == "+z" and rig["head_attachment"]["joints"]["head"] == "head"


def test_dna_case_supports_garment_alias_shared_graph_and_custom_seam(tmp_path):
    private = tmp_path / "private"
    shared = tmp_path / "shared-ue-graphs"
    private.mkdir()
    shared.mkdir()
    case = {
        "format": "workbench.hero-export/1",
        "slug": "overlook",
        "name": "Overlook",
        "mass_kg": 68.0,
        "radius_m": 0.25,
        "morph_floor": 2e-6,
        "seam": {"kind": "weld"},
        "project": str(private),
        "material_graph": str(shared),
    }
    for k in ("locked", "body_dna", "head_dna", "bindings", "dcc", "lookdev", "consumer", "garment"):
        source = private / k
        source.mkdir()
        case[k] = str(source)
    case.update(
        output=str(private / "exports" / "pack"),
        cache=str(tmp_path / "cargo"),
        prep=str(private / "wardrobe"),
        target_dir=str(tmp_path / "shared-target"),
    )
    file = private / "case.json"
    file.write_text(json.dumps(case))
    parsed, inputs = export_bureau._case(file)
    assert parsed["morph_floor"] == pytest.approx(2e-6)
    assert inputs["poncho"] == private / "garment"
    assert inputs["material_graph"] == shared
    assert inputs["target_dir"] == tmp_path / "shared-target"
    export_bureau._declarations(
        tmp_path / "out",
        {**parsed, "body_sha256": "b" * 64},
        {
            "height": 1.70,
            "eye_height": 1.58,
            "authoring": {
                "creator": "1.0.0",
                "unreal": "5.8.4",
                "exporter": "1.0.0",
                "exported": "2026.12.03-00.00.00",
            },
        },
        ["neck_01", "head"],
        "a" * 64,
        "Bureau",
    )
    rig = json.loads((tmp_path / "out/rigs/overlook.rig.json").read_text())
    assert rig["head_attachment"]["seam"] == {"kind": "weld"}


def test_arkit_case_and_declarations_round_trip(tmp_path):
    private = tmp_path / "private-overlook"
    private.mkdir()
    src = private / "face.glb"
    src.write_bytes(b"glb")
    lic = private / "ICT-LICENSE.txt"
    lic.write_text("MIT License\n", encoding="utf8")
    consumer = tmp_path / "bureau"
    consumer.mkdir()
    case = {
        "format": "workbench.hero-arkit-export/1",
        "slug": "overlook",
        "name": "Overlook",
        "mass_kg": 68.0,
        "radius_m": 0.25,
        "project": str(private),
        "source_glb": str(src),
        "ict_license": str(lic),
        "consumer": str(consumer),
        "output": str(private / "exports/overlook-sandbox-pack-v1"),
        "cache": str(tmp_path / "cache"),
    }
    file = private / "case.json"
    file.write_text(json.dumps(case))
    parsed, inputs = export_bureau._arkit_case(file)
    assert parsed["morph_floor"] == pytest.approx(1e-6)
    assert inputs["source_glb"] == src
    out = tmp_path / "pack"
    export_bureau._arkit_declarations(
        out,
        parsed,
        {"height": 1.65, "eye_height": 1.52, "source_sha256": "c" * 64},
        lic,
    )
    pack = json.loads((out / "pack.json").read_text())
    face = json.loads((out / "face/overlook.face.json").read_text())
    rig = json.loads((out / "rigs/overlook.rig.json").read_text())
    assert pack["id"] == "hero-overlook"
    assert face["format"] == "bureau.face/1"
    assert len(face["channels"]) == 52
    assert face["morph_floor"] == pytest.approx(1e-6)
    assert rig["forward"] == "+z" and rig["roles"]["head"] == "mixamorig:Head"
    assert (out / "licenses/ICT-LICENSE.txt").read_text() == "MIT License\n"


def test_hero_prep_defaults_are_character_agnostic(tmp_path, monkeypatch):
    from workbench import hero_prep
    from workbench.hero_model import write_glb

    project = tmp_path / "proj"
    for slot in ("body", "garment-shell"):
        folder = project / "turnaround/tripo-v2" / slot
        norm = folder / "normalized"
        norm.mkdir(parents=True)
        norm_json = folder / "normalization.json"
        norm_json.write_text("{}")
        digests = {}
        for v in ("front", "left", "back", "right"):
            img = norm / f"{v}.png"
            img.write_bytes(v.encode())
            digests[v] = export_bureau.fingerprint(img)
        qa = {
            "passed": True,
            "metrics_pass": True,
            "visual_pass": True,
            "normalization_sha256": export_bureau.fingerprint(norm_json),
            "normalized_sha256": digests,
        }
        (folder / "qa.json").write_text(json.dumps(qa))
        (folder / "visual-inspection.json").write_text(
            json.dumps({"normalized_sha256": digests})
        )
    design = project / "design.png"
    design.write_bytes(b"design")
    monkeypatch.setattr(hero_prep, "checked_originals", lambda p, s: {"design": design})
    garment = project / "shell.glb"
    write_glb(
        garment,
        {
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": [{"indices": 0}]}],
            "accessors": [{"count": 9}],
        },
        b"\0" * 16,
    )
    body_dna = project / "body.dna"
    head_dna = project / "head.dna"
    body_dna.write_bytes(b"body")
    head_dna.write_bytes(b"head")
    dest = tmp_path / "prep"
    dest.mkdir()
    result = hero_prep.plan(
        project,
        dest,
        garment,
        {
            "border_vertices": 92,
            "native_neck_border_max_mm": 0.0002,
            "mapped_joint_error_mm": 0.0003,
            "body_joints": 342,
            "hair_triangles": 0,
            "total_triangles": 60000,
        },
        body_dna,
        head_dna,
        wardrobe={"garment_slot": "garment-shell", "garment_part": "Garment.RainShell"},
    )
    assert "Garment.RainShell" in result["parts"]
    assert "Hair" not in result["parts"]
    text = json.dumps(result)
    assert "left hand alone wrapped" not in text and "waxed canvas" not in text


def test_arkit_part_and_response_classification():
    from workbench import hero_arkit

    assert hero_arkit.classify_part("Body / tripo_part_0 (hero)") == "Body"
    assert hero_arkit.classify_part("Wrapped skin") == "Head"
    assert hero_arkit.classify_part("Globe.L") == "Eye.L"
    assert hero_arkit.classify_part("Garment.RainShell") == "Garment.RainShell"
    assert hero_arkit.classify_response("Cornea.L", "Wet cornea") == "cornea"
    assert hero_arkit.classify_response("Eye.L", "Iris") == "eye_iris"
    assert hero_arkit.classify_response("Eye.L", "Sclera") == "eye_sclera"
    assert hero_arkit.classify_response("Hair", "Hair_0") == "strands"
    assert hero_arkit.classify_response("Garment.RainShell", "Frosted") == "cloth"
