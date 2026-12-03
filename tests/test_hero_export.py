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
