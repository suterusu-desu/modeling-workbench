import numpy as np
import pytest

from workbench.metahuman.portrait_fit import field
from workbench.metahuman.portrait_review import register


def test_visible_sheet_moves_in_image_plane_only():
    vertices = np.array([[0, 0, 0], [0.1, 0, 0], [0.1, 0.25, 0]])
    cameras = {"front": dict(angle=0, center_m=[0, 0, 0], width_m=1, size=100)}
    mark = dict(
        view="front",
        mesh_px=[50, 50],
        target_px=[52, 49],
        radius_mm=40,
        components=[0, 1],
    )
    displacement = field(vertices, [mark], cameras)
    np.testing.assert_array_equal(displacement[[0, 2]], np.zeros((2, 3)))
    np.testing.assert_allclose(displacement[1], [0, 0.02, 0.01], atol=0.0003)
    with pytest.raises(ValueError):
        field(vertices, [{**mark, "components": [2]}], cameras)


def test_photo_registration_cannot_stretch_a_jaw_to_match():
    image = np.zeros((16, 16, 3), "u1")
    source = np.array([[2, 2], [6, 2], [4, 6]])
    _, matrix = register(image, source, source * 2 + [1, 3], 32)
    np.testing.assert_allclose(matrix, [[2, 0, 1], [0, 2, 3]])


def test_lid_sweep_preserves_radius_about_globe_despite_dense_anterior_vertices():
    from workbench.metahuman.portrait_fit import orbital_roll

    center = np.array([0.09, 0.035, 0.12])
    sides = np.vstack([np.eye(3), -np.eye(3), np.repeat([[1, 0, 0]], 12, axis=0)])
    globe = center + sides * 0.013
    lids = center + np.array([[0.013, 0.003, 0.003], [0.011, -0.007, -0.004]])
    fit = dict(
        rendered_edges_px=[235, 252], roll_mm=[1, -1, 0.3, -0.1, 0.2, 0.1, -0.7, 0.4]
    )
    camera = dict(width_m=0.275, size=512, center_m=[0.015, 0, 0.113])
    rotated = lids + orbital_roll(lids, globe, fit, camera)
    assert np.linalg.norm(rotated - lids) > 0.0005
    np.testing.assert_allclose(
        np.linalg.norm(rotated - center, axis=1),
        np.linalg.norm(lids - center, axis=1),
        atol=1e-10,
    )


def test_each_conditioning_reference_requires_its_own_acquisition_hash(tmp_path):
    from hashlib import sha256
    import json
    from PIL import Image
    from workbench.concept_lock import requests

    sources = tmp_path / "turnaround"
    sources.mkdir()
    output = tmp_path / "candidate"
    output.mkdir()
    refs = {}
    case = dict(
        views={"left-three-quarter": "candidate/generated.png"},
        concepts={},
        generation_references={"left-three-quarter": ["front", "left"]},
    )
    for name, tone in (("front", "tan"), ("left", "brown")):
        path = sources / (name + ".png")
        Image.new("RGB", (8, 8), tone).save(path)
        refs[name] = {"sha256": sha256(path.read_bytes()).hexdigest()}
        case["concepts"][name] = path.relative_to(tmp_path).as_posix()
    (sources / "provenance.json").write_text(json.dumps(refs))
    row = requests(tmp_path, case, output)["requests"][0]
    assert row["reference_sha256"] == [refs[k]["sha256"] for k in ("front", "left")]
    (sources / "left.png").write_bytes(b"unregistered")
    with pytest.raises(ValueError, match="verified original"):
        requests(tmp_path, case, output)
