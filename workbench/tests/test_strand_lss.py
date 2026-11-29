"""Small geometric fixtures for the strand attachment and dual export paths."""

import shutil

import numpy as np
import pytest

from workbench.strand_binding import GROUPS, Surface, rooted, transport
from workbench.strand_clearance import Probe
from workbench.strand_lss import LineAsset, guide_neighbours, yup
from workbench.strand_validate import accessor


def test_large_triangle_edge_beats_nearer_centroid():
    verts = np.array(
        [[0.0, 0, 0], [5, 0, 0], [0, 0.2, 0], [4, 0, 0.2], [4, 0.1, 0.2], [4.1, 0, 0.2]]
    )
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    queries = np.array([[4.01, -0.01, 0.01], [4.01, 0.01, 0.19]])
    host, feet, bary = Surface(verts, faces).nearest(queries)
    np.testing.assert_array_equal(host, [0, 1])
    np.testing.assert_allclose(feet, [[4.01, 0, 0], [4.01, 0.01, 0.2]])
    np.testing.assert_allclose((bary[..., None] * verts[faces[host]]).sum(1), feet)


def test_deformed_attachment_rotates_shaft():
    xyz = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    tri = np.array([[0, 1, 2]])
    h, b = np.array([0]), np.array([[0.2, 0.3, 0]])
    root = rooted(xyz, tri, h, b)[0]
    shaft = np.array([[root, root + [0, 0, 0.01]]])
    rotated = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    result = transport(shaft, h, b, xyz, xyz @ rotated + 2, tri)
    np.testing.assert_allclose(result, shaft @ rotated + 2, atol=1e-7)


@pytest.mark.skipif(
    not (shutil.which("g++") or shutil.which("clang++")),
    reason="native compiler unavailable",
)
def test_tapered_radius_can_hit_with_clear_centerline(tmp_path):
    probe = Probe(tmp_path)
    v = np.array([[-1.0, -1, 0], [1, -1, 0], [0, 1, 0]])
    t = np.array([[0, 1, 2]])
    p = np.array(
        [[[0, 0, 30e-6], [0.005, 0, 30e-6]], [[0, 0, 0.001], [0.005, 0, 0.001]]]
    )
    np.testing.assert_array_equal(
        probe.query(v, t, p, np.full((2, 2), 40e-6)), [[True], [False]]
    )
    np.testing.assert_array_equal(probe.query(v, t, p), np.zeros((2, 2)))


def test_guides_do_not_jump_across_disconnected_skin():
    v = np.array(
        [[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0.001], [1, 0, 0.001], [0, 1, 0.001]]
    )
    t = np.array([[0, 1, 2], [3, 4, 5]])
    roots = np.array(
        [
            [0.1, 0.1, 0],
            [0.3, 0.1, 0],
            [0.2, 0.3, 0],
            [0.1, 0.1, 0.001],
            [0.3, 0.1, 0.001],
            [0.2, 0.3, 0.001],
        ]
    )
    data = {"Guides": roots[:, None], "Guides_host": np.repeat([0, 1], 3)}
    for name in GROUPS[:-1]:
        data[name] = roots[[0, 3], None]
        data[name + "_host"] = np.array([0, 1])
    ids, wt = guide_neighbours(v, t, data)["HairMain"]
    assert set(ids[0]) == {0, 1, 2} and set(ids[1]) == {3, 4, 5}
    np.testing.assert_allclose(wt.sum(1), 1)
    assert wt[0, 0] > 0.999


def test_pure_lines_duplicate_shared_endpoints_only_inside_strand():
    curves = np.array(
        [
            [[0.0, 0, 0], [0.1, 0.2, 0.3], [0.3, 0.2, 0.1]],
            [[1, 1, 1], [2, 1, 1], [2, 2, 1]],
        ],
        dtype="f4",
    )
    data = {
        "HairMain": curves,
        "HairMain_uv": np.array([[0.2, 0.3], [0.8, 0.1]]),
        "HairMain_radius": np.array([[4e-5, 2e-5, 1e-6]] * 2),
        "HairMain_silver": np.array([False, True]),
    }
    asset = LineAsset()
    asset.group("HairMain", data, None, portable=True, first_strand=0)
    for i, prim in enumerate(asset.doc["meshes"][0]["primitives"]):
        assert prim["mode"] == 1 and "indices" not in prim and prim["material"] == i
        assert set(prim["attributes"]) == {"POSITION", "_RADIUS", "TEXCOORD_0"}
        read = accessor(asset.doc, asset.bin, prim["attributes"]["POSITION"])
        np.testing.assert_array_equal(read, yup(curves[i, [0, 1, 1, 2]]))
    asset.doc["accessors"][0]["count"] += 1
    with pytest.raises(ValueError, match="outside"):
        accessor(asset.doc, asset.bin, 0)


def test_final_thinning_rejects_over_budget_and_keeps_bindings_in_step(
    tmp_path, monkeypatch
):
    from workbench import strand_clearance as clearance

    points = np.zeros((4, 3, 3), dtype="f4")
    points[:, 0, 0] = np.arange(4)
    data = {}
    for name in GROUPS:
        data.update(
            {
                name: points,
                name + "_host": np.arange(4),
                name + "_bind": np.zeros((4, 3)),
                name + "_radius": np.ones((4, 3)) * 4e-5,
            }
        )
    np.savez(tmp_path / "clearance-candidate.npz", **data)

    def hits(probe, curves, radius, host, vertices, triangles):
        return np.repeat((host == 2)[:, None], 2, axis=1), {}

    monkeypatch.setattr(clearance, "Probe", lambda cache: None)
    monkeypatch.setattr(clearance, "check", hits)
    rest = {"xyz": np.zeros((4, 3)), "triangles": np.zeros((4, 3), int)}
    poses = {"neutral": rest["xyz"]}
    with pytest.raises(ValueError, match="needs authoring repair"):
        clearance.finish_candidate(tmp_path, rest, poses, 0.2)
    assert not (tmp_path / "bound.npz").exists()
    clearance.finish_candidate(tmp_path, rest, poses, 0.26)
    with np.load(tmp_path / "bound.npz") as result:
        for name in GROUPS:
            np.testing.assert_array_equal(result[name + "_host"], [0, 1, 3])
            np.testing.assert_array_equal(result[name][:, 0, 0], [0, 1, 3])
            assert result[name + "_bind"].shape == (3, 3)
