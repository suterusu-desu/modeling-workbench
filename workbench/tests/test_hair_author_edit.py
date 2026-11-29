"""Synthetic authoring fixtures exercise label transactions and the protected root arc."""

import json
from pathlib import Path

import numpy as np

from workbench.hair_author.edits import apply_edit, arc, read_state


def fixture(folder):
    from PIL import Image

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # Two adjacent rectangular strips on a smooth planar scalp.
    grid = np.array(
        [
            [x, y, 0.002]
            for x in np.linspace(-0.014, 0.014, 7)
            for y in np.linspace(0.0, 0.13, 23)
        ]
    )
    faces = []
    labels = []
    for x in range(6):
        for y in range(22):
            i = x * 23 + y
            faces.extend(([i, i + 23, i + 24], [i, i + 24, i + 1]))
            labels.extend([int(x >= 3)] * 2)
    head = np.array([[-0.1, 0, 0], [0.1, 0, 0], [0.1, 0.16, 0], [-0.1, 0.16, 0]])
    tri = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
    np.savez(
        folder / "geometry.npz",
        xyz=head,
        triangles=tri,
        uv=np.array([[[0.0, 0], [1, 0], [1, 1]], [[0.0, 0], [1, 1], [0, 1]]]),
        hair_xyz=grid,
        hair_tri=np.asarray(faces, np.int32),
    )
    np.save(folder / "face-labels.npy", np.array(labels, np.int32))
    locks = []
    for k, x in enumerate((-0.007, 0.007)):
        s = np.linspace(0, 1, 20)
        p = np.column_stack((0 * s + x, 0.13 * s, 0.002 * s))
        u = (x + 0.1) / 0.2
        locks.append(
            {
                "lock_id": k,
                "role": "main",
                "points_m": p.tolist(),
                "width_mm": [10.0] * 20,
                "thickness_mm": [2.0] * 20,
                "twist_rad": [0.0] * 20,
                "rgba": [0.9, 0.3 + 0.6 * k, 0.2, 1],
                "_HOST": 0,
                "_BIND": [u, 0.0, 0.0],
            }
        )
    (folder / "locks.json").write_text(
        json.dumps({"face_labels": "face-labels.npy", "locks": locks, "format": "test"})
    )
    Image.fromarray(np.arange(256, dtype=np.uint8).reshape(16, 16)).save(
        folder / "hairline_density.png"
    )
    return folder


def test_measured_edit_protects_root_and_rejects_stale_snapshot(tmp_path):
    import pytest

    folder = fixture(tmp_path)
    original, lab, rev = read_state(folder)
    apply_edit(
        folder,
        {"op": "bend", "lock_id": 0, "delta_mm": [5, 0, 0], "expected_revision": rev},
    )
    result, newlabels, _ = read_state(folder)
    old = np.asarray(original["locks"][0]["points_m"])
    new = np.asarray(result["locks"][0]["points_m"])
    np.testing.assert_array_equal(new[arc(old) <= 0.04], old[arc(old) <= 0.04])
    np.testing.assert_allclose(new[-1] - old[-1], [0.005, 0, 0], atol=1e-11)
    np.testing.assert_array_equal(lab, newlabels)
    with pytest.raises(ValueError, match="changed on disk"):
        apply_edit(folder, {"op": "prune", "lock_id": 1, "expected_revision": rev})


def test_face_assignment_split_merge_prune_and_determinism(tmp_path):
    fs = [fixture(tmp_path / k) for k in ("a", "b")]
    for f in fs:
        # Separate one longitudinal band, retaining original face IDs.
        original = np.load(f / "face-labels.npy")
        apply_edit(f, {"op": "split", "lock_id": 0, "face_ids": list(range(44))})
        doc, labels, _ = read_state(f)
        assert len(doc["locks"]) == 3 and (labels[:44] == 2).all()
        np.testing.assert_array_equal(np.load(f / "face-labels.npy"), original)
        assert not np.allclose(doc["locks"][0]["points_m"], doc["locks"][2]["points_m"])
        apply_edit(
            f, {"op": "reassign", "lock_id": 0, "face_ids": [44 * 4, 44 * 4 + 1]}
        )
        apply_edit(f, {"op": "merge", "lock_id": 0, "source_ids": [2]})
        apply_edit(f, {"op": "prune", "lock_id": 1})
        assert (read_state(f)[1][44 * 4 : 44 * 4 + 2] == 0).all()
        assert (read_state(f)[1] == -1).any()
    assert read_state(fs[0])[2] == read_state(fs[1])[2]


def test_wisp_binding_profile_and_failed_batch_are_atomic(tmp_path):
    import pytest

    folder = fixture(tmp_path)
    apply_edit(
        folder,
        {
            "op": "add-wisp",
            "points_m": [[0, 0.01, 0.001], [0, 0.1, 0.005]],
            "trace": {"reference": "face"},
        },
    )
    doc, _, rev = read_state(folder)
    w = doc["locks"][-1]
    assert (
        w["role"] == "hero_wisp" and w["face_count"] == 0 and len(w["points_m"]) == 20
    )
    assert abs(w["points_m"][0][2]) < 1e-14 and w["_BIND"][2] == 0
    apply_edit(folder, {"op": "reprofile", "lock_id": 2, "width_mm": 0.63})
    assert read_state(folder)[0]["locks"][-1]["width_mm"] == [0.63] * 20
    before = read_state(folder)[2]
    with pytest.raises(ValueError):
        apply_edit(
            folder,
            {
                "op": "batch",
                "operations": [
                    {"op": "prune", "lock_id": 2},
                    {"op": "prune", "lock_id": 22},
                ],
            },
        )
    assert read_state(folder)[2] == before and before != rev


def test_hostile_tangent_cannot_change_protected_cubic(tmp_path):
    from workbench.hair_author.edits import protected_count, stored_controls

    folder = fixture(tmp_path)
    before = read_state(folder)[0]["locks"][0]
    p = np.array(before["points_m"])
    stop = protected_count(p)
    prefix = stored_controls(before)
    controls = {k: v.copy() for k, v in prefix.items()}
    controls["right"][0, 1] += 0.3
    controls["left"][stop - 1, 2] -= 0.1
    controls["co"][stop - 1, 0] += 0.1
    controls["left"][-1, 1] += 0.015
    apply_edit(
        folder,
        {
            "op": "wire",
            "lock_id": 0,
            "points_m": p.tolist(),
            "curve": {k: v.tolist() for k, v in controls.items()},
        },
    )
    result = stored_controls(read_state(folder)[0]["locks"][0])
    for key in result:
        np.testing.assert_array_equal(result[key][:stop], prefix[key][:stop])
    np.testing.assert_allclose(result["left"][-1], controls["left"][-1])


def native_face_operators(folder):
    import bpy

    from workbench.hair_author import blender_panel as panel
    from workbench.hair_author.native_editor import build_native

    # Test class registration in a factory process; the application-profile
    # registration + independent ordinary reopening are covered by verify_blend.
    folder = Path(folder)
    build_native(folder)
    volume = bpy.data.objects[panel.VOLUME]
    scene = bpy.context.scene

    def choose_faces(indices):
        bpy.context.view_layer.objects.active = volume
        volume.select_set(True)
        mask = np.zeros(len(volume.data.polygons), bool)
        mask[indices] = True
        volume.data.polygons.foreach_set("select", mask)
        bpy.context.view_layer.update()

    scene.hair_target = 0
    choose_faces(np.arange(44))
    assert bpy.ops.hair_author.lock(action="split") == {"FINISHED"}
    doc, labels, _ = read_state(folder)
    assert len(doc["locks"]) == 3 and np.all(labels[:44] == 2)
    # Reassign the same native polygon index the artist selected.
    choose_faces([145])
    assert bpy.ops.hair_author.lock(action="reassign") == {"FINISHED"}
    assert read_state(folder)[1][145] == 0
    bpy.ops.object.select_all(action="DESELECT")
    wire = next(
        o for o in bpy.data.collections[panel.WIRES].objects if o["lock_id"] == 2
    )
    wire.select_set(True)
    bpy.context.view_layer.objects.active = wire
    assert bpy.ops.hair_author.lock(action="merge") == {"FINISHED"}
    doc, labels, _ = read_state(folder)
    assert len(doc["locks"]) == 2 and not np.any(labels == 2)
    idx = np.empty(len(labels), "i4")
    volume.data.polygons.foreach_get("material_index", idx)
    np.testing.assert_array_equal(
        np.asarray([-1] + [k["lock_id"] for k in doc["locks"]])[idx], labels
    )


def test_sidebar_reassign_split_merge_native_faces(tmp_path):
    import pytest

    from workbench.blender import executable
    from workbench.trials import run_native

    try:
        executable()
    except ValueError:
        pytest.skip("Requires an installed Blender for the native sidebar operators")
    fixture(tmp_path)
    run_native(
        None,
        "from workbench.tests.test_hair_author_edit import native_face_operators;native_face_operators(sys.argv[-1])",
        [tmp_path],
        timeout=90,
    )
