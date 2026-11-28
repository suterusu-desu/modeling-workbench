import json

import numpy as np
from PIL import Image
import pytest

from workbench import concept_lock as lock


def plate():
    xyz = np.array(
        [[0, -0.5, -0.5], [0, 0.5, -0.5], [0, 0.5, 0.5], [0, -0.5, 0.5]], "f4"
    )
    tri = np.array([[0, 1, 2], [0, 2, 3]], "i4")
    uv = xyz[tri][:, :, [1, 2]] + 0.5
    return dict(
        xyz=xyz, triangles=tri, uv=uv, normals=np.tile([1, 0, 0], (4, 1)).astype("f4")
    )


def test_first_visible_surface_and_uv_orientation():
    geo = plate()
    # One closer triangle must occlude the original in both the guide and projection.
    geo["xyz"] = np.vstack([geo["xyz"], geo["xyz"][:3] + [0.2, 0, 0]]).astype("f4")
    geo["triangles"] = np.vstack([geo["triangles"], [4, 5, 6]]).astype("i4")
    face, bary, depth = lock.raster(geo, 0, np.zeros(3), 1, 8)
    assert face.reshape(8, 8)[6, 6] == 2
    assert depth.reshape(8, 8)[6, 6] == pytest.approx(2.8)
    index = 1 * 8 + 1
    uv = bary[index] @ geo["uv"][face[index]]
    np.testing.assert_allclose(uv, [1.5 / 8, 1 - 1.5 / 8], atol=1e-6)


def test_material_continuity_rejects_introduced_edges_and_accepts_a_common_crease():
    regions = {"cheek": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]}
    base = np.full((96, 96, 3), [182, 136, 103], dtype=np.uint8)
    stained = base.copy()
    stained[24:72, 30:70] = [238, 191, 159]
    owners = np.zeros((96, 96), int)
    old, _ = lock.seam_check(stained, regions, reference=([base], owners))
    assert old["cheek"]["coherent_steps"] > 0
    matched, _ = lock.seam_check(stained, regions, reference=([stained], owners))
    assert matched["cheek"]["coherent_steps"] == 0


def test_single_view_reprojection_and_padding(tmp_path):
    r = tmp_path / "capture"
    r.mkdir()
    np.savez(r / "surface.npz", **plate())
    image = Image.new("RGB", (128, 128), (128, 128, 128))
    image.paste((180, 105, 73), (11, 11, 117, 117))
    image.save(tmp_path / "donor.png")
    Image.new("RGBA", (128, 128), (50, 50, 50, 255)).save(tmp_path / "old.png")
    lock.guides(r / "surface.npz", tmp_path / "old.png", r, [0, 0, 0], 1.2, 128)
    xy = [[0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.9], [0.5, 0.5]]
    config = dict(
        views={"front": "donor.png"},
        alignment={"front": [[v, v] for v in xy]},
        albedo="old.png",
        size=128,
    )
    lock.project_views(tmp_path, config, r)
    result = np.asarray(Image.open(r / "albedo.png"))
    np.testing.assert_allclose(result[64, 64, :3], [180, 105, 73], atol=1)
    assert json.loads((r / "projection.json").read_text())["covered_texels"] > 14000


def test_generation_request_limit_applies_to_all_views(tmp_path):
    with pytest.raises(ValueError, match="four"):
        lock.requests(tmp_path, dict(views=lock.ANGLES), tmp_path)


def test_material_case_refuses_to_rebake_or_use_another_rig(tmp_path):
    from hashlib import sha256
    from workbench.metahuman.pipeline import run

    root = tmp_path / "canonical"
    root.mkdir()
    for name in ("original.dna", "region.npz"):
        (tmp_path / name).touch()
    (root / "head.dna").write_bytes(b"accepted")
    case = dict(
        output="canonical",
        showcase="earlier",
        pilot="pilot",
        source_dna="original.dna",
        region_archive="region.npz",
        bindings=str(tmp_path),
        dna_name="head.dna",
        approved_dna_sha256=sha256(b"accepted").hexdigest(),
    )
    (tmp_path / "case.json").write_text(json.dumps(case))
    with pytest.raises(ValueError, match="read-only DNA"):
        run(tmp_path, "case.json", "bake")
    (root / "head.dna").write_bytes(b"other")
    with pytest.raises(ValueError, match="read-only DNA"):
        run(tmp_path, "case.json", "reel")


def test_generation_references_only_hash_pinned_turnaround(tmp_path):
    from hashlib import sha256

    folder = tmp_path / "turnaround"
    folder.mkdir()
    concept = folder / "front.png"
    Image.new("RGB", (8, 8), "tan").save(concept)
    output = tmp_path / "exports"
    output.mkdir()
    (output / "clay.png").write_bytes(concept.read_bytes())
    spec = dict(
        views={"front": "exports/generated.png"},
        concepts={"front": "turnaround/front.png"},
    )
    (folder / "provenance.json").write_text(
        json.dumps({"front": {"sha256": sha256(concept.read_bytes()).hexdigest()}})
    )
    result = lock.requests(tmp_path, spec, output)
    assert result["requests"][0]["references"] == [str(concept)]
    spec["concepts"]["front"] = "exports/clay.png"
    with pytest.raises(ValueError, match="original turnaround"):
        lock.requests(tmp_path, spec, output)
    spec["concepts"]["front"] = "turnaround/front.png"
    concept.write_bytes(b"substituted")
    with pytest.raises(ValueError, match="verified original"):
        lock.requests(tmp_path, spec, output)
