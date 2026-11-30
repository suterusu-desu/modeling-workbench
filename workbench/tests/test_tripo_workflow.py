from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from workbench import workspace
from workbench.tripo_workflow import handoff, packs, qa


def test_wardrobe_design_and_cross_view_anchor_are_pinned(tmp_path, monkeypatch):
    root = tmp_path / "asset"
    workspace.init(root)
    originals = root / "turnaround" / ("e" * 32)
    originals.mkdir()
    Image.new("RGB", (32, 32)).save(originals / "face.png")
    design = root / "concepts" / "chosen.png"
    design.parent.mkdir(exist_ok=True)
    Image.new("RGB", (64, 32)).save(design)
    with pytest.raises(ValueError, match="pinned"):
        packs.initialize(
            root,
            "body",
            originals.name,
            design=design.relative_to(root),
            design_sha256="bad",
        )
    packs.initialize(
        root,
        "body",
        originals.name,
        design=design.relative_to(root),
        design_sha256=packs.sha(design),
    )
    assert packs.input_paths(root, "body", "sheet") == [design, originals / "face.png"]
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    native = packs.native_output_root()
    native.mkdir(parents=True)
    strip = native / "exec-strip.png"
    Image.new("RGB", (800, 200)).save(strip)
    packs.record_native(root, "body", "sheet", strip, native, "Strip")
    view = native / "exec-view.png"
    Image.new("RGB", (1024, 1024)).save(view)
    for name in ("front", "back", "right"):
        packs.record_native(root, "body", name, view, native, "View")
    packs.record_native(
        root, "body", "left", view, native, "Opposite view", anchor="right"
    )
    assert set(packs.raw_inputs(root, "body")) == set(packs.CARDINALS)
    with pytest.raises(ValueError, match="directly registered"):
        packs.input_paths(root, "body", "front", anchor="left")
    Image.new("RGB", (64, 32), "red").save(design)
    with pytest.raises(ValueError, match="pinned"):
        packs.raw_inputs(root, "body")


def test_first_bind_failure_does_not_claim_project_and_obliques_are_optional(tmp_path):
    root = tmp_path / "asset"
    workspace.init(root)
    incomplete = root / "turnaround" / ("a" * 32)
    incomplete.mkdir()
    with pytest.raises(FileNotFoundError):
        packs.initialize(root, "head-haired", incomplete.name)
    assert not (packs.area(root) / "original-art.json").exists()
    originals = root / "turnaround" / ("b" * 32)
    originals.mkdir()
    for name in packs.SOURCE_VIEWS:
        Image.new("RGB", (32, 32)).save(originals / (name + ".png"))
    spec = packs.initialize(
        root, "head-haired", originals.name, subject="Short curly hair"
    )
    assert spec["subject"] == "Short curly hair"
    assert set(packs.checked_originals(root, "head-haired")) == set(packs.SOURCE_VIEWS)
    assert len(spec["views"]) == 6


def test_material_qa_requires_visual_inspection_for_current_pixels(
    tmp_path, monkeypatch
):
    from workbench.tripo_workflow.normalize import normalize_pack

    root = tmp_path / "asset"
    workspace.init(root)
    originals = root / "turnaround" / ("c" * 32)
    originals.mkdir()
    for name in packs.CARDINALS:
        Image.new("RGB", (32, 32)).save(originals / (name + ".png"))
    packs.initialize(root, "prop", originals.name)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    native = packs.native_output_root()
    native.mkdir(parents=True)
    strip = native / "exec-four.png"
    Image.new("RGB", (600, 150)).save(strip)
    packs.record_native(root, "prop", "sheet", strip, native, "Test prop strip")
    pixels = np.full((1024, 1024, 3), 204, dtype="uint8")
    pixels[203:819, 286:730] = np.random.default_rng(24).integers(
        65, 110, (616, 444, 3), dtype="uint8"
    )
    view = native / "exec-prop.png"
    Image.fromarray(pixels).save(view)
    for name in packs.CARDINALS:
        packs.record_native(root, "prop", name, view, native, "Test material")
    normalize_pack(root, "prop")
    first = qa.run(root, "prop")
    assert first["metrics_pass"] and not first["passed"]
    folder = packs.pack(root, "prop")
    box = first["views"]["front"]["native_detail"]["upper"]["box"]
    expected = Image.open(view).crop(box)
    with Image.open(folder / "patches-1to1.png") as sheet:
        actual = sheet.crop((116, 30, 116 + expected.width, 30 + expected.height))
    assert actual.tobytes() == expected.tobytes()
    review = packs.read(folder / "visual-inspection.template.json")
    for checks in review["views"].values():
        checks.update(dict.fromkeys(checks, True))
    packs.write(folder / "visual-inspection.json", review)
    assert qa.run(root, "prop")["passed"]
    review["normalized_sha256"]["front"] = "0" * 64
    packs.write(folder / "visual-inspection.json", review)
    assert not qa.run(root, "prop")["visual_pass"]


def test_periodic_texture_and_reconstructed_small_crop():
    rng = np.random.default_rng(3)
    a = np.clip(160 + rng.normal(0, 7, (128, 128)), 0, 255).astype("uint8")
    y, x = np.indices(a.shape)
    silk = np.clip(
        a + 31 * np.sin(2 * np.pi * (x + y) / 8) + 36 * np.sin(2 * np.pi * (x - y) / 8),
        0,
        255,
    ).astype("uint8")

    def rgb(v):
        return Image.fromarray(v).convert("RGB")

    natural = qa.detail(rgb(a))
    screen = qa.detail(rgb(silk))
    blurred = rgb(a[::5, ::5]).resize((128, 128), Image.Resampling.BICUBIC)
    assert natural["periodic_peak_energy"] < 0.115 < screen["periodic_peak_energy"]
    assert (
        qa.detail(blurred)["laplacian_gradient_ratio"]
        < natural["laplacian_gradient_ratio"] * 0.2
    )
    assert (
        qa.detail(blurred)["laplacian_gradient_ratio"]
        < 0.85
        < natural["laplacian_gradient_ratio"]
    )


def test_mirror_color_and_detail_without_background_dominance():
    rng = np.random.default_rng(93)
    a = np.full((320, 300, 3), 204, np.uint8)
    a[45:296, 80:230] = rng.integers(25, 110, (251, 150, 1), dtype="u1")
    a[130:159, 57:90] = 72
    left = Image.fromarray(a)
    assert qa.mirrored_similarity(
        left, left.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    )["duplicate"]
    b = a[:, ::-1].copy()
    b[45:296, 70:220] = rng.integers(25, 110, (251, 150, 1), dtype="u1")
    assert not qa.mirrored_similarity(left, Image.fromarray(b))["duplicate"]
    assert qa.color(Image.new("RGB", (32, 32), "#cccccc")) is None


def test_source_and_derived_inputs_require_original_lineage(tmp_path, monkeypatch):
    root = tmp_path / "asset"
    workspace.init(root)
    ident = "a" * 32
    orig = root / "turnaround" / ident
    orig.mkdir()
    for n in packs.SOURCE_VIEWS:
        Image.new("RGB", (256, 256), "#b1927f").save(orig / (n + ".png"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    native = packs.native_output_root()
    native.mkdir(parents=True)
    generated = native / "exec-swatch.png"
    Image.new("RGB", (800, 240), "#aa9988").save(generated)
    packs.initialize(root, "head-clean", ident)
    for bad in (
        "../exports/metahuman",
        "/outside",
        "tripo-bare-head-native",
        "x.uasset",
    ):
        with pytest.raises(ValueError):
            packs.initialize(root, "head-clean", bad)
    with pytest.raises(ValueError):
        packs.original(root, ident, "veteran_head.dna")
    with pytest.raises(ValueError):
        packs.record_native(
            root, "head-clean", "sheet", orig / "face.png", native, "prompt"
        )
    packs.record_native(root, "head-clean", "sheet", generated, native, "prompt")
    allowed = packs.input_paths(root, "head-clean", "left")
    assert allowed[:4] == [orig / (n + ".png") for n in packs.SOURCE_VIEWS]
    assert allowed[-1].parent.name == "cells"
    Image.new("RGB", (80, 80)).save(allowed[-1])
    with pytest.raises(ValueError, match="cell changed"):
        packs.input_paths(root, "head-clean", "left")
    Image.new("RGB", (128, 128)).save(orig / "face.png")
    with pytest.raises(ValueError, match="source changed"):
        packs.input_paths(root, "head-clean", "sheet")


def test_handoff_gates_hashes_variants_and_local_settings(tmp_path, monkeypatch):
    root = tmp_path / "asset"
    workspace.init(root)
    slot = "head-clean"
    folder = packs.pack(root, slot)
    (folder / "normalized").mkdir(parents=True)
    files = {}
    for i, n in enumerate(packs.CARDINALS):
        path = folder / "normalized" / (n + ".png")
        Image.new("RGB", (80, 80), (180 + i, 130, 125)).save(path)
        files[n] = packs.sha(path)
    packs.write(
        folder / "normalization.json",
        {"views": {n: {"raw_sha256": "a" * 64} for n in files}},
    )
    packs.write(folder / "pack.json", {"originals": {"face": "a" * 64}})
    report = {
        "passed": False,
        "metric_errors": ["mirrored"],
        "normalized_sha256": files,
    }
    monkeypatch.setattr(qa, "run", lambda *_: report)
    with pytest.raises(ValueError, match="mirrored"):
        handoff.publish(root, slot)
    report["passed"] = True
    packs.write(folder / "qa.json", report)
    paths = handoff.publish(root, slot)
    assert paths == handoff.publish(root, slot)
    first, three = map(Path, paths)
    assert set(packs.read(first / "recipe.json")["providers"]) == {
        "hy3d-3.6",
        "tripo-h3.5-4view",
    }
    assert not (three / "left.png").exists()
    assert packs.read(three / "recipe.json")["views"] == ["front", "right", "back"]
    (folder / "normalized/front.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        handoff.publish(root, slot)
    assert packs.sha(first / "front.png") == files["front"]
