"""Bounded editor operations for a duplicate MetaHuman Character and local speech solve."""

import hashlib
import json
import os
import traceback
from pathlib import Path

import unreal

ROOT = Path(os.environ["WORKBENCH_SHOWCASE"])


SOURCE = os.environ["WORKBENCH_MHC"]


TARGET = os.environ.get("WORKBENCH_MHC_TARGET", SOURCE + "_Polish")
if SOURCE == TARGET:
    raise ValueError("Choose a separate Character for sculpting")


def editing():
    sub = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)
    character = unreal.load_asset(TARGET)
    if not character:
        character = unreal.EditorAssetLibrary.duplicate_asset(SOURCE, TARGET)
    if not character or not (
        sub.is_object_added_for_editing(character)
        or sub.try_add_object_to_edit(character)
    ):
        raise RuntimeError("Unable to open working character")
    return sub, character


def capture_sculpt_surface(character, stage):
    """Export the editor's current LOD0 preview for measurement before cloud rigging."""
    folder = TARGET.rsplit("/", 1)[0] + "/Measurements/" + stage
    params = unreal.MetaHumanGeometryExportParams()
    params.project_path = folder
    params.head_skeletal_mesh = True
    params.body_skeletal_mesh = False
    params.full_body_skeletal_mesh = False
    params.overwrite_existing_assets = True
    unreal.MetaHumanCharacterExportBlueprintLibrary.export_geometry(character, params)
    mesh = unreal.load_asset(folder + "/" + character.get_name() + "_Head")
    if not mesh:
        raise RuntimeError("UE did not export the working head preview")
    task = unreal.AssetExportTask()
    task.object = mesh
    task.filename = str(ROOT / (stage + "-head.fbx"))
    task.automated = True
    task.prompt = False
    task.replace_identical = True
    task.options = unreal.FbxExportOption()
    task.options.level_of_detail = False
    task.options.export_morph_targets = False
    if (
        not unreal.Exporter.run_asset_export_task(task)
        or not Path(task.filename).is_file()
    ):
        raise RuntimeError("Missing neutral LOD0 preview: " + str(task.errors))
    return task.filename


def apply_targets(sub, character, plan, precision=False):
    """Resolve absolute native landmark targets, including after a partial editor run."""
    indices = [row["index"] for row in plan]
    goals = [unreal.Vector(*row["target_cm"]) for row in plan]
    prior = float("inf")
    history = []
    limit = 320 if precision else 9
    for step in range(limit):
        current = sub.get_face_landmarks(character)
        delta = [goal - current[i] for i, goal in zip(indices, goals, strict=True)]
        rms = (sum(v.length() ** 2 for v in delta) / len(delta)) ** 0.5
        history.append(10 * rms)
        converged = (max(v.length() for v in delta) < 0.008 or 0 <= prior - rms < 0.000001
                     if precision else rms < 0.02 or prior - rms < 0.002)
        if converged or step + 1 == limit:
            break
        sub.translate_face_landmarks(character, indices, delta)
        sub.commit_face_state(character)
        prior = rms
    return history


def execute(action):
    if action == "conform":
        from workbench.metahuman.ue_bridge import conform

        path = os.environ["WORKBENCH_MHI"]
        character = conform(path, SOURCE.rsplit("/", 1)[1])
        return {"asset": character.get_path_name(), "identity": path}
    sub, c = editing()
    receipt = ROOT / (action + "-ue.json")
    prior = json.loads(receipt.read_text()) if receipt.is_file() else {}
    target_file = ROOT / "sculpt-targets.json"
    target_digest = (
        hashlib.sha256(target_file.read_bytes()).hexdigest()
        if action == "sculpt" and target_file.is_file()
        else None
    )
    if (
        prior.get("target_sha256") == target_digest
        and action in ("inspect", "sculpt")
        and prior.get("asset") == c.get_path_name()
        and prior.get("landmarks")
    ):
        current = [[v.x, v.y, v.z] for v in sub.get_face_landmarks(c)]
        if action == "inspect" or all(
            abs(a - b) < 1e-4
            for row, old in zip(current, prior["landmarks"], strict=True)
            for a, b in zip(row, old, strict=True)
        ):
            if (
                os.environ.get("WORKBENCH_SCULPT_PREVIEW") == "1"
                and not Path(prior.get("preview", "")).is_file()
            ):
                prior["preview"] = capture_sculpt_surface(c, action)
            return prior
        raise RuntimeError("The duplicate Character changed after the saved sculpt")
    preview = ROOT / "reopen-head.fbx"
    geometry_digest = hashlib.sha256(preview.read_bytes()).hexdigest() if action == "rig" and preview.is_file() else None
    if action == "rig" and prior.get("dna") and Path(prior["dna"]).is_file() and prior.get("preview_sha256") == geometry_digest:
        return prior
    if action in ("inspect", "reopen"):
        landmarks = sub.get_face_landmarks(c)
        return {
            "asset": c.get_path_name(),
            "landmarks": [[v.x, v.y, v.z] for v in landmarks],
            **(
                {"preview": capture_sculpt_surface(c, action)}
                if os.environ.get("WORKBENCH_SCULPT_PREVIEW") == "1"
                else {}
            ),
        }
    if action == "sculpt":
        sub.remove_face_rig(c)
        progress = {}
        if target_digest:
            spec = json.loads(target_file.read_text())
            if spec["asset"] != c.get_path_name():
                raise ValueError(
                    "Absolute sculpt targets belong to a different Character"
                )
            progress["residual_rms_mm"] = apply_targets(sub, c, spec["targets"], spec.get("precision", False))
            progress["target_sha256"] = target_digest
        else:
            edits = json.loads((ROOT / "lid-sculpt.json").read_text())
            sub.translate_face_landmarks(
                c,
                [e["index"] for e in edits],
                [unreal.Vector(*e["delta"]) for e in edits],
            )
            sub.commit_face_state(c)
        unreal.EditorAssetLibrary.save_loaded_asset(c, False)
        return {
            "asset": c.get_path_name(),
            "landmarks": [[v.x, v.y, v.z] for v in sub.get_face_landmarks(c)],
            **progress,
            **(
                {"preview": capture_sculpt_surface(c, action)}
                if os.environ.get("WORKBENCH_SCULPT_PREVIEW") == "1"
                else {}
            ),
        }
    if action in ("orbital-fit", "regional-fit"):
        parts = json.loads((ROOT / (action + ".json")).read_text())
        sub.remove_face_rig(c)
        params = unreal.MetaHumanCharacterFitToVerticesParams()
        params.head_vertices = [unreal.Vector(*p) for p in parts["head"]]
        params.left_eye_vertices = [unreal.Vector(*p) for p in parts["eyeLeft"]]
        params.right_eye_vertices = [unreal.Vector(*p) for p in parts["eyeRight"]]
        options = params.options
        options.alignment_options = unreal.MetaHumanAlignmentOptions.NONE
        options.disable_high_frequency_delta = False
        options.adapt_neck = False
        params.options = options
        if not sub.fit_state_to_target_vertices(c, params):
            raise RuntimeError("UE declined the pre-rig orbital fit")
        sub.commit_face_state(c)
        unreal.EditorAssetLibrary.save_loaded_asset(c, False)
        return {"asset": c.get_path_name(), "source": SOURCE}
    if action == "rig":
        request = unreal.MetaHumanCharacterAutoRiggingRequestParams()
        request.rig_type = unreal.MetaHumanRigType.JOINTS_AND_BLEND_SHAPES
        request.blocking = True
        request.report_progress = True
        sub.request_auto_rigging(c, request)
        unreal.EditorAssetLibrary.save_loaded_asset(c, False)
        from workbench.metahuman.ue_bridge import export_head

        return {"dna": str(export_head(c, ROOT / "ue-dcc-export")), "preview_sha256": geometry_digest}
    if action == "export":
        from workbench.metahuman.ue_bridge import export_dcc, face_texture_sources

        if os.environ.get("WORKBENCH_REQUEST_4K") == "1":
            info = c.get_editor_property("synthesized_face_textures_info")
            if not info or min(min(v.get_editor_property("size_x"), v.get_editor_property("size_y"))
                               for v in info.values()) < 4096:
                face_texture_sources(c, blocking=True)
            unreal.EditorAssetLibrary.save_loaded_asset(c, False)
        export_dcc(c, ROOT / "ue-dcc-export",
                   bake_makeup=os.environ.get("WORKBENCH_BAKE_MAKEUP", "1") == "1")
        packages = list((ROOT / "ue-dcc-export").glob("*/head.dna"))
        if len(packages) != 1 or not packages[0].stat().st_size:
            raise RuntimeError("Expected one complete DCC head package")
        for filename in ("Head_SRMF.png","Head_Normal.png","Head_Basecolor_Animated_CM3.png"):
            if not (packages[0].parent / "Maps" / filename).is_file():
                raise RuntimeError(f"Incomplete DCC maps: {filename}")
        result = {"packages": [str(p) for p in packages], "asset": c.get_path_name()}
        if os.environ.get("WORKBENCH_VERIFY_DNA"):
            from workbench.metahuman.ue_bridge import export_head
            saved = export_head(c, ROOT / "ue-dcc-export")
            expected = Path(os.environ["WORKBENCH_VERIFY_DNA"])
            if hashlib.sha256(expected.read_bytes()).digest() != hashlib.sha256(saved.read_bytes()).digest():
                raise RuntimeError("Published Character differs from the verified standalone DNA")
            result["dna"] = str(saved)
        return result
    if action == "speech":
        from workbench.metahuman.ue_speech import solve

        return solve(ROOT, SOURCE.rsplit("/", 1)[0])
    raise ValueError(action)


def dispatch(action):
    if action not in ("conform", "inspect", "reopen", "sculpt", "orbital-fit", "regional-fit", "rig", "export", "speech"):
        raise ValueError("Unknown MetaHuman showcase operation")
    try:
        result = execute(action)
    except Exception:
        result = {"error": traceback.format_exc()}
        unreal.log_error(result["error"])
    (ROOT / (action + "-ue.json")).write_text(json.dumps(result, indent=2))


def poll(_dt):
    request = ROOT / "editor-request.json"
    if request.is_file():
        try:
            action = json.loads(request.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            return
        request.unlink()
        dispatch(action)


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    stage = os.environ.get("WORKBENCH_STAGE")
    if stage:
        dispatch(stage)
    else:
        dispatch("inspect")
        _listener = unreal.register_slate_post_tick_callback(poll)
