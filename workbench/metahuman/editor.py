"""Bounded editor operations for a duplicate MetaHuman Character and local speech solve."""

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


def execute(action):
    if action == "conform":
        from workbench.metahuman.ue_bridge import conform

        path = os.environ["WORKBENCH_MHI"]
        character = conform(path, SOURCE.rsplit("/", 1)[1])
        return {"asset": character.get_path_name(), "identity": path}
    sub, c = editing()
    receipt = ROOT / (action + "-ue.json")
    prior = json.loads(receipt.read_text()) if receipt.is_file() else {}
    if (
        action in ("inspect", "sculpt")
        and prior.get("asset") == c.get_path_name()
        and prior.get("landmarks")
    ):
        current = [[v.x, v.y, v.z] for v in sub.get_face_landmarks(c)]
        if action == "inspect" or all(
            abs(a - b) < 1e-4
            for row, old in zip(current, prior["landmarks"], strict=True)
            for a, b in zip(row, old, strict=True)
        ):
            return prior
        raise RuntimeError("The duplicate Character changed after the saved sculpt")
    if action == "rig" and prior.get("dna") and Path(prior["dna"]).is_file():
        return prior
    if action == "inspect":
        landmarks = sub.get_face_landmarks(c)
        return {
            "asset": c.get_path_name(),
            "landmarks": [[v.x, v.y, v.z] for v in landmarks],
        }
    if action == "sculpt":
        edits = json.loads((ROOT / "lid-sculpt.json").read_text())
        sub.remove_face_rig(c)
        sub.translate_face_landmarks(
            c, [e["index"] for e in edits], [unreal.Vector(*e["delta"]) for e in edits]
        )
        sub.commit_face_state(c)
        unreal.EditorAssetLibrary.save_loaded_asset(c, False)
        return {
            "asset": c.get_path_name(),
            "landmarks": [[v.x, v.y, v.z] for v in sub.get_face_landmarks(c)],
        }
    if action == "rig":
        request = unreal.MetaHumanCharacterAutoRiggingRequestParams()
        request.rig_type = unreal.MetaHumanRigType.JOINTS_AND_BLEND_SHAPES
        request.blocking = True
        request.report_progress = True
        sub.request_auto_rigging(c, request)
        unreal.EditorAssetLibrary.save_loaded_asset(c, False)
        from workbench.metahuman.ue_bridge import export_head

        return {"dna": str(export_head(c, ROOT / "ue-dcc-export"))}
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
        return {"packages": [str(p) for p in packages]}
    if action == "speech":
        from workbench.metahuman.ue_speech import solve

        return solve(ROOT, SOURCE.rsplit("/", 1)[0])
    raise ValueError(action)


def dispatch(action):
    if action not in ("conform", "inspect", "sculpt", "rig", "export", "speech"):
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
