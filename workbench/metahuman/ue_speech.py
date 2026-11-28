"""Read raw expression curves from Epic's offline audio performance solver."""

import json
import sys
from pathlib import Path

import unreal

from .media import dialogue


def solve(root, folder):
    examples = (
        Path(unreal.Paths.engine_plugins_dir())
        / "MetaHuman/MetaHumanAnimator/Content/Python"
    )
    sys.path.insert(0, str(examples.resolve()))
    from process_audio_performance import create_performance_asset
    from process_performance import process_shot

    wave = folder + "/" + dialogue(root).stem
    if not unreal.EditorAssetLibrary.does_asset_exist(wave):
        task = unreal.AssetImportTask()
        task.filename = str(dialogue(root))
        task.destination_path = folder
        task.automated = True
        task.save = True
        unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    name = dialogue(root).stem + "_Performance"
    perf = (
        unreal.load_asset(folder + "/" + name)
        if unreal.EditorAssetLibrary.does_asset_exist(folder + "/" + name)
        else create_performance_asset(
            wave,
            folder,
            asset_name=name,
            mood="Neutral",
            process_mask="FullFace",
            head_movement_mode="Disabled",
        )
    )
    if not any(dict(f.animation_data) for f in perf.get_animation_data()):
        process_shot(perf)
    frames = [dict(v.animation_data) for v in perf.get_animation_data()]
    if not any(frames):
        raise RuntimeError("Offline speech solve returned empty curves")
    unreal.EditorAssetLibrary.save_loaded_asset(perf, False)
    # UMetaHumanPerformance::GetFrameRate returns 30/1 for audio-only input.
    (root / "speech.json").write_text(json.dumps({"fps": 30, "frames": frames}))
    return {
        "frames": len(frames),
        "asset": perf.get_path_name(),
        "controls": len(set().union(*frames)),
    }
