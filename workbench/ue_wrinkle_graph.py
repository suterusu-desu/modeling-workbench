"""Export Epic's installed mask functions to inspect their authored channel connections."""

import os
from pathlib import Path


def export(output):
    import unreal

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    folder = "/MetaHumanCharacter/Lookdev_UHM/Skin/Material_Functions/Skin_Animated/"
    import json

    array = unreal.load_asset(
        "/MetaHumanCharacter/Lookdev_UHM/Skin/Textures/Skin_Animated/T_head_wm_msk_Array"
    )
    names = [tex.get_name() for tex in array.get_editor_property("source_textures")]
    (output / "mask-array.json").write_text(json.dumps(names, indent=2))
    for name in (
        "MF_HeadMask_01A",
        "MF_HeadMask_02A",
        "MF_HeadMask_03A",
        "MF_HeadMask_TexArraySample",
        "MF_AnimatedMaps",
    ):
        obj = unreal.load_asset(folder + name)
        task = unreal.AssetExportTask()
        task.object = obj
        task.filename = str(output / (name + ".t3d"))
        task.exporter = unreal.ObjectExporterT3D()
        task.prompt = False
        task.automated = True
        task.replace_identical = True
        if not unreal.Exporter.run_asset_export_task(task):
            raise RuntimeError(str(task.errors))


if __name__ == "__main__":
    export(os.environ["WORKBENCH_MATERIAL_GRAPH"])
