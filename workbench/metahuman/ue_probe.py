"""Read back a local FBX import in an isolated Unreal Editor commandlet project."""

import json
import os
from pathlib import Path


def inspect(output):
    import unreal

    output = Path(output)
    exports = json.loads((output / "export.json").read_text())
    result = {"engine": unreal.SystemLibrary.get_engine_version(), "candidates": {}}
    for key, record in exports["candidates"].items():
        task = unreal.AssetImportTask()
        task.filename = record["path"]
        task.destination_path = "/Game/ConformProbe/" + key.replace("-", "_")
        task.automated = True
        task.save = False
        options = unreal.FbxImportUI()
        options.automated_import_should_detect_type = False
        options.mesh_type_to_import = unreal.FBXImportType.FBXIT_STATIC_MESH
        options.static_mesh_import_data.combine_meshes = True
        options.static_mesh_import_data.auto_generate_collision = False
        task.options = options
        unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
        assets = [a for a in task.get_objects() if isinstance(a, unreal.StaticMesh)]
        if not assets:
            raise ValueError(f"UE imported no StaticMesh for {key}")
        meshes = []
        for asset in assets:
            bounds = asset.get_bounding_box()

            def xyz(v):
                return [v.x, v.y, v.z]

            meshes.append(
                {
                    "name": asset.get_name(),
                    "bounds_cm": [xyz(bounds.min), xyz(bounds.max)],
                    "material_slots": [
                        str(s.material_slot_name) for s in asset.static_materials
                    ],
                }
            )
        result["candidates"][key] = meshes
    (output / "unreal-import.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    inspect(os.environ["WORKBENCH_CONFORM_INPUT"])
