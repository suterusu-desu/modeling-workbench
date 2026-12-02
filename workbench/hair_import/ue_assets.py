"""Export the textures actually referenced by native UE card descriptors."""

import json
from pathlib import Path


def export_texture(texture, path):
    import unreal

    task = unreal.AssetExportTask()
    task.object = texture
    task.filename = str(path)
    task.automated = True
    task.replace_identical = True
    task.prompt = False
    task.exporter = unreal.TextureExporterPNG()
    if not unreal.Exporter.run_asset_export_task(task) or not path.is_file():
        raise ValueError(f"Texture export failed for {texture.get_path_name()}")


def wardrobe(config):
    import unreal

    from workbench.strand_ue import library_path

    dest = Path(config["output"])
    dest.mkdir(exist_ok=True, parents=True)
    registry = unreal.AssetRegistryHelpers.get_asset_registry()
    registry.scan_paths_synchronous(
        [
            "/MetaHumanCharacter/Optional/Grooms/GroomAssets/Hair",
            "/MetaHumanCharacter/Optional/Grooms/Bindings/Hair",
            "/MetaHumanCharacter/Optional/Grooms/Thumbnails/Hair",
        ]
    )
    items = []
    for name in config["styles"]:
        folder = library_path(name).rsplit("/", 1)[0]
        assets = sorted(
            str(a.package_name)
            for a in registry.get_assets_by_path(folder, recursive=False)
            if str(a.asset_class_path.asset_name) == "GroomAsset"
        )
        item_path = "/MetaHumanCharacter/Optional/Grooms/Bindings/Hair/WI_" + name
        options = unreal.AssetRegistryDependencyOptions(
            include_soft_package_references=True, include_hard_package_references=True
        )
        choices = [
            str(dep)
            for dep in (registry.get_dependencies(item_path, options) or ())
            if "/Thumbnails/Hair/" in str(dep)
        ]
        thumb_path = (
            choices[0]
            if len(choices) == 1
            else "/MetaHumanCharacter/Optional/Grooms/Thumbnails/Hair/"
            + name
            + "_Thumb"
        )
        item = unreal.load_asset(item_path)
        native_thumbnail = item.get_editor_property("thumbnail_image") if item else None
        thumbnail = (
            native_thumbnail
            if isinstance(native_thumbnail, unreal.Texture2D)
            else unreal.load_asset(thumb_path)
        )
        rec = {
            "name": name,
            "grooms": assets,
            "wardrobe_item": item_path,
            "thumbnail": None,
        }
        if thumbnail:
            filename = dest / (name + ".png")
            if not filename.is_file():
                export_texture(thumbnail, filename)
            rec["thumbnail"] = filename.name
            rec["thumbnail_asset"] = thumbnail.get_path_name()
        items.append(rec)
    (dest / "styles.json").write_text(json.dumps(items, indent=2))


def export(config):
    import unreal

    from workbench.strand_ue import library_path

    dest = Path(config["output"])
    for name in config["candidates"]:
        groom = unreal.load_asset(library_path(name))
        directory = dest / name
        directory.mkdir(parents=True, exist_ok=True)
        records = []
        for descriptor in groom.get_editor_property("hair_groups_cards"):
            mesh = descriptor.get_editor_property("imported_mesh")
            if not mesh:
                continue
            pack = descriptor.get_editor_property("textures")
            slots = []
            for texture in pack.get_editor_property("textures"):
                if not texture:
                    slots.append(None)
                    continue
                path = directory / (texture.get_name() + ".png")
                if not path.exists():
                    export_texture(texture, path)
                slots.append(
                    {
                        "asset": texture.get_path_name(),
                        "file": path.name,
                        "srgb": texture.get_editor_property("srgb"),
                    }
                )
            records.append(
                {
                    "mesh": mesh.get_path_name(),
                    "group": descriptor.get_editor_property("group_index"),
                    "lod": descriptor.get_editor_property("lod_index"),
                    "layout": int(pack.get_editor_property("layout").value),
                    "textures": slots,
                }
            )
        if not records:
            raise ValueError(f"No native card descriptors on {name}")
        (directory / "card-assets.json").write_text(
            json.dumps(records, indent=2), encoding="utf-8"
        )
