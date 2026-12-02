"""Run the editor-only native groom extraction/bake in an isolated Unreal project."""

import json
import os
from pathlib import Path


def library_path(name, family="Hair"):
    return f"/MetaHumanCharacter/Optional/Grooms/GroomAssets/{family}/{name}/{name}"


def run(config):
    import unreal

    out = Path(config["output"])
    out.mkdir(parents=True, exist_ok=True)
    result = {}
    for name in config["candidates"]:
        path = library_path(name, config.get("family", "Hair"))
        obj = unreal.load_asset(path)
        if not isinstance(obj, unreal.GroomAsset):
            raise TypeError(f"Missing native groom at {path}")
        error = unreal.StrandLabLibrary.dump_groom(obj, str(out / name))
        if error:
            raise RuntimeError(error)
        info = []
        for group in obj.get_editor_property("hair_groups_info"):
            info.append(
                {
                    k: str(group.get_editor_property(k))
                    for k in ("group_name", "num_curves", "num_guides")
                }
            )
        result[name] = {"asset": path, "groups": info}
        (out / "library.json").write_text(json.dumps(result, indent=2))
        unreal.log(f"Extracted {name}")
    return result


def bind(config):
    import unreal

    out = Path(config["output"])
    out.mkdir(parents=True, exist_ok=True)
    name = config.get("target_name", "SignedHead")
    folder = "/Game/WorkbenchStrands"
    target = (
        unreal.load_asset(f"{folder}/{name}")
        if unreal.EditorAssetLibrary.does_asset_exist(f"{folder}/{name}")
        else None
    )
    if target is None:
        target = unreal.AssetToolsHelpers.get_asset_tools().duplicate_asset(
            name, folder, unreal.load_asset(config["archetype"])
        )
        if target is not None:
            error = unreal.StrandLabLibrary.set_target_positions(
                target, config["positions"]
            )
            if error:
                raise RuntimeError(error)
    if not isinstance(target, unreal.SkeletalMesh):
        raise TypeError("Could not create the private target skeletal mesh")
    unreal.EditorAssetLibrary.save_loaded_asset(target, only_if_is_dirty=False)
    error = unreal.StrandLabLibrary.dump_target(
        target, str(out / "target-vertices.bin")
    )
    if error:
        raise RuntimeError(error)
    if (out / "target-vertices.bin").read_bytes()[4:] != Path(
        config["positions"]
    ).read_bytes():
        raise ValueError(
            "Native readback differs from signed LOD0. Choose a fresh target name for a different identity."
        )
    record = {
        "target": target.get_path_name(),
        "dna": config["dna"],
        "bounds": str(target.get_bounds()) if hasattr(target, "get_bounds") else None,
        "bindings": {},
    }
    (out / "bindings.json").write_text(json.dumps(record, indent=2))
    for name in config["candidates"]:
        preset = unreal.load_asset(
            f"/MetaHumanCharacter/Optional/Grooms/Bindings/{config.get('family', 'Hair')}/{name}_Binding"
        )
        if not preset:
            raise RuntimeError(f"Missing native pregroom binding for {name}")
        dest = f"{folder}/{name}_To{config.get('target_name', 'Signed')}"
        error = unreal.StrandLabLibrary.bind_and_bake(
            preset, target, dest, str(out / name), config.get("export_cards", False)
        )
        if error:
            raise RuntimeError(f"{name}: {error}")
        # Discover the actual generated package name rather than assume its suffix.
        assets = unreal.EditorAssetLibrary.list_assets(folder)
        matches = [
            p
            for p in assets
            if p.split(".")[0] == dest and isinstance(unreal.load_asset(p), unreal.GroomBindingAsset)
        ]
        if not matches:
            raise RuntimeError(f"Native binding was not registered: {assets}")
        final = unreal.load_asset(matches[-1])
        unreal.EditorAssetLibrary.save_loaded_asset(final, only_if_is_dirty=False)
        record["bindings"][name] = {
            "preset": preset.get_path_name(),
            "asset": final.get_path_name(),
            "source": final.get_editor_property("source_skeletal_mesh").get_path_name(),
            "target": final.get_editor_property("target_skeletal_mesh").get_path_name(),
            "matching_section": final.get_editor_property("matching_section"),
            "interpolation_points": final.get_editor_property(
                "num_interpolation_points"
            ),
        }
        (out / "bindings.json").write_text(json.dumps(record, indent=2))
        unreal.log(f"Extracted baked {name}")


if __name__ == "__main__":
    config = json.loads(
        Path(os.environ["WORKBENCH_STRAND_UE_JOB"]).read_text(encoding="utf-8")
    )
    if config.get("wardrobe_survey"):
        from workbench.hair_import.ue_assets import wardrobe
        wardrobe(config)
    elif config.get("card_textures"):
        from workbench.hair_import.ue_assets import export
        export(config)
    elif "bonus_facial" in config:
        import struct
        import tempfile

        import unreal

        out = Path(config["output"])
        out.mkdir(parents=True, exist_ok=True)
        coverage = {}
        for family, names in config["bonus_facial"].items():
            for name in names:
                path = f"/MetaHumanCharacter/Optional/Grooms/GroomAssets/{family}/{name}/{name}"
                groom = unreal.load_asset(path)
                if not isinstance(groom, unreal.GroomAsset):
                    # A package folder and its asset basename can differ across library releases.
                    folder = path.rsplit("/", 1)[0]
                    registry = unreal.AssetRegistryHelpers.get_asset_registry()
                    registry.scan_paths_synchronous([folder], force_rescan=True)

                    groom_assets = [
                        item
                        for item in unreal.get_editor_subsystem(
                            unreal.EditorAssetSubsystem
                        ).list_assets(folder, recursive=False)
                        if str(
                            unreal.EditorAssetLibrary.find_asset_data(
                                item
                            ).asset_class_path.asset_name
                        )
                        == "GroomAsset"
                        and "_baked" not in item
                    ]
                    if len(groom_assets) == 1:
                        path = groom_assets[0]
                        groom = unreal.load_asset(path)
                if not isinstance(groom, unreal.GroomAsset):
                    coverage[name] = {"asset": path, "status": "unavailable"}
                    continue
                with tempfile.TemporaryDirectory(dir=out) as tmp:
                    error = unreal.StrandLabLibrary.dump_groom(groom, tmp)
                    if error:
                        raise RuntimeError(error)
                    all_streams = {}
                    for stream in sorted(Path(tmp).glob("*.bin")):
                        with stream.open("rb") as data:
                            magic, count = struct.unpack("<II", data.read(8))
                            lengths = struct.unpack(f"<{count}H", data.read(2 * count))
                            points = struct.unpack("<I", data.read(4))[0]
                            if magic != 0x31525547 or sum(lengths) != points:
                                raise ValueError(f"Invalid native stream in {path}")
                            data.seek(12 * points, 1)
                            radii = struct.unpack("<I", data.read(4))[0]
                            if radii != points:
                                raise ValueError(f"Missing radii in {path}")
                            data.seek(4 * radii, 1)
                            uv = struct.unpack("<I", data.read(4))[0]
                            data.seek(8 * uv, 1)
                            clumps = struct.unpack("<I", data.read(4))[0]
                            data.seek(12 * clumps, 1)
                            if data.tell() != stream.stat().st_size:
                                raise ValueError(f"Damaged curve payload in {path}")
                        all_streams[stream.name] = {
                            "curves": count,
                            "points": points,
                            "radii": radii,
                            "rootUV": uv,
                        }
                    coverage[name] = {"asset": path, "streams": all_streams}
                (out / "bonus.json").write_text(json.dumps(coverage, indent=2))
                unreal.log(f"Extracted {name}")
    elif "inspect_meshes" in config:
        import unreal

        out = Path(config["output"])
        out.mkdir(parents=True, exist_ok=True)
        for path in config["inspect_meshes"]:
            asset = unreal.load_asset(path)
            print(path, asset)
            if asset:
                error = unreal.StrandLabLibrary.dump_target(
                    asset, str(out / (asset.get_name() + ".bin"))
                )
                if error:
                    raise RuntimeError(error)
    else:
        (bind if config.get("dna") else run)(config)
