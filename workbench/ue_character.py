"""Conform a new MetaHuman Character using an inspected, solved Unreal Identity."""


def conform(identity_path, character_name, *, metric_scale=True):
    import unreal

    from .ue_identity import asset

    identity = unreal.load_asset(identity_path)
    if not isinstance(identity, unreal.MetaHumanIdentity):
        raise ValueError(f"Expected a MetaHuman Identity at {identity_path}")
    face = identity.get_or_create_part_of_class(unreal.MetaHumanIdentityFace)
    if not face.is_conformal_rig_valid():
        raise ValueError("Complete the neutral Identity solve first")

    folder = identity_path.rsplit("/", 1)[0]
    path = f"{folder}/{character_name}"
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        raise ValueError(f"Character already exists: {path}")
    character = asset(
        character_name,
        folder,
        unreal.MetaHumanCharacter,
        unreal.MetaHumanCharacterFactoryNew,
    )
    subsystem = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)
    if not character or not subsystem.try_add_object_to_edit(character):
        raise RuntimeError(f"Unable to initialize the Character editor for {path}")
    try:
        options = unreal.ImportFromIdentityParams()
        options.use_eye_meshes = True
        options.use_teeth_mesh = True
        options.use_metric_scale = metric_scale
        result = subsystem.import_from_identity(character, identity, options)
        if result != unreal.ImportErrorCode.SUCCESS:
            raise RuntimeError(f"Import from Identity failed: {result}")
    finally:
        subsystem.remove_object_to_edit(character)
    if not unreal.EditorAssetLibrary.save_loaded_asset(
        character, only_if_is_dirty=False
    ):
        raise RuntimeError(f"Unable to save {path}")
    unreal.log(
        f"Saved {path} conformed from {identity_path}, eyes and teeth enabled, metric scale {metric_scale}"
    )
    return character


def export_head(character, output):
    """Write the full rig as standalone head DNA before assembly."""
    from pathlib import Path
    import unreal

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    params = unreal.MetaHumanDNAExportParams()
    params.external_path = str(output)
    params.project_path = ""
    params.dna_head = True
    params.dna_body = False
    unreal.MetaHumanCharacterExportBlueprintLibrary.export_dna(character, params)
    dna = output / (character.get_name() + "_Head.dna")
    if not dna.is_file() or dna.stat().st_size == 0:
        raise RuntimeError(f"Missing exported head DNA at {dna}")
    return dna


def face_texture_sources(character, size=4096):
    import unreal

    subsystem = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)
    settings = character.get_editor_property("skin_settings").copy()
    resolutions = settings.desired_texture_sources_resolutions
    for name in ("face_albedo", "face_normal", "face_cavity", "face_animated_maps"):
        resolutions.set_editor_property(
            name, unreal.RequestTextureResolution.cast(size)
        )
    settings.desired_texture_sources_resolutions = resolutions
    subsystem.commit_skin_settings(character, settings)
    request = unreal.MetaHumanCharacterTextureRequestParams()
    request.blocking = False
    request.report_progress = True
    subsystem.request_texture_sources(character, request)


def export_dcc(character, output):
    from pathlib import Path
    import unreal

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    params = unreal.MetaHumanDCCExportParams()
    params.external_path = str(output)
    params.bake_make_up = True
    params.compress_in_zip_file = False
    unreal.MetaHumanCharacterExportBlueprintLibrary.export_dcc(character, params)


def inspect_saved_character(asset_path, output):
    """Read serialized source dimensions without creating or exporting transient GPU textures."""
    import json
    from pathlib import Path
    import unreal

    character = unreal.load_asset(asset_path)
    info = character.get_editor_property("synthesized_face_textures_info")
    result = {
        key.name: {
            "width": v.get_editor_property("size_x"),
            "height": v.get_editor_property("size_y"),
        }
        for key, v in info.items()
    }
    Path(output).write_text(
        json.dumps({"asset": asset_path, "downloaded_face_sources": result}, indent=2)
    )


if __name__ == "__main__":
    import os

    inspect_saved_character(
        os.environ["WORKBENCH_CHARACTER_ASSET"], os.environ["WORKBENCH_SOURCE_RECEIPT"]
    )
