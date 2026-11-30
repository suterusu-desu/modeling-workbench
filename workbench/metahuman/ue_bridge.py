"""Persist a neutral mesh capture and MetaHuman Identity in the running UE editor."""

from pathlib import Path


def asset(name, folder, kind, factory):
    import unreal

    path = folder + "/" + name
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        existing = unreal.load_asset(path)
        if not isinstance(existing, kind):
            raise ValueError(f"Unexpected asset class at {path}")
        return existing
    return unreal.AssetToolsHelpers.get_asset_tools().create_asset(
        name, folder, kind, factory()
    )


def import_mesh(fbx, folder):
    import unreal

    fbx = Path(fbx).resolve(strict=True)
    mesh_path = folder + "/Source/" + fbx.stem
    if unreal.EditorAssetLibrary.does_asset_exist(mesh_path):
        mesh = unreal.load_asset(mesh_path)
    else:
        task = unreal.AssetImportTask()
        task.filename = str(fbx)
        task.destination_path = folder + "/Source"
        task.automated = True
        task.save = True
        options = unreal.FbxImportUI()
        options.automated_import_should_detect_type = False
        options.mesh_type_to_import = unreal.FBXImportType.FBXIT_STATIC_MESH
        options.static_mesh_import_data.combine_meshes = True
        options.static_mesh_import_data.auto_generate_collision = False
        task.options = options
        unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
        (mesh,) = [a for a in task.get_objects() if isinstance(a, unreal.StaticMesh)]
    return mesh


def prepare(fbx, subject, folder="/Game/MetaHumanPilot"):
    import unreal

    mesh = import_mesh(fbx, folder)
    capture = asset(
        "Capture_" + subject,
        folder,
        unreal.MeshCaptureData,
        unreal.MeshCaptureDataFactory,
    )
    capture.set_editor_property("target_mesh", mesh)
    unreal.EditorAssetLibrary.save_loaded_asset(capture, only_if_is_dirty=False)
    identity = asset(
        "MHI_" + subject,
        folder,
        unreal.MetaHumanIdentity,
        unreal.MetaHumanIdentityFactoryNew,
    )
    face = identity.get_or_create_part_of_class(unreal.MetaHumanIdentityFace)
    pose = face.find_pose_by_type(unreal.IdentityPoseType.NEUTRAL)
    if not pose:
        pose = unreal.new_object(type=unreal.MetaHumanIdentityPose, outer=face)
        face.add_pose_of_type(unreal.IdentityPoseType.NEUTRAL, pose)
    pose.set_capture_data(capture)
    pose.fit_eyes = True
    unreal.EditorAssetLibrary.save_loaded_asset(identity, only_if_is_dirty=False)
    unreal.get_editor_subsystem(unreal.AssetEditorSubsystem).open_editor_for_assets(
        [identity]
    )
    return identity


def front_camera(identity_path, crown_cm, chin_cm, *, fov=20.0):
    """Frame a registered, X-forward head using its landmark ruler in Unreal centimeters."""
    import math

    import unreal

    identity = unreal.load_asset(identity_path)
    face = identity.get_or_create_part_of_class(unreal.MetaHumanIdentityFace)
    pose = face.find_pose_by_type(unreal.IdentityPoseType.NEUTRAL)
    (frame,) = pose.get_editor_property("promoted_frames")
    height = crown_cm - chin_cm
    if height <= 0:
        raise ValueError("Crown must be above the chin")
    center = unreal.Vector(0, 0, (crown_cm + chin_cm) / 2)
    bounds = (
        pose.get_capture_data().get_editor_property("target_mesh").get_bounding_box()
    )
    distance = bounds.max.x + height * 0.7 / math.tan(math.radians(fov / 2))
    frame.set_navigation_locked(False)
    for key, value in (
        ("look_at_location", center),
        ("camera_view_fov", fov),
        ("view_rotation", unreal.Rotator(pitch=0, yaw=180, roll=0)),
        ("view_location", unreal.Vector(distance, 0, center.z)),
        ("view_mode", unreal.ViewModeIndex.VMI_UNLIT),
    ):
        frame.set_editor_property(key, value)
    frame.is_front_view = True
    frame.set_navigation_locked(True)
    unreal.EditorAssetLibrary.save_loaded_asset(identity, only_if_is_dirty=False)


def export_solved_template(identity_path, output):
    """Export the neutral template in capture space for independent geometric inspection."""
    import unreal

    identity = unreal.load_asset(identity_path)
    face = identity.get_or_create_part_of_class(unreal.MetaHumanIdentityFace)
    if not face.is_conformal_rig_valid():
        raise ValueError(f"Missing solved template on {identity_path}")
    name = identity.get_name() + "_Template"
    package = identity_path.rsplit("/", 1)[0] + "/" + name
    face.export_template_mesh(package, name)
    mesh = unreal.find_object(None, package + "." + name)
    if not mesh:
        raise RuntimeError(f"UE did not create the solved template {package}")
    unreal.EditorAssetLibrary.save_loaded_asset(identity, only_if_is_dirty=False)
    task = unreal.AssetExportTask()
    task.object = mesh
    task.filename = str(Path(output).resolve())
    task.automated = True
    task.prompt = False
    task.replace_identical = True
    task.options = unreal.FbxExportOption()
    task.options.level_of_detail = False
    task.options.collision = False
    if not unreal.Exporter.run_asset_export_task(task):
        raise RuntimeError(f"Template export failed: {task.errors}")
    unreal.log(
        f"Saved solved template {task.filename}, capture bounds {mesh.get_bounding_box()}"
    )


def conform(identity_path, character_name, *, metric_scale=True):
    import unreal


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


def face_texture_sources(character, size=4096, *, blocking=False):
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
    request.blocking = blocking
    request.report_progress = True
    subsystem.request_texture_sources(character, request)


def export_dcc(character, output, *, bake_makeup=True):
    from pathlib import Path

    import unreal

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    params = unreal.MetaHumanDCCExportParams()
    params.external_path = str(output)
    params.bake_make_up = bake_makeup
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
