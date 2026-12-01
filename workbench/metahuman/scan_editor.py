"""UE 5.8 mesh Identity tracking and solving in a private project.

A previously promoted camera provides the engine's initialized marker definitions.
The capture, camera, pixels, tracking measurements and solve all belong to the new scan.
"""

import json
import os
import sys
import traceback
from pathlib import Path

import unreal


def contours(frame, path):
    task = unreal.AssetExportTask()
    task.object = frame.get_editor_property("contour_data")
    task.exporter = unreal.ObjectExporterT3D()
    task.filename = str(path)
    task.automated = True
    task.prompt = False
    task.replace_identical = True
    if not unreal.Exporter.run_asset_export_task(task):
        raise RuntimeError("Unable to export UE tracking contours")
    return path.read_text(encoding="utf-8-sig")


def execute(root, stage):
    from workbench.metahuman import ue_bridge

    config = json.loads((root / "pass.json").read_text())
    capture = json.loads((root / "input/export.json").read_text())
    folder, subject = config["ue_folder"], config["subject"]
    name = folder + "/MHI_" + subject + "_Tracked"
    if stage == "track":
        # Swapping the pose's capture clears all promoted frames in UE 5.8.
        # Update the private project's seed capture before loading the marker Identity.
        if (
            Path(unreal.Paths.project_dir()).resolve()
            != (root / "ue-project").resolve()
        ):
            raise ValueError("Marker tracking requires an isolated working project")
        scan = ue_bridge.import_mesh(root / "input/Scan.fbx", folder)
        marker_capture = unreal.load_asset(config["marker_capture"])
        marker_capture.set_editor_property("target_mesh", scan)
        unreal.EditorAssetLibrary.save_loaded_asset(marker_capture, False)
        if not unreal.EditorAssetLibrary.does_asset_exist(name):
            if not unreal.EditorAssetLibrary.duplicate_asset(
                config["marker_identity"], name
            ):
                raise RuntimeError(
                    "Unable to initialize the new Identity's marker definitions"
                )
    identity = unreal.load_asset(name)
    face = identity.get_or_create_part_of_class(unreal.MetaHumanIdentityFace)
    pose = face.find_pose_by_type(unreal.IdentityPoseType.NEUTRAL)
    (frame,) = pose.get_editor_property("promoted_frames")
    if stage == "track":
        if pose.get_capture_data().get_editor_property("target_mesh") != scan:
            raise RuntimeError("The promoted camera is bound to a different scan")
        pose.fit_eyes = True
        frame.set_navigation_locked(False)
        z = capture["center_z_cm"]
        for field, value in dict(
            look_at_location=unreal.Vector(0, 0, z),
            view_location=unreal.Vector(capture["camera_x_cm"], 0, z),
            view_rotation=unreal.Rotator(pitch=0, yaw=180, roll=0),
            camera_view_fov=capture["fov"],
        ).items():
            frame.set_editor_property(field, value)
        frame.is_front_view = True
        frame.set_navigation_locked(True)
        pose.load_default_tracker()
        initial = contours(frame, root / "markers-before.t3d")
        size, pixels = (
            unreal.PromotedFrameUtils.get_promoted_frame_as_pixel_array_from_disk(
                str(root / "input/tracking-front.png")
            )
        )
        if (size.x, size.y) != (2048, 2048):
            raise ValueError("Incorrect tracker resolution")
        identity.set_blocking_processing(True)
        identity.start_frame_tracking_pipeline(
            pixels, size.x, size.y, "", pose, frame, False
        )
        tracked = contours(frame, root / "markers-tracked.t3d")
        import re

        measured = r"DensePoints=\((?:\(X=[^()]+\),?)+\)"
        if not re.findall(measured, tracked) or re.findall(
            measured, tracked
        ) == re.findall(measured, initial):
            raise RuntimeError(
                "The new tracker returned no changed contour coordinates"
            )
        unreal.EditorAssetLibrary.save_loaded_asset(identity, False)
        return {
            "identity": name,
            "capture": pose.get_capture_data().get_path_name(),
            "source_sha256": capture["sha256"],
        }
    if stage == "solve":
        identity.set_blocking_processing(True)
        if (
            not unreal.MetaHumanIdentity.handle_error(face.conform(), True)
            or not face.is_conformal_rig_valid()
        ):
            raise RuntimeError("New mesh identity solve failed")
        unreal.EditorAssetLibrary.save_loaded_asset(identity, False)
        ue_bridge.export_solved_template(name, root / "solved-template.fbx")
        character = ue_bridge.conform(name, config.get("conform_name", "MHC_" + subject))
        return {
            "identity": name,
            "character": character.get_path_name(),
            "fit_eyes": pose.fit_eyes,
        }
    raise ValueError(stage)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    root = Path(os.environ["WORKBENCH_SCAN_ROOT"])
    stage = os.environ["WORKBENCH_STAGE"]
    try:
        result = execute(root, stage)
    except Exception:
        result = {"error": traceback.format_exc()}
        unreal.log_error(result["error"])
    (root / (stage + "-ue.json")).write_text(json.dumps(result, indent=2))
