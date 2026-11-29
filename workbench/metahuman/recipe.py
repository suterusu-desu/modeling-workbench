"""UE and standalone runtime boundaries for a measured realistic-human case."""

import json
import os
import subprocess
from pathlib import Path
from urllib.parse import quote

from ..trials import run_native
from ..workspace import local
from .direct_transfer import digest


def check_replay(receipt):
    if (
        receipt["runtime"],
        receipt["frames"],
        receipt["blender_loaded"],
        receipt["families"],
    ) != ("13.5.2", 375, False, ["joints", "PSD", "blendshapes", "animated_maps"]):
        raise ValueError(
            "Expected 375 standalone OpenRigLogic 13.5.2 frames in all four families"
        )


def reopen_floor(root, case):
    receipt = json.loads((root / "direct-parity.json").read_text())
    replay = json.loads((root / "native-replay.json").read_text())
    check_replay(replay)
    if (
        (root / "groom-gate.json").exists()
        or replay["dna_sha256"] != digest(local(root, case["dna_name"]))
        or receipt["dna_sha256"] != replay["dna_sha256"]
    ):
        raise ValueError("Expected a reviewed direct DNA floor")
    if receipt["animated_outputs_wired"] != 82 or set(receipt["maps_sha256"]) != {
        "albedo",
        "roughness",
        "normal",
    }:
        raise ValueError("Incomplete direct PBR or animated material coverage")
    for channel, checksum in receipt["maps_sha256"].items():
        if digest(root / "lookdev" / (channel + ".png")) != checksum:
            raise ValueError(f"Direct floor {channel} differs from review")
    for stem in ("cage", "direct", "split", "diff-4x"):
        (root / "autopsy" / (stem + ".png")).resolve(strict=True)
    pages = [
        root.parent / (root.name + "-review.html"),
        local(root.parent, case["review_filename"]),
    ]
    for page in pages:
        if page.is_file() and quote(root.name) + "/autopsy/split.png" in page.read_text(
            encoding="utf8"
        ):
            return {
                "review": str(page),
                "dna_sha256": replay["dna_sha256"],
                "stage": "reopened",
            }
    raise ValueError("Missing the review for this floor")


def editor_action(project, root, settings, action):
    identity = settings["identity"]
    base = settings["character"]
    if base.rpartition("/")[0] != identity.rpartition("/")[0]:
        raise ValueError("Conform creates the Character beside the solved Identity")
    source, target = (
        (base + "_Rig", base + "_HoodSeal")
        if action in ("inspect", "sculpt")
        else (base, base + "_Rig")
    )
    uproject = local(project, settings["project"]).resolve(strict=True)
    engine = Path(settings["engine"]) / "Engine"
    version = json.loads(
        (engine / "Build/Build.version").read_text(encoding="utf-8-sig")
    )
    if (version["MajorVersion"], version["MinorVersion"]) != (5, 8):
        raise ValueError("Use the UE 5.8 MetaHuman Character tools")
    receipt = root / (action + "-ue.json")
    key = {
        "project": str(uproject),
        "identity": identity,
        "identity_sha256": digest(
            uproject.parent / "Content" / (identity.removeprefix("/Game/") + ".uasset")
        ),
        "source": source,
        "target": target,
    }
    if action == "sculpt":
        key["fit_sha256"] = digest(root / "lid-sculpt.json")
    if receipt.is_file():
        prior = json.loads(receipt.read_text())
        if "error" not in prior:
            if prior.get("recipe_inputs") != key:
                raise ValueError(
                    f"Existing UE receipt has different provenance: {receipt}"
                )
            for filename in (
                [prior["dna"]] if action == "rig" else prior.get("packages", [])
            ):
                Path(filename).resolve(strict=True)
            return prior
        receipt.unlink()
    env = dict(
        os.environ,
        WORKBENCH_SHOWCASE=str(root),
        WORKBENCH_MHI=identity,
        WORKBENCH_MHC=source,
        WORKBENCH_MHC_TARGET=target,
        WORKBENCH_STAGE=action,
        WORKBENCH_REQUEST_4K="1",
    )
    script = Path(__file__).with_name("editor.py")
    subprocess.run(
        [
            str(engine / "Binaries/Win64/UnrealEditor.exe"),
            str(uproject),
            f"-ExecutePythonScript={script}",
        ],
        env=env,
        check=True,
        timeout=1800,
    )
    result = json.loads(receipt.read_text())
    if "error" in result:
        raise RuntimeError(result["error"])
    result["recipe_inputs"] = key
    receipt.write_text(json.dumps(result, indent=2))
    return result


def seed(project, case, operate):
    """Build the baseline directly from a solved Identity and its registered character inputs."""
    from .identity_review import limbus_circle, rgb
    from .lookdev import textures

    project = Path(project).resolve()
    root = local(project, case["output"])
    folder = root.with_name(root.name + "-seed")
    if root.parent != local(project, case["pilot"]):
        raise ValueError(
            "Use a private case directly under its camera-calibrated pilot"
        )
    # Validate the character's offline authoring bundle before requesting a UE rig.
    authoring = local(project, case["showcase"])
    for rel in (
        "calibration.json",
        "anatomy.json",
        "speech.json",
        "lookdev/receiver.npy",
        "input/export.json",
        "lookdev/registration.json",
        "lookdev/source-registration.json",
        "lookdev/ue-graphs/mask-array.json",
        "lookdev/eyeLeft.png",
        "lookdev/eyeRight.png",
        "poses/neutral.npz",
    ):
        (authoring / rel).resolve(strict=True)
    from .media import dialogue

    dialogue(authoring).resolve(strict=True)
    (root.parent / "poses/neutral.npz").resolve(strict=True)
    local(project, case["region_archive"]).resolve(strict=True)
    Path(case["bindings"]).resolve(strict=True)
    Path(case["native_python"]).resolve(strict=True)
    if local(project, case["appearance"]) != root / "appearance":
        raise ValueError("Use private materials inside the new character output")
    folder.mkdir(parents=True, exist_ok=True)
    settings = case["ue"]
    for action in ("conform", "rig", "export"):
        evidence = editor_action(project, folder, settings, action)
    package = Path(evidence["packages"][0]).resolve(strict=True)
    if not package.is_relative_to(folder / "ue-dcc-export"):
        raise ValueError("DCC export escaped the seed directory")
    resolve = textures(package.parent)
    for i in (1, 2, 3):
        for channel in (f"head_wm{i}_normal", f"head_cm{i}_color"):
            resolve(channel).resolve(strict=True)
    appearance = folder / "appearance"
    appearance.mkdir(exist_ok=True)
    seed_case = dict(
        case,
        output=str(folder.relative_to(project)),
        source_dna=str(package.relative_to(project)),
        appearance=str(appearance.relative_to(project)),
    )
    seed_case.pop("feature_fit")
    operate(project, seed_case, "seed-direct")
    name = case["dna_name"]
    dna = folder / name
    run_native(
        None,
        "from pathlib import Path;from workbench.metahuman.performance import sequence;"
        "b,d,r=sys.argv[-3:];sequence(b,d,Path(r),lambda *_:None,lambda *_:None,native=True)",
        [case["bindings"], dna, folder],
        timeout=420,
    )
    subprocess.run(
        [
            case["native_python"],
            "-m",
            "workbench.metahuman.replay",
            case["bindings"],
            str(dna),
            str(folder),
        ],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
        timeout=120,
    )
    receipt = json.loads((folder / "native-replay.json").read_text())
    check_replay(receipt)
    lock = {
        "approved_dna_sha256": digest(dna),
        "appearance_baseline": str(
            (folder / "native-replay.json").relative_to(project)
        ),
    }
    operate(project, dict(seed_case, **lock), "proof")
    circles = {}
    for arm, layer in (("cage", "source"), ("current", "B")):
        circles[arm] = {
            cam: limbus_circle(
                rgb(folder / "portraits" / layer / "neutral" / (cam + ".png")), circle
            )
            for cam, circle in case["identity_measurements"]["iris"][arm].items()
        }
    (folder / "identity-measures.json").write_text(
        json.dumps({"image_limbus_circles": circles}, indent=2)
    )
    return dict(
        case,
        **lock,
        source_dna=str(dna.relative_to(project)),
        direct_baseline=seed_case["output"],
        portrait_baseline=seed_case["output"],
    )
