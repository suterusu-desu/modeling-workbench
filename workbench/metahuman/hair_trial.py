"""A separate, replay-locked direct-cage facial hair trial."""

import json
import shutil
from pathlib import Path

from ..trials import run_native
from ..workspace import local
from .direct_transfer import digest, prepare


def record_maps(root, floor):
    pbr = json.loads((floor / "lookdev/pbr.json").read_text())
    pbr["maps"] = {
        channel: str(root / "lookdev" / (channel + ".png")) for channel in pbr["maps"]
    }
    (root / "lookdev/pbr.json").write_text(json.dumps(pbr, indent=2))


def stage(project, case):
    root = local(project, case["output"])
    floor = local(project, case["groom_floor"])
    case_map = case["facial_hair"]
    if (
        root.parent != floor.parent
        or root == floor
        or local(project, case["appearance"]) != root / "appearance"
    ):
        raise ValueError("Use a private sibling output for the facial-hair layer")
    if digest(floor / case["dna_name"]) != case["approved_dna_sha256"]:
        raise ValueError("Groom floor DNA has changed")
    from .recipe import check_replay

    approved = json.loads((floor / "direct-parity.json").read_text())
    check_replay(json.loads((floor / "native-replay.json").read_text()))
    if (
        approved["dna_sha256"] != case["approved_dna_sha256"]
        or approved["animated_outputs_wired"] != 82
    ):
        raise ValueError(
            "The signed direct floor has different DNA or wrinkle channels"
        )
    for channel, expected in approved["maps_sha256"].items():
        if digest(floor / "lookdev" / (channel + ".png")) != expected:
            raise ValueError(f"The approved {channel} map changed")
    if (floor / "groom-gate.json").exists() or (
        (root / "direct-parity.json").is_file()
        and not (root / "groom-gate.json").is_file()
    ):
        raise ValueError("Use an ungroomed floor and a private facial-hair output")
    if local(project, case["source_dna"]) != (floor / case["dna_name"]).resolve():
        raise ValueError("Facial hair must use the signed floor's DNA")
    prepare(root, floor, case)
    for path in (floor / "lookdev").glob("*.png"):
        shutil.copyfile(path, root / "lookdev" / path.name)
    for rel in ("rest.npz", "native-optics.json"):
        shutil.copyfile(floor / rel, root / rel)
    record_maps(root, floor)
    observed = local(project, case_map["observed_cage"])
    source = json.loads((observed.parent / "cage-source.json").read_text())
    guide = json.loads((root / "lookdev/source-registration.json").read_text())
    if digest(Path(guide["path"])) != source["sha256"]:
        raise ValueError("The measured hair support belongs to another cage")
    shutil.copyfile(observed, root / "observed-cage.npz")
    run_native(
        None,
        "from workbench.metahuman.cage_project import project_canonical;project_canonical(*sys.argv[-3:],mask_only=True)",
        [case["bindings"], root / case["dna_name"], root],
        threads=8,
        timeout=300,
    )
    return root


def verify_skin(root, floor, previous=None):
    """Read back the exported PNGs. A byte-identical boundary preserves every crossing edge gradient."""
    import cv2
    import numpy as np
    from PIL import Image

    support = np.asarray(Image.open(root / "appearance/hair-footprint.png")) > 0
    border = support & ~cv2.erode(support.astype("u1"), np.ones((3, 3), "u1")).astype(
        bool
    )
    result = {
        "outside_texels": int((~support).sum()),
        "boundary_texels": int(border.sum()),
        "channels": {},
    }
    if previous:
        signed = np.asarray(Image.open(previous / "appearance/hair-footprint.png")) > 0
        if signed.shape != support.shape or np.any(support & ~signed):
            raise ValueError(
                "The trial footprint exceeds the previous signed footprint"
            )
        previous_interior = cv2.erode(
            signed.astype("u1"), np.ones((3, 3), "u1")
        ).astype(bool)
        result["previous_footprint_texels"] = int(signed.sum())
    for name in ("albedo", "normal"):
        rel = Path("lookdev") / (name + ".png")
        original, trial = [
            np.asarray(Image.open(folder / rel)) for folder in (floor, root)
        ]
        if original.shape != trial.shape or original.shape[:2] != support.shape:
            raise ValueError("The floor and trial must use identical UV resolution")
        altered = np.any(original != trial, axis=2)
        row = {
            "changed_outside": int(altered[~support].sum()),
            "changed_boundary": int(altered[border].sum()),
            "changed_coverage": int(
                np.count_nonzero(original[..., 3] != trial[..., 3])
            ),
        }
        if previous:
            row["changed_outside_previous_interior"] = int(
                altered[~previous_interior].sum()
            )
        result["channels"][name] = row
        pigment = root / "appearance/pigment-footprint.png"
        if name == "albedo" and pigment.is_file():
            mask = np.asarray(Image.open(pigment)) > 0
            safe = cv2.erode(mask.astype("u1"), np.ones((3, 3), "u1")).astype(bool)
            row["changed_outside_pigment_interior"] = int(altered[~safe].sum())
        if any(row.values()):
            raise ValueError(f"Exported {name} changed protected skin or UV coverage")
    for rel in (
        "lookdev/roughness.png",
        "lookdev/visible-neutral.png",
        "lookdev/lid-donor-coverage.png",
        "appearance/eyeLeft.png",
        "appearance/eyeRight.png",
    ):
        if digest(root / rel) != digest(floor / rel):
            raise ValueError(f"The groom changed locked {rel}")
    (root / "appearance/skin-continuity.json").write_text(json.dumps(result, indent=2))
    return result


def macro_digest(root):
    """Tie a visual sign-off to the actual rendered PNGs, including all posed macros."""
    import hashlib

    proof = root / "portraits/B"
    images = sorted(proof.glob("*/*.png"))
    if not images:
        raise ValueError("Missing groom proof images")
    signature = hashlib.sha256()
    for path in images:
        signature.update(path.relative_to(proof).as_posix().encode() + b"\0")
        signature.update(bytes.fromhex(digest(path)))
    return signature.hexdigest()


def gate(root, floor, metrics, spec):
    """A failed view or mustache patch retains the signed floor, independently of replay."""
    import cv2
    import numpy as np

    files = {
        "cage": floor / "filter-probe/cage.png",
        "floor": floor / "portraits/B/neutral/beard-front.png",
        "trial": root / "portraits/B/neutral/beard-front.png",
    }
    contrasts = {}
    for region, (x0, y0, x1, y1) in spec["whisker_macro_regions"].items():
        values = {}
        for arm, path in files.items():
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise FileNotFoundError(path)
            crop = image[y0:y1, x0:x1].astype("f4")
            if crop.shape != (y1 - y0, x1 - x0) or not crop.size:
                raise ValueError("Whisker macro region falls outside its camera")
            values[arm] = float(np.std(crop - cv2.GaussianBlur(crop, (0, 0), 1.5)))
        contrasts[region] = values
    placement = json.loads((root / "appearance/groom.json").read_text())
    observations = []
    for view, row in metrics.items():
        if row["direct"]["L1"] > row["baseline"]["L1"] + row["cage_repeat"]["L1"]:
            observations.append(
                f"{view} exceeds the approved floor's foreground RGB error."
            )
        elif row["direct"]["SSIM"] < row["baseline"]["SSIM"] - (
            1 - row["cage_repeat"]["SSIM"]
        ):
            observations.append(
                f"{view} falls below the floor's structural similarity."
            )
    mustache = contrasts["mustache"]
    if mustache["trial"] < mustache["cage"]:
        observations.append(
            f"Mustache contrast measures {mustache['trial']:.2f}, against {mustache['floor']:.2f} on the floor and {mustache['cage']:.2f} on the cage."
        )
    if placement["max_brow_loft_mm"] > 0.8 or any(
        row["outside_mask"] or row["boundary"]
        for row in placement["material_changes"].values()
    ):
        observations.append("Brow loft or the protected skin boundary failed.")
    if "clearance" in placement:
        if placement["clearance"]["crossing_strands"]:
            observations.append(
                "A mustache shaft reaches the upper vermilion exclusion margin."
            )
        for name in ("soul patch", "chin rim"):
            v = contrasts[name]
            if abs(v["trial"] - v["cage"]) > abs(v["floor"] - v["cage"]):
                observations.append(
                    f"{name.title()} contrast is farther from the cage than the floor."
                )
        inspection = root / "inspection.json"
        inspected = json.loads(inspection.read_text()) if inspection.is_file() else {}
        if inspected.get("proof_sha256") != macro_digest(root):
            observations.append("The rendered macros still need a matching inspection.")
        elif inspected.get("macros_clear") is not True:
            observations.append("Native-size visual inspection rejected the groom.")
    result = {
        "status": "Hold · retain the approved direct floor"
        if observations
        else "Eligible for visual sign-off",
        "observations": observations,
        "views": metrics,
        "microcontrast": contrasts,
        "attachment": placement,
    }
    (root / "groom-gate.json").write_text(json.dumps(result, indent=2))
    return result
