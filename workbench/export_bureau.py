"""Read-only export planning against Bureau master 6c7bcac4. Phase 2 supplies writers."""

CONTRACTS = {
    "character": {
        "descriptor_format": "sandbox.character/1",
        "example": "crates/bureau-base/examples/packs/foundation-courier/characters/courier.character.json",
        "references": ["model (asset locator with scene)", "rig", "motion.library"],
        "body_fields": ["height", "radius", "mass", "eye_height"],
        "motion_import": {
            "declaration": ".soma",
            "samples": "explicit NPZ locator",
            "requires": [
                "exact SOMA77 order and parents",
                "rest channels and revision",
                "coordinate and matrix convention",
                "clock and loop endpoint",
                "root, heading and floor semantics",
                "six contact bindings",
                "provenance",
            ],
        },
        "author_checks": [
            "glTF Y-up/metres",
            "floor",
            "rest pose and binding",
            "skin/hair/eyes/cloth material separation",
        ],
    },
    "anymachine": {
        "manifest": "actuators.json",
        "version": 1,
        "fields": ["version", "asset", "scene", "bodies", "actuators"],
        "body_fields": ["id", "node", "motion", "mesh", "draws", "local_bounds"],
        "joint_fields": [
            "id",
            "parent",
            "child",
            "parent_frame",
            "child_frame",
            "axis",
            "motion",
            "min",
            "max",
            "rest",
        ],
        "bind_frame": {"translation": "local XYZ", "rotation": "unit xyzw"},
        "drive": "unit axis; 0..1 selects min..max; rest lies inside an increasing finite range",
        "motion": {"revolute": "radians, at most one turn", "prismatic": "metres"},
    },
    "anyscene": {
        "status": "awaiting upstream tools/authoring/anyscene/",
        "planned_outputs": ["room GLB", "scene recipe", "Cycles reference"],
    },
}


def plan(kind):
    return {
        "stage": "contract stub",
        "bureau_revision": "6c7bcac4b688cb3dcc955c81889aed48accb50ff",
        "kind": kind,
        "contract": CONTRACTS[kind],
    }
