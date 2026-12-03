"""Stdio tools for one explicitly bound project. Native work uses isolated Blender."""

import argparse
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from . import blender, export_bureau, tripo, turnaround
from . import workspace as ws
from .cli import inspection
from .skills import run as run_skill
from .skills import skill_info, skill_list


def build(root):
    root = Path(root).resolve()
    ws.read(root)
    mcp = FastMCP("Modeling Workbench")
    mcp.tool()(blender.doctor)
    mcp.tool()(skill_list)
    mcp.tool()(skill_info)

    @mcp.tool()
    def skill_run(
        name: str, case: str, arguments: list[str], authorize_fal: bool = False,
        max_calls: int = 0, key_file: str | None = None, source_origin: str | None = None,
    ) -> dict:
        """Run a project stage. Paid calls require authorization, source origin and a call cap."""
        return run_skill(
            root, name, case, arguments, authorize_fal=authorize_fal,
            max_calls=max_calls, key_file=key_file, source_origin=source_origin,
        )

    @mcp.tool()
    def project_status() -> dict:
        """Read candidates, review decisions and current selection."""
        return ws.read(root)

    @mcp.tool()
    def prepare_concept(image: str) -> dict:
        """Pin a concept and get its ImageGen turnaround prompt."""
        return turnaround.prepare(root, image)

    @mcp.tool()
    def register_turnaround(source: str) -> dict:
        """Publish generated views for human review."""
        return turnaround.register(root, source)

    @mcp.tool()
    def ingest_studio(
        source: str, label: str | None = None, slot: str | None = None
    ) -> dict:
        """Import a local GLB/FBX and render the eight candidate views."""
        return tripo.ingest(root, source, label, slot)

    @mcp.tool()
    def inspect_candidate(candidate: str | None = None) -> dict:
        """Read measured geometry, materials and rest rig from the import."""
        return inspection(root, candidate)

    @mcp.tool()
    def pose_preview(
        candidate: str, rig: str, bone: str, axis: str, degrees: float
    ) -> dict:
        """Capture a trial pose on the named candidate."""
        return tripo.trial(
            root, candidate, pose=dict(rig=rig, bone=bone, axis=axis, degrees=degrees)
        )

    @mcp.tool()
    def edit_copy(candidate: str, spec: dict) -> dict:
        """Apply an explicit edit specification to an isolated copy."""
        return tripo.trial(root, candidate, edit=spec)

    @mcp.tool()
    def guide_overlay(candidate: str, guide: str) -> dict:
        """Capture the registered local guide as a wire overlay."""
        return tripo.trial(root, candidate, guide=guide)

    @mcp.tool()
    def camera_view(
        candidate: str,
        azimuth: float,
        elevation: float,
        target: list[float],
        width: float,
    ) -> dict:
        """Render a specified world-space orthographic camera."""
        return tripo.trial(
            root,
            candidate,
            view=dict(azimuth=azimuth, elevation=elevation, target=target, width=width),
        )

    @mcp.tool()
    def check_contact(candidate: str, first: str, second: str) -> dict:
        """Measure evaluated triangle intersections and return the saved report path."""
        return tripo.trial(root, candidate, contact=[first, second])

    @mcp.tool()
    def metahuman_evaluate(dna: str, bindings: str, output: str) -> dict:
        """Evaluate a realistic-human DNA rig and save its LOD0 coverage receipt."""
        from .metahuman import evaluate
        return evaluate(root, dna, bindings, output)

    @mcp.tool()
    def concept_lock(specification: str, stage: str) -> dict:
        """Render neutral guides, project the registered images, or measure skin continuity."""
        from .concept_lock import run
        return run(root, specification, stage)

    @mcp.tool()
    def metahuman_canonical(specification: str, stage: str = "canonical") -> dict:
        """Run the realistic-human direct 4K recipe, or one explicit stage, in this project."""
        from .metahuman.pipeline import run
        return run(root,specification,stage)

    @mcp.tool()
    def export_contract(kind: str) -> dict:
        """Read the character, anymachine or anyscene export plan."""
        return export_bureau.plan(kind)

    from .hair_author.pipeline import DEFAULT_CASE, run as run_hair

    @mcp.tool()
    def hero_hair(case: str, stage: str, threads: int = 16) -> dict:
        """Import, edit, verify, export or review privately imported realistic artist hair."""
        from .hair_import.asset_pipeline import STAGES, run
        if stage not in STAGES:raise ValueError("Choose import, edit, verify, export or review")
        return run(argparse.Namespace(recipe=ws.local(root,case),stage=stage,threads=threads))

    @mcp.tool()
    def hair_ingest(case: str = DEFAULT_CASE) -> dict:
        """Replay legacy procedural hair ingest. Use hero_hair for realistic artist grooms."""
        return run_hair(root,"ingest",case)

    @mcp.tool()
    def hair_decompose(case: str = DEFAULT_CASE) -> dict:
        """Run the local hair decompose stage in this character workspace."""
        return run_hair(root,"decompose",case)

    @mcp.tool()
    def hair_edit(operation: dict, case: str = DEFAULT_CASE) -> dict:
        """Run the local hair edit stage in this character workspace."""
        return run_hair(root,"edit",case,operation)

    @mcp.tool()
    def hair_fit(case: str = DEFAULT_CASE) -> dict:
        """Run the local hair fit stage in this character workspace."""
        return run_hair(root,"fit",case)

    @mcp.tool()
    def hair_inspect(case: str = DEFAULT_CASE) -> dict:
        """Run the local hair inspect stage in this character workspace."""
        return run_hair(root,"inspect",case)

    @mcp.tool()
    def hair_refine(case: str = DEFAULT_CASE) -> dict:
        """Refine the approved guides in an isolated Phase 2 branch."""
        return run_hair(root, "refine", case)

    @mcp.tool()
    def hair_synthesize(case: str = DEFAULT_CASE) -> dict:
        """Deprecated procedural scalp synthesis for historical cases. Realistic hair uses hero_hair."""
        return run_hair(root, "synthesize", case)

    @mcp.tool()
    def hair_export(case: str = DEFAULT_CASE) -> dict:
        """Export and verify production LSS geometry."""
        return run_hair(root, "export", case)

    @mcp.tool()
    def hair_render(case: str = DEFAULT_CASE) -> dict:
        """Photograph the bound hair and publish the local and shareable review."""
        return run_hair(root, "render", case)

    return mcp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    build(parser.parse_args().workspace).run(transport="stdio")
