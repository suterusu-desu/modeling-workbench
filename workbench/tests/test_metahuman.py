"""The installed entry points share one project-bound native DNA operation."""
import asyncio
from pathlib import Path

import pytest

from workbench import cli, mcp_server, workspace
from workbench.metahuman import evaluate


def test_project_tools(tmp_path):
    workspace.init(tmp_path)
    names = {tool.name for tool in asyncio.run(mcp_server.build(tmp_path).list_tools())}
    assert "metahuman_evaluate" in names and "face_test" not in names
    args = cli.parser().parse_args(["metahuman", str(tmp_path), "head.dna", "--bindings", ".", "--output", "receipt"])
    assert args.dna == Path("head.dna")
    with pytest.raises(ValueError, match="project-relative"):
        evaluate(tmp_path, "../alien.dna", ".", "receipt")
