"""The checked-in demo comes from both implementations of the same tests."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from benchmark import fixture, run
import mesh_fast
import mesh_portable


@pytest.mark.parametrize("check", [mesh_portable.inspect, mesh_fast.inspect])
def test_benchmark_snapshot(check):
    expected = json.loads(Path(__file__).with_name("docs").joinpath("benchmark.json").read_text())
    assert run(check) == expected


@pytest.mark.parametrize("case,code", [("clean", 0), ("gap", 2), ("duplicate", 2), ("open", 2)])
def test_stdlib_only(tmp_path, case, code):
    path = tmp_path / (case + ".glb")
    path.write_bytes(fixture(case))
    cmd = [
        sys.executable,
        "-S",
        str(Path(__file__).with_name("mesh_preflight.py")),
        str(path),
        "--json",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == code and not result.stderr
    report = json.loads(result.stdout)
    assert report["file"] == path.name
    assert bool(report["errors"]) == bool(code)


def test_missing_extra_is_explicit(tmp_path):
    cli = Path(__file__).with_name("mesh_preflight.py")
    result = subprocess.run(
        [sys.executable, "-S", str(cli), "--fast", "demo.glb"], capture_output=True, text=True
    )
    assert result.returncode == 2 and "NumPy and SciPy" in result.stderr
