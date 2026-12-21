"""Standard-library smoke tests for an installed CLI."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from benchmark import fixture


class InstalledCLI(unittest.TestCase):
    def test_clean_and_detached_mesh(self):
        with tempfile.TemporaryDirectory() as directory:
            for kind, expected in (("clean", 0), ("gap", 2)):
                with self.subTest(kind=kind):
                    mesh = Path(directory) / (kind + ".glb")
                    mesh.write_bytes(fixture(kind))
                    result = subprocess.run(
                        [sys.executable, "-m", "mesh_preflight", str(mesh), "--json"],
                        cwd=directory, capture_output=True, text=True,
                    )
                    self.assertEqual(result.returncode, expected, result.stderr + result.stdout)
                    report = json.loads(result.stdout)
                    self.assertEqual(bool(report["near_gaps"]), kind == "gap")
