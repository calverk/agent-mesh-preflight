"""Synthetic GLBs shared with the browser regression suite. No network access."""
import json
from pathlib import Path

import pytest

from mesh_assembly import inspect_assembly
from mesh_preflight import main

FIXTURES = Path(__file__).parent / "fixtures"
EXPECTED = {
    "": """animated camera_node connected_all_hover leaf_two_sided
           loops_on_planes_single_prong loose_washer_below mirror_mm_scale mirrored_instance
           no_scenes overlap_20um rod_through_block shaft_in_bore side_gap u_fork_through_slab""",
    "invalid_glb": "basisu_required dangling_child dangling_mesh skinned unlit_required zero_scale_part",
    "boundary_edges": "mirror_mm_open missing_faces_plus_closed single_open_plane",
    "flipped_shell": "hollow_box pump_in_hollow_housing",
    "near_gap": "ground_side_gap_5mm hanging_gap",
    "coplanar": "decal_1mm",
}


@pytest.mark.parametrize("name,code", [(n, c) for c, names in EXPECTED.items() for n in names.split()])
@pytest.mark.parametrize("backend", [[], ["--fast"]], ids=["portable", "fast"])
def test_topology(name, code, backend, capsys):
    path = FIXTURES / (name + ".glb")
    assert path.is_file()
    assert main([str(path), "--json", *backend]) == (2 if code else 0)
    report = json.loads(capsys.readouterr().out)
    assert [err["code"] for err in report["errors"]] == ([code] if code else [])


@pytest.mark.parametrize("name,pair,expected", [
    ("u_fork_through_slab", ["Slab", "Fork"], "FAIL"),
    ("loops_on_planes_single_prong", ["Slab", "Prong"], "FAIL"),
    ("connected_all_hover", ["A", "B"], "PASS"),
    ("mirrored_instance", ["Base", "R_mirror"], "PASS"),
    ("mirror_mm_scale", ["Base", "Bracket_mm"], "PASS"),
])
def test_touching_faces(name, pair, expected):
    for order in (pair, pair[::-1]):
        contract = {"contacts": [dict(pair=order, threshold_m=0.001, allow_penetration=False)]}
        report = inspect_assembly(FIXTURES / (name + ".glb"), contract)
        assert report["status"] == expected
        if expected == "FAIL":
            error, = report["errors"]
            assert error["code"] == "penetration_violation"
            assert "interior_face" in error
