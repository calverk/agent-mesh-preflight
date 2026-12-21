"""Synthetic static contracts. Mesh construction uses only existing test extras."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from mesh_assembly import inspect_assembly
from mesh_bvh import load
from test_mesh_preflight import CUBE_FACES, cube, write_glb


def scene(tmp_path, x=1.0, faces=CUBE_FACES):
    nodes = [
        dict(name="body", mesh=0),
        dict(name="tab", mesh=1, translation=[x, 0.25, 0.25], scale=[0.015, 0.2, 0.2]),
    ]
    return write_glb(
        tmp_path / "assembly.glb", [("body", [cube(faces=faces)]), ("tab", [cube()])], nodes
    )


def contract(allow=False):
    return {"contacts": [dict(pair=["tab", "body"], threshold_m=0.005, allow_penetration=allow)]}


def codes(r):
    return {x["code"] for x in r["errors"]}


@pytest.mark.parametrize("mm", [0.1, 2, 5, 7.5])
def test_partial(tmp_path, mm):
    path = scene(tmp_path, 1 - mm / 1000)
    r = inspect_assembly(path, contract())
    assert codes(r) == {"penetration_violation"}
    assert "crossing_faces" in r["errors"][0]
    assert inspect_assembly(path, contract(True))["status"] == "PASS"


@pytest.mark.parametrize("mm", [0, 1, 3, 5, 40])
def test_embedded(tmp_path, mm):
    path = scene(tmp_path, 1 - (15 + mm) / 1000)
    r = inspect_assembly(path, contract())
    assert r["status"] == "FAIL" and "embedded" in codes(r)
    if mm <= 5:
        assert codes(r) == {"embedded"}
    s = {"clearances": [dict(pair=["body", "tab"], threshold_m=0.0001)]}
    assert codes(inspect_assembly(path, s)) == {"clearance_violation"}


@pytest.mark.parametrize("mm", [0, 2, 5, 5.1])
def test_gap(tmp_path, mm):
    r = inspect_assembly(scene(tmp_path, 1 + mm / 1000), contract())
    if mm <= 5:
        assert r["status"] == "PASS"
        assert r["checks"][-2]["distance_m"] == pytest.approx(mm / 1000)
    else:
        assert codes(r) == {"contact_gap"}
        assert r["errors"][0]["lower_bound_m"] == 0.005


@pytest.mark.parametrize(
    "faces", [CUBE_FACES[2:], CUBE_FACES[:, ::-1], CUBE_FACES.tolist() + [[0, 2, 1]]]
)
def test_held(tmp_path, faces):
    r = inspect_assembly(scene(tmp_path, 1, faces), contract())
    assert r["status"] == "HELD" and r["held"][0]["code"] == "containment_undetermined"


def test_open_crossing(tmp_path):
    r = inspect_assembly(scene(tmp_path, 0.998, CUBE_FACES[6:8]), contract())
    assert codes(r) == {"penetration_violation"} and "crossing_faces" in r["errors"][0]


def test_no_internal_vertex(tmp_path):
    path = write_glb(
        tmp_path / "cross.glb",
        [("bar", [cube()])],
        [
            dict(name="body", mesh=0, scale=[3, 1, 1]),
            dict(name="tab", mesh=0, translation=[1, -1, 0.25], scale=[1, 3, 0.5]),
        ],
    )
    assert codes(inspect_assembly(path, contract())) == {"penetration_violation"}


@pytest.mark.parametrize("shift", [0, 0.998, 1])
def test_aligned(tmp_path, shift):
    path = write_glb(
        tmp_path / "shared.glb",
        [("part", [cube()])],
        [dict(name="body", mesh=0), dict(name="tab", mesh=0, translation=[shift, 0, 0])],
    )
    r = inspect_assembly(path, contract())
    assert r["status"] == ("PASS" if shift == 1 else "FAIL")


def test_cache(tmp_path):
    path = write_glb(
        tmp_path / "cache.glb",
        [("part", [cube()])],
        [
            dict(children=[1], translation=[1, 0, 0]),
            dict(name="tab", mesh=0),
            dict(name="body", mesh=0),
            dict(name="copy", mesh=0),
            dict(name="mirror", mesh=0, scale=[-1, 1, 1]),
        ],
    )
    e = load(path)
    assert e["copy"] is e["body"] and e["tab"] is not e["body"]
    assert e["mirror"].solid and e["mirror"].box[0][0] == -1
    assert e["body"].tree is e["copy"].tree and e["copy"].solid is e["body"].solid
    assert e["body"].tree is not load(path)["body"].tree
    r = inspect_assembly(path, {"contacts": contract()["contacts"] * 3})
    assert r["status"] == "PASS" and r["cache"] == dict(geometries=3, bvh_builds=2, solid_checks=2)


def test_inventory_zones_and_limits(tmp_path):
    p = scene(tmp_path)
    assert inspect_assembly(p, {"required": ["body"]})["status"] == "PASS"
    spec = dict(
        required=["body"],
        whitelist=["body"],
        entity_count=1,
        zones=[dict(entity="tab", center_m=[0, 0.35, 0.35], axes=[0, 2], tolerance_m=0.1)],
        elevations=[dict(entity="tab", axis=0, side=0, expected_m=0, tolerance_m=0.1)],
    )
    assert codes(inspect_assembly(p, spec)) == {
        "entity_count",
        "unexpected_entity",
        "elevation",
        "anchor_zone",
    }
    spec = contract()
    spec["contacts"][0]["pair"][0] = "absent"
    r = inspect_assembly(p, spec)
    assert codes(r) == {"missing_entity"} and r["held"][0]["code"] == "missing_pair_entity"


@pytest.mark.parametrize(
    "spec",
    [
        {},
        {"required": ["a", "a"]},
        {"entity_count": True},
        {
            "contacts": [
                {"pair": ["body", "tab"], "threshold_m": 0.01, "allow_penetration": "false"}
            ]
        },
        {"contacts": [{"pair": ["body", "tab"], "threshold_m": 0.01, "max_penetration_m": 0}]},
        {"contacts": [{"pair": ["body", "tab"], "threshold_m": float("nan")}]},
        {"zones": [{"entity": "body", "center_m": [0, 0], "tolerance_m": 0.1}]},
        {"required": ["tab"], "unexpected": []},
    ],
)
def test_invalid(tmp_path, spec):
    assert codes(inspect_assembly(scene(tmp_path), spec)) == {"invalid_glb_or_check"}


@pytest.mark.parametrize(
    "x,faces,exit_code", [(1, CUBE_FACES, 0), (1, CUBE_FACES[2:], 1), (0.993, CUBE_FACES, 2)]
)
def test_cli_stdlib(tmp_path, x, faces, exit_code):
    path = scene(tmp_path, x, faces)
    spec = tmp_path / "assembly.json"
    spec.write_text(json.dumps(contract()))
    cli = Path(__file__).with_name("mesh_preflight.py")
    cmd = [sys.executable, "-S", str(cli), str(path), "--assembly-spec", str(spec)]
    for extra in ([], ["--json"]):
        proc = subprocess.run(cmd + extra, text=True, capture_output=True)
        assert proc.returncode == exit_code and not proc.stderr
        status = ("PASS", "HELD", "FAIL")[exit_code]
        if extra:
            assert json.loads(proc.stdout)["status"] == status
        else:
            assert status in proc.stdout


def test_duplicate_ids_and_keys(tmp_path):
    p = write_glb(
        tmp_path / "duplicates.glb",
        [("part", [cube()])],
        [dict(name="same", mesh=0), dict(name="same", mesh=0)],
    )
    assert codes(inspect_assembly(p, {"required": ["same"]})) == {"invalid_glb_or_check"}
    spec = tmp_path / "duplicate.json"
    spec.write_text('{"required":["missing"],"required":["tab"]}')
    assert codes(inspect_assembly(scene(tmp_path), spec)) == {"invalid_glb_or_check"}


def test_degenerate_and_open_gap(tmp_path):
    p = scene(tmp_path, 1.05, CUBE_FACES[2:])
    r = inspect_assembly(p, contract())
    assert codes(r) == {"contact_gap"} and r["held"][0]["code"] == "containment_undetermined"
    p = scene(tmp_path, 1, CUBE_FACES.tolist() + [[0, 0, 1]])
    r = inspect_assembly(p, contract())
    assert r["status"] == "HELD" and r["held"][0]["code"] == "degenerate_geometry"


def test_legal_cavity_and_multi_shell(tmp_path):
    parts = [("body", [cube(), cube((2, 0, 0))]), ("tab", [cube((1.25, 0.2, 0.2), 0.25)])]
    path = write_glb(tmp_path / "empty.glb", parts)
    clearance = {"clearances": [dict(pair=["tab", "body"], threshold_m=0.2)]}
    assert inspect_assembly(path, clearance)["status"] == "PASS"
    parts[1][1].append(cube((2.25, 0.2, 0.2), 0.25))
    path = write_glb(tmp_path / "nested.glb", parts)
    assert codes(inspect_assembly(path, clearance)) == {"clearance_violation"}


def test_contact_and_clearance_exact_threshold(tmp_path):
    p = scene(tmp_path, 1.005)
    assert (
        inspect_assembly(p, {"clearances": [dict(pair=["body", "tab"], threshold_m=0.005)]})[
            "status"
        ]
        == "PASS"
    )
    assert codes(
        inspect_assembly(p, {"clearances": [dict(pair=["body", "tab"], threshold_m=0.006)]})
    ) == {"clearance_violation"}
