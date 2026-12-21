"""Synthetic GLB fixtures; no external assets or network."""

import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import mesh_portable
import mesh_fast


@pytest.fixture(params=[mesh_portable, mesh_fast])
def backend(request):
    return request.param


CUBE_VERTICES = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
    dtype=float,
)
CUBE_FACES = np.array(
    [
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 0, 4],
        [3, 4, 7],
    ]
)


def cube(shift=(0, 0, 0), size=1, material=0, faces=None):
    return (CUBE_VERTICES * size + shift, CUBE_FACES if faces is None else faces, material)


def write_glb(path, parts, nodes=None, double=False):
    """parts: (name, list of (positions, triangles, material[, colors]))."""
    binary = bytearray()
    views, accessors, meshes = [], [], []

    def add(values, component, kind):
        while len(binary) % 4:
            binary.append(0)
        data = values.tobytes()
        view = len(views)
        views.append(dict(buffer=0, byteOffset=len(binary), byteLength=len(data)))
        binary.extend(data)
        accessors.append(
            dict(bufferView=view, componentType=component, count=len(values), type=kind)
        )
        return len(accessors) - 1

    for name, primitives in parts:
        result = []
        for v, f, mat, *colors in primitives:
            pos = add(np.asarray(v, dtype="<f4"), 5126, "VEC3")
            idx = add(np.asarray(f, dtype="<u4").ravel(), 5125, "SCALAR")
            attrs = dict(POSITION=pos)
            if colors:
                attrs["COLOR_0"] = add(np.asarray(colors[0], dtype="<f4"), 5126, "VEC3")
            result.append(dict(attributes=attrs, indices=idx, material=mat))
        meshes.append(dict(name=name, primitives=result))
    if nodes is None:
        nodes = [dict(name=name, mesh=i) for i, (name, _) in enumerate(parts)]
    children = {c for n in nodes for c in n.get("children", [])}
    document = dict(
        asset=dict(version="2.0"),
        scenes=[dict(nodes=[i for i in range(len(nodes)) if i not in children])],
        scene=0,
        nodes=nodes,
        meshes=meshes,
        materials=[dict(name="steel", doubleSided=double), dict(name="blue")],
        buffers=[dict(byteLength=len(binary))],
        bufferViews=views,
        accessors=accessors,
    )
    jb = json.dumps(document).encode()
    jb += b" " * (-len(jb) % 4)
    binary += b"\0" * (-len(binary) % 4)
    path.write_bytes(
        struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(binary))
        + struct.pack("<II", len(jb), 0x4E4F534A)
        + jb
        + struct.pack("<II", len(binary), 0x004E4942)
        + binary
    )
    return path


def report(backend, tmp_path, parts, **kwargs):
    return backend.inspect(write_glb(tmp_path / "synthetic.glb", parts, **kwargs))


def codes(r):
    return {e["code"] for e in r["errors"]}


def test_healthy(backend, tmp_path):
    r = report(backend, tmp_path, [("box", [cube()])])
    p = r["parts"][0]
    assert not r["errors"] and p["WT"] and p["g"] == 0 and p["components"] == 1
    assert p["V"] == 8 and p["F"] == 12 and p["volume_m3"] == pytest.approx(1)
    assert p["bbox_m"] == [[0, 0, 0], [1, 1, 1]]


def test_hole(backend, tmp_path):
    r = report(backend, tmp_path, [("hole", [cube(faces=CUBE_FACES[2:])])])
    assert codes(r) == {"boundary_edges"} and r["parts"][0]["B"] == 4
    assert r["parts"][0]["g"] is None and not r["parts"][0]["WT"]


def test_inward(backend, tmp_path):
    r = report(backend, tmp_path, [("inside-out", [cube(faces=CUBE_FACES[:, ::-1])])])
    assert codes(r) == {"flipped_shell"} and r["parts"][0]["flip"] == 1
    assert r["parts"][0]["volume_m3"] == pytest.approx(-1)


def test_nonmanifold_t_edge(backend, tmp_path):
    v = np.vstack((CUBE_VERTICES, [0.5, -0.5, 0.5]))
    f = np.vstack((CUBE_FACES, [0, 1, 8]))
    r = report(backend, tmp_path, [("T", [(v, f, 0)])])
    assert "nonmanifold_edges" in codes(r) and r["parts"][0]["NM"] == 1


def test_gap_handle(backend, tmp_path):
    r = report(backend, tmp_path, [("mug", [cube()]), ("handle", [cube((1.005, 0.25, 0.25), 0.2)])])
    assert codes(r) == {"near_gap"} and len(r["near_gaps"]) == 1
    gap = r["near_gaps"][0]
    assert gap["gap_mm"] == pytest.approx(5, abs=0.001)
    a, b = np.array(gap["nearest_points_m"])
    assert np.linalg.norm(a - b) * 1000 == pytest.approx(5, abs=0.001)
    assert "mug" in gap["parts"][0] and "handle" in gap["parts"][1]


def test_zero_gap_join(backend, tmp_path):
    r = report(backend, tmp_path, [("mug", [cube()]), ("handle", [cube((1, 0.25, 0.25), 0.2, 1)])])
    assert not r["errors"] and not r["near_gaps"] and r["opposed_contacts"] > 0


def test_coplanar_patch(backend, tmp_path):
    # Two closed, coincident, differently painted cubes give equal-face overlaps.
    r = report(backend, tmp_path, [("white", [cube()]), ("blue", [cube(material=1)])])
    assert codes(r) == {"coplanar"} and len(r["coplanar"]) == 1
    assert r["coplanar"][0]["count"] == 12 and r["coplanar"][0]["min_distance_mm"] == 0


def test_literal_open_coplanar_patch(backend, tmp_path):
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    f = [[0, 1, 2]]
    r = report(backend, tmp_path, [("white", [(v, f, 0)]), ("blue", [(v, f, 1)])])
    assert codes(r) == {"coplanar", "boundary_edges"}
    assert r["coplanar"][0]["count"] == 1


def test_parallel_and_threshold(backend, tmp_path):
    r = report(
        backend,
        tmp_path,
        [("white", [cube()]), ("blue", [cube((0.005, 0.005, 0.005), material=1)])],
    )
    assert "coplanar" in codes(r)
    path = tmp_path / "synthetic.glb"
    assert not backend.inspect(path, plane_mm=1)["coplanar"]


def test_no_overlap_on_shared_edge(backend, tmp_path):
    r = report(backend, tmp_path, [("white", [cube()]), ("blue", [cube((1, 0, 0), material=1)])])
    assert not r["errors"]


def test_color_partition(backend, tmp_path):
    r = report(
        backend,
        tmp_path,
        [
            ("red", [(*cube(), np.tile([1, 0, 0], (8, 1)))]),
            ("blue", [(*cube(), np.tile([0, 0, 1], (8, 1)))]),
        ],
    )
    assert codes(r) == {"coplanar"} and r["color_material_partitions"] == 2


def test_transforms_and_instancing(backend, tmp_path):
    nodes = [
        dict(
            name="root",
            children=[1, 2],
            translation=[10, 20, 30],
            rotation=[0, 0, 2**-0.5, 2**-0.5],
        ),
        dict(name="first", mesh=0, scale=[2, 3, 4]),
        dict(name="mirror", mesh=0, translation=[10, 0, 0], scale=[-1, 1, 1]),
    ]
    r = report(backend, tmp_path, [("box", [cube()])], nodes=nodes)
    assert not r["errors"]
    assert r["parts"][0]["bbox_m"] == pytest.approx(np.array([[7, 20, 30], [10, 22, 34]]))
    assert r["parts"][0]["volume_m3"] == pytest.approx(24)
    assert r["parts"][1]["volume_m3"] == pytest.approx(1)


def test_material_seam_welding(backend, tmp_path):
    r = report(
        backend,
        tmp_path,
        [("one-box", [cube(faces=CUBE_FACES[:6]), cube(material=1, faces=CUBE_FACES[6:])])],
    )
    assert not r["errors"] and r["parts"][0]["V"] == 8 and r["parts"][0]["WT"]


def test_disconnected_same_node(backend, tmp_path):
    r = report(backend, tmp_path, [("two-shells", [cube(), cube((1.005, 0.25, 0.25), 0.2)])])
    assert codes(r) == {"near_gap"} and r["parts"][0]["components"] == 2


def test_winding(backend, tmp_path):
    f = CUBE_FACES.copy()
    f[0] = f[0, ::-1]
    r = report(backend, tmp_path, [("wrong-face", [cube(faces=f)])])
    assert "inconsistent_winding" in codes(r) and r["parts"][0]["winding_edges"] == 3


def test_degenerate(backend, tmp_path):
    r = report(
        backend, tmp_path, [("degenerate", [cube(faces=np.vstack((CUBE_FACES, [0, 0, 1])))])]
    )
    assert "degenerate_faces" in codes(r) and r["parts"][0]["degenerate"] == 1


def test_closest_edge_crossing(backend):
    a = np.array([[[0, 0, 0], [2, 0, 0], [0, 2, 0]]], float)
    b = np.array([[[0.5, 0.5, -1], [0.5, 0.5, 1], [0.5, 2, 1]]], float)
    dist, p, q = backend.triangle_distances(a, b)
    assert dist[0] == 0 and np.allclose(p, q)
    b = np.array([[[0.5, 0.5, 0.005], [0.5, 1, 0.005], [1, 0.5, 0.005]]], float)
    dist, p, q = backend.triangle_distances(a, b)
    assert dist[0] == pytest.approx(0.005)


def test_edge_edge_distance(backend):
    a = np.array([[[-1, 0, 0], [1, 0, 0], [-1, -1, 0]]], float)
    b = np.array([[[0, -1, 0.005], [0, 1, 0.005], [1, 1, 1]]], float)
    dist, p, q = backend.triangle_distances(a, b)
    assert dist[0] == pytest.approx(0.005) and np.linalg.norm(np.subtract(p, q)) == pytest.approx(
        0.005
    )


def test_cli_codes_json_and_invalid(backend, tmp_path):
    flags = ["--fast"] if backend is mesh_fast else []
    cli = Path(__file__).with_name("mesh_preflight.py")
    healthy = write_glb(tmp_path / "healthy.glb", [("box", [cube()])])
    faulty = write_glb(tmp_path / "faulty.glb", [("box", [cube(faces=CUBE_FACES[:, ::-1])])])
    invalid = tmp_path / "invalid.glb"
    invalid.write_bytes(b"bad data")
    for path, code in ((healthy, 0), (faulty, 2), (invalid, 2)):
        result = subprocess.run(
            [sys.executable, str(cli), *flags, str(path), "--json"], text=True, capture_output=True
        )
        assert result.returncode == code and not result.stderr
        assert bool(json.loads(result.stdout)["errors"]) == bool(code)
    result = subprocess.run([sys.executable, str(cli), "--spec"], capture_output=True, text=True)
    assert result.returncode == 0 and len(result.stdout.split()) < 400


def test_vertex_pinched_shells(backend, tmp_path):
    r = report(backend, tmp_path, [("touch-at-point", [cube(), cube((1, 1, 1))])])
    assert codes(r) == {"nonmanifold_vertices"} and r["parts"][0]["nonmanifold_vertices"] == 1
    assert not r["parts"][0]["WT"] and r["parts"][0]["g"] is None


def test_torus_genus(backend, tmp_path):
    m, n = 16, 12
    vertices = []
    faces = []
    for i in range(m):
        u = 2 * np.pi * i / m
        for j in range(n):
            v = 2 * np.pi * j / n
            vertices.append(
                [
                    (2 + 0.5 * np.cos(v)) * np.cos(u),
                    (2 + 0.5 * np.cos(v)) * np.sin(u),
                    0.5 * np.sin(v),
                ]
            )
            a, b, c, d = (
                i * n + j,
                ((i + 1) % m) * n + j,
                ((i + 1) % m) * n + (j + 1) % n,
                i * n + (j + 1) % n,
            )
            faces.extend(([a, b, c], [a, c, d]))
    r = report(backend, tmp_path, [("torus", [(vertices, faces, 0)])])
    assert not r["errors"] and r["parts"][0]["g"] == 1 and r["parts"][0]["shells"][0]["chi"] == 0


def test_column_major_matrix(backend, tmp_path):
    nodes = [dict(name="matrix", mesh=0, matrix=[2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 4, 0, -5, 6, 7, 1])]
    r = report(backend, tmp_path, [("box", [cube()])], nodes=nodes)
    assert not r["errors"] and r["bbox_m"] == [[-5, 6, 7], [-3, 9, 11]]
    assert r["parts"][0]["volume_m3"] == pytest.approx(24)


def test_double_sided_contact(backend, tmp_path):
    r = report(
        backend,
        tmp_path,
        [("white", [cube()]), ("blue", [cube((1, 0, 0), material=1)])],
        double=True,
    )
    assert codes(r) == {"coplanar"}


def test_gap_threshold(backend, tmp_path):
    p = write_glb(
        tmp_path / "gap.glb", [("mug", [cube()]), ("handle", [cube((1.005, 0.25, 0.25), 0.2)])]
    )
    assert not backend.inspect(p, near_mm=4)["errors"]
    assert codes(backend.inspect(p, near_mm=6)) == {"near_gap"}


def test_nonfinite_cli(backend, tmp_path):
    flags = ["--fast"] if backend is mesh_fast else []
    v = CUBE_VERTICES.copy()
    v[0, 0] = np.nan
    p = write_glb(tmp_path / "nan.glb", [("bad", [(v, CUBE_FACES, 0)])])
    r = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("mesh_preflight.py")),
            *flags,
            str(p),
            "--json",
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 2 and "NaN/Inf" in json.loads(r.stdout)["errors"][0]["message"]
