"""Generate small GLB fixtures in memory and check the CLI's geometry rules."""

import argparse
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from mesh_preflight import inspect

VERTICES = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
FACES = [
    (0, 2, 1),
    (0, 3, 2),
    (4, 5, 6),
    (4, 6, 7),
    (0, 1, 5),
    (0, 5, 4),
    (1, 2, 6),
    (1, 6, 5),
    (2, 3, 7),
    (2, 7, 6),
    (3, 0, 4),
    (3, 4, 7),
]


def fixture(kind):
    """All dimensions are in metres. Each instance has independent topology."""
    binary = bytearray()
    meshes, views, accessors, nodes = [], [], [], []

    def add(rows, component, shape, fmt):
        start = len(binary)
        for row in rows:
            binary.extend(struct.pack(fmt, *row))
        views.append(dict(buffer=0, byteOffset=start, byteLength=len(binary) - start))
        entry = dict(
            bufferView=len(views) - 1, componentType=component, type=shape, count=len(rows)
        )
        if shape == "VEC3":
            entry.update(min=list(map(min, zip(*rows))), max=list(map(max, zip(*rows))))
        else:
            entry["count"] *= 3
        accessors.append(entry)
        return len(accessors) - 1

    def box(name, shift=(0, 0, 0), size=1, material=0, faces=FACES):
        pos = add(VERTICES, 5126, "VEC3", "<3f")
        idx = add(faces, 5125, "SCALAR", "<3I")
        meshes.append(
            dict(primitives=[dict(attributes=dict(POSITION=pos), indices=idx, material=material)])
        )
        nodes.append(dict(name=name, mesh=len(meshes) - 1, translation=shift, scale=[size] * 3))

    box("Body", faces=FACES[2:] if kind == "open" else FACES)
    if kind == "gap":
        box("Tab", (1.005, 0.25, 0.25), 0.2)
    elif kind == "contact":
        box("Tab", (1, 0.25, 0.25), 0.2, 1)
    elif kind == "duplicate":
        box("Overlay", material=1)
    elif kind == "offset":
        box("Overlay", (0.0105,) * 3, material=1)
    elif kind not in ("clean", "open"):
        raise ValueError(kind)
    doc = dict(
        asset=dict(version="2.0"),
        scene=0,
        scenes=[dict(nodes=list(range(len(nodes))))],
        nodes=nodes,
        meshes=meshes,
        materials=[dict(name="Steel"), dict(name="Paint")],
        buffers=[dict(byteLength=len(binary))],
        bufferViews=views,
        accessors=accessors,
    )
    header = json.dumps(doc, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    return (
        struct.pack("<4sIIII", b"glTF", 2, 28 + len(header) + len(binary), len(header), 0x4E4F534A)
        + header
        + struct.pack("<II", len(binary), 0x004E4942)
        + binary
    )


# Case, plane limit, expected codes, boundary edges, gaps in mm, overlapping face pairs.
CASES = [
    ("clean", 15, [], 0, [], 0),
    ("open", 15, ["boundary_edges"], 4, [], 0),
    ("gap", 15, ["near_gap"], 0, [5.0], 0),
    ("contact", 15, [], 0, [], 0),
    ("duplicate", 15, ["coplanar"], 0, [], 12),
    ("offset", 15, ["coplanar"], 0, [], 14),
    ("offset", 10, [], 0, [], 0),
]


def run(check=inspect):
    results = []
    with TemporaryDirectory() as tmp:
        for case, plane, codes, boundary, gaps, pairs in CASES:
            path = Path(tmp) / (case + ".glb")
            path.write_bytes(fixture(case))
            report = check(path, plane_mm=plane)
            measured = (
                [e["code"] for e in report["errors"]],
                sum(p["B"] for p in report["parts"]),
                [round(g["gap_mm"], 6) for g in report["near_gaps"]],
                sum(c["count"] for c in report["coplanar"]),
            )
            if measured != (codes, boundary, gaps, pairs):
                raise AssertionError((case, plane, measured))
            results.append(
                dict(
                    case=case,
                    plane_mm=plane,
                    errors=measured[0],
                    boundary_edges=measured[1],
                    gaps_mm=measured[2],
                    overlaps=measured[3],
                    triangles=report["triangles"],
                    exact=sum(c["exact_count"] for c in report["coplanar"]),
                    opposed=report["opposed_contacts"],
                )
            )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        choices=sorted({case[0] for case in CASES}),
        help="create CASE.glb in the current directory",
    )
    args = parser.parse_args()
    if args.write:
        with Path(args.write + ".glb").open("xb") as output:
            output.write(fixture(args.write))
    else:
        print(json.dumps(run(), indent=2))
