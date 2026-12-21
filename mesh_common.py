"""Offline glTF 2.0 binary mesh preflight. Coordinates and lengths in metres."""

from __future__ import annotations

import json
from pathlib import Path
import struct


EPS = 1e-9  # metres, distance arithmetic tolerance
CONTACT_EPS = 3e-6  # metres, float32 render seam/contact tolerance
OVERLAP_EPS = 3e-6  # metres, positive projected width (ignore float32 slivers)
PARALLEL_DOT = 0.99999995
SPEC = """mesh_preflight.py FILE.glb [--json] [--near-gap-mm 12] [--coplanar-mm 15]
Run after each GLB export, before rendering. Offline, glTF metres, world-space
scene transforms; exit 0 = no errors, 2 = blocking geometry/format findings.
V/F = welded vertices/triangles; WT = closed edge-manifold; NM = edges with
>2 incident faces; B = single-face edges; g = sum of closed oriented shell
genera (unknown for open/non-manifold shells); flip = inward shells; wind =
inconsistent shared-edge direction. vol = signed m³, bbox = world metres.
Fix boundary, non-manifold, degenerate faces, flipped shells and winding;
check the named component, material and nearest points in --json.
Near-gap: distinct edge-connected shells/nodes, positive minimum triangle
surface distance <= threshold; contact/intersection within 0.003 mm excluded. Join intended
contacts or increase intentional clearance. Coplanar: different material or
vertex-color partition, same-facing parallel triangles with positive projected
area overlap (projected widths > 0.003 mm), separation < threshold. Opposite single-sided contacts are
counted separately; double-sided overlap is checked in either direction.
Exact positional weld within each node (render seams), never across nodes.
Static triangle/strip/fan meshes only. Unsupported geometry is an error.
This is geometric screening, not a Boolean solid clash/containment test,
full Khronos validator, or guarantee of visual/engineering correctness.
Use --json for all findings including triangle indices; text is compact.
"""


class InvalidGLB(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise InvalidGLB(message)


def indexed(items, index, kind):
    require(type(index) is int and 0 <= index < len(items), f"invalid {kind} index {index}")
    return items[index]


class Container:
    WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def __init__(self, path):
        data = Path(path).read_bytes()
        require(len(data) >= 20, "truncated GLB")
        magic, version, length = struct.unpack_from("<4sII", data)
        require(magic == b"glTF" and version == 2 and length == len(data), "invalid GLB header")
        chunks = []
        cursor = 12
        while cursor < length:
            require(cursor + 8 <= length, "truncated chunk header")
            size, kind = struct.unpack_from("<II", data, cursor)
            cursor += 8
            require(size % 4 == 0 and cursor + size <= length, "invalid chunk size")
            chunks.append((kind, data[cursor : cursor + size]))
            cursor += size
        require(chunks[0][0] == 0x4E4F534A, "JSON must be first chunk")
        require(sum(kind == 0x4E4F534A for kind, _ in chunks) == 1, "duplicate JSON chunk")
        bins = [chunk for kind, chunk in chunks if kind == 0x004E4942]
        require(
            len(bins) <= 1 and (not bins or chunks[1][0] == 0x004E4942),
            "invalid BIN chunk placement",
        )
        self.doc = json.loads(chunks[0][1])
        require(self.doc.get("asset", {}).get("version") == "2.0", "asset.version must be 2.0")
        require(
            not self.doc.get("extensionsRequired"),
            f"unsupported required extensions {self.doc.get('extensionsRequired')}",
        )
        self.bin = bins[0] if bins else b""
        buffers = self.doc.get("buffers", [])
        require(len(buffers) <= 1, "external/multiple buffers unsupported")
        self.length = 0
        if buffers:
            require("uri" not in buffers[0], "external buffer unsupported")
            self.length = buffers[0]["byteLength"]
            require(
                type(self.length) is int and 0 <= self.length <= len(self.bin) <= self.length + 3,
                "invalid buffer length",
            )
        self.cache = {}
        self.materials = self.doc.get("materials", [])
        for view in self.doc.get("bufferViews", []):
            start = view.get("byteOffset", 0)
            size = view["byteLength"]
            require(
                view["buffer"] == 0
                and type(start) is int
                and type(size) is int
                and start >= 0
                and size >= 0
                and start + size <= self.length,
                "invalid bufferView range",
            )

    def instances(self):
        nodes = self.doc.get("nodes", [])
        parents = {}
        for i, node in enumerate(nodes):
            for child in node.get("children", []):
                indexed(nodes, child, "child node")
                require(child not in parents, "node has multiple parents")
                parents[child] = i
        # Detect cycles even in an unused scene.
        for i in range(len(nodes)):
            seen = set()
            while i in parents:
                require(i not in seen, "node graph cycle")
                seen.add(i)
                i = parents[i]
        scenes = self.doc.get("scenes", [])
        roots = (
            indexed(scenes, self.doc.get("scene", 0), "scene").get("nodes", [])
            if scenes
            else [i for i in range(len(nodes)) if i not in parents]
        )
        visited = set()

        def visit(i, parent):
            node = indexed(nodes, i, "node")
            require(i not in visited, "duplicate scene node")
            visited.add(i)
            world = self.compose(parent, node)
            if "mesh" in node:
                require(
                    "skin" not in node and not node.get("weights"),
                    "skinned/morphed mesh unsupported",
                )
                require(
                    "EXT_mesh_gpu_instancing" not in node.get("extensions", {}),
                    "GPU instancing unsupported",
                )
                mesh = indexed(self.doc.get("meshes", []), node["mesh"], "mesh")
                yield i, node.get("name") or mesh.get("name") or f"node_{i}", world, mesh
            for child in node.get("children", []):
                yield from visit(child, world)

        for root in roots:
            require(root not in parents, "scene root has a parent")
            yield from visit(root, self.identity())


def issue(report, code, **details):
    report["errors"].append(dict(code=code, **details))
