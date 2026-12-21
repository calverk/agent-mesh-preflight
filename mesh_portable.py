"""Standard library implementation for static triangle meshes."""

from collections import defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
import struct

from mesh_common import (
    Container,
    InvalidGLB,
    indexed,
    require,
    issue,
    EPS,
    CONTACT_EPS,
    OVERLAP_EPS,
    PARALLEL_DOT,
)


def sub(a, b):
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def step(p, v, t):
    return p[0] + v[0] * t, p[1] + v[1] * t, p[2] + v[2] * t


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def normal(t):
    return cross(sub(t[1], t[0]), sub(t[2], t[0]))


def edges(t):
    for k, p in enumerate(t):
        yield p, sub(t[(k + 1) % 3], p)


def bounds(points):
    axes = list(zip(*points))
    return [[fn(axis) for axis in axes] for fn in (min, max)]


class GLB(Container):
    formats = {5120: "b", 5121: "B", 5122: "h", 5123: "H", 5125: "I", 5126: "f"}

    def read_view(self, index, offset, count, width, component, strided=True):
        view = indexed(self.doc["bufferViews"], index, "bufferView")
        row = struct.Struct("<" + self.formats[component] * width)
        unit = row.size // width
        start = view.get("byteOffset", 0) + offset
        stride = view.get("byteStride", row.size) if strided else row.size
        require(
            type(offset) is int and offset >= 0 and start % unit == offset % unit == 0,
            "unaligned accessor",
        )
        require(type(stride) is int and stride >= row.size and stride % unit == 0, "invalid stride")
        require(
            offset + (count - 1) * stride + row.size <= view["byteLength"],
            "accessor exceeds bufferView",
        )
        return [row.unpack_from(self.bin, start + i * stride) for i in range(count)]

    def accessor(self, index):
        if index in self.cache:
            return self.cache[index]
        a = indexed(self.doc["accessors"], index, "accessor")
        n, w, c = a["count"], self.WIDTHS[a["type"]], a["componentType"]
        require(type(n) is int and n > 0, "invalid accessor count")
        if "bufferView" in a:
            data = self.read_view(a["bufferView"], a.get("byteOffset", 0), n, w, c)
        else:
            require("sparse" in a and not a.get("byteOffset"), "accessor has no data")
            data = [(0,) * w] * n
        if "sparse" in a:
            s = a["sparse"]
            k, ii, vv = s["count"], s["indices"], s["values"]
            require(type(k) is int and 0 < k <= n, "invalid sparse count")
            require(ii["componentType"] in (5121, 5123, 5125), "invalid sparse index type")
            ids = self.read_view(
                ii["bufferView"], ii.get("byteOffset", 0), k, 1, ii["componentType"], False
            )
            vals = self.read_view(vv["bufferView"], vv.get("byteOffset", 0), k, w, c, False)
            prev = -1
            for (i,), row in zip(ids, vals):
                require(prev < i < n, "invalid sparse indices")
                data[i], prev = row, i
        if a.get("normalized"):
            scale = {5120: 127, 5121: 255, 5122: 32767, 5123: 65535}[c]
            data = [tuple(max(x / scale, -1.0) for x in row) for row in data]
        self.cache[index] = data
        return data

    def triangles(self, prim):
        require(not prim.get("targets"), "morph targets unsupported")
        require(
            not {"KHR_draco_mesh_compression", "EXT_meshopt_compression"}.intersection(
                prim.get("extensions", {})
            ),
            "compressed geometry unsupported",
        )
        attrs = prim["attributes"]
        acc = self.doc["accessors"]
        pos = indexed(acc, attrs["POSITION"], "POSITION")
        require(
            pos["type"] == "VEC3" and pos["componentType"] == 5126 and not pos.get("normalized"),
            "POSITION must be float VEC3",
        )
        points = self.accessor(attrs["POSITION"])
        for name, idx in attrs.items():
            require(
                indexed(acc, idx, name)["count"] == len(points),
                f"{name} count differs from POSITION",
            )
        if "indices" in prim:
            a = indexed(acc, prim["indices"], "indices")
            require(
                a["type"] == "SCALAR"
                and a["componentType"] in (5121, 5123, 5125)
                and not a.get("normalized"),
                "invalid index accessor",
            )
            ids = [i for (i,) in self.accessor(prim["indices"])]
        else:
            ids = list(range(len(points)))
        require(len(ids) >= 3 and min(ids) >= 0 and max(ids) < len(points), "invalid indices")
        mode = prim.get("mode", 4)
        if mode == 4:
            require(len(ids) % 3 == 0, "incomplete triangle")
            faces = list(zip(*[iter(ids)] * 3))
        elif mode == 5:
            faces = [(ids[i + i % 2], ids[i + 1 - i % 2], ids[i + 2]) for i in range(len(ids) - 2)]
        elif mode == 6:
            faces = [(ids[0], a, b) for a, b in zip(ids[1:], ids[2:])]
        else:
            raise InvalidGLB(f"unsupported primitive mode {mode}")
        mat = prim.get("material", -1)
        if "material" in prim:
            indexed(self.materials, mat, "material")
        colors = [(65535,) * 4] * len(points)
        if "COLOR_0" in attrs:
            a = acc[attrs["COLOR_0"]]
            require(
                a["type"] in ("VEC3", "VEC4")
                and (
                    a["componentType"] == 5126
                    or (a["componentType"] in (5121, 5123) and a.get("normalized"))
                ),
                "invalid COLOR_0 type",
            )
            raw = self.accessor(attrs["COLOR_0"])
            require(all(0 <= x <= 1 for row in raw for x in row), "invalid COLOR_0 values")
            colors = [
                tuple(round(x * 65535) for x in row) + (65535,) * (4 - len(row)) for row in raw
            ]
        return points, faces, mat, colors

    @staticmethod
    def identity():
        return ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))

    @staticmethod
    def compose(parent, node):
        if "matrix" in node:
            require(
                not any(k in node for k in ("translation", "scale", "rotation")),
                "matrix and TRS coexist",
            )
            m = node["matrix"]
            require(len(m) == 16, "invalid matrix")
            rows = [m[i::4] for i in range(4)]
        else:
            t, s = node.get("translation", [0] * 3), node.get("scale", [1] * 3)
            require(len(t) == len(s) == 3, "invalid TRS")
            q = node.get("rotation", [0, 0, 0, 1])
            length = math.hypot(*q)
            require(abs(length - 1) < 1e-4, "non-unit rotation quaternion")
            x, y, z, w = (v / length for v in q)
            r = (
                (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
                (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
                (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
            )
            rows = [[a * b for a, b in zip(row, s)] + [v] for row, v in zip(r, t)] + [[0, 0, 0, 1]]
        require(
            all(math.isfinite(x) for row in rows for x in row)
            and math.dist(rows[3], (0, 0, 0, 1)) <= 1e-12,
            "invalid affine transform",
        )
        require(dot(rows[0], cross(rows[1], rows[2])) != 0, "singular transform")
        return [[sum(a * b for a, b in zip(row, col)) for col in zip(*rows)] for row in parent]


class Components:
    def __init__(self, n):
        self.parent = list(range(n))

    def root(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, a, b):
        a, b = self.root(a), self.root(b)
        self.parent[max(a, b)] = min(a, b)


def topology(tris):
    """Exact seam weld per node. Count disconnected vertex fans separately."""
    adjacent = defaultdict(list)
    shells, fans = Components(len(tris)), Components(3 * len(tris))
    bad = set()
    for i, tri in enumerate(tris):
        n = normal(tri)
        if dot(n, n) <= (max(dot(e, e) for _, e in edges(tri)) * 1e-12) ** 2:
            bad.add(i)
        for k, a in enumerate(tri):
            b = tri[(k + 1) % 3]
            adjacent[tuple(sorted((a, b)))].append((i, 3 * i + k, 3 * i + (k + 1) % 3, a < b))
    counts = [[0] * 4 for _ in tris]
    for entries in adjacent.values():
        owner = entries[0][0]
        for i, *_ in entries[1:]:
            shells.join(owner, i)
        c = counts[owner]
        c[0] += 1
        c[1] += len(entries) == 1
        c[2] += len(entries) > 2
        if len(entries) == 2:
            (_, a, b, forward), (_, x, y, other) = entries
            c[3] += forward == other
            fans.join(a, x if forward == other else y)
            fans.join(b, y if forward == other else x)
    groups, all_fans = defaultdict(list), defaultdict(set)
    for i, tri in enumerate(tris):
        groups[shells.root(i)].append(i)
        for k, p in enumerate(tri):
            all_fans[p].add(fans.root(3 * i + k))
    result = []
    for ids in groups.values():
        e, b, nm, wind = (sum(col) for col in zip(*(counts[i] for i in ids)))
        vertices = {p for i in ids for p in tris[i]}
        pinch = len({(p, fans.root(3 * i + k)) for i in ids for k, p in enumerate(tris[i])}) - len(
            vertices
        )
        chi = len(vertices) - e + len(ids)
        d = len(bad.intersection(ids))
        wt = b == nm == d == pinch == 0
        genus = (2 - chi) // 2 if wt and not wind and chi <= 2 and chi % 2 == 0 else None
        origin = tris[ids[0]][0]
        volume = None
        if wt and not wind:
            volume = math.fsum(dot(sub(tris[i][0], origin), normal(tris[i])) for i in ids) / 6
        result.append(
            (
                ids,
                dict(
                    V=len(vertices),
                    F=len(ids),
                    WT=wt,
                    NM=nm,
                    B=b,
                    g=genus,
                    chi=chi,
                    winding_edges=wind,
                    degenerate=d,
                    nonmanifold_vertex_fans=pinch,
                    volume_m3=volume,
                    flip=volume is not None and volume < 0,
                ),
            )
        )
    return len(all_fans), bad, sum(len(v) > 1 for v in all_fans.values()), result


def closest(a, b):
    """Minimum over vertex/face, vertex/edge, edge/face and interior edge pairs."""
    best = (math.inf, None, None)

    def update(p, q):
        nonlocal best
        d = math.dist(p, q)
        if d < best[0]:
            best = d, p, q

    for src, target, reverse in ((a, b, False), (b, a, True)):
        o = target[0]
        u, v, n = sub(target[1], o), sub(target[2], o), normal(target)
        nn = dot(n, n)

        def inside(point):
            delta = sub(point, o)
            x, y = dot(cross(delta, v), n) / nn, dot(cross(u, delta), n) / nn
            return min(x, y) >= -1e-12 and x + y <= 1 + 1e-12

        for p, e in edges(src):
            height = dot(sub(o, p), n)
            q = step(p, n, height / nn)
            if inside(q):
                update(q, p) if reverse else update(p, q)
            for start, w in edges(target):
                t = dot(sub(p, start), w) / dot(w, w)
                q = step(start, w, max(0, min(1, t)))
                update(q, p) if reverse else update(p, q)
            denom = dot(n, e)
            if denom and 0 <= height / denom <= 1:
                hit = step(p, e, height / denom)
                if inside(hit):
                    return 0.0, hit, hit
    for p, u in edges(a):
        for q, v in edges(b):
            w = sub(p, q)
            n = cross(u, v)
            den = dot(n, n)
            if den:
                s = (dot(u, v) * dot(v, w) - dot(v, v) * dot(u, w)) / den
                t = (dot(u, u) * dot(v, w) - dot(u, v) * dot(u, w)) / den
                if 0 <= s <= 1 and 0 <= t <= 1:
                    update(step(p, u, s), step(q, v, t))
    return best


def triangle_distances(a, b):
    return tuple(zip(*(closest(x, y) for x, y in zip(a, b, strict=True))))


def overlap(a, b, n):
    for tri in (a, b):
        for _, e in edges(tri):
            axis = cross(n, e)
            va, vb = [dot(p, axis) for p in a], [dot(p, axis) for p in b]
            width = min(max(va), max(vb)) - max(min(va), min(vb))
            if width <= OVERLAP_EPS * math.hypot(*axis):
                return False
    return True


@dataclass
class Face:
    tri: tuple
    name: str
    index: int
    shell: str
    partition: tuple
    double: bool

    def __post_init__(self):
        self.lo, self.hi = bounds(self.tri)
        v = normal(self.tri)
        self.normal = tuple(x / math.hypot(*v) for x in v)


def candidates(faces, limit):
    """Sweep the widest axis and reject disjoint boxes before triangle tests."""
    span = bounds(p for f in faces for p in f.tri)
    axis = max(range(3), key=lambda i: span[1][i] - span[0][i])
    active = []
    for b in sorted(faces, key=lambda f: f.lo[axis]):
        active = [a for a in active if a.hi[axis] + limit >= b.lo[axis]]
        for a in active:
            if a.shell == b.shell and a.partition == b.partition:
                continue
            if all(a.hi[i] + limit >= b.lo[i] and b.hi[i] + limit >= a.lo[i] for i in range(3)):
                yield a, b
        active.append(b)


def spatial_checks(report, faces, names, near, plane):
    best, groups = {}, defaultdict(list)
    if not faces or not max(near, plane):
        return
    order = {name: i for i, name in enumerate(dict.fromkeys(f.shell for f in faces))}
    for a, b in candidates(faces, max(near, plane) + EPS):
        if near and a.shell != b.shell:
            x, y = (a, b) if order[a.shell] < order[b.shell] else (b, a)
            key = x.shell, y.shell
            if key not in best or best[key][0] > CONTACT_EPS:
                d, p, q = closest(x.tri, y.tri)
                if key not in best or d < best[key][0]:
                    best[key] = d, [list(p), list(q)], [x.index, y.index]
        if not plane or a.partition == b.partition:
            continue
        facing = dot(a.normal, b.normal)
        if abs(facing) < PARALLEL_DOT:
            continue
        distance = max(abs(dot(sub(p, a.tri[0]), a.normal)) for p in b.tri)
        if distance >= plane or not overlap(a.tri, b.tri, a.normal):
            continue
        if facing < 0 and not (a.double or b.double):
            report["opposed_contacts"] += 1
            continue
        x, y = sorted((a, b), key=lambda f: (f.name, f.partition))
        groups[((x.name, x.partition), (y.name, y.partition))].append(
            dict(faces=[x.index, y.index], distance_mm=distance * 1000)
        )
    for pair, (d, points, indices) in sorted(
        best.items(), key=lambda item: tuple(order[name] for name in item[0])
    ):
        if CONTACT_EPS < d <= near:
            gap = dict(parts=list(pair), gap_mm=d * 1000, nearest_points_m=points, faces=indices)
            report["near_gaps"].append(gap)
            issue(report, "near_gap", **gap)

    def description(partition):
        mat, palette = partition
        return dict(
            material=names[mat],
            material_index=mat,
            vertex_rgba=[[v / 65535 for v in color] for color in palette],
        )

    for ((a, m), (b, n)), hits in sorted(groups.items()):
        finding = dict(
            parts=[a, b],
            materials=[description(m), description(n)],
            count=len(hits),
            min_distance_mm=min(h["distance_mm"] for h in hits),
            exact_count=sum(h["distance_mm"] <= CONTACT_EPS * 1000 for h in hits),
        )
        report["coplanar"].append(dict(**finding, faces=hits))
        issue(report, "coplanar", **finding)


def inspect(path, near_mm=12.0, plane_mm=15.0):
    require(all(math.isfinite(v) and v >= 0 for v in (near_mm, plane_mm)), "invalid thresholds")
    glb = GLB(path)
    report = dict(
        file=Path(path).name,
        errors=[],
        parts=[],
        near_gaps=[],
        coplanar=[],
        opposed_contacts=0,
        thresholds_mm=dict(near_gap=near_mm, coplanar=plane_mm),
        units="m",
    )
    names, partitions, faces = {}, set(), []
    for i, name, world, mesh in glb.instances():
        name = f"{name} [node {i}]"
        mirrored = dot(world[0], cross(world[1], world[2])) < 0
        tris, signatures, ranges = [], [], []
        unused = 0
        for j, prim in enumerate(mesh["primitives"]):
            vertices, indices, mat, colors = glb.triangles(prim)
            points = [tuple(dot(row, p) + row[3] for row in world[:3]) for p in vertices]
            require(all(math.isfinite(v) for p in points for v in p), f"{name}: NaN/Inf vertices")
            unused += len(vertices) - len({k for tri in indices for k in tri})
            ranges.append(
                dict(primitive=j, first_face=len(tris), face_count=len(indices), material_index=mat)
            )
            names[mat] = (
                (glb.materials[mat].get("name") or f"material_{mat}") if mat >= 0 else "default"
            )
            for a, b, c in indices:
                tris.append(
                    (points[a], points[c], points[b])
                    if mirrored
                    else (points[a], points[b], points[c])
                )
                signatures.append((mat, tuple(sorted((colors[a], colors[b], colors[c])))))
        require(tris, f"{name}: empty mesh")
        partitions.update(signatures)
        count, bad, pinch, shells = topology(tris)
        bbox = bounds(p for t in tris for p in t)
        part = dict(
            name=name,
            node=i,
            V=count,
            F=len(tris),
            WT=not pinch and all(s["WT"] for _, s in shells),
            components=len(shells),
            unused_vertices=unused,
            nonmanifold_vertices=pinch,
            bbox_m=bbox,
            size_m=list(sub(bbox[1], bbox[0])),
            primitive_ranges=ranges,
            materials=len({m for m, _ in signatures}),
            shells=[],
        )
        for key in ("NM", "B", "g", "flip", "winding_edges", "degenerate", "volume_m3"):
            vals = [s[key] for _, s in shells]
            part[key] = None if None in vals or (key == "g" and pinch) else sum(vals)
        if pinch:
            issue(report, "nonmanifold_vertices", part=name, count=pinch)
        for k, (ids, shell) in enumerate(shells, 1):
            label = name if len(shells) == 1 else f"{name}/shell{k}"
            part["shells"].append(dict(name=label, **shell))
            for key, code in [
                ("NM", "nonmanifold_edges"),
                ("B", "boundary_edges"),
                ("winding_edges", "inconsistent_winding"),
                ("degenerate", "degenerate_faces"),
                ("flip", "flipped_shell"),
            ]:
                if shell[key]:
                    issue(report, code, part=label, count=int(shell[key]))
            for idx in ids:
                if idx not in bad:
                    mat = signatures[idx][0]
                    double = mat >= 0 and glb.materials[mat].get("doubleSided", False)
                    faces.append(Face(tris[idx], name, idx, label, signatures[idx], double))
        report["parts"].append(part)
    require(report["parts"], "scene has no triangle meshes")
    bbox = bounds(p for part in report["parts"] for p in part["bbox_m"])
    size = list(sub(bbox[1], bbox[0]))
    report.update(
        bbox_m=bbox,
        size_m=size,
        size_mm=[v * 1000 for v in size],
        triangles=sum(p["F"] for p in report["parts"]),
        materials=len(names),
        color_material_partitions=len(partitions),
        structure="basic GLB checks passed",
    )
    spatial_checks(report, faces, names, near_mm / 1000, plane_mm / 1000)
    return report
