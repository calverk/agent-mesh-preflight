"""Optional vectorized implementation of the same GLB checks."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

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


class GLB(Container):
    identity = staticmethod(lambda: np.eye(4))

    @staticmethod
    def compose(parent, node):
        return parent @ transform(node)

    DTYPES = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}

    def read_view(self, index, offset, count, width, dtype, use_stride=True):
        view = indexed(self.doc.get("bufferViews", []), index, "bufferView")
        start = view.get("byteOffset", 0) + offset
        item_size = width * dtype.itemsize
        stride = view.get("byteStride", item_size) if use_stride else item_size
        require(
            type(offset) is int
            and offset >= 0
            and start % dtype.itemsize == 0
            and offset % dtype.itemsize == 0,
            "unaligned accessor",
        )
        require(
            type(stride) is int and stride >= item_size and stride % dtype.itemsize == 0,
            "invalid accessor stride",
        )
        require(
            offset + (count - 1) * stride + item_size <= view["byteLength"],
            "accessor exceeds bufferView",
        )
        return np.ndarray(
            (count, width),
            dtype=dtype,
            buffer=self.bin,
            offset=start,
            strides=(stride, dtype.itemsize),
        ).copy()

    def accessor(self, index):
        if index in self.cache:
            return self.cache[index]
        a = indexed(self.doc.get("accessors", []), index, "accessor")
        dtype = np.dtype(self.DTYPES[a["componentType"]])
        width = self.WIDTHS[a["type"]]
        count = a["count"]
        require(type(count) is int and count > 0, "invalid accessor count")
        if "bufferView" in a:
            values = self.read_view(a["bufferView"], a.get("byteOffset", 0), count, width, dtype)
        else:
            require("sparse" in a and not a.get("byteOffset"), "accessor has no data")
            values = np.zeros((count, width), dtype=dtype)
        if "sparse" in a:
            sparse = a["sparse"]
            n = sparse["count"]
            require(type(n) is int and 0 < n <= count, "invalid sparse count")
            ii, vv = sparse["indices"], sparse["values"]
            require(ii["componentType"] in (5121, 5123, 5125), "invalid sparse index type")
            ids = (
                self.read_view(
                    ii["bufferView"],
                    ii.get("byteOffset", 0),
                    n,
                    1,
                    np.dtype(self.DTYPES[ii["componentType"]]),
                    False,
                )
                .ravel()
                .astype(np.int64)
            )
            require(ids[-1] < count and np.all(np.diff(ids) > 0), "invalid sparse indices")
            values[ids] = self.read_view(
                vv["bufferView"], vv.get("byteOffset", 0), n, width, dtype, False
            )
        if a.get("normalized"):
            require(a["componentType"] in (5120, 5121, 5122, 5123), "invalid normalized accessor")
            values = np.maximum(values.astype(float) / np.iinfo(dtype).max, -1.0)
        self.cache[index] = values
        return values

    def triangles(self, prim):
        require(not prim.get("targets"), "morph targets unsupported")
        require(
            not any(
                k in prim.get("extensions", {})
                for k in ("KHR_draco_mesh_compression", "EXT_meshopt_compression")
            ),
            "compressed geometry unsupported",
        )
        attrs = prim["attributes"]
        position = indexed(self.doc["accessors"], attrs["POSITION"], "POSITION accessor")
        require(
            position["type"] == "VEC3"
            and position["componentType"] == 5126
            and not position.get("normalized"),
            "POSITION must be float VEC3",
        )
        points = self.accessor(attrs["POSITION"]).astype(float)
        for semantic, idx in attrs.items():
            a = indexed(self.doc["accessors"], idx, semantic)
            require(a["count"] == len(points), f"{semantic} count differs from POSITION")
        if "indices" in prim:
            a = indexed(self.doc["accessors"], prim["indices"], "indices accessor")
            require(
                a["type"] == "SCALAR"
                and a["componentType"] in (5121, 5123, 5125)
                and not a.get("normalized"),
                "invalid index accessor",
            )
            ids = self.accessor(prim["indices"]).ravel().astype(np.int64)
        else:
            ids = np.arange(len(points))
        require(
            len(ids) >= 3 and ids.min() >= 0 and ids.max() < len(points),
            "indices out of bounds or empty primitive",
        )
        mode = prim.get("mode", 4)
        if mode == 4:
            require(len(ids) % 3 == 0, "triangle index count not divisible by three")
            faces = ids.reshape(-1, 3).copy()
        elif mode == 5:
            faces = np.stack((ids[:-2], ids[1:-1], ids[2:]), axis=1)
            faces[1::2] = faces[1::2, [1, 0, 2]]
        elif mode == 6:
            faces = np.stack((np.full(len(ids) - 2, ids[0]), ids[1:-1], ids[2:]), axis=1)
        else:
            raise InvalidGLB(f"unsupported primitive mode {mode}")
        material = prim.get("material", -1)
        if "material" in prim:
            indexed(self.materials, material, "material")
        colors = np.ones((len(faces), 3, 4))
        if "COLOR_0" in attrs:
            a = indexed(self.doc["accessors"], attrs["COLOR_0"], "COLOR_0 accessor")
            require(
                a["type"] in ("VEC3", "VEC4")
                and (
                    a["componentType"] == 5126
                    or (a["componentType"] in (5121, 5123) and a.get("normalized"))
                ),
                "invalid COLOR_0 type",
            )
            c = self.accessor(attrs["COLOR_0"])
            require(np.isfinite(c).all() and np.all((c >= 0) & (c <= 1)), "invalid COLOR_0 values")
            colors[:, :, : c.shape[1]] = c[faces]
        return points, faces, material, colors


def transform(node):
    if "matrix" in node:
        require(
            not any(key in node for key in ("translation", "rotation", "scale")),
            "matrix and TRS coexist",
        )
        matrix = np.asarray(node["matrix"], float).reshape(4, 4).T
    else:
        t = np.asarray(node.get("translation", [0, 0, 0]), float).reshape(3)
        s = np.asarray(node.get("scale", [1, 1, 1]), float).reshape(3)
        q = np.asarray(node.get("rotation", [0, 0, 0, 1]), float).reshape(4)
        require(abs(np.linalg.norm(q) - 1) < 1e-4, "non-unit rotation quaternion")
        x, y, z, w = q / np.linalg.norm(q)
        rotation = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        matrix = np.eye(4)
        matrix[:3, :3] = rotation * s
        matrix[:3, 3] = t
    require(
        np.isfinite(matrix).all() and np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-12, rtol=0),
        "invalid affine transform",
    )
    require(np.linalg.det(matrix[:3, :3]) != 0, "singular transform")
    return matrix


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def norm2(a):
    return dot(a, a)


def bounds(points):
    return [points.min(axis=0).tolist(), points.max(axis=0).tolist()]


def topology(points, faces):
    """Weld exact render seams; connect faces by full shared undirected edges."""
    used, local = np.unique(faces, return_inverse=True)
    vertices, inv = np.unique(points[used], axis=0, return_inverse=True)
    f = inv[local].reshape(-1, 3)
    triangles = vertices[f]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    longest2 = np.max(norm2(np.roll(triangles, -1, axis=1) - triangles), axis=1)
    degenerate = norm2(cross) <= (longest2 * 1e-12) ** 2
    edges = np.stack((f, np.roll(f, -1, axis=1)), axis=-1).reshape(-1, 2)
    signs = np.where(edges[:, 0] < edges[:, 1], 1, -1)
    undirected = np.sort(edges, axis=1)
    unique_edges, inv_edge, counts = np.unique(
        undirected, axis=0, return_inverse=True, return_counts=True
    )
    inv_edge = inv_edge.ravel()
    owner = np.repeat(np.arange(len(f)), 3)
    first = np.full(len(counts), len(f))
    np.minimum.at(first, inv_edge, owner)
    graph = coo_matrix((np.ones(len(owner)), (owner, first[inv_edge])), shape=(len(f), len(f)))
    n, labels = connected_components(graph, directed=False)
    e_label = labels[first]
    winding = (counts == 2) & (np.abs(np.bincount(inv_edge, weights=signs)) == 2)
    # The link of a manifold vertex is a single cycle (closed) or path (boundary).
    # Join face-corners at each endpoint of every two-face edge, then count fans.
    order = np.argsort(inv_edge, kind="stable")
    starts = np.cumsum(counts) - counts
    shared = starts[counts == 2]
    e1, e2 = order[shared], order[shared + 1]
    end1 = e1 // 3 * 3 + (e1 + 1) % 3
    end2 = e2 // 3 * 3 + (e2 + 1) % 3
    same_direction = edges[e1, 0] == edges[e2, 0]
    link_a = np.concatenate((e1, end1))
    link_b = np.concatenate(
        (np.where(same_direction, e2, end2), np.where(same_direction, end2, e2))
    )
    corner_graph = coo_matrix(
        (np.ones(len(link_a)), (link_a, link_b)), shape=(3 * len(f), 3 * len(f))
    )
    _, fans = connected_components(corner_graph, directed=False)
    vl = np.unique(np.column_stack((f.ravel(), fans)), axis=0)
    pinch = int(np.count_nonzero(np.bincount(vl[:, 0], minlength=len(vertices)) > 1))
    result = []
    for i in range(n):
        ids = np.flatnonzero(labels == i)
        edge_mask = e_label == i
        c = counts[edge_mask]
        b, nm, wind = int(np.sum(c == 1)), int(np.sum(c > 2)), int(np.sum(winding[edge_mask]))
        v = len(np.unique(f[ids]))
        chi = v - len(c) + len(ids)
        d = int(degenerate[ids].sum())
        local_fans = np.unique(
            np.column_stack((f[ids].ravel(), fans.reshape(-1, 3)[ids].ravel())), axis=0
        )
        local_pinch = len(local_fans) - len(np.unique(local_fans[:, 0]))
        wt = b == nm == d == local_pinch == 0
        genus = (2 - chi) // 2 if wt and not wind and chi <= 2 and chi % 2 == 0 else None
        tri = triangles[ids] - triangles[ids[0], 0]
        volume = (
            float(dot(tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6)
            if wt and not wind
            else None
        )
        result.append(
            (
                ids,
                dict(
                    V=v,
                    F=len(ids),
                    WT=wt,
                    NM=nm,
                    B=b,
                    g=genus,
                    chi=chi,
                    winding_edges=wind,
                    degenerate=d,
                    nonmanifold_vertex_fans=local_pinch,
                    volume_m3=volume,
                    flip=bool(wt and not wind and volume < 0),
                ),
            )
        )
    return len(vertices), triangles, degenerate, pinch, result


@dataclass
class Tree:
    lo: np.ndarray
    hi: np.ndarray
    material: int
    ids: np.ndarray | None = None
    children: tuple | None = None


def build_tree(ids, lo, hi, labels):
    low, high = lo[ids].min(axis=0), hi[ids].max(axis=0)
    material = int(labels[ids[0]]) if np.all(labels[ids] == labels[ids[0]]) else -1
    if len(ids) <= 24:
        return Tree(low, high, material, ids)
    centers = (lo[ids] + hi[ids]) * 0.5
    axis = np.argmax(np.ptp(centers, axis=0))
    order = np.argpartition(centers[:, axis], len(ids) // 2)
    a, b = np.array_split(ids[order], 2)
    return Tree(
        low, high, material, children=(build_tree(a, lo, hi, labels), build_tree(b, lo, hi, labels))
    )


def box_distance2(lo1, hi1, lo2, hi2):
    return norm2(np.maximum(np.maximum(lo1 - hi2, lo2 - hi1), 0))


def candidate_pairs(a, b, lo, hi, labels, limit, different=False, same=False):
    """BVH traversal with conservative box distance pruning; no sampling."""
    limit2 = (limit + EPS) ** 2
    stack = [(a, b, same)]
    while stack:
        a, b, same = stack.pop()
        if different and a.material >= 0 and a.material == b.material:
            continue
        if box_distance2(a.lo, a.hi, b.lo, b.hi) > limit2:
            continue
        if a.ids is not None and b.ids is not None:
            if same:
                aa, bb = np.triu_indices(len(a.ids), 1)
                i, j = a.ids[aa], a.ids[bb]
            else:
                i, j = np.repeat(a.ids, len(b.ids)), np.tile(b.ids, len(a.ids))
            keep = box_distance2(lo[i], hi[i], lo[j], hi[j]) <= limit2
            if different:
                keep &= labels[i] != labels[j]
            if np.any(keep):
                yield i[keep], j[keep]
        elif same:
            left, right = a.children
            stack.extend(((left, left, True), (left, right, False), (right, right, True)))
        elif b.ids is not None or (a.ids is None and np.sum(a.hi - a.lo) >= np.sum(b.hi - b.lo)):
            stack.extend((child, b, False) for child in a.children)
        else:
            stack.extend((a, child, False) for child in b.children)


def batches(pairs, size=8192):
    left, right, count = [], [], 0
    for i, j in pairs:
        left.append(i)
        right.append(j)
        count += len(i)
        if count >= size:
            yield np.concatenate(left), np.concatenate(right)
            left, right, count = [], [], 0
    if count:
        yield np.concatenate(left), np.concatenate(right)


def triangle_distances(a, b):
    """Exact closest points: vertex/face, edge/edge, and edge/face intersection."""
    n = len(a)
    best = np.full(n, np.inf)
    pa, pb = np.zeros((n, 3)), np.zeros((n, 3))

    def update(p, q, allowed=True):
        dist = norm2(p - q)
        keep = (dist < best) & allowed
        best[keep], pa[keep], pb[keep] = dist[keep], p[keep], q[keep]

    def project(p, t):
        u, v = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        normal = np.cross(u, v)
        nn = norm2(normal)
        projected = p - normal * (dot(p - t[:, 0], normal) / nn)[:, None]
        delta = projected - t[:, 0]
        alpha = dot(np.cross(delta, v), normal) / nn
        beta = dot(np.cross(u, delta), normal) / nn
        return projected, (alpha >= -1e-12) & (beta >= -1e-12) & (alpha + beta <= 1 + 1e-12)

    for source, target, reverse in ((a, b, False), (b, a, True)):
        normal = np.cross(target[:, 1] - target[:, 0], target[:, 2] - target[:, 0])
        for k in range(3):
            p = source[:, k]
            q, inside = project(p, target)
            update(q, p, inside) if reverse else update(p, q, inside)
            for j in range(3):
                start = target[:, j]
                edge = target[:, (j + 1) % 3] - start
                closest = start + edge * np.clip(dot(p - start, edge) / norm2(edge), 0, 1)[:, None]
                update(closest, p) if reverse else update(p, closest)
            edge = source[:, (k + 1) % 3] - p
            denom = dot(edge, normal)
            fraction = np.divide(
                dot(target[:, 0] - p, normal), denom, out=np.zeros(n), where=denom != 0
            )
            hit = p + edge * fraction[:, None]
            _, inside = project(hit, target)
            update(hit, hit, (denom != 0) & (fraction >= 0) & (fraction <= 1) & inside)
    for i in range(3):
        p, u = a[:, i], a[:, (i + 1) % 3] - a[:, i]
        for j in range(3):
            q, v = b[:, j], b[:, (j + 1) % 3] - b[:, j]
            w = p - q
            uu, vv, uv = norm2(u), norm2(v), dot(u, v)
            uw, vw = dot(u, w), dot(v, w)
            denom = norm2(np.cross(u, v))
            valid = denom > 0
            s = np.divide(uv * vw - vv * uw, denom, out=np.zeros(n), where=valid)
            t = np.divide(uu * vw - uv * uw, denom, out=np.zeros(n), where=valid)
            update(
                p + u * s[:, None],
                q + v * t[:, None],
                valid & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1),
            )
    return np.sqrt(best), pa, pb


def near_gaps(tris, lo, hi, labels, trees, limit, face_local):
    """Batch candidates across shell pairs to amortize exact distance arithmetic."""
    if not trees:
        return
    comp_lo = np.asarray([tree.lo for _, tree in trees])
    comp_hi = np.asarray([tree.hi for _, tree in trees])
    pairs, best, nearest = [], [], []
    pending_i, pending_j, pending_pair = [], [], []
    count = 0

    def flush():
        nonlocal count
        if not count:
            return
        i, j, group = map(np.concatenate, (pending_i, pending_j, pending_pair))
        pending_i.clear()
        pending_j.clear()
        pending_pair.clear()
        count = 0
        # A single contact proves the minimum for the shell pair is zero.
        active = np.asarray(best)[group] > CONTACT_EPS
        i, j, group = i[active], j[active], group[active]
        if not len(i):
            return
        distance, p, q = triangle_distances(tris[i], tris[j])
        order = np.lexsort((distance, group))
        first = order[np.r_[True, np.diff(group[order]) != 0]]
        for k in first:
            g = group[k]
            if distance[k] < best[g]:
                best[g] = distance[k]
                nearest[g] = ([p[k].tolist(), q[k].tolist()], [face_local[i[k]], face_local[j[k]]])

    for k, (name, tree) in enumerate(trees):
        candidates = (
            np.flatnonzero(
                box_distance2(tree.lo, tree.hi, comp_lo[k + 1 :], comp_hi[k + 1 :])
                <= (limit + EPS) ** 2
            )
            + k
            + 1
        )
        for j in candidates:
            other, target = trees[j]
            group = len(pairs)
            pairs.append([name, other])
            best.append(np.inf)
            nearest.append(None)
            for ii, jj in candidate_pairs(tree, target, lo, hi, labels, limit):
                pending_i.append(ii)
                pending_j.append(jj)
                pending_pair.append(np.full(len(ii), group, dtype=int))
                count += len(ii)
                if count >= 8192:
                    flush()
                    if best[group] <= CONTACT_EPS:
                        break
    flush()
    for pair, distance, points in zip(pairs, best, nearest):
        if CONTACT_EPS < distance <= limit:
            yield dict(
                parts=pair,
                gap_mm=float(distance * 1000),
                nearest_points_m=points[0],
                faces=points[1],
            )


def overlap(a, b, normal):
    """Strict positive-area overlap of triangle projections (2D SAT)."""
    # Use coordinates relative to triangle A to preserve precision at large translations.
    b = b - a[:, :1]
    a = a - a[:, :1]
    keep = np.ones(len(a), dtype=bool)
    for t in (a, b):
        for k in range(3):
            axis = np.cross(normal, t[:, (k + 1) % 3] - t[:, k])
            length = np.sqrt(norm2(axis))
            axis = np.divide(
                axis, length[:, None], out=np.zeros_like(axis), where=length[:, None] > 0
            )
            ap = np.einsum("nki,ni->nk", a, axis)
            bp = np.einsum("nki,ni->nk", b, axis)
            keep &= (
                np.minimum(ap.max(axis=1), bp.max(axis=1))
                - np.maximum(ap.min(axis=1), bp.min(axis=1))
                > OVERLAP_EPS
            )
    return keep


def inspect(path, near_mm=12.0, plane_mm=15.0):
    require(all(np.isfinite(v) and v >= 0 for v in (near_mm, plane_mm)), "invalid thresholds")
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
    glb = GLB(path)
    triangles, valid, signatures, face_parts, face_local = [], [], [], [], []
    components = []
    all_points = []
    material_names = {}
    for i, name, world, mesh in glb.instances():
        name = f"{name} [node {i}]"
        vertices, faces, mats, colors = [], [], [], []
        offset = 0
        face_offset = 0
        primitive_ranges = []
        for prim in mesh["primitives"]:
            v, f, material, color = glb.triangles(prim)
            v = v @ world[:3, :3].T + world[:3, 3]
            bad = int(np.count_nonzero(~np.isfinite(v).all(axis=1)))
            require(not bad, f"{name}: {bad} NaN/Inf vertices")
            if np.linalg.det(world[:3, :3]) < 0:
                f = f[:, [0, 2, 1]]
            vertices.append(v)
            faces.append(f + offset)
            mats.append(np.full(len(f), material))
            colors.append(color)
            primitive_ranges.append(
                dict(
                    primitive=len(primitive_ranges),
                    first_face=face_offset,
                    face_count=len(f),
                    material_index=material,
                )
            )
            offset += len(v)
            face_offset += len(f)
        require(bool(faces), f"{name}: empty mesh")
        v, f = np.concatenate(vertices), np.concatenate(faces)
        v_count, tri, degenerate, pinch, shells = topology(v, f)
        material = np.concatenate(mats)
        color = np.concatenate(colors)
        quantized = np.rint(color * 65535).astype(int)
        order = np.lexsort(tuple(quantized[:, :, k] for k in (3, 2, 1, 0)), axis=1)
        palette = np.take_along_axis(quantized, order[:, :, None], axis=1)
        sig = np.column_stack((material, palette.reshape(len(f), 12)))
        start = len(face_parts)
        part = dict(
            name=name,
            node=i,
            V=v_count,
            F=len(f),
            WT=not pinch and all(s["WT"] for _, s in shells),
            NM=sum(s["NM"] for _, s in shells),
            B=sum(s["B"] for _, s in shells),
            g=sum(s["g"] for _, s in shells)
            if not pinch and all(s["g"] is not None for _, s in shells)
            else None,
            components=len(shells),
            flip=sum(s["flip"] for _, s in shells),
            winding_edges=sum(s["winding_edges"] for _, s in shells),
            degenerate=int(degenerate.sum()),
            nonmanifold_vertices=pinch,
            unused_vertices=len(v) - len(np.unique(f)),
            bbox_m=bounds(tri.reshape(-1, 3)),
            volume_m3=sum(s["volume_m3"] for _, s in shells)
            if all(s["volume_m3"] is not None for _, s in shells)
            else None,
            materials=len(np.unique(material)),
            primitive_ranges=primitive_ranges,
            shells=[],
        )
        part["size_m"] = (np.asarray(part["bbox_m"][1]) - part["bbox_m"][0]).tolist()
        if pinch:
            issue(report, "nonmanifold_vertices", part=name, count=pinch)
        for k, (ids, shell) in enumerate(shells):
            shell_name = name if len(shells) == 1 else f"{name}/shell{k + 1}"
            part["shells"].append(dict(name=shell_name, **shell))
            for key, code in [
                ("NM", "nonmanifold_edges"),
                ("B", "boundary_edges"),
                ("winding_edges", "inconsistent_winding"),
                ("degenerate", "degenerate_faces"),
                ("flip", "flipped_shell"),
            ]:
                if shell[key]:
                    issue(report, code, part=shell_name, count=int(shell[key]))
            usable = ids[~degenerate[ids]]
            if len(usable):
                components.append((shell_name, usable + start))
        report["parts"].append(part)
        triangles.append(tri)
        valid.append(~degenerate)
        signatures.append(sig)
        face_parts.extend([name] * len(f))
        face_local.extend(range(len(f)))
        all_points.append(tri.reshape(-1, 3))
        for mat in np.unique(material):
            label = glb.materials[mat].get("name") or f"material_{mat}" if mat >= 0 else "default"
            material_names[int(mat)] = label
    require(bool(triangles), "scene has no triangle meshes")
    tris = np.concatenate(triangles)
    valid = np.concatenate(valid)
    sig = np.concatenate(signatures)
    distinct, labels = np.unique(sig, axis=0, return_inverse=True)
    labels = labels.ravel()
    lo, hi = tris.min(axis=1), tris.max(axis=1)
    report["bbox_m"] = bounds(np.concatenate(all_points))
    report["size_m"] = (np.asarray(report["bbox_m"][1]) - report["bbox_m"][0]).tolist()
    report["size_mm"] = (np.asarray(report["size_m"]) * 1000).tolist()
    report["triangles"] = len(tris)
    report["materials"] = len(material_names)
    report["color_material_partitions"] = len(distinct)
    report["structure"] = "basic GLB checks passed"
    if not np.any(valid):
        return report
    # Near-gap: per disconnected shell (also across separately named mesh nodes).
    if near_mm > 0:
        trees = [(name, build_tree(ids, lo, hi, labels)) for name, ids in components]
        for gap in near_gaps(tris, lo, hi, labels, trees, near_mm / 1000, face_local):
            report["near_gaps"].append(gap)
            issue(report, "near_gap", **gap)
    # Parallel-slab findings. Compare material + sorted face-corner RGBA palette.
    if plane_mm > 0 and len(distinct) > 1:
        limit = plane_mm / 1000
        normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        length = np.sqrt(norm2(normal))
        normal = np.divide(
            normal, length[:, None], out=np.zeros_like(normal), where=length[:, None] > 0
        )
        root = build_tree(np.flatnonzero(valid), lo, hi, labels)
        double = np.array(
            [bool(glb.materials[m].get("doubleSided")) if m >= 0 else False for m in sig[:, 0]]
        )
        groups = defaultdict(list)
        for i, j in batches(candidate_pairs(root, root, lo, hi, labels, limit, True, True)):
            facing = dot(normal[i], normal[j])
            keep = np.abs(facing) >= PARALLEL_DOT
            i, j, facing = i[keep], j[keep], facing[keep]
            if not len(i):
                continue
            distances = np.abs(np.einsum("nki,ni->nk", tris[j] - tris[i, :1], normal[i]))
            separation = distances.max(axis=1)
            keep = separation < limit
            i, j, facing, separation = i[keep], j[keep], facing[keep], separation[keep]
            if not len(i):
                continue
            keep = overlap(tris[i], tris[j], normal[i])
            i, j, facing, separation = i[keep], j[keep], facing[keep], separation[keep]
            contact = (facing < 0) & ~double[i] & ~double[j]
            report["opposed_contacts"] += int(contact.sum())
            for x, y, d in zip(i[~contact], j[~contact], separation[~contact]):
                a, b = (face_parts[x], int(labels[x])), (face_parts[y], int(labels[y]))
                if b < a:
                    a, b, x, y = b, a, y, x
                groups[(a, b)].append(
                    dict(faces=[face_local[x], face_local[y]], distance_mm=float(d * 1000))
                )
        for (a, b), hits in sorted(groups.items()):

            def description(label):
                row = distinct[label]
                return dict(
                    material=material_names[int(row[0])],
                    material_index=int(row[0]),
                    vertex_rgba=(row[1:].reshape(3, 4) / 65535).tolist(),
                )

            found = dict(
                parts=[a[0], b[0]],
                materials=[description(a[1]), description(b[1])],
                count=len(hits),
                min_distance_mm=min(h["distance_mm"] for h in hits),
                exact_count=sum(h["distance_mm"] <= CONTACT_EPS * 1000 for h in hits),
                faces=hits,
            )
            report["coplanar"].append(found)
            issue(report, "coplanar", **{k: v for k, v in found.items() if k != "faces"})
    return report
