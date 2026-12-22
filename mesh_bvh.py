"""Scene-local, lazy world-space geometry for static assembly rules."""

from functools import cached_property
from math import atan2, dist, fsum, hypot, inf, isfinite, pi

from mesh_common import CONTACT_EPS, EPS, require
from mesh_portable import GLB, bounds, closest, cross, dot, normal, overlap, step, sub, topology


def box_gap(a, b):
    lo, hi = a
    low, high = b
    return hypot(
        max(0, lo[0] - high[0], low[0] - hi[0]),
        max(0, lo[1] - high[1], low[1] - hi[1]),
        max(0, lo[2] - high[2], low[2] - hi[2]),
    )


class Tree:
    """Median subdivision. Children materialize only on paths visited by a query."""

    def __init__(self, boxes, ids, box=None):
        self.boxes = boxes
        self.ids = ids
        self.box = box or (
            [min(boxes[i][0][k] for i in ids) for k in range(3)],
            [max(boxes[i][1][k] for i in ids) for k in range(3)],
        )

    @cached_property
    def children(self):
        axis = max(range(3), key=sub(self.box[1], self.box[0]).__getitem__)
        boxes = self.boxes
        ids = sorted(self.ids, key=lambda i: boxes[i][0][axis] + boxes[i][1][axis])
        mid = len(ids) // 2
        return Tree(boxes, ids[:mid]), Tree(boxes, ids[mid:])


class Entity:
    def __init__(self, glb, mesh, world, name):
        self.tris = []
        mirrored = dot(world[0], cross(world[1], world[2])) < 0
        for prim in mesh["primitives"]:
            vertices, faces, _, _ = glb.triangles(prim)
            p = [tuple(dot(row, v) + row[3] for row in world[:3]) for v in vertices]
            require(all(isfinite(x) for v in p for x in v), f"{name}: NaN/Inf vertices")
            self.tris.extend(
                (p[a], p[c], p[b]) if mirrored else (p[a], p[b], p[c]) for a, b, c in faces
            )
        require(self.tris, f"{name}: empty mesh")
        self.vertices = tuple(dict.fromkeys(p for t in self.tris for p in t))
        self.box = bounds(self.vertices)

    @cached_property
    def tree(self):
        return Tree([bounds(t) for t in self.tris], range(len(self.tris)), self.box)

    @cached_property
    def degenerate(self):
        for tri in self.tris:
            n = normal(tri)
            longest = max(dist(tri[i - 1], tri[i]) for i in range(3))
            if not isfinite(dot(n, n)) or hypot(*n) <= longest * longest * 1e-12:
                return True
        return False

    @cached_property
    def solid(self):
        # Reject inconsistent edge use before allocating the full fan graph
        # on large open assemblies. Passing this filter is never sufficient.
        if len(self.tris) > 4096:
            edges = set()
            for t in self.tris:
                for i in range(3):
                    key = t[i - 1], t[i]
                    if key in edges:
                        return None
                    edges.add(key)
            if any((v, u) not in edges for u, v in edges):
                return None
            del edges
        _, bad, pinch, shells = topology(self.tris)
        if (
            bad
            or pinch
            or not all(s["WT"] and not s["winding_edges"] and s["volume_m3"] > 0 for _, s in shells)
        ):
            return None
        return [self.tris[ids[0]][0] for ids, _ in shells]


def load(path):
    glb = GLB(path)
    entities, cache = {}, {}
    for i, name, world, mesh in glb.instances():
        require(
            isinstance(name, str) and name.strip() and name not in entities,
            f"invalid or duplicate entity {name!r}",
        )
        key = glb.doc["nodes"][i]["mesh"], tuple(map(tuple, world))
        if key not in cache:
            cache[key] = Entity(glb, mesh, world, name)
        entities[name] = cache[key]
    require(entities, "empty scene")
    return entities


def pairs(a, b, limit):
    """Prune with a shrinking upper bound, retaining ties at the threshold."""
    pending = [(a, b)]
    while pending:
        x, y = pending.pop()
        radius = limit() + EPS
        if box_gap(x.box, y.box) > radius:
            continue
        if max(len(x.ids), len(y.ids)) <= 6:
            for i in x.ids:
                for j in y.ids:
                    if box_gap(x.boxes[i], y.boxes[j]) <= radius:
                        yield i, j
        elif len(x.ids) >= len(y.ids):
            pending.extend((c, y) for c in x.children)
        else:
            pending.extend((x, c) for c in y.children)


def measure(a, b, threshold):
    best, witness = inf, {}
    if box_gap(a.box, b.box) <= threshold + EPS:
        for i, j in pairs(a.tree, b.tree, lambda: min(best, threshold)):
            d, p, q = closest(a.tris[i], b.tris[j])
            if d < best:
                best, witness = d, dict(faces=[i, j], nearest_points_m=[p, q])
                if best == 0:
                    break
    if best <= threshold + EPS:
        return dict(distance_m=best, **witness)
    return dict(distance_m=None, lower_bound_m=threshold)


def unit(v):
    length = hypot(*v)
    return tuple(x / length for x in v)


def section(t, heights, direction):
    # Project the two triangle/plane cut endpoints onto their common line.
    values = []
    for i, h in enumerate(heights):
        prev = heights[i - 1]
        if h == 0:
            values.append(dot(t[i], direction))
        elif h * prev < 0:
            p = step(t[i], sub(t[i - 1], t[i]), h / (h - prev))
            values.append(dot(p, direction))
    return min(values), max(values)


def crossing(a, b):
    """Strict transverse intersection. A shared edge or a coplanar patch is insufficient."""
    na, nb = unit(normal(a)), unit(normal(b))
    ha = [dot(sub(p, b[0]), nb) for p in a]
    hb = [dot(sub(p, a[0]), na) for p in b]
    if any(min(h) >= -CONTACT_EPS or max(h) <= CONTACT_EPS for h in (ha, hb)):
        return False
    direction = cross(na, nb)
    if not hypot(*direction):
        return False
    direction = unit(direction)
    x, y = section(a, ha, direction)
    u, v = section(b, hb, direction)
    return min(y, v) - max(x, u) > CONTACT_EPS


def on_surface(point, target):
    stack = [target.tree]
    while stack:
        node = stack.pop()
        if box_gap((point, point), node.box) > CONTACT_EPS:
            continue
        if len(node.ids) > 6:
            stack.extend(node.children)
            continue
        for i in node.ids:
            tri = target.tris[i]
            n = unit(normal(tri))
            if abs(dot(sub(point, tri[0]), n)) <= CONTACT_EPS and all(
                dot(cross(unit(sub(tri[k], tri[k - 1])), sub(point, tri[k - 1])), n) >= -CONTACT_EPS
                for k in range(3)
            ):
                return True
    return False


def ray_winding(p, target):
    """Signed +X crossings. Projected edge hits fall back to solid angles."""
    total = 0
    stack = [target.tree]
    while stack:
        node = stack.pop()
        lo, hi = node.box
        if hi[0] < p[0] or not lo[1] <= p[1] <= hi[1] or not lo[2] <= p[2] <= hi[2]:
            continue
        if len(node.ids) > 6:
            stack.extend(node.children)
            continue
        for i in node.ids:
            t = target.tris[i]
            n = normal(t)
            if abs(n[0]) < 1e-12 * hypot(*n):
                continue
            if dot(n, sub(t[0], p)) / n[0] <= 0:
                continue
            bary = [cross(sub(t[k - 1], p), sub(t[k], p))[0] / n[0] for k in range(3)]
            if min(bary) < -1e-10:
                continue
            if min(bary) <= 1e-10:
                return None
            total += 1 if n[0] > 0 else -1
    return total


def point_state(p, target):
    """Classify strict interior using oriented solid angles, with a separate boundary band."""
    if box_gap((p, p), target.box) > CONTACT_EPS:
        return "outside"
    if on_surface(p, target):
        return "boundary"

    count = ray_winding(p, target)
    if count in (0, 1):
        return "inside" if count else "outside"

    def angle(t):
        a, b, c = (sub(v, p) for v in t)
        x, y, z = hypot(*a), hypot(*b), hypot(*c)
        return atan2(dot(a, cross(b, c)), x * y * z + dot(a, b) * z + dot(b, c) * x + dot(c, a) * y)

    winding = fsum(map(angle, target.tris)) / (2 * pi)
    if abs(winding) < 1e-5:
        return "outside"
    return "inside" if abs(winding - 1) < 1e-5 else "unknown"


def interference(a, b, measurement):
    """Return evidence independently of the contractual gap test."""
    if box_gap(a.box, b.box) > CONTACT_EPS:
        return None, {}
    distance = measurement["distance_m"]
    touching = (
        distance <= CONTACT_EPS
        if distance is not None
        else measurement["lower_bound_m"] < CONTACT_EPS
    )
    same_side = None
    if touching:
        for i, j in pairs(a.tree, b.tree, lambda: CONTACT_EPS):
            x, y = a.tris[i], b.tris[j]
            if crossing(x, y):
                return "penetration_violation", dict(crossing_faces=[i, j])
            # Aligned overlapping boxes can have no strictly interior vertices.
            n = unit(normal(x))
            if (
                dot(n, unit(normal(y))) > 1 - 1e-12
                and all(abs(dot(n, sub(v, x[0]))) <= EPS for v in y)
                and overlap(x, y, n)
            ):
                same_side = [i, j]
    if not a.solid or not b.solid:
        return "containment_undetermined", {}
    for side, (src, dst) in enumerate(((a, b), (b, a))):
        # One point per connected shell suffices only for disjoint surfaces.
        points = src.vertices if touching else src.solid
        states = {point_state(p, dst) for p in points}
        if "inside" in states:
            code = (
                "embedded"
                if "outside" not in states and "unknown" not in states
                else "penetration_violation"
            )
            return code, dict(source_index=side, vertex_states=sorted(states))
        if "unknown" in states:
            return "containment_undetermined", {}
        # Edge loops can sit on both contact planes, leaving no interior vertex.
        if touching:
            for i, triangle in enumerate(src.tris):
                centroid = tuple(sum(axis) / 3 for axis in zip(*triangle))
                state = point_state(centroid, dst)
                if state == "inside":
                    return "penetration_violation", dict(source_index=side, interior_face=i)
                if state == "unknown":
                    return "containment_undetermined", {}
    if same_side:
        return "penetration_violation", dict(coincident_faces=same_side)
    return None, {}
