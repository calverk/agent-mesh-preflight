"""Explicit, static, world-space assembly contracts. All distances in metres."""

import json
import math
from pathlib import Path
import struct

from mesh_bvh import interference, load, measure, unit
from mesh_common import EPS, require
from mesh_portable import bounds, dot


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def name(x):
    return isinstance(x, str) and bool(x.strip())


def vector(x):
    return isinstance(x, list) and len(x) == 3 and all(map(number, x))


def axes(x):
    return (
        isinstance(x, list)
        and bool(x)
        and all(type(i) is int and i in range(3) for i in x)
        and len(set(x)) == len(x)
    )


def validate(s):
    fields = {
        "dimensions": ("axis expected_m tolerance_m", "entity"),
        "elevations": ("entity expected_m tolerance_m", "axis side"),
        "zones": ("entity center_m tolerance_m", "axes"),
        "end_alignments": ("pair axes sides tolerance_m", ""),
        "contacts": ("pair threshold_m", "allow_penetration"),
        "clearances": ("pair threshold_m", ""),
    }
    require(
        isinstance(s, dict)
        and not (s.keys() - fields.keys() - {"required", "whitelist", "entity_count"}),
        "unknown assembly field",
    )
    if "entity_count" in s:
        require(type(s["entity_count"]) is int and s["entity_count"] > 0, "invalid entity_count")
    for key in ("required", "whitelist"):
        v = s.get(key, [])
        require(
            isinstance(v, list) and all(map(name, v)) and len(v) == len(set(v)), f"invalid {key}"
        )
    if "whitelist" in s:
        require(
            s["whitelist"] and set(s.get("required", [])) <= set(s["whitelist"]),
            "inconsistent whitelist",
        )
    require(any(s.values()), "empty contract")
    for group, (required, optional) in fields.items():
        rules = s.get(group, [])
        require(isinstance(rules, list), f"{group} must be an array")
        keys = set(required.split())
        for r in rules:
            require(
                isinstance(r, dict) and keys <= r.keys() <= keys.union(optional.split()),
                f"missing or unknown {group} fields",
            )
            if "entity" in r:
                require(name(r["entity"]), "invalid entity")
            if "pair" in r:
                p = r["pair"]
                require(
                    isinstance(p, list) and len(p) == 2 and all(map(name, p)) and p[0] != p[1],
                    "invalid pair",
                )
            for key in ("threshold_m", "tolerance_m", "expected_m"):
                if key in r:
                    x = r[key]
                    require(number(x) and (key == "expected_m" or x >= 0), f"invalid {key}")
            if group == "clearances":
                require(r["threshold_m"] > EPS, "clearance must exceed numeric epsilon")
            if "axis" in r:
                require(axes([r["axis"]]), "invalid axis")
            if "side" in r:
                require(type(r["side"]) is int and r["side"] in (0, 1), "invalid side")
            if "allow_penetration" in r:
                require(type(r["allow_penetration"]) is bool, "invalid allow_penetration")
            if group == "zones":
                require(vector(r["center_m"]) and axes(r.get("axes", [0, 1, 2])), "invalid zone")
            if group == "end_alignments":
                for key in ("axes", "sides"):
                    require(isinstance(r[key], list) and len(r[key]) == 2, f"invalid {key}")
                require(
                    all(vector(a) and 0 < math.hypot(*a) < math.inf for a in r["axes"])
                    and all(type(i) is int and i in (0, 1) for i in r["sides"]),
                    "invalid end alignment",
                )


def unique_object(pairs):
    result = {}
    for k, v in pairs:
        require(k not in result, f"duplicate JSON key {k}")
        result[k] = v
    return result


def end_center(e, axis, side):
    d = unit(axis)
    positions = [dot(p, d) for p in e.vertices]
    edge = (min, max)[side](positions)
    end = [p for p, v in zip(e.vertices, positions) if abs(v - edge) <= 0.0001]
    if len(end) >= 3:
        return [math.fsum(col) / len(end) for col in zip(*end)]


def evaluate(e, s, out):
    def check(ok, code, **details):
        out["checks"].append(dict(code=code, passed=ok, **details))
        if not ok:
            out["errors"].append(dict(code=code, **details))

    def hold(code, **details):
        out["held"].append(dict(code=code, **details))

    if "entity_count" in s:
        check(
            len(e) == s["entity_count"], "entity_count", actual=len(e), expected=s["entity_count"]
        )
    required = dict.fromkeys(s.get("required", []))
    for group in ("dimensions", "elevations", "zones", "contacts", "clearances", "end_alignments"):
        for r in s.get(group, []):
            if "entity" in r:
                required[r["entity"]] = None
            required.update(dict.fromkeys(r.get("pair", [])))
    for key in required:
        check(key in e, "missing_entity", entity=key)
    if "whitelist" in s:
        for key in sorted(e.keys() - set(s["whitelist"])):
            check(False, "unexpected_entity", entity=key)
    scene = bounds(p for entity in e.values() for p in entity.box)
    for group in ("dimensions", "elevations", "zones"):
        for r in s.get(group, []):
            key = r.get("entity")
            if key and key not in e:
                hold("missing_rule_entity", **r)
                continue
            box = e[key].box if key else scene
            center = [(x + y) / 2 for x, y in zip(*box)]
            axis = r.get("axis", 1)
            if group == "zones":
                delta = math.hypot(
                    *(center[i] - r["center_m"][i] for i in r.get("axes", [0, 1, 2]))
                )
                check(
                    delta <= r["tolerance_m"] + EPS,
                    "anchor_zone",
                    actual_center_m=center,
                    distance_m=delta,
                    **r,
                )
            else:
                value = (
                    box[1][axis] - box[0][axis]
                    if group == "dimensions"
                    else (box[r["side"]][axis] if "side" in r else center[axis])
                )
                check(
                    abs(value - r["expected_m"]) <= r["tolerance_m"] + EPS,
                    group[:-1],
                    actual_m=value,
                    **r,
                )

    for group in ("end_alignments", "contacts", "clearances"):
        for r in s.get(group, []):
            if any(key not in e for key in r["pair"]):
                hold("missing_pair_entity", **r)
                continue
            a, b = (e[k] for k in r["pair"])
            if group == "end_alignments":
                centers = [end_center(*args) for args in zip((a, b), r["axes"], r["sides"])]
                if None in centers:
                    hold("end_undetermined", **r)
                    continue
                d = math.dist(*centers)
                check(
                    d <= r["tolerance_m"] + EPS,
                    "end_alignment",
                    centers_m=centers,
                    distance_m=d,
                    **r,
                )
                continue
            if a.degenerate or b.degenerate:
                hold("degenerate_geometry", **r)
                continue
            limit = r["threshold_m"]
            m = measure(a, b, limit)
            distance = m["distance_m"]
            contact = group == "contacts"
            if contact:
                check(distance is not None, "contact_gap", **r, **m)
                if r.get("allow_penetration", True):
                    continue
            elif distance is not None and distance < limit - EPS:
                check(False, "clearance_violation", **r, **m)
                continue
            code, evidence = interference(a, b, m)
            if contact and code is None and (not a.solid or not b.solid):
                code = "containment_undetermined"
            if code == "containment_undetermined":
                hold(code, **r, **m)
            elif contact:
                check(code is None, code or "penetration_violation", **r, **m, **evidence)
            else:
                check(code is None, "clearance_violation", interference=code, **r, **m, **evidence)
    out["cache"] = dict(
        geometries=len(set(e.values())),
        bvh_builds=sum("tree" in vars(v) for v in set(e.values())),
        solid_checks=sum("solid" in vars(v) for v in set(e.values())),
    )


def inspect_assembly(path, spec):
    out = dict(file=Path(path).name, checks=[], errors=[], held=[], units="m")
    try:
        if isinstance(spec, (str, Path)):
            spec = json.loads(
                Path(spec).read_text(encoding="utf-8"), object_pairs_hook=unique_object
            )
        validate(spec)
        evaluate(load(path), spec, out)
        json.dumps(out, allow_nan=False)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        ArithmeticError,
        AttributeError,
        struct.error,
        RecursionError,
    ) as exc:
        out.update(checks=[], held=[], errors=[dict(code="invalid_glb_or_check", message=str(exc))])
    out["status"] = "FAIL" if out["errors"] else "HELD" if out["held"] else "PASS"
    return out


def render(report):
    lines = [f"{report['file']} {report['status']}"]
    for group in ("errors", "held"):
        for row in report[group]:
            lines.append(f"{group}: {json.dumps(row,ensure_ascii=False)}")
    return "\n".join(lines)
