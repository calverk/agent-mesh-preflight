"""Offline glTF 2.0 binary mesh preflight. Coordinates and lengths in metres."""

import argparse
import json
import math
from pathlib import Path
import struct
import sys
import time

from mesh_common import SPEC
from mesh_portable import inspect, triangle_distances as triangle_distances


def text_report(report):
    lines = []
    for p in report["parts"]:
        bbox = (
            "["
            + ",".join("[" + ",".join(f"{v:.5g}" for v in corner) + "]" for corner in p["bbox_m"])
            + "]"
        )
        vol = f"{p['volume_m3']:.6g}" if p["volume_m3"] is not None else "?"
        lines.append(
            f"- {p['name']}: V={p['V']} F={p['F']} WT={'ok' if p['WT'] else 'FAIL'} NM={p['NM']} B={p['B']} g={p['g']} C={p['components']} flip={p['flip']} wind={p['winding_edges']} deg={p['degenerate']} vol={vol} bbox={bbox}"
        )
    for e in report["errors"]:
        code = e["code"]
        if code == "near_gap":
            points = " / ".join(
                "[" + ",".join(f"{v:.6g}" for v in point) + "]" for point in e["nearest_points_m"]
            )
            lines.append(
                f"error: near-gap {e['parts'][0]!r} / {e['parts'][1]!r} ({e['gap_mm']:.6g} mm at {points}); join or clear > {report['thresholds_mm']['near_gap']:g} mm"
            )
        elif code == "coplanar":
            a, b = e["materials"]
            a_name, b_name = a["material"], b["material"]
            if a["material_index"] == b["material_index"]:
                a_name += f"/RGBA={a['vertex_rgba'][0]}"
                b_name += f"/RGBA={b['vertex_rgba'][0]}"
            lines.append(
                f"error: coplanar {e['parts'][0]!r}/{a_name} vs {e['parts'][1]!r}/{b_name} (dist {e['min_distance_mm']:.6g} mm, count {e['count']}, exact {e['exact_count']})"
            )
        else:
            lines.append(
                f"error: {code} {e.get('part', '')} {e.get('count', e.get('message', ''))}"
            )
    lines.append(
        f"summary: parts={len(report['parts'])} F={report.get('triangles', 0)} materials={report.get('materials', 0)} near={len(report['near_gaps'])} coplanar={sum(c['count'] for c in report['coplanar'])} exact={sum(c['exact_count'] for c in report['coplanar'])} opposed={report['opposed_contacts']} errors={len(report['errors'])} elapsed={report['elapsed_ms']:.1f}ms"
    )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?")
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--fast", action="store_true", help="use the optional NumPy/SciPy backend")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--spec", action="store_true")
    modes.add_argument("--assembly-spec", metavar="JSON", help="check a declared assembly contract")
    parser.add_argument("--near-gap-mm", type=float, default=12.0)
    parser.add_argument("--coplanar-mm", type=float, default=15.0)
    args = parser.parse_args(argv)
    if args.spec:
        print(SPEC.strip())
        return 0
    if not args.file or not all(
        math.isfinite(v) and v >= 0 for v in (args.near_gap_mm, args.coplanar_mm)
    ):
        parser.error("GLB path and nonnegative finite thresholds required")
    if args.assembly_spec is not None:
        if args.fast or args.near_gap_mm != 12.0 or args.coplanar_mm != 15.0:
            parser.error("assembly checks use only the JSON rules and standard library")
        from mesh_assembly import inspect_assembly, render

        report = inspect_assembly(args.file, args.assembly_spec)
        print(
            json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
            if args.as_json
            else render(report)
        )
        return {"PASS": 0, "HELD": 1, "FAIL": 2}[report["status"]]
    start = time.perf_counter()
    try:
        run = inspect
        if args.fast:
            try:
                from mesh_fast import inspect as run
            except ImportError:
                parser.error("the --fast option requires the fast extra (NumPy and SciPy)")
        report = run(args.file, args.near_gap_mm, args.coplanar_mm)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        OverflowError,
        AttributeError,
        struct.error,
        RecursionError,
    ) as exc:
        report = dict(
            file=Path(args.file).name,
            parts=[],
            near_gaps=[],
            coplanar=[],
            opposed_contacts=0,
            errors=[
                dict(
                    code="invalid_glb",
                    message=exc.strerror if isinstance(exc, OSError) else str(exc),
                )
            ],
        )
    report["elapsed_ms"] = (time.perf_counter() - start) * 1000
    print(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
        if args.as_json
        else text_report(report)
    )
    return 2 if report["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
