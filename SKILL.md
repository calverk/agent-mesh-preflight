---
name: mesh-preflight
description: Offline GLB geometry screening after each static mesh export.
---
mesh_preflight.py FILE.glb [--json] [--near-gap-mm 12] [--coplanar-mm 15]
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
