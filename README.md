# agent-mesh-preflight

**Catch a detached handle, a missing face or a duplicated paint layer before rendering a GLB.** Give an export script or coding agent a short pass/fail result and the part names, face indices and nearest points needed to investigate it.

## Try it offline

From the checkout with Python 3.10 or later, install the CLI and generate a closed cube. No runtime packages are required.

```sh
python -m pip install .
agent-mesh-preflight --help
python benchmark.py --write clean
agent-mesh-preflight clean.glb
```

For a failing example, use `python benchmark.py --write gap && python mesh_preflight.py gap.glb --json`. The tab sits 5 mm away from the body. Expect one `near_gap` and exit 2. The generator creates a new file and refuses to overwrite an existing one.

| Command | Purpose |
| --- | --- |
| `python -m pip install .` | Install the CLI with no runtime dependencies |
| `agent-mesh-preflight model.glb --json` | Get all findings on stdout |
| `agent-mesh-preflight --spec` | Read the short [agent instructions](SKILL.md) |
| `python -m pip install ".[fast]"` | Add optional NumPy and SciPy for `--fast`, useful on larger meshes |
| `python -m pip install ".[test]"` | Add pytest, NumPy and SciPy to exercise both implementations |

## Read the topology result

Exit **0** means no findings under the chosen rules. Exit **2** indicates findings, an unreadable or unsupported file, or a usage error. The JSON report includes world-space coordinates in metres and clearances in millimetres. Face indices are zero-based within a node and follow the expanded triangle order across primitives. The `primitive_ranges` field links them back to the export. Exclude `elapsed_ms` when comparing repeat runs. Ties between nearest points may resolve differently across implementations.

- **Topology** checks boundary and non-manifold edges, pinched vertices, winding, inward shells and degenerate triangles. Each node has a bounding box, signed volume where defined and genus for suitable closed shells.
- **Near gaps** use the minimum triangle distance per disconnected shell pair. The default `--near-gap-mm 12` flags gaps above 0.003 mm and up to 12 mm inclusive. Contact anywhere in the pair suppresses that pair's gap finding.
- **Surface overlap** checks nearly parallel triangles with different material or quantized vertex-color palettes. They must overlap in projection and sit strictly below `--coplanar-mm 15`. Opposing single-sided faces count separately. A double-sided face enables checks in both directions.

Set either threshold to zero to disable that check. Choose thresholds for the actual assembly. Review intentional clearances before changing geometry.

## Check a declared assembly (0.2.0)

Run the topology check above first. For a separate assembly report run
`agent-mesh-preflight model.glb --assembly-spec assembly.json --json`.
This mode runs offline with the standard library. The existing `--spec` prints
the topology instructions. The optional `--fast` backend is for topology only.

For example, a tab may touch its body or sit up to 5 mm away. It must stay
at least 20 mm from a guard. Save the following contract as `assembly.json`.

```json
{
  "entity_count": 3,
  "required": ["Body", "Tab", "Guard"],
  "whitelist": ["Body", "Tab", "Guard"],
  "contacts": [
    {"pair": ["Tab", "Body"], "threshold_m": 0.005, "allow_penetration": false}
  ],
  "clearances": [{"pair": ["Tab", "Guard"], "threshold_m": 0.02}],
  "elevations": [{"entity": "Tab", "axis": 1, "expected_m": 0.35, "tolerance_m": 0.01}],
  "zones": [{"entity": "Tab", "axes": [0, 2], "center_m": [1.1, 0.35, 0.35], "tolerance_m": 0.05}]
}
```

Use unique active mesh node names (fallbacks are mesh name, then `node_INDEX`).
Coordinates are world metres. Axes 0, 1 and 2 are X, Y and Z. Declare only the
rules you need. An empty contract, duplicate keys, unknown fields, malformed
rules and unreadable geometry fail explicitly.

- **Inventory** compares `entity_count` with the number of active mesh instances.
  Entries in `required` and names referenced by rules must exist. Only an explicit
  complete `whitelist` enables `unexpected_entity`. List a name in `required` too
  if its absence should fail.
- **Contact** checks the minimum triangle surface distance. Omitted or true
  `allow_penetration` permits overlap and tests the gap only. Set it to **false**
  for a solid check. A crossing or interior overlap raises `penetration_violation`.
  Full enclosure raises `embedded` even inside the gap tolerance. A part can
  have both a gap and enclosure. A shared external face alone is legal.
- **Clearance** requires a positive minimum separation. Intersections and enclosed
  shells violate clearance. Disjoint bounding boxes can rule out containment.
  BVHs prune triangle pairs without convexifying the model. Each query returns
  a measured minimum with faces and witness points within the threshold, or
  `distance_m: null` and a lower bound beyond it. Trees and solid checks are
  reused per mesh index and composed world matrix within a single scene.
- **Placement** uses the world bounding box. Elevation checks the center on
  the given axis (default Y). Add `side` 0 or 1 to check its minimum or maximum.
  A zone bounds the center's Euclidean distance from `center_m` on the selected
  axes (default all three). `dimensions` takes `axis`, `expected_m`, `tolerance_m`
  and optionally `entity` for the span of one entity or the whole scene.
  `end_alignments` takes `pair`, two direction vectors in `axes`, two endpoint
  indices in `sides` (0 minimum, 1 maximum), and `tolerance_m`. It compares
  the means of unique vertices within 0.1 mm of each projected end. Use only
  on matching planar ends with comparable tessellation.

Assembly exit **0** means PASS, **1** means HELD,
and **2** means FAIL or a usage error. FAIL takes precedence. Review both
`errors` and `held`. A missing input to a rule, degenerate pair geometry,
or an unresolved solid check is recorded. An open, non-manifold, inward or
inconsistently oriented operand cannot certify containment. A strict
transverse triangle crossing can still fail on an open surface.

### Verification limits

Tests cover rigid boxes, zero-gap contact, 2–7.5 mm crossings, 0–5 mm
shallow burial, deeper burial, disconnected shells, open surfaces and
transformed instances. The checker uses floating-point triangle tests,
a 0.003 mm surface band and signed ray crossings with a solid-angle fallback.
Treat features near numerical tolerances, near-tangent intersections, coincident
edges, self-intersecting shells and extreme coordinate scales with care.
The result covers only declared relationships. General intersection volume,
penetration depth, containment in open meshes, flexible parts, automatic
relationship inference and engineering approval are outside its scope.

## Benchmark & Known Limitations

### Example report

Run `python -S benchmark.py` for seven checks using six generated scenes. Compare the result with [benchmark.json](docs/benchmark.json) or open the [offline illustrated report](docs/demo-report.html). Run `python -m unittest discover -s . -p test_unittest.py -v` for the standard-library smoke tests. Run `python -m pytest -q` after installing the test extra for the full suite. All fixtures are synthetic and generated locally.

### Offshore assembly calibration

Local testing on ten static non-convex offshore platform GLBs covered 320 attachment contact relationships and 300 clearance relationships. All ten normal scenes passed the surface-based rules. With strict no-penetration enabled, three passed and seven were HELD (zero FAIL) because some operands could not certify solid containment. On ten mixed scenes, eight failed, one passed and one was held; all nine seeded fault triples (platform, part, diagnostic) were located. This tested explicit assembly contracts.

An independent Blender 5.2.4 check of eleven known offsets of a 15 mm attachment at a hollow tube matched all eleven expected no-penetration outcomes: external contact and 2/5 mm gaps, 2/5/7.5 mm crossings, and five full or shallow embedded cases. Blender surface BVH overlap and separate inside/boundary tests were used as evidence.

On the tested macOS arm64 host, Python 3.11.9 evaluated the largest normal platform in 0.797 s (mixed variant 0.800 s). In a same-version cache experiment on the normal scene, clearing the per-scene BVH, degeneration and closure caches before each pair took 6.841 s; two cached runs took 0.830 and 0.789 s. This is a scene-specific measurement, roughly 0.8 s per run for that platform. Other models and hardware can have different times. The calibration meshes are separate from the synthetic fixtures in this repository.

### Supported inputs

The CLI reads static glTF 2.0 binary meshes in the selected scene, including triangle lists, strips, fans, node transforms and mirrored instances. It welds identical positions within each node. It rejects unsupported required extensions, external buffers, compressed geometry, skins, morph targets and GPU instancing. It reads the base pose only.

### Known limitations

A clean topology result does not establish solid containment, absence of intersections, visual quality, engineering suitability or complete glTF conformance. Sorting vertex colors may merge different gradients. Very thin triangles can be numerically sensitive. Large dense meshes can be slow with the standard library backend. Runtime and memory bounds on arbitrary inputs are unverified.

[MIT](LICENSE) © 2026 [Calverk](https://calverk.com)

## About Calverk

[Calverk](https://calverk.com) develops offline engineering preflight tools. For batch case preprocessing automation, project-specific rules or private CI gates, contact [contact@calverk.com](mailto:contact@calverk.com).

### Related assets and custom engineering

Calverk uses this tool to screen geometry in its own offshore and industrial 3D asset workflow. Representative published assets are listed below. A check depends on the selected rules and assembly contract.

- [Offshore Oil Wind and Marine Fleet 13 Models PBR](https://www.cgtrader.com/3d-models/industrial/other/offshore-oil-wind-and-marine-fleet-13-models-pbr)
- [15 MW Floating Offshore Wind Turbine](https://www.cgtrader.com/3d-models/industrial/industrial-machine/15-mw-floating-offshore-wind-turbine)
- [Four-Leg Offshore Jacket Platform Cranes And Helideck](https://www.cgtrader.com/3d-models/industrial/industrial-machine/four-leg-offshore-jacket-platform-cranes-and-helideck)

### Related open-source tools

- [fastfarm-preflight](https://github.com/calverk/fastfarm-preflight) — FAST.Farm grid, time-step, wind-window and reference-chain checks.
- [hydrodyn-check](https://github.com/calverk/hydrodyn-check) — OpenFAST HydroDyn, SeaState and single-body WAMIT input checks.
