# Python OpenSCAD Lofter

For modeling, follow the [Python OpenSCAD sweep guide](https://owebeeone.github.io/pythonopenscad/guides/curves/#extrude-an-analytic-path).
Python OpenSCAD calls Lofter internally. The examples here use the low-level
API from this source checkout.

`loft_rings` stitches closed profile rings into indexed side triangles. It ports
the constrained and unconstrained ring tessellation from AnchorSCAD Core
(`path_mesh.py` at `7c5f97a`), along with its scaled-copy matching shortcut from
`extrude.py`.

```python
from pythonopenscad_lofter import loft_rings

section = [(0, 0), (1, 0), (1, 1), (0, 1)]
mesh = loft_rings([[(x, y, z) for x, y in section] for z in (0, 1)])
```

Each ring is an ordered sequence of at least three placed XYZ vertices. Supply
corresponding winding on both rings and omit the repeated closing vertex. The
mesh concatenates the rings into `vertices` and indexes them with `faces`. Each
strip follows the first ring's boundary order and the opposite order on the
second ring. With counterclockwise XY rings and increasing Z, normals point
outward. Use `reverse=True` to reverse all triangles. Use `loop=True` with at least
three distinct layers for cyclic sweeps, omitting a duplicate seam layer.
An open sweep returns only its side triangles. The caller adds any end caps.

`match_rings` optionally supplies corresponding 2D or 3D outline coordinates
for the legacy geometry search, such as the contours before twist or rotation.
The per-ring vertex counts and order must agree with the placed rings.
`boundaries` optionally supplies one mapping per ring from feature keys to local
vertex indices. A key shared by adjacent rings requires a connecting edge.
Shared pairs must be unique and in matching cyclic order, including across a seam.
The lower-level `tesselate_between_paths` also accepts these pairs directly as
local `(first, second)` indices and returns faces with the given offsets.
If unconstrained range correction cycles, the port uses the ordered matcher
with the nearest pair as its starting connection.

## Source normals

Optionally supply a pure callback `corner_normals(layers, edge, corners)`:

- `layers` is the ordered pair of layer indices for this strip. Use it to choose
  the appropriate side of a crease at a layer transition.
- `edge` is `(layer, start_vertex)` for the triangle's single ring edge. The edge
  follows the original input ring order and wraps to vertex zero. Use it to
  select the source segment, including when a corner lies on the opposite ring.
- `corners` contains three `(layer, vertex)` pairs in final face winding, including
  the effect of `reverse`. Return three finite nonzero XYZ directions in this
  order, already transformed into the placed coordinate system and pointed
  toward the intended side. A corner entry of `None` means its normal is unknown.
  Returning `None` marks all three corners unknown.

For a square column, each wall has a constant outward normal. The shared
corner gets a different direction on each side of the crease.

```python
from pythonopenscad_lofter import loft_rings

def wall(layers, edge, corners):
    _, start = edge
    outward = [(0, -1, 0), (1, 0, 0), (0, 1, 0), (-1, 0, 0)]
    return [outward[start]] * 3

square = [(0, 0), (1, 0), (1, 1), (0, 1)]
rings = [[(x, y, z) for x, y in square] for z in (0, 1)]
mesh = loft_rings(rings, corner_normals=wall)
assert mesh.corner_normals.shape == (8, 3, 3)
```

Normals can differ at the same geometric vertex because the callback receives
each face's edge and strip. Lofter normalizes supplied directions and returns
them as `mesh.corner_normals` with shape `(face_count, 3, 3)`. Missing corner
entries use the placed triangle's unit face normal. When no callback is
supplied, the field is `None` and the legacy triangulation is used.

The callback may be called for candidate triangles as well as final triangles.
Lofter considers local diagonal flips that preserve the oriented strip and
required connections and produce nondegenerate triangles with consistent local
orientation. Where both choices have complete source normals, it favors the
higher mean signed alignment between the placed triangle normals and the six
corner directions. On ties, it favors the better minimum triangle quality
(normalized area over squared edge lengths). With incomplete normals, the
diagonal stays at its legacy choice. This is a local selection pass. For the side-only API, outline validation and cap triangulation belong to the
caller. Source-frame calculation and export also belong to the caller.

## Solid lofts with holes and islands

Use `loft_solid` to build a `manifold3d.Manifold` from layers containing several
closed contours. Each layer maps stable contour keys to local XY vertices.
The order of keys in the mappings may vary. The placement matrix stores
three XYZ columns `U`, `V`, and `origin` and places each point at
`origin + x * U + y * V`.

```python
from pythonopenscad_lofter import LoftLayer, loft_solid

contours = {
    "shell": [(0, 0), (10, 0), (10, 10), (0, 10)],
    "hole": [(2, 2), (8, 2), (8, 8), (2, 8)],
    "island": [(4, 4), (6, 4), (6, 6), (4, 6)],
}
solid = loft_solid([
    LoftLayer(contours, [[1, 0, 0], [0, 1, 0], [0, 0, z]])
    for z in (0, 3)
])
assert abs(solid.volume() - (100 - 36 + 4) * 3) < 1e-9
```

Contours must be simple and must be strictly nested or disjoint in every
layer. Keep each key's immediate parent and winding fixed across layers. Either
winding works for any contour. Depth determines whether a contour adds or cuts
material. Each even-depth contour is lofted as a solid and each of its immediate
holes is lofted as a cutter. Lofter subtracts those cutters before uniting the
resulting solids, including the islands. An optional `LoftLayer.boundaries`
mapping supplies the feature-to-index mappings from `loft_rings`, keyed by
contour.

Open sweeps cap both ends of each operand. For a closed rotational sweep,
set `loop=True` and omit a duplicate closing layer. Choose layer order or
`reverse=True` so the loft encloses positive volume. For example, a positive
rotation with local `(radius, height)` uses `reverse=True`. The layers must
describe an embedded sweep with no intersections between its placed strips,
including between contours. Nesting validation checks the supplied planar
sections. It cannot establish that sparsely sampled layers will stay disjoint
between sections.

The solid normal callback takes an additional first argument for the contour
key, as in `corner_normals(key, layers, edge, corners)`. Supply directions
pointing outward from each individual operand, including the hole volumes.
Manifold reverses cutter-wall normals toward the void as part of subtraction.
With a callback, `solid.to_mesh64()` exposes world-frame normals in
`vert_properties[:, 3:6]` for runs where `has_normals(run)` is true. Read these
directions through the property indices in `tri_verts`. The returned normals
already include the effect of subtraction. Caps use geometric normals and
keep separate property vertices at sharp wall-to-cap joins.
