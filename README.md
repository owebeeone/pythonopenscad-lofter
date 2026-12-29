# Python OpenSCAD Lofter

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
diagonal stays at its legacy choice. This is a local selection pass. Outline
validation, cap triangulation, source-frame calculation, and export belong to
the caller, including detection of intersecting profiles or sweep surfaces.
