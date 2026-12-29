import numpy as np
import pytest

from pythonopenscad_lofter import LoftLayer, loft_solid


def rectangle(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def layer(contours, z):
    return LoftLayer(contours, [[1, 0, 0], [0, 1, 0], [0, 0, z]])


def test_nested_cuts_then_islands_and_disconnected_exterior():
    contours = {
        "island hole": rectangle(4, 4, 6, 6),
        "separate": rectangle(12, 0, 14, 2),
        "shell": rectangle(0, 0, 10, 10),
        "island": rectangle(3, 3, 7, 7),
        "hole": rectangle(2, 2, 8, 8)[::-1],
    }
    solid = loft_solid([layer(contours, 0), layer(dict(reversed(list(contours.items()))), 2)])
    assert solid.volume() == pytest.approx(2 * (100 - 36 + 16 - 4 + 4))
    assert sorted(part.volume() for part in solid.decompose()) == pytest.approx([8, 24, 128])
    assert solid.slice(1).num_contour() == 5


def test_booleans_preserve_analytic_wall_normals_and_reverse_cutters():
    theta = np.arange(12) * (2 * np.pi / 12)
    circle = np.column_stack((np.cos(theta), np.sin(theta)))
    contours = {"shell": 8 * circle, "hole": 6 * circle[::-1],
                "island": 4 * circle, "island hole": 2 * circle}

    def normal(key, layers, edge, corners):
        return [(*contours[key][vertex], 0) for _, vertex in corners]

    result = loft_solid([layer(contours, 0), layer(contours, 2)], corner_normals=normal)
    mesh = result.to_mesh64()
    assert all(mesh.has_normals(i) for i in range(len(mesh.run_flags)))
    assert sum(mesh.backside(i) for i in range(len(mesh.run_flags))) == 2
    properties = mesh.vert_properties[mesh.tri_verts]
    points = properties[:, :, :3]
    recorded = properties[:, :, 3:6]
    a, b, c = points.transpose(1, 0, 2)
    face = np.cross(b - a, c - a)
    face /= np.linalg.norm(face, axis=1, keepdims=True)
    walls = np.abs(face[:, 2]) < 1e-10
    radius = np.linalg.norm(points[:, :, :2], axis=2)
    for r, sign in ((8, 1), (6, -1), (4, 1), (2, -1)):
        rows = walls & np.all(np.isclose(radius, r), axis=1)
        assert np.count_nonzero(rows) == 24
        want = points[rows].copy() * (sign / r)
        want[:, :, 2] = 0
        np.testing.assert_allclose(recorded[rows], want, atol=1e-12)
        assert np.min(np.sum(recorded[rows] * face[rows, None], axis=2)) > .9
        assert np.max(np.linalg.norm(recorded[rows] - face[rows, None], axis=2)) > .2
    np.testing.assert_allclose(recorded[~walls], np.repeat(face[~walls, None], 3, axis=1), atol=1e-12)


@pytest.mark.parametrize(("edit", "error"), [
    (lambda c: c.pop("hole"), "keys change"),
    (lambda c: c.update(hole=rectangle(21, 1, 23, 3)), "changes parent"),
    (lambda c: c.update(hole=rectangle(0, 1, 3, 3)), "touch or cross"),
    (lambda c: c.update(hole=rectangle(-1, 1, 3, 3)), "touch or cross"),
    (lambda c: c.update(hole=c["hole"][::-1]), "changes winding"),
    (lambda c: c.update(hole=[(1, 1), (3, 3), (1, 3), (3, 1)]), "simple polygon"),
])
def test_fixed_topology_rejects_unsupported_changes(edit, error):
    first = {"one": rectangle(0, 0, 10, 10), "two": rectangle(20, 0, 30, 10),
             "hole": rectangle(1, 1, 3, 3)}
    last = first.copy()
    edit(last)
    with pytest.raises(ValueError, match=error):
        loft_solid([layer(first, 0), layer(last, 2)])


@pytest.mark.parametrize("loop", [False, True])
def test_rotational_sweeps_use_local_nesting(loop):
    contours = {"shell": rectangle(2, 0, 6, 4), "hole": rectangle(3, 1, 5, 3)}
    angles = np.arange(4 if loop else 2) * np.pi / 2
    layers = [LoftLayer(contours, [[np.cos(t), 0, 0], [np.sin(t), 0, 0], [0, 1, 0]])
              for t in angles]
    solid = loft_solid(layers, loop=loop, reverse=True)
    # Each quadrant's chordal sweep has volume (area * mean radius * sin(90°)).
    assert solid.volume() == pytest.approx((4 if loop else 1) * (16 - 4) * 4)


def test_solid_caps_a_contour_with_unequal_sampling():
    lower = {"shell": rectangle(0, 0, 4, 4)}
    upper = {"shell": [(0, 0), (2, 0), (4, 0), (4, 4), (0, 4)]}
    volume = loft_solid([layer(lower, 0), layer(upper, 2)]).volume()
    assert volume == pytest.approx(32)
