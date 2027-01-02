import math
import numpy as np
import pytest

from pythonopenscad_lofter import loft_rings, tesselate_between_paths
from test_path_mesh_boundaries import ring


def edges(faces):
    return {edge for a, b, c in faces for edge in ((a, b), (b, c), (c, a))}


def face_normals(mesh):
    a, b, c = mesh.vertices[mesh.faces].transpose(1, 0, 2)
    vectors = np.cross(b - a, c - a)
    return vectors / np.linalg.norm(vectors, axis=1)[:, None]


def twisted_rectangle():
    outline = np.array([[-1., -.5], [1., -.5], [1., .5], [-1., .5]])
    rate = -.8

    def rotation(t):
        c, s = np.cos(t * rate), np.sin(t * rate)
        return np.array([[c, -s], [s, c]])

    rings = [np.column_stack((outline @ rotation(t).T, np.full(4, t))) for t in (0, 1)]

    def source(layers, edge, corners):
        assert layers == (0, 1)
        _, start = edge
        tangent = outline[(start + 1) % 4] - outline[start]
        vectors = []
        for layer, vertex in corners:
            matrix = rotation(layer)
            x, y = matrix @ outline[vertex]
            vectors.append(np.cross(np.r_[matrix @ tangent, 0.], [-rate * y, rate * x, 1.]))
        return vectors

    return rings, [outline, outline], source


def test_twist_prefers_diagonal_aligned_with_placed_source_normals():
    rings, outlines, source = twisted_rectangle()
    legacy = loft_rings(rings, match_rings=outlines)
    mesh = loft_rings(rings, match_rings=outlines, corner_normals=source)
    assert (1, 4) in edges(legacy.faces)
    assert (1, 4) not in edges(mesh.faces)
    assert {(0, 5), (5, 0)} <= edges(mesh.faces)
    np.testing.assert_array_equal(mesh.vertices, np.concatenate(rings))

    def patch_agreement(candidate):
        rows = np.all(np.isin(candidate.faces, [0, 1, 4, 5]), axis=1)
        corners = [tuple(divmod(vertex, 4) for vertex in face) for face in candidate.faces[rows]]
        supplied = np.array([source((0, 1), (0, 0), triangle) for triangle in corners])
        analytic = supplied / np.linalg.norm(supplied, axis=2, keepdims=True)
        return np.mean(np.sum(face_normals(candidate)[rows, None] * analytic, axis=2))

    assert patch_agreement(mesh) > patch_agreement(legacy) + .04


def test_partial_normals_keep_geometry_and_use_face_normal_only_at_missing_corners():
    rings, outlines, source = twisted_rectangle()
    legacy = loft_rings(rings, match_rings=outlines)

    def partial(layers, edge, corners):
        _, b, c = source(layers, edge, corners)
        return None, b, c

    mesh = loft_rings(rings, match_rings=outlines, corner_normals=partial)
    assert legacy.corner_normals is None
    np.testing.assert_array_equal(mesh.faces, legacy.faces)
    np.testing.assert_allclose(mesh.corner_normals[:, 0], face_normals(mesh))
    np.testing.assert_allclose(np.linalg.norm(mesh.corner_normals, axis=2), 1)
    assert np.any(np.abs(mesh.corner_normals[:, 1] - face_normals(mesh)) > .01)


def test_required_cross_edge_survives_favorable_flip():
    rings, outlines, source = twisted_rectangle()
    # Pin the legacy diagonal without requiring a second edge at either endpoint.
    pins = [{"diagonal": 1, "opposite": 3}, {"diagonal": 0, "opposite": 3}]
    mesh = loft_rings(rings, match_rings=outlines, boundaries=pins, corner_normals=source)
    assert {(1, 4), (4, 1), (3, 7), (7, 3)} <= edges(mesh.faces)
    assert len(edges(mesh.faces)) == 3 * len(mesh.faces)


def test_concave_patch_rejects_a_diagonal_outside_its_boundary():
    rings = [
        [(0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0)],
        [(1, 0, .5), (2, 0, 2), (2, 1, 2), (0, 1, 2)],
    ]
    outline = [point[:2] for point in rings[0]]
    seen = []

    def source(layers, edge, corners):
        seen.append(set(corners))
        return [(0, -1, 0)] * 3

    mesh = loft_rings(rings, match_rings=[outline] * 2, corner_normals=source)
    assert {(1, 4), (4, 1)} <= edges(mesh.faces)
    assert (0, 5) not in edges(mesh.faces)
    # The invalid candidate does not reach the source-normal scorer.
    assert not any({(0, 0), (1, 1)} <= face <= {(0, 0), (0, 1), (1, 0), (1, 1)}
                   for face in seen)


def test_unconstrained_unequal_rings_use_legacy_tessellation():
    outlines = [ring(8), 1.2 * ring(13, .1)]
    rings = [np.column_stack((outline, np.full(len(outline), z))) for z, outline in enumerate(outlines)]
    mesh = loft_rings(rings, match_rings=outlines)
    np.testing.assert_array_equal(mesh.faces, tesselate_between_paths(outlines[0], 0, outlines[1], 8))
    assert len(mesh.faces) == 21
    assert len(edges(mesh.faces)) == 63


@pytest.mark.parametrize("reverse", [False, True])
def test_sharp_corner_and_layer_normals_share_geometry(reverse):
    outline = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    rings = [np.column_stack((outline, np.full(4, z))) for z in range(3)]
    sign = -1 if reverse else 1

    def source(layers, edge, corners):
        _, start = edge
        dx, dy = outline[(start + 1) % 4] - outline[start]
        return [(sign * dy, -sign * dx, layers[0])] * 3

    mesh = loft_rings(rings, match_rings=[outline] * 3, reverse=reverse, corner_normals=source)
    vectors = mesh.corner_normals[mesh.faces == 4]
    divisor = np.sqrt(5)
    expected = [(0., -sign, 0.), (-sign, 0., 0.),
                (0., -2 * sign / divisor, 1 / divisor), (-2 * sign / divisor, 0., 1 / divisor)]
    assert {tuple(v) for v in vectors} == set(expected)
    assert np.all(np.sum(mesh.corner_normals * face_normals(mesh)[:, None], axis=2) > 0)


def test_rotational_loop_closes_last_strip_with_ordered_source_layers():
    outline = np.array([[2, 0], [3, 0], [3, 1], [2, 1]])
    x, y = outline.T
    angles = np.pi / 2 * np.arange(4)
    rings = [np.column_stack((x * np.cos(t), x * np.sin(t), y)) for t in angles]
    calls = set()

    def missing(layers, edge, corners):
        calls.add(layers)
        return None

    pins = [{i: i for i in range(4)} for _ in rings]
    mesh = loft_rings(rings, match_rings=[outline] * 4, loop=True, reverse=True,
                      boundaries=pins, corner_normals=missing)
    directed = edges(mesh.faces)
    assert len(mesh.faces) == 32
    assert len(directed) == 96
    assert all((b, a) in directed for a, b in directed)
    assert all((12 + i, i) in directed for i in range(4))
    assert calls == {(0, 1), (1, 2), (2, 3), (3, 0)}


def test_unequal_ring_range_cycle_falls_back_to_an_ordered_strip():
    outlines = [ring(3), ring(20, .2)]
    rings = [np.column_stack((outline, np.full(len(outline), z))) for z, outline in enumerate(outlines)]
    mesh = loft_rings(rings, match_rings=outlines)
    directed = edges(mesh.faces)
    assert len(mesh.faces) == 23
    assert len(directed) == 69
    assert {(i, (i + 1) % 3) for i in range(3)} <= directed
    assert {(3 + (j + 1) % 20, 3 + j) for j in range(20)} <= directed


def test_planar_patch_uses_triangle_quality_when_normal_alignment_ties():
    outline = np.array([[0, 0], [2, 0], [2, 1], [0, 1]])
    lower = np.column_stack((outline, np.zeros(4)))
    upper = lower + [-1, 0, 1]

    def source(layers, edge, corners):
        if edge[1] == 0:
            return [(0, -1, 0)] * 3
        return None

    mesh = loft_rings([lower, upper], match_rings=[outline] * 2, corner_normals=source)
    assert {(0, 5), (5, 0)} <= edges(mesh.faces)
    assert (1, 4) not in edges(mesh.faces)


@pytest.mark.parametrize("loop", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("missing", [0, .1, 1])
def test_batched_strips_match_the_general_route(monkeypatch, loop, reverse, missing):
    rng = np.random.default_rng(3)
    size, count = 11, 4
    rings = []
    for layer in range(count):
        flat = ring(size, .2 * layer) * rng.uniform(.8, 1.2, (size, 1))
        angle = 2 * np.pi * layer / count
        across = np.array([np.cos(angle), 0, np.sin(angle)]) if loop else np.array([1., 0, 0])
        center = 5 * across if loop else np.array([0, 0, layer])
        rings.append(center + flat[:, :1] * across + flat[:, 1:] * [0, 1, 0])
    shifts = [0, 3, 10, 5]
    rings = [np.roll(points, shift, axis=0) for points, shift in zip(rings, shifts)]
    pins = [{i: (i + shift) % size for i in range(size)} for shift in shifts]
    normals = rng.normal(size=(count, size, 3))
    absent = rng.random((count, size)) < missing

    def source(layers, edge, corners):
        return [None if absent[corner] else normals[corner] for corner in corners]

    def build(corner_normals):
        return loft_rings(rings, boundaries=pins, loop=loop, reverse=reverse, corner_normals=corner_normals)

    batched, plain = build(source), build(None)
    monkeypatch.setattr("pythonopenscad_lofter._loft._quad_strip", lambda *args: None)
    general = build(source)
    np.testing.assert_array_equal(batched.faces, general.faces)
    np.testing.assert_allclose(batched.corner_normals, general.corner_normals, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(plain.faces, build(None).faces)
    if missing < 1:
        assert not np.array_equal(batched.faces, plain.faces)  # Some diagonals changed.


def test_source_normals_become_unit_vectors_at_any_size_and_must_be_usable():
    square = np.array([[0., 0.], [4., 0.], [4., 4.], [0., 4.]])
    rings = [np.column_stack((square, np.full(4, z))) for z in (0., 5.)]

    def mesh(vector):
        return loft_rings(rings, corner_normals=lambda *_: [vector] * 3)

    for size in (1e-300, 1., 1e300):
        for vector in ((3 * size, 0., 4 * size), np.array([3 * size, 0., 4 * size])):
            np.testing.assert_allclose(mesh(vector).corner_normals, np.broadcast_to([.6, 0., .8], (8, 3, 3)))
    for vector in ((0., 0., 0.), (1., math.nan, 0.), (math.inf, 0., 0.), (1., 0.), [[1., 0., 0.]]):
        with pytest.raises(ValueError, match="finite nonzero 3D vectors"):
            mesh(vector)
