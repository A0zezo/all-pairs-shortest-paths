import numpy as np
import pytest

from apsp import dijkstra_all_pairs, floyd_warshall, reconstruct_path

INF = float("inf")


def test_small_matrix_with_a_shortcut():
    matrix = np.array([
        [0, 1, 5, INF],
        [1, 0, 1, INF],
        [5, 1, 0, 2],
        [INF, INF, 2, 0],
    ], dtype=float)
    expected = np.array([
        [0, 1, 2, 4],
        [1, 0, 1, 3],
        [2, 1, 0, 2],
        [4, 3, 2, 0],
    ], dtype=float)
    fw, next_hop = floyd_warshall(matrix)
    dj = dijkstra_all_pairs(matrix)
    assert np.allclose(fw, expected)
    assert np.allclose(dj, expected)
    assert reconstruct_path(next_hop, 0, 3) == [0, 1, 2, 3]


def test_dict_input_and_unreachable_nodes():
    graph = {0: {1: 2.0}, 1: {0: 2.0}, 2: {}}
    fw, next_hop = floyd_warshall(graph)
    dj = dijkstra_all_pairs(graph)
    assert fw[0, 1] == 2.0
    assert fw[0, 2] == INF
    assert np.array_equal(np.isinf(fw), np.isinf(dj))
    assert reconstruct_path(next_hop, 0, 2) is None


def test_both_methods_agree_on_random_graphs():
    rng = np.random.default_rng(0)
    for _ in range(5):
        n = 12
        matrix = rng.uniform(1, 10, size=(n, n))
        matrix[rng.random((n, n)) < 0.6] = INF
        np.fill_diagonal(matrix, 0.0)
        fw, _ = floyd_warshall(matrix)
        dj = dijkstra_all_pairs(matrix)
        finite = np.isfinite(fw) & np.isfinite(dj)
        assert np.allclose(fw[finite], dj[finite])
        assert np.array_equal(np.isinf(fw), np.isinf(dj))


def test_diagonal_is_zero_and_paths_are_self_loops():
    matrix = np.array([[0, 3], [3, 0]], dtype=float)
    fw, next_hop = floyd_warshall(matrix)
    assert np.allclose(np.diag(fw), 0.0)
    assert reconstruct_path(next_hop, 1, 1) == [1]


def test_path_reconstruction_matches_the_distance():
    matrix = np.array([
        [0, 2, INF, INF],
        [2, 0, 3, INF],
        [INF, 3, 0, 4],
        [INF, INF, 4, 0],
    ], dtype=float)
    fw, next_hop = floyd_warshall(matrix)
    path = reconstruct_path(next_hop, 0, 3)
    assert path == [0, 1, 2, 3]
    walked = sum(matrix[a, b] for a, b in zip(path, path[1:]))
    assert walked == fw[0, 3]


def test_validation():
    with pytest.raises(ValueError):
        floyd_warshall(np.array([[0, -1], [-1, 0]], dtype=float))
    with pytest.raises(ValueError):
        floyd_warshall(np.zeros((2, 3)))
    with pytest.raises(KeyError):
        floyd_warshall({0: {5: 1.0}})
