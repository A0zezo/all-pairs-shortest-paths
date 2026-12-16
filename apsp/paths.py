"""All-pairs shortest paths two ways: Floyd-Warshall and Dijkstra from every node.

Floyd-Warshall is O(n^3) whatever the sparsity, so the inner loop over k is vectorised in numpy.
Dijkstra from every node is O(n * (m log n)), which wins on sparse graphs and loses on dense ones.
"""
from __future__ import annotations

import heapq

import numpy as np

INF = float("inf")


def _matrix(adjacency):
    """Accept a dense matrix or a dict of dicts; return (matrix, node list)."""
    if isinstance(adjacency, dict):
        nodes = list(adjacency)
        index = {node: i for i, node in enumerate(nodes)}
        matrix = np.full((len(nodes), len(nodes)), INF)
        np.fill_diagonal(matrix, 0.0)
        for node, neighbours in adjacency.items():
            for neighbour, weight in neighbours.items():
                if neighbour not in index:
                    raise KeyError(f"edge to unknown node {neighbour!r}")
                if weight < 0:
                    raise ValueError("negative weights are not supported")
                matrix[index[node], index[neighbour]] = weight
        return matrix, nodes
    matrix = np.asarray(adjacency, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("adjacency must be a square matrix")
    if np.any(matrix < 0):
        raise ValueError("negative weights are not supported")
    return matrix, list(range(matrix.shape[0]))


def floyd_warshall(adjacency):
    """Returns (distances, next_hop) as matrices."""
    matrix, nodes = _matrix(adjacency)
    n = len(nodes)
    distance = matrix.copy()
    next_hop = np.full((n, n), -1, dtype=int)
    for i in range(n):
        for j in range(n):
            if i != j and distance[i, j] < INF:
                next_hop[i, j] = j
    for k in range(n):
        through = distance[:, k][:, None] + distance[k, :][None, :]
        better = through < distance
        if better.any():
            distance = np.where(better, through, distance)
            # the first step towards j is the first step towards k
            next_hop = np.where(better, next_hop[:, k][:, None], next_hop)
    return distance, next_hop


def dijkstra_all_pairs(adjacency):
    """Returns a distance matrix, one Dijkstra per source."""
    matrix, nodes = _matrix(adjacency)
    n = len(nodes)
    neighbours = [[(j, matrix[i, j]) for j in range(n) if i != j and matrix[i, j] < INF]
                  for i in range(n)]
    distance = np.full((n, n), INF)
    for source in range(n):
        best = [INF] * n
        best[source] = 0.0
        queue = [(0.0, source)]
        while queue:
            cost, node = heapq.heappop(queue)
            if cost > best[node]:
                continue
            for neighbour, weight in neighbours[node]:
                if cost + weight < best[neighbour]:
                    best[neighbour] = cost + weight
                    heapq.heappush(queue, (best[neighbour], neighbour))
        distance[source] = best
    return distance


def reconstruct_path(next_hop, source: int, target: int):
    """Path from the Floyd-Warshall next-hop matrix, or None when unreachable."""
    if source == target:
        return [source]
    if next_hop[source, target] == -1:
        return None
    path = [source]
    current = source
    while current != target:
        current = int(next_hop[current, target])
        if current == -1:
            return None
        path.append(current)
    return path
