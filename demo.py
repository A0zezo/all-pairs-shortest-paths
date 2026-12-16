"""Floyd-Warshall against Dijkstra from every node, on dense and sparse graphs."""
import time

import numpy as np

from apsp import dijkstra_all_pairs, floyd_warshall, reconstruct_path

INF = float("inf")


def graph(n, density, seed=0, max_weight=10.0):
    rng = np.random.default_rng(seed)
    matrix = rng.uniform(1, max_weight, size=(n, n))
    matrix[rng.random((n, n)) > density] = INF
    np.fill_diagonal(matrix, 0.0)
    return matrix


print(f"{'graph':<12}{'nodes':>7}{'density':>9}{'floyd ms':>10}{'dijkstra ms':>13}{'agree':>7}")
for label, n, density in (("dense", 120, 0.5), ("medium", 200, 0.05), ("sparse", 300, 0.01)):
    matrix = graph(n, density, seed=n)
    t0 = time.perf_counter()
    fw, next_hop = floyd_warshall(matrix)
    fw_ms = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    dj = dijkstra_all_pairs(matrix)
    dj_ms = (time.perf_counter() - t0) * 1000
    finite = np.isfinite(fw) & np.isfinite(dj)
    agree = np.allclose(fw[finite], dj[finite]) and np.array_equal(np.isinf(fw), np.isinf(dj))
    print(f"{label:<12}{n:>7}{density:>9}{fw_ms:>10.1f}{dj_ms:>13.1f}{str(agree):>7}")

print()
print("what the next-hop matrix is for")
matrix = graph(8, 0.4, seed=1)
fw, next_hop = floyd_warshall(matrix)
path = reconstruct_path(next_hop, 0, 7)
walked = sum(matrix[a, b] for a, b in zip(path, path[1:]))
print(f"  shortest path 0 -> 7: {path}")
print(f"  distance from the matrix {fw[0, 7]:.3f}, walking the path {walked:.3f}")

print()
print("where each method breaks down")
for n in (300, 600):
    matrix = graph(n, 0.02, seed=n)
    t0 = time.perf_counter()
    dijkstra_all_pairs(matrix)
    print(f"  dijkstra on {n} nodes, 2 percent dense: {time.perf_counter() - t0:.2f} s")
t0 = time.perf_counter()
floyd_warshall(graph(300, 0.02, seed=300))
print(f"  floyd-warshall on 300 nodes: {time.perf_counter() - t0:.2f} s "
      f"(same work whatever the density)")
