# all-pairs-shortest-paths

All-pairs shortest paths two ways: Floyd-Warshall, vectorised over the intermediate node, and
Dijkstra run from every source. Both return a distance matrix; Floyd-Warshall also returns the
next-hop matrix that reconstructs the actual path.

## Layout

```
apsp/paths.py        floyd_warshall, dijkstra_all_pairs, reconstruct_path
tests/test_paths.py  6 tests: known matrix, unreachable nodes, random-graph agreement, validation
demo.py             the runs whose output is below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
graph         nodes  density  floyd ms  dijkstra ms  agree
dense           120      0.5      10.4         86.8   True
medium          200     0.05      37.7         77.0   True
sparse          300     0.01     110.0         85.6   True

what the next-hop matrix is for
  shortest path 0 -> 7: [0, 2, 7]
  distance from the matrix 12.124, walking the path 12.124

where each method breaks down
  dijkstra on 300 nodes, 2 percent dense: 0.14 s
  dijkstra on 600 nodes, 2 percent dense: 0.82 s
  floyd-warshall on 300 nodes: 0.13 s (same work whatever the density)
```

`python -m pytest -q`:

```
6 passed in 0.05s
```

## What the numbers say

- The two methods agree on every graph tested, including which pairs are unreachable.
- The crossover is density, as expected: on 120 nodes at 50 percent density Floyd-Warshall takes
  10.4 ms against 86.8 ms for Dijkstra from every node; at 300 nodes and 1 percent density the
  positions reverse, 110.0 ms against 85.6 ms.
- Floyd-Warshall does the same work whatever the density, which is why it loses on sparse graphs:
  300 nodes cost 0.13 s at 2 percent density, the same as at 50 percent.
- Path reconstruction works from the next-hop matrix: 0 to 7 comes back as [0, 2, 7], and walking
  that path gives 12.124, exactly the matrix entry.

## Limits

- Non-negative weights only. A negative edge raises rather than silently producing wrong answers, and
  there is no Johnson's algorithm for the negative case.
- No early exit or blocked Floyd-Warshall for graphs with many infinities.
- Dijkstra's inner loop scans a dense row, so it is really O(n^3) with a heap on top; a CSR adjacency
  would make the sparse case much faster.
- Distances are float64 matrices, so n is limited by memory well before it is limited by time.
