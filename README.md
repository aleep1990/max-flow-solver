# max-flow-solver

Exact maximum-flow solver in pure Python (standard library only, no
dependencies). Implements **Dinic's algorithm** — level graphs plus blocking
flow with the current-arc optimisation — with an **Edmonds-Karp** baseline
kept alongside for correctness checks and speed comparison. Also extracts a
**minimum cut** from the residual graph, so every answer comes with its own
certificate: by the max-flow min-cut theorem the cut capacity equals the
flow value.

## Usage

Input is an edge list, one `u v capacity` per line. Node labels are arbitrary
strings; capacities may be integers or floats; `#` starts a comment.

```text
$ cat example.txt
# Classic textbook flow network (CLRS). Maximum s-t flow is 23.
s v1 16
s v2 13
v1 v2 10
...
```

```bash
python3 max_flow.py example.txt --source s --sink t --min-cut
```

```text
max flow s -> t: 23
min cut capacity: 23
reachable from source: s, v1, v2, v4
  cut edge v1 -> v3 (capacity 12)
  cut edge v4 -> v3 (capacity 7)
  cut edge v4 -> t (capacity 4)
```

Options:

- `--min-cut` — also print a minimum cut (reachable set + crossing edges)
- `--flows` — also print the flow carried by every edge
- `--json` — emit JSON instead of text
- `--benchmark` — run the built-in benchmark (Dinic vs Edmonds-Karp)
- omit the file (or pass `-`) to read the edge list from stdin

Exit codes: `0` on success, `2` on usage/input errors (malformed line,
negative capacity, unknown source/sink, missing file).

As a library:

```python
from max_flow import Dinic, edmonds_karp

dinic = Dinic(4)
dinic.add_edge(0, 1, 10)
dinic.add_edge(0, 2, 5)
dinic.add_edge(1, 3, 7)
dinic.add_edge(2, 3, 9)
dinic.add_edge(1, 2, 3)
flow = dinic.max_flow(0, 3)              # 15
reachable, cut_edges = dinic.min_cut(0)  # capacities sum to 15
edge_flows = dinic.edge_flows()          # (u, v, capacity, flow) per edge
```

Seeded generators for experiments are included: `random_network`,
`layered_network` (source → grid of layers → sink) and `unit_network`.

## How it works

Dinic's algorithm repeats two steps until the sink is unreachable in the
residual graph:

1. **Level graph** — BFS from the source over edges with residual capacity,
   labelling each node with its distance.
2. **Blocking flow** — DFS that only follows edges going from level *k* to
   level *k+1*, saturating at least one edge per augmenting path. A
   per-node "current arc" pointer remembers which outgoing edges are already
   exhausted in this phase, so each edge is scanned a bounded number of
   times per phase.

That gives O(V²E) worst case in general, and
O(min(V^(2/3), √E) · E) on unit-capacity networks — versus O(VE²) for
Edmonds-Karp, which re-runs a full BFS for every single augmenting path.
After the last phase, the nodes still reachable from the source in the
residual graph define a minimum cut.

Parallel edges, anti-parallel edges, self-loops (ignored) and float
capacities are all handled. Note that `max_flow` consumes the residual
graph: build a fresh `Dinic` to solve the same network again, and read
`min_cut` / `edge_flows` from the solved instance.

## Benchmark

`python3 benchmark.py` (best of 3 runs, graph construction not timed,
Python 3.12 on a small shared-CPU VM). Every instance is verified three
ways: Dinic flow == Edmonds-Karp flow == min-cut capacity.

| network | edges | flow | Dinic | Edmonds-Karp | speedup |
|---|---:|---:|---:|---:|---:|
| random n=64 | 506 | 245 | 0.74 ms | 0.39 ms | 0.5× |
| random n=200 | 1,590 | 408 | 2.43 ms | 2.74 ms | 1.1× |
| random n=500 | 3,993 | 316 | 9.17 ms | 20.52 ms | 2.2× |
| random n=1000 | 9,997 | 169 | 22.36 ms | 39.49 ms | 1.8× |
| layered 8×8 (n=66) | 230 | 58 | 0.22 ms | 1.29 ms | 5.9× |
| layered 14×14 (n=198) | 1,332 | 136 | 1.69 ms | 18.77 ms | 11.1× |
| layered 20×20 (n=402) | 3,786 | 182 | 4.43 ms | 67.29 ms | 15.2× |
| layered 14×14 unit (n=198) | 1,332 | 14 | 0.40 ms | 2.88 ms | 7.2× |

Honest reading: on small sparse random networks Edmonds-Karp is just as fast
or faster — the flow is bottlenecked by the source's few outgoing edges, so
there are only a handful of augmenting paths and Dinic's level-graph
machinery is pure overhead. Dinic pulls ahead as networks grow, and wins
decisively on layered networks, where many shortest paths share edges and
Edmonds-Karp keeps re-discovering them one BFS at a time while Dinic drains
a whole level graph per phase.

## Tests

```bash
python3 -m unittest discover
```

22 tests: the CLRS textbook network (flow 23), bottlenecks, disconnected
sink, parallel/anti-parallel edges, self-loops, float capacities, min-cut
capacity equals flow, flow conservation on every node, agreement with
Edmonds-Karp on 60 seeded random networks plus layered and unit networks,
input parsing errors, and the CLI (text/JSON/stdin/min-cut/error codes).

## Limits

- Pure Python: fine for thousands of nodes/edges (see benchmark), not a
  replacement for a compiled push-relabel implementation on huge graphs.
- Single source/sink only; no multi-commodity flow, no lower bounds, no
  costs (that would be min-cost flow, a different problem).
- Float capacities use a 1e-9 epsilon; pathological float inputs can
  accumulate rounding error, as with any augmenting-path method.

## License

MIT
