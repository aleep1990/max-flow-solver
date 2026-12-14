#!/usr/bin/env python3
"""Exact maximum-flow solver: Dinic's algorithm with an Edmonds-Karp baseline.

Pure Python, standard library only.

A flow network is a directed graph whose edges carry capacities.  Given a
source and a sink, the maximum flow is the largest amount that can be pushed
from source to sink without exceeding any edge capacity.  By the max-flow
min-cut theorem that value equals the capacity of the cheapest set of edges
whose removal disconnects the sink from the source, and this module can
report such a minimum cut as well.

Library use::

    from max_flow import Dinic

    dinic = Dinic(4)
    dinic.add_edge(0, 1, 10)
    dinic.add_edge(0, 2, 5)
    dinic.add_edge(1, 3, 7)
    dinic.add_edge(2, 3, 9)
    dinic.add_edge(1, 2, 3)
    flow = dinic.max_flow(0, 3)          # 15
    reachable, cut_edges = dinic.min_cut(0)

Command line::

    python3 max_flow.py network.txt --source s --sink t
    python3 max_flow.py network.txt --source s --sink t --min-cut --json
    cat network.txt | python3 max_flow.py --source 0 --sink 5
    python3 max_flow.py --benchmark

Input format: one edge per line, ``u v capacity``.  Node labels may be any
strings without whitespace.  Blank lines and lines starting with ``#`` are
ignored.  Capacities may be integers or floats and must be non-negative.
Self-loops are accepted and ignored (they can never carry useful flow).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import deque

EPS = 1e-9


class _Edge:
    """One directed residual edge."""

    __slots__ = ("to", "rev", "cap")

    def __init__(self, to: int, rev: int, cap: float) -> None:
        self.to = to
        self.rev = rev      # index of the reverse edge in graph[to]
        self.cap = cap      # residual capacity


class Dinic:
    """Dinic's algorithm on a graph with integer node ids ``0 .. n-1``.

    Each phase builds a level graph by BFS over residual edges and then
    pushes a blocking flow through it with DFS, using the current-arc
    optimisation so every edge is scanned a bounded number of times per
    phase.  Runs in O(V^2 E) in general, O(min(V^(2/3), sqrt(E)) E) on
    unit-capacity networks.
    """

    def __init__(self, n: int) -> None:
        if n <= 0:
            raise ValueError("number of nodes must be positive")
        self.n = n
        self.graph: list[list[_Edge]] = [[] for _ in range(n)]
        # (u, v, capacity, forward edge) for every original edge, so flow
        # values and the min cut can be read back after solving.
        self._original: list[tuple[int, int, float, _Edge]] = []

    def add_edge(self, u: int, v: int, cap: float) -> None:
        """Add a directed edge ``u -> v`` with capacity ``cap``."""
        if not (0 <= u < self.n and 0 <= v < self.n):
            raise ValueError(f"node id out of range: {u} -> {v} (n={self.n})")
        if cap < 0:
            raise ValueError(f"capacity must be non-negative, got {cap}")
        if u == v or cap == 0:
            return  # self-loops / zero-capacity edges never carry flow
        forward = _Edge(v, len(self.graph[v]), cap)
        backward = _Edge(u, len(self.graph[u]), 0)
        self.graph[u].append(forward)
        self.graph[v].append(backward)
        self._original.append((u, v, cap, forward))

    def _levels(self, s: int, t: int) -> list[int] | None:
        level = [-1] * self.n
        level[s] = 0
        queue = deque([s])
        while queue:
            u = queue.popleft()
            for edge in self.graph[u]:
                if edge.cap > EPS and level[edge.to] < 0:
                    level[edge.to] = level[u] + 1
                    queue.append(edge.to)
        return level if level[t] >= 0 else None

    def _push(self, u: int, t: int, offered: float,
              level: list[int], arc: list[int]) -> float:
        if u == t:
            return offered
        while arc[u] < len(self.graph[u]):
            edge = self.graph[u][arc[u]]
            if edge.cap > EPS and level[edge.to] == level[u] + 1:
                pushed = self._push(edge.to, t, min(offered, edge.cap),
                                    level, arc)
                if pushed > EPS:
                    edge.cap -= pushed
                    self.graph[edge.to][edge.rev].cap += pushed
                    return pushed
            arc[u] += 1
        return 0.0

    def max_flow(self, s: int, t: int) -> float:
        """Return the value of a maximum ``s``-``t`` flow.

        Note this consumes the residual graph: build a fresh ``Dinic`` to
        solve the same network again (``min_cut`` and ``edge_flows`` are
        meant to be read from the solved instance).
        """
        if s == t:
            raise ValueError("source and sink must differ")
        sys.setrecursionlimit(max(sys.getrecursionlimit(), self.n * 4 + 1000))
        total = 0.0
        while True:
            level = self._levels(s, t)
            if level is None:
                return total
            arc = [0] * self.n
            while True:
                pushed = self._push(s, t, float("inf"), level, arc)
                if pushed <= EPS:
                    break
                total += pushed

    def reachable_from(self, s: int) -> set[int]:
        """Nodes reachable from ``s`` in the residual graph."""
        seen = {s}
        stack = [s]
        while stack:
            u = stack.pop()
            for edge in self.graph[u]:
                if edge.cap > EPS and edge.to not in seen:
                    seen.add(edge.to)
                    stack.append(edge.to)
        return seen

    def min_cut(self, s: int) -> tuple[set[int], list[tuple[int, int, float]]]:
        """Minimum ``s``-side cut after ``max_flow`` has run.

        Returns ``(reachable, cut_edges)`` where ``cut_edges`` is a list of
        ``(u, v, capacity)`` original edges crossing from the reachable set
        to its complement.  Their capacities sum to the max-flow value.
        """
        reachable = self.reachable_from(s)
        cut = [(u, v, cap) for (u, v, cap, _e) in self._original
               if u in reachable and v not in reachable]
        return reachable, cut

    def edge_flows(self) -> list[tuple[int, int, float, float]]:
        """``(u, v, capacity, flow)`` for every original edge, after solving."""
        return [(u, v, cap, cap - edge.cap)
                for (u, v, cap, edge) in self._original]


def edmonds_karp(n: int, edges: list[tuple[int, int, float]],
                 s: int, t: int) -> float:
    """Maximum flow by Edmonds-Karp (BFS augmenting paths, O(V E^2)).

    Kept as a simple, obviously-correct baseline: the test suite checks
    Dinic against it on many seeded random networks, and the benchmark
    shows how much the level-graph machinery buys.
    """
    if s == t:
        raise ValueError("source and sink must differ")
    residual: list[dict[int, float]] = [dict() for _ in range(n)]
    for u, v, cap in edges:
        if u == v or cap == 0:
            continue
        residual[u][v] = residual[u].get(v, 0.0) + cap
        residual[v].setdefault(u, 0.0)

    total = 0.0
    while True:
        parent = [-1] * n
        parent[s] = s
        queue = deque([s])
        while queue and parent[t] < 0:
            u = queue.popleft()
            for v, cap in residual[u].items():
                if cap > EPS and parent[v] < 0:
                    parent[v] = u
                    queue.append(v)
        if parent[t] < 0:
            return total
        bottleneck = float("inf")
        v = t
        while v != s:
            bottleneck = min(bottleneck, residual[parent[v]][v])
            v = parent[v]
        v = t
        while v != s:
            u = parent[v]
            residual[u][v] -= bottleneck
            residual[v][u] = residual[v].get(u, 0.0) + bottleneck
            v = u
        total += bottleneck


# --------------------------------------------------------------------------
# Seeded network generators (benchmarks and tests)
# --------------------------------------------------------------------------

def random_network(n: int, m: int, cap_max: int,
                   seed: int) -> list[tuple[int, int, float]]:
    """``m`` random directed edges on ``n`` nodes, capacities in 1..cap_max."""
    rng = random.Random(seed)
    edges = []
    for _ in range(m):
        u = rng.randrange(n)
        v = rng.randrange(n)
        if u != v:
            edges.append((u, v, float(rng.randint(1, cap_max))))
    return edges


def layered_network(layers: int, width: int, cap_max: int,
                    seed: int) -> tuple[int, list[tuple[int, int, float]], int, int]:
    """Source -> ``layers`` x ``width`` grid -> sink, dense between layers.

    Returns ``(n, edges, source, sink)``.  Layered networks are the classic
    stress case for augmenting-path methods because many shortest paths
    share edges.
    """
    rng = random.Random(seed)
    source = 0
    sink = 1 + layers * width
    n = sink + 1

    def node(layer: int, i: int) -> int:
        return 1 + layer * width + i

    edges: list[tuple[int, int, float]] = []
    for i in range(width):
        edges.append((source, node(0, i), float(rng.randint(1, cap_max))))
        edges.append((node(layers - 1, i), sink, float(rng.randint(1, cap_max))))
    for layer in range(layers - 1):
        for i in range(width):
            for j in range(width):
                if rng.random() < 0.5:
                    edges.append((node(layer, i), node(layer + 1, j),
                                  float(rng.randint(1, cap_max))))
    return n, edges, source, sink


def unit_network(n: int, m: int, seed: int) -> list[tuple[int, int, float]]:
    """Random network where every capacity is 1."""
    rng = random.Random(seed)
    edges = []
    for _ in range(m):
        u = rng.randrange(n)
        v = rng.randrange(n)
        if u != v:
            edges.append((u, v, 1.0))
    return edges


# --------------------------------------------------------------------------
# Input parsing and CLI
# --------------------------------------------------------------------------

def parse_edges(text: str) -> tuple[list[str], list[tuple[int, int, float]]]:
    """Parse ``u v capacity`` lines into ``(labels, indexed edges)``."""
    labels: list[str] = []
    index: dict[str, int] = {}

    def node_id(label: str) -> int:
        if label not in index:
            index[label] = len(labels)
            labels.append(label)
        return index[label]

    edges: list[tuple[int, int, float]] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 3:
            raise ValueError(
                f"line {lineno}: expected 'u v capacity', got {raw!r}")
        u_label, v_label, cap_text = parts
        try:
            cap = float(cap_text)
        except ValueError:
            raise ValueError(
                f"line {lineno}: capacity is not a number: {cap_text!r}") from None
        if cap < 0:
            raise ValueError(f"line {lineno}: capacity must be non-negative")
        edges.append((node_id(u_label), node_id(v_label), cap))
    if not edges:
        raise ValueError("no edges found in input")
    return labels, edges


def _fmt(value: float) -> str:
    """Print integral floats without a trailing .0."""
    return str(int(value)) if float(value).is_integer() else repr(value)


def run_benchmark() -> int:
    import time

    cases = []
    for n, m, cap_max, seed in [(64, 512, 100, 11),
                                (200, 1600, 100, 22),
                                (500, 4000, 50, 33),
                                (1000, 10000, 50, 77)]:
        cases.append((f"random n={n} m~{m}",
                      n, random_network(n, m, cap_max, seed), 0, n - 1))
    for layers, width, cap_max, seed in [(8, 8, 20, 44), (14, 14, 20, 55),
                                         (20, 20, 20, 88),
                                         (14, 14, 1, 99)]:
        n, edges, s, t = layered_network(layers, width, cap_max, seed)
        label = f"layered {layers}x{width} (n={n})"
        if cap_max == 1:
            label += " unit"
        cases.append((label, n, edges, s, t))

    print(f"{'network':<26} {'edges':>6} {'flow':>8} "
          f"{'dinic ms':>10} {'edmonds-karp ms':>16} {'speedup':>8}")
    for name, n, edges, s, t in cases:
        # Best of 3 runs; graph construction is not timed.
        dinic_ms = float("inf")
        flow = None
        dinic = None
        for _ in range(3):
            dinic = Dinic(n)
            for u, v, cap in edges:
                dinic.add_edge(u, v, cap)
            start = time.perf_counter()
            flow = dinic.max_flow(s, t)
            dinic_ms = min(dinic_ms, (time.perf_counter() - start) * 1000)

        _reachable, cut = dinic.min_cut(s)
        cut_capacity = sum(cap for _u, _v, cap in cut)
        assert abs(cut_capacity - flow) < 1e-6, (name, flow, cut_capacity)

        ek_ms = float("inf")
        baseline = None
        for _ in range(3):
            start = time.perf_counter()
            baseline = edmonds_karp(n, edges, s, t)
            ek_ms = min(ek_ms, (time.perf_counter() - start) * 1000)
        assert abs(baseline - flow) < 1e-6, (name, flow, baseline)

        speedup = ek_ms / dinic_ms if dinic_ms > 0 else float("inf")
        print(f"{name:<26} {len(edges):>6} {_fmt(flow):>8} "
              f"{dinic_ms:>10.2f} {ek_ms:>16.2f} {speedup:>7.1f}x")
    print("verified on every instance: dinic flow == edmonds-karp flow "
          "== min-cut capacity")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Exact maximum-flow solver (Dinic's algorithm).")
    parser.add_argument("file", nargs="?",
                        help="edge-list file ('u v capacity' per line); "
                             "reads stdin when omitted or '-'")
    parser.add_argument("--source", help="source node label")
    parser.add_argument("--sink", help="sink node label")
    parser.add_argument("--min-cut", action="store_true",
                        help="also print a minimum cut")
    parser.add_argument("--flows", action="store_true",
                        help="also print the flow on every edge")
    parser.add_argument("--json", action="store_true",
                        help="emit JSON instead of text")
    parser.add_argument("--benchmark", action="store_true",
                        help="run the built-in benchmark and exit")
    args = parser.parse_args(argv)

    if args.benchmark:
        return run_benchmark()
    if args.source is None or args.sink is None:
        parser.error("--source and --sink are required (unless --benchmark)")

    try:
        if args.file and args.file != "-":
            with open(args.file, encoding="utf-8") as handle:
                text = handle.read()
        else:
            text = sys.stdin.read()
        labels, edges = parse_edges(text)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    index = {label: i for i, label in enumerate(labels)}
    for role, label in (("source", args.source), ("sink", args.sink)):
        if label not in index:
            print(f"error: {role} node {label!r} not present in input",
                  file=sys.stderr)
            return 2
    s, t = index[args.source], index[args.sink]
    if s == t:
        print("error: source and sink must differ", file=sys.stderr)
        return 2

    dinic = Dinic(len(labels))
    for u, v, cap in edges:
        dinic.add_edge(u, v, cap)
    flow = dinic.max_flow(s, t)

    result: dict = {
        "source": args.source,
        "sink": args.sink,
        "nodes": len(labels),
        "edges": len(edges),
        "max_flow": int(flow) if float(flow).is_integer() else flow,
    }
    if args.min_cut:
        reachable, cut = dinic.min_cut(s)
        result["min_cut"] = {
            "reachable": sorted(labels[i] for i in reachable),
            "edges": [{"u": labels[u], "v": labels[v],
                       "capacity": int(cap) if float(cap).is_integer() else cap}
                      for u, v, cap in cut],
            "capacity": int(sum(c for _u, _v, c in cut))
            if float(sum(c for _u, _v, c in cut)).is_integer()
            else sum(c for _u, _v, c in cut),
        }
    if args.flows:
        result["edge_flows"] = [
            {"u": labels[u], "v": labels[v],
             "capacity": int(cap) if float(cap).is_integer() else cap,
             "flow": int(f) if float(f).is_integer() else f}
            for u, v, cap, f in dinic.edge_flows()
        ]

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"max flow {args.source} -> {args.sink}: {_fmt(flow)}")
        if args.min_cut:
            cut = result["min_cut"]
            print(f"min cut capacity: {_fmt(cut['capacity'])}")
            print("reachable from source: " + ", ".join(cut["reachable"]))
            for edge in cut["edges"]:
                print(f"  cut edge {edge['u']} -> {edge['v']} "
                      f"(capacity {_fmt(edge['capacity'])})")
        if args.flows:
            for edge in result["edge_flows"]:
                if edge["flow"]:
                    print(f"  flow {edge['u']} -> {edge['v']}: "
                          f"{_fmt(edge['flow'])} / {_fmt(edge['capacity'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
