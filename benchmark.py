#!/usr/bin/env python3
"""Benchmark Dinic against the Edmonds-Karp baseline.

Same as ``python3 max_flow.py --benchmark``; kept as its own entry point.
Every instance is verified three ways: Dinic flow == Edmonds-Karp flow
== min-cut capacity.
"""

from max_flow import run_benchmark

if __name__ == "__main__":
    raise SystemExit(run_benchmark())
