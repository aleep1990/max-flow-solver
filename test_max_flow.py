"""Tests for max_flow.  Run: python3 -m unittest discover"""

import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from max_flow import (Dinic, edmonds_karp, layered_network, main,
                      parse_edges, random_network, unit_network)

HERE = Path(__file__).parent

# The classic CLRS (Introduction to Algorithms) flow network; max flow 23.
CLRS_EDGES = [
    (0, 1, 16), (0, 2, 13), (1, 2, 10), (2, 1, 4), (1, 3, 12),
    (3, 2, 9), (2, 4, 14), (4, 3, 7), (3, 5, 20), (4, 5, 4),
]


def solve_dinic(n, edges, s, t):
    dinic = Dinic(n)
    for u, v, cap in edges:
        dinic.add_edge(u, v, cap)
    return dinic, dinic.max_flow(s, t)


class TestDinic(unittest.TestCase):
    def test_clrs_network(self):
        _dinic, flow = solve_dinic(6, CLRS_EDGES, 0, 5)
        self.assertEqual(flow, 23)

    def test_simple_chain_bottleneck(self):
        _dinic, flow = solve_dinic(3, [(0, 1, 5), (1, 2, 3)], 0, 2)
        self.assertEqual(flow, 3)

    def test_disconnected_sink_is_zero(self):
        _dinic, flow = solve_dinic(4, [(0, 1, 5), (2, 3, 5)], 0, 3)
        self.assertEqual(flow, 0)

    def test_parallel_edges_add_up(self):
        _dinic, flow = solve_dinic(2, [(0, 1, 3), (0, 1, 4), (0, 1, 5)], 0, 1)
        self.assertEqual(flow, 12)

    def test_self_loops_ignored(self):
        _dinic, flow = solve_dinic(
            2, [(0, 0, 100), (0, 1, 6), (1, 1, 100)], 0, 1)
        self.assertEqual(flow, 6)

    def test_float_capacities(self):
        _dinic, flow = solve_dinic(
            3, [(0, 1, 1.5), (0, 2, 2.25), (1, 2, 0.75)], 0, 2)
        self.assertAlmostEqual(flow, 3.0)

    def test_antiparallel_edges(self):
        # Edges in both directions between the same pair must not confuse
        # the residual bookkeeping.
        edges = [(0, 1, 10), (1, 0, 10), (1, 2, 4), (0, 2, 3)]
        _dinic, flow = solve_dinic(3, edges, 0, 2)
        self.assertEqual(flow, 7)

    def test_min_cut_capacity_equals_flow(self):
        dinic, flow = solve_dinic(6, CLRS_EDGES, 0, 5)
        reachable, cut = dinic.min_cut(0)
        self.assertIn(0, reachable)
        self.assertNotIn(5, reachable)
        self.assertEqual(sum(cap for _u, _v, cap in cut), flow)

    def test_edge_flows_respect_capacities_and_conservation(self):
        dinic, flow = solve_dinic(6, CLRS_EDGES, 0, 5)
        balance = [0.0] * 6
        for u, v, cap, f in dinic.edge_flows():
            self.assertGreaterEqual(f, 0)
            self.assertLessEqual(f, cap)
            balance[u] -= f
            balance[v] += f
        self.assertEqual(balance[0], -flow)
        self.assertEqual(balance[5], flow)
        for node in range(1, 5):
            self.assertEqual(balance[node], 0)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            Dinic(0)
        dinic = Dinic(2)
        with self.assertRaises(ValueError):
            dinic.add_edge(0, 5, 1)
        with self.assertRaises(ValueError):
            dinic.add_edge(0, 1, -1)
        with self.assertRaises(ValueError):
            dinic.max_flow(1, 1)


class TestAgainstBaseline(unittest.TestCase):
    def test_random_networks_agree(self):
        for seed in range(60):
            n = 6 + seed % 25
            edges = random_network(n, n * 4, cap_max=20, seed=seed)
            _dinic, flow = solve_dinic(n, edges, 0, n - 1)
            self.assertEqual(flow, edmonds_karp(n, edges, 0, n - 1),
                             f"seed={seed}")

    def test_layered_networks_agree_and_cut_matches(self):
        for seed in range(10):
            n, edges, s, t = layered_network(5, 5, cap_max=10, seed=seed)
            dinic, flow = solve_dinic(n, edges, s, t)
            self.assertEqual(flow, edmonds_karp(n, edges, s, t))
            _reachable, cut = dinic.min_cut(s)
            self.assertEqual(sum(cap for _u, _v, cap in cut), flow)

    def test_unit_networks_agree(self):
        for seed in range(10):
            edges = unit_network(40, 300, seed=seed)
            _dinic, flow = solve_dinic(40, edges, 0, 39)
            self.assertEqual(flow, edmonds_karp(40, edges, 0, 39))

    def test_larger_random_network_cut_matches(self):
        n, edges = 120, random_network(120, 1200, cap_max=50, seed=7)
        dinic, flow = solve_dinic(n, edges, 0, n - 1)
        _reachable, cut = dinic.min_cut(0)
        self.assertEqual(sum(cap for _u, _v, cap in cut), flow)
        self.assertGreater(flow, 0)


class TestParsing(unittest.TestCase):
    def test_labels_comments_and_blank_lines(self):
        labels, edges = parse_edges(
            "# comment\n\ns a 10\ns b 5\na t 7\nb t 9\n")
        self.assertEqual(labels, ["s", "a", "b", "t"])
        self.assertEqual(len(edges), 4)

    def test_bad_lines_raise(self):
        for text in ("s a\n", "s a plenty\n", "s a -3\n", ""):
            with self.assertRaises(ValueError, msg=text):
                parse_edges(text)


class TestCli(unittest.TestCase):
    def run_cli(self, argv, stdin_text=None):
        proc = subprocess.run(
            [sys.executable, str(HERE / "max_flow.py"), *argv],
            input=stdin_text, capture_output=True, text=True, timeout=60)
        return proc

    def test_example_file_text_output(self):
        proc = self.run_cli([str(HERE / "example.txt"),
                             "--source", "s", "--sink", "t", "--min-cut"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("max flow s -> t: 23", proc.stdout)
        self.assertIn("min cut capacity: 23", proc.stdout)

    def test_stdin_json_output(self):
        proc = self.run_cli(
            ["--source", "s", "--sink", "t", "--json", "--min-cut",
             "--flows"],
            stdin_text="s a 10\ns b 5\na t 7\nb t 9\na b 3\n")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["max_flow"], 15)
        self.assertEqual(data["min_cut"]["capacity"], 15)
        self.assertTrue(data["edge_flows"])

    def test_unknown_node_is_error_code_2(self):
        proc = self.run_cli(["--source", "s", "--sink", "zzz"],
                            stdin_text="s t 1\n")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("not present", proc.stderr)

    def test_malformed_input_is_error_code_2(self):
        proc = self.run_cli(["--source", "s", "--sink", "t"],
                            stdin_text="s t\n")
        self.assertEqual(proc.returncode, 2)

    def test_missing_file_is_error_code_2(self):
        proc = self.run_cli([str(HERE / "no-such-file.txt"),
                             "--source", "s", "--sink", "t"])
        self.assertEqual(proc.returncode, 2)

    def test_main_function_directly(self):
        out = io.StringIO()
        with redirect_stdout(out):
            code = main([str(HERE / "example.txt"),
                         "--source", "s", "--sink", "t"])
        self.assertEqual(code, 0)
        self.assertIn("23", out.getvalue())


if __name__ == "__main__":
    unittest.main()
