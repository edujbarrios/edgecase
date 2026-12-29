"""Dependency-light tests for the benchmark's reference and scoring code."""
import importlib.util
import unittest
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).resolve().parents[2] / "examples" / "multimodal_caption_benchmark.py"
spec = importlib.util.spec_from_file_location("multimodal_caption_benchmark", SCRIPT)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


class TestBenchmark(unittest.TestCase):
    def test_injected_mismatches_are_permutation(self):
        assignment, truth = benchmark.inject_mismatches(20, 0.25, 42)
        self.assertEqual(sorted(assignment.tolist()), list(range(20)))
        self.assertEqual(int(truth.sum()), 5)
        np.testing.assert_array_equal(truth, assignment != np.arange(20))
        with self.assertRaises(ValueError):
            benchmark.inject_mismatches(20, 0.01, 42)

    def test_numpy_graph_union_and_threshold(self):
        matrix = [[1, 0], [0.8, 0.6], [0, 1]]
        edges = benchmark.numpy_neighbors(matrix, 1, 0.5)
        self.assertEqual(set(edges), {(0, 1), (1, 2)})
        self.assertAlmostEqual(edges[(0, 1)], 0.8)
        self.assertAlmostEqual(edges[(1, 2)], 0.6)

    def test_metric_ties_and_perfect_ranking(self):
        truth = np.array([True, False, True, False])
        perfect = benchmark.metrics(np.array([1.0, 0.1, 0.8, 0.0]), truth)
        self.assertEqual(perfect["average_precision"], 1.0)
        tied = benchmark.metrics(np.zeros(4), truth)
        self.assertEqual(tied["average_precision"], 0.5)

    def test_graph_consistency_and_isolated_fallback(self):
        iv = tv = np.eye(3)
        assignment = np.arange(3)
        direct, combined, covered = benchmark.graph_risk(
            iv, tv, assignment, {(0, 1): 0.9}, {}, 0.25
        )
        np.testing.assert_allclose(direct, [0, 0, 0])
        np.testing.assert_allclose(combined, [0.25, 0.25, 0])
        self.assertEqual(covered, 2)

    def test_edge_agreement(self):
        iv = tv = np.eye(3)
        direct, combined, covered = benchmark.graph_risk(
            iv, tv, np.arange(3), {(0, 1): 0.9}, {(0, 1): 0.8}, 0.25
        )
        np.testing.assert_allclose(combined, direct)
        self.assertEqual(covered, 2)


if __name__ == "__main__":
    unittest.main()
