"""Regression checks for the declared input boundaries of the #67 constructions."""

from pathlib import Path
import unittest

from hee.sandbox import evaluate_solution, load_problem


PROBLEMS = Path(__file__).resolve().parents[1] / "problems"


def load_construction(slug):
    folder = PROBLEMS / slug
    return load_problem(folder / "problem.py", statement_override=(folder / "README.md").read_text(encoding="utf-8"))


class ConstructionInputLimitTests(unittest.TestCase):
    def test_ring_full_permutation_reaches_checker(self):
        problem = load_construction("multi-graceful-window-ring")
        result = evaluate_solution(problem, {"ints": list(range(80))})
        # Sorted order is in the domain, but adjacent sums collide.
        self.assertTrue(result["in_domain"])
        self.assertFalse(result["is_valid_solution"])
        with self.assertRaises(ValueError):
            evaluate_solution(problem, {"ints": list(range(81))})

    def test_cover_full_set_and_upper_endpoint_reach_checker(self):
        problem = load_construction("repeated-difference-cover")
        result = evaluate_solution(problem, {"elements": [*range(33), 320]})
        # This set has no pair at distance 135.
        self.assertTrue(result["in_domain"])
        self.assertFalse(result["is_valid_solution"])
        with self.assertRaises(ValueError):
            evaluate_solution(problem, {"elements": [*range(34), 320]})
        with self.assertRaises(ValueError):
            evaluate_solution(problem, {"elements": [*range(33), 321]})
