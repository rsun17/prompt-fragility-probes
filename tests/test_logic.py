"""Implementation tests; these do not replace the student's withheld checker."""

import itertools
import unittest

from prompt_fragility.logic import (atom, binary, canonical_structure_id, evaluate,
                                   negate, rename_problem, solve, truth_masks)


class LogicTests(unittest.TestCase):
    def test_known_entailment_contradiction_and_unknown(self):
        a, b, c = map(atom, ("a", "b", "c"))
        premises = [a, binary("implies", a, b)]
        self.assertEqual(solve({"premises": premises, "query": b})["status"], "entailed")
        self.assertEqual(solve({"premises": premises, "query": negate(b)})["status"], "contradicted")
        self.assertEqual(solve({"premises": premises, "query": c})["status"], "undetermined")

    def test_invalid_inconsistent_problem_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            solve({"premises": [atom("a"), negate(atom("a"))], "query": atom("b")})
        with self.assertRaises(ValueError):
            solve({"premises": [atom(f"a{i}") for i in range(9)], "query": atom("a0")})
        with self.assertRaises(ValueError):
            solve({"premises": [{"op": "xor", "args": [atom("a"), atom("b")]}], "query": atom("a")})

    def test_operator_truth_tables(self):
        expected = {"and": (False, False, False, True), "or": (False, True, True, True),
                    "implies": (True, True, False, True), "iff": (True, False, False, True)}
        for op, table in expected.items():
            expr = binary(op, atom("a"), atom("b"))
            for (a, b), answer in zip(itertools.product((False, True), repeat=2), table):
                self.assertEqual(evaluate(expr, {"a": a, "b": b}), answer)

    def test_bitset_matches_assignment_evaluation(self):
        a, b, c = map(atom, ("a", "b", "c"))
        problem = {"premises": [binary("or", a, b), binary("iff", b, negate(c))],
                   "query": binary("implies", c, a)}
        names, pmask, qmask = truth_masks(problem)
        for index in range(1 << len(names)):
            assignment = {name: bool(index & (1 << i)) for i, name in enumerate(names)}
            self.assertEqual(bool(pmask & (1 << index)), all(evaluate(p, assignment) for p in problem["premises"]))
            self.assertEqual(bool(qmask & (1 << index)), evaluate(problem["query"], assignment))

    def test_alpha_premise_and_commutative_order_identity(self):
        a, b, c = map(atom, ("a", "b", "c"))
        first = {"premises": [binary("implies", binary("and", a, b), c), a, b], "query": c}
        second = {"premises": [b, a, binary("implies", binary("and", b, a), c)], "query": c}
        second = rename_problem(second, {"a": "z", "b": "q", "c": "r"})
        self.assertEqual(canonical_structure_id(first), canonical_structure_id(second))
        self.assertEqual(solve(first)["gold"], solve(second)["gold"])

    def test_query_and_implication_roles_are_distinguished(self):
        a, b = atom("a"), atom("b")
        first = {"premises": [a, binary("implies", a, b)], "query": b}
        reversed_rule = {"premises": [a, binary("implies", b, a)], "query": b}
        self.assertNotEqual(canonical_structure_id(first), canonical_structure_id(reversed_rule))
        with self.assertRaises(ValueError):
            rename_problem(first, {"a": "same", "b": "same"})

    def test_complementary_queries_share_conservative_group(self):
        a, b = atom("a"), atom("b")
        positive = {"premises": [a, binary("implies", a, b)], "query": b}
        negative = {**positive, "query": negate(b)}
        self.assertNotEqual(solve(positive)["gold"], solve(negative)["gold"])
        self.assertEqual(canonical_structure_id(positive), canonical_structure_id(negative))
        renamed = rename_problem(negative, {"a": "x", "b": "y"})
        renamed["premises"].reverse()
        self.assertEqual(canonical_structure_id(positive), canonical_structure_id(renamed))


if __name__ == "__main__":
    unittest.main()
