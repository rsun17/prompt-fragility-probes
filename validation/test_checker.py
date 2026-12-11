"""Hand-specified semantic and input-contract checks, using only stdlib."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

from checker import InvalidProblem, UnsatisfiablePremises, check_problem, evaluate, solve_records


def atom(name):
    return {"op": "atom", "name": name}


def neg(expression):
    return {"op": "not", "arg": expression}


def binary(op, left, right):
    return {"op": op, "args": [left, right]}


A, B = atom("A"), atom("B")


class CheckerTests(unittest.TestCase):
    def test_four_row_truth_tables(self):
        # Rows: FF, FT, TF, TT. These expected values are explicit, not computed.
        rows = [(False, False), (False, True), (True, False), (True, True)]
        expected = {"and": [False, False, False, True],
                    "or": [False, True, True, True],
                    "implies": [True, True, False, True],
                    "iff": [True, False, False, True]}
        for op, values in expected.items():
            with self.subTest(op=op):
                self.assertEqual([evaluate(binary(op, A, B), {"A": a, "B": b})
                                  for a, b in rows], values)

    def test_atom_and_negation(self):
        for value in [False, True]:
            self.assertIs(evaluate(A, {"A": value}), value)
            self.assertIs(evaluate(neg(A), {"A": value}), not value)

    def test_negation_scope(self):
        assignment = {"A": True, "B": False}
        self.assertTrue(evaluate(neg(binary("and", A, B)), assignment))
        self.assertFalse(evaluate(binary("and", neg(A), B), assignment))

    def test_modus_ponens(self):
        result = check_problem({"premises": [A, binary("implies", A, B)], "query": B})
        self.assertEqual((result["answer"], result["satisfying_assignments"]), ("YES", 1))
        self.assertIsNone(result["first_counterexample"])

    def test_affirming_consequent_is_invalid(self):
        result = check_problem({"premises": [B, binary("implies", A, B)], "query": A})
        self.assertEqual(result["answer"], "NO")
        self.assertEqual(result["satisfying_assignments"], 2)
        self.assertEqual(result["first_counterexample"], {"A": False, "B": True})

    def test_query_only_variable_is_not_assumed_false(self):
        result = check_problem({"premises": [A], "query": B})
        self.assertEqual(result["answer"], "NO")
        self.assertEqual(result["query_true_assignments"], 1)
        self.assertEqual(result["query_false_assignments"], 1)

    def test_contradicted_query(self):
        result = check_problem({"premises": [neg(A)], "query": A})
        self.assertEqual(result["answer"], "NO")
        self.assertEqual(result["query_true_assignments"], 0)

    def test_unsatisfiable_is_an_error_not_yes(self):
        with self.assertRaises(UnsatisfiablePremises):
            check_problem({"premises": [A, neg(A)], "query": B})

    def test_empty_premises_and_tautology(self):
        result = check_problem({"premises": [], "query": binary("or", A, neg(A))})
        self.assertEqual((result["answer"], result["satisfying_assignments"]), ("YES", 2))

    def test_nested_contrapositive(self):
        result = check_problem({"premises": [binary("implies", A, B)],
                                "query": binary("implies", neg(B), neg(A))})
        self.assertEqual(result["answer"], "YES")

    def test_eight_atoms_and_limit(self):
        premises = [atom(f"a{i}") for i in range(8)]
        result = check_problem({"premises": premises, "query": premises[0]})
        self.assertEqual((result["assignments_examined"], result["answer"]), (256, "YES"))
        with self.assertRaises(InvalidProblem):
            check_problem({"premises": premises, "query": atom("ninth")})

    def test_malformed_expressions_even_in_unused_branch(self):
        malformed = [{"op": "xor", "args": [A, B]}, {"op": "not", "args": [A]},
                     {"op": "and", "args": [A]}, {"op": "atom", "name": ""},
                     {"op": "atom", "name": "A", "gold": "YES"},
                     {"op": []}, None]
        for expression in malformed:
            with self.subTest(expression=expression), self.assertRaises(InvalidProblem):
                check_problem({"premises": [A], "query": binary("or", A, expression)})

    def test_malformed_problem(self):
        for ast in [{}, {"premises": A, "query": B},
                    {"premises": [], "query": A, "gold": "YES"}]:
            with self.subTest(ast=ast), self.assertRaises(InvalidProblem):
                check_problem(ast)

    def test_payload_contract_and_duplicate_ids(self):
        record = {"record_id": "example", "ast": {"premises": [A], "query": A}}
        self.assertEqual(solve_records([record]), {"example": "YES"})
        for payload in [[], {}, [record, record], [dict(record, gold="NO")]]:
            with self.subTest(payload=payload), self.assertRaises(InvalidProblem):
                solve_records(payload)

    def test_cli_output_and_fail_closed(self):
        command = [sys.executable, str(Path(__file__).with_name("checker.py"))]
        record = {"record_id": "toy", "ast": {"premises": [A], "query": B}}
        good = subprocess.run(command, input=json.dumps([record]), text=True, capture_output=True)
        self.assertEqual(good.returncode, 0)
        self.assertEqual(json.loads(good.stdout), {"toy": "NO"})
        self.assertEqual(good.stderr, "")
        for payload in ["{", json.dumps([record, dict(record, record_id="bad", ast={})])]:
            bad = subprocess.run(command, input=payload, text=True, capture_output=True)
            self.assertEqual(bad.returncode, 2)
            self.assertEqual(bad.stdout, "")
            self.assertIn("checker error:", bad.stderr)


if __name__ == "__main__":
    unittest.main()
