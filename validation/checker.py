"""Local truth-table checker

Uses only Python's standard library, with no imports from the production solver.
stdin: [{"record_id": "...", "ast": {"premises": [...], "query": ...}}, ...]
stdout: {"record_id": "YES" or "NO", ...}. Errors go to stderr with exit code 2.
Agreement with existing labels is a software check, not human approval.
"""
from __future__ import annotations

import itertools
import json
import sys

MAX_ATOMS = 8
MAX_DEPTH = 64
BINARY_OPERATORS = {"and", "or", "implies", "iff"}


class InvalidProblem(ValueError):
    """Malformed or out-of-scope input; do not emit an answer for it."""


class UnsatisfiablePremises(InvalidProblem):
    """This project excludes problems with no satisfying assignment."""


def collect_atoms(expression, depth=0):
    """Validate the entire expression and collect its variable names."""
    if depth > MAX_DEPTH or not isinstance(expression, dict):
        raise InvalidProblem("Expression must be an object with bounded nesting")
    op = expression.get("op")
    if op == "atom":
        if set(expression) != {"op", "name"}:
            raise InvalidProblem("atom requires exactly op and name")
        name = expression["name"]
        if not isinstance(name, str) or not name.strip():
            raise InvalidProblem("Atom name must be a nonempty string")
        return {name}
    if op == "not":
        if set(expression) != {"op", "arg"}:
            raise InvalidProblem("not requires exactly op and arg")
        return collect_atoms(expression["arg"], depth + 1)
    if isinstance(op, str) and op in BINARY_OPERATORS:
        args = expression.get("args")
        if (set(expression) != {"op", "args"}
                or not isinstance(args, list) or len(args) != 2):
            raise InvalidProblem(f"{op} requires exactly two args")
        return collect_atoms(args[0], depth + 1) | collect_atoms(args[1], depth + 1)
    raise InvalidProblem(f"Unknown operator: {op!r}")


def evaluate(expression, assignment):
    """Evaluate a validated expression under one Boolean assignment.

    Review focus: implication is false ONLY for (True, False); iff requires
    equal truth values. 'or' includes the case where both operands are True.
    """
    op = expression["op"]
    if op == "atom":
        return assignment[expression["name"]]
    if op == "not":
        return not evaluate(expression["arg"], assignment)
    left = evaluate(expression["args"][0], assignment)
    right = evaluate(expression["args"][1], assignment)
    if op == "and":
        return left and right
    if op == "or":
        return left or right
    if op == "implies":
        return (not left) or right
    if op == "iff":
        return left == right
    raise InvalidProblem(f"Unknown operator: {op!r}")


def check_problem(ast):
    """Enumerate ALL assignments; return the answer and reviewable counts."""
    if not isinstance(ast, dict) or set(ast) != {"premises", "query"}:
        raise InvalidProblem("AST requires exactly premises and query")
    if not isinstance(ast["premises"], list):
        raise InvalidProblem("premises must be a list")
    # Include variables appearing only in the query, not merely the premises.
    atoms = collect_atoms(ast["query"])
    for premise in ast["premises"]:
        atoms.update(collect_atoms(premise))
    if len(atoms) > MAX_ATOMS:
        raise InvalidProblem(f"At most {MAX_ATOMS} atoms are supported")
    names = sorted(atoms)
    satisfying = query_true = 0
    counterexample = None
    for values in itertools.product((False, True), repeat=len(names)):
        assignment = dict(zip(names, values))
        if not all(evaluate(p, assignment) for p in ast["premises"]):
            continue
        satisfying += 1
        if evaluate(ast["query"], assignment):
            query_true += 1
        elif counterexample is None:
            counterexample = assignment.copy()
    if satisfying == 0:
        # Do not let vacuous truth silently admit an invalid dataset problem.
        raise UnsatisfiablePremises("No assignment satisfies all premises")
    return {
        "answer": "YES" if query_true == satisfying else "NO",
        "atoms": names,
        "assignments_examined": 2 ** len(names),
        "satisfying_assignments": satisfying,
        "query_true_assignments": query_true,
        "query_false_assignments": satisfying - query_true,
        "first_counterexample": counterexample,
    }


def solve_records(records):
    """Accept IDs and ASTs only: existing labels never enter this checker."""
    if not isinstance(records, list) or not records:
        raise InvalidProblem("Input must be a nonempty JSON array")
    answers = {}
    for record in records:
        if not isinstance(record, dict) or set(record) != {"record_id", "ast"}:
            raise InvalidProblem("Each record requires exactly record_id and ast")
        record_id = record["record_id"]
        if not isinstance(record_id, str) or not record_id.strip():
            raise InvalidProblem("record_id must be a nonempty string")
        if record_id in answers:
            raise InvalidProblem(f"Duplicate record_id: {record_id}")
        try:
            answers[record_id] = check_problem(record["ast"])["answer"]
        except InvalidProblem as exc:
            raise InvalidProblem(f"{record_id}: {exc}") from exc
    return answers


def main():
    try:
        answers = solve_records(json.load(sys.stdin))
    except (ValueError, RecursionError) as exc:
        print(f"checker error: {exc}", file=sys.stderr)
        return 2
    # Print only after every record succeeds; never output a partial mapping.
    print(json.dumps(answers, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
