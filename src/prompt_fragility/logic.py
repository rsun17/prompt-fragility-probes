"""Production Boolean semantics and conservative structural identities.

This is the experiment's solver, NOT the student's independent checker.
ASTs use ``atom(name)``, ``not(arg)``, or a binary operator with ``args``.
An entailment problem contains a nonempty ``premises`` list and a ``query``.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from typing import Mapping


BINARY_OPS = frozenset({"and", "or", "implies", "iff"})
COMMUTATIVE_OPS = frozenset({"and", "or", "iff"})
MAX_ATOMS = 8


def atom(name: str) -> dict:
    return {"op": "atom", "name": name}


def negate(expr: dict) -> dict:
    return {"op": "not", "arg": expr}


def binary(op: str, left: dict, right: dict) -> dict:
    if op not in BINARY_OPS:
        raise ValueError(f"Unsupported Boolean operator: {op!r}")
    return {"op": op, "args": [left, right]}


def expression_atoms(expr: dict) -> set[str]:
    """Validate an expression while collecting its proposition names."""
    if not isinstance(expr, dict):
        raise ValueError("An expression must be a dictionary")
    op = expr.get("op")
    if op == "atom":
        if set(expr) != {"op", "name"} or not isinstance(expr["name"], str) or not expr["name"]:
            raise ValueError("An atom must have a nonempty string name")
        return {expr["name"]}
    if op == "not":
        if set(expr) != {"op", "arg"}:
            raise ValueError("A not expression must have exactly one arg")
        return expression_atoms(expr["arg"])
    if op in BINARY_OPS:
        args = expr.get("args")
        if set(expr) != {"op", "args"} or not isinstance(args, list) or len(args) != 2:
            raise ValueError("A binary expression must have two args")
        return expression_atoms(args[0]) | expression_atoms(args[1])
    raise ValueError(f"Unsupported Boolean operator: {op!r}")


def problem_atoms(problem: dict) -> tuple[str, ...]:
    if not isinstance(problem, dict) or set(problem) != {"premises", "query"}:
        raise ValueError("A problem must contain exactly premises and query")
    premises = problem["premises"]
    if not isinstance(premises, list) or not premises:
        raise ValueError("Premises must be a nonempty list")
    names = expression_atoms(problem["query"])
    for premise in premises:
        names.update(expression_atoms(premise))
    if len(names) > MAX_ATOMS:
        raise ValueError(f"At most {MAX_ATOMS} Boolean atoms are supported")
    return tuple(sorted(names))


def evaluate(expr: dict, assignment: Mapping[str, bool]) -> bool:
    """Evaluate one assignment. Missing atoms raise rather than default false."""
    op = expr["op"]
    if op == "atom":
        value = assignment[expr["name"]]
        if not isinstance(value, bool):
            raise ValueError("Assignments must contain Boolean values")
        return value
    if op == "not":
        return not evaluate(expr["arg"], assignment)
    if op not in BINARY_OPS:
        raise ValueError(f"Unsupported Boolean operator: {op!r}")
    left, right = (evaluate(arg, assignment) for arg in expr["args"])
    return {"and": left and right, "or": left or right,
            "implies": (not left) or right, "iff": left == right}[op]


@lru_cache(maxsize=MAX_ATOMS)
def _assignment_masks(n_atoms: int) -> tuple[int, tuple[int, ...]]:
    """Bit j is assignment j; integer operations evaluate all assignments."""
    count = 1 << n_atoms
    universe = (1 << count) - 1
    masks = tuple(sum(1 << j for j in range(count) if j & (1 << i))
                  for i in range(n_atoms))
    return universe, masks


def _truth_mask(expr: dict, masks: Mapping[str, int], universe: int) -> int:
    op = expr["op"]
    if op == "atom":
        return masks[expr["name"]]
    if op == "not":
        return universe ^ _truth_mask(expr["arg"], masks, universe)
    left, right = (_truth_mask(arg, masks, universe) for arg in expr["args"])
    if op == "and":
        return left & right
    if op == "or":
        return left | right
    if op == "implies":
        return (universe ^ left) | right
    if op == "iff":
        return universe ^ (left ^ right)
    raise ValueError(f"Unsupported Boolean operator: {op!r}")


def truth_masks(problem: dict) -> tuple[tuple[str, ...], int, int]:
    """Return atom order, satisfying-premises mask, and query truth mask."""
    names = problem_atoms(problem)
    universe, positional_masks = _assignment_masks(len(names))
    masks = dict(zip(names, positional_masks))
    premises_mask = universe
    for premise in problem["premises"]:
        premises_mask &= _truth_mask(premise, masks, universe)
    return names, premises_mask, _truth_mask(problem["query"], masks, universe)


def solve(problem: dict) -> dict:
    """Exact finite Boolean entailment; inconsistent premises are an error."""
    names, premises_mask, query_mask = truth_masks(problem)
    if not premises_mask:
        raise ValueError("Inconsistent premises are excluded from this task")
    counterexamples = (premises_mask & ~query_mask).bit_count()
    supporting = (premises_mask & query_mask).bit_count()
    return {
        "gold": "YES" if counterexamples == 0 else "NO",
        "entailed": counterexamples == 0,
        "satisfiable": True,
        "n_atoms": len(names),
        "satisfying_assignments": premises_mask.bit_count(),
        "counterexamples": counterexamples,
        "status": ("entailed" if counterexamples == 0 else
                   "contradicted" if supporting == 0 else "undetermined"),
    }


def rename_expression(expr: dict, mapping: Mapping[str, str]) -> dict:
    op = expr["op"]
    if op == "atom":
        return atom(mapping[expr["name"]])
    if op == "not":
        return negate(rename_expression(expr["arg"], mapping))
    return binary(op, *(rename_expression(arg, mapping) for arg in expr["args"]))


def rename_problem(problem: dict, mapping: Mapping[str, str]) -> dict:
    names = problem_atoms(problem)
    if set(mapping) != set(names) or len(set(mapping.values())) != len(names):
        raise ValueError("Atom renaming must be a bijection over all problem atoms")
    if any(not isinstance(value, str) or not value for value in mapping.values()):
        raise ValueError("Renamed atoms must have nonempty string names")
    return {"premises": [rename_expression(p, mapping) for p in problem["premises"]],
            "query": rename_expression(problem["query"], mapping)}


def normalized_expression(expr: dict) -> tuple:
    op = expr["op"]
    if op == "atom":
        return op, expr["name"]
    if op == "not":
        return op, normalized_expression(expr["arg"])
    children = tuple(normalized_expression(arg) for arg in expr["args"])
    if op in COMMUTATIVE_OPS:
        children = tuple(sorted(children))
    return op, children


def normalized_problem(problem: dict) -> tuple:
    """Ignore premise and commutative operand order, keeping atom names."""
    problem_atoms(problem)
    return (tuple(sorted(normalized_expression(p) for p in problem["premises"])),
            normalized_expression(problem["query"]))


def canonical_structure_id(problem: dict) -> str:
    """Conservative, isomorphism-invariant, polarity-free query group ID.

    Atom vertices have identical initial colors and are shared by occurrences.
    Premise edges are unordered; query edges are distinguished. Commutative
    operands have identical edge roles; implication arguments have different
    roles. Every refinement hashes a sorted multiset of neighbor colors/roles.
    By induction, renaming atoms, permuting premises, or commuting operands
    leaves every color multiset unchanged. Thus equivalent structures cannot
    leak into separate IDs. Outer query negations are deliberately removed,
    grouping complementary queries over the same premises before splitting or
    excluding pilot groups. This is a grouping key, not an exact AST identity.
    WL is NOT a complete isomorphism test: candidates
    with an already-seen fingerprint are rejected conservatively, even if they
    are different graphs. SHA collisions likewise only reject candidates.
    """
    names = problem_atoms(problem)
    labels: list[str] = ["problem"]
    neighbors: list[list[tuple[str, int]]] = [[]]

    def vertex(label: str) -> int:
        labels.append(label)
        neighbors.append([])
        return len(labels) - 1

    atom_vertices = {name: vertex("atom") for name in names}

    def edge(parent: int, child: int, role: str) -> None:
        neighbors[parent].append(("out:" + role, child))
        neighbors[child].append(("in:" + role, parent))

    def add_expression(expr: dict) -> int:
        op = expr["op"]
        if op == "atom":
            return atom_vertices[expr["name"]]
        current = vertex(op)
        if op == "not":
            edge(current, add_expression(expr["arg"]), "arg")
        else:
            for index, arg in enumerate(expr["args"]):
                role = "arg" if op in COMMUTATIVE_OPS else str(index)
                edge(current, add_expression(arg), role)
        return current

    for premise in problem["premises"]:
        edge(0, add_expression(premise), "premise")
    query = problem["query"]
    while query["op"] == "not":
        query = query["arg"]
    edge(0, add_expression(query), "query")
    colors = labels
    for _ in range(8):
        colors = [hashlib.sha256(json.dumps(
            (colors[i], sorted((role, colors[j]) for role, j in adjacent)),
            separators=(",", ":")).encode()).hexdigest()
                  for i, adjacent in enumerate(neighbors)]
    payload = json.dumps((colors[0], sorted(colors)), separators=(",", ":"))
    return "st_v2_" + hashlib.sha256(payload.encode()).hexdigest()
