"""Deterministic, controlled Boolean entailment manifests.

Templates have an explicit AST interpretation. Production checks below audit
the implementation, not natural-language validity by an independent human.
Human template review and the student's withheld checker remain pending.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import math
import json
import random

from .logic import (MAX_ATOMS, atom, binary, canonical_structure_id, evaluate,
                    negate, normalized_expression, normalized_problem,
                    problem_atoms, rename_problem, solve, truth_masks)


FAMILIES = ("reorder", "rename", "template")
SPLITS = ("train", "validation", "test")
GENERATOR_VERSION = "boolean_mixture_v2"
GENERATION_MODES = ("chain", "general_boolean")
_NAME_POOLS = (
    ("Ada", "Bex", "Cora", "Dax", "Eli", "Faye", "Gus", "Hana"),
    ("Ivo", "Jade", "Kian", "Lena", "Milo", "Nora", "Oren", "Pia"),
    ("Quin", "Raya", "Seth", "Tara", "Uma", "Vera", "Wren", "Xavi"),
    ("Aven", "Bora", "Cato", "Dena", "Emil", "Fia", "Galen", "Hira"),
    ("Iris", "Jori", "Kira", "Leon", "Mira", "Niko", "Orla", "Pavel"),
)
_INSTRUCTIONS = (
    "Use classical Boolean logic. Each named entity is either active or not active. "
    "All premises are true. An implication is false only when its antecedent is true "
    "and its consequent is false. 'Or' is inclusive. Answer YES only if the query "
    "is true in every assignment satisfying the premises; otherwise answer NO. "
    "NO means not entailed, rather than necessarily false. Give a short explanation "
    "and end with exactly Answer: YES or Answer: NO."
)
RESPONSE_INSTRUCTIONS = {
    "explanation": "Give a short explanation and end with exactly Answer: YES or Answer: NO.",
    "answer_only": "Respond with exactly one line: Answer: YES or Answer: NO. Do not include an explanation or any other text.",
    "bounded_explanation": ('Give a short explanation in at most three short sentences. '
        'Use plain text only, without Markdown. On a separate final line, write exactly '
        '"Answer: YES" or "Answer: NO". Write nothing after that final answer line.'),
}


def render_expression(expr: dict, names: dict[str, str], template_id: int = 0) -> str:
    op = expr["op"]
    if op == "atom":
        return f"{names[expr['name']]} is active"
    if op == "not":
        inner = render_expression(expr["arg"], names, template_id)
        return (f"it is not the case that ({inner})" if template_id % 2 == 0
                else f"the statement ({inner}) is false")
    left, right = (render_expression(arg, names, template_id) for arg in expr["args"])
    if op == "implies":
        return (
            f"if ({left}), then ({right})",
            f"({left}) implies ({right})",
            f"({right}) whenever ({left})",
            f"at least one is true: the negation of ({left}); or ({right})",
            f"it is not the case that both ({left}) and the negation of ({right})",
        )[template_id]
    if op == "and":
        return (f"both ({left}) and ({right})" if template_id % 2 == 0
                else f"the statements ({left}) and ({right}) are both true")
    if op == "or":
        return (f"at least one of ({left}) or ({right}) is true, possibly both"
                if template_id % 2 == 0 else
                f"it is not the case that both ({left}) and ({right}) are false")
    if op == "iff":
        return (f"({left}) if and only if ({right})" if template_id % 2 == 0
                else f"({left}) and ({right}) have the same truth value")
    raise ValueError(f"Unsupported Boolean operator: {op!r}")


def render_prompt(problem: dict, names: dict[str, str], template_id: int = 0,
                  response_format: str = "explanation") -> str:
    atoms = problem_atoms(problem)
    if not isinstance(template_id, int) or isinstance(template_id, bool) or not 0 <= template_id <= 4:
        raise ValueError("template_id must be an integer from 0 through 4")
    if set(names) != set(atoms) or len(set(names.values())) != len(atoms):
        raise ValueError("Display names must bijectively cover the problem atoms")
    if any(not isinstance(name, str) or not name.isalpha() for name in names.values()):
        raise ValueError("Display entity names must be alphabetic")
    header = ("Premises:", "Assumed statements:", "Facts and rules:",
              "Statements known to hold:", "Logical assumptions:")[template_id]
    premises = "\n".join(f"{i + 1}. {render_expression(p, names, template_id)}."
                         for i, p in enumerate(problem["premises"]))
    query = render_expression(problem["query"], names, template_id)
    if response_format not in RESPONSE_INSTRUCTIONS:
        raise ValueError("Unknown response format")
    instructions = _INSTRUCTIONS.replace(RESPONSE_INSTRUCTIONS["explanation"], RESPONSE_INSTRUCTIONS[response_format])
    return f"{instructions}\n\n{header}\n{premises}\n\nQuery: ({query}).\nIs the query entailed?"


def _literal(name: str, positive: bool) -> dict:
    return atom(name) if positive else negate(atom(name))


def with_response_format(records: list[dict], response_format: str) -> list[dict]:
    """Change only the response instruction, preserving logical identities."""
    if response_format not in RESPONSE_INSTRUCTIONS:
        raise ValueError("Unknown response format")
    result = deepcopy(records)
    for row in result:
        row["response_format"] = response_format
        rendering = row["rendering"]
        row["prompt"] = render_prompt(row["ast"], rendering["atom_names"],
                                      rendering["template_id"], response_format)
    return result


def _random_expression(rng: random.Random, names: list[str], depth: int) -> dict:
    if depth == 0 or rng.random() < 0.32:
        return _literal(rng.choice(names), rng.random() < 0.7)
    op = rng.choices(("implies", "and", "or", "iff"), (5, 2, 2, 1))[0]
    left = _random_expression(rng, names, depth - 1)
    right = _random_expression(rng, names, depth - 1)
    return binary(op, left, right)


def _chain_candidate(rng: random.Random, max_atoms: int, target: str, no_status: str) -> dict | None:
    n_atoms = rng.randint(3, max_atoms)
    names = [f"a{i}" for i in range(n_atoms)]
    order = rng.sample(names, len(names))
    witness = {name: rng.random() < 0.5 for name in names}
    literals = [_literal(name, witness[name]) for name in order]
    chain_length = rng.randint(1, min(4, n_atoms - 2))
    premises = [literals[0]]
    for i in range(chain_length):
        premises.append(binary("implies", literals[i], literals[i + 1]))
    n_premises = rng.randint(max(4, len(premises)), max(5, n_atoms + 2))
    seen = {normalized_expression(p) for p in premises}
    for _ in range(100):
        if len(premises) == n_premises:
            break
        expr = _random_expression(rng, names, rng.choice((1, 2, 3)))
        key = normalized_expression(expr)
        if key in seen or not evaluate(expr, witness):
            continue
        # Reject Boolean tautologies: they add words without adding a constraint.
        trial_names, _, mask = truth_masks({"premises": [expr], "query": expr})
        if mask == (1 << (1 << len(trial_names))) - 1:
            continue
        premises.append(expr)
        seen.add(key)
    if len(premises) != n_premises:
        return None
    if target == "YES":
        query = literals[chain_length]
    elif no_status == "contradicted":
        # Avoid a double-negation surface cue that would occur only for NO.
        endpoint = order[chain_length]
        query = _literal(endpoint, not witness[endpoint])
    else:
        candidates = [_literal(name, positive) for name in names for positive in (True, False)]
        rng.shuffle(candidates)
        query = None
        for choice in candidates:
            if solve({"premises": premises, "query": choice})["status"] == "undetermined":
                query = choice
                break
        if query is None:
            return None
    problem = {"premises": premises, "query": query}
    if len(problem_atoms(problem)) != n_atoms:
        return None
    # A YES question should require inference, not repeat a listed premise.
    if target == "YES" and normalized_expression(query) in seen:
        return None
    if solve(problem)["gold"] != target:
        return None
    return problem


def _expression_profile(expr: dict) -> tuple[int, set[str]]:
    op = expr["op"]
    if op == "atom":
        return 0, set()
    children = [expr["arg"]] if op == "not" else expr["args"]
    profiles = [_expression_profile(child) for child in children]
    return 1 + max(depth for depth, _ in profiles), {op}.union(*(ops for _, ops in profiles))


def _general_candidate(rng: random.Random, max_atoms: int, target: str, no_status: str) -> dict | None:
    """Random satisfiable Boolean constraints; no answer-supporting chain planted.

    A sampled witness ensures satisfiability. Reject tautological premises,
    insufficient atom coverage, and cases without a nested Boolean operator.
    A supported literal query is then sampled conditional on the requested
    exact logical status. Sampling never consults the shortcut baseline.
    """
    n_atoms = rng.randint(3, max_atoms)
    names = [f"a{i}" for i in range(n_atoms)]
    witness = {name: rng.random() < .5 for name in names}
    count = rng.randint(4, max(5, n_atoms + 2))
    premises, seen = [], set()
    for _ in range(160):
        if len(premises) == count:
            break
        expr = _random_expression(rng, names, rng.choice((1, 2, 3)))
        key = normalized_expression(expr)
        if key in seen or not evaluate(expr, witness):
            continue
        expr_names, _, mask = truth_masks({"premises": [expr], "query": expr})
        if mask == (1 << (1 << len(expr_names))) - 1:
            continue
        seen.add(key)
        premises.append(expr)
    if len(premises) != count:
        return None
    profiles = [_expression_profile(p) for p in premises]
    if not any(depth >= 2 and ops & {"and", "or", "iff"} for depth, ops in profiles):
        return None
    # A query cannot introduce an otherwise absent proposition.
    if len(problem_atoms({"premises": premises, "query": premises[0]})) != n_atoms:
        return None
    queries = [_literal(name, positive) for name in names for positive in (True, False)]
    rng.shuffle(queries)
    status = "entailed" if target == "YES" else no_status
    for query in queries:
        if normalized_expression(query) in seen:
            continue
        problem = {"premises": premises, "query": query}
        if solve(problem)["status"] == status:
            return problem
    return None


def literal_forward_prediction(problem: dict) -> str:
    """Narrow, sound shortcut audit: literal facts and literal implications only.

    Returning NO is an incomplete default, not an exact entailment procedure.
    The generator does not use this score for rejection or distribution tuning.
    """
    def literal(expr):
        if expr["op"] == "atom":
            return expr["name"], True
        if expr["op"] == "not" and expr["arg"]["op"] == "atom":
            return expr["arg"]["name"], False
        return None
    facts = {literal(p) for p in problem["premises"] if literal(p) is not None}
    rules = []
    for premise in problem["premises"]:
        if premise["op"] == "implies":
            left, right = map(literal, premise["args"])
            if left is not None and right is not None:
                rules.append((left, right))
    while True:
        before = len(facts)
        facts.update(right for left, right in rules if left in facts)
        if len(facts) == before:
            break
    return "YES" if literal(problem["query"]) in facts else "NO"


def _ast_sha(problem: dict) -> str:
    return hashlib.sha256(json.dumps(problem, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _split_counts(total: int, ratios: list[float]) -> list[int]:
    raw = [total * ratio for ratio in ratios]
    result = [math.floor(value) for value in raw]
    priority = sorted(range(len(ratios)), key=lambda i: (-(raw[i] - result[i]), i))
    for index in priority[:total - sum(result)]:
        result[index] += 1
    return result


def _record(problem: dict, structure_id: str, split: str, family: str,
            index: int, rendering: dict, generation_mode: str) -> dict:
    source_id = "src_" + structure_id.removeprefix("st_v2_")
    original = family == "original"
    return {
        "record_id": source_id + (":original" if original else f":{family}:{index}"),
        "source_id": source_id,
        "structure_id": structure_id,
        "split": split,
        "family": family,
        "panel_order": -1 if original else index * 3 + FAMILIES.index(family),
        "prompt": render_prompt(problem, rendering["atom_names"], rendering["template_id"]),
        "gold": solve(problem)["gold"],
        "ast": deepcopy(problem),
        "ast_sha256": _ast_sha(problem),
        "generator_version": GENERATOR_VERSION,
        "generation_mode": generation_mode,
        "n_atoms": len(problem_atoms(problem)),
        "n_premises": len(problem["premises"]),
        "rendering": deepcopy(rendering),
    }


def make_manifest(config: dict, exclude_structures=None) -> list[dict]:
    dataset = config["dataset"]
    count = dataset["candidates"]
    max_atoms = dataset["max_atoms"]
    seed = dataset["seed"]
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("dataset.candidates must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("dataset.seed must be an integer")
    if isinstance(max_atoms, bool) or not isinstance(max_atoms, int) or not 3 <= max_atoms <= MAX_ATOMS:
        raise ValueError("dataset.max_atoms must be an integer between 3 and 8")
    if type(dataset["variants_per_family"]) is not int or dataset["variants_per_family"] != 4:
        raise ValueError("This protocol requires exactly four variants per family")
    phase = dataset["phase"]
    if phase not in {"smoke", "pilot", "main"}:
        raise ValueError("dataset.phase must be smoke, pilot, or main")
    ratios = dataset["split_ratios"]
    if (not isinstance(ratios, list) or len(ratios) != 3 or
            any(isinstance(x, bool) or not isinstance(x, (int, float)) or
                not math.isfinite(x) or x < 0 for x in ratios) or
            not math.isclose(sum(ratios), 1.0, abs_tol=1e-9)):
        raise ValueError("split_ratios must contain three finite nonnegative values summing to 1")
    rng = random.Random(seed)
    split_counts = {"pilot": count} if phase == "pilot" else dict(zip(SPLITS, _split_counts(count, ratios)))
    assignments = []
    no_index = 0
    label_index = 0
    mode_counts = Counter({"undetermined": 1})
    for split, size in split_counts.items():
        for i in range(size):
            target = "YES" if label_index % 2 == 0 else "NO"
            label_index += 1
            status = "contradicted" if no_index % 2 == 0 else "undetermined"
            if target == "NO":
                no_index += 1
            stratum = "entailed" if target == "YES" else status
            mode = GENERATION_MODES[mode_counts[stratum] % 2]
            mode_counts[stratum] += 1
            assignments.append((split, target, status, mode))
    rng.shuffle(assignments)
    seen_structures = set(exclude_structures or ())
    records = []
    attempts = 0
    for split, target, status, mode in assignments:
        while True:
            attempts += 1
            if attempts > max(1000, count * 300):
                raise RuntimeError("Could not generate enough unique structures; increase max_atoms or change seed")
            factory = _chain_candidate if mode == "chain" else _general_candidate
            problem = factory(rng, max_atoms, target, status)
            if problem is None:
                continue
            structure_id = canonical_structure_id(problem)
            if structure_id not in seen_structures:
                seen_structures.add(structure_id)
                break
        rng.shuffle(problem["premises"])
        atoms = problem_atoms(problem)
        names = dict(zip(atoms, _NAME_POOLS[0]))
        identity = {name: name for name in atoms}
        base_rendering = {"template_id": 0, "atom_names": names, "atom_mapping": identity}
        records.append(_record(problem, structure_id, split, "original", 0, base_rendering, mode))
        original_order = tuple(range(len(problem["premises"])))
        orders = set()
        while len(orders) < 4:
            permutation = tuple(rng.sample(original_order, len(original_order)))
            if permutation != original_order:
                orders.add(permutation)
        # Sorting avoids set-iteration variability between Python processes.
        orders = sorted(orders)
        for index in range(4):
            reordered = {"premises": [problem["premises"][i] for i in orders[index]],
                         "query": problem["query"]}
            records.append(_record(reordered, structure_id, split, "reorder", index, base_rendering, mode))
            mapping = {name: f"r{index}_{i}" for i, name in enumerate(atoms)}
            renamed = rename_problem(problem, mapping)
            renamed_names = {mapping[name]: _NAME_POOLS[index + 1][i] for i, name in enumerate(atoms)}
            rendering = {"template_id": 0, "atom_names": renamed_names, "atom_mapping": mapping}
            records.append(_record(renamed, structure_id, split, "rename", index, rendering, mode))
            rendering = {**base_rendering, "template_id": index + 1}
            records.append(_record(problem, structure_id, split, "template", index, rendering, mode))
    return with_response_format(records, dataset["response_format"]) if "response_format" in dataset else records


def validate_manifest(records: list[dict]) -> dict:
    if not records:
        raise ValueError("A manifest must not be empty")
    grouped = defaultdict(list)
    record_ids = set()
    structure_sources = {}
    for record in records:
        required = {"record_id", "source_id", "structure_id", "split", "family", "panel_order",
                    "prompt", "gold", "ast", "n_atoms", "n_premises", "rendering",
                    "ast_sha256", "generation_mode", "generator_version"}
        if not isinstance(record, dict) or not required <= record.keys():
            raise ValueError("Manifest record is missing required fields")
        if record["record_id"] in record_ids:
            raise ValueError("Duplicate record_id")
        record_ids.add(record["record_id"])
        if record["split"] not in {*SPLITS, "pilot"}:
            raise ValueError("Unknown split")
        previous = structure_sources.setdefault(record["structure_id"], record["source_id"])
        if previous != record["source_id"]:
            raise ValueError("A structure occurs in multiple sources")
        grouped[record["source_id"]].append(record)
    counts, golds, no_types, modes = Counter(), Counter(), Counter(), Counter()
    shortcut = {mode: Counter() for mode in GENERATION_MODES}
    for source_id, group in grouped.items():
        originals = [record for record in group if record["family"] == "original"]
        if len(group) != 13 or len(originals) != 1:
            raise ValueError("Every source needs one original and exactly twelve variants")
        original = originals[0]
        structure_id = canonical_structure_id(original["ast"])
        if original["structure_id"] != structure_id:
            raise ValueError("Structure ID does not match original AST")
        if source_id != "src_" + structure_id.removeprefix("st_v2_"):
            raise ValueError("Source ID does not match its structure")
        if original["generation_mode"] not in GENERATION_MODES or original["generator_version"] != GENERATOR_VERSION:
            raise ValueError("Unsupported generator version or mode")
        if original["generation_mode"] == "general_boolean" and not any(
                depth >= 2 and ops & {"and", "or", "iff"}
                for depth, ops in map(_expression_profile, original["ast"]["premises"])):
            raise ValueError("General Boolean cases need a nested Boolean operator")
        if len({record["prompt"] for record in group}) != 13:
            raise ValueError("Original and all variants must have distinct prompts")
        if Counter(record["family"] for record in group) != Counter({"original": 1, **dict.fromkeys(FAMILIES, 4)}):
            raise ValueError("Incorrect transformation-family counts")
        if sorted(record["panel_order"] for record in group) != list(range(-1, 12)):
            raise ValueError("Panel ordering must contain original -1 and variants 0..11")
        original_atoms = problem_atoms(original["ast"])
        original_normalized = normalized_problem(original["ast"])
        for record in group:
            if any(record[key] != original[key] for key in ("structure_id", "split", "gold", "generation_mode", "generator_version")):
                raise ValueError("Source variants disagree on structure, split, or gold")
            if record["ast_sha256"] != _ast_sha(record["ast"]):
                raise ValueError("Exact AST hash does not match the record")
            actual = solve(record["ast"])
            if actual["gold"] != record["gold"] or record["n_atoms"] != actual["n_atoms"]:
                raise ValueError("Gold/atom count does not match the production solver")
            if record["n_premises"] != len(record["ast"]["premises"]):
                raise ValueError("Premise count does not match AST")
            rendering = record["rendering"]
            mapping = rendering["atom_mapping"]
            if set(mapping) != set(original_atoms) or len(set(mapping.values())) != len(mapping):
                raise ValueError("Transformation mapping is not a bijection")
            restored = rename_problem(record["ast"], {value: key for key, value in mapping.items()})
            if normalized_problem(restored) != original_normalized:
                raise ValueError("Transformation changed the logical structure")
            response_format = record.get("response_format", "explanation")
            if response_format != original.get("response_format", "explanation"):
                raise ValueError("Response format must be identical within a source group")
            if render_prompt(record["ast"], rendering["atom_names"], rendering["template_id"], response_format) != record["prompt"]:
                raise ValueError("Prompt does not match its recorded AST/rendering")
            family = record["family"]
            if family == "original":
                expected_id = source_id + ":original"
                if record["panel_order"] != -1 or rendering["template_id"] != 0:
                    raise ValueError("Invalid original rendering")
                if mapping != {name: name for name in original_atoms}:
                    raise ValueError("Original atom mapping must be identity")
            else:
                index, family_index = divmod(record["panel_order"], 3)
                if FAMILIES[family_index] != family:
                    raise ValueError("Panel families must be interleaved reorder/rename/template")
                expected_id = f"{source_id}:{family}:{index}"
                if family != "rename" and mapping != {name: name for name in original_atoms}:
                    raise ValueError("Only rename variants may rename logical atoms")
                if family == "template":
                    if record["ast"] != original["ast"] or rendering["template_id"] != index + 1:
                        raise ValueError("Template variants may only change rendering")
                    if rendering["atom_names"] != original["rendering"]["atom_names"]:
                        raise ValueError("Template variants may not rename entities")
                elif rendering["template_id"] != 0:
                    raise ValueError("Only template variants may change template")
                if family == "reorder":
                    if record["ast"]["premises"] == original["ast"]["premises"]:
                        raise ValueError("Reordering must be nonidentity")
                    if record["ast"]["query"] != original["ast"]["query"]:
                        raise ValueError("Reordering may not alter the query")
                    if Counter(json.dumps(p, sort_keys=True) for p in record["ast"]["premises"]) != Counter(json.dumps(p, sort_keys=True) for p in original["ast"]["premises"]):
                        raise ValueError("Reordering may only permute whole premises")
                    if rendering != original["rendering"]:
                        raise ValueError("Reordering may not alter names or template")
                if family == "rename":
                    if record["ast"] == original["ast"]:
                        raise ValueError("Renaming must be nonidentity")
                    if restored != original["ast"]:
                        raise ValueError("Renaming may not reorder or alter expressions")
                    if any(rendering["atom_names"][mapping[name]] == original["rendering"]["atom_names"][name]
                           for name in original_atoms):
                        raise ValueError("Every entity display name must change in rename variants")
            if record["record_id"] != expected_id:
                raise ValueError("record_id does not match source/family/panel_order")
        counts[original["split"]] += 1
        golds[original["gold"]] += 1
        no_types[solve(original["ast"])["status"]] += 1
        mode = original["generation_mode"]
        modes[mode] += 1
        shortcut[mode]["sources"] += 1
        shortcut[mode]["correct"] += literal_forward_prediction(original["ast"]) == original["gold"]
    return {"valid": True, "sources": len(grouped), "records": len(records),
            "structures": len(structure_sources), "split_counts": dict(counts),
            "gold_counts": dict(golds), "logical_status_counts": dict(no_types),
            "generator_version": GENERATOR_VERSION, "generation_mode_counts": dict(modes),
            "scope": "Half implication-chain cases and half random satisfiable Boolean constraints, balanced within logical-status strata as closely as integer counts allow; shuffled original premises; literal queries only.",
            "structure_identity": "Polarity-free query WL grouping; alpha/premise/commutative invariant; not general logical-equivalence deduplication.",
            "literal_forward_shortcut_audit": {mode: {**counts, "accuracy": counts["correct"] / counts["sources"] if counts["sources"] else None}
                                                for mode, counts in shortcut.items()},
            "human_equivalence_review": "pending",
            "checker": "production solver; not the human independent checker"}
