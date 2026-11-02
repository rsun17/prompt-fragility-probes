"""Metamorphic implementation checks, not human-independent verification."""

from collections import Counter, defaultdict
from copy import deepcopy
import itertools
import unittest

from prompt_fragility.generate import make_manifest, validate_manifest, literal_forward_prediction
from prompt_fragility.logic import evaluate, problem_atoms, solve


def config(count=12, phase="smoke", seed=17):
    return {"dataset": {"seed": seed, "candidates": count, "max_atoms": 6,
                        "variants_per_family": 4, "split_ratios": [.6, .2, .2], "phase": phase}}


class GeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = make_manifest(config())

    def test_reproducible_distinct_panels_and_splits(self):
        self.assertEqual(self.records, make_manifest(config()))
        result = validate_manifest(self.records)
        self.assertEqual(result["sources"], 12)
        self.assertEqual(result["records"], 156)
        self.assertEqual(result["split_counts"], {"train": 7, "validation": 3, "test": 2})
        self.assertEqual(result["gold_counts"], {"YES": 6, "NO": 6})
        self.assertEqual(result["human_equivalence_review"], "pending")
        self.assertEqual(result["generation_mode_counts"], {"chain": 6, "general_boolean": 6})
        split_labels = defaultdict(Counter)
        for row in self.records:
            if row["family"] == "original":
                split_labels[row["split"]][row["gold"]] += 1
        for counts in split_labels.values():
            self.assertLessEqual(abs(counts["YES"] - counts["NO"]), 1)

    def test_pilot_exclusion_and_unique_structures(self):
        pilot = make_manifest(config(20, "pilot"))
        excluded = {row["structure_id"] for row in pilot}
        main = make_manifest(config(20, "main"), excluded)
        self.assertFalse(excluded & {row["structure_id"] for row in main})
        self.assertEqual({row["split"] for row in pilot}, {"pilot"})
        self.assertEqual(len({row["structure_id"] for row in main}), 20)

    def test_every_transformation_preserves_each_assignment(self):
        sources = {row["source_id"]: row for row in self.records if row["family"] == "original"}
        for row in self.records:
            original = sources[row["source_id"]]["ast"]
            names = problem_atoms(original)
            mapping = row["rendering"]["atom_mapping"]
            for values in itertools.product((False, True), repeat=len(names)):
                assignment = dict(zip(names, values))
                renamed = {mapping[name]: value for name, value in assignment.items()}
                before = all(evaluate(p, assignment) for p in original["premises"])
                after = all(evaluate(p, renamed) for p in row["ast"]["premises"])
                self.assertEqual(before, after)
                self.assertEqual(evaluate(original["query"], assignment), evaluate(row["ast"]["query"], renamed))

    def test_negative_labels_include_false_and_unresolved(self):
        rows = make_manifest(config(40, "pilot"))
        counts = Counter(solve(row["ast"])["status"] for row in rows if row["family"] == "original")
        self.assertEqual(counts, {"entailed": 20, "contradicted": 10, "undetermined": 10})
        for row in rows:
            query = row["ast"]["query"]
            self.assertIn(query["op"], {"atom", "not"})
            if query["op"] == "not":
                self.assertEqual(query["arg"]["op"], "atom")

    def test_general_cases_require_more_than_literal_forward_chaining(self):
        rows = [r for r in make_manifest(config(80, "pilot")) if r["family"] == "original"]
        self.assertEqual(Counter(r["generation_mode"] for r in rows), {"chain": 40, "general_boolean": 40})
        general = [r for r in rows if r["generation_mode"] == "general_boolean"]
        # A regression check for the former universal shortcut, not a target
        # accuracy imposed on generation or empirical model performance.
        self.assertTrue(any(literal_forward_prediction(r["ast"]) != r["gold"] for r in general))
        self.assertTrue(all(literal_forward_prediction(r["ast"]) == r["gold"]
                            for r in rows if r["generation_mode"] == "chain"))
        chain = [r for r in rows if r["generation_mode"] == "chain"]
        self.assertTrue(any(r["ast"]["premises"][0]["op"] not in {"atom", "not"} for r in chain))
        for row in general:
            supported = problem_atoms({"premises": row["ast"]["premises"], "query": row["ast"]["premises"][0]})
            self.assertEqual(len(supported), row["n_atoms"])

    def test_exact_ast_hash_and_generation_metadata_are_checked(self):
        for field, value in (("ast_sha256", "bad"), ("generator_version", "old"), ("generation_mode", "other")):
            rows = deepcopy(self.records)
            rows[0][field] = value
            with self.assertRaises(ValueError):
                validate_manifest(rows)

    def test_detects_prompt_gold_and_split_corruption(self):
        for field, value in (("prompt", "mismatched text"), ("gold", "MAYBE"), ("split", "test")):
            rows = deepcopy(self.records)
            if field == "split":
                value = "validation" if rows[1][field] == "test" else "test"
            rows[1][field] = value
            with self.assertRaises(ValueError):
                validate_manifest(rows)
        with self.assertRaises(ValueError):
            validate_manifest(self.records[:-1])

    def test_invalid_configuration(self):
        for field, value in (("max_atoms", 9), ("max_atoms", 2), ("variants_per_family", 3),
                             ("candidates", 0), ("seed", True), ("split_ratios", [.6, .2, .3])):
            cfg = config()
            cfg["dataset"][field] = value
            with self.assertRaises(ValueError):
                make_manifest(cfg)

    def test_transformations_cannot_cross_family_boundaries(self):
        rows = deepcopy(self.records)
        renamed = next(row for row in rows if row["family"] == "rename")
        renamed["ast"]["premises"].reverse()
        import hashlib
        import json
        renamed["ast_sha256"] = hashlib.sha256(json.dumps(renamed["ast"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        from prompt_fragility.generate import render_prompt
        renamed["prompt"] = render_prompt(renamed["ast"], renamed["rendering"]["atom_names"])
        with self.assertRaisesRegex(ValueError, "Renaming may not reorder"):
            validate_manifest(rows)


if __name__ == "__main__":
    unittest.main()
