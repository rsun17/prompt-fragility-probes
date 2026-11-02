import unittest
from unittest.mock import patch
from prompt_fragility.audit import replay, resample, paired_bootstrap, evaluate_spec, measure_ranking_cost


def fixture(n=3):
    sources = [{"source_id": str(i), "structure_id": str(i), "correct": True, "elapsed_s": 1,
                "feature_costs": {"prompt_s": .1, "answer_s": .2}} for i in range(n)]
    panels = [{"source_id": str(i), "record_id": f"{i}:{j}", "panel_order": j,
               "family": ("reorder", "rename", "template")[j % 3], "elapsed_s": 1,
               "correct": not (i == 0 and j == 0), "observables": {"yes_probability": .8}}
              for i in range(n) for j in range(12)]
    return sources, panels


class AuditTests(unittest.TestCase):
    def test_known_early_stop_and_boundary(self):
        s, p = fixture(2)
        r = replay(s, p, {"0": 2, "1": 1}, budget_fraction=2/24, trace=True)
        self.assertEqual(r["discoveries"], 1)
        self.assertEqual(r["completed_calls"], 2)
        self.assertEqual(r["attempted_calls"], 3)
        self.assertEqual(r["boundary_overrun_s"], 1)
        self.assertIsNone(r["events"][-1]["failure"])

    def test_feature_cost_reduces_discovery(self):
        s, p = fixture(2)
        self.assertEqual(replay(s, p, {"0": 1, "1": 0}, budget_fraction=1/24)["discoveries"], 1)
        self.assertEqual(replay(s, p, {"0": 1, "1": 0}, budget_fraction=1/24, feature_kind="answer")["discoveries"], 0)

    def test_common_costs_charge_panel_budget_queries_and_source_scan(self):
        s, p = fixture(2)
        for row in s:
            row["feature_costs"].update(overhead_s=.4, confidence_s=.6)
        for row in p:
            row["feature_costs"] = {"overhead_s": .2, "confidence_s": .3,
                                    "prompt_s": 100, "answer_s": 100}
        result = replay(s, p, {"0": 1, "1": 0}, budget_fraction=2/24)
        self.assertEqual(result["exhaustive_panel_s"], 36)
        self.assertEqual(result["budget_s"], 3)
        self.assertEqual(result["source_scan_s"], 4)
        self.assertEqual(result["feature_and_ranking_s"], 0)
        self.assertEqual(result["completed_calls"], 2)
        self.assertEqual(result["actual_attempted_s"], 4.5)
        self.assertEqual(result["boundary_overrun_s"], 1.5)

    def test_invalid_common_cost_is_rejected(self):
        for value in (-.1, float("nan"), float("inf")):
            s, p = fixture(1)
            p[0]["feature_costs"] = {"confidence_s": value}
            with self.assertRaises(ValueError):
                replay(s, p, {"0": 1})

    def test_frozen_ranking_cost_is_charged(self):
        s, p = fixture(1)
        spec = {"policy": "ranked", "scores": {"0": 1}, "ranking_s": .1}
        r = evaluate_spec(s, p, spec, fraction=1/12)["runs"][0]
        self.assertEqual(r["discoveries"], 0)
        self.assertEqual(r["feature_and_ranking_s"], .1)

    def test_ranking_timing_averages_fixed_seeds_without_panel_access(self):
        s, _ = fixture(3)
        for policy in ("ranked", "random", "breadth_first", "peek2"):
            with patch("prompt_fragility.audit.perf_counter", side_effect=[0., .25, 1., 1.75]):
                elapsed = measure_ranking_cost(s, {str(i): i for i in range(3)},
                                               policy=policy, seeds=(1, 2))
            self.assertEqual(elapsed, .5)

    def test_missing_panel_cannot_be_treated_as_success(self):
        s, p = fixture()
        with self.assertRaises(ValueError): replay(s, p[:-1], policy="random")

    def test_peek_failures_count_once_and_are_charged(self):
        s, p = fixture(1)
        r = replay(s, p, policy="peek2", budget_fraction=1)
        self.assertEqual((r["discoveries"], r["completed_calls"]), (1, 1))

    def test_uncompleted_second_peek_cannot_supply_ranking_information(self):
        s, p = fixture(1)
        p[0]["correct"] = True
        p[1]["observables"] = {}  # Unavailable until the call completes.
        result = replay(s, p, policy="peek2", budget_fraction=1.5/12, trace=True)
        self.assertEqual(result["completed_calls"], 1)
        self.assertEqual(result["attempted_calls"], 2)
        self.assertIsNone(result["events"][-1]["failure"])

    def test_invalid_completed_peek_probability_is_rejected(self):
        s, p = fixture(1)
        p[0]["correct"] = True
        p[1]["observables"]["yes_probability"] = float("nan")
        with self.assertRaises(ValueError):
            replay(s, p, policy="peek2", budget_fraction=1)

    def test_forbidden_h2_peeking(self):
        s, p = fixture()
        with self.assertRaises(ValueError): replay(s, p, policy="peek2", families=("rename",))

    def test_single_family_audit_reveals_only_that_family(self):
        s, p = fixture(1)
        p[4]["correct"] = False
        result = replay(s, p, {"0": 1}, families=("rename",), budget_fraction=.5, trace=True)
        self.assertEqual(result["exhaustive_panel_s"], 4)
        self.assertEqual(result["discoveries"], 1)
        self.assertEqual([r["record_id"] for r in result["events"]], ["0:1", "0:4"])

    def test_panel_family_schedule_and_family_subset_are_checked(self):
        s, p = fixture(1)
        for families in ((), ("rename", "rename"), ("unknown",)):
            with self.assertRaises(ValueError):
                replay(s, p, {"0": 1}, families=families)
        p[1]["panel_order"] = 13
        with self.assertRaises(ValueError):
            replay(s, p, {"0": 1})

    def test_bootstrap_duplicate_groups_are_distinct_units(self):
        s, p = fixture()
        specs = [{"policy": "ranked", "scores": {"0": 1, "1": 0, "2": 0}}]
        ss, pp, (sp,) = resample(s, p, specs, [0, 0, 0])
        r = replay(ss, pp, sp["scores"], budget_fraction=1)
        self.assertEqual(r["discoveries"], 3)

    def test_bootstrap_occurrence_ids_preserve_fixed_policy_tie_order(self):
        s, p = fixture(5)
        for policy in ("ranked", "random", "breadth_first", "peek2"):
            spec = {"policy": policy, "scores": {str(i): 0 for i in range(5)}}
            original = evaluate_spec(s, p, spec, fraction=.2, trace=True)["runs"][0]
            ss, pp, (copied_spec,) = resample(s, p, (spec,), [4, 3, 2, 1, 0])
            copied = evaluate_spec(ss, pp, copied_spec, fraction=.2, trace=True)["runs"][0]
            self.assertEqual(original["discoveries"], copied["discoveries"])
            self.assertEqual([e["record_id"] for e in original["events"]],
                             [e["record_id"].split(":bootstrap:")[0] for e in copied["events"]])

    def test_identical_policies_have_zero_paired_interval(self):
        s, p = fixture()
        spec = {"policy": "ranked", "scores": {"0": 1, "1": 0, "2": 0}}
        r = paired_bootstrap(s, p, spec, spec, repetitions=30)
        self.assertEqual(r["ci95"], [0., 0.])

    def test_future_outcome_does_not_affect_early_trace(self):
        s, p = fixture(2)
        scores = {"0": 0, "1": 1}
        a = replay(s, p, scores, budget_fraction=1/24, trace=True)
        p[-1]["correct"] = False
        b = replay(s, p, scores, budget_fraction=1/24, trace=True)
        self.assertEqual(a["events"], b["events"])


if __name__ == "__main__": unittest.main()
