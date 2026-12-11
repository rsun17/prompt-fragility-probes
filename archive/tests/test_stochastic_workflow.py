"""Offline program checks only. No pretrained weights, MPS job, or study data."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from prompt_fragility.generate import make_manifest
from prompt_fragility.io import digest, read_json, write_json
from prompt_fragility.stochastic_design import (
    build_schedule, estimate_targets, measurement_summary, noise_gate, paired_mse_interval,
    select_calibration, stage_rows, validate_config)
from prompt_fragility.stochastic_runner import (
    BudgetSession, SamplingBackend, collect, load_rows, preflight_checks)
from prompt_fragility.stochastic_learning import (
    fit_signed, evaluate_signed, fit_h2, stability_diagnostic, permute_training_targets)

REPO = Path(__file__).resolve().parents[1]


def config():
    return validate_config(read_json(REPO/"configs/stochastic_pilot.json"))


@pytest.fixture(scope="module")
def pool():
    c = {"dataset": {"candidates": 32, "max_atoms": 8, "seed": 20261121, "phase": "pilot",
                     "variants_per_family": 4, "split_ratios": [.5, .2, .3]}}
    return select_calibration(make_manifest(c), count=16)


class Fixture:
    """Deliberately imperfect deterministic fake; scientific gates reject it."""
    def infer(self, row, capture_features):
        rng = np.random.default_rng(row["sample_seed"])
        label = "YES" if rng.random() < .5 else "NO"
        text = "Answer: " + label
        if row["sample_seed"] % 7 == 0:
            text = "unfinished"
        arrays = {f"{kind}_{layer}": rng.normal(size=8) for kind in ("prompt", "answer")
                  for layer in (9, 18, 27, 36)} if capture_features else {}
        return {"response": text, "truncated": False, "generated_token_ids": [1, int(label == "YES"), 0],
                "input_tokens": 2, "output_tokens": 3, "elapsed_s": .01,
                "observables": {"yes_probability": .5, "margin": 0., "entropy": .69},
                "feature_costs": {"answer_s": .001}, "features": arrays,
                "token_alignment": None}


def fake_collect(root, pool, stage="m2", max_records=None):
    c = config()
    schedule = build_schedule(pool, c["measurement"]["seed"])
    result = collect(c, schedule, root, stage, Fixture(), synthetic=True,
                     verify_measurements=False, max_records=max_records)
    return c, schedule, result


def test_config_restores_core_and_rejects_silent_changes():
    c = config()
    for section, key, value in [
        ("model", "do_sample", False), ("model", "top_k", 50),
        ("dataset", "source_correct_filter", True), ("budget", "pilot_cap_s", 22000),
        ("measurement", "noise_ratio_max", .9)]:
        broken = deepcopy(c)
        broken[section][key] = value
        with pytest.raises(ValueError):
            validate_config(broken)


def test_input_only_selection_and_nested_independent_schedule(pool):
    c = config()
    s = build_schedule(pool, c["measurement"]["seed"])
    assert [len(stage_rows(s, stage)) for stage in ("preflight", "m2", "m4", "m8")] == [24, 280, 536, 1048]
    assert stage_rows(s, "m2") == s[:280]
    assert stage_rows(s, "m4") == s[:536]
    assert len({r["structure_id"] for r in s}) == 16
    assert len({r["sample_seed"] for r in s if r["role"] != "repeat_check"}) == 1040
    originals = [r for r in pool if r["family"] == "original"]
    assert len({(r["generation_mode"], r["gold"]) for r in originals[:4]}) == 4
    assert {r["block"] for r in s if r["role"] == "measurement"} == {"A", "B"}
    # Alter hypothetical past outcomes: input-only selection remains identical.
    enriched = [dict(r, previous_correct=False, previous_rewrite_failures=99) for r in pool]
    chosen = select_calibration(enriched, count=16)
    assert {r["source_id"] for r in chosen} == {r["source_id"] for r in pool}
    for r in s:
        if r["repeat_of"]:
            original = next(x for x in s if x["record_id"] == r["repeat_of"])
            assert r["sample_seed"] == original["sample_seed"]


def test_wrong_originals_retained_and_signed_improvement(pool, tmp_path):
    c, schedule, _ = fake_collect(tmp_path, pool)
    rows = load_rows(tmp_path, schedule, c)
    assert any(not r["correct"] for r in rows if r["role"] == "feature")
    targets = estimate_targets(schedule, rows, 2)
    assert len(targets) == 16
    forced = deepcopy(rows)
    for r in forced:
        if r["role"] == "measurement":
            r["correct"] = r["family"] != "original"
    improved = estimate_targets(schedule, forced, 2)
    assert all(r["delta"] == -1 for r in improved)
    with pytest.raises(ValueError, match="incomplete"):
        estimate_targets(schedule, rows[:-1], 2)
    with pytest.raises(ValueError, match="Duplicate"):
        estimate_targets(schedule, rows + rows[:1], 2)


def test_noise_gate_is_original_formula_not_failure_count():
    def target(a, b):
        return {"blocks": {"A": {"combined": a}, "B": {"combined": b}}}
    values = [target(-.5, -.5), target(.5, .5)]
    assert noise_gate(values)["passed"]
    assert noise_gate(values)["ratio"] == 0
    assert not noise_gate([target(0, 0), target(0, 0)])["passed"]
    values = [target(-1, .5), target(1, -.5)]
    got = noise_gate(values)
    assert got["estimated_noise_variance"] == pytest.approx(.5625)
    assert got["observed_variance"] == pytest.approx(.125)
    assert not got["passed"]


def test_resume_and_partial_write_recovery_match_uninterrupted(pool, tmp_path):
    a, b = tmp_path/"uninterrupted", tmp_path/"resumed"
    c, schedule, _ = fake_collect(a, pool)
    fake_collect(b, pool, max_records=4)
    prefix = (b/"responses.jsonl").read_bytes()
    with (b/"responses.jsonl").open("ab") as f:
        f.write(b'{"interrupted":')
    with pytest.raises(ValueError, match="Interrupted"):
        load_rows(b, schedule, c)
    assert len(load_rows(b, schedule, c, allow_partial=True)) == 4
    fake_collect(b, pool)
    assert (b/"responses.jsonl").read_bytes().startswith(prefix)
    assert (a/"responses.jsonl").read_bytes() == (b/"responses.jsonl").read_bytes()
    assert not preflight_checks(load_rows(b, schedule, c), b)["passed"]
    # Matching fake results cannot masquerade as a real preflight.
    assert preflight_checks(load_rows(b, schedule, c), b)["synthetic"]


def test_corruption_refused_before_tail_repair(pool, tmp_path):
    c, schedule, _ = fake_collect(tmp_path, pool, max_records=4)
    path = tmp_path/"responses.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["correct"] = not rows[0]["correct"]
    bad = "".join(json.dumps(r)+"\n" for r in rows).encode() + b'{"partial'
    path.write_bytes(bad)
    with pytest.raises(ValueError, match="integrity"):
        fake_collect(tmp_path, pool)
    assert path.read_bytes() == bad


def test_feature_tamper_and_role_leak_rejected(pool, tmp_path):
    c, schedule, _ = fake_collect(tmp_path, pool, max_records=1)
    row = load_rows(tmp_path, schedule, c)[0]
    (tmp_path/row["feature_path"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="feature file"):
        load_rows(tmp_path, schedule, c)


def test_no_new_query_at_budget_boundary(pool, tmp_path):
    c = config()
    schedule = build_schedule(pool, c["measurement"]["seed"])
    with patch("prompt_fragility.stochastic_runner.time.monotonic", return_value=100):
        result = collect(c, schedule, tmp_path, "m2", Fixture(), deadline=279,
                         synthetic=True, verify_measurements=False)
    assert result["new_records"] == 0
    assert not (tmp_path/"responses.jsonl").exists()


def test_budget_reserves_across_sessions_and_refuses_abandoned_session(tmp_path):
    path = tmp_path/"budget.json"
    BudgetSession.initialize(path)
    with patch("prompt_fragility.stochastic_runner.time.monotonic", side_effect=[10., 17.]):
        with BudgetSession(path, "pilot", 100):
            active = read_json(path)
            assert active["sessions"][0]["charged_s"] == 100
    assert read_json(path)["sessions"][0]["charged_s"] == 7
    state = read_json(path)
    state["sessions"].append({"category": "pilot", "status": "active", "charged_s": 90})
    write_json(path, state)
    with pytest.raises(ValueError, match="Unclosed"):
        with BudgetSession(path, "pilot", 100):
            pass


def test_six_hour_and_project_budget_do_not_reset(tmp_path):
    path = tmp_path/"budget.json"
    BudgetSession.initialize(path)
    state = read_json(path)
    state["sessions"] = [{"category": "pilot", "status": "finished", "charged_s": 21599}]
    write_json(path, state)
    with patch("prompt_fragility.stochastic_runner.time.monotonic", side_effect=[0., .5]):
        with BudgetSession(path, "pilot", 100) as session:
            assert session.allowance == 1
    state = read_json(path)
    state["sessions"].append({"category": "main", "status": "finished", "charged_s": 144000})
    write_json(path, state)
    with pytest.raises(ValueError, match="No positive"):
        with BudgetSession(path, "pilot", 100):
            pass


def test_sampling_policy_seed_resume_and_gold_blindness():
    import torch
    from test_inference import TinyTokenizer, fake_model
    c = config()
    c["model"]["layers"] = [1, 2]
    model = fake_model()
    seen = []
    def sampled(**kwargs):
        seen.append(kwargs)
        label = 12 if torch.rand(()).item() < .5 else 13
        return fake_model([10, 11, label, 0]).generate(**kwargs)
    model.generate = sampled
    engine = SamplingBackend(c, _model=model, _tokenizer=TinyTokenizer(), _test_device="cpu")
    row = {"prompt": "P:", "sample_seed": 1234, "gold": "YES", "n_atoms": 3, "n_premises": 2}
    a = engine.infer(row, True)
    torch.rand(100)
    b = engine.infer(dict(row, gold="NO"), True)
    assert a["generated_token_ids"] == b["generated_token_ids"]
    assert a["observables"] == b["observables"]
    assert seen[0]["do_sample"] is True and seen[0]["temperature"] == .7
    assert seen[0]["top_k"] == 0 and seen[0]["top_p"] == 1
    assert seen[0]["output_logits"] is True and seen[0]["output_scores"] is False
    assert a["observables"]["yes_probability"] == pytest.approx(1/(1+np.exp(-2)), abs=1e-6)
    labels = {engine.infer(dict(row, sample_seed=i), False)["response"] for i in range(12)}
    assert len(labels) == 2
    for key in a["features"]:
        np.testing.assert_array_equal(a["features"][key], b["features"][key])


def learning_data(tmp_path):
    rng = np.random.default_rng(7)
    rows, targets = [], []
    for split, count in (("train", 8), ("validation", 4), ("test", 4)):
        for i in range(count):
            sid = f"{split}-{i}"
            value = float(rng.uniform(-.7, .7))
            feature = f"features/{sid}.npz"
            (tmp_path/"features").mkdir(exist_ok=True)
            arrays = {f"{kind}_{layer}": rng.normal(size=4) for kind in ("prompt", "answer") for layer in (1, 2)}
            arrays["answer_1"][0] = value
            np.savez(tmp_path/feature, **arrays)
            rows.append({"source_id": sid, "record_id": sid, "structure_id": sid, "split": split,
                         "role": "feature", "feature_path": feature, "correct": i % 2 == 0,
                         "response": "Answer: YES", "observables": {"margin": .5, "n_atoms": 3}})
            family = {f: value + j*.03 for j, f in enumerate(("reorder", "rename", "template"))}
            targets.append({"source_id": sid, "structure_id": sid, "split": split,
                            "family_delta": family, "blocks": {b: {"delta": dict(family)} for b in ("A", "B")}})
    c = config()
    c["model"]["layers"] = [1, 2]
    c["learning"].update(alphas=[1.0], tree_depths=[1], text_max_features=[16])
    train = [t for t in targets if t["split"] == "train"]
    valid = [t for t in targets if t["split"] == "validation"]
    test = [t for t in targets if t["split"] == "test"]
    return c, rows, train, valid, test


def test_signed_fit_mse_selection_and_test_label_isolation(tmp_path):
    c, rows, train, valid, test = learning_data(tmp_path)
    fitted = fit_signed(c, rows, train, valid, tmp_path)
    assert fitted["selection"]["criterion"] == "validation_mse"
    assert not fitted["selection"]["test_outcomes_used"]
    report = evaluate_signed(fitted, test, repetitions=100)
    changed = deepcopy(test)
    for row in changed:
        row["family_delta"] = {f: -v for f, v in row["family_delta"].items()}
    second = evaluate_signed(fitted, changed, repetitions=100)
    assert report["baseline_predictions"] == second["baseline_predictions"]
    assert report["augmented_predictions"] == second["augmented_predictions"]
    assert sum(not r["correct"] for r in rows if r["split"] == "train") == 4
    assert set(fitted["rows"]) == {r["source_id"] for r in rows}
    for trace in fitted["selection"]["crossfit_evidence"]:
        if trace["kind"] == "crossfit_fold":
            assert not set(trace["train_groups"]) & set(trace["heldout_groups"])
    broken = deepcopy(train)
    broken[0]["split"] = "test"
    with pytest.raises(ValueError, match="partition"):
        fit_signed(c, rows, broken, valid, tmp_path)
    leaked = deepcopy(rows)
    leaked[0]["role"] = "measurement"
    with pytest.raises(ValueError, match="measurement"):
        fit_signed(c, leaked, train, valid, tmp_path)


def test_h2_never_reads_excluded_family_labels(tmp_path):
    c, rows, train, valid, _ = learning_data(tmp_path)
    with patch("prompt_fragility.stochastic_learning.fit_signed", return_value="sentinel") as fitting:
        result = fit_h2(c, rows, train, valid, tmp_path)
    for (excluded, _), call in zip(result.items(), fitting.call_args_list):
        assert excluded not in call.kwargs["families"]
        for target in call.args[2] + call.args[3]:
            assert excluded not in target["family_delta"]


def test_paired_mse_bootstrap_signs_and_determinism():
    y = [-.5, -.2, .2, .5]
    good = paired_mse_interval(y, [0]*4, y, repetitions=100)
    assert good["interpretation"] == "supports_H1"
    bad = paired_mse_interval(y, y, [0]*4, repetitions=100)
    assert bad["interpretation"] == "no_supported_improvement"
    assert good == paired_mse_interval(y, [0]*4, y, repetitions=100)


def test_real_driver_rejects_unapproved_run_before_loading(tmp_path):
    spec = importlib.util.spec_from_file_location("stochastic_driver_test", REPO/"scripts/run_stochastic_pilot.py")
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    with patch.object(driver, "inputs", return_value=({"package_hash": "x"}, config(), [])), \
            patch.object(driver, "SamplingBackend") as backend:
        with pytest.raises(ValueError, match="approval"):
            driver.run(tmp_path, "preflight", False, "x", None, 1000)
        backend.assert_not_called()
    with pytest.raises(ValueError, match="Worker"):
        driver.worker(tmp_path, "preflight", 1, None, "")


def test_watchdog_terminates_worker_and_charges_session(tmp_path):
    import subprocess
    spec = importlib.util.spec_from_file_location("stochastic_watchdog_test", REPO/"scripts/run_stochastic_pilot.py")
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    ledger = tmp_path/"budget.json"
    BudgetSession.initialize(ledger)
    class Child:
        pid = 999999
        returncode = -15
        calls = 0
        def wait(self, timeout=None):
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired("offline fake", timeout)
    with patch.object(driver, "LEDGER", ledger), \
            patch.object(driver, "inputs", return_value=({"package_hash": "x"}, config(), [{"level": 0}])), \
            patch.object(driver, "load_rows", return_value=[]), \
            patch.object(driver.subprocess, "Popen", return_value=Child()) as process, \
            patch.object(driver.os, "killpg") as kill:
        result = driver.run(tmp_path, "preflight", True, "x", None, 300)
    assert result["status"] == "watchdog_stopped"
    kill.assert_called_once()
    assert process.call_args.kwargs["env"]["HF_HUB_OFFLINE"] == "1"
    assert read_json(ledger)["sessions"][0]["status"] == "finished"


def test_stability_uses_frozen_methods_and_keeps_primary_predictions(tmp_path):
    c, rows, train, valid, test = learning_data(tmp_path)
    extras = []
    for primary in [r for r in rows if r["split"] == "test"][:2]:
        primary["answer"] = "YES"
        for repeat in (1, 2):
            row = {**primary, "role": "stability", "record_id": primary["source_id"] + f"-extra-{repeat}",
                   "elapsed_s": 1., "feature_costs": {"answer_s": .1}}
            extras.append(row)
    fitted = fit_signed(c, rows, train, valid, tmp_path, extra_features=extras)
    before = evaluate_signed(fitted, test, repetitions=100)
    report = stability_diagnostic(fitted, test)
    after = evaluate_signed(fitted, test, repetitions=100)
    assert before == after
    assert report["groups"] == 2 and report["same_readable_label_groups"] == 2
    assert report["extra_response_measured_s"] == pytest.approx(4.4)
    assert report["prediction_ranges"]["augmented"] == [0., 0.]
    assert report["paired_mse_gain_by_response"][0] == report["paired_mse_gain_by_response"][1]


def test_permutation_control_keeps_blocks_together_and_test_unchanged(tmp_path):
    _, _, train, valid, test = learning_data(tmp_path)
    all_targets = train + valid + test
    shuffled = permute_training_targets(all_targets, seed=17)
    assert shuffled[-len(test):] == test
    assert [r["source_id"] for r in shuffled] == [r["source_id"] for r in all_targets]
    for row in shuffled:
        assert row["family_delta"] == row["blocks"]["A"]["delta"] == row["blocks"]["B"]["delta"]


def test_extension_refuses_quality_pass_and_insufficient_remaining_time(pool, tmp_path):
    spec = importlib.util.spec_from_file_location("stochastic_extension_test", REPO/"scripts/run_stochastic_pilot.py")
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    c, schedule, _ = fake_collect(tmp_path, pool)
    rows = load_rows(tmp_path, schedule, c)
    write_json(tmp_path/"runtime.json", {"sessions": [{}, {}]})
    with patch.object(driver, "preflight_checks", return_value={"passed": True}), \
            patch.object(driver, "measurement_summary", return_value={"H1_measurement_gate": {"passed": True}}):
        with pytest.raises(ValueError, match="already passed"):
            driver.stage_guard(tmp_path, "m4", rows, c, schedule)
    ledger = tmp_path/"budget.json"
    BudgetSession.initialize(ledger)
    state = read_json(ledger)
    state["sessions"].append({"category": "pilot", "status": "finished", "charged_s": 21599})
    write_json(ledger, state)
    with pytest.raises(ValueError, match="remaining six-hour"):
        driver.extension_time_guard("m4", rows, schedule, ledger)


def test_failed_independent_check_preserves_answer_and_stops(pool, tmp_path):
    c = config()
    schedule = build_schedule(pool, c["measurement"]["seed"])
    with patch("prompt_fragility.stochastic_runner.verify_direct", return_value={"status": "failed"}):
        with pytest.raises(ValueError, match="raw answer preserved"):
            collect(c, schedule, tmp_path, "preflight", Fixture(), synthetic=False)
    assert len(load_rows(tmp_path, schedule, c)) == 1
    with pytest.raises(ValueError, match="saved independent"):
        collect(c, schedule, tmp_path, "preflight", Fixture(), synthetic=False)
