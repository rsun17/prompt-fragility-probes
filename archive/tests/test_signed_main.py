"""Offline main-workflow checks. All generated responses are explicit fixtures."""
from collections import Counter
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from prompt_fragility.generate import make_manifest
from prompt_fragility.io import digest, read_json, read_jsonl, write_json
from prompt_fragility.signed_main import (build_schedules, learner_features, measurement_diagnostics,
                                        validate_config, validate_pool)
from prompt_fragility.stochastic_runner import collect, load_rows
from prompt_fragility.execution_v2.budget import migrate, summary

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def driver():
    spec = importlib.util.spec_from_file_location("signed_main_driver", REPO / "scripts/run_signed_main.py")
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


@pytest.fixture(scope="module")
def setup():
    c = validate_config(read_json(REPO / "configs/signed_main_120.json"))
    excluded = read_json(REPO / "runs/balanced_pilot_2026-11-22/excluded_from_main.json")["structure_ids"]
    pool = make_manifest(c, excluded)
    main, stability = build_schedules(pool, c, excluded)
    return c, excluded, pool, main, stability


class Fixture:
    def infer(self, row, capture_features):
        from test_stochastic_workflow import Fixture as Existing
        result = Existing().infer(row, capture_features)
        if not capture_features:
            result.update(observables={}, token_alignment=None,
                          measurement_diagnostics="not_collected_label_only_v2",
                          feature_costs={"prompt_s": 0., "answer_s": 0., "confidence_s": 0., "overhead_s": 0.})
        return result


def test_counts_coverage_splits_and_no_pilot_leakage(setup):
    c, excluded, pool, main, stability = setup
    assert validate_pool(pool, excluded)["split_counts"] == {"train": 60, "validation": 24, "test": 36}
    assert len(pool) == 1560 and len(main) == 3960 and len(stability) == 40
    assert Counter(r["role"] for r in main) == {"feature": 120, "measurement": 3840}
    assert Counter(r["split"] for r in main) == {"train": 1980, "validation": 792, "test": 1188}
    assert len({(r["generation_mode"], r["gold"]) for r in main[:4]}) == 4
    assert all(r["role"] == "feature" and r["split"] == "train" for r in main[:4])
    for source in (r for r in pool if r["family"] == "original"):
        for block in ("A", "B"):
            group = [r for r in main if r["source_id"] == source["source_id"] and r["block"] == block]
            assert Counter(r["family"] for r in group) == {"original": 4, "reorder": 4, "rename": 4, "template": 4}
            for family in ("reorder", "rename", "template"):
                assert len({r["pool_record_id"] for r in group if r["family"] == family}) == 4
    assert Counter((r["generation_mode"], r["gold"]) for r in stability) == {
        (mode, gold): 10 for mode in ("chain", "general_boolean") for gold in ("YES", "NO")}
    assert {r["split"] for r in stability} == {"test"}
    assert len({r["sample_seed"] % 2**32 for r in main + stability}) == 4000
    assert build_schedules(pool, c, excluded) == (main, stability)
    with pytest.raises(ValueError, match="leaked"):
        validate_pool(pool, excluded + [pool[0]["structure_id"]])


@pytest.mark.parametrize("section,key,value", [
    ("measurement", "noise_ratio_role", "gate"), ("measurement", "noise_ratio_reference", .6),
    ("measurement", "answers_per_variant_per_block", 2), ("dataset", "source_correct_filter", True),
    ("dataset", "candidates", 119), ("model", "temperature", 0),
    ("model", "max_new_tokens", 512), ("budget", "hard_cap_s", 65*3600+1)])
def test_silent_protocol_changes_rejected(setup, section, key, value):
    c = deepcopy(setup[0]); c[section][key] = value
    with pytest.raises(ValueError): validate_config(c)


def test_high_noise_and_zero_variance_are_diagnostics_not_admission():
    path = REPO / "runs/balanced_pilot_2026-11-22"
    schedule = read_jsonl(path / "schedule.jsonl"); rows = read_jsonl(path / "responses.jsonl")
    result = measurement_diagnostics(schedule, rows)
    h1 = result["H1_measurement_diagnostic"]
    assert h1["ratio"] == pytest.approx(.5756079027355623)
    assert not h1["at_or_below_reference"] and not h1["blocks_H1"]
    assert not result["main_authorized"] and "H1_measurement_gate" not in result
    assert all(not d["blocks_H1"] for d in result["family_measurement_diagnostics"].values())
    zero = deepcopy(rows)
    for r in zero: r["correct"] = False
    result = measurement_diagnostics(schedule, zero)["H1_measurement_diagnostic"]
    assert result["ratio"] is None and result["reason"] == "zero_variance" and not result["blocks_H1"]
    with pytest.raises(ValueError, match="incomplete"):
        measurement_diagnostics(schedule, rows[:-1])


def test_paired_mse_noise_identity_does_not_remove_finite_noise():
    target = np.array([-.2, .1, .4]); b = np.array([0., .2, -.1]); a = np.array([-.1, .1, .3])
    noise = np.array([.1, -.3, .2])
    clean = (b-target)**2 - (a-target)**2
    observed = [(b-target-e)**2 - (a-target-e)**2 for e in (noise, -noise)]
    assert np.allclose(observed[0], clean + 2*(a-b)*noise)
    assert not np.allclose(observed[0], clean)
    assert np.allclose(np.mean(observed, axis=0), clean)


def test_exact_prefix_resume_corruption_and_synthetic_science_rejection(setup, driver, tmp_path):
    c, _, pool, schedule, _ = setup
    # Full 3960-row fake path tests the exact planned count, never a language model.
    output = tmp_path / "resumed"
    collect(c, schedule, output, "m4", Fixture(), max_records=4, synthetic=True, verify_measurements=False)
    prefix = (output / "responses.jsonl").read_bytes()
    with (output / "responses.jsonl").open("ab") as stream: stream.write(b'{"interrupted":')
    driver.validated_rows(output, schedule, c, repair=True, production=False)
    assert (output / "responses.jsonl").read_bytes() == prefix
    got = collect(c, schedule, output, "m4", Fixture(), synthetic=True, verify_measurements=False)
    assert got["new_records"] == 3956 and got["stage_complete"]
    assert (output / "responses.jsonl").read_bytes().startswith(prefix)
    rows = driver.validated_rows(output, schedule, c, production=False)
    assert len(rows) == 3960
    assert collect(c, schedule, output, "m4", Fixture(), synthetic=True, verify_measurements=False)["new_records"] == 0
    with pytest.raises(ValueError, match="Synthetic"):
        driver.validated_rows(output, schedule, c)
    enriched = learner_features(pool, rows)
    assert len(enriched) == 120 and all(r["role"] == "feature" for r in enriched)
    assert any(not r["correct"] for r in enriched)
    assert all(r["observables"]["n_atoms"] == r["n_atoms"] for r in enriched)
    assert measurement_diagnostics(schedule, rows)["independent_groups"] == 120
    # A modified completed answer must fail before repair can erase evidence.
    raw = (output / "responses.jsonl").read_bytes()
    lines = raw.splitlines(keepends=True)
    changed = json.loads(lines[0]); changed["response"] = "Changed response"
    corrupt = json.dumps(changed).encode() + b'\n' + b''.join(lines[1:]) + b'{"tail":'
    (output / "responses.jsonl").write_bytes(corrupt)
    with pytest.raises(ValueError, match="integrity"):
        driver.validated_rows(output, schedule, c, repair=True, production=False)
    assert (output / "responses.jsonl").read_bytes() == corrupt


def test_authorization_and_recovery_fail_before_model_load(driver, setup, tmp_path):
    c, _, _, schedule, _ = setup
    package = {"package_hash": "frozen"}
    with patch.object(driver, "inputs", return_value=(package, c, schedule)), \
         patch.object(driver, "LabelOnlyBackend", side_effect=AssertionError("Must not load model")):
        with pytest.raises(ValueError, match="Separate user approval"):
            driver.run(tmp_path, "main", 4, True, "frozen", 600)
        write_json(tmp_path / "AUTHORIZATION.json", {"package_hash": "frozen", "main_answers": 3960,
            "stability_answers": 40, "main_inference_authorized": True, "uploads_authorized": False,
            "approval_reference": "Offline test fixture only"})
        with pytest.raises(ValueError, match="Only four-answer"):
            driver.run(tmp_path, "main", 5, True, "frozen", 600)
        with pytest.raises(FileNotFoundError):
            driver.run(tmp_path, "main", 3960, True, "frozen", 600)
        with pytest.raises(ValueError, match="budget wrapper"):
            driver.worker(tmp_path, "main", 4, 1000, None)
        with pytest.raises(ValueError, match="Separate user approval"):
            driver.run(tmp_path, "stability", 40, True, "frozen", 600)


def test_budget_preserves_history_and_analysis_reserve(driver, tmp_path):
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    write_json(old, {"schema_version": 1, "project_cap_s": 144000, "sessions": [
        {"status": "finished", "charged_s": 28197.10351350098, "category": "history"}]})
    # Use a realistic v2 migration source within the original allocation capacity.
    data = read_json(old); data["sessions"][0]["charged_s"] = 10548.009549125003; write_json(old, data)
    migrate(old, new)
    before = deepcopy(read_json(new)["sessions"])
    with patch("prompt_fragility.execution_v2.budget.time.monotonic", side_effect=[10., 20.]):
        with driver.collection_session(600, "main", new) as session:
            assert session.scope == "main"
    state = read_json(new)
    assert state["sessions"][:len(before)] == before
    assert state["sessions"][-1]["activity"] == "main_collection"
    s = summary(new)
    assert s["charged_s"] == pytest.approx(10558.009549125003)
    assert s["scope_remaining_s"]["analysis"] == 14400
    assert s["scope_remaining_s"]["stability"] == 3600
    assert s["planning_target_s"] == 216000 and s["hard_cap_s"] == 234000


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_invalid_session_requests_refused(driver, value):
    with pytest.raises(ValueError, match="Positive finite"):
        with driver.collection_session(value, "main"): pass


def test_runtime_guard_never_uses_accuracy(driver, setup, tmp_path):
    c, _, _, schedule, _ = setup
    write_json(tmp_path / "timing_reference.json", read_json(driver.PILOT / "analysis.json")["runtime_planning"])
    rows = [{"role": "measurement", "family": "original", "elapsed_s": 35., "feature_costs": {}, "correct": True}]
    status = {"scope_remaining_s": {"analysis": 14400, "stability": 3600},
              "charged_s": 7.832528753750273*3600, "hard_cap_s": 234000, "planning_target_s": 216000}
    with patch.object(driver, "budget_summary", return_value=status):
        first = driver.resource_forecast(tmp_path, c, schedule, rows)
        rows[0]["correct"] = False
        assert first == driver.resource_forecast(tmp_path, c, schedule, rows)
        assert first["within_hard_cap"]
        rows[0]["elapsed_s"] = 3500
        assert not driver.resource_forecast(tmp_path, c, schedule, rows)["within_hard_cap"]


def test_package_tamper_and_accidental_overwrite_rejected(driver, tmp_path):
    root = tmp_path / "package"; root.mkdir()
    write_json(root / "package.json", {"package_hash": "invalid"})
    with pytest.raises(ValueError, match="identity"):
        driver.inputs(root)
    with pytest.raises(ValueError, match="empty"):
        driver.prepare(root)


def test_invalid_original_is_retained_without_claiming_answer_alignment(driver):
    row = {"role": "feature", "synthetic": False, "answer": None, "correct": False,
           "technical_check": {"status": "not_applicable_invalid_output"},
           "token_alignment": None, "representation_kind": "last_token_fallback",
           "observables": {"missingness": 1.0, "confidence_missing": 1.0}}
    with patch.object(driver, "load_rows", return_value=[row]):
        assert driver.validated_rows("unused", [], {}) == [row]
    # The same rule applies to the independently sampled stability inputs.
    row["role"] = "stability"
    with patch.object(driver, "load_rows", return_value=[row]):
        assert driver.validated_rows("unused", [], {}) == [row]


@pytest.mark.parametrize("changed", [
    {"answer": "YES"}, {"correct": True}, {"token_alignment": {"answer": 1}},
    {"representation_kind": "answer_label"}, {"observables": {}},
    {"technical_check": {"status": "failed"}}, {"technical_check": {}},
    {"technical_check": {"status": "synthetic_fixture_only"}}])
def test_invalid_status_cannot_hide_failed_or_missing_checks(driver, changed):
    row = {"role": "feature", "synthetic": False, "answer": None, "correct": False,
           "technical_check": {"status": "not_applicable_invalid_output"},
           "token_alignment": None, "representation_kind": "last_token_fallback",
           "observables": {"missingness": 1.0, "confidence_missing": 1.0}, **changed}
    with patch.object(driver, "load_rows", return_value=[row]), \
         pytest.raises(ValueError, match="feature-position"):
        driver.validated_rows("unused", [], {})


def test_execution_fix_is_narrow_checked_and_separately_identified(driver, tmp_path):
    old = {"scripts/run_signed_main.py": "before", "src/prompt_fragility/inference.py": "same"}
    current = {**old, "scripts/run_signed_main.py": "after"}
    package = {"package_hash": "frozen", "code_hashes": old}
    with patch.object(driver, "code_hashes", return_value=current):
        with pytest.raises(ValueError, match="Code changed"):
            driver.verify_execution_code(tmp_path, package)
        folder = tmp_path / "execution_fixes/invalid_output_status_v1"
        folder.mkdir(parents=True)
        evidence = folder / "evidence.txt"; evidence.write_text("Offline verification")
        amendment = {"fix_id": "invalid_output_status_v1", "base_package_hash": "frozen",
            "scientific_settings_changed": False, "checks_passed": True,
            "before_code_hashes": old, "after_code_hashes": current,
            "evidence_files": {"evidence.txt": driver.file_digest(evidence)}}
        write_json(folder / "AMENDMENT.json", amendment)
        driver.verify_execution_code(tmp_path, package)
        evidence.write_text("Modified evidence")
        with pytest.raises(ValueError, match="Frozen file changed"):
            driver.verify_execution_code(tmp_path, package)
        amendment["scientific_settings_changed"] = True
        write_json(folder / "AMENDMENT.json", amendment)
        with pytest.raises(ValueError, match="Execution fix"):
            driver.verify_execution_code(tmp_path, package)


def confidence_incident_fixture():
    row = {"record_id": "saved", "row_hash": "unchanged", "answer": "NO",
           "token_alignment": {"label_generated_start": 2, "label_generated_end": 2},
           "observables": {"confidence_missing": 0., "yes_probability": .125, "answer_logprob": -.18},
           "technical_check": {"status": "failed", "alignment_ok": True, "features_ok": True,
               "confidence_ok": False, "atol": .001, "rtol": .001}}
    check = {"record_id": "saved", "first": 2, "last": 2, "new_sampled_answers": 0,
             "yes_probability": .125, "answer_logprob": -.18, "label_logits": [1., 2.],
             "absolute_difference": 0.}
    return row, check


def test_cached_recheck_keeps_tolerance_and_does_not_override_other_failures(driver):
    row, check = confidence_incident_fixture()
    full = row["technical_check"]
    with patch("prompt_fragility.paired_pilot.verify_direct", return_value=full), \
         patch.object(driver, "cached_confidence_reference", return_value=check):
        result = driver.verify_main_direct(None, row, {})
        assert result["status"] == "passed" and result["full_forward_check"] == full
        assert result["atol"] == .001 and result["rtol"] == .001
    wrong = {**check, "yes_probability": .13}
    with patch("prompt_fragility.paired_pilot.verify_direct", return_value=full), \
         patch.object(driver, "cached_confidence_reference", return_value=wrong):
        assert driver.verify_main_direct(None, row, {})["status"] == "failed"
    for key in ("features_ok", "alignment_ok"):
        bad = {**full, key: False}
        with patch("prompt_fragility.paired_pilot.verify_direct", return_value=bad), \
             patch.object(driver, "cached_confidence_reference", side_effect=AssertionError("No bypass")):
            assert driver.verify_main_direct(None, row, {}) == bad
    assert not driver.cached_check_matches(row, {**check, "first": 1})
    assert not driver.cached_check_matches(row, {**check, "answer_logprob": -.2})


def test_append_only_recheck_leaves_saved_row_and_collector_implementation_intact(driver, tmp_path):
    from prompt_fragility import stochastic_runner
    row, check = confidence_incident_fixture(); before = deepcopy(row)
    folder = tmp_path / "execution_fixes/cached_confidence_reference_v1"; folder.mkdir(parents=True)
    rechecks = folder / "technical_rechecks.json"
    write_json(rechecks, {row["record_id"]: {"original_row_hash": row["row_hash"],
        "original_technical_check": row["technical_check"], "incremental_replays": [check,check]}})
    write_json(folder/"AMENDMENT.json", {"fix_id": "cached_confidence_reference_v1", "checks_passed": True,
        "scientific_settings_changed": False, "evidence_files": {rechecks.name: driver.file_digest(rechecks)}})
    assert driver.has_verified_confidence_recheck(tmp_path, row)
    assert not driver.has_verified_confidence_recheck(tmp_path, {**row, "row_hash": "changed"})
    saved_bytes = rechecks.read_bytes(); original_verifier = stochastic_runner.verify_direct
    with patch.object(stochastic_runner, "load_rows", return_value=[row]) as loader:
        with driver.main_verification_context(tmp_path):
            view = stochastic_runner.load_rows(tmp_path, [], {})
            assert view[0]["technical_check"]["status"] == "passed"
            assert stochastic_runner.verify_direct is driver.verify_main_direct
        assert stochastic_runner.load_rows is loader
    assert stochastic_runner.verify_direct is original_verifier
    assert row == before and rechecks.read_bytes() == saved_bytes
    rechecks.write_text("{}")
    with pytest.raises(ValueError, match="Unverified"):
        driver.has_verified_confidence_recheck(tmp_path, row)


def test_saved_token_reference_matches_tiny_real_cached_generation_without_new_sampling(driver):
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM, LogitsProcessor, LogitsProcessorList
    from test_inference import TinyTokenizer, configuration, manifest
    from prompt_fragility.inference import _HFBackend
    torch.manual_seed(7)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64,
        eos_token_id=0, pad_token_id=0, bos_token_id=1, attention_dropout=0., attn_implementation="eager")).eval()
    original_generate = model.generate
    class ForceScript(LogitsProcessor):
        def __call__(self, input_ids, scores):
            forced = torch.full_like(scores, -float("inf"))
            forced[:, [10, 11, 12, 0][input_ids.shape[1]-2]] = 0
            return forced
    def generate(**kwargs):
        return original_generate(**kwargs, logits_processor=LogitsProcessorList([ForceScript()]))
    model.generate = generate
    engine = _HFBackend(configuration(), _model=model, _tokenizer=TinyTokenizer(), _test_device="cpu")
    record = manifest()[0]; result = engine.infer(record, True)
    row = {**result, "record_id": record["record_id"], "prompt": record["prompt"],
           "answer_readout": engine.answer_readout}
    tokens = list(row["generated_token_ids"])
    with patch.object(model, "generate", side_effect=AssertionError("No new generation")):
        check = driver.cached_confidence_reference(engine, row)
    assert driver.cached_check_matches(row, check)
    assert check["absolute_difference"] < 1e-7
    assert row["generated_token_ids"] == tokens


def test_first_four_check_and_resume_prefix_validation(driver, setup, tmp_path):
    c, _, _, schedule, _ = setup
    package = {"package_hash": "frozen"}
    (tmp_path / "responses.jsonl").write_text('{}\n' * 4)
    write_json(tmp_path / "runtime.json", {"sessions": [{"pid": -10}]})
    with patch.object(driver, "inputs", return_value=(package, c, schedule)), \
         patch.object(driver, "validated_rows", return_value=[{}] * 4):
        result = driver.check_first_four(tmp_path)
        assert result["passed"]
        assert driver.check_first_four(tmp_path) == result
    driver.verify_resume(tmp_path, "frozen")
    with (tmp_path / "responses.jsonl").open('ab') as stream: stream.write(b'{}\n')
    driver.verify_resume(tmp_path, "frozen")
    (tmp_path / "responses.jsonl").write_text('{"changed":true}\n')
    with pytest.raises(ValueError, match="prefix changed"):
        driver.verify_resume(tmp_path, "frozen")


def test_stability_requires_frozen_selection(driver, setup, tmp_path):
    c, _, _, schedule, _ = setup
    with patch.object(driver, "inputs", return_value=({}, c, schedule)), \
         patch.object(driver, "validated_rows", return_value=[{}] * 3960):
        (tmp_path / "responses.jsonl").write_text('offline fixture')
        with pytest.raises(ValueError, match="Freeze fitted"):
            driver.check_stability_release(tmp_path, "frozen")


def test_hard_cap_cannot_spend_analysis_stability_reserves(driver):
    status = {"scope_remaining_s": {"main": 10000, "analysis": 14400, "stability": 3600},
              "remaining_to_hard_cap_s": 18100}
    with patch.object(driver, "budget_summary", return_value=status), \
         patch.object(driver, "BudgetSession", side_effect=AssertionError("No reservation allowed")):
        with pytest.raises(ValueError, match="preserving"):
            with driver.collection_session(600, "main"): pass
