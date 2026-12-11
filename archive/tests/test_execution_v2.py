"""Offline fixtures and tiny random CPU weights; never pretrained Qwen."""
import importlib.util
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest

from prompt_fragility.io import digest, file_digest, read_json, read_jsonl, write_json
from prompt_fragility.stochastic_design import validate_config, select_calibration, build_schedule as scientific_schedule
from prompt_fragility.generate import make_manifest
from prompt_fragility.stochastic_runner import SamplingBackend
from prompt_fragility.execution_v2.backend import LabelOnlyBackend
from prompt_fragility.execution_v2.budget import BudgetSession, HARD_S, PLAN_S, bounded_child, migrate, summary
from prompt_fragility.execution_v2.validation import build_schedule, checkpoint, collect_validation, review, validated_rows

REPO = Path(__file__).resolve().parents[1]


def config(tiny=False):
    c = validate_config(read_json(REPO/"configs/stochastic_pilot.json"))
    if tiny:
        c["model"]["layers"] = [1, 2]
    return c


def backend(kind=LabelOnlyBackend, model=None):
    from test_inference import TinyTokenizer, fake_model
    return kind(config(True), _model=model or fake_model(), _tokenizer=TinyTokenizer(), _test_device="cpu")


def record():
    return {"prompt": "P:", "sample_seed": 1234, "gold": "YES", "n_atoms": 3, "n_premises": 2}


@pytest.mark.parametrize("tokens,limit", [([10,11,12,0],4), ([10,11,13,0],4), ([10,11,12,0],3), ([10,0],4)])
def test_label_path_exact_answers_eos_cutoff_and_no_unused_work(tokens, limit):
    from test_inference import fake_model
    original, lean = backend(SamplingBackend, fake_model(tokens)), backend(model=fake_model(tokens))
    reference = original.infer(record(), False, max_new_tokens=limit)
    with patch.object(lean, "_alignment", side_effect=AssertionError("alignment must not run")), \
            patch.object(lean, "_capture_hidden", side_effect=AssertionError("replay must not run")), \
            patch.object(lean, "_continuation_logprob", side_effect=AssertionError("confidence must not run")):
        actual = lean.infer(dict(record(), gold="NO"), False, max_new_tokens=limit)
    for key in ("response", "generated_token_ids", "truncated", "input_tokens", "output_tokens"):
        assert actual[key] == reference[key]
    assert actual["observables"] == {} and actual["features"] == {}
    assert actual["token_alignment"] is None
    assert actual["measurement_diagnostics"] == "not_collected_label_only_v2"


def test_sampler_arguments_differ_only_in_retained_logits_and_restore_on_error():
    from test_inference import fake_model
    model = fake_model()
    generate = model.generate
    seen = []
    def instrumented(**kwargs):
        seen.append(kwargs)
        return generate(**kwargs)
    model.generate = instrumented
    engine = backend(model=model)
    SamplingBackend.infer(engine, record(), False)
    engine.infer(record(), False)
    assert model.generate is instrumented
    assert seen[0]["output_logits"] is True and seen[1]["output_logits"] is False
    assert set(seen[0]) == set(seen[1])
    for key in seen[0]:
        if key not in ("output_logits", "stopping_criteria", "input_ids", "attention_mask"):
            assert seen[0][key] == seen[1][key]
    def fail(**kwargs):
        raise RuntimeError("generation failed")
    model.generate = fail
    with pytest.raises(RuntimeError):
        engine.infer(record(), False)
    assert model.generate is fail
    del model.generate
    engine.infer(record(), False)
    assert "generate" not in model.__dict__


def test_feature_path_keeps_all_confidence_alignment_and_features():
    engine = backend()
    a = SamplingBackend.infer(engine, record(), True)
    with patch.object(engine, "_generate_labels", side_effect=AssertionError("feature path changed")):
        b = engine.infer(record(), True)
    assert a["observables"] == b["observables"]
    assert a["token_alignment"] == b["token_alignment"]
    assert a["generated_token_ids"] == b["generated_token_ids"]
    assert set(a["features"]) == set(b["features"])
    assert all(np.array_equal(a["features"][k], b["features"][k]) for k in a["features"])


def test_real_transformers_sampling_with_tiny_random_cpu_model():
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from test_inference import TinyTokenizer
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(17)
        small = Qwen2Config(vocab_size=32, hidden_size=8, intermediate_size=16,
                           num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                           max_position_embeddings=64, eos_token_id=0, pad_token_id=0,
                           attn_implementation="eager")
        model = Qwen2ForCausalLM(small).eval()
        engine = LabelOnlyBackend(config(True), _model=model, _tokenizer=TinyTokenizer(), _test_device="cpu")
        for seed in (1, 3, 9):
            row = dict(record(), sample_seed=seed)
            a = SamplingBackend.infer(engine, row, False, max_new_tokens=12)
            state_a = torch.get_rng_state().clone()
            b = engine.infer(row, False, max_new_tokens=12)
            assert a["generated_token_ids"] == b["generated_token_ids"]
            assert a["response"] == b["response"] and a["truncated"] == b["truncated"]
            assert torch.equal(state_a, torch.get_rng_state())
        with torch.inference_mode():
            out = engine._generate_labels(engine._inputs("P:"), 3)
        assert out.logits is None
    finally:
        torch.set_num_threads(old_threads)


def test_budget_interrupt_never_becomes_scored_model_error():
    engine = backend()
    engine.deadline = 0
    with pytest.raises(TimeoutError, match="not a scored"):
        engine.infer(record(), False)


def ledger(tmp_path, history=10548.009549125003):
    old, new = tmp_path/"old.json", tmp_path/"v2.json"
    write_json(old, {"schema_version": 1, "project_cap_s": 144000,
                     "sessions": [{"category": "pilot", "status": "finished", "charged_s": history}]})
    migrate(old, new)
    return old, new


def test_migration_keeps_old_bytes_sessions_and_is_idempotent(tmp_path):
    old, new = ledger(tmp_path)
    original, before = old.read_bytes(), new.read_bytes()
    migrate(old, new)
    assert old.read_bytes() == original and new.read_bytes() == before
    assert read_json(new)["sessions"] == read_json(old)["sessions"]
    assert summary(new)["charged_s"] == pytest.approx(10548.009549125003)
    assert sum(read_json(new)["scope_caps_s"].values())+summary(new)["charged_s"] == HARD_S
    changed = read_json(old)
    changed["sessions"].append({"category": "pilot", "status": "finished", "charged_s": 1})
    write_json(old, changed)
    with pytest.raises(ValueError, match="Legacy ledger changed"):
        with BudgetSession(new, "efficiency_validation", 10, "test"):
            pass


def test_reservations_failures_resume_and_validation_no_borrow(tmp_path):
    _, new = ledger(tmp_path)
    with patch("prompt_fragility.execution_v2.budget.time.monotonic", side_effect=[10., 17.]):
        with pytest.raises(RuntimeError, match="failed"):
            with BudgetSession(new, "efficiency_validation", 5399, "test"):
                assert summary(new)["scope_remaining_s"]["efficiency_validation"] == 1
                raise RuntimeError("failed")
    assert summary(new)["scope_remaining_s"]["efficiency_validation"] == 5393
    assert read_json(new)["sessions"][-1]["outcome"] == "failed"
    with patch("prompt_fragility.execution_v2.budget.time.monotonic", side_effect=[20., 5413.]):
        with BudgetSession(new, "efficiency_validation", 99999, "test") as s:
            assert s.allowance == 5393
    with pytest.raises(ValueError, match="No positive"):
        with BudgetSession(new, "efficiency_validation", 1, "test"):
            pass
    assert summary(new)["remaining_to_hard_cap_s"] > 0


def test_plan_soft_hard_cap_cumulative_actual_overrun_not_hidden(tmp_path):
    _, new = ledger(tmp_path)
    state = read_json(new)
    for i, (scope, cap) in enumerate(state["scope_caps_s"].items()):
        if scope != "overrun":
            state["sessions"].append({"session_id": str(i), "scope_id": scope,
                                      "status": "finished", "charged_s": cap, "reserved_s": cap})
    write_json(new, state)
    assert summary(new)["charged_s"] == PLAN_S
    with patch("prompt_fragility.execution_v2.budget.time.monotonic", side_effect=[0., 18000.25]):
        with BudgetSession(new, "overrun", 99999, "test") as s:
            assert s.allowance == 18000
    assert summary(new)["hard_cap_exceeded"] is True
    assert read_json(new)["sessions"][-1]["reservation_overrun_s"] == .25
    with pytest.raises(ValueError, match="No positive"):
        with BudgetSession(new, "overrun", 1, "test"):
            pass


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1, 0, True])
def test_bad_budget_requests_rejected(tmp_path, bad):
    _, new = ledger(tmp_path)
    with pytest.raises(ValueError, match="finite and positive"):
        with BudgetSession(new, "efficiency_validation", bad, "test"):
            pass


def test_locks_abandoned_reservation_and_tampered_caps_block(tmp_path):
    _, new = ledger(tmp_path)
    session = BudgetSession(new, "efficiency_validation", 90, "test")
    session.__enter__()
    with pytest.raises(BlockingIOError):
        with BudgetSession(new, "efficiency_validation", 90, "concurrent"):
            pass
    session._release()
    assert summary(new)["active_reservations"] == 1
    with pytest.raises(ValueError, match="Unclosed"):
        with BudgetSession(new, "efficiency_validation", 90, "test"):
            pass
    state = read_json(new)
    state["hard_cap_s"] += 1
    write_json(new, state)
    with pytest.raises(ValueError, match="ceilings changed"):
        summary(new)


def test_watchdog_terminates_worker_and_nonzero_exit_is_not_success(tmp_path):
    import time
    got = bounded_child([sys.executable, "-c", "import time; time.sleep(20)"],
                        deadline=time.monotonic()+.15, cwd=tmp_path, env=os.environ.copy())
    assert got["watchdog_or_interrupt_stop"]
    with pytest.raises(RuntimeError, match="exited 2"):
        bounded_child([sys.executable, "-c", "raise SystemExit(2)"],
                      deadline=time.monotonic()+5, cwd=tmp_path, env=os.environ.copy())


@pytest.fixture(scope="module")
def source_schedule():
    pool = make_manifest({"dataset": {"candidates": 32, "max_atoms": 8, "seed": 20261121,
                          "phase": "pilot", "variants_per_family": 4, "split_ratios": [.5,.2,.3]}})
    return scientific_schedule(select_calibration(pool, 16), config()["measurement"]["seed"])


@pytest.fixture
def schedule(source_schedule):
    return build_schedule(source_schedule)


class Fixture:
    def infer(self, row, capture_features):
        from test_stochastic_workflow import Fixture as OldFixture
        result = OldFixture().infer(row, capture_features)
        result.update({key:row[key] for key in ("engine_kind", "pair_id", "source_record_id", "validation_repeat")})
        result["validation_only"] = True
        if row["engine_kind"] == "label_only_v2" and not capture_features:
            result.update(observables={}, token_alignment=None, measurement_diagnostics="not_collected_label_only_v2",
                          feature_costs={"prompt_s": 0., "answer_s": 0., "confidence_s": 0., "overhead_s": 0.})
        return result


def collect_fake(root, schedule, target):
    return collect_validation(config(), schedule, root, Fixture(), target=target, deadline=math.inf, synthetic=True)


def test_fixed_balanced_schedule_uses_old_inputs_and_seeds(schedule, source_schedule):
    by_id = {r["record_id"]:r for r in source_schedule}
    assert len(schedule) == 36
    primary = [r for r in schedule if not r["validation_repeat"] and r["engine_kind"] == "reference"]
    assert len([r for r in primary if r["role"] == "feature"]) == 4
    for family in ("original", "reorder", "rename", "template"):
        selected = [r for r in primary if r["role"] == "measurement" and r["family"] == family]
        assert len(selected) == 3 and {r["gold"] for r in selected} == {"YES", "NO"}
    for row in schedule:
        old = by_id[row["source_record_id"]]
        assert all(row[k] == old[k] for k in ("sample_seed", "prompt", "gold", "structure_id"))


def test_resume_prefix_features_pairs_and_synthetic_rejection(tmp_path, schedule):
    collect_fake(tmp_path, schedule, 4)
    before = (tmp_path/"responses.jsonl").read_bytes()
    old_features = {p:file_digest(p) for p in (tmp_path/"features").glob("*")}
    with (tmp_path/"responses.jsonl").open("ab") as f:
        f.write(b'{"interrupted":')
    collect_fake(tmp_path, schedule, 36)
    rows = validated_rows(tmp_path, schedule, config())
    assert len(rows) == 36 and checkpoint(tmp_path, rows)
    assert (tmp_path/"responses.jsonl").read_bytes().startswith(before)
    assert all(file_digest(p) == sha for p,sha in old_features.items())
    got = review(rows, tmp_path)
    assert len(got["pairs"]) == 16 and len(got["repeats"]) == 4
    assert not got["technical_failure"] and not got["equivalence_passed"] and got["synthetic"]
    assert "paired_path_runtime_s" not in got


def test_changed_complete_line_blocks_tail_repair(tmp_path, schedule):
    from prompt_fragility.io import write_jsonl
    collect_fake(tmp_path, schedule, 4)
    rows = validated_rows(tmp_path, schedule, config())
    rows[0]["engine_kind"] = "unknown"
    rows[0]["row_hash"] = digest({k:v for k,v in rows[0].items() if k != "row_hash"})
    write_jsonl(tmp_path/"responses.jsonl", rows)
    with (tmp_path/"responses.jsonl").open("ab") as f:
        f.write(b'{"tail"')
    data = (tmp_path/"responses.jsonl").read_bytes()
    with pytest.raises(ValueError, match="identity changed"):
        collect_fake(tmp_path, schedule, 36)
    assert (tmp_path/"responses.jsonl").read_bytes() == data


def test_token_mismatch_stops_before_third_answer(tmp_path, schedule):
    class Bad(Fixture):
        def infer(self, row, capture_features):
            out = super().infer(row, capture_features)
            if row["engine_kind"] == "label_only_v2":
                out["generated_token_ids"] += [99]
            return out
    with pytest.raises(ValueError, match="equivalence failed"):
        collect_validation(config(), schedule, tmp_path, Bad(), target=4, deadline=math.inf, synthetic=True)
    assert len(validated_rows(tmp_path, schedule, config())) == 2


def driver():
    spec = importlib.util.spec_from_file_location("efficiency_driver", REPO/"scripts/run_efficiency_validation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_no_model_before_exact_approval_and_first_four_checkpoint(tmp_path, schedule):
    module = driver()
    with patch.object(module, "inputs", return_value=({"package_hash":"fixed"}, config(), schedule)), \
            patch.object(module, "ComparisonBackend", side_effect=AssertionError("must not load model")):
        for approved, sha in ((False,"fixed"), (True,"different")):
            with pytest.raises(ValueError, match="approval"):
                module.run(tmp_path, "first4", approved, sha, 900)
        with pytest.raises(ValueError, match="First-four"):
            module.run(tmp_path, "remaining", True, "fixed", 900)
        with pytest.raises(ValueError, match="budget wrapper"):
            module.worker(tmp_path, "first4", math.inf, None)
