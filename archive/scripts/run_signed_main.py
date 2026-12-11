"""Prepare/review the fixed main package; real inference requires separate approval."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import shutil
import sys
import time
import uuid

from prompt_fragility import inference as legacy
from prompt_fragility.generate import make_manifest
from prompt_fragility.io import digest, file_digest, read_json, read_jsonl, write_json, write_jsonl
from prompt_fragility.signed_main import (build_schedules, learner_features, ordered_sources,
                                        validate_config, validate_pool)
from prompt_fragility.stochastic_runner import collect, load_rows
from prompt_fragility.execution_v2.backend import LabelOnlyBackend
from prompt_fragility.execution_v2.budget import BudgetSession, bounded_child, summary as budget_summary

REPO = Path(__file__).resolve().parents[1]
DEFAULT_RUN = REPO / "runs/signed_main_120_2026-11-22"
LEDGER = REPO / "private_validation/study_budget_v2.json"
PILOT = REPO / "runs/balanced_pilot_2026-11-22"
PREP = REPO / "private_validation/main_preparation_2026-11-22"
MAIN_TOTAL = 3960
STABILITY_TOTAL = 40
FUNDING_ORDER = ("main", "contingency", "calibration", "efficiency_validation", "overrun")


def code_hashes():
    paths = [Path(__file__), *sorted((REPO / "src/prompt_fragility").rglob("*.py"))]
    return {str(p.relative_to(REPO)): file_digest(p) for p in paths}


def verify_files(root, files):
    for relative, expected in files.items():
        if file_digest(Path(root) / relative) != expected:
            raise ValueError(f"Frozen file changed: {relative}")


def verify_execution_code(root, package):
    """Preserve the frozen package and identify the narrowly recorded bug fix."""
    current = code_hashes()
    if current == package["code_hashes"]:
        return
    expected = package["code_hashes"]
    found = False
    for fix_id in ("invalid_output_status_v1", "cached_confidence_reference_v1"):
        amendment_path = Path(root) / "execution_fixes" / fix_id / "AMENDMENT.json"
        if not amendment_path.exists():
            continue
        amendment = read_json(amendment_path)
        if (amendment.get("fix_id") != fix_id
                or amendment.get("base_package_hash") != package["package_hash"]
                or amendment.get("scientific_settings_changed") is not False
                or amendment.get("checks_passed") is not True
                or amendment.get("before_code_hashes") != expected):
            raise ValueError("Execution fix does not match the frozen package and checked code")
        verify_files(amendment_path.parent, amendment["evidence_files"])
        expected = amendment["after_code_hashes"]
        found = True
    if not found:
        raise ValueError("Code changed after the package was frozen")
    changed = {key for key in set(current) | set(package["code_hashes"])
               if current.get(key) != package["code_hashes"].get(key)}
    driver_path = "scripts/run_signed_main.py"
    if changed != {driver_path} or expected != current:
        raise ValueError("Execution fix does not match the frozen package and checked code")


def cached_confidence_reference(engine, row):
    """Independently teacher-force saved tokens; never sample a new response."""
    torch = engine.torch
    parsed = legacy.parse_with_policy(row["response"], truncated=row["truncated"],
                                      policy=row["answer_readout"])
    if parsed["answer"] is None:
        raise ValueError("A readable saved label is required")
    ids = row["generated_token_ids"]
    ends = [len(engine._decode(ids[:i+1])) for i in range(len(ids))]
    covering = [i for i, (a, b) in enumerate(zip([0]+ends[:-1], ends))
                if a < parsed["span"][1] and b > parsed["span"][0]]
    first, last = min(covering), max(covering)
    lead = row["response"][len(engine._decode(ids[:first])):parsed["span"][0]]
    trail = engine._decode(ids[:last+1])[parsed["span"][1]:]
    choices = [engine.tokenizer.encode(lead+s+trail, add_special_tokens=False) for s in ("YES", "NO")]
    if first != last or not all(len(x) == 1 for x in choices):
        raise ValueError("Cached confidence verification requires single-token alternatives")
    inputs = engine._inputs(row["prompt"])
    n = inputs["input_ids"].shape[1]
    started = time.perf_counter()
    with torch.inference_mode():
        result = engine.model(**inputs, use_cache=True, logits_to_keep=1, return_dict=True)
        for index in range(first):
            if time.monotonic() + 5 >= getattr(engine, "deadline", math.inf):
                raise TimeoutError("Budget interrupted confidence verification before answer checkpoint")
            result = engine.model(input_ids=torch.tensor([[ids[index]]], device=engine.device),
                attention_mask=torch.ones((1, n+index+1), dtype=torch.long, device=engine.device),
                past_key_values=result.past_key_values, use_cache=True, logits_to_keep=1, return_dict=True)
        logits = result.logits[0, -1].float()
        logs = [float(torch.log_softmax(logits, -1)[x[0]].item()) for x in choices]
        probability = float(torch.softmax(torch.tensor(logs, dtype=torch.float64), 0)[0])
        answer_logprob = float(torch.log_softmax(logits, -1)[ids[first]])
        label_logits = [float(logits[x[0]]) for x in choices]
    engine._sync()
    return {"record_id": row["record_id"], "first": first, "last": last,
        "label_logits": label_logits, "yes_probability": probability,
        "stored_yes_probability": row["observables"]["yes_probability"],
        "absolute_difference": abs(probability-row["observables"]["yes_probability"]),
        "answer_logprob": answer_logprob, "stored_answer_logprob": row["observables"]["answer_logprob"],
        "replay_s": time.perf_counter()-started, "new_sampled_answers": 0}


def cached_check_matches(row, check, atol=1e-3, rtol=1e-3):
    import numpy as np
    alignment = row.get("token_alignment") or {}
    return bool(check.get("record_id") == row["record_id"]
        and check.get("new_sampled_answers") == 0
        and check.get("first") == alignment.get("label_generated_start")
        and check.get("last") == alignment.get("label_generated_end")
        and row.get("observables", {}).get("confidence_missing") == 0
        and np.isclose(check["yes_probability"], row["observables"]["yes_probability"], atol=atol, rtol=rtol)
        and np.isclose(check["answer_logprob"], row["observables"]["answer_logprob"], atol=atol, rtol=rtol))


def verify_main_direct(engine, row, features):
    from prompt_fragility.paired_pilot import verify_direct
    full = verify_direct(engine, row, features)
    if (full["status"] != "failed" or not full.get("alignment_ok")
            or not full.get("features_ok") or full.get("confidence_ok")):
        return full
    check = cached_confidence_reference(engine, row)
    passed = cached_check_matches(row, check, full["atol"], full["rtol"])
    return {**full, "status": "passed" if passed else "failed", "confidence_ok": passed,
        "confidence_reference": "independent_incremental_saved_tokens",
        "full_forward_check": full, "cached_reference": check,
        "reference_yes_probability": check["yes_probability"],
        "reference_label_logits": check["label_logits"],
        "yes_probability_abs_difference": check["absolute_difference"]}


def has_verified_confidence_recheck(root, row):
    """An append-only receipt resolves the saved incident without editing it."""
    raw = row.get("technical_check", {})
    if (raw.get("status") != "failed" or not raw.get("alignment_ok")
            or not raw.get("features_ok") or raw.get("confidence_ok") is not False):
        return False
    folder = Path(root) / "execution_fixes/cached_confidence_reference_v1"
    if not (folder / "AMENDMENT.json").exists():
        return False
    amendment = read_json(folder / "AMENDMENT.json")
    if (amendment.get("fix_id") != "cached_confidence_reference_v1"
            or amendment.get("checks_passed") is not True
            or amendment.get("scientific_settings_changed") is not False
            or amendment["evidence_files"].get("technical_rechecks.json")
                != file_digest(folder / "technical_rechecks.json")):
        raise ValueError("Unverified confidence recheck receipt")
    verify_files(folder, amendment["evidence_files"])
    receipt = read_json(folder / "technical_rechecks.json").get(row["record_id"])
    if not receipt or receipt.get("original_row_hash") != row["row_hash"]:
        return False
    checks = receipt.get("incremental_replays", [])
    return (len(checks) == 2 and receipt.get("original_technical_check") == raw
            and all(cached_check_matches(row, c, raw["atol"], raw["rtol"]) for c in checks))


@contextmanager
def main_verification_context(root):
    """Scope verification repairs to this main run; retain legacy collector code."""
    from prompt_fragility import stochastic_runner
    original_load, original_verify = stochastic_runner.load_rows, stochastic_runner.verify_direct
    def collection_rows(*args, **kwargs):
        rows = original_load(*args, **kwargs)
        # Existing rows are never serialized again by collect(). Only this
        # temporary view lets its fatal-check guard recognize the sidecar.
        view = []
        for row in rows:
            if has_verified_confidence_recheck(root, row):
                row = {**row, "technical_check": {**row["technical_check"],
                    "status": "passed", "resolved_by_append_only_receipt": True}}
            view.append(row)
        return view
    stochastic_runner.load_rows = collection_rows
    stochastic_runner.verify_direct = verify_main_direct
    try:
        yield
    finally:
        stochastic_runner.load_rows, stochastic_runner.verify_direct = original_load, original_verify


def prepare(root):
    """Generate logical inputs and run the standalone checker; never load weights."""
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise ValueError("Use a new empty directory; preserve existing data")
    config = validate_config(read_json(REPO / "configs/signed_main_120.json"))
    exclusions = read_json(PILOT / "excluded_from_main.json")
    if len(set(exclusions["structure_ids"])) != 100:
        raise ValueError("All 100 historical pilot structures must be excluded")
    pool = make_manifest(config, exclude_structures=exclusions["structure_ids"])
    structural = validate_pool(pool, exclusions["structure_ids"])
    schedule, stability = build_schedules(pool, config, exclusions["structure_ids"])
    checker_path = REPO / "private_validation/checker.py"
    spec = importlib.util.spec_from_file_location("main_independent_checker", checker_path)
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    # The independent checker sees only IDs and ASTs, not production answers.
    labels = checker.solve_records([{k: r[k] for k in ("record_id", "ast")} for r in pool])
    if any(labels[r["record_id"]] != r["gold"] for r in pool):
        raise ValueError("Independent checker and production solver disagree")
    sources = ordered_sources(pool)
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "config.json", config)
    write_jsonl(root / "pool.jsonl", pool)
    write_jsonl(root / "schedule.jsonl", schedule)
    write_jsonl(root / "stability_schedule.jsonl", stability)
    write_json(root / "excluded_from_main.json", exclusions)
    write_json(root / "case_list.json", [{"case": i+1, **{k: r[k] for k in (
        "source_id", "structure_id", "split", "generation_mode", "gold", "n_atoms", "n_premises")},
        "stability_selected": any(s["source_id"] == r["source_id"] for s in stability)}
        for i, r in enumerate(sources)])
    structural.update(independent_checker_agreement=True, checker_records=len(labels),
                      checker_sha256=file_digest(checker_path), pilot_overlap=0,
                      human_equivalence_review="Existing template manual review retained; automated main-panel check is not a new human attestation.")
    write_json(root / "input_validation.json", structural)
    shutil.copyfile(PILOT / "reference_runtime.json", root / "reference_runtime.json")
    timing = read_json(PILOT / "analysis.json")["runtime_planning"]
    write_json(root / "timing_reference.json", timing)
    for path in ("docs/METHOD_AMENDMENT_2026-11-22.md", "private_validation/checker.py"):
        destination = root / "source_snapshot" / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / path, destination)
    for relative in code_hashes():
        destination = root / "source_snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / relative, destination)
    checks = read_json(PREP / "program_checks.json")
    if (checks.get("passed") is not True or checks.get("real_model_calls") != 0
            or checks.get("code_hashes") != code_hashes()):
        raise ValueError("Successful offline program checks required")
    shutil.copyfile(PREP / "program_checks.json", root / "program_checks.json")
    write_json(root / "execution_spec.json", {
        "main_answers": MAIN_TOTAL, "stability_answers": STABILITY_TOTAL,
        "structures": 120, "split_counts": {"train": 60, "validation": 24, "test": 36},
        "noise_reference_role": "diagnostic_only", "primary": "paired_absolute_mse_improvement",
        "collection_order": "train, validation, test; first four training feature answers checked before continuation",
        "main_inference_authorized": False, "stability_inference_authorized": False,
        "uploads_authorized": False, "planned_hours": 60, "hard_limit_hours": 65,
        "funding_buckets_in_order": list(FUNDING_ORDER),
        "budget_policy": "Preserve every old charge and bucket cap. Unused calibration/validation/contingency capacities may fund collection; new sessions identify their actual activity. Preserve four hours for analysis and one hour for stability.",
    })
    frozen = {str(p.relative_to(root)): file_digest(p) for p in root.rglob("*") if p.is_file()}
    package = {"schema_version": 1, "config_hash": config["config_hash"],
               "code_hashes": code_hashes(), "files": frozen,
               "main_answers": MAIN_TOTAL, "stability_answers": STABILITY_TOTAL,
               "prepared_without_model_calls": True}
    package["package_hash"] = digest(package)
    write_json(root / "package.json", package)
    write_json(root / "AUTHORIZATION.example.json", {
        "package_hash": package["package_hash"], "main_answers": MAIN_TOTAL,
        "stability_answers": STABILITY_TOTAL, "main_inference_authorized": False,
        "stability_inference_authorized": False, "uploads_authorized": False,
        "approval_reference": "Awaiting separate user approval; do not enable automatically."})
    return {"package_hash": package["package_hash"], "questions": 120, "prompt_records": len(pool),
            "main_scheduled_answers": len(schedule), "stability_scheduled_answers": len(stability),
            "real_model_calls": 0}


def inputs(root, kind="main"):
    root = Path(root)
    if kind not in ("main", "stability"):
        raise ValueError("Unknown collection kind")
    package = read_json(root / "package.json")
    if package["package_hash"] != digest({k: v for k, v in package.items() if k != "package_hash"}):
        raise ValueError("Package identity changed")
    verify_files(root, package["files"])
    verify_execution_code(root, package)
    config = validate_config(read_json(root / "config.json"))
    if config["config_hash"] != package["config_hash"]:
        raise ValueError("Configuration changed")
    schedule = read_jsonl(root / ("schedule.jsonl" if kind == "main" else "stability_schedule.jsonl"))
    return package, config, schedule


def response_root(root, kind):
    return Path(root) if kind == "main" else Path(root) / "stability"


def validated_rows(root, schedule, config, *, repair=False, production=True):
    rows = load_rows(root, schedule, config, repair=repair, allow_partial=not repair)
    if production and any(r.get("synthetic") is not False for r in rows):
        raise ValueError("Synthetic responses cannot be scientific data")
    for row in rows:
        if row["role"] == "measurement":
            if (row.get("measurement_diagnostics") != "not_collected_label_only_v2"
                    or row["observables"] or row["token_alignment"] is not None):
                raise ValueError("Label-only measurement path required")
        elif production:
            status = row.get("technical_check", {}).get("status")
            # The established collector uses the final-token representation for
            # unreadable original answers. There is no answer-label position to
            # check in that case; it is not a failed check or an exclusion rule.
            invalid_fallback = (status == "not_applicable_invalid_output"
                                and row["answer"] is None
                                and row["correct"] is False
                                and row.get("token_alignment") is None
                                and row.get("representation_kind") == "last_token_fallback"
                                and row.get("observables", {}).get("missingness") == 1.0
                                and row.get("observables", {}).get("confidence_missing") == 1.0)
            if status != "passed" and not invalid_fallback and not has_verified_confidence_recheck(root, row):
                raise ValueError("An independent feature-position check failed")
    return rows


def require_authorization(root, package_hash, kind, approved):
    path = Path(root) / "AUTHORIZATION.json"
    auth = read_json(path) if path.exists() else {}
    if (not approved or auth.get("package_hash") != package_hash
            or auth.get(f"{kind}_inference_authorized") is not True
            or auth.get("main_answers") != MAIN_TOTAL or auth.get("stability_answers") != STABILITY_TOTAL
            or auth.get("uploads_authorized") is not False or not auth.get("approval_reference")):
        raise ValueError("Separate user approval for this exact main-study package is required")


def check_first_four(root):
    package, config, schedule = inputs(root)
    rows = validated_rows(root, schedule, config)
    if len(rows) != 4 or legacy._read_responses(Path(root) / "responses.jsonl")[1] is not None:
        raise ValueError("Exactly four complete saved answers required")
    runtime = read_json(Path(root) / "runtime.json")
    if any(s["pid"] == os.getpid() for s in runtime["sessions"]):
        raise ValueError("A fresh process is required")
    result = {"passed": True, "package_hash": package["package_hash"],
              "prefix_bytes": (Path(root) / "responses.jsonl").stat().st_size,
              "prefix_sha256": file_digest(Path(root) / "responses.jsonl"),
              "worker_pids": [s["pid"] for s in runtime["sessions"]], "check_pid": os.getpid(),
              "scope": "Durable answers, feature arrays and parser replay; not a correctness-rate or H1 gate."}
    path = Path(root) / "first_four_check.json"
    if path.exists():
        old = read_json(path)
        if old["prefix_sha256"] != result["prefix_sha256"] or old["package_hash"] != package["package_hash"]:
            raise ValueError("Existing first-four check differs")
        return old
    write_json(path, result)
    return result


def verify_resume(root, package_hash):
    check = read_json(Path(root) / "first_four_check.json")
    raw = (Path(root) / "responses.jsonl").read_bytes()
    if (check.get("passed") is not True or check["package_hash"] != package_hash
            or hashlib.sha256(raw[:check["prefix_bytes"]]).hexdigest() != check["prefix_sha256"]):
        raise ValueError("First-four durable prefix changed")


def resource_forecast(root, config, schedule, rows, ledger=LEDGER):
    """Use runtime only. Never change sample count or inspect accuracy to continue."""
    status = budget_summary(ledger)
    reference = read_json(Path(root) / "timing_reference.json")
    times = {**reference["latest_mean_seconds_by_family"], "feature": reference["historical_mean_feature_seconds"]}
    for key in times:
        relevant = [r for r in rows if ("feature" if r["role"] != "measurement" else r["family"]) == key]
        if relevant:
            mean = sum(r["elapsed_s"] + sum(r["feature_costs"].values()) + r.get("direct_check_s", 0.)
                       for r in relevant) / len(relevant)
            times[key] = max(times[key], mean)
    remaining = sum(times["feature" if r["role"] != "measurement" else r["family"]]
                    for r in schedule[len(rows):])
    # Preserve the more conservative full-panel pilot estimate at preparation.
    remaining = max(remaining, reference["conservative_point_collection_hours"] * 3600
                    * (len(schedule)-len(rows)) / MAIN_TOTAL)
    reserve = status["scope_remaining_s"]["analysis"] + status["scope_remaining_s"]["stability"]
    projected = status["charged_s"] + remaining * config["budget"]["collection_headroom"] + reserve + 120
    return {"remaining_collection_point_s": remaining, "reserved_analysis_stability_s": reserve,
            "projected_total_with_headroom_s": projected, "within_hard_cap": projected <= status["hard_cap_s"],
            "within_plan": projected <= status["planning_target_s"], "budget": status,
            "scope": "Forecast only. No accuracy, reliability ratio or H1 result enters this decision."}


@contextmanager
def collection_session(request, kind, ledger=LEDGER):
    if type(request) not in (int, float) or not math.isfinite(request) or request <= 0:
        raise ValueError("Positive finite session allowance required")
    status = budget_summary(ledger)
    scopes = ("stability",) if kind == "stability" else FUNDING_ORDER
    reserve = status["scope_remaining_s"]["analysis"]
    if kind == "main":
        reserve += status["scope_remaining_s"]["stability"]
    request = min(request, status["remaining_to_hard_cap_s"] - reserve)
    scope = next((s for s in scopes if status["scope_remaining_s"][s] >= 240), None)
    if request < 240 or scope is None:
        raise ValueError("Insufficient collection budget after preserving analysis/stability")
    with BudgetSession(ledger, scope, request, f"signed-main-v1: {kind} collection") as session:
        # Legacy bucket names remain immutable. Actual activity is explicit.
        session.row["activity"] = f"{kind}_collection"
        write_json(session.path, session.state)
        yield session


def check_stability_release(root, package_hash):
    _, config, schedule = inputs(root)
    rows = validated_rows(root, schedule, config)
    if len(rows) != MAIN_TOTAL:
        raise ValueError("Complete main collection before stability diagnostics")
    path = Path(root) / "analysis/predictions_frozen.json"
    receipt = read_json(path) if path.exists() else {}
    if (receipt.get("package_hash") != package_hash or receipt.get("selection_frozen") is not True
            or receipt.get("main_responses_sha256") != file_digest(Path(root) / "responses.jsonl")
            or receipt.get("test_outcomes_used_for_selection") is not False):
        raise ValueError("Freeze fitted predictors before collecting extra stability answers")


def worker(root, kind, through, deadline, token):
    if not token or token != os.environ.get("FRAGILITY_SIGNED_MAIN_WORKER_TOKEN"):
        raise ValueError("Authorized budget wrapper required before any model loading")
    package, config, schedule = inputs(root, kind)
    require_authorization(root, package["package_hash"], kind, True)
    validate_stage(kind, through)
    if kind == "main" and through > 4:
        verify_resume(root, package["package_hash"])
    if kind == "stability":
        check_stability_release(root, package["package_hash"])
    output = response_root(root, kind)
    rows = validated_rows(output, schedule, config, repair=True)
    if len(rows) >= through:
        return {"new_records": 0, "complete": True}
    import torch
    torch.use_deterministic_algorithms(False)
    reference = read_json(Path(root) / "reference_runtime.json")
    environment = legacy._environment("hf", "mps")
    if environment != reference["environment"]:
        raise ValueError("Runtime environment differs from the validated pilot")
    identity = {"environment": environment, "package_hash": package["package_hash"],
                "schedule_hash": digest(schedule), "kind": kind}
    runtime_path = output / "runtime.json"
    runtime = read_json(runtime_path) if runtime_path.exists() else {**identity, "sessions": []}
    if any(runtime.get(k) != v for k, v in identity.items()):
        raise ValueError("Resume runtime identity changed")
    start = time.monotonic()
    engine = LabelOnlyBackend(config)
    engine.deadline = deadline
    if engine.fingerprint != reference["backend_fingerprint"]:
        raise ValueError("Model/tokenizer fingerprint differs from the validated pilot")
    engine.warmup()
    session = {"pid": os.getpid(), "initial_records": len(rows),
               "loading_and_warmup_s": time.monotonic()-start, "through": through}
    runtime["sessions"].append(session)
    write_json(runtime_path, runtime)
    try:
        with main_verification_context(root):
            result = collect(config, schedule, output, "m4", engine, deadline=deadline,
                             max_records=through-len(rows))
    except TimeoutError:
        result = {"budget_interrupted_answer": True, "scope": "Unscored interrupted answer; runtime charged."}
    verified = validated_rows(output, schedule, config)
    session.update(result, saved_records=len(verified), worker_wall_s=time.monotonic()-start)
    write_json(runtime_path, runtime)
    return {"saved_records": len(verified), "new_records": len(verified)-len(rows), "through": through}


def validate_stage(kind, through):
    if type(through) is not int or (kind == "main" and through not in (4, MAIN_TOTAL)) or (
            kind == "stability" and through != STABILITY_TOTAL) or kind not in ("main", "stability"):
        raise ValueError("Only four-answer check, fixed 3960-answer main, or fixed 40-answer stability stage allowed")


def run(root, kind, through, approved, package_hash, session_s, *, ledger=LEDGER):
    package, config, schedule = inputs(root, kind)
    if package_hash != package["package_hash"]:
        raise ValueError("Approval package hash does not match")
    require_authorization(root, package_hash, kind, approved)
    validate_stage(kind, through)
    rows = validated_rows(response_root(root, kind), schedule, config)
    if len(rows) >= through:
        return {"saved_records": len(rows), "requested_stage_complete": True}
    if kind == "main" and through > 4:
        verify_resume(root, package_hash)
    if kind == "stability":
        check_stability_release(root, package_hash)
    if kind == "main":
        forecast = resource_forecast(root, config, schedule, rows, ledger)
        if not forecast["within_hard_cap"]:
            return {"status": "stopped_for_resource_review", "forecast": forecast, "new_records": 0}
    with collection_session(session_s, kind, ledger) as session:
        token = uuid.uuid4().hex
        env = dict(os.environ, FRAGILITY_SIGNED_MAIN_WORKER_TOKEN=token, HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                   PYTORCH_ENABLE_MPS_FALLBACK="0", PYTORCH_MPS_FAST_MATH="0")
        deadline = session.start+session.allowance-config["budget"]["watchdog_margin_s"]
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "worker", "--root", str(root),
                   "--kind", kind, "--through", str(through), "--deadline", str(deadline), "--token", token]
        outcome = bounded_child(command, deadline=deadline, cwd=REPO, env=env)
    return {"worker": outcome, "budget": budget_summary(ledger), "status": status(root)}


def status(root):
    package, config, schedule = inputs(root)
    rows = validated_rows(root, schedule, config)
    return {"package_hash": package["package_hash"], "main_saved_answers": len(rows),
            "main_scheduled_answers": MAIN_TOTAL, "main_complete": len(rows) == MAIN_TOTAL,
            "first_four_check_exists": (Path(root) / "first_four_check.json").exists(),
            "authorization_file_exists": (Path(root) / "AUTHORIZATION.json").exists(),
            "resource_forecast": resource_forecast(root, config, schedule, rows),
            "scope": "Operational status only; no test accuracy, label diagnostics or predictor outcomes disclosed."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "status", "check-first-four", "run", "worker"))
    parser.add_argument("--root", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--kind", choices=("main", "stability"), default="main")
    parser.add_argument("--through", type=int, default=MAIN_TOTAL)
    parser.add_argument("--session-seconds", type=float, default=3600)
    parser.add_argument("--approved", action="store_true")
    parser.add_argument("--package-hash")
    parser.add_argument("--deadline", type=float)
    parser.add_argument("--token")
    args = parser.parse_args()
    if args.command == "prepare":
        with BudgetSession(LEDGER, "contingency", 600, "signed-main-preparation: input generation and independent checker"):
            result = prepare(args.root)
    elif args.command == "status":
        result = status(args.root)
    elif args.command == "check-first-four":
        with BudgetSession(LEDGER, "contingency", 120, "signed-main-preparation: fresh-process recovery check"):
            result = check_first_four(args.root)
    elif args.command == "run":
        result = run(args.root, args.kind, args.through, args.approved, args.package_hash, args.session_seconds)
    else:
        result = worker(args.root, args.kind, args.through, args.deadline, args.token)
    import json
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
