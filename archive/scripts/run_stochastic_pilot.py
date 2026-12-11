"""Prepare/review a local pilot; real inference requires a separate explicit flag."""
from __future__ import annotations

import argparse
from collections import Counter
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import uuid

from prompt_fragility import inference as legacy
from prompt_fragility.generate import validate_manifest
from prompt_fragility.io import digest, file_digest, read_json, read_jsonl, write_json, write_jsonl
from prompt_fragility.stochastic_design import (
    build_schedule, measurement_summary, select_calibration, stage_rows, validate_config)
from prompt_fragility.stochastic_runner import (
    BudgetSession, SamplingBackend, collect, load_rows, preflight_checks)
from prompt_fragility.validation import load_verified_manifest

REPO = Path(__file__).resolve().parents[1]
POOL = REPO / "dist/colab_pilot_2026-11-02/upload/manifest.jsonl"
POOL_SHA = "b6d374d1e550e3ac140af608de12ae4150de560ac6143942997fabda6c097fa7"
LEDGER = REPO / "private_validation/restored_study_budget.json"


def code_hashes():
    paths = [Path(__file__), *sorted((REPO/"src/prompt_fragility").glob("*.py"))]
    return {str(p.relative_to(REPO)): file_digest(p) for p in paths}


def prepare(root, config_path):
    if not __debug__:
        raise ValueError("Preparation requires enabled assertions in the existing independent checker")
    root = root.resolve()
    if root.exists() and any(root.iterdir()):
        raise ValueError("Prepare into a new empty directory; never replace results or an approval package")
    config = validate_config(read_json(config_path))
    if config["dataset"]["phase"] != "pilot":
        raise ValueError("This driver prepares only calibration, never main data")
    full, _ = load_verified_manifest(POOL, POOL_SHA)
    pool = select_calibration(full, config["dataset"]["calibration_structures"],
                              config["dataset"]["selection_seed"])
    schedule = build_schedule(pool, config["measurement"]["seed"])
    root.mkdir(parents=True, exist_ok=True)
    write_json(root/"config.json", config)
    write_jsonl(root/"pool.jsonl", pool)
    write_jsonl(root/"schedule.jsonl", schedule)
    write_json(root/"structural_validation.json", validate_manifest(pool))
    # The existing separate checker audits unchanged English and exact logic.
    sys.path.insert(0, str(REPO/"private_validation"))
    from review_pilot import audit
    semantic = audit(root/"pool.jsonl")
    semantic["scope"] = "Automated recheck of an unchanged-content subset; no new manual-review attestation."
    write_json(root/"semantic_validation.json", semantic)
    write_json(root/"excluded_from_main.json", {
        "structure_ids": sorted({r["structure_id"] for r in full}),
        "scope": "All one hundred historical pilot structures remain excluded."})
    originals = [r for r in pool if r["family"] == "original"]
    write_json(root/"case_list.json", [
        {"case": i+1, "source_id": r["source_id"], "structure_id": r["structure_id"],
         "mode": r["generation_mode"], "gold": r["gold"],
         "engineering_repeat": i < 4}
        for i, r in enumerate(originals)])
    write_json(root/"prepared_environment.json", {
        "python": sys.version, "executable": sys.executable,
        "packages": {name: importlib.metadata.version(name) for name in
                     ("torch", "transformers", "numpy", "scikit-learn", "safetensors")},
        "scope": "Package metadata only; model loading and GPU validation have not been performed."})
    # Copy only code for local reproducibility. No publication or cloud action.
    for relative in code_hashes():
        destination = root/"source_snapshot"/relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO/relative, destination)
    frozen = [p for p in root.rglob("*") if p.is_file()]
    spec = {"schema_version": 1, "status": "prepared_not_run",
            "config_hash": config["config_hash"], "full_pilot_pool_sha256": POOL_SHA,
            "files": {str(p.relative_to(root)): file_digest(p) for p in frozen},
            "code_hashes": code_hashes(), "budget_ledger": str(LEDGER),
            "groups": len(originals), "strata": dict(Counter(f"{r['generation_mode']}/{r['gold']}" for r in originals)),
            "stage_cumulative_answers": {s: len(stage_rows(schedule, s)) for s in ("preflight", "m2", "m4", "m8")},
            "pilot_wall_cap_s": 21600, "project_wall_cap_s": 144000,
            "main_authorized": False, "inference_authorized": False, "uploads_authorized": False,
            "scope": "Calibration and engineering checks only; no learned-predictor selection or main collection."}
    spec["package_hash"] = digest(spec)
    write_json(root/"pilot_spec.json", spec)
    BudgetSession.initialize(LEDGER)
    return {k: spec[k] for k in ("status", "groups", "strata", "stage_cumulative_answers", "package_hash")}


def inputs(root):
    spec = read_json(root/"pilot_spec.json")
    if spec["package_hash"] != digest({k: v for k, v in spec.items() if k != "package_hash"}):
        raise ValueError("Pilot specification changed")
    for relative, expected in spec["files"].items():
        if file_digest(root/relative) != expected:
            raise ValueError(f"Prepared file changed: {relative}")
    if spec["code_hashes"] != code_hashes():
        raise ValueError("Execution code changed after preparation; prepare a fresh package")
    config = validate_config(read_json(root/"config.json"))
    if config["config_hash"] != spec["config_hash"]:
        raise ValueError("Config hash changed")
    pool, schedule = read_jsonl(root/"pool.jsonl"), read_jsonl(root/"schedule.jsonl")
    if schedule != build_schedule(pool, config["measurement"]["seed"]):
        raise ValueError("Frozen role/block/seed schedule fails regeneration")
    return spec, config, schedule


def status(root):
    spec, config, schedule = inputs(root)
    rows = load_rows(root, schedule, config, allow_partial=True)
    result = {"status": "not_run" if not rows else "in_progress",
              "saved_answers": len(rows), "main_started": False, "uploads": 0,
              "package_hash": spec["package_hash"],
              "interrupted_tail_pending": legacy._read_responses(root/"responses.jsonl")[1] is not None,
              "preflight": preflight_checks(rows, root)}
    for m in (2, 4, 8):
        if len(rows) >= len(stage_rows(schedule, f"m{m}")):
            result[f"m{m}"] = measurement_summary(schedule, rows, m)
    result["budget"] = read_json(LEDGER) if LEDGER.exists() else None
    return result


def stage_guard(root, stage, rows, config, schedule):
    if any(r.get("technical_check", {}).get("status") == "failed" for r in rows):
        raise ValueError("Saved measurement failure requires investigation before further collection")
    if stage != "preflight":
        if not preflight_checks(rows, root)["passed"]:
            raise ValueError("Complete the same-seed/token-position preflight before label collection")
        runtime = read_json(root/"runtime.json")
        if len(runtime["sessions"]) < 2:
            raise ValueError("A stopped-and-resumed real session must be checked before labels")
    if stage in ("m4", "m8"):
        earlier = 2 if stage == "m4" else 4
        previous = measurement_summary(schedule, rows, earlier)
        if previous["H1_measurement_gate"]["passed"]:
            raise ValueError("H1 measurement gate already passed; do not spend more on repetitions")


def extension_time_guard(stage, rows, schedule, ledger):
    if stage not in ("m4", "m8"):
        return
    state = read_json(ledger)
    remaining = min(state["caps_s"]["pilot"] - sum(s["charged_s"] for s in state["sessions"] if s["category"] == "pilot"),
                    state["project_cap_s"] - sum(s["charged_s"] for s in state["sessions"]))
    measurements = [r for r in rows if r["role"] == "measurement"]
    averages = {}
    for family in ("original", "reorder", "rename", "template"):
        costs = [r["elapsed_s"] + sum(r["feature_costs"].values()) for r in measurements if r["family"] == family]
        if not costs:
            raise ValueError("Extension requires measured times for every family")
        averages[family] = sum(costs)/len(costs)
    extra = stage_rows(schedule, stage)[len(rows):]
    estimate = 1.25 * sum(averages[r["family"]] for r in extra) + 120
    if estimate > remaining:
        raise ValueError("Next complete measurement level is projected to exceed the remaining six-hour allowance")


def worker(root, stage, deadline, max_records, token):
    if not token or token != os.environ.get("FRAGILITY_LOCAL_WORKER_TOKEN"):
        raise ValueError("Worker must be launched by the approved budget-wrapped run command")
    _, config, schedule = inputs(root)
    rows = load_rows(root, schedule, config, repair=True)
    stage_guard(root, stage, rows, config, schedule)
    if len(rows) >= len(stage_rows(schedule, stage)):
        return {"new_records": 0, "stage_complete": True}
    import torch
    torch.use_deterministic_algorithms(False)
    environment = legacy._environment("hf", "mps")
    identity = {"environment": environment, "config_hash": config["config_hash"],
                "schedule_hash": digest(schedule), "code_hashes": code_hashes()}
    runtime_path = root/"runtime.json"
    runtime = read_json(runtime_path) if runtime_path.exists() else {**identity, "sessions": []}
    if any(runtime[k] != v for k, v in identity.items()):
        raise ValueError("Resume environment/configuration changed")
    start = time.monotonic()
    engine = SamplingBackend(config)
    engine.deadline = deadline
    if "backend_fingerprint" in runtime and runtime["backend_fingerprint"] != engine.fingerprint:
        raise ValueError("Loaded model/tokenizer fingerprint changed")
    runtime["backend_fingerprint"] = engine.fingerprint
    engine.warmup()
    runtime["sessions"].append({"pid": os.getpid(), "initial_records": len(rows),
                                "loading_and_warmup_s": time.monotonic()-start})
    legacy._atomic_json(runtime_path, runtime)
    result = collect(config, schedule, root, stage, engine, deadline=deadline, max_records=max_records)
    runtime["sessions"][-1].update(result, worker_wall_s=time.monotonic()-start)
    legacy._atomic_json(runtime_path, runtime)
    return result


def run(root, stage, approved, package_hash, max_records, session_s):
    # All rejection checks precede imports/loads of the actual language model.
    spec, config, schedule = inputs(root)
    if not approved or package_hash != spec["package_hash"]:
        raise ValueError("Real inference needs explicit approval of this exact package hash")
    if max_records is not None and (type(max_records) is not int or max_records < 0):
        raise ValueError("max_records must be a nonnegative integer")
    rows = load_rows(root, schedule, config, allow_partial=True)
    stage_guard(root, stage, rows, config, schedule)
    if max_records == 0 or len(rows) >= len(stage_rows(schedule, stage)):
        return {"new_records": 0, "stage_complete": True}
    extension_time_guard(stage, rows, schedule, LEDGER)
    with BudgetSession(LEDGER, "pilot", session_s) as budget:
        if budget.allowance < 240:
            return {"status": "insufficient_remaining_time"}
        token = uuid.uuid4().hex
        env = dict(os.environ, FRAGILITY_LOCAL_WORKER_TOKEN=token, HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                   PYTORCH_ENABLE_MPS_FALLBACK="0", PYTORCH_MPS_FAST_MATH="0")
        deadline = budget.start + budget.allowance - 30
        command = [sys.executable, str(Path(__file__).resolve()), "_worker", "--run", str(root),
                   "--stage", stage, "--deadline", str(deadline), "--worker-token", token]
        if max_records is not None:
            command += ["--max-records", str(max_records)]
        child = subprocess.Popen(command, cwd=REPO, env=env, start_new_session=True)
        watchdog = False
        try:
            child.wait(timeout=max(1, deadline-time.monotonic()))
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            watchdog = True
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        if child.returncode and not watchdog:
            raise RuntimeError(f"Collector stopped with exit code {child.returncode}; time remains charged")
        return {"status": "watchdog_stopped" if watchdog else "session_finished",
                "elapsed_s": time.monotonic()-budget.start, "stage": stage}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "status", "summary", "run", "_worker"])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=REPO/"configs/stochastic_pilot.json")
    parser.add_argument("--stage", choices=["preflight", "m2", "m4", "m8"], default="preflight")
    parser.add_argument("--authorize-local-inference", action="store_true")
    parser.add_argument("--package-sha256")
    parser.add_argument("--session-seconds", type=float, default=3600)
    parser.add_argument("--max-records", type=int)
    parser.add_argument("--deadline", type=float, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--worker-token", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.run.resolve()
    try:
        if args.action == "prepare":
            result = prepare(root, args.config)
        elif args.action in ("status", "summary"):
            result = status(root)
            if args.action == "summary":
                write_json(root/"measurement_summary.json", result)
        elif args.action == "_worker":
            result = worker(root, args.stage, args.deadline, args.max_records, args.worker_token)
        else:
            result = run(root, args.stage, args.authorize_local_inference, args.package_sha256,
                         args.max_records, args.session_seconds)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
