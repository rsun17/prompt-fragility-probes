"""Prepare or inspect locally. Real model execution requires separate approval."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import time
import uuid

from prompt_fragility import inference as legacy
from prompt_fragility.io import digest, file_digest, read_json, read_jsonl, write_json, write_jsonl
from prompt_fragility.stochastic_design import validate_config
from prompt_fragility.execution_v2.backend import ComparisonBackend
from prompt_fragility.execution_v2.budget import (
    BudgetSession, bounded_child, migrate, summary as budget_summary)
from prompt_fragility.execution_v2.validation import (
    build_schedule, checkpoint, collect_validation, review, validated_rows)

REPO = Path(__file__).resolve().parents[1]
OLD_LEDGER = REPO/"private_validation/restored_study_budget.json"
LEDGER = REPO/"private_validation/study_budget_v2.json"
EXECUTION = REPO/"configs/efficiency_validation_v2.json"


def code_hashes():
    paths = [Path(__file__), *sorted((REPO/"src/prompt_fragility").rglob("*.py"))]
    return {str(p.relative_to(REPO)): file_digest(p) for p in paths}


def reference(execution):
    expected = {"workflow": "signed-degradation-engineering-validation-v2",
                "reference_run": "runs/stochastic_pilot_2026-11-21",
                "reference_package_hash": "1c47e03b9f5c2da0441c1e99d78b07629b87a92d5b8ea5dc31da4de372aa8dcb",
                "planning_target_s": 216000, "hard_cap_s": 234000,
                "validation_scope_cap_s": 5400, "max_answers": 36, "first_stage_answers": 4,
                "watchdog_margin_s": 30, "new_answer_margin_s": 180,
                "main_authorized": False, "calibration_authorized": False, "uploads_authorized": False}
    if execution != expected:
        raise ValueError("Engineering execution settings differ from the reviewed plan")
    source = REPO/execution["reference_run"]
    old = read_json(source/"pilot_spec.json")
    if (old["package_hash"] != execution["reference_package_hash"]
            or old["package_hash"] != digest({k:v for k,v in old.items() if k != "package_hash"})):
        raise ValueError("Historical reference package changed")
    for path, sha in old["code_hashes"].items():
        if file_digest(REPO/path) != sha:
            raise ValueError(f"Historical scientific implementation changed: {path}")
    for path in ("config.json", "schedule.jsonl"):
        if file_digest(source/path) != old["files"][path]:
            raise ValueError("Historical scientific inputs changed")
    return source


def prepare(root):
    if root.exists() and any(root.iterdir()):
        raise ValueError("Use a new empty directory; never overwrite a prepared package")
    execution = read_json(EXECUTION)
    source = reference(execution)
    config = validate_config(read_json(source/"config.json"))
    schedule = build_schedule(read_jsonl(source/"schedule.jsonl"))
    root.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source/"config.json", root/"scientific_reference.json")
    write_json(root/"execution.json", execution)
    write_jsonl(root/"schedule.jsonl", schedule)
    write_json(root/"reference_runtime.json", read_json(source/"runtime.json"))
    write_json(root/"case_list.json", [
        {key:r[key] for key in ("record_id", "source_record_id", "source_id", "structure_id",
                                "pair_id", "engine_kind", "role", "family", "gold", "sample_seed",
                                "validation_repeat", "repeat_of")} for r in schedule])
    write_json(root/"prepared_environment.json", {
        "python": sys.version, "executable": sys.executable,
        "packages": {p:importlib.metadata.version(p) for p in
                     ("torch", "transformers", "numpy", "scikit-learn", "safetensors")},
        "scope": "Metadata inspection only. No pretrained model loaded."})
    for relative in code_hashes():
        path = root/"source_snapshot"/relative
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO/relative, path)
    for test in sorted((REPO/"tests").glob("test_*.py")):
        path = root/"source_snapshot/tests"/test.name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(test, path)
    if (REPO/"private_validation/efficiency_program_checks.json").exists():
        shutil.copyfile(REPO/"private_validation/efficiency_program_checks.json", root/"program_checks.json")
    approval = """# Local efficiency validation review

Status: prepared, no real inference authorized by this package.

The original signed accuracy-degradation question, H1/H2 roles, sampling,
prompt, precision, batch size one, 1024-token ceiling, seed schedule, answer
readout and feature extraction remain unchanged. The old scientific_reference
file retains its historical budget fields for byte identity; those fields do
not control this execution. execution.json and the version-two ledger do.

Only measurement answers skip unused logit history, confidence, alignment and
feature replay. Feature answers keep the original full path. Output tokens,
raw text, cutoff status and both answer parsers must match exactly in each pair.
Features and confidence must match at atol=rtol=0.001; direct checks remain.

## Fixed sample and sequence

Use 16 old pilot records: the first four stratified feature originals and three
measurement prompts per family (original, reorder, rename, template). For each
family choose the shortest YES prompt, shortest NO prompt, and longest remaining
prompt; break ties by old record ID. Selection reads no previous model outcomes.
Run reference and candidate once each, with alternating order: 32 answers.
Then repeat four candidate answers (two feature, two measurement): 36 total.
Pair seeds match; repeats reuse their source seeds. These engineering answers
are excluded from calibration labels, main data and learned-predictor fitting.

1. Run the first four answers and exit. Check both completed pairs and save a
   content hash of the four rows and their feature files.
2. Start a new process. Confirm the saved prefix is unchanged, then finish the
   remaining 32 answers. Stop immediately on a technical mismatch.
3. Review equivalence, both YES/NO direct checks, cross-process recovery, all
   four repeats, paired runtime, startup/verification costs and the ledger.

## Time and stop rules

All new offline checks, preparation, failed attempts, loading, warmup, validation
and review share a cumulative 5400-second allowance. Resuming never resets it.
The historical 10548.009549125003 seconds remain charged to the total study.
Plan for 60 hours total; hard ceiling 65 hours total. Validation cannot borrow
from other scopes. Reserve time durably before launch; stop the process group
30 seconds early, allow at most 5 seconds for graceful termination followed by
5 seconds for forced termination. Do not start an answer within 180 seconds of
the worker deadline. Unfinished budget-stopped answers are not model failures.
An unclosed reservation blocks further launches until explicit reconciliation.

No performance promise or 1.9x pass threshold. Report speed only for equivalent
complete pairs, with per-answer and session costs distinguished. Any mismatch,
missing verification, incomplete run, or budget exhaustion requires review.
A successful engineering check only supports using the lean collector in a
separately reviewed calibration package; it does not clear the main experiment.
The previous m2 noise ratio 0.6299 remains above the 0.5 measurement gate.

All files stay local. No calibration increment, main experiment, upload,
publication, Git commit or push is included. See case_list.json for exact IDs
and seeds, validation_spec.json for the frozen package identity, and
RUN_COMMANDS.md for executable commands after approval.
"""
    (root/"APPROVAL.md").write_text(approval)
    spec = {"schema_version": 2, "status": "prepared_not_run", "config_hash": config["config_hash"],
            "files": {str(p.relative_to(root)): file_digest(p) for p in sorted(root.rglob("*")) if p.is_file()},
            "code_hashes": code_hashes(), "budget_ledger": str(LEDGER),
            "inference_authorized": False, "main_authorized": False, "uploads_authorized": False,
            "max_answers": 36, "validation_scope_cap_s": 5400}
    spec["package_hash"] = digest(spec)
    write_json(root/"validation_spec.json", spec)
    commands = f'''# Commands after separate approval

Preparation and offline checks are complete. These commands are documented,
not executed. Run the first stage, inspect its status, then continue only if
the two pairs and checkpoint pass. No command starts calibration or main data.

```sh
cd '{REPO}'
PFP_PYTHON='{sys.executable}'
PFP_RUN='{root}'
PFP_PACKAGE='{spec["package_hash"]}'

"$PFP_PYTHON" scripts/run_efficiency_validation.py status --run "$PFP_RUN"
"$PFP_PYTHON" scripts/run_efficiency_validation.py run --run "$PFP_RUN" --stage first4 --session-seconds 900 --authorize-local-inference --package-sha256 "$PFP_PACKAGE"
"$PFP_PYTHON" scripts/run_efficiency_validation.py status --run "$PFP_RUN"
"$PFP_PYTHON" scripts/run_efficiency_validation.py run --run "$PFP_RUN" --stage remaining --session-seconds 5400 --authorize-local-inference --package-sha256 "$PFP_PACKAGE"
"$PFP_PYTHON" scripts/run_efficiency_validation.py review --run "$PFP_RUN"
```

The second session is clamped to the unspent cumulative allowance, less a
60-second report reserve; 5400 is a request ceiling, not another 90 minutes.
Use the same run directory and stage to resume an incomplete stage. The ledger
charges elapsed failed sessions and refuses abandoned reservations. Do not edit
the schedule, settings, saved rows or ledger to force a pass. Keep the Mac awake
and connected to power during the approved run; suspension can consume the
wall allowance and cause an incomplete check.
'''
    (root/"RUN_COMMANDS.md").write_text(commands)
    write_json(root/"FILE_MANIFEST.json", {"files": {str(p.relative_to(root)): file_digest(p)
               for p in sorted(root.rglob("*")) if p.is_file()}, "scope": "Local review only; no upload authorization."})
    return {"package_hash": spec["package_hash"], "answers_scheduled": 36, "real_answers": 0,
            "inference_authorized": False}


def inputs(root):
    spec = read_json(root/"validation_spec.json")
    if spec["package_hash"] != digest({k:v for k,v in spec.items() if k != "package_hash"}):
        raise ValueError("Validation specification changed")
    for relative, expected in spec["files"].items():
        if file_digest(root/relative) != expected:
            raise ValueError(f"Prepared file changed: {relative}")
    if spec["code_hashes"] != code_hashes():
        raise ValueError("Code changed after preparation; prepare a new review package")
    source = reference(read_json(root/"execution.json"))
    config = validate_config(read_json(root/"scientific_reference.json"))
    schedule = read_jsonl(root/"schedule.jsonl")
    if config["config_hash"] != spec["config_hash"] or schedule != build_schedule(read_jsonl(source/"schedule.jsonl")):
        raise ValueError("Scientific configuration or validation schedule changed")
    return spec, config, schedule


def status(root):
    spec, config, schedule = inputs(root)
    rows = validated_rows(root, schedule, config)
    result = review(rows, root)
    result["package_hash"] = spec["package_hash"]
    result["budget"] = budget_summary(LEDGER)
    result["checkpoint_verified"] = checkpoint(root, rows) if len(rows) >= 4 else False
    runtime = read_json(root/"runtime.json") if (root/"runtime.json").exists() else {"sessions": []}
    result["restart_observed"] = any(s["initial_records"] == 4 for s in runtime["sessions"])
    result["validation_passed"] = result["equivalence_passed"] and result["restart_observed"] and result["checkpoint_verified"]
    result["runtime_sessions"] = runtime["sessions"]
    return result


def worker(root, stage, deadline, token):
    if not token or token != os.environ.get("FRAGILITY_V2_WORKER_TOKEN"):
        raise ValueError("Worker must be launched by the approved budget wrapper")
    _, config, schedule = inputs(root)
    rows = validated_rows(root, schedule, config, repair=True)
    import torch
    torch.use_deterministic_algorithms(False)
    environment = legacy._environment("hf", "mps")
    previous = read_json(root/"reference_runtime.json")
    if environment != previous["environment"]:
        raise ValueError("Hardware or runtime settings differ from the completed pilot")
    identity = {"environment": environment, "config_hash": config["config_hash"],
                "schedule_hash": digest(schedule), "code_hashes": code_hashes(),
                "execution": "serial-reference-versus-label-only-v2"}
    path = root/"runtime.json"
    runtime = read_json(path) if path.exists() else {**identity, "sessions": []}
    if any(runtime[k] != v for k,v in identity.items()):
        raise ValueError("Resume environment or execution identity changed")
    start = time.monotonic()
    engine = ComparisonBackend(config)
    engine.deadline = deadline
    if engine.fingerprint != previous["backend_fingerprint"]:
        raise ValueError("Model/tokenizer/sampling fingerprint differs from the completed pilot")
    engine.warmup()
    runtime["sessions"].append({"pid": os.getpid(), "initial_records": len(rows),
                                "loading_and_warmup_s": time.monotonic()-start})
    write_json(path, runtime)
    result = collect_validation(config, schedule, root, engine, target=4 if stage == "first4" else 36,
                                deadline=deadline)
    runtime["sessions"][-1].update(result, worker_wall_s=time.monotonic()-start)
    write_json(path, runtime)
    return result


def run(root, stage, approved, package_hash, session_s):
    spec, config, schedule = inputs(root)
    if not approved or package_hash != spec["package_hash"]:
        raise ValueError("Separate approval of this exact package is required before model loading")
    rows = validated_rows(root, schedule, config)
    assessment = review(rows, root)
    if assessment["technical_failure"]:
        raise ValueError("Saved equivalence failure requires investigation")
    if stage == "first4" and len(rows) > 4:
        raise ValueError("The first-four stage already ended")
    target = 4 if stage == "first4" else 36
    if len(rows) == target:
        return {"new_answers": 0, "stage_complete": True}
    if stage == "remaining" and (len(rows) < 4 or not checkpoint(root, rows)):
        raise ValueError("First-four checkpoint and pair review are required")
    if not isinstance(session_s, (float, int)) or not 0 < session_s <= 5400:
        raise ValueError("Session request must be positive and at most 5400 seconds")
    remaining = budget_summary(LEDGER)["scope_remaining_s"]["efficiency_validation"]
    request = min(session_s, remaining-60)
    if request < 240:
        return {"status": "insufficient_time_for_new_answers", "remaining_s": remaining}
    with BudgetSession(LEDGER, "efficiency_validation", request, f"Paired engineering validation: {stage}") as budget:
        token = uuid.uuid4().hex
        env = dict(os.environ, FRAGILITY_V2_WORKER_TOKEN=token, HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                   PYTORCH_ENABLE_MPS_FALLBACK="0", PYTORCH_MPS_FAST_MATH="0")
        deadline = budget.start+budget.allowance-30
        command = [sys.executable, str(Path(__file__).resolve()), "_worker", "--run", str(root),
                   "--stage", stage, "--deadline", str(deadline), "--worker-token", token]
        result = bounded_child(command, deadline=deadline, cwd=REPO, env=env)
    result["budget"] = budget_summary(LEDGER)
    return result


def checks():
    with BudgetSession(LEDGER, "efficiency_validation", 600, "Offline program checks; no pretrained model") as budget:
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        command = [sys.executable, "-m", "pytest", "-q", "--junitxml=private_validation/efficiency_pytest.xml"]
        result = bounded_child(command, deadline=budget.start+budget.allowance-30, cwd=REPO, env=env)
        if result["watchdog_or_interrupt_stop"]:
            raise RuntimeError("Offline checks did not finish")
    import xml.etree.ElementTree as ET
    suites = ET.parse(REPO/"private_validation/efficiency_pytest.xml").getroot()
    counts = {k:sum(int(s.attrib.get(k, 0)) for s in suites.iter("testsuite"))
              for k in ("tests", "failures", "errors", "skipped")}
    result.update(counts, real_model_answers=0, scope="Offline program checks only; no empirical speed or MPS equivalence claim.",
                  code_hashes=code_hashes(), tests_sha256={p.name:file_digest(p) for p in sorted((REPO/"tests").glob("test_*.py"))},
                  budget=budget_summary(LEDGER))
    write_json(REPO/"private_validation/efficiency_program_checks.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "status", "review", "checks", "run", "_worker"])
    parser.add_argument("--run", type=Path, default=REPO/"runs/efficiency_validation_2026-11-22")
    parser.add_argument("--stage", choices=["first4", "remaining"], default="first4")
    parser.add_argument("--authorize-local-inference", action="store_true")
    parser.add_argument("--package-sha256")
    parser.add_argument("--session-seconds", type=float, default=900)
    parser.add_argument("--deadline", type=float, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--worker-token", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.run.resolve()
    try:
        if args.action in ("prepare", "checks"):
            migrate(OLD_LEDGER, LEDGER)
        if args.action == "prepare":
            with BudgetSession(LEDGER, "efficiency_validation", 120, "Prepare frozen local review package; no inference"):
                result = prepare(root)
        elif args.action == "checks":
            result = checks()
        elif args.action == "status":
            result = status(root)
        elif args.action == "review":
            with BudgetSession(LEDGER, "efficiency_validation", 60, "Review saved validation answers; no inference"):
                result = status(root)
            result["budget"] = budget_summary(LEDGER)
            write_json(root/"validation_review.json", result)
        elif args.action == "_worker":
            result = worker(root, args.stage, args.deadline, args.worker_token)
        else:
            result = run(root, args.stage, args.authorize_local_inference, args.package_sha256, args.session_seconds)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, RuntimeError, FileNotFoundError, BlockingIOError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
