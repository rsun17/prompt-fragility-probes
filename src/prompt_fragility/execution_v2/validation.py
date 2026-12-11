"""Engineering-only paired schedule, equivalence review, and durable recovery."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import time

import numpy as np

from .. import inference as legacy
from ..io import digest, file_digest, read_json, write_json
from ..stochastic_runner import collect, load_rows

EXTRA_KEYS = ("engine_kind", "pair_id", "source_record_id", "validation_repeat")


def build_schedule(source_schedule):
    features = [r for r in source_schedule if r["role"] == "feature"][:4]
    if len(features) != 4:
        raise ValueError("Four original feature records are required")
    chosen = list(features)
    for family in ("original", "reorder", "rename", "template"):
        # Use input metadata only, not previous responses, correctness, or runtime.
        available = sorted([r for r in source_schedule if r["role"] == "measurement"
                            and r["level"] == 2 and r["family"] == family],
                           key=lambda r: (len(r["prompt"]), r["record_id"]))
        unique = {}
        for row in available:
            unique.setdefault(row["pool_record_id"], row)
        values = list(unique.values())
        selected = [next(r for r in values if r["gold"] == gold) for gold in ("YES", "NO")]
        selected.append(next(r for r in reversed(values) if r not in selected))
        chosen.extend(selected)
    schedule = []
    candidates = []
    for i, source in enumerate(chosen):
        pair_id = f"pair_{i+1:02d}"
        order = ("reference", "label_only_v2") if i % 2 == 0 else ("label_only_v2", "reference")
        for kind in order:
            row = deepcopy(source)
            row.update(source_record_id=source["record_id"], pair_id=pair_id,
                       record_id="eff_"+digest([pair_id, kind])[:32], engine_kind=kind,
                       level=0, validation_repeat=False, repeat_of=None)
            schedule.append(row)
            if kind == "label_only_v2":
                candidates.append(row)
    # Two unchanged feature paths, two lean measurement paths. The first feature
    # was saved before the required first-four exit, so its repeat crosses sessions.
    for index in (0, 2, 4, 13):
        row = deepcopy(candidates[index])
        row.update(record_id="eff_repeat_"+digest(row["record_id"])[:32],
                   repeat_of=row["record_id"], validation_repeat=True)
        schedule.append(row)
    if len(schedule) != 36 or len({r["record_id"] for r in schedule}) != 36:
        raise ValueError("Unexpected engineering schedule")
    return schedule


def validated_rows(root, schedule, config, *, repair=False):
    # Verify all complete lines before allowing the legacy safe-tail repair.
    rows = load_rows(root, schedule, config, allow_partial=True)
    for row, expected in zip(rows, schedule):
        if any(row.get(k) != expected[k] for k in EXTRA_KEYS) or row.get("validation_only") is not True:
            raise ValueError("Validation identity changed")
        if row["engine_kind"] == "label_only_v2" and row["role"] == "measurement":
            if (row["observables"] != {} or row["token_alignment"] is not None
                    or row.get("measurement_diagnostics") != "not_collected_label_only_v2"
                    or any(row["feature_costs"][key] != 0 for key in ("prompt_s", "answer_s", "confidence_s"))):
                raise ValueError("Label-only diagnostics contract changed")
    if repair:
        rows = load_rows(root, schedule, config, repair=True)
    return rows


def compare(a, b, root):
    exact = ("response", "generated_token_ids", "truncated", "input_tokens", "output_tokens",
             "readouts", "answer", "correct", "error_type")
    result = {"exact_answer_match": all(a[k] == b[k] for k in exact),
              "feature_match": None, "confidence_match": None, "alignment_match": None}
    if a["role"] != "measurement":
        result["alignment_match"] = a["token_alignment"] == b["token_alignment"]
        result["confidence_match"] = set(a["observables"]) == set(b["observables"]) and all(
            np.isclose(v, b["observables"][k], atol=1e-3, rtol=1e-3)
            for k, v in a["observables"].items())
        with np.load(Path(root)/a["feature_path"], allow_pickle=False) as x, np.load(Path(root)/b["feature_path"], allow_pickle=False) as y:
            result["feature_match"] = set(x.files) == set(y.files) and all(
                x[k].shape == y[k].shape and np.allclose(x[k], y[k], atol=1e-3, rtol=1e-3) for k in x.files)
    result = {k: bool(v) if v is not None else None for k, v in result.items()}
    result["passed"] = all(v is not False for v in result.values())
    return result


def review(rows, root):
    pairs = {}
    by_id = {r["record_id"]: r for r in rows}
    checks, repeat_checks = [], []
    for row in rows:
        if row["validation_repeat"]:
            repeat_checks.append({"record_id": row["record_id"], **compare(by_id[row["repeat_of"]], row, root)})
        else:
            pairs.setdefault(row["pair_id"], {})[row["engine_kind"]] = row
    for pair_id, arms in pairs.items():
        if len(arms) == 2:
            a, b = arms["reference"], arms["label_only_v2"]
            checks.append({"pair_id": pair_id, "role": a["role"], "family": a["family"], **compare(a, b, root)})
    failed_direct = any(r.get("technical_check", {}).get("status") == "failed" for r in rows)
    labels = sorted({r["answer"] for r in rows if r.get("technical_check", {}).get("status") == "passed"})
    failed = failed_direct or any(not r["passed"] for r in checks+repeat_checks)
    complete = len(rows) == 36
    synthetic = any(r.get("synthetic") for r in rows)
    result = {"saved_answers": len(rows), "complete": complete, "technical_failure": failed,
              "pairs": checks, "repeats": repeat_checks, "verified_feature_labels": labels,
              "synthetic": synthetic, "main_authorized": False, "new_calibration_authorized": False,
              "equivalence_passed": complete and not failed and labels == ["NO", "YES"] and not synthetic,
              "scope": "Engineering equivalence only; not stochastic prediction stability, H1, or measurement quality."}
    if complete and not failed and not synthetic:
        costs = {}
        for role in ("measurement", "feature"):
            sums = {kind: sum(r["elapsed_s"]+sum(r["feature_costs"].values())
                             for r in rows if r["role"] == role and r["engine_kind"] == kind
                             and not r["validation_repeat"]) for kind in ("reference", "label_only_v2")}
            costs[role] = {**sums, "reference_over_candidate": sums["reference"]/sums["label_only_v2"]
                          if sums["label_only_v2"] > 0 else None}
        result["paired_path_runtime_s"] = costs
        result["timing_scope"] = "Synchronized generation plus required per-response work. Loading, direct verification, saving and review are charged separately in the session ledger. This small engineering sample is not a main-runtime guarantee."
    return result


def checkpoint(root, rows, *, create=False):
    root = Path(root)
    path = root/"first_four_checkpoint.json"
    if len(rows) < 4:
        return False
    lines = (root/"responses.jsonl").read_bytes().splitlines(keepends=True)
    import hashlib
    prefix = b"".join(lines[:4])
    state = {"prefix_bytes": len(prefix), "prefix_sha256": hashlib.sha256(prefix).hexdigest(),
             "row_hashes": [r["row_hash"] for r in rows[:4]],
             "feature_hashes": {r["feature_path"]: file_digest(root/r["feature_path"])
                                for r in rows[:4] if r["feature_path"]}}
    if path.exists():
        if read_json(path) != state:
            raise ValueError("First-four prefix or feature files changed after resume")
    elif len(rows) == 4 and create:
        write_json(path, state)
    else:
        raise ValueError("Missing mandatory first-four checkpoint")
    return True


def collect_validation(config, schedule, root, engine, *, target, deadline, synthetic=False):
    if target not in (4, 36):
        raise ValueError("Only the first-four and complete engineering stages are supported")
    rows = validated_rows(root, schedule, config, repair=True)
    if target == 36 and not checkpoint(root, rows):
        raise ValueError("Complete and review the first-four checkpoint in a separate process")
    if review(rows, root)["technical_failure"]:
        raise ValueError("A saved equivalence check failed; investigate before continuing")
    while len(rows) < target and time.monotonic()+180 < deadline:
        before = len(rows)
        collect(config, schedule, root, "preflight", engine, deadline=deadline, max_records=1,
                synthetic=synthetic, verify_measurements=not synthetic)
        rows = validated_rows(root, schedule, config)
        if len(rows) == before:
            break
        checkpoint(root, rows, create=True)
        if review(rows, root)["technical_failure"]:
            raise ValueError("Paired equivalence failed; raw results preserved, no further answers")
    return {"saved_answers": len(rows), "target": target, "stage_complete": len(rows) == target}
