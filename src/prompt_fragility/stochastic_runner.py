"""Separate sampling collector; preserves the historical greedy collector."""
from __future__ import annotations

import fcntl
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np

from . import inference as legacy
from .io import digest, file_digest, read_json
from .paired_pilot import verify_direct
from .stochastic_design import SCHEDULE_KEYS, stage_rows


class SamplingBackend(legacy._HFBackend):
    def __init__(self, config, **testing):
        super().__init__(config, **testing)
        if self.model_spec.get("do_sample") is not True:
            raise ValueError("SamplingBackend requires an explicit stochastic policy")
        self.deadline = math.inf
        self.fingerprint = {**self.fingerprint, "implementation": "signed-sampling-v1",
                            "sampling": {k: self.model_spec[k] for k in
                                         ("temperature", "top_p", "top_k", "do_sample",
                                          "repetition_penalty", "num_beams")}}

    def _generate(self, inputs, max_tokens):
        from transformers import StoppingCriteria, StoppingCriteriaList
        owner = self
        class Deadline(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return time.monotonic() >= owner.deadline
        eos = getattr(self.model.generation_config, "eos_token_id", None)
        eos = self.tokenizer.eos_token_id if eos is None else eos
        pad = self.tokenizer.pad_token_id
        pad = (eos[0] if isinstance(eos, (tuple, list)) else eos) if pad is None else pad
        return self.model.generate(
            **inputs, do_sample=True, temperature=self.model_spec["temperature"],
            top_p=self.model_spec["top_p"], top_k=self.model_spec["top_k"],
            num_beams=self.model_spec["num_beams"], num_return_sequences=1,
            repetition_penalty=self.model_spec["repetition_penalty"],
            max_new_tokens=max_tokens, return_dict_in_generate=True, output_logits=True,
            output_scores=False, output_hidden_states=False, use_cache=True,
            pad_token_id=pad, eos_token_id=eos, stopping_criteria=StoppingCriteriaList([Deadline()]))

    def infer(self, record, capture_features, **kwargs):
        # Identity-derived seeds make restart position irrelevant to sampling.
        seed = record["sample_seed"]
        random.seed(seed)
        np.random.seed(seed % (2**32))
        self.torch.manual_seed(seed)
        if self.device == "mps":
            self.torch.mps.manual_seed(seed)
        result = super().infer(record, capture_features, **kwargs)
        if time.monotonic() >= self.deadline:
            raise TimeoutError("Budget-interrupted answer is not a scored model error")
        return result


def load_rows(root, schedule, config, *, repair=False, allow_partial=False):
    """Verify durable rows before repairing an interrupted JSONL tail."""
    root = Path(root)
    rows, recovery = legacy._read_responses(root / "responses.jsonl")
    if len(rows) > len(schedule):
        raise ValueError("Too many responses")
    for index, row in enumerate(rows):
        expected = schedule[index]
        if any(row.get(k) != expected[k] for k in SCHEDULE_KEYS):
            raise ValueError("Responses must be an exact prefix of the frozen schedule")
        if (row.get("config_hash") != config["config_hash"] or row.get("prompt") != expected["prompt"]
                or row.get("gold") != expected["gold"]):
            raise ValueError("Saved configuration, prompt, or gold changed")
        payload = {k: v for k, v in row.items() if k != "row_hash"}
        if row.get("row_hash") != digest(payload):
            raise ValueError("Saved response integrity hash changed")
        parsed = legacy.parse_with_policy(row["response"], truncated=row["truncated"],
                                          policy=legacy.readout_policy(config))
        correct, error = legacy._score(parsed, expected["gold"])
        if (row["correct"], row["error_type"], row["answer"]) != (correct, error, parsed["answer"]):
            raise ValueError("Saved scores fail parser replay")
        if row.get("readouts") != legacy.dual_readouts(row["response"], row["truncated"], expected["gold"]):
            raise ValueError("Saved strict/normalized scores changed")
        for value in [row["elapsed_s"], *row["feature_costs"].values()]:
            if not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
                raise ValueError("Invalid saved timing")
        capture = expected["role"] != "measurement"
        if capture:
            relative = legacy._feature_path(expected["record_id"])
            if row.get("feature_path") != relative or file_digest(root / relative) != row.get("feature_sha256"):
                raise ValueError("Saved feature file changed")
            with np.load(root / relative, allow_pickle=False) as arrays:
                keys = {f"{kind}_{layer}" for kind in ("prompt", "answer") for layer in config["model"]["layers"]}
                if set(arrays.files) != keys or any(arrays[k].ndim != 1 or
                        not np.isfinite(arrays[k]).all() for k in keys):
                    raise ValueError("Malformed saved feature arrays")
        elif row.get("feature_path") is not None:
            raise ValueError("Label measurements must not supply learner feature files")
    if recovery:
        if not repair and not allow_partial:
            raise ValueError("Interrupted log tail; use the authorized collector to recover it")
        if not repair:
            return rows
        kind, offset = recovery
        with (root / "responses.jsonl").open("r+b") as f:
            if kind == "truncate":
                f.truncate(offset)
            else:
                f.seek(0, os.SEEK_END)
                f.write(b"\n")
            f.flush()
            os.fsync(f.fileno())
    return rows


def collect(config, schedule, root, stage, engine, *, deadline=math.inf, max_records=None,
            synthetic=False, verify_measurements=True):
    """Injected engines are for offline tests. Production invocation is budget-wrapped."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if max_records is not None and (type(max_records) is not int or max_records < 0):
        raise ValueError("max_records must be a nonnegative integer")
    requested = stage_rows(schedule, stage)
    rows = load_rows(root, schedule, config, repair=True)
    if any(r.get("technical_check", {}).get("status") == "failed" for r in rows):
        raise ValueError("A saved independent measurement check failed; do not collect more answers")
    if any(r.get("synthetic") != synthetic for r in rows):
        raise ValueError("Cannot mix synthetic checks and real answers")
    added = 0
    engine.deadline = deadline
    for record in requested[len(rows):]:
        if max_records is not None and added >= max_records:
            break
        if time.monotonic() + 180 >= deadline:
            break
        capture = record["role"] != "measurement"
        result = engine.infer(record, capture_features=capture)
        arrays = result.pop("features")
        parsed = legacy.parse_with_policy(result["response"], truncated=result["truncated"],
                                          policy=legacy.readout_policy(config))
        correct, error = legacy._score(parsed, record["gold"])
        row = {k: record[k] for k in SCHEDULE_KEYS}
        row.update(result, prompt=record["prompt"], gold=record["gold"],
                   answer=parsed["answer"], correct=correct, error_type=error,
                   config_hash=config["config_hash"], answer_readout=legacy.readout_policy(config),
                   readouts=legacy.dual_readouts(result["response"], result["truncated"], record["gold"]),
                   synthetic=synthetic, feature_path=None,
                   representation_kind=("answer_label" if parsed["answer"] else "last_token_fallback")
                       if capture else None)
        if capture:
            expected = {f"{kind}_{layer}" for kind in ("prompt", "answer") for layer in config["model"]["layers"]}
            if set(arrays) != expected or any(a.ndim != 1 or not np.isfinite(a).all()
                    or (hasattr(engine, "hidden_size") and a.shape != (engine.hidden_size,))
                    for a in arrays.values()):
                raise ValueError("Backend returned malformed features")
            row["feature_path"] = legacy._feature_path(record["record_id"])
            if verify_measurements:
                start = time.perf_counter()
                row["technical_check"] = verify_direct(engine, row, arrays)
                row["direct_check_s"] = time.perf_counter() - start
            else:
                if not synthetic:
                    raise ValueError("Real feature responses require independent checks")
                row["technical_check"] = {"status": "synthetic_fixture_only"}
            legacy._atomic_features(root / row["feature_path"], arrays)
            row["feature_sha256"] = file_digest(root / row["feature_path"])
        row["row_hash"] = digest(row)
        with (root / "responses.jsonl").open("ab") as stream:
            stream.write(legacy._json_bytes(row) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        rows.append(row)
        added += 1
        if row.get("technical_check", {}).get("status") == "failed":
            raise ValueError("Independent feature/logit check failed; raw answer preserved")
    return {"saved_records": len(rows), "new_records": added,
            "stage_complete": len(rows) >= len(requested), "stage": stage}


def preflight_checks(rows, root):
    by_id = {r["record_id"]: r for r in rows}
    features = [r for r in rows if r["role"] == "feature"]
    repeats = [r for r in rows if r["role"] == "repeat_check"]
    checks = []
    for row in repeats:
        source = by_id[row["repeat_of"]]
        same = all(row[k] == source[k] for k in
                   ("response", "generated_token_ids", "truncated", "answer", "token_alignment"))
        same &= set(row["observables"]) == set(source["observables"])
        for key, value in row["observables"].items():
            other = source["observables"].get(key)
            same &= bool(np.isclose(value, other, atol=1e-3, rtol=1e-3)) \
                if isinstance(value, (int, float)) and isinstance(other, (int, float)) else value == other
        with np.load(Path(root)/row["feature_path"]) as a, np.load(Path(root)/source["feature_path"]) as b:
            same &= all(np.allclose(a[k], b[k], atol=1e-3, rtol=1e-3) for k in a.files)
        checks.append(bool(same))
    labels = {r["answer"] for r in features if r.get("technical_check", {}).get("status") == "passed"}
    synthetic = any(r.get("synthetic") for r in rows)
    return {"passed": bool(features) and len(repeats) == 8 and all(checks)
                       and labels == {"YES", "NO"} and not synthetic
                       and not any(r.get("technical_check", {}).get("status") == "failed" for r in rows),
            "repeat_checks": len(checks), "repeat_matches": sum(checks),
            "independently_verified_labels": sorted(labels), "synthetic": synthetic,
            "scope": "Same-seed engineering checks, not stochastic prediction stability or human review."}


class BudgetSession:
    """Durable reservation charges a lost session conservatively; no silent resets."""
    def __init__(self, ledger, category, requested_s):
        self.path, self.category, self.requested_s = Path(ledger), category, float(requested_s)
        self.lock = None

    @staticmethod
    def initialize(path):
        path = Path(path)
        if not path.exists():
            legacy._atomic_json(path, {"schema_version": 1, "project_cap_s": 144000,
                "caps_s": {"pilot": 21600, "main": 79200, "stability": 3600,
                           "analysis": 10800, "contingency": 28800}, "sessions": []})

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = self.path.with_suffix(".lock").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.state = read_json(self.path)
            if not math.isfinite(self.requested_s) or self.requested_s <= 0:
                raise ValueError("Session request must be finite and positive")
            if any(s["status"] == "active" for s in self.state["sessions"]):
                raise ValueError("Unclosed session: reservation remains charged; reconcile before resuming")
            if self.state["project_cap_s"] != 144000 or self.state["caps_s"]["pilot"] != 21600:
                raise ValueError("Budget ceilings changed")
            used = sum(s["charged_s"] for s in self.state["sessions"])
            phase_used = sum(s["charged_s"] for s in self.state["sessions"] if s["category"] == self.category)
            self.allowance = min(self.requested_s, self.state["project_cap_s"] - used,
                                 self.state["caps_s"][self.category] - phase_used)
            if not math.isfinite(self.allowance) or self.allowance <= 0:
                raise ValueError("No positive runtime allowance remains")
            self.entry = {"category": self.category, "reserved_s": self.allowance,
                          "charged_s": self.allowance, "status": "active", "pid": os.getpid(),
                          "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            self.state["sessions"].append(self.entry)
            legacy._atomic_json(self.path, self.state)
            self.start = time.monotonic()
            return self
        except BaseException:
            self.lock.close()
            raise

    def __exit__(self, kind, value, traceback):
        self.entry.update(charged_s=time.monotonic() - self.start,
                          status="failed" if kind else "finished")
        legacy._atomic_json(self.path, self.state)
        self.lock.close()

