"""Original-proposal measurements. This module never loads a language model."""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import math
import random

import numpy as np

from .generate import FAMILIES, validate_manifest
from .io import digest

VERSION = "signed-degradation-v1"
LEVELS = (2, 4, 8)
MODEL_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
SCHEDULE_KEYS = (
    "record_id", "source_id", "structure_id", "split", "family", "role", "block",
    "draw", "repeat", "level", "sample_seed", "pool_record_id", "repeat_of",
)


def seed_for(seed, *identity):
    return int(digest([seed, *identity])[:15], 16)


def validate_config(config):
    c = deepcopy(config)
    c.pop("config_hash", None)
    if c.get("workflow") != VERSION:
        raise ValueError("This entry point requires the restored signed-degradation workflow")
    m = c["model"]
    if (m.get("name") != "Qwen/Qwen2.5-3B-Instruct" or m.get("revision") != MODEL_REVISION
            or m.get("dtype") != "float16" or m.get("device") != "mps"
            or m.get("batch_size") != 1 or m.get("do_sample") is not True):
        raise ValueError("Expected the pinned FP16 MPS model with stochastic batch-one generation")
    if (m.get("temperature"), m.get("top_p"), m.get("top_k")) != (0.7, 1.0, 0):
        raise ValueError("Sampling policy must be explicitly frozen at temperature .7, top_p 1, top_k 0")
    if m.get("repetition_penalty") != 1.0 or m.get("num_beams") != 1:
        raise ValueError("Repetition penalty and beam count must be explicit")
    if m.get("max_new_tokens") != 1024 or m.get("layers") != [9, 18, 27, 36]:
        raise ValueError("Output ceiling/layer grid changed")
    if c["inference"].get("answer_readout") != "normalized_answer_v1":
        raise ValueError("Standardized answer-reading rules changed")
    if c["dataset"]["phase"] not in ("pilot", "main"):
        raise ValueError("Unexpected data phase")
    if c["dataset"].get("source_correct_filter") is not False:
        raise ValueError("Original correctness must not select the population")
    if c["measurement"].get("levels") != list(LEVELS):
        raise ValueError("Unexpected repetition ladder")
    if c["measurement"].get("noise_ratio_max") != 0.5:
        raise ValueError("Original noise threshold changed")
    if c["budget"].get("project_cap_s") != 144000 or c["budget"].get("pilot_cap_s") != 21600:
        raise ValueError("The forty-hour project and six-hour pilot caps are fixed")
    if c["learning"]["alphas"] != [.1, 1, 10, 100, 1000]:
        raise ValueError("Regularization grid changed")
    c["config_hash"] = digest(c)
    return c


def select_calibration(pool, count=16, seed=20261121):
    """Use only input strata, never stored model answers or rewrite outcomes."""
    validate_manifest(pool)
    if count < 4 or count % 4:
        raise ValueError("Balanced calibration requires a multiple of four structures")
    buckets = defaultdict(list)
    for row in pool:
        if row["family"] == "original":
            buckets[(row["generation_mode"], row["gold"])].append(row)
    keys = [(mode, gold) for mode in ("chain", "general_boolean") for gold in ("YES", "NO")]
    chosen = []
    for key in keys:
        candidates = sorted(buckets[key], key=lambda r: r["source_id"])
        random.Random(seed_for(seed, "selection", *key)).shuffle(candidates)
        if len(candidates) < count // 4:
            raise ValueError(f"Insufficient input stratum: {key}")
        chosen.extend(candidates[:count // 4])
    # Interleave strata so the four fixed repeat-check cases span all strata.
    chosen = [chosen[k * (count // 4) + i] for i in range(count // 4) for k in range(4)]
    sources = [r["source_id"] for r in chosen]
    selected = [deepcopy(row) for sid in sources for row in pool if row["source_id"] == sid]
    for row in selected:
        row["split"] = "pilot"
    validate_manifest(selected)
    return selected


def build_schedule(pool, seed, *, repeat_checks=4, levels=LEVELS):
    validate_manifest(pool)
    sources = [r for r in pool if r["family"] == "original"]
    groups = defaultdict(list)
    for row in pool:
        groups[row["source_id"]].append(row)
    result = []

    def emit(base, role, block, draw, repeat, level, repeat_of=None, sample_seed=None):
        identity = [base["source_id"], role, block, base["family"], draw, repeat]
        row = deepcopy(base)
        row.update(pool_record_id=base["record_id"], role=role, block=block, draw=draw,
                   repeat=repeat, level=level, repeat_of=repeat_of)
        row["record_id"] = "stoch_" + digest(identity)[:32]
        row["sample_seed"] = seed_for(seed, "decode", *identity) if sample_seed is None else sample_seed
        result.append(row)
        return row

    primary = [emit(source, "feature", "feature", 0, 0, 0) for source in sources]
    for repetition in (1, 2):
        for source, feature in zip(sources[:repeat_checks], primary[:repeat_checks]):
            emit(source, "repeat_check", "engineering", 0, repetition, 0,
                 feature["record_id"], feature["sample_seed"])
    previous = 0
    for m in levels:
        if m not in LEVELS or m <= previous:
            raise ValueError("Levels must be an increasing subset of 2, 4, 8")
        for source in sources:
            sid = source["source_id"]
            for block in ("A", "B"):
                for j in range(previous, m):
                    emit(source, "measurement", block, j, 0, m)
                for family in FAMILIES:
                    variants = sorted([r for r in groups[sid] if r["family"] == family],
                                      key=lambda r: r["record_id"])
                    for j in range(previous // 2, m // 2):
                        draw_seed = seed_for(seed, "variant", sid, block, family, j)
                        variant = variants[random.Random(draw_seed).randrange(len(variants))]
                        for repetition in (0, 1):
                            emit(variant, "measurement", block, j, repetition, m)
        previous = m
    independent = [r["sample_seed"] for r in result if r["role"] != "repeat_check"]
    if len(set(independent)) != len(independent):
        raise ValueError("Independent response seed collision")
    if len({r["record_id"] for r in result}) != len(result):
        raise ValueError("Duplicate repeated-answer identity")
    return result


def stage_rows(schedule, stage):
    if stage == "preflight":
        return [r for r in schedule if r["level"] == 0]
    if stage not in ("m2", "m4", "m8"):
        raise ValueError("Stage must be preflight, m2, m4, or m8")
    return [r for r in schedule if r["level"] <= int(stage[1:])]


def estimate_targets(schedule, responses, m):
    """Require ALL scheduled measurements, including source-incorrect cases."""
    if m not in LEVELS:
        raise ValueError("Unsupported measurement level")
    ids = [r["record_id"] for r in responses]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate response")
    saved = {r["record_id"]: r for r in responses}
    by_source = defaultdict(list)
    for row in schedule:
        if row["role"] == "measurement" and row["level"] <= m:
            if row["record_id"] not in saved:
                raise ValueError("Measurement level is incomplete; no partial-group gate")
            answer = saved[row["record_id"]]
            if type(answer.get("correct")) is not bool:
                raise ValueError("A measurement requires a scored boolean outcome")
            if any(answer.get(k) != row[k] for k in SCHEDULE_KEYS):
                raise ValueError("Response/schedule mismatch")
            by_source[row["source_id"]].append(answer)
    output = []
    for sid, values in by_source.items():
        blocks = {}
        for block in ("A", "B"):
            part = [r for r in values if r["block"] == block]
            counts = Counter(r["family"] for r in part)
            if counts != {family: m for family in ("original", *FAMILIES)}:
                raise ValueError("Unbalanced measurement block")
            accuracy = {f: float(np.mean([r["correct"] for r in part if r["family"] == f]))
                        for f in ("original", *FAMILIES)}
            delta = {f: accuracy["original"] - accuracy[f] for f in FAMILIES}
            blocks[block] = {"accuracy": accuracy, "delta": delta,
                             "combined": float(np.mean(list(delta.values())))}
        family_delta = {f: (blocks["A"]["delta"][f] + blocks["B"]["delta"][f]) / 2 for f in FAMILIES}
        output.append({"source_id": sid, "structure_id": values[0]["structure_id"],
                       "split": values[0]["split"], "m": m, "blocks": blocks,
                       "delta": float(np.mean(list(family_delta.values()))),
                       "family_delta": family_delta,
                       "largest_estimated_family_decline": max(family_delta.values()),
                       "mean_absolute_family_change": float(np.mean(np.abs(list(family_delta.values()))))})
    if len({r["structure_id"] for r in output}) != len(output):
        raise ValueError("Restored study requires one question per independent structure")
    return output


def noise_gate(targets, family=None):
    if len(targets) < 2:
        return {"passed": False, "ratio": None, "reason": "fewer_than_two_groups"}
    def value(row, block):
        return row["blocks"][block]["combined"] if family is None else row["blocks"][block]["delta"][family]
    a, b = (np.asarray([value(row, block) for row in targets]) for block in ("A", "B"))
    variance = float(np.var((a + b) / 2, ddof=1))
    noise = float(np.mean((a - b) ** 2) / 4)
    ratio = noise / variance if variance > 0 else None
    return {"passed": ratio is not None and ratio <= .5, "ratio": ratio,
            "estimated_noise_variance": noise, "observed_variance": variance,
            "groups": len(targets), "threshold": .5,
            "reason": "zero_variance" if ratio is None else "estimated_planning_gate",
            "scope": "Not a power guarantee; sampling uncertainty remains."}


def measurement_summary(schedule, responses, m):
    targets = estimate_targets(schedule, responses, m)
    measured = [r for r in responses if r["role"] == "measurement" and r["level"] <= m]
    def counts(values):
        return {"answers": len(values), "correct": sum(r["correct"] for r in values),
                "readable_wrong": sum(r["answer"] is not None and not r["correct"] for r in values),
                "truncated": sum(r["truncated"] for r in values),
                "other_unreadable": sum(r["answer"] is None and not r["truncated"] for r in values)}
    result = {"m": m, "independent_groups": len(targets), "targets": targets,
            "H1_measurement_gate": noise_gate(targets),
            "family_measurement": {f: noise_gate(targets, f) for f in FAMILIES},
            "answer_counts": {f: counts([r for r in measured if r["family"] == f])
                              for f in ("original", *FAMILIES)},
            "main_authorized": False, "predictor_comparison_performed": False}
    def wall(row):
        return row["elapsed_s"] + sum(row.get("feature_costs", {}).values()) + row.get("direct_check_s", 0.)
    original = [wall(r) for r in measured if r["family"] == "original"]
    variant = [wall(r) for r in measured if r["family"] != "original"]
    feature = [wall(r) for r in responses if r["role"] == "feature"]
    if original and variant and feature:
        per_group = 2*m*float(np.mean(original)) + 6*m*float(np.mean(variant)) + float(np.mean(feature))
        result["runtime_planning"] = {
            "mean_original_s": float(np.mean(original)), "mean_rewrite_s": float(np.mean(variant)),
            "mean_feature_response_s": float(np.mean(feature)), "per_group_s": per_group,
            "collection_hours_for_120": 120*per_group/3600,
            "groups_in_22_collection_hours_before_extra_overhead": math.floor(79200/per_group) if per_group else 0,
            "fits_120_before_extra_overhead": per_group > 0 and 120*per_group <= 79200,
            "scope": "Projection, not a runtime guarantee; excludes future loading/session and disk overhead."}
    return result


def paired_mse_interval(targets, baseline, augmented, *, seed=20261121, repetitions=10000):
    """One paired observation per independent structure; no audit-policy replay."""
    y, b, h = (np.asarray(v, dtype=float) for v in (targets, baseline, augmented))
    if (y.ndim != 1 or y.shape != b.shape or y.shape != h.shape or len(y) < 2
            or not all(np.isfinite(v).all() for v in (y, b, h)) or repetitions < 1):
        raise ValueError("Expected matching finite arrays for at least two independent groups")
    differences = (b - y) ** 2 - (h - y) ** 2
    rng = np.random.default_rng(seed)
    draws = np.empty(repetitions)
    for start in range(0, repetitions, 500):
        n = min(500, repetitions - start)
        draws[start:start+n] = differences[rng.integers(len(y), size=(n, len(y)))].mean(axis=1)
    ci = np.quantile(draws, [.025, .975]).tolist()
    return {"baseline_mse": float(np.mean((b-y)**2)), "augmented_mse": float(np.mean((h-y)**2)),
            "paired_mse_improvement": float(differences.mean()), "interval_95": ci,
            "interpretation": "supports_H1" if ci[0] > 0 else
                ("no_supported_improvement" if ci[1] <= 0 else "inconclusive"),
            "groups": len(y), "bootstrap_repetitions": repetitions, "seed": seed}
