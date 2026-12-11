"""Frozen main-study inputs and diagnostic-only measurement reliability.

No model loading, outcome-driven selection, or historical artifact mutation.
The old pilot gate remains in stochastic_design for historical reproducibility.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import random

from .generate import FAMILIES, validate_manifest
from .io import digest
from .stochastic_design import MODEL_REVISION, measurement_summary, seed_for

VERSION = "signed-main-balanced-v1"
AMENDMENT = "diagnostic-noise-reference-2026-11-22"
SPLIT_COUNTS = {"train": 60, "validation": 24, "test": 36}
STRATA = [(mode, gold) for mode in ("chain", "general_boolean") for gold in ("YES", "NO")]


def validate_config(config):
    c = deepcopy(config)
    c.pop("config_hash", None)
    model = {"name": "Qwen/Qwen2.5-3B-Instruct", "revision": MODEL_REVISION,
             "dtype": "float16", "device": "mps", "batch_size": 1,
             "do_sample": True, "temperature": .7, "top_p": 1., "top_k": 0,
             "repetition_penalty": 1., "num_beams": 1, "max_new_tokens": 1024,
             "layers": [9, 18, 27, 36]}
    if (c.get("schema_version"), c.get("workflow"), c.get("amendment")) != (3, VERSION, AMENDMENT):
        raise ValueError("Explicit main-study amendment required")
    if c.get("model") != model:
        raise ValueError("The approved model and response settings must remain unchanged")
    d = c["dataset"]
    if (d.get("phase"), d.get("candidates"), d.get("max_atoms"), d.get("variants_per_family"),
        d.get("split_ratios"), d.get("response_format"), d.get("source_correct_filter")) != (
            "main", 120, 8, 4, [.5, .2, .3], "explanation", False):
        raise ValueError("Require 120 independent main structures, 60/24/36, without outcome filtering")
    m = c["measurement"]
    if {k: v for k, v in m.items() if k != "seed"} != {
        "design": "balanced-four-v1", "blocks": ["A", "B"],
        "original_answers_per_block": 4, "answers_per_variant_per_block": 1,
        "feature_responses_per_question": 1, "noise_ratio_reference": .5,
        "noise_ratio_role": "diagnostic_only"}:
        raise ValueError("The 0.5 reference is diagnostic only; fixed balanced measurements required")
    if c["inference"] != {"answer_readout": "normalized_answer_v1", "deterministic_algorithms": False}:
        raise ValueError("Response reading or numerical policy changed")
    if c["learning"] != {"alphas": [.1, 1, 10, 100, 1000], "folds": 3,
                         "tree_depths": [1, 2, 3, 4], "text_max_features": [128, 512, 2048, 4096]}:
        raise ValueError("The prespecified predictor grids changed")
    e = c["evaluation"]
    if {k: v for k, v in e.items() if k in ("primary", "bootstrap_repetitions", "h2_role",
            "stability_groups", "extra_feature_answers_per_stability_group")} != {
        "primary": "paired_absolute_mse_improvement", "bootstrap_repetitions": 10000,
        "h2_role": "exploratory", "stability_groups": 20, "extra_feature_answers_per_stability_group": 2}:
        raise ValueError("H1, H2, or the stability allocation changed")
    if c["budget"] != {"planning_target_s": 216000, "hard_cap_s": 234000,
                       "analysis_reserve_s": 14400, "stability_reserve_s": 3600,
                       "default_session_s": 3600, "watchdog_margin_s": 30,
                       "new_answer_margin_s": 180, "collection_headroom": 1.25}:
        raise ValueError("The approved 60/65-hour policy and analysis reserves changed")
    for value in (d["seed"], m["seed"], e["bootstrap_seed"], e["stability_selection_seed"]):
        if type(value) is not int or value < 0:
            raise ValueError("Nonnegative integer seeds required")
    c["config_hash"] = digest(c)
    return c


def ordered_sources(pool):
    """Interleave input strata within fixed splits; never inspect model answers."""
    groups = defaultdict(list)
    for row in pool:
        if row["family"] == "original":
            groups[(row["split"], row["generation_mode"], row["gold"])].append(row)
    for bucket in groups.values():
        bucket.sort(key=lambda r: r["structure_id"])
    output = []
    for split in SPLIT_COUNTS:
        buckets = [groups[(split, *key)] for key in STRATA]
        for i in range(max(map(len, buckets), default=0)):
            output.extend(bucket[i] for bucket in buckets if i < len(bucket))
    return output


def validate_pool(pool, excluded):
    result = validate_manifest(pool)
    sources = ordered_sources(pool)
    if result["sources"] != 120 or result["split_counts"] != SPLIT_COUNTS:
        raise ValueError("The main panel must contain 120 unique structures split 60/24/36")
    if set(excluded) & {r["structure_id"] for r in sources}:
        raise ValueError("Historical pilot structures leaked into main")
    if any(r.get("response_format", "explanation") != "explanation" for r in pool):
        raise ValueError("Original explanation prompt required")
    return result


def build_schedules(pool, config, excluded):
    c = validate_config(config)
    validate_pool(pool, excluded)
    sources = ordered_sources(pool)
    by_source = defaultdict(list)
    for row in pool:
        by_source[row["source_id"]].append(row)
    seen_seeds = set()

    def emit(base, role, block, draw):
        identity = [VERSION, base["source_id"], role, block, base["record_id"], draw]
        counter = 0
        sample_seed = seed_for(c["measurement"]["seed"], *identity, counter)
        while sample_seed % 2**32 in seen_seeds:
            counter += 1
            sample_seed = seed_for(c["measurement"]["seed"], *identity, counter)
        seen_seeds.add(sample_seed % 2**32)
        row = deepcopy(base)
        row.update(record_id="main_" + digest(identity)[:32], pool_record_id=base["record_id"],
                   role=role, block=block, draw=draw, repeat=0, repeat_of=None,
                   level=4 if role == "measurement" else 0, sample_seed=sample_seed)
        return row

    # First four original feature responses span all four training input strata.
    # They are retained as ordinary study data after the fresh-process check.
    features = [emit(s, "feature", "feature", 0) for s in sources]
    main = features[:4]
    for i, source in enumerate(sources):
        if i >= 4:
            main.append(features[i])
        variants = sorted((r for r in by_source[source["source_id"]] if r["family"] != "original"),
                          key=lambda r: r["panel_order"])
        for block in ("A", "B"):
            for j in range(4):
                main.append(emit(source, "measurement", block, j))
                for base in variants[j*3:(j+1)*3]:
                    main.append(emit(base, "measurement", block, j))
    test = [s for s in sources if s["split"] == "test"]
    chosen = []
    for mode, gold in STRATA:
        bucket = [s for s in test if (s["generation_mode"], s["gold"]) == (mode, gold)]
        random.Random(seed_for(c["evaluation"]["stability_selection_seed"], mode, gold)).shuffle(bucket)
        if len(bucket) < 5:
            raise ValueError("Insufficient held-out stability stratum")
        chosen.extend(bucket[:5])
    stability = [emit(s, "stability", "stability", j) for j in (1, 2) for s in chosen]
    if len(main) != 3960 or len(stability) != 40:
        raise ValueError("Authorized response counts changed")
    if len({r["record_id"] for r in main + stability}) != 4000:
        raise ValueError("Response identity collision")
    return main, stability


def measurement_diagnostics(schedule, responses):
    """Completeness remains mandatory; numerical reliability never admits a run."""
    old = measurement_summary(schedule, responses, 4)

    def diagnostic(gate):
        return {k: v for k, v in gate.items() if k not in ("passed", "threshold", "scope", "reason")} | {
            "reference": .5, "at_or_below_reference": gate["passed"], "role": "diagnostic_only",
            "reason": gate["reason"], "blocks_H1": False,
            "scope": "Estimated measurement quality; not power, H1 evidence, or execution authorization."}

    result = {k: v for k, v in old.items() if k not in ("H1_measurement_gate", "family_measurement")}
    result["H1_measurement_diagnostic"] = diagnostic(old["H1_measurement_gate"])
    result["family_measurement_diagnostics"] = {f: diagnostic(g) for f, g in old["family_measurement"].items()}
    result["amendment"] = AMENDMENT
    result["main_authorized"] = False
    return result


def learner_features(pool, responses):
    """Attach input difficulty from the manifest; measurement answers stay out."""
    source = {r["source_id"]: r for r in pool if r["family"] == "original"}
    result = []
    for row in responses:
        if row["role"] not in ("feature", "stability"):
            continue
        base = source[row["source_id"]]
        if row["structure_id"] != base["structure_id"] or row["split"] != base["split"]:
            raise ValueError("Feature/manifest identity mismatch")
        enriched = deepcopy(row) | {k: base[k] for k in ("n_atoms", "n_premises", "generation_mode")}
        enriched["observables"] = dict(enriched.get("observables", {})) | {
            k: base[k] for k in ("n_atoms", "n_premises")}
        result.append(enriched)
    return result
