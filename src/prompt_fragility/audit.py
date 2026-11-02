"""Budgeted policy replay. Outcomes are revealed only when a query completes.

Recorded serial runtimes are a conditional offline cost model, not a claim of
production dollar savings. A boundary-crossing query is charged but not credited.
"""
from __future__ import annotations
from collections import deque
import hashlib
import math
from time import perf_counter
import numpy as np

FAMILIES = ("reorder", "rename", "template")


def _tie(seed, sid):
    return hashlib.sha256(f"{seed}:{sid}".encode()).digest()


def measure_ranking_cost(sources, scores=None, *, policy="ranked", seeds=(2026,)):
    """Measure CPU sorting elapsed time once, to freeze outside bootstrap.

    The caller must measure on the inference environment when claiming one
    fixed hardware cost model. For peek2, precharge an initial ordering and a
    second ordering of *all* sources with deterministic dummy scores. This is
    a conservative input-size convention, not an upper bound on runtime; no
    unqueried outcome or confidence is inspected. Replicates reuse this scalar
    and must not remeasure it. The returned value averages the specified seeds.
    """
    if policy not in ("ranked", "random", "breadth_first", "peek2"):
        raise ValueError("Unknown audit policy")
    if not seeds:
        raise ValueError("Ranking timing needs at least one fixed random seed")
    ids = [r["source_id"] for r in sources]
    if len(set(ids)) != len(ids):
        raise ValueError("Ranking timing needs unique source IDs")
    tie_ids = {r["source_id"]: r.get("_audit_tie_id", r["source_id"]) for r in sources}
    scores = scores or {}
    if policy == "ranked" and (set(ids) - set(scores) or
                              any(not math.isfinite(float(scores[sid])) for sid in ids)):
        raise ValueError("Every source needs a finite original-only score")
    elapsed = []
    for seed in seeds:
        seed = int(seed)
        # Heterogeneous dummy scores avoid making the second timed input
        # already sorted. Their construction is not part of policy cost.
        dummy = {sid: int.from_bytes(_tie(seed + 1, tie_ids[sid])[:8], "big") / 2**64
                 for sid in ids} if policy == "peek2" else {}
        start = perf_counter()
        if policy == "ranked":
            order = sorted(ids, key=lambda sid: (-float(scores[sid]), _tie(seed, tie_ids[sid])))
        else:
            order = sorted(ids, key=lambda sid: _tie(seed, tie_ids[sid]))
        if policy == "peek2":
            sorted(order, key=lambda sid: (-dummy[sid], _tie(seed, tie_ids[sid])))
        elapsed.append(perf_counter() - start)
    return sum(elapsed) / len(elapsed)


def common_call_cost(row):
    """Measured generation, common overhead, and confidence extraction cost.

    Prompt/answer hidden-state replays are policy-specific and charged by
    ``_cost``. Confidence and wrapper overhead occur for every inference call;
    they therefore belong in both the reference panel and queried-call costs.
    """
    elapsed = float(row["elapsed_s"])
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("Call runtime must be positive and finite")
    extras = row.get("feature_costs", {})
    total = elapsed
    for key in ("overhead_s", "confidence_s"):
        value = float(extras.get(key, 0.0))
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid common call cost: {key}")
        total += value
    return total


def _cost(source, feature_kind):
    c = source.get("feature_costs", {})
    keys = {"none": (), "prompt": ("prompt_s",), "answer": ("answer_s",), "both": ("prompt_s", "answer_s")}
    if feature_kind not in keys:
        raise ValueError(f"Unknown feature kind {feature_kind}")
    result = 0.0
    for key in keys[feature_kind]:
        if key not in c:
            raise ValueError(f"Missing measured {key} for {source['source_id']}")
        v = float(c[key])
        if not math.isfinite(v) or v < 0:
            raise ValueError("Invalid feature cost")
        result += v
    return result


def panel_index(sources, panels, families=FAMILIES):
    if not families or len(set(families)) != len(families) or set(families) - set(FAMILIES):
        raise ValueError("Audit families must be a nonempty distinct subset of the fixed families")
    ids = [r["source_id"] for r in sources]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate source IDs; bootstrap copies need distinct occurrence IDs")
    if any(r["correct"] is not True for r in sources):
        raise ValueError("Audit population must be source-correct")
    groups = {sid: [] for sid in ids}
    seen = set()
    for row in panels:
        sid = row["source_id"]
        if sid not in groups or row["family"] not in families:
            continue
        position = row["panel_order"]
        if type(position) is not int or not 0 <= position < 12 or FAMILIES[position % 3] != row["family"]:
            raise ValueError("Panel order must match the fixed interleaved family schedule")
        key = (sid, row["panel_order"])
        if key in seen:
            raise ValueError("Duplicate panel item")
        seen.add(key)
        if not isinstance(row["correct"], bool):
            raise ValueError("Panel correctness must be a boolean")
        common_call_cost(row)
        groups[sid].append(row)
    for sid, rows in groups.items():
        counts = {family: sum(r["family"] == family for r in rows) for family in families}
        if any(v != 4 for v in counts.values()):
            raise ValueError(f"Incomplete fixed panel for {sid}: {counts}")
        rows.sort(key=lambda r: r["panel_order"])
    return groups


def replay(sources, panels, scores=None, *, policy="ranked", feature_kind="none", prediction_s=0.0,
           ranking_s=0.0,
           budget_fraction=.2, families=FAMILIES, seed=2026, trace=False):
    if not 0 <= budget_fraction <= 1:
        raise ValueError("Budget fraction must lie in [0,1]")
    if policy not in ("ranked", "random", "breadth_first", "peek2"):
        raise ValueError("Unknown audit policy")
    groups = panel_index(sources, panels, families)
    ids = list(groups)
    full_cost = sum(common_call_cost(r) for rows in groups.values() for r in rows)
    budget = budget_fraction * full_cost
    prediction_s = float(prediction_s)
    if not math.isfinite(prediction_s) or prediction_s < 0:
        raise ValueError("Prediction cost must be nonnegative and finite")
    ranking_s = float(ranking_s)
    if not math.isfinite(ranking_s) or ranking_s < 0:
        raise ValueError("Ranking cost must be nonnegative and finite")
    overhead = prediction_s + ranking_s + sum(_cost(s, feature_kind) for s in sources)
    spent, completed_calls, attempted_calls = overhead, 0, 0
    discovered, events = set(), []
    discovery_errors = {}
    positions = {sid: 0 for sid in ids}
    stopped = overhead > budget
    scores = scores or {}
    # Bootstrap occurrence IDs distinguish discoveries, while this identity
    # preserves the fixed policy's original tie/random ordering.
    tie_ids = {r["source_id"]: r.get("_audit_tie_id", r["source_id"]) for r in sources}
    if policy == "ranked":
        if set(ids) - set(scores) or any(not math.isfinite(float(scores[sid])) for sid in ids):
            raise ValueError("Every source needs a finite original-only score")
        order = sorted(ids, key=lambda sid: (-float(scores[sid]), _tie(seed, tie_ids[sid])))
    else:
        order = sorted(ids, key=lambda sid: _tie(seed, tie_ids[sid]))

    def query(sid):
        nonlocal spent, completed_calls, attempted_calls, stopped
        if stopped or sid in discovered or positions[sid] == len(groups[sid]):
            return
        row = groups[sid][positions[sid]]
        attempted_calls += 1
        spent += common_call_cost(row)
        completed = spent <= budget + 1e-12
        if completed:
            positions[sid] += 1
            completed_calls += 1
            if not row["correct"]:
                discovered.add(sid)
                discovery_errors[sid] = row.get("error_type") or "unspecified_failure"
        else:
            stopped = True
        if trace:
            events.append({"source_id": sid, "record_id": row["record_id"], "end_s": spent,
                           "completed_within_budget": completed,
                           "failure": not row["correct"] if completed else None})

    if policy == "breadth_first":
        queue = deque(order)
        while queue and not stopped:
            sid = queue.popleft()
            query(sid)
            if sid not in discovered and positions[sid] < len(groups[sid]):
                queue.append(sid)
    else:
        if policy == "peek2":
            if tuple(families) != FAMILIES:
                raise ValueError("Peeking is an H1 cost comparator only")
            for sid in order:
                for _ in range(2):
                    query(sid)
                    if stopped or sid in discovered:
                        break
                if stopped:
                    break
            # Only completed, paid peeks inform ranking. Source labels are public
            # eligibility; future panel outcomes are never used here.
            peek_scores = {}
            for sid in order:
                if sid in discovered or positions[sid] < 2:
                    continue
                p = []
                for row in groups[sid][:2]:
                    obs = row.get("observables", {})
                    if "yes_probability" not in obs:
                        raise ValueError("peek2 needs measured YES probability for completed peeks")
                    probability = float(obs["yes_probability"])
                    if not math.isfinite(probability) or not 0 <= probability <= 1:
                        raise ValueError("Completed peek YES probabilities must lie in [0,1]")
                    p.append(probability)
                mean_p = sum(p) / 2
                peek_scores[sid] = 1 - max(mean_p, 1 - mean_p)
            order = sorted(peek_scores, key=lambda sid: (-peek_scores[sid], _tie(seed, tie_ids[sid])))
        for sid in order:
            while not stopped and sid not in discovered and positions[sid] < len(groups[sid]):
                query(sid)
            if stopped:
                break
    source_scan_s = sum(common_call_cost(r) for r in sources)
    return {"policy": policy, "discoveries": len(discovered), "eligible": len(sources),
            "discovery_rate": len(discovered) / len(sources) if sources else 0.0,
            "budget_fraction": budget_fraction, "budget_s": budget, "exhaustive_panel_s": full_cost,
            "source_scan_s": source_scan_s, "feature_and_ranking_s": overhead,
            "completed_calls": completed_calls, "attempted_calls": attempted_calls,
            "actual_attempted_s": spent, "boundary_overrun_s": max(0.0, spent - budget),
            "discoveries_ids": sorted(discovered), "discovery_error_types": discovery_errors,
            "events": events if trace else None,
            "cost_scope": "offline warm serial runtime; conditioned on recorded timings"}


def evaluate_spec(sources, panels, spec, *, fraction=.2, families=FAMILIES, seeds=(2026,), trace=False):
    if not seeds:
        raise ValueError("Audit evaluation needs at least one fixed random seed")
    kind = spec["policy"]
    chosen_seeds = seeds if kind in ("random", "breadth_first", "peek2") else seeds[:1]
    results = [replay(sources, panels, spec.get("scores"), policy=kind,
                      feature_kind=spec.get("feature_kind", "none"), prediction_s=spec.get("prediction_s", 0),
                      ranking_s=spec.get("ranking_s", 0),
                      budget_fraction=fraction, families=families, seed=int(seed), trace=trace)
               for seed in chosen_seeds]
    return {"mean_discoveries": float(np.mean([r["discoveries"] for r in results])),
            "mean_discovery_rate": float(np.mean([r["discovery_rate"] for r in results])),
            "seeds": list(chosen_seeds), "runs": results}


def resample(sources, panels, specs, indices):
    indexed = {s["source_id"]: [] for s in sources}
    for r in panels:
        if r["source_id"] in indexed:
            indexed[r["source_id"]].append(r)
    new_sources, new_panels = [], []
    new_specs = [{**spec, "scores": {}} for spec in specs]
    for occurrence, i in enumerate(indices):
        source = sources[int(i)]
        old = source["source_id"]
        sid = f"{old}:bootstrap:{occurrence}"
        new_sources.append({**source, "source_id": sid, "structure_id": sid,
                            "_audit_tie_id": source.get("_audit_tie_id", old)})
        for row in indexed[old]:
            new_panels.append({**row, "source_id": sid, "structure_id": sid,
                               "record_id": f"{row['record_id']}:bootstrap:{occurrence}"})
        for src, dst in zip(specs, new_specs):
            if old in src.get("scores", {}):
                dst["scores"][sid] = src["scores"][old]
    return new_sources, new_panels, new_specs


def paired_bootstrap(sources, panels, baseline, augmented, *, repetitions=10000, seed=12345,
                     fraction=.2, families=FAMILIES, random_seeds=(2026,)):
    if not sources or repetitions < 1:
        raise ValueError("Bootstrap needs nonempty groups and positive repetitions")
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(repetitions):
        indices = rng.integers(0, len(sources), len(sources))
        ss, pp, (b, h) = resample(sources, panels, (baseline, augmented), indices)
        hb = evaluate_spec(ss, pp, h, fraction=fraction, families=families, seeds=random_seeds)
        bb = evaluate_spec(ss, pp, b, fraction=fraction, families=families, seeds=random_seeds)
        differences.append(hb["mean_discovery_rate"] - bb["mean_discovery_rate"])
    lower, upper = np.quantile(differences, [.025, .975])
    return {"repetitions": repetitions, "seed": seed, "ci95": [float(lower), float(upper)],
            "verdict": "positive_increment" if lower > 0 else "negative_increment" if upper < 0 else "inconclusive",
            "scope": "fixed trained models, variant panel and recorded runtimes; group resampling replays policies",
            "mean_bootstrap_difference": float(np.mean(differences))}
