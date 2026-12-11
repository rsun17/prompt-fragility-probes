"""Frozen main-analysis functions, extracted without changing their bodies."""
from collections import Counter
from copy import deepcopy
import inspect
import numpy as np
from scipy.stats import spearmanr
from prompt_fragility.learning import _Features
from prompt_fragility.stochastic_design import paired_mse_interval, FAMILIES

def feature_view(rows):
    """Keep original-response inputs; correctness exists only for training probes."""
    keys = ("source_id", "record_id", "structure_id", "split", "role", "family", "feature_path",
            "feature_sha256", "response", "answer", "observables", "n_atoms", "n_premises",
            "generation_mode", "elapsed_s", "feature_costs", "direct_check_s")
    result = []
    for row in rows:
        out = {k: deepcopy(row[k]) for k in keys if k in row}
        if row["split"] == "train":
            out["correct"] = row["correct"]
        result.append(out)
    return result


def attach_cache(bundle):
    # Expose the existing input cache, not a new estimator or fitting operation.
    cache = inspect.getclosurevars(bundle["augmented"]).nonlocals["features"]
    if not isinstance(cache, _Features):
        raise ValueError("Unexpected fitted predictor input cache")
    bundle["input_cache"] = cache
    return bundle


def frozen_predictions(bundle):
    rows = sorted((r for r in bundle["rows"].values() if r["split"] == "test"), key=lambda r: r["source_id"])
    return {"source_ids": [r["source_id"] for r in rows],
            "baseline": bundle["baseline"](rows).tolist(), "augmented": bundle["augmented"](rows).tolist(),
            "baselines": {name: method(rows).tolist() for name, method in bundle["baselines"].items()}}


def add_stability_inputs(bundle, extras, feature_root, layers):
    """Only append independently measured input arrays; never refit a parameter."""
    before = frozen_predictions(bundle)
    revised = []
    for row in feature_view(extras):
        sid = row["source_id"]
        if row["role"] != "stability" or row["split"] != "test" or sid not in bundle["rows"]:
            raise ValueError("Extra inputs must be prespecified held-out stability responses")
        row["base_source_id"] = sid
        row["source_id"] = sid + "::stability::" + row["record_id"]
        revised.append(row)
    if len({r["source_id"] for r in revised}) != len(revised):
        raise ValueError("Duplicate stability input")
    counts = Counter(r["base_source_id"] for r in revised)
    if any(n != 2 for n in counts.values()):
        raise ValueError("Exactly two extra answers per selected group required")
    extra_cache = _Features(revised, feature_root, layers)
    cache = bundle["input_cache"]
    if extra_cache.dimensions != cache.dimensions or set(extra_cache.values) & set(cache.values):
        raise ValueError("Unexpected stability feature dimensions or identity collision")
    cache.values.update(extra_cache.values)
    cache.hashes.update(extra_cache.hashes)
    bundle["stability_rows"] = revised
    if frozen_predictions(bundle) != before:
        raise ValueError("Primary frozen predictions changed while adding independent inputs")
    return bundle


def paired_from_predictions(prediction, targets, families=FAMILIES, seed=2026112205, repetitions=10000):
    by_id = {t["source_id"]: t for t in targets}
    if set(by_id) != set(prediction["source_ids"]) or len(targets) != len(by_id):
        raise ValueError("Whole held-out set required for paired evaluation")
    ordered = [by_id[sid] for sid in prediction["source_ids"]]
    y = np.array([np.mean([t["family_delta"][f] for f in families]) for t in ordered])
    b, a = np.array(prediction["baseline"]), np.array(prediction["augmented"])
    out = paired_mse_interval(y, b, a, seed=seed, repetitions=repetitions)
    out.update(source_ids=prediction["source_ids"], targets=y.tolist(), baseline_predictions=b.tolist(),
               augmented_predictions=a.tolist(), target_families=list(families),
               per_group_improvement=((b-y)**2-(a-y)**2).tolist())
    out["A_B_sensitivity"] = {}
    for block in ("A", "B"):
        measured = np.array([np.mean([t["blocks"][block]["delta"][f] for f in families]) for t in ordered])
        out["A_B_sensitivity"][block] = paired_mse_interval(measured, b, a, seed=seed, repetitions=repetitions)
    out["all_baseline_mse"] = {name: float(np.mean((np.array(values)-y)**2)) for name, values in prediction["baselines"].items()}
    out["rank_correlations"] = {name: float(spearmanr(y, values).statistic) if np.ptp(y) and np.ptp(values) else None
                                for name, values in (("baseline", b), ("augmented", a))}
    return out


def interval_of_differences(vectors, *, seed, repetitions=10000):
    """One shared group resample preserves the dependence between H2 families."""
    values = np.asarray(vectors, dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all(): raise ValueError("Finite paired family/group matrix required")
    per_group = values.mean(axis=0)
    indices = np.random.default_rng(seed).integers(len(per_group), size=(repetitions, len(per_group)))
    draws = per_group[indices].mean(axis=1)
    return {"mean_paired_mse_improvement": float(per_group.mean()), "interval_95": np.quantile(draws,[.025,.975]).tolist(),
            "groups": len(per_group), "families": len(values), "shared_group_resampling": True,
            "role": "exploratory"}


def noise_uncertainty(targets, *, seed, repetitions=10000):
    indices = np.random.default_rng(seed).integers(len(targets), size=(repetitions,len(targets)))
    result = {}
    for family in ("combined", *FAMILIES):
        def value(t, block):
            return t["blocks"][block]["combined"] if family=="combined" else t["blocks"][block]["delta"][family]
        a, b = (np.array([value(t,k) for t in targets]) for k in ("A","B"))
        variance = np.var(((a+b)/2)[indices],axis=1,ddof=1)
        noise = np.mean(((a-b)**2/4)[indices],axis=1)
        finite = variance>0
        ratios = noise[finite]/variance[finite]
        result[family] = {"ratio_interval_95":np.quantile(ratios,[.025,.975]).tolist() if len(ratios) else None,
            "undefined_resamples":int((~finite).sum()), "mean_absolute_A_B_difference":float(np.abs(a-b).mean()),
            "role":"descriptive_diagnostic_only"}
    return result


def answer_counts(rows):
    return {"answers":len(rows), "readable":sum(r["answer"] is not None for r in rows),
            "correct":sum(r["correct"] for r in rows),
            "readable_wrong":sum(r["answer"] is not None and not r["correct"] for r in rows),
            "truncated":sum(r["truncated"] for r in rows),
            "other_unreadable":sum(r["answer"] is None and not r["truncated"] for r in rows)}

