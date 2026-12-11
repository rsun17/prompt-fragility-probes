"""MSE-based residual probing; independent of the legacy audit objective."""
from __future__ import annotations

from copy import deepcopy
import time
import numpy as np
from sklearn.linear_model import Ridge

from .learning import (_Features, _fit, _folds, _preprocess, _specifications, _trace_fold)
from .stochastic_design import FAMILIES, paired_mse_interval


def _label(target, families):
    return float(np.mean([target["family_delta"][f] for f in families]))


def fit_signed(config, features_rows, training_targets, validation_targets, feature_dir, *,
               families=FAMILIES, extra_features=()):
    """No test labels are accepted by this API. Return a frozen model bundle."""
    if not families or set(families) - set(FAMILIES):
        raise ValueError("Unexpected training families")
    rows = deepcopy(features_rows)
    if len({r["source_id"] for r in rows}) != len(rows):
        raise ValueError("Exactly one independent feature response per source is required")
    if len({r["structure_id"] for r in rows}) != len(rows):
        raise ValueError("Structures must be unique and isolated")
    if any(r.get("role") != "feature" or r.get("split") not in ("train", "validation", "test") for r in rows):
        raise ValueError("No pilot, measurement, or repeat-check rows may enter fitting")
    lookup = {r["source_id"]: r for r in rows}
    for values, split in ((training_targets, "train"), (validation_targets, "validation")):
        if {r["source_id"] for r in values} != {r["source_id"] for r in rows if r["split"] == split}:
            raise ValueError("Target/source membership must exactly match its partition")
        if any(r["split"] != split or r["structure_id"] != lookup[r["source_id"]]["structure_id"] for r in values):
            raise ValueError("Target partition or structure mismatch")
    train = [lookup[t["source_id"]] for t in training_targets]
    valid = [lookup[t["source_id"]] for t in validation_targets]
    if len(train) < 3 or len(valid) < 2:
        raise ValueError("Insufficient independent training/validation groups")
    y = np.array([_label(t, families) for t in training_targets])
    vy = np.array([_label(t, families) for t in validation_targets])
    if not np.isfinite(y).all() or not np.isfinite(vy).all():
        raise ValueError("Nonfinite target")
    extra = deepcopy(list(extra_features))
    for row in extra:
        sid = row["source_id"]
        if (sid not in lookup or lookup[sid]["split"] != "test" or row["split"] != "test"
                or row["structure_id"] != lookup[sid]["structure_id"] or row["role"] != "stability"):
            raise ValueError("Stability features must belong to preselected held-out structures")
        row["base_source_id"] = sid
        row["source_id"] = sid + "::stability::" + row["record_id"]
    if len({r["source_id"] for r in extra}) != len(extra):
        raise ValueError("Duplicate stability feature response")
    features = _Features(rows + extra, feature_dir, config["model"]["layers"])
    options = config["learning"]
    folds = options.get("folds", 3)
    grids = _specifications(features.layers, options["alphas"], options)
    # Ranking-only raw heuristics are not calibrated Delta predictors.
    grids.pop("margin")
    grids.pop("entropy")
    evidence, fitted, candidates = [], {}, {}
    start = time.perf_counter()
    best_baseline = None
    for role, grid in grids.items():
        scores = []
        best = None
        for spec in grid:
            local = []
            model = _fit(spec, train, y, train, features, folds, local, role)
            loss = float(np.mean((model(valid) - vy)**2))
            scores.append({"spec": spec, "validation_mse": loss})
            if best is None or loss < best[0]:
                best = (loss, spec, model, local)
        loss, spec, model, local = best
        evidence.extend(local)
        fitted[role] = model
        candidates[role] = scores
        if best_baseline is None or loss < best_baseline[0]:
            best_baseline = (loss, role, spec, model)
    _, role, spec, baseline = best_baseline
    oof = np.empty(len(train))
    for index, (ti, hi) in enumerate(_folds(train, folds)):
        part, held = [train[i] for i in ti], [train[i] for i in hi]
        _trace_fold(evidence, f"signed_residual_outer_{index}", part, held)
        fold_model = _fit(spec, part, y[ti], part, features, folds, evidence,
                          f"signed_residual_outer_{index}")
        oof[hi] = fold_model(held)
    residual = y - oof
    best = None
    corrections = []
    for layer in features.layers:
        for alpha in options["alphas"]:
            prep = _preprocess()
            x = prep.fit_transform(features.hidden(train, "answer", layer))
            correction = Ridge(alpha=alpha, solver="lsqr", tol=1e-6).fit(x, residual)
            def predict(new, model=correction, transform=prep, chosen_layer=layer):
                return baseline(new) + model.predict(transform.transform(features.hidden(new, "answer", chosen_layer)))
            loss = float(np.mean((predict(valid) - vy)**2))
            correction_spec = {"layer": layer, "alpha": alpha}
            corrections.append({"spec": correction_spec, "validation_mse": loss})
            if best is None or loss < best[0]:
                best = (loss, correction_spec, predict)
    selection = {"target": "signed_mean_degradation", "criterion": "validation_mse",
                 "train_families": list(families), "selected_baseline": role, "baseline_spec": spec,
                 "correction_spec": best[1], "baseline_candidates": candidates,
                 "correction_candidates": corrections, "test_outcomes_used": False,
                 "score_clipping": "none", "crossfit_evidence": evidence,
                 "elapsed_s": time.perf_counter() - start}
    return {"selection": selection, "baseline": baseline, "augmented": best[2],
            "baselines": fitted, "rows": lookup, "stability_rows": extra}


def evaluate_signed(bundle, test_targets, *, families=FAMILIES, repetitions=10000, seed=20261121):
    rows = bundle["rows"]
    if (len({t["source_id"] for t in test_targets}) != len(test_targets)
            or {t["source_id"] for t in test_targets} != {sid for sid, r in rows.items() if r["split"] == "test"}):
        raise ValueError("Evaluate the whole held-out set exactly once per source")
    if any(t["split"] != "test" or t["structure_id"] != rows[t["source_id"]]["structure_id"] for t in test_targets):
        raise ValueError("Evaluation requires the held-out structures")
    test = [rows[t["source_id"]] for t in test_targets]
    y = [_label(t, families) for t in test_targets]
    baseline = bundle["baseline"](test)
    augmented = bundle["augmented"](test)
    result = paired_mse_interval(y, baseline, augmented, repetitions=repetitions, seed=seed)
    result.update(target_families=list(families), selection=bundle["selection"],
                  baseline_predictions=baseline.tolist(), augmented_predictions=augmented.tolist(),
                  source_ids=[r["source_id"] for r in test])
    result["block_sensitivity"] = {}
    for block in ("A", "B"):
        by = [np.mean([t["blocks"][block]["delta"][f] for f in families]) for t in test_targets]
        result["block_sensitivity"][block] = float(np.mean((baseline-by)**2 - (augmented-by)**2))
    return result


def fit_h2(config, features_rows, train_targets, validation_targets, feature_dir):
    """Each held-out-family model is fitted anew, with no excluded-family label access."""
    result = {}
    for excluded in FAMILIES:
        seen = tuple(f for f in FAMILIES if f != excluded)
        # Supply physically redacted targets, rather than relying on convention.
        def redact(values):
            return [{"source_id": t["source_id"], "structure_id": t["structure_id"],
                     "split": t["split"], "family_delta": {f: t["family_delta"][f] for f in seen}}
                    for t in values]
        result[excluded] = fit_signed(config, features_rows, redact(train_targets),
                                      redact(validation_targets), feature_dir, families=seen)
    return result


def stability_diagnostic(bundle, test_targets):
    """Fixed fitted scorers; extra answers never replace the primary response."""
    from collections import defaultdict
    from scipy.stats import spearmanr
    grouped = defaultdict(list)
    for row in bundle["stability_rows"]:
        grouped[row["base_source_id"]].append(row)
    if not grouped or any(len(rows) != 2 for rows in grouped.values()):
        raise ValueError("Every prespecified stability group requires exactly two extra responses")
    targets = {t["source_id"]: t for t in test_targets}
    sources = sorted(grouped)
    rounds = [[bundle["rows"][sid] for sid in sources]]
    for k in range(2):
        rounds.append([sorted(grouped[sid], key=lambda r: r["record_id"])[k] for sid in sources])
    y = np.array([_label(targets[sid], FAMILIES) for sid in sources])
    scores = {name: np.stack([bundle[name](r) for r in rounds]) for name in ("baseline", "augmented")}
    correlations = {}
    for name, values in scores.items():
        correlations[name] = [float(spearmanr(values[0], values[k]).statistic)
                              if len(y) > 1 and np.ptp(values[0]) and np.ptp(values[k]) else None
                              for k in (1, 2)]
    return {"groups": len(sources), "source_ids": sources, "responses_per_group": 3,
            "same_readable_label_groups": sum(
                rounds[0][i].get("answer") is not None
                and len({r[i].get("answer") for r in rounds}) == 1 for i in range(len(sources))),
            "prediction_ranges": {name: np.ptp(values, axis=0).tolist() for name, values in scores.items()},
            "rank_correlations_against_primary": correlations,
            "paired_mse_gain_by_response": [float(np.mean((scores["baseline"][k]-y)**2 -
                                                                  (scores["augmented"][k]-y)**2)) for k in range(3)],
            "three_response_average_mse_gain": float(np.mean((scores["baseline"].mean(axis=0)-y)**2 -
                                                              (scores["augmented"].mean(axis=0)-y)**2)),
            "extra_response_measured_s": sum(
                r.get("elapsed_s", 0.) + sum(r.get("feature_costs", {}).values()) + r.get("direct_check_s", 0.)
                for values in grouped.values() for r in values),
            "scope": "Descriptive diagnostic; not an admission gate or replacement for primary H1."}


def permute_training_targets(targets, seed):
    """Negative control keeps each source's family/block label vector together."""
    result = deepcopy(targets)
    rng = np.random.default_rng(seed)
    for split in ("train", "validation"):
        indices = [i for i, row in enumerate(targets) if row["split"] == split]
        shuffled = rng.permutation(indices)
        for dst, src in zip(indices, shuffled):
            identity = {k: targets[dst][k] for k in ("source_id", "structure_id", "split")}
            result[dst] = {**deepcopy(targets[src]), **identity}
    return result
