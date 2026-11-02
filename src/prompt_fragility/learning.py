"""Leakage-controlled original-response predictors for budgeted robustness audits.

Test panel outcomes are validated and hashed, but never passed to fitting or
selection. H2 is refit from scratch for each excluded transformation family.
Synthetic fixture outputs are tooling checks, not empirical research results.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import numpy as np
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FAMILIES = ("reorder", "rename", "template")
SPLITS = ("train", "validation", "test")
DEFAULT_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
OBSERVABLES = (
    "yes_probability", "margin", "entropy", "answer_logprob", "predicted_yes",
    "input_tokens", "output_tokens", "n_atoms", "n_premises", "missingness",
    "confidence_missing",
)
Row = dict[str, Any]


def _hash_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _constant(value: float) -> Callable[[list[Row]], np.ndarray]:
    return lambda rows: np.full(len(rows), float(value), dtype=float)


def _validate(source_rows: list[Row], panel_rows: list[Row]) -> dict[str, list[Row]]:
    """Reject missing/duplicate panels before interpreting any outcome."""
    sources: dict[str, Row] = {}
    structures: dict[str, str] = {}
    record_ids: set[str] = set()
    for row in source_rows:
        for key in ("record_id", "source_id", "structure_id", "split", "correct"):
            if key not in row:
                raise ValueError(f"Original response missing {key}")
        sid = row["source_id"]
        if sid in sources or row["record_id"] in record_ids:
            raise ValueError(f"Duplicate original response: {sid}")
        if row["split"] not in SPLITS or row.get("family", "original") != "original":
            raise ValueError("Learning requires train/validation/test originals; pilot is excluded")
        if not isinstance(row["correct"], bool):
            raise ValueError(f"correct must be a JSON boolean: {sid}")
        if "selected_for_panel" in row:
            if not isinstance(row["selected_for_panel"], bool):
                raise ValueError(f"selected_for_panel must be a JSON boolean: {sid}")
            if row["selected_for_panel"] and not row["correct"]:
                raise ValueError(f"Source-incorrect original cannot be selected for a panel: {sid}")
        group = row["structure_id"]
        if group in structures and structures[group] != row["split"]:
            raise ValueError(f"Structure crosses splits: {group}")
        structures[group] = row["split"]
        sources[sid] = row
        record_ids.add(row["record_id"])

    by_source: dict[str, list[Row]] = {
        sid: [] for sid, row in sources.items()
        if row["correct"] and row.get("selected_for_panel", True)
    }
    for row in panel_rows:
        for key in ("record_id", "source_id", "structure_id", "split", "family", "panel_order", "correct"):
            if key not in row:
                raise ValueError(f"Panel response missing {key}")
        sid = row["source_id"]
        if sid not in by_source:
            raise ValueError(f"Panel belongs to unknown or source-incorrect original: {sid}")
        if row["record_id"] in record_ids:
            raise ValueError(f"Duplicate response record: {row['record_id']}")
        record_ids.add(row["record_id"])
        source = sources[sid]
        if row["split"] != source["split"] or row["structure_id"] != source["structure_id"]:
            raise ValueError(f"Panel/source identity mismatch: {sid}")
        if row["family"] not in FAMILIES or not isinstance(row["correct"], bool):
            raise ValueError(f"Invalid panel family/outcome: {sid}")
        order = row["panel_order"]
        if isinstance(order, bool) or not isinstance(order, int) or not 0 <= order < 12:
            raise ValueError(f"Invalid panel order: {sid}")
        if row["family"] != FAMILIES[order % 3]:
            raise ValueError(f"Panel order must interleave reorder/rename/template: {sid}")
        if "gold" in row and "gold" in source and row["gold"] != source["gold"]:
            raise ValueError(f"Panel gold differs from original: {sid}")
        by_source[sid].append(row)

    for sid, rows in by_source.items():
        if len(rows) != 12 or {r["panel_order"] for r in rows} != set(range(12)):
            raise ValueError(f"Incomplete or duplicate 12-variant panel: {sid}")
        for family in FAMILIES:
            if sum(r["family"] == family for r in rows) != 4:
                raise ValueError(f"Expected four variants per family: {sid}/{family}")
        # Prompt text, when retained, must be distinct within this source panel.
        prompts = [r["prompt"] for r in rows if "prompt" in r]
        if len(prompts) != len(set(prompts)):
            raise ValueError(f"Duplicate rendered variant prompt: {sid}")
        rows.sort(key=lambda r: r["panel_order"])
    return by_source


class _Features:
    def __init__(self, rows: list[Row], feature_dir: str | Path, layers: list[int]):
        self.layers = layers
        self.values: dict[str, dict[str, np.ndarray]] = {}
        self.hashes: dict[str, str] = {}
        # Fixed input-only schema: future/outcome fields cannot become predictors,
        # even if accidentally placed in the training observables dictionary.
        self.z_names = list(OBSERVABLES)
        self.ignored_observables = sorted({key for row in rows for key in row.get("observables", {})}
                                          - set(OBSERVABLES))
        root = Path(feature_dir).resolve()
        dimensions: dict[str, int] = {}
        for row in rows:
            if not row.get("feature_path"):
                raise ValueError(f"Missing original feature_path: {row['source_id']}")
            rel = Path(row["feature_path"])
            path = (root / rel).resolve()
            if rel.is_absolute() or not path.is_relative_to(root):
                raise ValueError("feature_path must be relative and inside feature_dir")
            if not path.is_file():
                raise ValueError(f"Missing feature file: {path}")
            self.hashes[row["source_id"]] = hashlib.sha256(path.read_bytes()).hexdigest()
            values: dict[str, np.ndarray] = {}
            with np.load(path, allow_pickle=False) as archive:
                for layer in layers:
                    for kind in ("prompt", "answer"):
                        key = f"{kind}_{layer}"
                        if key not in archive:
                            raise ValueError(f"Missing feature array {key}: {path}")
                        value = np.asarray(archive[key], dtype=float).reshape(-1)
                        if value.size == 0:
                            raise ValueError(f"Empty feature array {key}: {path}")
                        if key in dimensions and dimensions[key] != value.size:
                            raise ValueError(f"Inconsistent dimension for {key}")
                        dimensions[key] = value.size
                        value[~np.isfinite(value)] = np.nan
                        values[key] = value
            self.values[row["source_id"]] = values
        self.dimensions = dimensions

    def z(self, rows: list[Row]) -> np.ndarray:
        values = []
        for row in rows:
            observables = row.get("observables", {})
            vector = []
            for key in self.z_names:
                value = observables.get(key, np.nan)
                if value is None:
                    value = np.nan
                try:
                    value = float(value)
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"Non-numeric observable {key}") from exc
                vector.append(value if math.isfinite(value) else np.nan)
            values.append(vector)
        return np.asarray(values, dtype=float).reshape(len(rows), len(self.z_names))

    def hidden(self, rows: list[Row], kind: str, layer: int) -> np.ndarray:
        key = f"{kind}_{layer}"
        if not rows:
            return np.empty((0, self.dimensions.get(key, 0)))
        return np.stack([self.values[r["source_id"]][key] for r in rows])


def _preprocess():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()
    )


def _folds(rows: list[Row], n_folds: int):
    groups = np.asarray([r["structure_id"] for r in rows])
    count = len(set(groups))
    if count < 2:
        return []
    return list(GroupKFold(n_splits=min(n_folds, count)).split(np.zeros(len(rows)), groups=groups))


def _trace_fold(evidence: list[dict], label: str, training: list[Row], held: list[Row]):
    train_groups = sorted({r["structure_id"] for r in training})
    held_groups = sorted({r["structure_id"] for r in held})
    if set(train_groups) & set(held_groups):
        raise AssertionError("Internal grouped cross-fitting leakage")
    evidence.append({"kind": "crossfit_fold", "stage": label,
                     "train_groups": train_groups, "heldout_groups": held_groups})


def _correctness_model(rows: list[Row], features: _Features, layer: int, alpha: float,
                       evidence: list[dict], stage: str):
    labels = np.asarray([float(r["correct"]) for r in rows])
    if labels.size == 0 or np.unique(labels).size < 2:
        value = float(labels.mean()) if labels.size else 0.5
        evidence.append({"kind": "constant_correctness_probe", "stage": stage,
                         "n": len(rows), "value": value})
        return _constant(value)
    transform = _preprocess()
    x = transform.fit_transform(features.hidden(rows, "answer", layer))
    model = LogisticRegression(C=1.0 / alpha, solver="liblinear", max_iter=1000,
                               random_state=0)
    model.fit(x, labels)
    def predict(new_rows):
        if not new_rows:
            return np.empty(0)
        return model.predict_proba(transform.transform(features.hidden(new_rows, "answer", layer)))[:, 1]
    return predict


def _correctness_scores(pool: list[Row], features: _Features, layer: int, alpha: float,
                        folds: int, evidence: list[dict], stage: str):
    """Inner OOF scores for fitting calibration; final model for unseen rows."""
    scores = np.full(len(pool), 0.5)
    splits = _folds(pool, folds)
    if not splits:
        evidence.append({"kind": "insufficient_correctness_crossfit_groups", "stage": stage})
    for index, (train_idx, held_idx) in enumerate(splits):
        training = [pool[i] for i in train_idx]
        held = [pool[i] for i in held_idx]
        label = f"{stage}/correctness_inner_{index}"
        _trace_fold(evidence, label, training, held)
        probe = _correctness_model(training, features, layer, alpha, evidence, label)
        scores[held_idx] = probe(held)
    mapping = {row["source_id"]: float(scores[i]) for i, row in enumerate(pool)}
    model = _correctness_model(pool, features, layer, alpha, evidence, f"{stage}/correctness_final")
    return mapping, model


def _fit(spec: dict, rows: list[Row], targets: np.ndarray, pool: list[Row],
         features: _Features, folds: int, evidence: list[dict], stage: str):
    kind = spec["kind"]
    if kind in ("margin", "entropy"):
        column = kind
        raw = [r.get("observables", {}).get(column) for r in rows]
        finite = [float(v) for v in raw if v is not None and math.isfinite(float(v))]
        fallback = float(np.median(finite)) if finite else 0.0
        def heuristic(new_rows):
            values = []
            for row in new_rows:
                value = row.get("observables", {}).get(column)
                value = float(value) if value is not None else fallback
                values.append(value if math.isfinite(value) else fallback)
            return np.asarray(values) * (-1.0 if kind == "margin" else 1.0)
        return heuristic
    if targets.size == 0 or np.unique(targets).size < 2 or kind == "mean":
        value = float(targets.mean()) if targets.size else 0.5
        evidence.append({"kind": "constant_target_predictor", "stage": stage,
                         "n": len(rows), "value": value})
        return _constant(value)

    z = features.z(rows)
    if kind == "prompt_ridge":
        matrix = np.column_stack((z, features.hidden(rows, "prompt", spec["layer"])))
        raw = lambda new: np.column_stack((features.z(new), features.hidden(new, "prompt", spec["layer"])))
    elif kind == "correctness_ridge":
        crossfit, probe = _correctness_scores(pool, features, spec["layer"], spec["alpha"],
                                              folds, evidence, stage)
        matrix = np.column_stack((z, [crossfit[r["source_id"]] for r in rows]))
        raw = lambda new: np.column_stack((features.z(new), probe(new)))
    else:
        matrix = z
        raw = features.z
    transform = _preprocess()
    x = transform.fit_transform(matrix)
    if kind == "answer_text_ridge":
        vectorizer = TfidfVectorizer(max_features=spec["max_features"], ngram_range=(1, 2),
                                     token_pattern=r"(?u)\b\w+\b")
        texts = [str(r.get("response", "")) for r in rows]
        try:
            text_matrix = vectorizer.fit_transform(texts)
        except ValueError as exc:
            if "empty vocabulary" not in str(exc):
                raise
            vectorizer = None
            text_matrix = sparse.csr_matrix((len(rows), 0))
            evidence.append({"kind": "empty_training_text_vocabulary", "stage": stage})
        x = sparse.hstack((sparse.csr_matrix(x), text_matrix), format="csr")
        def design(new):
            dense = transform.transform(raw(new))
            text = (vectorizer.transform([str(r.get("response", "")) for r in new])
                    if vectorizer is not None else sparse.csr_matrix((len(new), 0)))
            return sparse.hstack((sparse.csr_matrix(dense), text), format="csr")
    else:
        design = lambda new: transform.transform(raw(new))
    if kind == "z_trees":
        model = HistGradientBoostingRegressor(max_depth=spec["max_depth"], max_iter=100,
                                              learning_rate=0.05, l2_regularization=spec["alpha"],
                                              min_samples_leaf=5, early_stopping=False,
                                              random_state=0)
    else:
        model = Ridge(alpha=spec["alpha"], solver="lsqr", tol=1e-6)
    model.fit(x, targets)
    def predict(new_rows):
        if not new_rows:
            return np.empty(0)
        return np.asarray(model.predict(design(new_rows)), dtype=float)
    return predict


def _specifications(layers: list[int], alphas: list[float], options: dict) -> dict[str, list[dict]]:
    grids = {name: [{"kind": name}] for name in ("mean", "margin", "entropy")}
    grids["z_ridge"] = [{"kind": "z_ridge", "alpha": a} for a in alphas]
    grids["z_trees"] = [
        {"kind": "z_trees", "max_depth": int(d), "alpha": a}
        for d in options.get("tree_depths", [1, 2, 3, 4]) for a in alphas
    ]
    grids["prompt_ridge"] = [{"kind": "prompt_ridge", "layer": l, "alpha": a}
                              for l in layers for a in alphas]
    grids["answer_text_ridge"] = [
        {"kind": "answer_text_ridge", "max_features": int(n), "alpha": a}
        for n in options.get("text_max_features", [128, 512, 2048, 4096]) for a in alphas
    ]
    grids["correctness_ridge"] = [{"kind": "correctness_ridge", "layer": l, "alpha": a}
                                   for l in layers for a in alphas]
    for role, specs in grids.items():
        if not specs:
            raise ValueError(f"Empty hyperparameter grid: {role}")
    return grids


def _feature_kind(role: str) -> str:
    if role == "prompt_ridge":
        return "prompt"
    if role == "correctness_ridge":
        return "answer"
    return "none"


def _scores(predict: Callable, rows: list[Row]):
    start = perf_counter()
    values = predict(rows)
    scores = {row["source_id"]: float(value) for row, value in zip(rows, values, strict=True)}
    if not all(math.isfinite(value) for value in scores.values()):
        raise ValueError("Predictor returned non-finite scores")
    return scores, perf_counter() - start


def _utility(scores: dict, rows: list[Row], panels: dict[str, list[Row]],
             families: tuple[str, ...], h2: bool, feature_kind: str, callback: Callable,
             prediction_s: float) -> float:
    if not rows:
        return 0.0
    values = []
    subsets = [(family,) for family in families] if h2 else [families]
    for subset in subsets:
        selected_panels = [r for source in rows for r in panels[source["source_id"]]
                           if r["family"] in subset]
        value = float(callback(dict(scores), rows, selected_panels,
                               policy="ranked", feature_kind=feature_kind,
                               prediction_s=prediction_s))
        if not math.isfinite(value):
            raise ValueError("Validation utility must be finite")
        values.append(value)
    return float(np.mean(values))


def _experiment(config: dict, source_rows: list[Row], panels: dict[str, list[Row]],
                features: _Features, families: tuple[str, ...], h2: bool,
                grids: dict, utility: Callable) -> dict:
    started = perf_counter()
    options = config.get("learning", {})
    folds = int(options.get("folds", 5))
    if folds < 2:
        raise ValueError("learning.folds must be at least two")
    eligible = {split: sorted([r for r in source_rows if r["source_id"] in panels and r["split"] == split],
                              key=lambda r: r["source_id"]) for split in SPLITS}
    pool = sorted([r for r in source_rows if r["split"] == "train"], key=lambda r: r["source_id"])
    training: list[Row] = []
    labels: list[float] = []
    for row in eligible["train"]:
        subsets = [(family,) for family in families] if h2 else [families]
        for subset in subsets:
            training.append(row)
            labels.append(float(any(not p["correct"] for p in panels[row["source_id"]]
                                    if p["family"] in subset)))
    y = np.asarray(labels, dtype=float)
    evidence: list[dict] = []
    if not training:
        evidence.append({"kind": "no_eligible_training_sources", "fallback": "constant_0.5"})
    if not eligible["validation"]:
        evidence.append({"kind": "no_validation_sources", "fallback": "first_predeclared_candidate"})
    predictors: dict[str, dict] = {}
    fitted: dict[str, Callable] = {}
    candidates: dict[str, list[dict]] = {}

    for role, specs in grids.items():
        best = None
        candidate_results = []
        for index, spec in enumerate(specs):
            begin = perf_counter()
            local_evidence: list[dict] = []
            model = _fit(spec, training, y, pool, features, folds, local_evidence, f"{role}/{index}")
            fit_s = perf_counter() - begin
            validation_scores, prediction_s = _scores(model, eligible["validation"])
            value = _utility(validation_scores, eligible["validation"], panels, families, h2,
                             _feature_kind(role), utility, prediction_s)
            candidate_results.append({"hyperparameters": spec, "validation_utility": value,
                                      "fit_s": fit_s})
            # Exact ties follow the fixed grid order, never test outcomes.
            if best is None or value > best[0]:
                best = (value, spec, model, fit_s, validation_scores, prediction_s, local_evidence)
        assert best is not None
        value, spec, model, fit_s, validation_scores, prediction_s, local_evidence = best
        evidence.extend(local_evidence)
        test_scores, test_prediction_s = _scores(model, eligible["test"])
        predictors[role] = {
            "scores": {"validation": validation_scores, "test": test_scores},
            "feature_kind": _feature_kind(role), "hyperparameters": spec,
            "validation_utility": value, "fit_s": fit_s,
            "prediction_s": {"validation": prediction_s, "test": test_prediction_s},
        }
        fitted[role] = model
        candidates[role] = candidate_results

    b0 = max(predictors, key=lambda role: predictors[role]["validation_utility"])
    b0_spec = predictors[b0]["hyperparameters"]
    oof = np.full(len(training), 0.5)
    outer_folds = _folds(training, folds)
    if not outer_folds:
        evidence.append({"kind": "insufficient_residual_crossfit_groups", "fallback": "constant_0.5"})
    for index, (train_idx, held_idx) in enumerate(outer_folds):
        train_rows = [training[i] for i in train_idx]
        held_rows = [training[i] for i in held_idx]
        held_groups = {r["structure_id"] for r in held_rows}
        fold_pool = [r for r in pool if r["structure_id"] not in held_groups]
        stage = f"residual_outer_{index}"
        _trace_fold(evidence, stage, fold_pool, held_rows)
        fold_model = _fit(b0_spec, train_rows, y[train_idx], fold_pool, features, folds, evidence, stage)
        oof[held_idx] = fold_model(held_rows)
    residual = y - oof
    base_model = fitted[b0]
    augmented_kind = "both" if predictors[b0]["feature_kind"] == "prompt" else "answer"
    best_h = None
    h_candidates = []
    for layer in features.layers:
        for alpha in options.get("alphas", DEFAULT_ALPHAS):
            begin = perf_counter()
            if len(training):
                transform = _preprocess()
                x = transform.fit_transform(features.hidden(training, "answer", layer))
                correction = Ridge(alpha=float(alpha), solver="lsqr", tol=1e-6).fit(x, residual)
                def correction_predict(rows, model=correction, prep=transform, selected_layer=layer):
                    if not rows:
                        return np.empty(0)
                    return model.predict(prep.transform(features.hidden(rows, "answer", selected_layer)))
            else:
                correction_predict = _constant(0.0)
            def augmented(rows, correction_fn=correction_predict):
                return base_model(rows) + correction_fn(rows)
            fit_s = perf_counter() - begin
            scores, prediction_s = _scores(augmented, eligible["validation"])
            value = _utility(scores, eligible["validation"], panels, families, h2,
                             augmented_kind, utility, prediction_s)
            spec = {"kind": "residual_ridge", "layer": int(layer), "alpha": float(alpha), "base": b0}
            h_candidates.append({"hyperparameters": spec, "validation_utility": value, "fit_s": fit_s})
            if best_h is None or value > best_h[0]:
                best_h = (value, spec, augmented, fit_s, scores, prediction_s)
    assert best_h is not None
    value, spec, model, fit_s, validation_scores, prediction_s = best_h
    test_scores, test_prediction_s = _scores(model, eligible["test"])
    predictors["B0+h"] = {
        "scores": {"validation": validation_scores, "test": test_scores},
        "feature_kind": augmented_kind, "hyperparameters": spec,
        "validation_utility": value, "fit_s": fit_s,
        "prediction_s": {"validation": prediction_s, "test": test_prediction_s},
        "score_clipping": "none_for_ranking",
    }
    candidates["B0+h"] = h_candidates
    permitted_panels = [p for split in ("train", "validation") for row in eligible[split]
                        for p in panels[row["source_id"]] if p["family"] in families]
    return {
        "train_families": list(families), "target": "Y_any4_per_family" if h2 else "Y_any12",
        "predictors": predictors, "selected_B0": b0, "augmented": "B0+h",
        "strongest_baseline_policy": None,
        "selection": {"status": "ranked_predictors_selected; root_selects_baseline_policy",
                      "criterion": "mean_seen_family_validation_audit_utility" if h2 else "validation_audit_utility",
                      "tie_break": "predeclared_candidate_order", "candidates": candidates,
                      "test_outcomes_used": False, "validation_prediction_time_charged": True,
                      "timing_note": "Callback receives prediction_s plus feature_kind; root charges replay and ranking costs."},
        "counts": {"screened_train": len(pool), "training_observations": len(training),
                   "training_groups": len({r["structure_id"] for r in training}),
                   "eligible_sources": {split: len(rows) for split, rows in eligible.items()}},
        "training_sources": [r["source_id"] for r in eligible["train"]],
        "fit_selection_panel_hash": _hash_json(sorted(permitted_panels, key=lambda p: p["record_id"])),
        "evidence": evidence, "elapsed_fit_select_predict_s": perf_counter() - started,
    }


def fit_predict(config: dict, source_rows: list[Row], panel_rows: list[Row], *,
                feature_dir: str | Path, utility: Callable) -> dict:
    """Fit H1 and three independent H2 experiments, returning JSON-safe scores.

    ``utility`` is called on validation panels only, with ``prediction_s`` as
    an additional keyword for charging the measured prediction overhead.
    Root code must separately
    compare ranked predictors with random/breadth-first policies and charge the
    recorded prediction time in its final audit. No model or artifact is written.
    """
    started = perf_counter()
    source_rows, panel_rows = list(source_rows), list(panel_rows)
    panels = _validate(source_rows, panel_rows)
    options = config.get("learning", {})
    layers = [int(layer) for layer in options.get("layers", config.get("model", {}).get("layers", [9, 18, 27, 36]))]
    alphas = [float(a) for a in options.get("alphas", DEFAULT_ALPHAS)]
    if not layers or len(layers) != len(set(layers)) or any(layer < 0 for layer in layers):
        raise ValueError("layers must be nonempty, distinct, nonnegative integers")
    if not alphas or any(not math.isfinite(a) or a <= 0 for a in alphas):
        raise ValueError("alphas must be finite and positive")
    features = _Features(source_rows, feature_dir, layers)
    grids = _specifications(layers, alphas, options)
    h1 = _experiment(config, source_rows, panels, features, FAMILIES, False, grids, utility)
    h2 = {}
    for held in FAMILIES:
        seen = tuple(f for f in FAMILIES if f != held)
        h2[held] = _experiment(config, source_rows, panels, features, seen, True, grids, utility)
        h2[held]["heldout_family"] = held
    result = {
        "schema_version": 1, "h1": h1, "h2": h2,
        "data_hashes": {
            "source_rows": _hash_json(sorted(source_rows, key=lambda r: r["record_id"])),
            "panel_rows": _hash_json(sorted(panel_rows, key=lambda r: r["record_id"])),
            "features": _hash_json(features.hashes), "config": _hash_json(config),
        },
        "feature_schema": {"observables": features.z_names, "layers": layers,
                           "dimensions": features.dimensions,
                           "ignored_observables": features.ignored_observables},
        "training_cost_s": sum(exp["elapsed_fit_select_predict_s"] for exp in [h1, *h2.values()]),
        "total_elapsed_s": perf_counter() - started,
        "synthetic": any(r.get("synthetic", False) for r in source_rows + panel_rows),
        "cost_note": "CPU learning/selection/prediction time only; upstream label generation and replay costs remain separate.",
    }
    json.dumps(result, allow_nan=False)
    return result
