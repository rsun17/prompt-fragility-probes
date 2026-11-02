"""Learning-contract and leakage tests on explicitly synthetic fixtures."""

from copy import deepcopy
import json

import numpy as np
import pytest

from prompt_fragility.learning import FAMILIES, fit_predict


def _fixture(tmp_path, *, all_correct=False):
    config = {
        "model": {"layers": [1]},
        "learning": {"alphas": [1.0], "folds": 3,
                     "tree_depths": [1], "text_max_features": [16]},
    }
    features = tmp_path / "features"
    features.mkdir(exist_ok=True)
    rng = np.random.default_rng(2026)
    sources, panels = [], []
    offset = 0
    for split, n in (("train", 24), ("validation", 8), ("test", 8)):
        for i in range(n):
            index = offset + i
            sid = f"{split}_{i:03d}"
            correct = all_correct or split != "train" or i % 7 != 0
            row = {
                "record_id": f"{sid}_original", "source_id": sid,
                "structure_id": f"{split}_group_{i // 2:03d}",
                "split": split, "family": "original", "panel_order": -1,
                "correct": bool(correct), "gold": "YES", "synthetic": True,
                "response": f"Reasoning marker{index % 5}. Answer: {'YES' if correct else 'NO'}",
                "observables": {"margin": (index % 11) / 11,
                                "entropy": 1 - (index % 11) / 11,
                                "input_tokens": 20 + index % 4,
                                "missingness": 0},
                "feature_path": f"features/{sid}.npz",
                "feature_costs": {"prompt_s": 0.01, "answer_s": 0.02},
            }
            hidden = rng.normal(size=5)
            hidden[0] += index % 5
            np.savez(features / f"{sid}.npz", prompt_1=hidden, answer_1=hidden + 0.2)
            sources.append(row)
            if correct:
                for order in range(12):
                    family = FAMILIES[order % 3]
                    failed = (index + order % 3) % 5 == 0 and order // 3 == 0
                    panels.append({
                        "record_id": f"{sid}_v{order}", "source_id": sid,
                        "structure_id": row["structure_id"], "split": split,
                        "family": family, "panel_order": order,
                        "prompt": f"Distinct synthetic {sid} variant {order}",
                        "gold": "YES", "correct": not failed,
                        "elapsed_s": 1.0, "synthetic": True,
                    })
        offset += n
    return config, sources, panels


def _utility(scores, rows, panels, policy="ranked", feature_kind="none", prediction_s=0.0):
    assert policy == "ranked"
    assert feature_kind in ("none", "prompt", "answer", "both")
    assert prediction_s >= 0
    assert all(r["split"] == "validation" for r in rows + panels)
    ranked = sorted(scores, key=lambda sid: (-scores[sid], sid))
    selected = set(ranked[:max(1, len(ranked) // 5)])
    discovered = {p["source_id"] for p in panels
                  if p["source_id"] in selected and not p["correct"]}
    return len(discovered) / max(1, len(selected))


def _force_correctness(scores, rows, panels, policy="ranked", feature_kind="none", prediction_s=0.0):
    _utility(scores, rows, panels, policy, feature_kind, prediction_s)
    return 2.0 if feature_kind == "answer" else 1.0


def _scientific_outputs(experiment):
    return {
        "B0": experiment["selected_B0"],
        "predictors": {
            name: {key: predictor[key] for key in
                   ("scores", "hyperparameters", "validation_utility", "feature_kind")}
            for name, predictor in experiment["predictors"].items()
        },
    }


def test_json_contract_and_equal_exposure_h2(tmp_path):
    config, sources, panels = _fixture(tmp_path)
    result = fit_predict(config, sources, panels, feature_dir=tmp_path, utility=_utility)
    json.dumps(result, allow_nan=False)
    assert result["synthetic"] is True
    h1 = result["h1"]
    assert set(h1["predictors"]) == {
        "mean", "margin", "entropy", "z_ridge", "z_trees", "prompt_ridge",
        "answer_text_ridge", "correctness_ridge", "B0+h",
    }
    assert h1["counts"]["screened_train"] == 24
    assert h1["counts"]["eligible_sources"]["train"] == 20
    for predictor in h1["predictors"].values():
        assert set(predictor["scores"]["test"]) == {r["source_id"] for r in sources if r["split"] == "test"}
    for held, experiment in result["h2"].items():
        assert held not in experiment["train_families"]
        assert experiment["target"] == "Y_any4_per_family"
        assert experiment["counts"]["training_observations"] == 2 * h1["counts"]["training_observations"]
        assert experiment["counts"]["training_groups"] == h1["counts"]["training_groups"]
        assert experiment["selection"]["test_outcomes_used"] is False


def test_test_panel_outcomes_cannot_change_models_or_selection(tmp_path):
    config, sources, panels = _fixture(tmp_path)
    first = fit_predict(config, sources, panels, feature_dir=tmp_path, utility=_utility)
    changed = deepcopy(panels)
    for row in changed:
        if row["split"] == "test":
            row["correct"] = not row["correct"]
    second = fit_predict(config, sources, changed, feature_dir=tmp_path, utility=_utility)
    assert _scientific_outputs(first["h1"]) == _scientific_outputs(second["h1"])
    for held in FAMILIES:
        assert _scientific_outputs(first["h2"][held]) == _scientific_outputs(second["h2"][held])
    assert first["data_hashes"]["panel_rows"] != second["data_hashes"]["panel_rows"]


@pytest.mark.parametrize("held", FAMILIES)
def test_h2_excluded_family_outcomes_never_enter_fit_or_selection(tmp_path, held):
    config, sources, panels = _fixture(tmp_path)
    first = fit_predict(config, sources, panels, feature_dir=tmp_path, utility=_utility)
    changed = deepcopy(panels)
    for row in changed:
        if row["family"] == held:
            row["correct"] = not row["correct"]
    second = fit_predict(config, sources, changed, feature_dir=tmp_path, utility=_utility)
    assert _scientific_outputs(first["h2"][held]) == _scientific_outputs(second["h2"][held])
    assert first["h2"][held]["fit_selection_panel_hash"] == second["h2"][held]["fit_selection_panel_hash"]


def test_nested_correctness_crossfit_excludes_entire_outer_structure(tmp_path):
    config, sources, panels = _fixture(tmp_path)
    result = fit_predict(config, sources, panels, feature_dir=tmp_path, utility=_force_correctness)
    for experiment in [result["h1"], *result["h2"].values()]:
        assert experiment["selected_B0"] == "correctness_ridge"
        traces = [e for e in experiment["evidence"] if e["kind"] == "crossfit_fold"]
        assert traces
        for entry in traces:
            assert not set(entry["train_groups"]) & set(entry["heldout_groups"])
        outer = {e["stage"]: set(e["heldout_groups"]) for e in traces
                 if e["stage"].startswith("residual_outer_") and "/" not in e["stage"]}
        inner = [e for e in traces if "/correctness_inner_" in e["stage"]
                 and e["stage"].startswith("residual_outer_")]
        assert outer and inner
        for entry in inner:
            excluded = outer[entry["stage"].split("/")[0]]
            assert not excluded & set(entry["train_groups"])
            assert not excluded & set(entry["heldout_groups"])


@pytest.mark.parametrize("damage", ["missing", "duplicate_record", "duplicate_order", "duplicate_prompt"])
def test_incomplete_or_duplicate_panels_fail_before_learning(tmp_path, damage):
    config, sources, panels = _fixture(tmp_path)
    if damage == "missing":
        panels.pop()
    elif damage == "duplicate_record":
        panels.append(deepcopy(panels[0]))
    elif damage == "duplicate_order":
        panels[3]["panel_order"] = panels[0]["panel_order"]
    else:
        panels[3]["prompt"] = panels[0]["prompt"]
    with pytest.raises(ValueError, match="[Ii]ncomplete|[Dd]uplicate"):
        fit_predict(config, sources, panels, feature_dir=tmp_path, utility=_utility)


def test_validation_test_only_observable_is_not_a_feature(tmp_path):
    config, sources, panels = _fixture(tmp_path)
    first = fit_predict(config, sources, panels, feature_dir=tmp_path, utility=_utility)
    for row in sources:
        if row["split"] != "train":
            row["observables"]["future_leak_feature"] = 1e12
    second = fit_predict(config, sources, panels, feature_dir=tmp_path, utility=_utility)
    assert "future_leak_feature" not in second["feature_schema"]["observables"]
    assert _scientific_outputs(first["h1"]) == _scientific_outputs(second["h1"])


def test_outcome_fields_in_training_observables_are_never_predictors(tmp_path):
    config, sources, panels = _fixture(tmp_path)
    first = fit_predict(config, sources, panels, feature_dir=tmp_path, utility=_utility)
    for row in sources:
        row["observables"]["variant_failure_rate"] = float(row["source_id"].endswith("1"))
        row["observables"]["gold_correctness"] = float(row["correct"])
    second = fit_predict(config, sources, panels, feature_dir=tmp_path, utility=_utility)
    assert second["feature_schema"]["ignored_observables"] == ["gold_correctness", "variant_failure_rate"]
    assert _scientific_outputs(first["h1"]) == _scientific_outputs(second["h1"])


def test_no_eligible_training_sources_have_logged_finite_fallback(tmp_path):
    config, sources, panels = _fixture(tmp_path)
    for row in sources:
        if row["split"] == "train":
            row["correct"] = False
    panels = [r for r in panels if r["split"] != "train"]
    result = fit_predict(config, sources, panels, feature_dir=tmp_path, utility=_utility)
    assert any(e["kind"] == "no_eligible_training_sources" for e in result["h1"]["evidence"])
    json.dumps(result, allow_nan=False)


def test_one_class_correctness_probe_fallback_is_explicit(tmp_path):
    config, sources, panels = _fixture(tmp_path, all_correct=True)
    result = fit_predict(config, sources, panels, feature_dir=tmp_path, utility=_force_correctness)
    assert any(e["kind"] == "constant_correctness_probe" for e in result["h1"]["evidence"])


def test_explicit_unselected_correct_sources_stay_in_correctness_training_pool(tmp_path):
    config, sources, panels = _fixture(tmp_path)
    surplus = next(r for r in sources if r["split"] == "train" and r["correct"])
    surplus["selected_for_panel"] = False
    panels = [r for r in panels if r["source_id"] != surplus["source_id"]]
    result = fit_predict(config, sources, panels, feature_dir=tmp_path, utility=_force_correctness)
    assert result["h1"]["counts"]["screened_train"] == 24
    assert result["h1"]["counts"]["eligible_sources"]["train"] == 19
    assert surplus["source_id"] not in result["h1"]["training_sources"]
    assert result["h1"]["selected_B0"] == "correctness_ridge"


def test_structure_split_leakage_and_missing_features_are_rejected(tmp_path):
    config, sources, panels = _fixture(tmp_path)
    invalid = deepcopy(sources)
    invalid[-1]["structure_id"] = invalid[0]["structure_id"]
    with pytest.raises(ValueError, match="Structure crosses splits"):
        fit_predict(config, invalid, panels, feature_dir=tmp_path, utility=_utility)
    (tmp_path / sources[0]["feature_path"]).unlink()
    with pytest.raises(ValueError, match="Missing feature file"):
        fit_predict(config, sources, panels, feature_dir=tmp_path, utility=_utility)
