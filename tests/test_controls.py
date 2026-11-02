"""Controls must never corrupt original artifacts or move evaluation outcomes."""

from copy import deepcopy
import hashlib
import json

import numpy as np
import pytest

from prompt_fragility import controls
from prompt_fragility.learning import FAMILIES


def fixture(tmp_path):
    config = {"model": {"layers": [1]}, "learning": {"alphas": [1.0], "folds": 2,
              "tree_depths": [1], "text_max_features": [8]}}
    sources, panels = [], []
    for split, count in (("train", 12), ("validation", 4), ("test", 4)):
        for i in range(count):
            sid = f"{split}_{i}"
            correct = split != "train" or i not in (2, 7)
            row = {"record_id": sid + "_original", "source_id": sid, "structure_id": sid,
                   "split": split, "family": "original", "correct": correct,
                   "selected_for_panel": correct, "response": f"marker{i} Answer: YES",
                   "feature_path": sid + ".npz", "synthetic": True,
                   "observables": {"margin": i / 20, "entropy": 1 - i / 20}}
            np.savez(tmp_path / row["feature_path"], prompt_1=np.array([i, 1., -i]),
                     answer_1=np.array([i, float(i % 3), 1.]))
            sources.append(row)
            if correct:
                for order in range(12):
                    panels.append({"record_id": f"{sid}_{order}", "source_id": sid,
                                   "structure_id": sid, "split": split,
                                   "family": FAMILIES[order % 3], "panel_order": order,
                                   "correct": not (order // 3 == 0 and (i + order) % 5 == 0),
                                   "synthetic": True})
    return config, sources, panels


def utility(scores, rows, panels, policy="ranked", feature_kind="none", prediction_s=0):
    assert all(row["split"] == "validation" for row in rows + panels)
    chosen = max(scores, key=scores.get)
    return float(any(not row["correct"] for row in panels if row["source_id"] == chosen))


def outputs(experiment):
    return {"B0": experiment["selected_B0"], "predictors": {
        name: {"scores": pred["scores"], "config": pred["hyperparameters"]}
        for name, pred in experiment["predictors"].items()}}


def test_label_permutation_preserves_whole_bundles_and_evaluation_inputs(tmp_path, monkeypatch):
    config, sources, panels = fixture(tmp_path)
    before_sources, before_panels = deepcopy(sources), deepcopy(panels)
    captured = {}
    def fake_fit(config, ss, pp, **kwargs):
        captured.update(sources=ss, panels=pp)
        return {}
    monkeypatch.setattr(controls, "fit_predict", fake_fit)
    result = controls.run_control(config, sources, panels, tmp_path, utility, seed=9)
    metadata = result["control"]
    assert metadata["moved_groups"] > 0
    assert result["analysis_role"] == "negative_control"
    assert sources == before_sources and panels == before_panels
    assert captured["sources"] == sources
    assert [r for r in captured["panels"] if r["split"] != "train"] == [r for r in panels if r["split"] != "train"]
    original = {(r["source_id"], r["panel_order"]): r["correct"] for r in panels}
    for row in captured["panels"]:
        if row["split"] == "train":
            donor = metadata["source_mapping"][row["source_id"]]
            assert row["correct"] == original[donor, row["panel_order"]]
            assert donor.startswith("train_")
    again = controls.run_control(config, sources, panels, tmp_path, utility, seed=9)
    assert metadata["mapping_sha256"] == again["control"]["mapping_sha256"]


def test_feature_shuffle_includes_failed_training_sources_but_never_eval(tmp_path, monkeypatch):
    config, sources, panels = fixture(tmp_path)
    files_before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.glob("*.npz")}
    captured = {}
    def fake_fit(config, ss, pp, **kwargs):
        captured.update(sources=ss, panels=pp)
        return {}
    monkeypatch.setattr(controls, "fit_predict", fake_fit)
    result = controls.run_control(config, sources, panels, tmp_path, utility, kind="feature_shuffle", seed=12)
    mapping = result["control"]["source_mapping"]
    assert set(mapping) == {r["source_id"] for r in sources if r["split"] == "train"}
    assert "train_2" in mapping and "train_7" in mapping
    assert captured["panels"] == panels
    assert [r for r in captured["sources"] if r["split"] != "train"] == [r for r in sources if r["split"] != "train"]
    originals = {r["source_id"]: r for r in sources}
    for row in captured["sources"]:
        if row["split"] == "train":
            assert row["feature_path"] == originals[mapping[row["source_id"]]]["feature_path"]
            assert row["correct"] == originals[row["source_id"]]["correct"]
            assert row["observables"] == originals[row["source_id"]]["observables"]
    assert files_before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.glob("*.npz")}


def test_variable_size_structure_blocks_are_never_split():
    rows = [{"source_id": f"{g}_{i}", "structure_id": g}
            for g, size in (("a", 2), ("b", 2), ("c", 1), ("d", 1), ("e", 3))
            for i in range(size)]
    mapping, groups = controls._permutation(rows, 11)
    by_source = {r["source_id"]: r["structure_id"] for r in rows}
    assert set(mapping) == set(mapping.values())
    for source, donor in mapping.items():
        assert by_source[donor] == groups[by_source[source]]
    assert groups["e"] == "e"


@pytest.mark.parametrize("kind", ["label_permutation", "feature_shuffle"])
def test_actual_control_refits_preserve_held_family_isolation(tmp_path, kind):
    config, sources, panels = fixture(tmp_path)
    first = controls.run_control(config, sources, panels, tmp_path, utility, kind=kind, seed=5)
    modified = deepcopy(panels)
    for row in modified:
        if row["family"] == "rename":
            row["correct"] = not row["correct"]
    second = controls.run_control(config, sources, modified, tmp_path, utility, kind=kind, seed=5)
    assert outputs(first["h2"]["rename"]) == outputs(second["h2"]["rename"])
    assert first["control"]["mapping_sha256"] == second["control"]["mapping_sha256"]
    assert first["control"]["original_data_hashes"]["panel_rows"] != second["control"]["original_data_hashes"]["panel_rows"]
    json.dumps(first, allow_nan=False)


def test_unknown_control_or_bad_seed_rejected(tmp_path):
    config, sources, panels = fixture(tmp_path)
    with pytest.raises(ValueError, match="Unknown"):
        controls.run_control(config, sources, panels, tmp_path, utility, kind="test_labels")
    with pytest.raises(ValueError, match="seed"):
        controls.run_control(config, sources, panels, tmp_path, utility, seed=True)
