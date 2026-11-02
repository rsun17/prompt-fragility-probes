"""Cross-module policy-selection isolation and immutable-input checks."""

from copy import deepcopy
from pathlib import Path

import pytest

from prompt_fragility import cli, inference, pipeline
from prompt_fragility.audit import FAMILIES
from prompt_fragility.generate import make_manifest
from prompt_fragility.io import load_config, read_jsonl, write_jsonl


def audit_fixture():
    sources, panels = [], []
    for split in ("validation", "test"):
        for i in range(6):
            sid = f"{split}:{i}"
            common = {"source_id": sid, "structure_id": sid, "split": split,
                      "synthetic": True}
            sources.append({**common, "record_id": sid + ":original", "correct": True,
                            "elapsed_s": 1., "feature_costs": {"prompt_s": .01, "answer_s": .02},
                            "observables": {"n_atoms": 4, "n_premises": 5}})
            for j in range(12):
                correct = not ((i % 3 == 0 and j < 3) or (i % 3 == 1 and j >= 9))
                panels.append({**common, "record_id": f"{sid}:{j}", "family": FAMILIES[j % 3],
                               "panel_order": j, "correct": correct, "elapsed_s": 1.,
                               "error_type": None if correct else "incorrect",
                               "observables": {"yes_probability": .5 + .05 * i}})
    predictors = {}
    for name, direction in (("score_a", 1), ("score_b", -1), ("B0+h", 2)):
        predictors[name] = {"scores": {split: {f"{split}:{i}": direction * i for i in range(6)}
                                      for split in ("validation", "test")},
                            "feature_kind": "answer" if name == "B0+h" else "none",
                            "prediction_s": {"validation": 0., "test": 0.}}
    experiment = {"predictors": predictors, "selected_B0": "score_a", "augmented": "B0+h",
                  "train_families": list(FAMILIES)}
    fitted = {"h1": deepcopy(experiment), "h2": {family: {**deepcopy(experiment),
               "train_families": [f for f in FAMILIES if f != family]} for family in FAMILIES}}
    config = {"config_hash": "audit-test", "dataset": {"phase": "smoke"},
              "audit": {"primary_fraction": .2, "fractions": [.2], "random_seeds": [17, 43],
                        "bootstrap_repetitions": 3, "bootstrap_seed": 92}}
    return config, sources, panels, fitted


@pytest.fixture
def frozen_ranking_time(monkeypatch):
    # Timing noise is not a data-leakage signal. Production measures and freezes it.
    monkeypatch.setattr(pipeline, "measure_ranking_cost", lambda *args, **kwargs: .001)


def selections(report):
    return {key: (value["selected_baseline"], value["baseline_validation_utilities"])
            for key, value in {"h1": report["h1"], **report["h2"]}.items()}


def test_test_outcomes_cannot_select_baseline(frozen_ranking_time):
    config, sources, panels, fitted = audit_fixture()
    original = pipeline.run_audit(config, sources, panels, fitted)
    changed = deepcopy(panels)
    for row in changed:
        if row["split"] == "test":
            row["correct"] = not row["correct"]
    altered = pipeline.run_audit(config, sources, changed, fitted)
    assert selections(original) == selections(altered)


def test_h2_held_family_validation_labels_cannot_select_baseline(frozen_ranking_time):
    config, sources, panels, fitted = audit_fixture()
    original = pipeline.run_audit(config, sources, panels, fitted)
    changed = deepcopy(panels)
    for row in changed:
        if row["split"] == "validation" and row["family"] == "rename":
            row["correct"] = not row["correct"]
    altered = pipeline.run_audit(config, sources, changed, fitted)
    assert original["h2"]["rename"] == altered["h2"]["rename"]


def test_h2_invalid_family_training_declaration_fails(frozen_ranking_time):
    config, sources, panels, fitted = audit_fixture()
    fitted["h2"]["rename"]["train_families"].append("rename")
    with pytest.raises(ValueError, match="family leak"):
        pipeline.run_audit(config, sources, panels, fitted)


@pytest.fixture
def saved_run(tmp_path):
    config = load_config(Path(__file__).parents[1] / "configs" / "smoke.json")
    manifest = make_manifest(config)
    write_jsonl(tmp_path / "manifest.jsonl", manifest)
    inference.run_inference(config, manifest, tmp_path, backend="fixture", max_records=1)
    return config, tmp_path


@pytest.mark.parametrize("alteration", ["manifest", "correctness", "features"])
def test_cli_revalidates_frozen_content_before_fit(saved_run, alteration):
    config, run = saved_run
    sources, panels = cli.responses(config, run)
    assert len(sources) == 1 and not panels
    if alteration == "manifest":
        rows = read_jsonl(run / "manifest.jsonl")
        rows[0]["prompt"] += " changed after inference"
        write_jsonl(run / "manifest.jsonl", rows)
    elif alteration == "correctness":
        rows = read_jsonl(run / "responses.jsonl")
        rows[0]["correct"] = not rows[0]["correct"]
        write_jsonl(run / "responses.jsonl", rows)
    else:
        (run / sources[0]["feature_path"]).write_bytes(b"changed activation file")
    with pytest.raises(ValueError):
        cli.responses(config, run)


def test_main_generation_rejects_empty_pilot_exclusion(tmp_path):
    config = load_config(Path(__file__).parents[1] / "configs" / "smoke.json")
    config["dataset"]["phase"] = "main"
    exclusion = tmp_path / "pilot.jsonl"
    exclusion.write_text("")
    with pytest.raises(ValueError, match="must not be empty"):
        cli.generate(config, tmp_path / "main", exclusion)
