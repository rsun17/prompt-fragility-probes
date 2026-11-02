"""Compose frozen learning outputs with cost-aware, held-out policy evaluation."""
from __future__ import annotations
import numpy as np
from .audit import FAMILIES, evaluate_spec, paired_bootstrap, resample, common_call_cost, measure_ranking_cost


def eligible(rows, panels, split):
    ids = {r["source_id"] for r in panels}
    return [r for r in rows if r["split"] == split and r["correct"] and r["source_id"] in ids]


def learning_utility(config):
    def utility(scores, source_rows, panel_rows, policy="ranked", feature_kind="none", prediction_s=0.0):
        families = tuple(f for f in FAMILIES if any(r["family"] == f for r in panel_rows))
        spec = {"policy": policy, "scores": scores, "feature_kind": feature_kind, "prediction_s": prediction_s,
                "ranking_s": measure_ranking_cost(source_rows, scores, policy=policy, seeds=tuple(config["audit"]["random_seeds"]))}
        return evaluate_spec(source_rows, panel_rows, spec, families=families,
                             fraction=config["audit"]["primary_fraction"],
                             seeds=tuple(config["audit"]["random_seeds"]))["mean_discovery_rate"]
    return utility


def specs_for(experiment, split, sources=None, seeds=(2026,)):
    specs = {}
    for name, obj in experiment["predictors"].items():
        specs[name] = {"policy": "ranked", "scores": obj["scores"][split],
                       "feature_kind": obj["feature_kind"],
                       "prediction_s": obj.get("prediction_s", {}).get(split, 0.0)}
    specs["random"] = {"policy": "random"}
    specs["breadth_first"] = {"policy": "breadth_first"}
    if sources is not None:
        for name, spec in specs.items():
            frozen = experiment.get("ranking_costs", {}).get(split, {})
            spec["ranking_s"] = frozen[name] if name in frozen else measure_ranking_cost(sources, spec.get("scores"), policy=spec["policy"], seeds=seeds)
    return specs


def freeze_ranking_costs(fitted, sources, panels, seeds):
    """Measure once at fit time so later report/bootstrap reruns reuse costs."""
    for experiment in [fitted["h1"], *fitted["h2"].values()]:
        experiment["ranking_costs"] = {}
        for split in ("validation", "test"):
            pool = eligible(sources, panels, split)
            specs = specs_for(experiment, split, pool, seeds)
            costs = {name: spec["ranking_s"] for name, spec in specs.items()}
            costs["peek2"] = measure_ranking_cost(pool, policy="peek2", seeds=seeds)
            experiment["ranking_costs"][split] = costs


def choose_baseline(experiment, sources, panels, *, families=FAMILIES, seeds=(2026,), fraction=.2,
                    separate_family_episodes=False):
    specs = specs_for(experiment, "validation", sources, seeds)
    values = {}
    for name, spec in specs.items():
        if name == experiment["augmented"]:
            continue
        episodes = [(f,) for f in families] if separate_family_episodes else [families]
        values[name] = float(np.mean([evaluate_spec(sources, panels, spec, fraction=fraction,
                                                  families=fs, seeds=seeds)["mean_discovery_rate"]
                                     for fs in episodes]))
    if not values:
        raise ValueError("No baseline candidates")
    selected = sorted(values, key=lambda n: (-values[n], n))[0]
    return selected, values


def run_audit(config, source_rows, panel_rows, fitted, *, bootstrap_repetitions=None):
    val = eligible(source_rows, panel_rows, "validation")
    test = eligible(source_rows, panel_rows, "test")
    if not val or not test:
        raise ValueError("Need separate nonempty validation and test audit pools")
    seeds = tuple(config["audit"]["random_seeds"])
    fraction = config["audit"]["primary_fraction"]
    repetitions = config["audit"]["bootstrap_repetitions"] if bootstrap_repetitions is None else bootstrap_repetitions
    if isinstance(repetitions, bool) or not isinstance(repetitions, int) or repetitions <= 0:
        raise ValueError("Bootstrap repetitions must be a positive integer")
    if set(fitted["h1"]["train_families"]) != set(FAMILIES):
        raise ValueError("H1 must train on the twelve-variant event")
    for family in FAMILIES:
        if set(fitted["h2"][family]["train_families"]) != set(FAMILIES) - {family}:
            raise ValueError("H2 training family leak")
    synthetic = any(r.get("synthetic", False) for r in source_rows + panel_rows)
    if synthetic and config["dataset"]["phase"] != "smoke":
        raise ValueError("Synthetic rows may not enter a scientific run")
    report = {"schema_version": 1, "synthetic": synthetic,
              "status": "SYNTHETIC ENGINEERING CHECK - NOT RESEARCH RESULTS" if synthetic else "empirical_offline_audit",
              "config_hash": config["config_hash"], "n_validation": len(val), "n_test": len(test),
              "training_cost_s": fitted.get("training_cost_s"), "h1": {}, "h2": {}}
    bootstrap_jobs = []
    for label, experiment, evaluation_families in [("h1", fitted["h1"], FAMILIES)] + [
            (family, fitted["h2"][family], (family,)) for family in FAMILIES]:
        h2 = label != "h1"
        train_families = tuple(experiment["train_families"])
        baseline, selection = choose_baseline(experiment, val, panel_rows, families=train_families,
                                               seeds=seeds, fraction=fraction,
                                               separate_family_episodes=h2)
        specs = specs_for(experiment, "test", test, seeds)
        if not h2:
            peek_cost = experiment.get("ranking_costs", {}).get("test", {}).get("peek2")
            specs["peek2"] = {"policy": "peek2", "ranking_s": peek_cost if peek_cost is not None else measure_ranking_cost(test, policy="peek2", seeds=seeds)}
        curves = {}
        for name, spec in specs.items():
            curves[name] = [dict(fraction=q, **evaluate_spec(test, panel_rows, spec, fraction=q,
                                   families=evaluation_families, seeds=seeds))
                            for q in config["audit"]["fractions"]]
        b, h = specs[baseline], specs[experiment["augmented"]]
        main_b = evaluate_spec(test, panel_rows, b, fraction=fraction, families=evaluation_families, seeds=seeds)
        main_h = evaluate_spec(test, panel_rows, h, fraction=fraction, families=evaluation_families, seeds=seeds)
        result = {"selected_baseline": baseline, "baseline_validation_utilities": selection,
                  "selected_B0": experiment["selected_B0"], "augmented": experiment["augmented"],
                  "primary_difference": main_h["mean_discovery_rate"] - main_b["mean_discovery_rate"],
                  "primary_baseline": main_b, "primary_augmented": main_h,
                  "curves": curves,
                  "frozen_policy_costs": {n: {k: s.get(k, 0) for k in ("prediction_s", "ranking_s")} for n, s in specs.items()},
                  "ci": paired_bootstrap(test, panel_rows, b, h, repetitions=repetitions,
                                         seed=config["audit"]["bootstrap_seed"], fraction=fraction,
                                         families=evaluation_families, random_seeds=seeds)}
        if h2:
            report["h2"][label] = result
            bootstrap_jobs.append((evaluation_families, b, h))
        else:
            report["h1"] = result
            b0_spec = specs[experiment["selected_B0"]]
            b0_result = evaluate_spec(test, panel_rows, b0_spec, fraction=fraction, families=FAMILIES, seeds=seeds)
            result["B0_ablation"] = {"baseline": experiment["selected_B0"],
                "difference": main_h["mean_discovery_rate"] - b0_result["mean_discovery_rate"],
                "ci": result["ci"] if baseline == experiment["selected_B0"] else paired_bootstrap(
                    test, panel_rows, b0_spec, h, repetitions=repetitions,
                    seed=config["audit"]["bootstrap_seed"], fraction=fraction, random_seeds=seeds)}
    # Common structure resampling across family episodes preserves covariance.
    rng = np.random.default_rng(config["audit"]["bootstrap_seed"])
    mean_differences = []
    for _ in range(repetitions):
        indices = rng.integers(0, len(test), len(test))
        differences = []
        for fs, b, h in bootstrap_jobs:
            ss, pp, (bb, hh) = resample(test, panel_rows, (b, h), indices)
            differences.append(evaluate_spec(ss, pp, hh, fraction=fraction, families=fs, seeds=seeds)["mean_discovery_rate"]
                               - evaluate_spec(ss, pp, bb, fraction=fraction, families=fs, seeds=seeds)["mean_discovery_rate"])
        mean_differences.append(np.mean(differences))
    report["h2_average"] = {"difference": float(np.mean([r["primary_difference"] for r in report["h2"].values()])),
                             "ci95": np.quantile(mean_differences, [.025, .975]).tolist(),
                             "scope": "secondary; only the three prespecified families; common group resampling"}
    report["cost_accounting"] = {
        "source_scan_s_all_partitions": sum(common_call_cost(r) for r in source_rows),
        "exhaustive_variant_s_all_partitions": sum(common_call_cost(r) for r in panel_rows),
        "source_feature_s_all_partitions": sum(sum(r.get("feature_costs", {}).get(k, 0) for k in ("prompt_s", "answer_s")) for r in source_rows),
        "note": "Research collected complete panels. Simulated audit savings are not money saved during data collection."}
    from collections import Counter
    report["diagnostics"] = {"screened_originals_by_split": dict(Counter(r["split"] for r in source_rows)),
        "original_error_types": dict(Counter(r.get("error_type") or "correct" for r in source_rows)),
        "test_variant_error_types": dict(Counter(r.get("error_type") or "correct" for r in panel_rows if r["split"] == "test")),
        "test_error_fraction_by_family": {f: float(np.mean([not r["correct"] for r in panel_rows if r["split"] == "test" and r["family"] == f])) for f in FAMILIES}}
    return report
