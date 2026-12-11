"""Local signed-study analysis with an explicit freeze before test evaluation."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import importlib.util
import inspect
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
from joblib.externals import cloudpickle
from scipy.stats import spearmanr

from prompt_fragility.io import digest, file_digest, read_json, read_jsonl, write_json
from prompt_fragility.learning import _Features
from prompt_fragility.signed_main import learner_features, measurement_diagnostics
from prompt_fragility.stochastic_design import estimate_targets, paired_mse_interval, FAMILIES
from prompt_fragility.stochastic_learning import fit_signed, fit_h2, permute_training_targets, stability_diagnostic

REPO = Path(__file__).resolve().parents[2]
RUN = REPO / "runs/signed_main_120_2026-11-22"
LOCAL = Path(__file__).resolve().parent


def driver():
    spec = importlib.util.spec_from_file_location("signed_collection_driver", REPO / "scripts/run_signed_main.py")
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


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


def primary_inputs(root):
    d = driver(); package, config, schedule = d.inputs(root)
    rows = d.validated_rows(root, schedule, config)
    if len(rows) != 3960:
        raise ValueError("Complete fixed main panel required before any fitted model")
    d.verify_resume(root, package["package_hash"])
    return d, package, config, schedule, rows


def freeze(root=RUN):
    root = Path(root); d, package, config, schedule, rows = primary_inputs(root)
    result_dir = root / "analysis"
    receipt_path = result_dir / "predictions_frozen.json"
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        verify_freeze(root, receipt)
        return {"status": "already_frozen", "main_responses_sha256": receipt["main_responses_sha256"]}
    checks = read_json(LOCAL / "PROGRAM_CHECKS.json")
    if not checks["passed"] or checks["analysis_code_sha256"] != file_digest(Path(__file__)):
        raise ValueError("Analysis code must pass its offline checks before fitting")
    # Construct train/validation targets separately. No test measurement target
    # is calculated, summarized or passed to fitting in this stage.
    targets = {}
    for split in ("train", "validation"):
        targets[split] = estimate_targets([r for r in schedule if r["split"] == split],
                                         [r for r in rows if r["split"] == split], 4)
    pool = read_jsonl(root / "pool.jsonl")
    features = feature_view(learner_features(pool, rows))
    result_dir.mkdir(exist_ok=True)
    attempt = result_dir / f"freeze_attempt_{len(list(result_dir.glob('freeze_attempt_*')))+1:03d}"
    attempt.mkdir()
    started = time.perf_counter()
    bundles = {"H1": attach_cache(fit_signed(config, features, targets["train"], targets["validation"], root))}
    h2 = fit_h2(config, features, targets["train"], targets["validation"], root)
    bundles.update({"H2_"+family: attach_cache(bundle) for family, bundle in h2.items()})
    protocol = read_json(LOCAL / "ANALYSIS_PROTOCOL.json")
    permuted = permute_training_targets(targets["train"], protocol["negative_control"]["seed"])
    bundles["negative_control"] = attach_cache(fit_signed(config, features, permuted, targets["validation"], root))
    predictions = {name: frozen_predictions(bundle) for name, bundle in bundles.items()}
    selection = {name: bundle["selection"] for name, bundle in bundles.items()}
    write_json(attempt / "predictions.json", predictions)
    write_json(attempt / "selection.json", selection)
    write_json(attempt / "train_validation_targets.json", targets)
    shutil.copyfile(Path(__file__), attempt / "analysis_source.py")
    shutil.copyfile(LOCAL / "ANALYSIS_PROTOCOL.json", attempt / "analysis_protocol.json")
    with (attempt / "fitted_models.pkl").open("wb") as stream:
        cloudpickle.dump(bundles, stream); stream.flush(); os.fsync(stream.fileno())
    files = {str(p.relative_to(result_dir)): file_digest(p) for p in attempt.iterdir() if p.is_file()}
    receipt = {"package_hash": package["package_hash"], "selection_frozen": True,
        "main_responses_sha256": file_digest(root / "responses.jsonl"),
        "test_outcomes_used_for_selection": False, "stability_answers_seen": 0,
        "files": files, "models_file": str((attempt/"fitted_models.pkl").relative_to(result_dir)),
        "predictions_file": str((attempt/"predictions.json").relative_to(result_dir)),
        "selection_file": str((attempt/"selection.json").relative_to(result_dir)),
        "analysis_code_sha256": file_digest(Path(__file__)), "analysis_protocol_sha256": file_digest(LOCAL/"ANALYSIS_PROTOCOL.json"),
        "fit_wall_s": time.perf_counter()-started,
        "scope": "Fixed H1, exploratory H2 and one diagnostic training-label permutation control. Test measurement labels were not constructed for selection."}
    write_json(receipt_path, receipt)
    return {"status": "predictors_frozen", "fit_wall_s": receipt["fit_wall_s"],
            "test_outcomes_used_for_selection": False, "primary_baseline": selection["H1"]["selected_baseline"]}


def verify_freeze(root, receipt):
    d = driver(); package, _, _ = d.inputs(root)
    if (receipt["package_hash"] != package["package_hash"] or not receipt["selection_frozen"]
            or receipt["test_outcomes_used_for_selection"] is not False
            or file_digest(Path(root)/"responses.jsonl") != receipt["main_responses_sha256"]
            or file_digest(Path(__file__)) != receipt["analysis_code_sha256"]):
        raise ValueError("Frozen analysis or main data changed")
    d.verify_files(Path(root)/"analysis", receipt["files"])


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


def evaluate(root=RUN):
    root=Path(root); d, package, config, schedule, rows = primary_inputs(root)
    receipt=read_json(root/"analysis/predictions_frozen.json"); verify_freeze(root, receipt)
    if (root/"analysis/results.json").exists():
        raise ValueError("Preserve existing final results; do not repeat unplanned analyses")
    _, _, stability_schedule=d.inputs(root,"stability")
    extras=d.validated_rows(root/"stability",stability_schedule,config)
    if len(extras)!=40:raise ValueError("Complete all prespecified stability answers before final report")
    predictions=read_json(root/"analysis"/receipt["predictions_file"])
    with (root/"analysis"/receipt["models_file"]).open("rb") as stream:bundles=cloudpickle.load(stream)
    if any(frozen_predictions(bundle)!=predictions[name] for name,bundle in bundles.items()):
        raise ValueError("Serialized fixed predictors disagree with sealed primary predictions")
    diagnostic=measurement_diagnostics(schedule, rows)
    targets=diagnostic["targets"]; test=[t for t in targets if t["split"]=="test"]
    seed=config["evaluation"]["bootstrap_seed"]; reps=config["evaluation"]["bootstrap_repetitions"]
    h1=paired_from_predictions(predictions["H1"],test,seed=seed,repetitions=reps)
    h2={f:paired_from_predictions(predictions["H2_"+f],test,(f,),seed,reps) for f in FAMILIES}
    combined_h2=interval_of_differences([h2[f]["per_group_improvement"] for f in FAMILIES],seed=seed,repetitions=reps)
    control=paired_from_predictions(predictions["negative_control"],test,seed=seed,repetitions=reps)
    pool=read_jsonl(root/"pool.jsonl")
    extra_features=learner_features(pool,extras)
    for row in extra_features:row["feature_path"]="stability/"+row["feature_path"]
    bundle=add_stability_inputs(bundles["H1"],extra_features,root,config["model"]["layers"])
    stability=stability_diagnostic(bundle,test)
    # Group/family estimates remain diagnostics; no filtering on these values.
    by_partition={split:noise_uncertainty([t for t in targets if t["split"]==split],seed=seed,repetitions=reps)
                  for split in ("train","validation","test")}
    family_effect={f:{"mean_decline":float(np.mean([t["family_delta"][f] for t in targets])),
                       "test_mean_decline":float(np.mean([t["family_delta"][f] for t in test]))} for f in FAMILIES}
    measurement_rows=[r for r in rows if r["role"]=="measurement"]
    primary_by_id={r['source_id']:r for r in rows if r['role']=='feature'}
    input_by_id={r['source_id']:r for r in pool if r['family']=='original'}
    test_cases=[]
    for sid,y,b,a,gain in zip(h1['source_ids'],h1['targets'],h1['baseline_predictions'],
                              h1['augmented_predictions'],h1['per_group_improvement']):
        source=input_by_id[sid];feature=primary_by_id[sid]
        measured=[r for r in measurement_rows if r['source_id']==sid]
        test_cases.append({'source_id':sid,'structure_id':source['structure_id'],
            'generation_mode':source['generation_mode'],'n_atoms':source['n_atoms'],'n_premises':source['n_premises'],
            'feature_readable':feature['answer'] is not None,'feature_correct':feature['correct'],
            'measurement_output_failure_rate':sum(r['answer'] is None for r in measured)/len(measured),
            'measured_delta':y,'baseline_prediction':b,'augmented_prediction':a,'paired_mse_improvement':gain})
    subgroups={}
    for field in ('generation_mode','feature_readable','feature_correct'):
        subgroups[field]={}
        for value in sorted({r[field] for r in test_cases},key=str):
            selected=[r for r in test_cases if r[field]==value]
            subgroups[field][str(value)]={'groups':len(selected),'mean_paired_mse_improvement':float(np.mean(
                [r['paired_mse_improvement'] for r in selected])), 'role':'descriptive_only; no subgroup significance claim'}
    result={"author":"Ruihan Sun","package_hash":package["package_hash"],"H1":h1,"H2":h2,"H2_joint":combined_h2,
        "negative_control":control,"negative_control_scope":"One training-only label permutation; diagnostic, not a calibrated permutation p value.",
        "selection":read_json(root/"analysis"/receipt["selection_file"]),"measurement":diagnostic,
        "measurement_uncertainty":noise_uncertainty(targets,seed=seed,repetitions=reps),"partition_uncertainty":by_partition,
        "family_effect":family_effect,"stability":stability,"test_case_diagnostics":test_cases,"test_subgroups":subgroups,
        "answer_counts":{"main":answer_counts(rows),"feature":answer_counts([r for r in rows if r["role"]=="feature"]),
                         "measurement":answer_counts(measurement_rows),"stability":answer_counts(extras)},
        "measurement_counts_by_family":{f:answer_counts([r for r in measurement_rows if r["family"]==f]) for f in ("original",*FAMILIES)},
        "strict_measurement_correct":sum(r["readouts"]["strict_final_v1"]["correct"] for r in measurement_rows),
        "mean_signed_decline":float(np.mean([t["delta"] for t in targets])),
        "opposing_family_direction_groups":sum(min(t["family_delta"].values())<0<max(t["family_delta"].values()) for t in targets),
        "main_responses_sha256":file_digest(root/"responses.jsonl"),"stability_responses_sha256":file_digest(root/"stability/responses.jsonl"),
        "frozen_model_file_unchanged":file_digest(root/"analysis"/receipt["models_file"])==receipt["files"][receipt["models_file"]],
        "uploads":0,"limitations":["One model and controlled finite rewrite pools.","36 independent test structures; limited power for small improvements.",
          "Intervals condition on the fitted models and finite measurement procedure, not all retraining outcomes.",
          "Signed mean changes can cancel; noisy maxima can exaggerate worst-family effects.",
          "Formatting failures and truncation are part of the declared correctness outcome.","Eight-extra-answer comparator deferred."]}
    write_json(root/"analysis/results.json",result)
    make_figures(root,result)
    return {"status":"analysis_complete","H1":{k:h1[k] for k in ("paired_mse_improvement","interval_95","interpretation")},
            "stability_groups":stability["groups"]}


def make_figures(root,result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    directory=Path(root)/"analysis/figures";directory.mkdir(exist_ok=True)
    h1=result["H1"]
    fig,ax=plt.subplots(figsize=(6.5,4.5),layout="constrained")
    for label,key,color in (("Baseline","baseline_predictions","#467599"),("Baseline + hidden state","augmented_predictions","#c56b35")):
        ax.scatter(h1["targets"],h1[key],label=label,alpha=.75,color=color)
    bounds=[min(h1["targets"]+h1["baseline_predictions"]+h1["augmented_predictions"]),max(h1["targets"]+h1["baseline_predictions"]+h1["augmented_predictions"])]
    ax.plot(bounds,bounds,color="gray",linestyle="--",linewidth=1)
    ax.set(xlabel="Measured signed accuracy decline",ylabel="Predicted decline",title="Held-out structures: primary single-response comparison")
    ax.legend()
    for ext in ("png","pdf"):fig.savefig(directory/f"heldout_predictions.{ext}",dpi=180)
    plt.close(fig)
    summaries=[("H1: all families",h1)]+[("H2: "+f,result["H2"][f]) for f in FAMILIES]
    fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
    for i,(name,r) in enumerate(summaries):
        value=r["paired_mse_improvement"];lo,hi=r["interval_95"]
        ax.plot([lo,hi],[i,i],color="#467599",linewidth=2);ax.scatter([value],[i],color="#c56b35",zorder=3)
    ax.axvline(0,color="gray",linestyle="--",linewidth=1)
    ax.set(yticks=range(len(summaries)),yticklabels=[x[0] for x in summaries],xlabel="Paired MSE improvement (positive favors hidden states)",title="Structure-group bootstrap 95% intervals; H2 exploratory")
    ax.invert_yaxis()
    for ext in ("png","pdf"):fig.savefig(directory/f"paired_improvement.{ext}",dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4),layout="constrained")
    for name,color in (("baseline","#467599"),("augmented","#c56b35")):
        values=np.sort(result["stability"]["prediction_ranges"][name])
        ax.plot(range(1,len(values)+1),values,marker="o",markersize=3,label=name,color=color)
    ax.set(xlabel="Preselected structure (sorted within each method)",ylabel="Prediction range over three independent responses",title="Single-response prediction stability")
    ax.legend()
    for ext in ("png","pdf"):fig.savefig(directory/f"prediction_stability.{ext}",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","evaluate"));parser.add_argument("--root",type=Path,default=RUN)
    args=parser.parse_args()
    print(json.dumps(freeze(args.root) if args.stage=="freeze" else evaluate(args.root),indent=2,allow_nan=False))
