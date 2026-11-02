"""Five reproducible stages with explicit data provenance and integrity checks."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import sys
from .io import assert_same_run, file_digest, load_config, read_json, read_jsonl, write_json, write_jsonl


def analysis_code_hash():
    from .io import digest
    root = Path(__file__).parent
    return digest({name: file_digest(root/name) for name in ("learning.py", "pipeline.py", "audit.py", "controls.py")})


def generate(config, run, exclude=None):
    from .generate import make_manifest, validate_manifest
    run = Path(run)
    assert_same_run(config, run)
    if config["dataset"]["phase"] == "main" and exclude is None:
        raise ValueError("Main generation requires --exclude pilot/manifest.jsonl")
    excluded = read_jsonl(exclude) if exclude else []
    if exclude and not excluded:
        raise ValueError("Pilot exclusion manifest must not be empty")
    if excluded and any(r["split"] != "pilot" for r in excluded):
        raise ValueError("Exclusion manifest must belong to pilot")
    excluded_ids = {r["structure_id"] for r in excluded}
    records = make_manifest(config, exclude_structures=excluded_ids)
    path = run / "manifest.jsonl"
    if path.exists() and read_jsonl(path) != records:
        raise ValueError("Refusing to replace a different immutable manifest")
    write_jsonl(path, records)
    result = validate_manifest(records)
    result.update(manifest_sha256=file_digest(path), excluded_structures=len(excluded_ids),
                  exclusion_manifest_sha256=file_digest(exclude) if exclude else None)
    write_json(run / "manifest_validation.json", result)
    return result


def infer(config, run, backend, manifest_sha256=None, max_records=None):
    from .validation import load_verified_manifest
    from .inference import run_inference
    run = Path(run)
    if backend == "hf":
        records, verification = load_verified_manifest(run / "manifest.jsonl", manifest_sha256)
    elif config["dataset"]["phase"] != "smoke":
        raise ValueError("Fixture backend is restricted to smoke configuration")
    else:
        records = read_jsonl(run / "manifest.jsonl")
    assert_same_run(config, run)
    if backend == "hf":
        write_json(run / "manifest_verification.json", verification)
    return run_inference(config, records, run,
                         backend=backend, max_records=max_records)


def responses(config, run):
    from .inference import validate_saved_responses
    rows = validate_saved_responses(config, read_jsonl(Path(run) / "manifest.jsonl"), run)
    if not rows or any(r["config_hash"] != config["config_hash"] for r in rows):
        raise ValueError("Response/config provenance mismatch")
    if len({r["record_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate response record")
    if len({r["synthetic"] for r in rows}) != 1:
        raise ValueError("Cannot mix fixture and empirical records")
    if rows[0]["synthetic"] and config["dataset"]["phase"] != "smoke":
        raise ValueError("Synthetic data are not scientific evidence")
    if config["dataset"]["phase"] == "main":
        from .inference import _quotas
        for split, needed in _quotas(config).items():
            actual = sum(r["family"] == "original" and r["correct"] and r["split"] == split for r in rows)
            if actual != needed:
                raise ValueError(f"Main source quota incomplete for {split}: {actual}/{needed}; report feasibility before analysis")
    return [r for r in rows if r["family"] == "original"], [r for r in rows if r["family"] != "original"]


def fit(config, run):
    from .learning import fit_predict
    from .pipeline import learning_utility, freeze_ranking_costs
    if config["dataset"]["phase"] == "pilot":
        raise ValueError("Pilot is for feasibility, never probe-win-driven difficulty selection")
    run = Path(run)
    source, panel = responses(config, run)
    result = fit_predict(config, source, panel, feature_dir=run, utility=learning_utility(config))
    freeze_ranking_costs(result, source, panel, tuple(config["audit"]["random_seeds"]))
    result["config_hash"] = config["config_hash"]
    result["analysis_code_hash"] = analysis_code_hash()
    result["responses_sha256"] = file_digest(run / "responses.jsonl")
    result["manifest_sha256"] = file_digest(run / "manifest.jsonl")
    write_json(run / "fitted.json", result)
    return {"selected_B0": result["h1"]["selected_B0"], "training_cost_s": result["training_cost_s"]}


def audit(config, run):
    from .pipeline import run_audit
    run = Path(run)
    result = read_json(run / "fitted.json")
    if (result["config_hash"] != config["config_hash"]
            or result.get("analysis_code_hash") != analysis_code_hash()
            or result["responses_sha256"] != file_digest(run / "responses.jsonl")
            or result["manifest_sha256"] != file_digest(run / "manifest.jsonl")):
        raise ValueError("Stale fitted artifact: rerun fit on the frozen inputs")
    source, panel = responses(config, run)
    report = run_audit(config, source, panel, result)
    report["runtime_metadata"] = read_json(run / "runtime.json")
    report["cost_accounting"]["startup_s"] = report["runtime_metadata"].get("startup_s", 0)
    report["cost_accounting"]["total_inference_invocation_wall_s"] = report["runtime_metadata"].get("total_invocation_wall_s")
    if (run / "cloud_setup.json").exists():
        report["cost_accounting"]["public_weight_download_s"] = read_json(run / "cloud_setup.json").get("download_wall_s")
    report["responses_sha256"] = result["responses_sha256"]
    write_json(run / "audit.json", report)
    return {"status": report["status"], "h1_ci": report["h1"]["ci"]}


def pilot_summary(config, run, hourly_rate=None):
    from .audit import FAMILIES
    from .budget import recommend_allocation
    import numpy as np
    run = Path(run)
    source, panel = responses(config, run)
    if config["dataset"]["phase"] != "pilot" or any(r["synthetic"] for r in source + panel):
        raise ValueError("Allocation requires a real, separate pilot")
    expected = {r["record_id"] for r in read_jsonl(run / "manifest.jsonl") if r["family"] == "original"}
    if {r["record_id"] for r in source} != expected:
        raise ValueError("Pilot original screening is incomplete")
    passing = [r for r in source if r["correct"]]
    from .audit import panel_index
    groups = panel_index(passing, panel)
    if not passing:
        raise ValueError("No source-correct pilot cases; revise feasibility before expanding")
    def common(row):
        c = row.get("feature_costs", {})
        return row["elapsed_s"] + c.get("overhead_s", 0) + c.get("confidence_s", 0)
    failures = [any(not r["correct"] for r in groups[s["source_id"]]) for s in passing]
    result = {"screened": len(source), "passed": len(passing), "pass_rate": len(passing)/len(source),
              "any_failure_rate": float(np.mean(failures)), "positive_groups": sum(failures),
              "negative_groups": len(failures)-sum(failures),
              "family_failure_rate": {f: float(np.mean([any(not r["correct"] for r in groups[s["source_id"]] if r["family"] == f) for s in passing])) for f in FAMILIES},
              "screening_s": float(np.mean([common(s) for s in source])),
              "panel_s": float(np.mean([sum(common(r) for r in rows) for rows in groups.values()])),
              "feature_s": float(np.mean([sum(s.get("feature_costs", {}).get(k, 0) for k in ("prompt_s", "answer_s")) for s in source])),
              "responses_sha256": file_digest(run / "responses.jsonl"),
              "ready_for_scientific_review": bool(0 < sum(failures) < len(failures)),
              "sample_cap_feasibility_warning": "Observed pass rate below 0.5; expected N cannot be reached within 2N" if len(passing)/len(source) < .5 else "Pass rate is only an estimate; split quotas can still underfill",
              "decision": "Human feasibility review required; no automatic main run"}
    if hourly_rate is not None:
        runtime = read_json(run / "runtime.json") if (run / "runtime.json").exists() else {}
        result["allocation"] = recommend_allocation(screening_s=result["screening_s"], panel_s=result["panel_s"],
            feature_s=result["feature_s"], gpu_hourly_usd=hourly_rate,
            runtime_overhead_s=float(runtime.get("startup_s", 0)))
    write_json(run / "pilot_summary.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["generate", "validate", "infer", "fit", "audit", "report", "demo", "pilot-summary", "control"])
    parser.add_argument("--config", default="configs/smoke.json")
    parser.add_argument("--run", default="runs/smoke")
    parser.add_argument("--exclude")
    parser.add_argument("--backend", choices=["fixture", "hf"], default="fixture")
    parser.add_argument("--manifest-sha256", help="Expected digest from the locally verified upload manifest")
    parser.add_argument("--max-records", type=int)
    parser.add_argument("--hourly-rate", type=float)
    parser.add_argument("--control-kind", choices=["label_permutation", "feature_shuffle"], default="label_permutation")
    args = parser.parse_args(argv)
    config, run = load_config(args.config), Path(args.run)
    try:
        if args.command == "generate":
            result = generate(config, run, args.exclude)
        elif args.command == "validate":
            from .generate import validate_manifest
            result = validate_manifest(read_jsonl(run / "manifest.jsonl"))
        elif args.command == "infer":
            result = infer(config, run, args.backend, args.manifest_sha256, args.max_records)
        elif args.command == "fit":
            result = fit(config, run)
        elif args.command == "audit":
            result = audit(config, run)
        elif args.command == "pilot-summary":
            result = pilot_summary(config, run, args.hourly_rate)
        elif args.command == "control":
            if config["dataset"]["phase"] == "pilot":
                raise ValueError("Pilot difficulty cannot be tuned against probe or control results")
            from .controls import run_control
            from .pipeline import learning_utility, run_audit, freeze_ranking_costs
            from .report import create_report
            source, panel = responses(config, run)
            fitted = run_control(config, source, panel, run, learning_utility(config),
                                 kind=args.control_kind, seed=config["learning"]["seed"] + 2)
            freeze_ranking_costs(fitted, source, panel, tuple(config["audit"]["random_seeds"]))
            destination = run / "controls" / args.control_kind
            fitted["config_hash"] = config["config_hash"]
            fitted["analysis_code_hash"] = analysis_code_hash()
            fitted["responses_sha256"] = file_digest(run / "responses.jsonl")
            write_json(destination / "fitted.json", fitted)
            control_report = run_audit(config, source, panel, fitted)
            control_report["analysis_role"] = "negative_control"
            control_report["control"] = fitted["control"]
            control_report["status"] = "NEGATIVE CONTROL - " + control_report["status"]
            write_json(destination / "audit.json", control_report)
            result = create_report(control_report, destination / "report")
        elif args.command == "report":
            from .report import create_report
            create_report(read_json(run / "audit.json"), run / "report")
            result = {"report": str(run / "report" / "report.md")}
        else:
            if config["dataset"]["phase"] != "smoke":
                raise ValueError("Demo must use smoke phase")
            generate(config, run)
            infer(config, run, "fixture")
            fit(config, run)
            result = audit(config, run)
            from .report import create_report
            create_report(read_json(run / "audit.json"), run / "report")
        print(json.dumps(result, indent=2, default=str))
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
