"""Local paired protocol development. No uploads, fitting, or confirmation run."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import resource
import subprocess
import time

import numpy as np

from . import inference
from .generate import validate_manifest, with_response_format
from .io import digest, file_digest, load_config, read_json, read_jsonl, write_json, write_jsonl

ARMS = {"answer_only_128": ("answer_only", 128), "explanation_512": ("explanation", 512)}
HISTORICAL_MANIFEST = "b6d374d1e550e3ac140af608de12ae4150de560ac6143942997fabda6c097fa7"
HISTORICAL_RESPONSES = "f03da4dc93728e594c971b2c50ec8113c78f94cb294cb592a73fdad8674faeda"


def code_hash():
    parent = Path(__file__).parent
    return digest({name: file_digest(parent/name) for name in (
        "paired_pilot.py", "inference.py", "generate.py", "validation.py", "io.py")})


def schedule(sources):
    arms = list(ARMS)
    return [{"case": i + 1, "arm": arm, "record_id": source + ":original"}
            for i, source in enumerate(sources)
            for arm in (arms if i % 2 == 0 else arms[::-1])]


def completed_prefix(steps, rows):
    saved = {(arm, row["record_id"]) for arm, values in rows.items() for row in values}
    expected = [(s["arm"], s["record_id"]) for s in steps]
    if saved != set(expected[:len(saved)]):
        raise ValueError("Saved arm records are not a prefix of the counterbalanced schedule")
    return len(saved)


def immutable_json(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Refusing changed prepared artifact: {path}")
    else:
        write_json(path, value)


def prepare(root, manifest, previous_responses, base_config):
    root = Path(root)
    if file_digest(manifest) != HISTORICAL_MANIFEST or file_digest(previous_responses) != HISTORICAL_RESPONSES:
        raise ValueError("Historical input differs from the prespecified 20-case pilot")
    records, previous = read_jsonl(manifest), read_jsonl(previous_responses)
    sources = [r["source_id"] for r in previous]
    if len(sources) != 20 or len(set(sources)) != 20 or any(r["family"] != "original" for r in previous):
        raise ValueError("Development selection must contain exactly 20 distinct originals")
    chosen = [r for r in records if r["source_id"] in sources]
    if [r["source_id"] for r in chosen if r["family"] == "original"] != sources:
        raise ValueError("Historical source order changed")
    source_map = {r["record_id"]: r for r in chosen}
    for row in previous:
        if any(source_map[row["record_id"]][k] != row[k] for k in ("structure_id", "gold", "prompt")):
            raise ValueError("Historical source mapping changed")
    arm_meta = {}
    for arm, (response_format, ceiling) in ARMS.items():
        folder = root/arm
        config = read_json(base_config)
        config.pop("config_hash", None)
        config["model"].update(device="mps", max_new_tokens=ceiling)
        config["dataset"].update(candidates=20, response_format=response_format)
        config["inference"].update(seed=20261114, deterministic_algorithms=False)
        config["pilot_development"] = {"arm": arm, "originals_only": True,
            "historical_responses_sha256": HISTORICAL_RESPONSES, "repeat_atol": 1e-3, "repeat_rtol": 1e-3}
        config["config_hash"] = digest(config)
        immutable_json(folder/"config.json", config)
        rewritten = with_response_format(chosen, response_format)
        validation = validate_manifest(rewritten)
        path = folder/"manifest.jsonl"
        if path.exists() and read_jsonl(path) != rewritten:
            raise ValueError("Prepared manifest changed")
        if not path.exists():
            write_jsonl(path, rewritten)
        validation["manifest_sha256"] = file_digest(path)
        immutable_json(folder/"manifest_validation.json", validation)
        arm_meta[arm] = {"manifest_sha256": file_digest(path), "config_hash": config["config_hash"]}
    spec = {"schema_version": 1, "sources": sources, "schedule": schedule(sources),
        "arms": arm_meta, "historical_manifest_sha256": HISTORICAL_MANIFEST,
        "historical_responses_sha256": HISTORICAL_RESPONSES, "code_hash": code_hash(),
        "scope": "20 original cases, two protocols; no rewrite or confirmation inference",
        "selection_rule": "18/20 valid and compliant; 10/20 correct; correct YES and NO; cost rule with 10% explanation preference",
        "atol": 1e-3, "rtol": 1e-3}
    immutable_json(root/"paired_spec.json", spec)
    return {"status": "prepared", "pairs": 20, "scheduled_generations": 40, "arms": arm_meta}


def inputs(root):
    root = Path(root)
    spec = read_json(root/"paired_spec.json")
    if spec["code_hash"] != code_hash():
        raise ValueError("Execution code changed since preparation; use a new prepared directory")
    configs, records, rows = {}, {}, {}
    for arm in ARMS:
        folder = root/arm
        configs[arm] = load_config(folder/"config.json")
        from .validation import load_verified_manifest
        records[arm], _ = load_verified_manifest(folder/"manifest.jsonl", spec["arms"][arm]["manifest_sha256"])
        if configs[arm]["config_hash"] != spec["arms"][arm]["config_hash"]:
            raise ValueError("Arm configuration changed")
        rows[arm] = inference.validate_saved_responses(configs[arm], records[arm], folder) if (folder/"runtime.json").exists() else []
    completed_prefix(spec["schedule"], rows)
    return spec, configs, records, rows


def memory_snapshot(torch):
    torch.mps.synchronize()
    return {"mps_tensor_allocated_bytes": torch.mps.current_allocated_memory(),
            "mps_driver_allocated_bytes": torch.mps.driver_allocated_memory(),
            "mps_recommended_max_bytes": torch.mps.recommended_max_memory(),
            "process_max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "scope": "MPS point sample; RSS is process lifetime maximum; not peak GPU allocation"}


def run(root, pairs):
    root = Path(root)
    if type(pairs) is not int or not 1 <= pairs <= 20:
        raise ValueError("pairs must be from 1 through 20")
    spec, configs, records, rows = inputs(root)
    count = completed_prefix(spec["schedule"], rows)
    if count >= 2*pairs:
        return {"status": "requested_prefix_complete", "records": count}
    if pairs > 4 and not (root/"preflight_review.json").exists():
        raise ValueError("Complete and review the first four pairs before continuing")
    if pairs > 4 and read_json(root/"preflight_review.json").get("passed") is not True:
        raise ValueError("Preflight technical review has not passed")
    import torch
    torch.manual_seed(20261114)
    np.random.seed(20261114)
    torch.use_deterministic_algorithms(False)
    started = time.perf_counter()
    engine = inference._HFBackend(configs[next(iter(ARMS))])
    session = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_load_s": time.perf_counter()-started, "initial_records": count,
        "ac_power": subprocess.check_output(["pmset", "-g", "batt"], text=True),
        "initial_memory": memory_snapshot(torch), "memory_samples": []}
    path = root/f"session_from_{count:02d}.json"
    write_json(path, session)
    for step in spec["schedule"][count:2*pairs]:
        arm = step["arm"]
        result = inference.run_inference(configs[arm], records[arm], root/arm, backend="hf",
            max_records=1, originals_only=True, _shared_engine=engine)
        saved = read_jsonl(root/arm/"responses.jsonl")[-1]
        if saved["record_id"] != step["record_id"] or result["new_records"] != 1:
            raise ValueError("Paired schedule failed")
        rows[arm].append(saved)
        count = completed_prefix(spec["schedule"], rows)
        memory = memory_snapshot(torch)
        session["memory_samples"].append({**step, **memory})
        session.update(completed_records=count, invocation_wall_s=time.perf_counter()-started)
        write_json(path, session)
        write_json(root/"paired_ledger.json", {"completed_records": count,
            "entries": spec["schedule"][:count], "code_hash": spec["code_hash"]})
        print(json.dumps({**step, "answer": saved["answer"], "gold": saved["gold"],
            "correct": saved["correct"], "truncated": saved["truncated"],
            "tokens": saved["output_tokens"], "generation_s": saved["elapsed_s"]}), flush=True)
    return {"status": "paired_complete" if count == 40 else "preflight_complete", "records": count}


def verify_direct(engine, row, features, atol=1e-3, rtol=1e-3):
    """Independent full-forward reference, charged outside policy inference."""
    torch = engine.torch
    parsed = inference.parse_with_policy(row["response"], truncated=row["truncated"],
                                         policy=row.get("answer_readout", inference.STRICT))
    if parsed["answer"] is None:
        return {"status": "not_applicable_invalid_output", "record_id": row["record_id"]}
    ids = row["generated_token_ids"]
    span = parsed["span"]
    # Establish the reference span from token/character overlap, independently
    # of the saved alignment indices.
    ends = [len(engine._decode(ids[:i+1])) for i in range(len(ids))]
    starts = [0]+ends[:-1]
    covering = [i for i, (a, b) in enumerate(zip(starts, ends)) if a < span[1] and b > span[0]]
    first, last = min(covering), max(covering)
    prompt = engine._inputs(row["prompt"])
    n = prompt["input_ids"].shape[1]
    seq = torch.cat([prompt["input_ids"], torch.tensor([ids[:last+1]], device=engine.device)], dim=1)
    with torch.inference_mode():
        ref = engine.model(input_ids=seq, attention_mask=torch.ones_like(seq), output_hidden_states=True,
                           use_cache=False, return_dict=True)
        prompt_ref = engine.model(**prompt, output_hidden_states=True, use_cache=False, return_dict=True)
    alignment_ok = row["token_alignment"] is not None and all(row["token_alignment"][key] == value for key, value in {
        "label_generated_start": first, "label_generated_end": last,
        "prelabel_logit_absolute_index": n+first-1, "answer_feature_absolute_index": n+last}.items())
    diffs, feature_ok = {}, True
    for layer in engine.layers:
        for kind, tensor in (("answer", ref.hidden_states[layer][0,n+last]), ("prompt", prompt_ref.hidden_states[layer][0,-1])):
            key = f"{kind}_{layer}"
            reference = tensor.float().cpu().numpy()
            diffs[key] = float(np.max(np.abs(reference-features[key])))
            feature_ok &= bool(np.allclose(reference, features[key], atol=atol, rtol=rtol))
    prefix_text = engine._decode(ids[:first])
    lead = row["response"][len(prefix_text):span[0]]
    trail = engine._decode(ids[:last+1])[span[1]:]
    alternatives = [engine.tokenizer.encode(lead+x+trail, add_special_tokens=False) for x in ("YES", "NO")]
    if not all(len(x) == 1 for x in alternatives):
        raise ValueError("Direct-check implementation requires an explicit multi-token extension")
    label_logits = ref.logits[0,n+first-1,[x[0] for x in alternatives]].float().cpu()
    probability = float(torch.softmax(label_logits, dim=0)[0])
    error = abs(probability-row["observables"]["yes_probability"])
    confidence_ok = row["observables"]["confidence_missing"] == 0 and np.isclose(
        probability,row["observables"]["yes_probability"],atol=atol,rtol=rtol)
    result = {"status": "passed" if alignment_ok and feature_ok and confidence_ok else "failed",
        "record_id": row["record_id"], "answer": row["answer"], "alignment_ok": alignment_ok,
        "features_ok": feature_ok, "confidence_ok": bool(confidence_ok), "max_abs_feature_differences": diffs,
        "reference_yes_probability": probability, "yes_probability_abs_difference": error,
        "reference_label_logits": label_logits.tolist(), "atol": atol, "rtol": rtol}
    return result


def verify(root, preflight=False):
    root = Path(root)
    spec, configs, records, rows = inputs(root)
    if preflight and completed_prefix(spec["schedule"], rows) != 8:
        raise ValueError("Preflight review requires exactly four completed pairs")
    engine = inference._HFBackend(configs[next(iter(ARMS))])
    checks = []
    for arm, values in rows.items():
        for row in values:
            with np.load(root/arm/row["feature_path"], allow_pickle=False) as features:
                checks.append({"arm": arm, **verify_direct(engine, row, features)})
    result = {"passed": not any(x["status"] == "failed" for x in checks), "checks": checks,
        "labels_verified": sorted({x["answer"] for x in checks if x["status"] == "passed"}),
        "scope": "technical valid-answer checks; does not establish arm usability or manual review"}
    if not any(x["status"] == "passed" for x in checks):
        result["passed"] = False
    write_json(root/("preflight_review.json" if preflight else "direct_forward_checks.json"), result)
    return {k:v for k,v in result.items() if k != "checks"}


def repeat(root, arm, tag, limit):
    root = Path(root)
    _, configs, records, rows = inputs(root)
    if sum(map(len,rows.values())) != 40:
        raise ValueError("Repeat subset selected after the complete paired comparison")
    good = [r for r in rows[arm] if r["correct"]]
    selected = []
    for label in ("YES", "NO"):
        subset = [r for r in good if r["gold"] == label][:2]
        if not subset:
            raise ValueError("Repeat check requires correct YES and NO cases")
        selected.extend(subset)
    selected.extend(r for r in good if r not in selected)
    sources = [r["source_id"] for r in selected[:4]]
    subset = [r for source in sources for r in records[arm] if r["source_id"] == source]
    folder = root/"repeat"/tag
    config = deepcopy(configs[arm])
    config.pop("config_hash", None)
    config["dataset"]["candidates"] = 4
    config["pilot_development"]["repeat_sources"] = sources
    config["config_hash"] = digest(config)
    immutable_json(folder/"config.json", config)
    if (folder/"manifest.jsonl").exists() and read_jsonl(folder/"manifest.jsonl") != subset:
        raise ValueError("Repeat manifest changed")
    write_jsonl(folder/"manifest.jsonl", subset)
    import torch
    torch.manual_seed(20261114)
    torch.use_deterministic_algorithms(False)
    return inference.run_inference(config, subset, folder, originals_only=True, max_records=limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "verify", "repeat"])
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--previous-responses", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.json"))
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--arm", choices=list(ARMS))
    parser.add_argument("--tag", choices=["a", "b", "resume"])
    parser.add_argument("--limit", type=int, default=4)
    args = parser.parse_args()
    if args.action == "prepare":
        result = prepare(args.run,args.manifest,args.previous_responses,args.config)
    elif args.action == "run":
        result = run(args.run,args.pairs)
    elif args.action == "verify":
        result = verify(args.run,args.preflight)
    else:
        if not args.arm or not args.tag:
            parser.error("repeat requires --arm and --tag")
        result = repeat(args.run,args.arm,args.tag,args.limit)
    print(json.dumps(result,indent=2),flush=True)


if __name__ == "__main__":
    main()
