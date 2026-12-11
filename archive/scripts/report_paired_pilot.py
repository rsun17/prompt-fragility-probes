"""Create a local English report from the fixed 20-case paired pilot."""
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np

from prompt_fragility.io import read_json, read_jsonl, write_json, file_digest
from prompt_fragility.paired_pilot import ARMS, inputs, completed_prefix


def arm_metrics(rows, arm):
    valid = [r for r in rows if r["answer"] is not None]
    correct = [r for r in rows if r["correct"]]
    bare = [r for r in rows if not r["truncated"] and r["response"].strip() in ("YES", "NO")]
    if arm == "answer_only_128":
        compliant = [r for r in valid if r["response"].strip() in ("Answer: YES", "Answer: NO")]
    else:
        compliant = [r for r in valid if r["response"].rsplit("Answer:",1)[0].strip()]
    generation = sum(r["elapsed_s"] for r in rows)
    feature = sum(r["feature_costs"][k] for r in rows for k in ("prompt_s","answer_s"))
    common = sum(r["feature_costs"][k] for r in rows for k in ("confidence_s","overhead_s"))
    both_labels = all(any(r["gold"] == label for r in correct) for label in ("YES","NO"))
    return {"records":len(rows),"complete_valid":len(valid),"strict_correct":len(correct),
        "format_compliant_candidates":len(compliant), "truncated":sum(r["truncated"] for r in rows),
        "format_invalid_not_truncated":sum(r["answer"] is None and not r["truncated"] for r in rows),
        "valid_wrong":sum(r["answer"] is not None and not r["correct"] for r in rows),
        "bare_label_diagnostic":{"count":len(bare),"content_matches_gold":sum(r["response"].strip()==r["gold"] for r in bare),
            "predicted_label_counts":{label:sum(r["response"].strip()==label for r in bare) for label in ("YES","NO")},
            "correct_by_gold":{label:{"correct":sum(r["response"].strip()==r["gold"] for r in bare if r["gold"]==label),
                "total":sum(r["gold"]==label for r in bare)} for label in ("YES","NO")},
            "scope":"post-hoc content diagnostic only; not parser-valid, eligible, or a selected protocol"},
        "correct_by_gold":{label:{"correct":sum(r["correct"] for r in rows if r["gold"]==label),
            "total":sum(r["gold"]==label for r in rows)} for label in ("YES","NO")},
        "generation_total_s":generation,"generation_mean_s":generation/len(rows),
        "generation_median_s":float(np.median([r["elapsed_s"] for r in rows])),
        "feature_total_s":feature,"common_processing_total_s":common,
        "all_measured_inference_s":generation+feature+common,
        "seconds_per_eligible_original":(generation+feature+common)/len(correct) if correct else None,
        "output_tokens_total":sum(r["output_tokens"] for r in rows),
        "output_tokens_mean":float(np.mean([r["output_tokens"] for r in rows])),
        "valid_confidence_records":sum(r["observables"]["confidence_missing"]==0 for r in rows),
        "development_gate_pass":len(valid)>=18 and len(compliant)>=18 and len(correct)>=10 and both_labels,
        "compliance_note":"Nonempty explanation prefix is a format candidate; inspect text before declaring compliance."}


def build(root):
    root=Path(root)
    spec,configs,records,rows=inputs(root)
    if completed_prefix(spec["schedule"],rows)!=40:
        raise ValueError("Report requires all 40 planned original generations")
    metrics={arm:arm_metrics(values,arm) for arm,values in rows.items()}
    a,b=list(ARMS)
    pairs=[]
    for index,(ra,rb) in enumerate(zip(rows[a],rows[b]),1):
        assert ra["source_id"]==rb["source_id"]
        pairs.append({"case":index,"source_id":ra["source_id"],"gold":ra["gold"],
            "A_answer":ra["answer"],"A_correct":ra["correct"],"A_error":ra["error_type"],
            "A_text":ra["response"],"A_tokens":ra["output_tokens"],"A_generation_s":ra["elapsed_s"],
            "B_answer":rb["answer"],"B_correct":rb["correct"],"B_error":rb["error_type"],
            "B_tokens":rb["output_tokens"],"B_generation_s":rb["elapsed_s"]})
    passed=[arm for arm in ARMS if metrics[arm]["development_gate_pass"]]
    selected=None
    if len(passed)==1:
        selected=passed[0]
    elif len(passed)==2:
        ca,cb=(metrics[x]["seconds_per_eligible_original"] for x in (a,b))
        selected=min(ARMS,key=lambda arm:metrics[arm]["seconds_per_eligible_original"])
        if metrics[b]["strict_correct"]>=metrics[a]["strict_correct"] and cb<=1.1*ca:
            selected=b
    sessions=[read_json(p) for p in sorted(root.glob("session_from_*.json"))]
    snapshots=[x for s in sessions for x in s["memory_samples"]]
    result={"status":"paired_development_complete","independent_structures":20,"generations":40,
        "metrics":metrics,"selected_protocol":selected,
        "paired_correctness":{"both":sum(p["A_correct"] and p["B_correct"] for p in pairs),
            "A_only":sum(p["A_correct"] and not p["B_correct"] for p in pairs),
            "B_only":sum(not p["A_correct"] and p["B_correct"] for p in pairs),
            "neither":sum(not p["A_correct"] and not p["B_correct"] for p in pairs)},
        "measured_paired_session_wall_s":sum(s["invocation_wall_s"] for s in sessions),
        "shared_model_load_s":sum(s["model_load_s"] for s in sessions),
        "maximum_sampled_mps_driver_bytes":max(s["mps_driver_allocated_bytes"] for s in snapshots),
        "maximum_sampled_mps_tensor_bytes":max(s["mps_tensor_allocated_bytes"] for s in snapshots),
        "maximum_process_lifetime_rss_bytes":max(s["process_max_rss_bytes"] for s in snapshots),
        "memory_scope":"GPU values are post-record snapshots, not measured peaks; unified-memory counters overlap and must not be added.",
        "next_decision":"No confirmation or main run. Revise response protocol in development." if selected is None else "Complete selected-protocol verification, then seek confirmation-stage decision.",
        "uploads":0,"rewrite_responses":0,"confirmation_responses":0,
        "source_sha256":{arm:file_digest(root/arm/"responses.jsonl") for arm in ARMS}}
    check_path=root/"direct_forward_checks.json"
    if check_path.exists():
        checked=read_json(check_path)
        result["direct_forward_validation"]={"passed":checked["passed"],"labels_verified":checked["labels_verified"],
            "valid_records_checked":sum(x["status"]=="passed" for x in checked["checks"]),
            "failed_records":sum(x["status"]=="failed" for x in checked["checks"])}
    if (root/'first_token_diagnostic.json').exists():
        first=read_json(root/'first_token_diagnostic.json')
        result['first_token_validation']={'passed':first['passed'],'records':len(first['checks']),
            'new_generations':first['new_generations'],'scope':first['scope']}
    write_json(root/"summary.json",result)
    with (root/"paired_results.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(pairs[0]));writer.writeheader();writer.writerows(pairs)
    def display(value):
        return "not defined (zero eligible originals)" if value is None else f"{value:.3f}"
    lines=["# M5 Pro paired response-protocol pilot", "", "Ruihan Sun | November 14, 2026 (America/Chicago)","",
        "The fixed 20-case development comparison completed locally with 40 original generations. The protocols differ in both response instruction and output ceiling. This is a development measurement, not an H1/H2 result or a causal test of explanations.","",
        "## Results under the prespecified parser","", "| Measurement | Answer-only / 128 | Explanation / 512 |", "|---|---:|---:|"]
    for label,key in [("Complete valid final answers","complete_valid"),("Solver-correct and parser-valid","strict_correct"),
        ("Truncated","truncated"),("Other invalid formatting","format_invalid_not_truncated"),("Valid but logically wrong","valid_wrong"),
        ("Confidence available","valid_confidence_records")]:
        lines.append(f"| {label} | {metrics[a][key]} / 20 | {metrics[b][key]} / 20 |")
    for label,key in [("Mean output tokens","output_tokens_mean"),("Mean generation seconds","generation_mean_s"),
        ("Total generation seconds","generation_total_s"),("Total prompt/answer feature seconds","feature_total_s"),
        ("Total common processing seconds","common_processing_total_s"),("Seconds per eligible original, including features","seconds_per_eligible_original")]:
        lines.append(f"| {label} | {display(metrics[a][key])} | {display(metrics[b][key])} |")
    lines += ["","The correctness denominator is all 20 originals. Missing-format and truncated outputs are failures under the frozen operational definition; their counts must not be presented as logical-answer accuracy.","",
        "| Gold label | Answer-only correct | Explanation correct |","|---|---:|---:|"]
    for label in ("YES","NO"):
        x,y=metrics[a]["correct_by_gold"][label],metrics[b]["correct_by_gold"][label]
        lines.append(f"| {label} | {x['correct']} / {x['total']} | {y['correct']} / {y['total']} |")
    bare=metrics[a]["bare_label_diagnostic"]
    lines += ["",f"Answer-only emitted a bare YES or NO in {bare['count']} cases; {bare['content_matches_gold']} of those labels match the solver. The bare predictions contain {bare['predicted_label_counts']['YES']} YES and {bare['predicted_label_counts']['NO']} NO labels. This post-hoc diagnostic does not satisfy the required `Answer:` prefix and does not retroactively change eligibility, parsing, feature positions or confidence scores. The dataset has 14 NO and six YES labels; always predicting NO would match 14/20 labels. If all predictions are NO, matching 70% of labels provides no improvement over that constant baseline and cannot satisfy correct-answer coverage for both labels, even under a relaxed parser.","",
        "## Decision","",result["next_decision"],"",
        f"Passing arms under the declared development gate: {', '.join(passed) if passed else 'none'}. The gate requires at least 18 valid and compliant outputs, at least ten correct originals, and correct cases for both gold labels. The 80 confirmation cases remain unused.","",
        "If neither arm passes, repeat/resume validation of a selected protocol is deferred because no protocol was selected. The first four pairs and remaining sixteen were run in separate processes with immutable prefix validation. That checkpoint continuation is not the separate same-case repeatability test.","",
        "### Recommended next development step (not executed)","",
        "Retain a short explanation as the next candidate and test a more explicit output instruction on these same 20 development structures: at most three short sentences, no Markdown or LaTeX, and a final standalone `Answer: YES` or `Answer: NO` line, initially keeping the 512-token ceiling. This is a new development revision, not a protocol selected by the original comparison. Recheck validity, both-label correctness, token positions and cost before freezing anything for the unused 80 cases. If truncation persists, evaluate a separately declared ceiling change rather than assuming 512 or 1024 must suffice.","",
        "Simply accepting bare labels cannot remedy an always-NO answer-only policy. Any relaxed parser analysis remains diagnostic for this completed run. Do not pool revised-protocol results into these arms or claim that the revised prompt has already improved accuracy.","",
        "## Measurement and provenance","",
        "Qwen/Qwen2.5-3B-Instruct revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`; FP16; greedy decoding; eager attention; batch size one; MPS on Apple M5 Pro with 48 GB unified memory, 18 CPU cores and 20 GPU cores. CPU fallback and MPS fast math were disabled. Inference ran offline after the public model download. No project files were uploaded.","",
        "Valid-label logits and prompt/answer hidden states are checked against a separate full forward pass. Invalid outputs retain marked-missing confidence and fallback features and do not satisfy the answer-state validity gate. Exact evidence is in `direct_forward_checks.json` and the per-arm runtime/response/feature files.","",
        "The post-run first-token diagnostic separately forwards all 20 answer-only prompts without a KV cache and compares the most likely first token to the recorded generation. It does not generate new answers or change eligibility. This checks the observed generation path on MPS and does not establish equivalence to CUDA or CPU. The implementation suite passed 101 tests before model collection.","",
        f"Measured paired-session wall time: {result['measured_paired_session_wall_s']:.3f} seconds, including {result['shared_model_load_s']:.3f} seconds of shared model loading. It excludes download, code development/tests, separate direct-forward validation and pauses between sessions. One-time setup and warmup are recorded separately in the session/runtime artifacts. Timings are specific to this run; no cross-hardware speed claim is made.","",
        f"Maximum sampled MPS driver allocation: {result['maximum_sampled_mps_driver_bytes']/2**30:.3f} GiB. Maximum sampled MPS tensor allocation: {result['maximum_sampled_mps_tensor_bytes']/2**30:.3f} GiB. These post-record samples are not peak GPU measurements. Host maximum RSS and unified-memory counters overlap; do not add them.","",
        "The standalone truth-table checker agrees on both 260-record manifests. Logical ASTs, labels and structural identities are unchanged. This is technical agreement, not a new manual-review attestation. All 100 historical pilot structures remain excluded from main.","",
        "## Local artifacts","",
        "- `summary.json`: metrics, gate decision and source hashes.",
        "- `paired_results.csv`: one row per structure with paired outcomes and timing.",
        "- `paired_spec.json`, `paired_ledger.json`: frozen configuration identities and counterbalanced order.",
        "- Per-arm directories: manifests, configurations, saved responses, features and environment/runtime metadata.",
        "- `preflight_review.json`, `direct_forward_checks.json`: independent-forward checks.",
        "- `checker_validation.json`, `download.json`, `session_from_*.json`: validation and setup/resource records.",""]
    lines += ["- `first_token_diagnostic.json`: independent no-cache first-token check.",
        "- `source_snapshot/`: local source copy and hashes for this run; use its `src` as PYTHONPATH if later development changes the working implementation.",""]
    (root/"REPORT.md").write_text("\n".join(lines))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run",required=True)
    print(json.dumps(build(p.parse_args().run),indent=2))
