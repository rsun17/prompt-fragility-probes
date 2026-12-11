"""Replay saved tokens without sampling or replacing a scientific answer."""
from pathlib import Path
import json
import time

from prompt_fragility.io import file_digest, read_json, read_jsonl, write_json
from prompt_fragility.execution_v2.budget import BudgetSession
from prompt_fragility.execution_v2.backend import LabelOnlyBackend
from prompt_fragility.paired_pilot import verify_direct

REPO = Path(__file__).resolve().parents[2]
RUN = REPO / "runs/signed_main_120_2026-11-22"
OUT = RUN / "confidence_recheck_2026-11-22"


def cached_reference(engine, row):
    """Teacher-force the saved prefix using the same incremental cache layout."""
    import torch
    from prompt_fragility.inference import parse_with_policy
    parsed = parse_with_policy(row["response"], truncated=row["truncated"], policy=row["answer_readout"])
    if parsed["answer"] is None:
        raise ValueError("A readable saved label is required")
    ids = row["generated_token_ids"]
    ends = [len(engine._decode(ids[:i+1])) for i in range(len(ids))]
    starts = [0] + ends[:-1]
    covering = [i for i, (a,b) in enumerate(zip(starts,ends)) if a < parsed["span"][1] and b > parsed["span"][0]]
    first, last = min(covering), max(covering)
    lead = row["response"][len(engine._decode(ids[:first])):parsed["span"][0]]
    trail = engine._decode(ids[:last+1])[parsed["span"][1]:]
    choices = [engine.tokenizer.encode(lead+s+trail,add_special_tokens=False) for s in ("YES","NO")]
    if not all(len(x)==1 for x in choices):
        raise ValueError("This diagnostic supports only single-token alternatives")
    inputs = engine._inputs(row["prompt"])
    n = inputs["input_ids"].shape[1]
    start = time.perf_counter()
    with torch.inference_mode():
        result = engine.model(**inputs, use_cache=True, logits_to_keep=1, return_dict=True)
        for index in range(first):
            result = engine.model(input_ids=torch.tensor([[ids[index]]],device=engine.device),
                attention_mask=torch.ones((1,n+index+1),dtype=torch.long,device=engine.device),
                past_key_values=result.past_key_values, use_cache=True, logits_to_keep=1,return_dict=True)
        logits = result.logits[0,-1].float()
        logs = [float(torch.log_softmax(logits,-1)[x[0]].item()) for x in choices]
        probability = float(torch.softmax(torch.tensor(logs,dtype=torch.float64),0)[0])
        label_logits = [float(logits[x[0]]) for x in choices]
        answer_logprob = float(torch.log_softmax(logits,-1)[ids[first]]) if first==last else None
    engine._sync()
    return {"record_id":row["record_id"],"first":first,"last":last,
        "label_logits":label_logits,"yes_probability":probability,
        "stored_yes_probability":row["observables"]["yes_probability"],
        "absolute_difference":abs(probability-row["observables"]["yes_probability"]),
        "answer_logprob":answer_logprob,"stored_answer_logprob":row["observables"]["answer_logprob"],
        "replay_s":time.perf_counter()-start,"new_sampled_answers":0}


def main():
    import numpy as np
    OUT.mkdir(exist_ok=False)
    before = file_digest(RUN/"responses.jsonl")
    with BudgetSession(REPO/"private_validation/study_budget_v2.json","contingency",600,
                       "signed-main diagnosis: fixed-token confidence replay; no new answers"):
        rows = read_jsonl(RUN/"responses.jsonl")
        failed = [r for r in rows if r.get("technical_check",{}).get("status")=="failed"]
        if len(failed)!=1 or failed[0]["split"]!="train":
            raise ValueError("Expected exactly the observed training-only incident")
        controls = [r for r in rows if r.get("technical_check",{}).get("status")=="passed"][:2]
        config = read_json(RUN/"config.json")
        engine = LabelOnlyBackend(config)
        checks = []
        for row in controls+[failed[0],failed[0]]:
            with np.load(RUN/row["feature_path"]) as arrays:
                full = verify_direct(engine,row,arrays)
            cached = cached_reference(engine,row)
            checks.append({"full_forward":full,"incremental_saved_token_replay":cached})
            write_json(OUT/"progress.json",checks)
            print(json.dumps(cached),flush=True)
        assert file_digest(RUN/"responses.jsonl")==before
        write_json(OUT/"DIAGNOSIS.json",{"checks":checks,"responses_sha256":before,
            "saved_answers":len(rows),"new_sampled_answers":0,"raw_responses_unchanged":True,
            "scope":"Engineering diagnosis only. No test outcomes or hypothesis estimates were examined."})


if __name__ == "__main__":
    main()
