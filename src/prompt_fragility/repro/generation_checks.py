"""Unchanged feature/confidence checks from the final study collector."""
import math
import time
from prompt_fragility import inference as legacy
def cached_confidence_reference(engine, row):
    """Independently teacher-force saved tokens; never sample a new response."""
    torch = engine.torch
    parsed = legacy.parse_with_policy(row["response"], truncated=row["truncated"],
                                      policy=row["answer_readout"])
    if parsed["answer"] is None:
        raise ValueError("A readable saved label is required")
    ids = row["generated_token_ids"]
    ends = [len(engine._decode(ids[:i+1])) for i in range(len(ids))]
    covering = [i for i, (a, b) in enumerate(zip([0]+ends[:-1], ends))
                if a < parsed["span"][1] and b > parsed["span"][0]]
    first, last = min(covering), max(covering)
    lead = row["response"][len(engine._decode(ids[:first])):parsed["span"][0]]
    trail = engine._decode(ids[:last+1])[parsed["span"][1]:]
    choices = [engine.tokenizer.encode(lead+s+trail, add_special_tokens=False) for s in ("YES", "NO")]
    if first != last or not all(len(x) == 1 for x in choices):
        raise ValueError("Cached confidence verification requires single-token alternatives")
    inputs = engine._inputs(row["prompt"])
    n = inputs["input_ids"].shape[1]
    started = time.perf_counter()
    with torch.inference_mode():
        result = engine.model(**inputs, use_cache=True, logits_to_keep=1, return_dict=True)
        for index in range(first):
            if time.monotonic() + 5 >= getattr(engine, "deadline", math.inf):
                raise TimeoutError("Budget interrupted confidence verification before answer checkpoint")
            result = engine.model(input_ids=torch.tensor([[ids[index]]], device=engine.device),
                attention_mask=torch.ones((1, n+index+1), dtype=torch.long, device=engine.device),
                past_key_values=result.past_key_values, use_cache=True, logits_to_keep=1, return_dict=True)
        logits = result.logits[0, -1].float()
        logs = [float(torch.log_softmax(logits, -1)[x[0]].item()) for x in choices]
        probability = float(torch.softmax(torch.tensor(logs, dtype=torch.float64), 0)[0])
        answer_logprob = float(torch.log_softmax(logits, -1)[ids[first]])
        label_logits = [float(logits[x[0]]) for x in choices]
    engine._sync()
    return {"record_id": row["record_id"], "first": first, "last": last,
        "label_logits": label_logits, "yes_probability": probability,
        "stored_yes_probability": row["observables"]["yes_probability"],
        "absolute_difference": abs(probability-row["observables"]["yes_probability"]),
        "answer_logprob": answer_logprob, "stored_answer_logprob": row["observables"]["answer_logprob"],
        "replay_s": time.perf_counter()-started, "new_sampled_answers": 0}


def cached_check_matches(row, check, atol=1e-3, rtol=1e-3):
    import numpy as np
    alignment = row.get("token_alignment") or {}
    return bool(check.get("record_id") == row["record_id"]
        and check.get("new_sampled_answers") == 0
        and check.get("first") == alignment.get("label_generated_start")
        and check.get("last") == alignment.get("label_generated_end")
        and row.get("observables", {}).get("confidence_missing") == 0
        and np.isclose(check["yes_probability"], row["observables"]["yes_probability"], atol=atol, rtol=rtol)
        and np.isclose(check["answer_logprob"], row["observables"]["answer_logprob"], atol=atol, rtol=rtol))


def verify_main_direct(engine, row, features):
    from prompt_fragility.paired_pilot import verify_direct
    full = verify_direct(engine, row, features)
    if (full["status"] != "failed" or not full.get("alignment_ok")
            or not full.get("features_ok") or full.get("confidence_ok")):
        return full
    check = cached_confidence_reference(engine, row)
    passed = cached_check_matches(row, check, full["atol"], full["rtol"])
    return {**full, "status": "passed" if passed else "failed", "confidence_ok": passed,
        "confidence_reference": "independent_incremental_saved_tokens",
        "full_forward_check": full, "cached_reference": check,
        "reference_yes_probability": check["yes_probability"],
        "reference_label_logits": check["label_logits"],
        "yes_probability_abs_difference": check["absolute_difference"]}
