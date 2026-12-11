"""MPS selection, paired scheduling, and immutable response-format contracts."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
import json
import os

import pytest

from prompt_fragility import inference
from prompt_fragility.generate import make_manifest, validate_manifest, with_response_format, RESPONSE_INSTRUCTIONS
from prompt_fragility.paired_pilot import schedule, completed_prefix
from test_inference import configuration, manifest, fake_model, TinyTokenizer


def test_mps_sync_and_cpu_fallback_guard():
    import torch
    engine = inference._HFBackend(configuration(),_model=fake_model(),_tokenizer=TinyTokenizer(),_test_device="cpu")
    engine.device = "mps"
    with patch.object(torch.mps,"synchronize") as sync:
        value, elapsed = engine._timed(lambda: 17)
        assert value == 17 and elapsed >= 0 and sync.call_count == 2
    with patch.object(torch.backends.mps,"is_available",return_value=True), patch.dict(os.environ,{"PYTORCH_ENABLE_MPS_FALLBACK":"1"}):
        with pytest.raises(RuntimeError,match="fallback"):
            inference._require_device(torch,"mps")
    with patch.object(torch.backends.mps,"is_available",return_value=False):
        with pytest.raises(RuntimeError,match="unavailable"):
            inference._require_device(torch,"mps")


def test_per_request_limit_does_not_mutate_loaded_model_default():
    engine = inference._HFBackend(configuration(),_model=fake_model(),_tokenizer=TinyTokenizer(),_test_device="cpu")
    short = engine.infer(manifest()[0],True,max_new_tokens=3)
    normal = engine.infer(manifest()[0],True)
    assert short["truncated"] and not normal["truncated"]
    assert normal["response"] == "Reasoning.\nAnswer: YES"
    assert engine.max_new_tokens == configuration()["model"]["max_new_tokens"]


def test_original_only_scope_cannot_accidentally_generate_panels_or_change_on_resume():
    config, records = configuration(), manifest()
    with TemporaryDirectory() as folder:
        result = inference.run_inference(config,records,folder,backend="fixture",originals_only=True)
        assert result["status"] == "originals_complete" and result["variant_responses"] == 0
        rows = inference.validate_saved_responses(config,records,folder)
        assert rows and all(r["family"] == "original" for r in rows)
        with pytest.raises(ValueError,match="incompatible"):
            inference.run_inference(config,records,folder,backend="fixture",originals_only=False)


@pytest.mark.parametrize("response_format", ["answer_only", "bounded_explanation"])
def test_response_format_preserves_ast_and_group_identity_and_rejects_mixed_panels(response_format):
    config = json.loads(Path("configs/pilot.json").read_text())
    config["dataset"]["candidates"] = 3
    legacy = make_manifest(config)
    changed = with_response_format(legacy,response_format)
    assert validate_manifest(changed)
    for before,after in zip(legacy,changed):
        assert {k:v for k,v in before.items() if k != "prompt"} == {k:v for k,v in after.items() if k not in ("prompt","response_format")}
        assert after["prompt"] == before["prompt"].replace(RESPONSE_INSTRUCTIONS["explanation"],RESPONSE_INSTRUCTIONS[response_format])
    assert [r["prompt"] for r in with_response_format(changed,"explanation")] == [r["prompt"] for r in legacy]
    changed[1] = legacy[1]
    with pytest.raises(ValueError,match="format"):
        validate_manifest(changed)


def test_counterbalanced_prefix_resume_never_skips_a_pair_member():
    steps = schedule(["one","two"])
    assert [s["arm"] for s in steps] == ["answer_only_128","explanation_512","explanation_512","answer_only_128"]
    rows = {"answer_only_128":[{"record_id":"one:original"}],"explanation_512":[]}
    assert completed_prefix(steps,rows) == 1
    rows["answer_only_128"].append({"record_id":"two:original"})
    with pytest.raises(ValueError,match="prefix"):
        completed_prefix(steps,rows)
