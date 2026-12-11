"""Answer rules, raw text positions, saved scores, and legacy compatibility."""
from copy import deepcopy
import json

import pytest

from prompt_fragility import inference
from prompt_fragility.answer_readout import NORMALIZED, parse_normalized
from test_inference import configuration, manifest, TinyTokenizer, fake_model


@pytest.mark.parametrize("field", [
    "Answer: YES", " \tAnswer \t:  YES \t", "**Answer: YES**", "__Answer: YES__",
    "Answer: **YES**", "Answer: __YES__", "**Answer:** YES", "__Answer:__ YES",
    "**Answer**: YES", "__Answer__: YES", "**Answer:** __YES__",
])
@pytest.mark.parametrize("position", ["first", "middle", "last"])
def test_whitelist_preserves_original_span(field, position):
    for label in ("YES", "NO"):
        field_text = field.replace("YES", label)
        parts = {"first": [field_text, "Explanation follows."],
                 "middle": ["Earlier reasoning.", field_text, "More reasoning."],
                 "last": ["Earlier reasoning.", field_text]}[position]
        text = "\r\n".join(parts) + "\r\n\r\n"
        parsed = parse_normalized(text)
        assert parsed["answer"] == label
        assert text[slice(*parsed["span"])] == label
        assert parse_normalized(text, truncated=True)["error_type"] == "truncated"


@pytest.mark.parametrize("text,error", [
    ("YES", "missing"), ("NO", "missing"), ("Answer: yes", "missing"),
    ("Answer: YES.", "missing"), ("Answer: YES because it follows", "missing"),
    ("The Answer: YES", "missing"), ("*Answer: YES*", "missing"),
    ("**Answer: YES__", "missing"), ("Answer: **YES", "missing"),
    ('"Answer: YES"', "missing"), ("`Answer: YES`", "missing"),
    ("> Answer: YES", "missing"), ("```text\nAnswer: YES\n```", "missing"),
    ("~~~\nAnswer: NO\n~~~", "missing"), ("Answer: YES or NO", "ambiguous"),
    ("Answer: __YES__ or __NO__", "ambiguous"),
    ("Answer: YES\nAnswer: YES", "ambiguous"),
    ("**Answer: YES**\nAnswer: NO", "ambiguous"),
    ("> Answer: NO\nAnswer: YES", "ambiguous"),
    ("Answer: MAYBE\nAnswer: YES", "ambiguous"),
])
def test_rejections(text, error):
    assert parse_normalized(text) == {"answer": None, "error_type": error, "span": None}


def test_closed_code_block_does_not_hide_real_answer():
    assert parse_normalized("```\nSome code\n```\nAnswer: NO")["answer"] == "NO"


def test_strict_parser_keeps_original_behavior():
    for text in ("**Answer: YES**", "Answer : NO", "Answer: YES\nExplanation."):
        assert inference.parse_answer(text)["answer"] is None
        assert parse_normalized(text)["answer"] is not None
    assert inference.readout_policy(configuration()) == inference.STRICT
    with pytest.raises(ValueError, match="Unknown"):
        inference.parse_with_policy("Answer: NO", policy="future_rule")


def test_normalized_feature_uses_actual_label_before_trailing_explanation():
    class StyledTokenizer(TinyTokenizer):
        pieces = {**TinyTokenizer.pieces, 24: "**Answer:**", 25: "\nLater text."}
    config = configuration()
    config["inference"]["answer_readout"] = NORMALIZED
    engine = inference._HFBackend(config, _model=fake_model([24, 12, 25, 0]),
                                  _tokenizer=StyledTokenizer(), _test_device="cpu")
    result = engine.infer(manifest()[0], capture_features=True)
    assert result["response"] == "**Answer:** YES\nLater text."
    assert result["token_alignment"]["label_generated_start"] == 1
    assert result["token_alignment"]["answer_feature_absolute_index"] == 3
    assert result["features"]["answer_1"].tolist() == [12., 3., 1., 13.]
    assert result["observables"]["confidence_missing"] == 0.


def test_saved_dual_scores_and_resume_reject_rule_change(tmp_path):
    config, records = configuration(), manifest()
    config["inference"]["answer_readout"] = NORMALIZED
    inference.run_inference(config, records, tmp_path, backend="fixture", max_records=2, originals_only=True)
    rows = inference.validate_saved_responses(config, records, tmp_path)
    assert len(rows) == 2 and all(r["answer_readout"] == NORMALIZED for r in rows)
    assert all(r["readouts"][NORMALIZED]["correct"] == r["correct"] for r in rows)
    assert inference.run_inference(config, records, tmp_path, backend="fixture", max_records=0,
                                   originals_only=True)["new_records"] == 0
    changed = deepcopy(config)
    changed["inference"]["answer_readout"] = inference.STRICT
    with pytest.raises(ValueError, match="incompatible"):
        inference.run_inference(changed, records, tmp_path, backend="fixture", originals_only=True)
    rows[0]["readouts"][inference.STRICT]["correct"] = not rows[0]["correct"]
    rows[0]["response_digest"] = inference._digest({k:v for k,v in rows[0].items() if k != "response_digest"})
    (tmp_path / "responses.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    with pytest.raises(ValueError, match="dual readouts"):
        inference.validate_saved_responses(config, records, tmp_path)
