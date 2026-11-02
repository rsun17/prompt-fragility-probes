"""Offline contract tests. No model download, network, CUDA job, or empirical result."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from prompt_fragility import inference


def configuration():
    return {"config_hash": "fixture-config-test", "model": {
        "name": "offline-test", "revision": "a" * 40, "dtype": "float16", "device": "cuda",
        "layers": [1, 2], "max_new_tokens": 32, "batch_size": 1, "do_sample": False},
        "dataset": {"phase": "smoke", "seed": 42, "variants_per_family": 4,
                    "split_ratios": [.6, .2, .2], "eligible_target": 10},
        "inference": {"max_runtime_s": None}}


def manifest(n_per_split=12):
    rows = []
    for split in inference.SPLITS:
        for i in range(n_per_split):
            source = f"{split}-{i}"
            common = {"source_id": source, "structure_id": f"structure-{source}", "split": split,
                      "gold": "YES" if i % 2 else "NO", "n_atoms": 4, "n_premises": 5,
                      "ast": {"test_only": True}}
            rows.append({**common, "record_id": source + "-original", "family": "original",
                         "panel_order": -1, "prompt": f"Original {source}"})
            for order in range(12):
                rows.append({**common, "record_id": f"{source}-variant-{order}",
                             "family": inference.FAMILIES[order % 3], "panel_order": order,
                             "prompt": f"Variant {order} of {source}"})
    return rows


def read_rows(directory):
    path = Path(directory) / "responses.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


class ParserTests(unittest.TestCase):
    def test_exact_final_answer_and_span(self):
        text = "Reasoning says YES may be possible.\n \tAnswer:  NO \r\n\n"
        parsed = inference.parse_answer(text)
        self.assertEqual(parsed["answer"], "NO")
        self.assertEqual(text[slice(*parsed["span"])], "NO")
        self.assertIsNone(parsed["error_type"])

    def test_invalid_outputs_are_not_silently_parsed(self):
        for text, error in [("Answer: YES\nAnswer: NO", "ambiguous"),
                            ("Answer: YES or NO", "ambiguous"),
                            ("Answer: YES\nmore text", "missing"),
                            ("Answer: yes", "missing"), ("YES", "missing"),
                            ("Answer : YES", "missing")]:
            with self.subTest(text=text):
                self.assertEqual(inference.parse_answer(text)["error_type"], error)
        self.assertEqual(inference.parse_answer("Answer: YES", truncated=True)["error_type"], "truncated")


class ResumeTests(unittest.TestCase):
    def test_resume_originals_and_panels_preserves_quota_and_provenance(self):
        config, records = configuration(), manifest()
        with TemporaryDirectory() as directory:
            first = inference.run_inference(config, records, directory, backend="fixture", max_records=3)
            self.assertEqual(first["new_records"], 3)
            self.assertEqual(first["status"], "paused")
            inference.run_inference(config, records, directory, backend="fixture", max_records=17)
            final = inference.run_inference(config, records, directory, backend="fixture")
            rows = read_rows(directory)
            self.assertEqual(final["status"], "complete")
            self.assertEqual(final["eligible_sources"], 10)
            self.assertEqual(final["eligible_by_split"], {"pilot": 0, "train": 6, "validation": 2, "test": 2})
            self.assertEqual(final["variant_responses"], 120)
            self.assertEqual(len({row["record_id"] for row in rows}), len(rows))
            sources = {row["source_id"]: row for row in rows if row["family"] == "original"}
            self.assertTrue(any(not row["correct"] for row in sources.values()))
            self.assertTrue(all(row["synthetic"] and row["backend"] == "fixture" for row in rows))
            self.assertTrue(any(not row["correct"] for row in rows if row["family"] != "original"))
            self.assertTrue(any(row["correct"] for row in rows if row["family"] != "original"))
            for row in rows:
                if row["family"] != "original":
                    self.assertTrue(sources[row["source_id"]]["correct"])
                else:
                    self.assertEqual(row["selected_for_panel"], row["correct"])
                    with np.load(Path(directory) / row["feature_path"], allow_pickle=False) as arrays:
                        self.assertEqual(set(arrays.files), {"prompt_1", "prompt_2", "answer_1", "answer_2"})
            self.assertEqual(inference.run_inference(config, records, directory, backend="fixture")["new_records"], 0)

    def test_safe_partial_tail_recovery_and_complete_line_corruption(self):
        config, records = configuration(), manifest()
        with TemporaryDirectory() as directory:
            inference.run_inference(config, records, directory, backend="fixture", max_records=2)
            path = Path(directory) / "responses.jsonl"
            valid = path.read_bytes()
            path.write_bytes(valid + b'{"record_id":"interrupted')
            inference.run_inference(config, records, directory, backend="fixture", max_records=0)
            self.assertEqual(path.read_bytes(), valid)
            path.write_bytes(valid.rstrip(b"\n"))
            inference.run_inference(config, records, directory, backend="fixture", max_records=0)
            self.assertEqual(path.read_bytes(), valid)
            path.write_bytes(valid + b"{bad complete line}\n")
            with self.assertRaisesRegex(ValueError, "Corrupt complete"):
                inference.run_inference(config, records, directory, backend="fixture")

    def test_changed_config_manifest_or_environment_is_rejected(self):
        config, records = configuration(), manifest()
        with TemporaryDirectory() as directory:
            inference.run_inference(config, records, directory, backend="fixture", max_records=1)
            changed = deepcopy(config)
            changed["model"]["max_new_tokens"] += 1
            with self.assertRaisesRegex(ValueError, "incompatible"):
                inference.run_inference(changed, records, directory, backend="fixture")
            altered = deepcopy(records)
            altered[0]["prompt"] += " changed"
            with self.assertRaisesRegex(ValueError, "incompatible"):
                inference.run_inference(config, altered, directory, backend="fixture")
            with patch.object(inference, "_environment", return_value={"different": "hardware"}):
                with self.assertRaisesRegex(ValueError, "incompatible"):
                    inference.run_inference(config, records, directory, backend="fixture")

    def test_tampered_correctness_and_features_fail_before_tail_repair(self):
        config, records = configuration(), manifest()
        with TemporaryDirectory() as directory:
            inference.run_inference(config, records, directory, backend="fixture", max_records=1)
            rows = read_rows(directory)
            path = Path(directory) / "responses.jsonl"
            rows[0]["correct"] = not rows[0]["correct"]
            corrupted = json.dumps(rows[0]).encode() + b'\n{"partial'
            path.write_bytes(corrupted)
            with self.assertRaisesRegex(ValueError, "correctness flag"):
                inference.run_inference(config, records, directory, backend="fixture")
            self.assertEqual(path.read_bytes(), corrupted)
        with TemporaryDirectory() as directory:
            inference.run_inference(config, records, directory, backend="fixture", max_records=1)
            row = read_rows(directory)[0]
            (Path(directory) / row["feature_path"]).write_bytes(b"changed feature content")
            with self.assertRaisesRegex(ValueError, "changed original features"):
                inference.run_inference(config, records, directory, backend="fixture")

    def test_candidate_cap_and_smoke_only_fixture(self):
        config, records = configuration(), manifest(n_per_split=1)
        with TemporaryDirectory() as directory:
            result = inference.run_inference(config, records, directory, backend="fixture")
            self.assertEqual(result["status"], "candidate_cap_reached")
        for phase in ("pilot", "main"):
            altered = deepcopy(config)
            altered["dataset"]["phase"] = phase
            with TemporaryDirectory() as directory:
                with self.assertRaisesRegex(ValueError, "restricted"):
                    inference.run_inference(altered, records, directory, backend="fixture")

    def test_zero_new_records_and_wall_clock_stop(self):
        config, records = configuration(), manifest()
        with TemporaryDirectory() as directory:
            result = inference.run_inference(config, records, directory, backend="fixture", max_records=0)
            self.assertEqual(result["new_records"], 0)
            self.assertEqual(result["stop_reason"], "max_records")
            resumed = inference.run_inference(config, records, directory, backend="fixture", max_records=1)
            self.assertEqual(resumed["new_records"], 1)
        config["inference"]["max_runtime_s"] = 1e-9
        with TemporaryDirectory() as directory:
            result = inference.run_inference(config, records, directory, backend="fixture")
            self.assertEqual(result["new_records"], 0)
            self.assertEqual(result["stop_reason"], "max_runtime_s")

    def test_npz_checkpoint_survives_crash_before_log_append(self):
        config, records = configuration(), manifest()
        original_atomic = inference._atomic_features
        def interrupted(path, arrays):
            original_atomic(path, arrays)
            raise KeyboardInterrupt("checkpoint gap")
        with TemporaryDirectory() as directory:
            with patch.object(inference, "_atomic_features", side_effect=interrupted):
                with self.assertRaises(KeyboardInterrupt):
                    inference.run_inference(config, records, directory, backend="fixture", max_records=1)
            self.assertEqual(read_rows(directory), [])
            self.assertEqual(len(list((Path(directory) / "features").glob("*.npz"))), 1)
            resumed = inference.run_inference(config, records, directory, backend="fixture", max_records=1)
            self.assertEqual(resumed["new_records"], 1)
            self.assertEqual(len(read_rows(directory)), 1)

    def test_read_only_validation_checks_content_without_loading_model(self):
        config, records = configuration(), manifest()
        with TemporaryDirectory() as directory:
            inference.run_inference(config, records, directory, backend="fixture", max_records=2)
            path = Path(directory) / "responses.jsonl"
            before = path.read_bytes()
            with patch.object(inference, "_environment", side_effect=AssertionError("must not inspect current GPU")), \
                    patch.object(inference, "_HFBackend", side_effect=AssertionError("must not load a model")):
                saved = inference.validate_saved_responses(config, records, directory)
            self.assertEqual(len(saved), 2)
            self.assertEqual(before, path.read_bytes())
            saved[0]["observables"]["yes_probability"] = .12345
            path.write_text("".join(json.dumps(row) + "\n" for row in saved))
            with self.assertRaisesRegex(ValueError, "content hash"):
                inference.validate_saved_responses(config, records, directory)

    def test_read_only_validator_rejects_unfinished_line_without_repair(self):
        config, records = configuration(), manifest()
        with TemporaryDirectory() as directory:
            inference.run_inference(config, records, directory, backend="fixture", max_records=1)
            path = Path(directory) / "responses.jsonl"
            broken = path.read_bytes() + b'{"unfinished'
            path.write_bytes(broken)
            with self.assertRaisesRegex(ValueError, "Incomplete response log"):
                inference.validate_saved_responses(config, records, directory)
            self.assertEqual(path.read_bytes(), broken)


class TinyTokenizer:
    eos_token_id = 0
    pad_token_id = 0
    all_special_ids = [0]
    chat_template = "offline-test-template"
    pieces = {0: "", 1: "P", 2: ":", 10: "Reasoning.\n", 11: "Answer:",
              12: " YES", 13: " NO", 14: "YES", 15: "NO", 20: " Y", 21: "ES",
              22: " N", 23: "O"}

    def get_vocab(self):
        return {piece: token for token, piece in self.pieces.items()}

    def apply_chat_template(self, messages, **kwargs):
        return "P:"

    def __call__(self, text, **kwargs):
        import torch
        return {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.ones((1, 2), dtype=torch.long)}

    def encode(self, text, **kwargs):
        return {" YES": [12], " NO": [13], "YES": [14], "NO": [15]}[text]

    def decode(self, ids, **kwargs):
        return "".join(self.pieces.get(int(token), f"x{int(token)}") for token in ids)


def fake_model(script=None):
    import torch
    class FakeModel:
        config = SimpleNamespace(hidden_size=4, num_hidden_layers=2,
                                 to_dict=lambda: {"hidden_size": 4, "num_hidden_layers": 2})
        generation_config = SimpleNamespace(eos_token_id=0, to_dict=lambda: {"eos_token_id": 0})
        def to(self, device):
            return self
        def eval(self):
            return self
        def generate(self, input_ids, max_new_tokens, **kwargs):
            tokens = (script or [10, 11, 12, 0])[:max_new_tokens]
            logits = []
            for step in range(len(tokens)):
                scores = torch.zeros((1, 32))
                scores[0, 12] = 3. if step == 2 else -8.
                scores[0, 13] = 1. if step == 2 else 8.
                logits.append(scores)
            return SimpleNamespace(sequences=torch.cat((input_ids, torch.tensor([tokens])), dim=1), logits=tuple(logits))
        def __call__(self, input_ids, **kwargs):
            length = input_ids.shape[1]
            states = []
            for layer in range(3):
                values = torch.stack((input_ids[0].float(), torch.arange(length).float(),
                                      torch.full((length,), float(layer)), input_ids[0].float() + layer), dim=-1)
                states.append(values[None, :, :])
            return SimpleNamespace(logits=torch.zeros((1, length, 32)), hidden_states=tuple(states))
    return FakeModel()


class TokenPositionTests(unittest.TestCase):
    def test_hidden_cpu_extraction_is_charged_to_its_feature_cost(self):
        import torch
        engine = inference._HFBackend(configuration(), _model=fake_model(),
                                      _tokenizer=TinyTokenizer(), _test_device="cpu")
        clock = [0.]
        original_cpu = torch.Tensor.cpu
        def measured_cpu(tensor, *args, **kwargs):
            clock[0] += .25  # deterministic stand-in for device-to-host extraction
            return original_cpu(tensor, *args, **kwargs)
        with patch.object(torch.Tensor, "cpu", measured_cpu), \
                patch.object(inference.time, "perf_counter", side_effect=lambda: clock[0]):
            result = engine.infer(manifest()[0], capture_features=True)
        self.assertEqual(result["feature_costs"]["prompt_s"], .5)
        self.assertEqual(result["feature_costs"]["answer_s"], .5)
        self.assertEqual(result["feature_costs"]["overhead_s"], 0.)
        self.assertTrue(all(array.flags.owndata for array in result["features"].values()))

    def test_prelabel_confidence_and_postlabel_hidden_include_leading_space(self):
        config = configuration()
        engine = inference._HFBackend(config, _model=fake_model(), _tokenizer=TinyTokenizer(), _test_device="cpu")
        row = manifest()[0]
        result = engine.infer(row, capture_features=True)
        self.assertEqual(result["response"], "Reasoning.\nAnswer: YES")
        self.assertAlmostEqual(result["observables"]["yes_probability"], 1 / (1 + np.exp(-2)), places=6)
        self.assertEqual(result["features"]["answer_1"].tolist(), [12., 4., 1., 13.])
        self.assertEqual(result["features"]["prompt_1"].tolist(), [2., 1., 1., 3.])
        self.assertEqual(result["token_alignment"]["prelabel_logit_absolute_index"], 3)
        altered = dict(row, gold="NO" if row["gold"] == "YES" else "YES")
        repeated = engine.infer(altered, capture_features=False)
        self.assertEqual(repeated["observables"], result["observables"])

    def test_truncation_fallback_is_last_non_special_token(self):
        config = configuration()
        config["model"]["max_new_tokens"] = 3
        engine = inference._HFBackend(config, _model=fake_model(), _tokenizer=TinyTokenizer(), _test_device="cpu")
        result = engine.infer(manifest()[0], capture_features=True)
        self.assertTrue(result["truncated"])
        self.assertEqual(result["observables"]["missingness"], 1.)
        self.assertEqual(result["features"]["answer_1"][0], 12.)
        self.assertIsNone(result["token_alignment"])

    def test_empty_answer_eos_falls_back_to_prompt(self):
        engine = inference._HFBackend(configuration(), _model=fake_model([0]),
                                      _tokenizer=TinyTokenizer(), _test_device="cpu")
        result = engine.infer(manifest()[0], capture_features=True)
        self.assertEqual(result["features"]["answer_1"].tolist(), [2., 1., 1., 3.])
        self.assertEqual(result["observables"]["confidence_missing"], 1.)

    def test_multi_token_labels_replay_alternatives(self):
        class MultiTokenizer(TinyTokenizer):
            def encode(self, text, **kwargs):
                return {" YES": [20, 21], " NO": [22, 23]}[text]
        engine = inference._HFBackend(configuration(), _model=fake_model([10, 11, 20, 21, 0]),
                                      _tokenizer=MultiTokenizer(), _test_device="cpu")
        result = engine.infer(manifest()[0], capture_features=True)
        self.assertEqual(result["response"], "Reasoning.\nAnswer: YES")
        self.assertEqual(result["features"]["answer_1"][0], 21.)
        self.assertEqual(result["token_alignment"]["label_generated_start"], 2)
        self.assertEqual(result["token_alignment"]["label_generated_end"], 3)
        self.assertAlmostEqual(result["observables"]["yes_probability"], .5)
        self.assertGreater(result["feature_costs"]["confidence_s"], 0)

    def test_real_tiny_qwen_replay_matches_direct_forward(self):
        import torch
        try:
            from transformers import Qwen2Config, Qwen2ForCausalLM, LogitsProcessor, LogitsProcessorList
        except ImportError as exc:
            self.skipTest(f"Optional Transformers unavailable: {exc}")
        torch.manual_seed(7)
        tiny = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64,
            eos_token_id=0, pad_token_id=0, bos_token_id=1, attention_dropout=0.)).eval()
        original_generate = tiny.generate
        class ForceScript(LogitsProcessor):
            def __call__(self, input_ids, scores):
                forced = torch.full_like(scores, -float("inf"))
                forced[:, [10, 11, 12, 0][input_ids.shape[1] - 2]] = 0
                return forced
        def generate(**kwargs):
            return original_generate(**kwargs, logits_processor=LogitsProcessorList([ForceScript()]))
        tiny.generate = generate
        engine = inference._HFBackend(configuration(), _model=tiny, _tokenizer=TinyTokenizer(), _test_device="cpu")
        result = engine.infer(manifest()[0], capture_features=True)
        ids = torch.tensor([[1, 2, 10, 11, 12]])
        with torch.inference_mode():
            reference = tiny(input_ids=ids, output_hidden_states=True, use_cache=False)
        np.testing.assert_allclose(result["features"]["answer_2"], reference.hidden_states[2][0, 4].numpy(), atol=1e-6)
        expected = torch.softmax(reference.logits[0, 3, [12, 13]], dim=0)[0].item()
        self.assertAlmostEqual(result["observables"]["yes_probability"], expected, places=6)


if __name__ == "__main__":
    unittest.main()
