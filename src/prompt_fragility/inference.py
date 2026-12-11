"""Serial, resumable inference; fixture output is never scientific evidence.

The production backend reads an already downloaded, commit-pinned HF snapshot.
It never downloads a model. Gold labels enter only scoring and the explicitly
synthetic fixture, never the Hugging Face model or confidence computation.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import subprocess
import tempfile
import time
from typing import Any

import numpy as np

from .answer_readout import STRICT, NORMALIZED, POLICIES, parse_normalized


FAMILIES = ("reorder", "rename", "template")
SPLITS = ("train", "validation", "test")
IDENTITY = ("record_id", "source_id", "structure_id", "split", "family", "panel_order")
SCHEMA_VERSION = 1


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    _atomic_bytes(path, _json_bytes(value) + b"\n")


def _atomic_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _atomic_features(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def parse_answer(response: str, *, truncated: bool = False) -> dict[str, Any]:
    """Require one unambiguous, uppercase answer on the final nonempty line."""
    if truncated:
        return {"answer": None, "error_type": "truncated", "span": None}
    tags = list(re.finditer(r"(?m)^[ \t]*Answer[ \t]*:[^\r\n]*", response))
    if len(tags) > 1:
        return {"answer": None, "error_type": "ambiguous", "span": None}
    if tags:
        labels = re.findall(r"\b(?:YES|NO)\b", tags[0].group())
        if len(labels) > 1:
            return {"answer": None, "error_type": "ambiguous", "span": None}
    match = re.search(r"(?:^|\n)[ \t]*Answer:[ \t]*(YES|NO)[ \t\r]*(?:\n[ \t\r]*)*\Z",
                      response)
    if match is None or len(tags) != 1:
        return {"answer": None, "error_type": "missing", "span": None}
    return {"answer": match.group(1), "error_type": None, "span": match.span(1)}


def _score(parsed: dict[str, Any], gold: str) -> tuple[bool, str | None]:
    if parsed["error_type"] is not None:
        return False, parsed["error_type"]
    correct = parsed["answer"] == gold
    return correct, None if correct else "semantic"


def readout_policy(config: dict) -> str:
    policy = config.get("inference", {}).get("answer_readout", STRICT)
    if policy not in POLICIES:
        raise ValueError(f"Unknown answer readout: {policy}")
    return policy


def parse_with_policy(response: str, *, truncated: bool = False, policy: str = STRICT) -> dict:
    if policy == STRICT:
        return parse_answer(response, truncated=truncated)
    if policy == NORMALIZED:
        return parse_normalized(response, truncated=truncated)
    raise ValueError(f"Unknown answer readout: {policy}")


def dual_readouts(response: str, truncated: bool, gold: str) -> dict:
    result = {}
    for policy in POLICIES:
        parsed = parse_with_policy(response, truncated=truncated, policy=policy)
        correct, error = _score(parsed, gold)
        result[policy] = {"answer": parsed["answer"], "correct": correct,
                          "error_type": error,
                          "span": list(parsed["span"]) if parsed["span"] is not None else None}
    return result


def _require_device(torch, device: str) -> None:
    if device in ("cuda", "cuda:0"):
        if not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA device is unavailable")
    elif device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("Requested MPS device is unavailable")
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
            raise RuntimeError("Scientific MPS timing forbids silent CPU fallback")
    else:
        raise ValueError("Scientific inference requires a single CUDA or MPS device")


def _environment(backend: str, device: str = "cuda") -> dict[str, Any]:
    packages = ["numpy"] + (["torch", "transformers", "safetensors"] if backend == "hf" else [])
    versions = {}
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    info: dict[str, Any] = {"python": platform.python_version(), "executable": sys.executable,
                            "platform": platform.platform(), "machine": platform.machine(),
                            "packages": versions}
    if backend == "hf":
        import torch
        _require_device(torch, device)
        info["device"] = device
        if device == "mps":
            info["mps"] = {
                "hardware": subprocess.check_output(
                    ["sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize", "hw.ncpu"], text=True).splitlines(),
                "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                "environment": {key: os.environ.get(key) for key in (
                    "PYTORCH_ENABLE_MPS_FALLBACK", "PYTORCH_MPS_FAST_MATH", "PYTORCH_MPS_PREFER_METAL",
                    "PYTORCH_MPS_HIGH_WATERMARK_RATIO", "PYTORCH_MPS_LOW_WATERMARK_RATIO")}}
        else:
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            info["cuda"] = {"torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                        "device_name": props.name, "total_memory": props.total_memory,
                        "capability": list(torch.cuda.get_device_capability()),
                        "uuid": str(getattr(props, "uuid", "unavailable")),
                        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
                        "cudnn_tf32": torch.backends.cudnn.allow_tf32}
    return info


def _validate_inputs(config: dict, records: list[dict], backend: str) -> tuple[list[dict], dict[str, list[dict]]]:
    readout_policy(config)
    if backend not in ("hf", "fixture"):
        raise ValueError("backend must be 'hf' or 'fixture'")
    if not config.get("config_hash") or not config.get("run_id"):
        raise ValueError("run_id and CLI-supplied config_hash are required")
    phase = config.get("dataset", {}).get("phase")
    if phase not in ("smoke", "pilot", "main"):
        raise ValueError("dataset.phase must be smoke, pilot, or main")
    if backend == "fixture" and phase != "smoke":
        raise ValueError("Synthetic fixture inference is restricted to phase='smoke'")
    model = config.get("model", {})
    if model.get("batch_size", 1) != 1:
        raise ValueError("The timed inference contract requires batch_size=1")
    if model.get("do_sample", False) is not False:
        raise ValueError("The frozen inference policy is greedy, do_sample=False")
    layers = model.get("layers", [])
    if not layers or len(layers) != len(set(layers)) or any(type(x) is not int or x < 1 for x in layers):
        raise ValueError("model.layers must be unique positive hidden-state indices")
    if type(model.get("max_new_tokens")) is not int or model["max_new_tokens"] < 1:
        raise ValueError("model.max_new_tokens must be positive")
    if backend == "hf":
        if not (model.get("id") or model.get("name")):
            raise ValueError("model.id (or model.name) is required")
        if model.get("id") and model.get("name") and model["id"] != model["name"]:
            raise ValueError("Conflicting model.id and model.name")
        if not re.fullmatch(r"[a-fA-F0-9]{40}", str(model.get("revision", ""))):
            raise ValueError("HF inference requires an exact 40-character commit revision")
        if model.get("dtype") not in ("float16", "bfloat16", "float32"):
            raise ValueError("Unsupported model dtype")
        if model.get("device") not in ("cuda", "cuda:0", "mps"):
            raise ValueError("Scientific inference requires a single CUDA or MPS device")
    by_source: dict[str, list[dict]] = {}
    ids: set[str] = set()
    for record in records:
        for field in (*IDENTITY, "prompt", "gold", "n_atoms", "n_premises"):
            if field not in record:
                raise ValueError(f"Manifest is missing {field}")
        if not isinstance(record["record_id"], str) or not record["record_id"] or record["record_id"] in ids:
            raise ValueError("Manifest record IDs must be nonempty and unique")
        ids.add(record["record_id"])
        if record["gold"] not in ("YES", "NO") or not isinstance(record["prompt"], str):
            raise ValueError("Invalid prompt or gold in manifest")
        allowed_splits = ("pilot",) if phase == "pilot" else SPLITS
        if record["split"] not in allowed_splits:
            raise ValueError("Manifest split does not match dataset phase")
        by_source.setdefault(record["source_id"], []).append(record)
    originals = []
    panels: dict[str, list[dict]] = {}
    structures = set()
    per_family = config.get("dataset", {}).get("variants_per_family", 4)
    if per_family != 4:
        raise ValueError("The frozen panel contract requires four variants per family")
    for source, group in by_source.items():
        original = [row for row in group if row["family"] == "original"]
        variants = [row for row in group if row["family"] != "original"]
        if len(original) != 1 or original[0]["panel_order"] != -1:
            raise ValueError(f"Source {source} must have exactly one original")
        original = original[0]
        if original["structure_id"] in structures:
            raise ValueError("Only one original per independent structure group is allowed")
        structures.add(original["structure_id"])
        if any(any(row[key] != original[key] for key in ("structure_id", "split", "gold")) for row in group):
            raise ValueError(f"Source {source} has inconsistent identity/split/gold")
        if len(variants) != 12 or sorted(row["panel_order"] for row in variants) != list(range(12)):
            raise ValueError(f"Source {source} needs a complete twelve-variant panel")
        if any(sum(row["family"] == family for row in variants) != 4 for family in FAMILIES):
            raise ValueError(f"Source {source} has invalid transformation families")
        if len({row["prompt"] for row in group}) != 13:
            raise ValueError(f"Source {source} has duplicate/identity renderings")
        originals.append(original)
        panels[source] = sorted(variants, key=lambda row: row["panel_order"])
    return originals, panels


def _quotas(config: dict) -> dict[str, int] | None:
    target = config.get("dataset", {}).get("eligible_target")
    if target is None:
        return None
    if type(target) is not int or target < 1:
        raise ValueError("eligible_target must be a positive integer")
    if config["dataset"]["phase"] == "pilot":
        return {"pilot": target}
    ratios = config.get("dataset", {}).get("split_ratios", [.6, .2, .2])
    if len(ratios) != 3 or any(x < 0 for x in ratios) or not math.isclose(sum(ratios), 1.0):
        raise ValueError("Invalid split_ratios")
    raw = [target * x for x in ratios]
    counts = [math.floor(x) for x in raw]
    for index in sorted(range(3), key=lambda i: (-(raw[i] - counts[i]), i))[:target - sum(counts)]:
        counts[index] += 1
    return dict(zip(SPLITS, counts))


def _read_responses(path: Path) -> tuple[list[dict], tuple[str, int] | None]:
    """Return a repair plan; do not mutate a log before its valid rows are checked."""
    if not path.exists():
        return [], None
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    rows, offset = [], 0
    repair = None
    for i, line in enumerate(lines):
        final_unterminated = i == len(lines) - 1 and not line.endswith(b"\n")
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("Response row must be an object")
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            if final_unterminated:
                repair = ("truncate", offset)
                break
            raise ValueError(f"Corrupt complete response line {i + 1}") from exc
        rows.append(row)
        offset += len(line)
        if final_unterminated:
            repair = ("newline", offset)
    return rows, repair


def _feature_path(record_id: str) -> str:
    return "features/" + hashlib.sha256(record_id.encode()).hexdigest() + ".npz"


def _validate_saved(rows: list[dict], config: dict, records: list[dict], output: Path,
                    backend: str, hidden_size: int) -> dict[str, dict]:
    manifest = {row["record_id"]: row for row in records}
    done = {}
    keys = {f"{kind}_{layer}" for kind in ("prompt", "answer") for layer in config["model"]["layers"]}
    for row in rows:
        rid = row.get("record_id")
        if rid not in manifest or rid in done:
            raise ValueError("Unknown or duplicate response record ID")
        record = manifest[rid]
        if any(row.get(key) != record[key] for key in IDENTITY):
            raise ValueError(f"Manifest identity mismatch for {rid}")
        if row.get("config_hash") != config["config_hash"] or row.get("backend") != backend:
            raise ValueError("Response configuration/backend mismatch")
        if row.get("synthetic") is not (backend == "fixture"):
            raise ValueError("Synthetic provenance mismatch")
        if row.get("prompt_hash") != _digest(record["prompt"]) or row.get("gold") != record["gold"]:
            raise ValueError("Response prompt/gold mismatch")
        if row.get("prompt") != record["prompt"]:
            raise ValueError("Saved prompt text differs from manifest")
        if not isinstance(row.get("response"), str) or type(row.get("truncated")) is not bool:
            raise ValueError("Invalid saved response/termination metadata")
        parsed = parse_with_policy(row["response"], truncated=row["truncated"], policy=readout_policy(config))
        if readout_policy(config) == NORMALIZED:
            if row.get("answer_readout") != NORMALIZED or row.get("readouts") != dual_readouts(
                    row["response"], row["truncated"], record["gold"]):
                raise ValueError("Saved dual readouts differ from the declared rules")
        correct, error_type = _score(parsed, record["gold"])
        if row.get("answer") != parsed["answer"] or row.get("correct") is not correct or row.get("error_type") != error_type:
            raise ValueError(f"Saved answer/correctness flag fails replay for {rid}")
        if record["family"] == "original" and row.get("selected_for_panel") is not correct:
            raise ValueError("Saved panel eligibility differs from source correctness")
        for value in [row.get("elapsed_s"), *row.get("feature_costs", {}).values()]:
            if not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
                raise ValueError("Invalid saved timing")
        if not isinstance(row.get("observables"), dict) or not all(
                isinstance(value, (int, float)) and math.isfinite(value) for value in row["observables"].values()):
            raise ValueError("Invalid saved observables")
        if record["family"] == "original":
            expected = _feature_path(rid)
            if row.get("feature_path") != expected:
                raise ValueError("Unexpected feature path")
            path = output / expected
            if not path.is_file() or _file_digest(path) != row.get("feature_sha256"):
                raise ValueError(f"Missing or changed original features for {rid}")
            with np.load(path, allow_pickle=False) as arrays:
                if set(arrays.files) != keys or any(arrays[key].shape != (hidden_size,) or
                        not np.issubdtype(arrays[key].dtype, np.floating) or not np.isfinite(arrays[key]).all() for key in keys):
                    raise ValueError(f"Invalid feature arrays for {rid}")
        elif row.get("feature_path") is not None:
            raise ValueError("Variant rows must not reference original feature files")
        if row.get("response_digest") != _digest({key: value for key, value in row.items() if key != "response_digest"}):
            raise ValueError(f"Saved response content hash differs for {rid}")
        done[rid] = row
    return done


def _validate_schedule(rows: list[dict], done: dict[str, dict], originals: list[dict],
                       panels: dict[str, list[dict]], quotas: dict | None) -> None:
    counts: dict[str, int] = {}
    expected, selected = [], []
    missing = False
    for record in originals:
        split = record["split"]
        if quotas is not None and counts.get(split, 0) >= quotas.get(split, 0):
            continue
        if record["record_id"] not in done:
            missing = True
            break
        expected.append(record["record_id"])
        if done[record["record_id"]]["correct"]:
            counts[split] = counts.get(split, 0) + 1
            selected.append(record["source_id"])
    if not missing:
        for source in selected:
            for record in panels[source]:
                if record["record_id"] not in done:
                    missing = True
                    break
                expected.append(record["record_id"])
            if missing:
                break
    if [row["record_id"] for row in rows] != expected:
        raise ValueError("Saved responses are not a valid prefix of the quota/eligibility schedule")


def _base_observables(record: dict, parsed: dict, input_tokens: int, output_tokens: int) -> dict[str, float]:
    return {"yes_probability": .5, "margin": 0., "entropy": math.log(2.),
            "answer_logprob": 0., "predicted_yes": float(parsed["answer"] == "YES"),
            "input_tokens": float(input_tokens), "output_tokens": float(output_tokens),
            "n_atoms": float(record["n_atoms"]), "n_premises": float(record["n_premises"]),
            "missingness": float(parsed["error_type"] is not None), "confidence_missing": 1.}


class _FixtureBackend:
    hidden_size = 32
    warmup_s = 0.

    def __init__(self, config: dict):
        self.layers = config["model"]["layers"]
        self.answer_readout = readout_policy(config)
        self.fingerprint = {"implementation": "synthetic-fixture-v1", "hidden_size": self.hidden_size,
                            "timing_kind": "synthetic_not_measured"}

    def infer(self, record: dict, capture_features: bool) -> dict:
        seed = int(hashlib.sha256(("fixture:" + record["source_id"]).encode()).hexdigest()[:16], 16)
        rng = np.random.default_rng(seed)
        latent = float(rng.random())
        fragile = latent > .55
        independent = float(rng.random())
        wrong_source = seed % 5 == 0
        variant_seed = int(hashlib.sha256(record["record_id"].encode()).hexdigest()[:16], 16)
        wrong = wrong_source if capture_features else fragile and variant_seed % 100 < 65
        answer = record["gold"] if not wrong else ("NO" if record["gold"] == "YES" else "YES")
        response = "Synthetic fixture explanation.\nAnswer: " + answer
        if wrong and variant_seed % 17 == 0:
            response = "Synthetic fixture missing answer."
        parsed = parse_with_policy(response, policy=self.answer_readout)
        input_tokens, output_tokens = len(record["prompt"].split()) + 8, len(response.split()) + 1
        obs = _base_observables(record, parsed, input_tokens, output_tokens)
        if parsed["answer"] is not None:
            yes = .58 + .37 * independent if answer == "YES" else .05 + .37 * independent
            obs.update(yes_probability=yes, margin=abs(2 * yes - 1),
                       entropy=-yes * math.log(yes) - (1 - yes) * math.log(1 - yes),
                       answer_logprob=math.log(yes if answer == "YES" else 1 - yes), confidence_missing=0.)
        features = {}
        if capture_features:
            for layer in self.layers:
                prompt = rng.normal(size=self.hidden_size).astype(np.float32)
                answer_h = rng.normal(scale=.2, size=self.hidden_size).astype(np.float32)
                prompt[0] = independent
                answer_h[0] = 3 * latent
                answer_h[1] = float(wrong_source)
                features[f"prompt_{layer}"] = prompt
                features[f"answer_{layer}"] = answer_h
        return {"response": response, "truncated": False, "input_tokens": input_tokens,
                "output_tokens": output_tokens, "generated_token_ids": [],
                "elapsed_s": .04 + input_tokens * .0002 + output_tokens * .001,
                "observables": obs, "feature_costs": {"prompt_s": .002 if capture_features else 0.,
                "answer_s": .004 if capture_features else 0., "confidence_s": 0., "overhead_s": .001},
                "features": features, "token_alignment": None}


class _HFBackend:
    """Private injection points are for offline tiny-model tests only."""

    def __init__(self, config: dict, *, _model=None, _tokenizer=None, _test_device=None):
        import torch
        self.torch = torch
        model_config = config["model"]
        self.layers = model_config["layers"]
        self.max_new_tokens = model_config["max_new_tokens"]
        self.device = _test_device or model_config["device"]
        if _test_device is None:
            _require_device(torch, self.device)
        self.model_spec = dict(model_config)
        self.answer_readout = readout_policy(config)
        self.is_warm = False
        if (_model is None) != (_tokenizer is None):
            raise ValueError("Tests must inject both model and tokenizer")
        if _model is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            model_id = model_config.get("id") or model_config["name"]
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=model_config["revision"],
                                                           local_files_only=True, trust_remote_code=False,
                                                           use_fast=True)
            self.model = AutoModelForCausalLM.from_pretrained(model_id, revision=model_config["revision"],
                local_files_only=True, trust_remote_code=False, torch_dtype=getattr(torch, model_config["dtype"]),
                attn_implementation="eager").to(self.device).eval()
            commit = getattr(self.model.config, "_commit_hash", None)
            if commit is not None and commit != model_config["revision"]:
                raise ValueError("Loaded model does not match the pinned revision")
        else:
            if _test_device is None:
                raise ValueError("Injected models require the explicit private test device")
            self.model, self.tokenizer = _model.to(self.device).eval(), _tokenizer
        self.hidden_size = self.model.config.hidden_size
        if max(self.layers) > self.model.config.num_hidden_layers:
            raise ValueError("Requested hidden-state layer exceeds model depth")
        tokenizer_state = (self.tokenizer.backend_tokenizer.to_str() if hasattr(self.tokenizer, "backend_tokenizer")
                           else self.tokenizer.get_vocab())
        self.fingerprint = {"implementation": "hf-serial-v2", "hidden_size": self.hidden_size,
                            "model_config_hash": _digest(self.model.config.to_dict()),
                            "generation_config_hash": _digest(self.model.generation_config.to_dict()),
                            "tokenizer_hash": _digest(tokenizer_state),
                            "chat_template_hash": _digest(getattr(self.tokenizer, "chat_template", None)),
                            "timing_kind": "synchronized_serial_measured"}
        self.warmup_s = 0.

    def _sync(self) -> None:
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize(self.device)
        elif self.device == "mps":
            self.torch.mps.synchronize()

    def _timed(self, fn):
        self._sync()
        start = time.perf_counter()
        result = fn()
        self._sync()
        return result, time.perf_counter() - start

    def _inputs(self, prompt: str):
        rendered = self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                       tokenize=False, add_generation_prompt=True)
        encoded = self.tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
        return {key: value.to(self.device) for key, value in encoded.items()
                if key in ("input_ids", "attention_mask")}

    def _generate(self, inputs: dict, max_tokens: int):
        eos = getattr(self.model.generation_config, "eos_token_id", None)
        if eos is None:
            eos = self.tokenizer.eos_token_id
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = eos[0] if isinstance(eos, (tuple, list)) else eos
        return self.model.generate(**inputs, do_sample=False, max_new_tokens=max_tokens,
            return_dict_in_generate=True, output_logits=True, output_scores=False,
            output_hidden_states=False, use_cache=True, pad_token_id=pad, eos_token_id=eos)

    def warmup(self) -> None:
        with self.torch.inference_mode():
            inputs = self._inputs("Reply with YES.")
            _, self.warmup_s = self._timed(lambda: self._generate(inputs, 2))
        self.is_warm = True

    def _decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def _alignment(self, ids: list[int], response: str, span: tuple[int, int] | None):
        if span is None:
            return None
        # Prefix decoding follows the actual generated token IDs, never a
        # potentially different re-tokenization of the completed answer.
        prefixes = [""] + [self._decode(ids[:i + 1]) for i in range(len(ids))]
        start, end = span
        first = next((i for i in range(len(ids)) if len(prefixes[i + 1]) > start and
                      prefixes[i + 1][:start] == response[:start]), None)
        last = next((i for i in range(len(ids)) if len(prefixes[i + 1]) >= end and
                     prefixes[i + 1][:end] == response[:end]), None)
        if first is None or last is None or first > last:
            raise ValueError("Cannot align parsed answer to actual generated tokens")
        before = response[len(prefixes[first]):start]
        after = prefixes[last + 1][end:]
        return {"label_generated_start": first, "label_generated_end": last,
                "leading_text": before, "trailing_text": after}

    def _continuation_logprob(self, prefix: Any, continuation: list[int]) -> float:
        torch = self.torch
        suffix = torch.tensor([continuation], dtype=torch.long, device=self.device)
        ids = torch.cat((prefix, suffix), dim=1)
        output = self.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                            output_hidden_states=False, return_dict=True)
        logits = output.logits[0, prefix.shape[1] - 1:ids.shape[1] - 1].float()
        target = suffix[0]
        return float(torch.log_softmax(logits, dim=-1).gather(1, target[:, None]).sum().item())

    def _capture_hidden(self, inputs: dict, position: int, kind: str) -> dict[str, np.ndarray]:
        """Return owned CPU arrays inside the feature-specific timing region."""
        output = self.model(**inputs, output_hidden_states=True, use_cache=False, return_dict=True)
        return {f"{kind}_{layer}": output.hidden_states[layer][0, position].float().cpu().numpy().copy()
                for layer in self.layers}

    def infer(self, record: dict, capture_features: bool, *, max_new_tokens: int | None = None) -> dict:
        # Only prompt and observable metadata are read here. Gold is scored by
        # run_inference after generation and feature extraction have completed.
        torch = self.torch
        token_limit = self.max_new_tokens if max_new_tokens is None else max_new_tokens
        if type(token_limit) is not int or token_limit < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        total_start = time.perf_counter()
        with torch.inference_mode():
            inputs = self._inputs(record["prompt"])
            input_len = int(inputs["input_ids"].shape[1])
            generated, elapsed = self._timed(lambda: self._generate(inputs, token_limit))
            ids = generated.sequences[0, input_len:].tolist()
            eos = getattr(self.model.generation_config, "eos_token_id", None)
            if eos is None:
                eos = self.tokenizer.eos_token_id
            eos_set = set(eos if isinstance(eos, (list, tuple)) else [eos])
            truncated = len(ids) >= token_limit and (not ids or ids[-1] not in eos_set)
            response = self._decode(ids)
            parsed = parse_with_policy(response, truncated=truncated, policy=self.answer_readout)
            alignment = self._alignment(ids, response, parsed["span"])
            obs = _base_observables(record, parsed, input_len, len(ids))
            costs = {"prompt_s": 0., "answer_s": 0., "confidence_s": 0., "overhead_s": 0.}
            raw_logits = generated.logits
            if alignment is not None:
                first, last = alignment["label_generated_start"], alignment["label_generated_end"]
                obs["answer_logprob"] = sum(float(torch.log_softmax(raw_logits[j][0].float(), -1)[ids[j]].item())
                                            for j in range(first, last + 1))
                lead, trail = alignment["leading_text"], alignment["trailing_text"]
                if not lead.strip() and not trail.strip():
                    alternatives = [self.tokenizer.encode(lead + label + trail, add_special_tokens=False)
                                    for label in ("YES", "NO")]
                    if all(alternatives):
                        if all(len(tokens) == 1 for tokens in alternatives):
                            logits = raw_logits[first][0].float()
                            logs = [float(torch.log_softmax(logits, -1)[tokens[0]].item()) for tokens in alternatives]
                        else:
                            prefix = generated.sequences[:, :input_len + first]
                            logs, costs["confidence_s"] = self._timed(lambda: [self._continuation_logprob(prefix, tokens)
                                                                               for tokens in alternatives])
                        probability = float(torch.softmax(torch.tensor(logs, dtype=torch.float64), 0)[0].item())
                        entropy = -sum(p * math.log(p) for p in (probability, 1 - probability) if p > 0)
                        obs.update(yes_probability=probability, margin=abs(2 * probability - 1),
                                   entropy=entropy, confidence_missing=0.)
            features = {}
            if capture_features:
                # Charge dtype conversion, CPU transfer, and owned NumPy
                # allocation to the policy that uses these hidden features.
                prompt_features, costs["prompt_s"] = self._timed(lambda: self._capture_hidden(inputs, -1, "prompt"))
                features.update(prompt_features)
                if alignment is not None:
                    feature_index = input_len + alignment["label_generated_end"]
                else:
                    specials = set(self.tokenizer.all_special_ids)
                    regular = [i for i, token in enumerate(ids) if token not in specials]
                    feature_index = input_len + regular[-1] if regular else input_len - 1
                replay_ids = generated.sequences[:, :feature_index + 1]
                answer_features, costs["answer_s"] = self._timed(lambda: self._capture_hidden(
                    {"input_ids": replay_ids, "attention_mask": torch.ones_like(replay_ids)}, feature_index, "answer"))
                features.update(answer_features)
                if alignment is not None:
                    alignment["answer_feature_absolute_index"] = feature_index
                    alignment["prelabel_logit_absolute_index"] = input_len + alignment["label_generated_start"] - 1
            self._sync()
            costs["overhead_s"] = max(0., time.perf_counter() - total_start - elapsed -
                                      costs["prompt_s"] - costs["answer_s"] - costs["confidence_s"])
        return {"response": response, "truncated": truncated, "input_tokens": input_len,
                "output_tokens": len(ids), "generated_token_ids": ids, "elapsed_s": elapsed,
                "observables": obs, "feature_costs": costs, "features": features,
                "token_alignment": alignment}


def validate_saved_responses(config, records, directory) -> list[dict]:
    """Read-only artifact validation for learning/audit; never loads a model.

    Reading a completed CUDA run on a CPU analysis machine is allowed. Runtime
    environment compatibility is enforced only when inference itself resumes.
    """
    config = dict(config)
    if config.get("config_hash"):
        config.setdefault("run_id", f"{config.get('dataset', {}).get('phase', 'run')}-{config['config_hash'][:12]}")
    records = list(records)
    output = Path(directory)
    runtime = json.loads((output / "runtime.json").read_text())
    backend = runtime.get("backend")
    originals, panels = _validate_inputs(config, records, backend)
    expected = {"schema_version": SCHEMA_VERSION, "run_id": config["run_id"],
                "config_hash": config["config_hash"], "config_digest": _digest(config),
                "manifest_hash": _digest(records), "manifest_records": len(records),
                "model_digest": _digest(config["model"]), "synthetic": backend == "fixture"}
    if any(runtime.get(key) != value for key, value in expected.items()):
        raise ValueError("Saved inference runtime does not match configuration/manifest")
    if runtime.get("environment_hash") != _digest(runtime.get("environment")):
        raise ValueError("Saved runtime environment hash is invalid")
    rows, repair = _read_responses(output / "responses.jsonl")
    if repair is not None:
        raise ValueError("Incomplete response log: resume inference to recover its last line first")
    hidden_size = runtime.get("backend_fingerprint", {}).get("hidden_size")
    if type(hidden_size) is not int or hidden_size < 1:
        raise ValueError("Saved runtime has no valid hidden dimension")
    done = _validate_saved(rows, config, records, output, backend, hidden_size)
    _validate_schedule(rows, done, originals, panels, _quotas(config))
    return rows


def run_inference(config, records, output_dir, *, backend="hf", max_records=None,
                  originals_only=False, _shared_engine=None) -> dict:
    """Checkpoint each record; inference.max_runtime_s caps this invocation.

    The wall-clock cap includes loading, warmup, and features. A running model
    call is allowed to finish/checkpoint, so this is not a hard billing cap.
    Restarting requires an external approval; this function never auto-resumes.
    """
    invocation_start = time.perf_counter()
    config = dict(config)
    if config.get("config_hash"):
        config.setdefault("run_id", f"{config.get('dataset', {}).get('phase', 'run')}-{config['config_hash'][:12]}")
    runtime_cap = config.get("inference", {}).get("max_runtime_s")
    if runtime_cap is not None and (isinstance(runtime_cap, bool) or not isinstance(runtime_cap, (int, float))
                                    or not math.isfinite(runtime_cap) or runtime_cap <= 0):
        raise ValueError("inference.max_runtime_s must be a positive finite number or null")
    records = list(records)
    if max_records is not None and (type(max_records) is not int or max_records < 0):
        raise ValueError("max_records must be a nonnegative integer or None")
    originals, panels = _validate_inputs(config, records, backend)
    quotas = _quotas(config)
    output = Path(output_dir)
    response_path, runtime_path = output / "responses.jsonl", output / "runtime.json"
    environment = _environment(backend, config["model"].get("device", "cuda"))
    identity = {"schema_version": SCHEMA_VERSION, "run_id": config["run_id"],
                "config_hash": config["config_hash"], "config_digest": _digest(config),
                "manifest_hash": _digest(records), "manifest_records": len(records),
                "model_digest": _digest(config["model"]), "backend": backend,
                "synthetic": backend == "fixture", "environment": environment,
                "environment_hash": _digest(environment),
                "inference_code_hash": _file_digest(Path(__file__))}
    identity["collection_scope"] = "originals_only" if originals_only else "full_panels"
    if readout_policy(config) == NORMALIZED:
        identity["answer_readout_code_hash"] = _file_digest(Path(__file__).with_name("answer_readout.py"))
    previous = None
    if runtime_path.exists():
        previous = json.loads(runtime_path.read_text())
        if any(previous.get(key) != value for key, value in identity.items()):
            raise ValueError("Resume refused: config/manifest/model/environment is incompatible")
    elif response_path.exists() or (output / "features").exists():
        raise ValueError("Existing inference artifacts have no compatible runtime manifest")
    if _shared_engine is not None:
        if backend != "hf" or not isinstance(_shared_engine, _HFBackend):
            raise ValueError("Shared engines must be real HF backends")
        expected_model = {k: v for k, v in config["model"].items() if k != "max_new_tokens"}
        loaded_model = {k: v for k, v in _shared_engine.model_spec.items() if k != "max_new_tokens"}
        if loaded_model != expected_model:
            raise ValueError("Shared model differs from requested configuration")
        if _shared_engine.answer_readout != readout_policy(config):
            raise ValueError("Shared model answer readout differs from requested configuration")
        engine = _shared_engine
    else:
        engine = _FixtureBackend(config) if backend == "fixture" else _HFBackend(config)
    if previous is not None and previous.get("backend_fingerprint") != engine.fingerprint:
        raise ValueError("Resume refused: model/tokenizer/backend fingerprint changed")
    runtime = previous or {**identity, "backend_fingerprint": engine.fingerprint, "sessions": []}
    rows, repair = _read_responses(response_path)
    done = _validate_saved(rows, config, records, output, backend, engine.hidden_size)
    _validate_schedule(rows, done, originals, panels, quotas)
    output.mkdir(parents=True, exist_ok=True)
    if previous is None:
        _atomic_json(runtime_path, runtime)
    if repair is not None:
        kind, offset = repair
        with response_path.open("r+b") as stream:
            if kind == "truncate":
                stream.truncate(offset)
            else:
                stream.seek(0, os.SEEK_END)
                stream.write(b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        runtime.setdefault("recovered_tails", []).append({"kind": kind, "offset": offset})
        _atomic_json(runtime_path, runtime)
    added = 0
    warmed = False
    stop_reason = None
    selected: list[str] = []
    counts: dict[str, int] = {}
    startup_before_loop_s = time.perf_counter() - invocation_start

    def write_record(record: dict) -> bool:
        nonlocal added, warmed, stop_reason
        if max_records is not None and added >= max_records:
            stop_reason = "max_records"
            return False
        if runtime_cap is not None and time.perf_counter() - invocation_start >= runtime_cap:
            stop_reason = "max_runtime_s"
            return False
        if not warmed:
            warmup_s = 0.
            if backend == "hf" and not engine.is_warm:
                engine.warmup()
                warmup_s = engine.warmup_s
            runtime["sessions"].append({"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                        "warmup_s": warmup_s, "resumed_after": len(done),
                                        "startup_s": startup_before_loop_s + warmup_s})
            runtime["startup_s"] = runtime.get("startup_s", 0.) + startup_before_loop_s + warmup_s
            _atomic_json(runtime_path, runtime)
            warmed = True
            if runtime_cap is not None and time.perf_counter() - invocation_start >= runtime_cap:
                stop_reason = "max_runtime_s"
                return False
        capture = record["family"] == "original"
        result = (engine.infer(record, capture_features=capture, max_new_tokens=config["model"]["max_new_tokens"])
                  if backend == "hf" else engine.infer(record, capture_features=capture))
        features = result.pop("features")
        parsed = parse_with_policy(result["response"], truncated=result["truncated"], policy=readout_policy(config))
        correct, error_type = _score(parsed, record["gold"])
        row = {key: record[key] for key in IDENTITY}
        row.update(result, gold=record["gold"], prompt=record["prompt"], prompt_hash=_digest(record["prompt"]),
                   answer=parsed["answer"], correct=correct, error_type=error_type,
                   config_hash=config["config_hash"], backend=backend, synthetic=backend == "fixture",
                   feature_path=None)
        if readout_policy(config) == NORMALIZED:
            row["answer_readout"] = NORMALIZED
            row["readouts"] = dual_readouts(result["response"], result["truncated"], record["gold"])
        if capture:
            row["selected_for_panel"] = correct
            expected_keys = {f"{kind}_{layer}" for kind in ("prompt", "answer") for layer in config["model"]["layers"]}
            if set(features) != expected_keys or any(np.asarray(features[key]).shape != (engine.hidden_size,) or
                                                     not np.isfinite(features[key]).all() for key in expected_keys):
                raise ValueError("Backend returned missing, nonfinite, or malformed original features")
            relative = _feature_path(record["record_id"])
            _atomic_features(output / relative, features)
            row.update(feature_path=relative, feature_sha256=_file_digest(output / relative))
        row["response_digest"] = _digest(row)
        payload = _json_bytes(row) + b"\n"
        with response_path.open("ab") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        done[record["record_id"]] = row
        rows.append(row)
        added += 1
        return True

    def summary(status: str) -> dict:
        eligible = [row for row in rows if row["family"] == "original" and row["correct"]]
        invocation_s = time.perf_counter() - invocation_start
        runtime["total_invocation_wall_s"] = runtime.get("total_invocation_wall_s", 0.) + invocation_s
        if warmed:
            runtime["sessions"][-1].update(invocation_wall_s=invocation_s, new_records=added,
                                           status=status, stop_reason=stop_reason)
        else:
            runtime["startup_s"] = runtime.get("startup_s", 0.) + startup_before_loop_s
        _atomic_json(runtime_path, runtime)
        return {"status": status, "backend": backend, "synthetic": backend == "fixture",
                "new_records": added, "total_records": len(rows),
                "screened_originals": sum(row["family"] == "original" for row in rows),
                "eligible_sources": len(eligible), "eligible_by_split": {
                    split: sum(row["split"] == split for row in eligible) for split in ("pilot", *SPLITS)},
                "eligible_quotas": quotas, "variant_responses": sum(row["family"] != "original" for row in rows),
                "selected_source_ids": [row["source_id"] for row in eligible],
                "invocation_wall_s": invocation_s, "stop_reason": stop_reason,
                "responses_path": str(response_path), "runtime_path": str(runtime_path)}

    for record in originals:
        split = record["split"]
        if quotas is not None and counts.get(split, 0) >= quotas.get(split, 0):
            continue
        if record["record_id"] not in done and not write_record(record):
            return summary("paused")
        if done[record["record_id"]]["correct"]:
            counts[split] = counts.get(split, 0) + 1
            selected.append(record["source_id"])
    if originals_only:
        return summary("originals_complete")
    for source in selected:
        for record in panels[source]:
            if record["record_id"] not in done and not write_record(record):
                return summary("paused")
    underfilled = quotas is not None and any(counts.get(split, 0) < count for split, count in quotas.items())
    return summary("candidate_cap_reached" if underfilled else "complete")
