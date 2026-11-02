"""Local, atomic, content-addressed research artifacts. No upload operations."""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text())


def read_jsonl(path):
    rows = []
    with open(path) as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
    return rows


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_config(path):
    config = read_json(path)
    config.pop("config_hash", None)
    model = config["model"]
    if model.get("name", model.get("id")) != "Qwen/Qwen2.5-3B-Instruct":
        raise ValueError("Frozen study uses Qwen/Qwen2.5-3B-Instruct")
    if model.get("dtype") != "float16" or model.get("do_sample") is not False:
        raise ValueError("Frozen study requires FP16 and greedy decoding")
    if model.get("batch_size") != 1:
        raise ValueError("Primary serial cost experiment requires batch_size=1")
    if config["dataset"]["variants_per_family"] != 4:
        raise ValueError("Frozen protocol requires four variants per family")
    if model.get("layers") != [9, 18, 27, 36]:
        raise ValueError("Frozen layer grid is [9,18,27,36]")
    if config["learning"]["alphas"] != [.1, 1, 10, 100, 1000]:
        raise ValueError("Frozen regularization grid has changed")
    if not isinstance(model.get("revision"), str) or len(model["revision"]) != 40:
        raise ValueError("Use an immutable 40-character Hugging Face commit revision")
    dataset = config["dataset"]
    if dataset["phase"] == "main":
        target = dataset.get("eligible_target")
        if target not in (400, 600, 800) or dataset["candidates"] != 2 * target:
            raise ValueError("Main size must be 400/600/800 with exactly 2N prespecified candidates")
    if dataset["split_ratios"] != [.6, .2, .2]:
        raise ValueError("Frozen split ratios must be 60/20/20")
    config["config_hash"] = digest(config)
    return config


def assert_same_run(config, directory):
    directory = Path(directory)
    existing = directory / "config.json"
    if existing.exists() and read_json(existing).get("config_hash") != config["config_hash"]:
        raise ValueError("Run directory belongs to a different frozen configuration")
    write_json(existing, config)


def positive_seconds(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value
