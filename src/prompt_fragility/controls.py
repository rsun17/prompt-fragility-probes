"""Training-only negative controls, kept separate from primary fitted artifacts.

These operations derive in-memory analysis inputs. They never rewrite original
responses, outcomes, or activation files. A label permutation changes target
outcomes deliberately; it is not a claim that the original answer was rescored.
"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import hashlib
from pathlib import Path

import numpy as np

from .learning import _hash_json, _validate, fit_predict


def _permutation(rows, seed):
    """Permute whole structure blocks within equal-size strata, label-blind."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["structure_id"]].append(row["source_id"])
    strata = defaultdict(list)
    for group, ids in groups.items():
        groups[group] = sorted(ids)
        strata[len(ids)].append(group)
    rng = np.random.default_rng(seed)
    source_mapping, group_mapping = {}, {}
    for size in sorted(strata):
        targets = sorted(strata[size])
        donors = rng.permutation(targets).tolist()
        for target, donor in zip(targets, donors, strict=True):
            group_mapping[target] = donor
            source_mapping.update(zip(groups[target], groups[donor], strict=True))
    return source_mapping, group_mapping


def _original_hashes(config, sources, panels, feature_dir):
    root = Path(feature_dir).resolve()
    hashes = {}
    for row in sources:
        relative = Path(row["feature_path"])
        path = (root / relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(root):
            raise ValueError("feature_path must remain inside feature_dir")
        hashes[row["source_id"]] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "source_rows": _hash_json(sorted(sources, key=lambda row: row["record_id"])),
        "panel_rows": _hash_json(sorted(panels, key=lambda row: row["record_id"])),
        "features": _hash_json(hashes), "config": _hash_json(config),
    }


def run_control(config, source_rows, panel_rows, feature_dir, utility, *,
                kind="label_permutation", seed=20261103):
    """Refit the complete H1/H2 protocol after a frozen training-only shuffle.

    ``label_permutation`` permutes twelve-outcome bundles among eligible training
    structure groups, preserving each donor's joint three-family pattern. It
    keeps correctness-probe labels, original observables, and features unchanged.

    ``feature_shuffle`` permutes whole NPZ references among ALL screened training
    structure groups, including source-incorrect groups. Prompt/answer states
    remain together; their alignment with original correctness labels is
    intentionally broken. Confidence/text and panel labels remain unchanged.

    Mapping construction never examines variant outcomes, validation data, or
    test data. H2 therefore retains the same held-out-family isolation as the
    primary learner. Validation and test inputs are unchanged in both controls.
    """
    if kind not in ("label_permutation", "feature_shuffle"):
        raise ValueError("Unknown negative-control kind")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("Control seed must be a nonnegative integer")
    sources, panels = list(source_rows), list(panel_rows)
    by_source = _validate(sources, panels)
    original_hashes = _original_hashes(config, sources, panels, feature_dir)
    selected = [row for row in sources if row["split"] == "train"
                and (kind == "feature_shuffle" or row["source_id"] in by_source)]
    mapping, group_mapping = _permutation(selected, seed)
    transformed_sources, transformed_panels = deepcopy(sources), deepcopy(panels)

    if kind == "label_permutation":
        target_outcomes = {
            sid: {row["panel_order"]: row["correct"] for row in by_source[sid]}
            for sid in mapping
        }
        for row in transformed_panels:
            if row["split"] == "train":
                donor = mapping[row["source_id"]]
                row["correct"] = target_outcomes[donor][row["panel_order"]]
    else:
        original_sources = {row["source_id"]: row for row in sources}
        for row in transformed_sources:
            if row["split"] == "train":
                donor = original_sources[mapping[row["source_id"]]]
                row["feature_path"] = donor["feature_path"]
                if "feature_sha256" in donor:
                    row["feature_sha256"] = donor["feature_sha256"]
                else:
                    row.pop("feature_sha256", None)

    # A separate artifact is required: a negative-control result must never be
    # accepted as the primary model simply because it has the same protocol.
    result = fit_predict(config, transformed_sources, transformed_panels,
                         feature_dir=feature_dir, utility=utility)
    result["analysis_role"] = "negative_control"
    result["control"] = {
        "kind": kind, "seed": seed,
        "status": "NEGATIVE CONTROL; NOT A PRIMARY FIT",
        "original_data_hashes": original_hashes,
        "source_mapping": mapping, "group_mapping": group_mapping,
        "mapping_sha256": _hash_json({"source": mapping, "group": group_mapping}),
        "training_groups": len(group_mapping),
        "moved_groups": sum(group != donor for group, donor in group_mapping.items()),
        "fixed_groups": sum(group == donor for group, donor in group_mapping.items()),
        "permutation_scope": "training structure blocks; equal block sizes; no outcome-based stratification",
        "validation_test_unchanged": True,
        "original_artifacts_modified": False,
        "interpretation": "A negative control is a diagnostic; one shuffled run is not a calibrated permutation p-value.",
    }
    return result
