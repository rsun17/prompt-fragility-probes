# Beyond Confidence: Single-Response Probes for Prompt Fragility

**Author: Ruihan Sun** · CMSC 35200 Deep Learning Systems · Final study, November 2026

Can information inside a model, taken from one original response, improve predictions of how much its accuracy changes when a question is rewritten without changing its meaning?

This repository contains the final experiment implementation, saved scientific data, fixed predictions, and portable reproduction commands. The primary question is the original proposal's **signed accuracy degradation** question. The early greedy failure-discovery workflow remains available as historical code; it is not the final H1 experiment.

## Main finding

On 120 independent Boolean-entailment structures (60 training, 24 validation, 36 test), the strongest validation-selected baseline was an answer-text ridge predictor. Adding an answer hidden-state correction did not establish an improvement in the original primary test:

| Original H1 test | Value |
|---|---:|
| Baseline MSE | 0.026069 |
| Baseline + hidden-state correction MSE | 0.028700 |
| Baseline MSE minus augmented MSE | -0.002631 |
| 95% paired structure-bootstrap interval | [-0.007600, 0.002456] |

Positive differences favor the hidden-state correction. This interval crosses zero: the result is inconclusive. It does not establish that hidden states are useless or generally harmful.

Supplement A collected more measurements on the **same 36 test structures**, with predictions fixed. The pooled normalized-parser comparison narrowly favored the baseline; the new-only and strict-parser comparisons remained inconclusive. H2 family transfer, three-response averaging, current-response correctness, and failure-source decomposition are exploratory analyses. They do not replace H1 or supply independent new-question validation.

## Reproduce without a model or GPU

Use Python 3.13 for the environment checked here. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reproduce.txt
python -m pip install --no-deps -e .
python -m prompt_fragility.repro.replay --output outputs/replay_001
python -m prompt_fragility.repro.refit --output outputs/refit_001
python -m pytest -q tests/test_reproduction.py validation
```

- `replay` verifies file hashes, all 5,152 answer records, both answer parsers, all 160 feature files, structural isolation, the independently implemented truth-table checker, and the saved numerical results. It writes fresh JSON reports and four figures.
- `refit` rebuilds the lightweight predictors from the saved features, using training and validation outcomes only. It checks the frozen selections, all main/H2/control predictions, stability predictions, and exploratory diagnostic predictors. It does not load Qwen.
- Both commands require a new output directory and leave saved inputs unchanged. No trained-estimator pickle is required.

Installation requires access to a package index unless dependencies are already available. The reproduction commands themselves prohibit language-model imports and require no network. See [RUNBOOK](docs/RUNBOOK.md) for exact commands and validation scope.

## What is included

| Path | Contents |
|---|---|
| `src/prompt_fragility/` | Generation, parsers, inference, features, predictor fitting, accounting, and legacy code |
| `src/prompt_fragility/repro/` | Portable saved-data evaluation, CPU refitting, and an optional fresh serial MPS collector |
| `data/main/` | Fixed inputs, 3,960 responses, 120 feature files, 40 stability responses and feature files, frozen predictions and results |
| `data/supplement_a/` | The fixed 1,152-answer supplemental panel and results |
| `data/three_response/`, `data/offline_diagnostics/` | Exploratory results and frozen prediction inputs |
| `data/system/` | Technical runtime metadata, numerical budget sessions, and 1,152 memory observations |
| `validation/` | Standalone truth-table checker code and software tests; no human-review records |
| `provenance/` | Source hashes, copied-function provenance, and observed environment versions |
| `archive/` | Exact historical execution/analysis Python sources and dependent historical tests |
| `docs/legacy_*`, `notebooks/colab_pilot.ipynb` | Early workflow documentation and the original Colab notebook |

The archive documents the actual two-worker execution and its operational checks. Its launchers depend on the original local run layout and are not the public entrypoints. The portable collector provides a serial recollection path with the same single-response model settings. Its integration is tested with synthetic engines, not by generating another scientific response.

## Fixed experiment

Model: `Qwen/Qwen2.5-3B-Instruct`, revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`; FP16 on MPS; batch size 1 per process; temperature 0.7; top-p 1; top-k 0; maximum 1,024 output tokens. Questions use the original explanation prompt. Normalized and strict final-answer readings are both retained.

Every structure has one independent original feature response and 32 outcome measurements: 8 original, 8 premise reorderings, 8 entity renamings, and 8 equivalent-template responses. Each rewrite family has four fixed variants, covered once in each of two measurement blocks. No structure is excluded because its original response was wrong.

The main labels are original accuracy minus mean rewritten accuracy. H1 compares squared prediction errors using 10,000 paired resamples of the 36 independent test structures. The noise ratio reference of 0.5 is a diagnostic, not a post hoc inclusion threshold. See [PROTOCOL](docs/PROTOCOL.md).

## Scope and exclusions

Papers, posters, recordings, human-review notes and attestations, account/approval records, model weights, caches, and serialized fitted-model objects are intentionally outside this code/data package. The historical files remain preserved locally. The checker is software and does not substitute for semantic manual review.

The numerical study ledger through Supplement A verification totals about 46.04 hours under the 60-hour plan and 65-hour limit; earlier greedy-format pilots are outside that ledger. Runtime and memory observations describe the recorded M5 Pro conditions. They are not a controlled parallel speedup comparison or whole-machine peak-memory measurement.

This is one model, one controlled task family, and a small independent test set. Generalization to other models, natural tasks, or broader rewrite distributions remains untested.
