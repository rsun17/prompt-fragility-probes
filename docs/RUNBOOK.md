# Reproduction runbook

Run all commands from the repository root. The default workflow uses saved data, never a language model. Use a new output directory for each verification; no command here overwrites the scientific inputs.

## 1. Environment

Python 3.13 was used for the checked reproduction environment. `requirements-reproduce.txt` pins the observed numerical packages. `provenance/ENVIRONMENT.json` distinguishes these pins from the recorded generation environment. A clean environment needs NumPy, SciPy, scikit-learn, joblib, threadpoolctl, Matplotlib and pytest. It does not need torch for saved-data replay/refitting.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reproduce.txt
python -m pip install --no-deps -e .
```

## 2. Audit saved data and recompute results

```bash
python -m prompt_fragility.repro.replay --output outputs/replay_001
```

The command validates the data manifest, all answer hashes and parsers, exact schedule reconstruction, unique IDs/seeds, all saved features, the 60/24/36 structural split, pilot exclusions and all 1,560 task/variant truth-table labels. It recomputes H1, H2, the negative control, measurement diagnostics, Supplement A, three-response comparisons, diagnostic predictor comparisons and technical system summaries. It writes fresh result JSON, `VERIFICATION.json`, and four PNG figures. These figures are scientific outputs, not a paper/poster package.

## 3. Rebuild the lightweight predictors

```bash
python -m prompt_fragility.repro.refit --output outputs/refit_001
```

This uses saved numerical feature arrays and original response text on CPU. Training and validation outcomes are filtered before constructing fitting targets. It checks that selection and frozen predictions reproduce, including stability and exploratory readouts. The comparison tolerance is 1e-10 for predictions on the pinned environment. It does not load or generate from Qwen. Numerical portability across arbitrary BLAS/library versions is not promised; use the recorded pins if a check fails.

## 4. Program checks

```bash
python -m pip install -r requirements-test.txt
python -m pytest -q tests validation
```

For checks without torch/transformers, run `python -m pytest -q tests/test_reproduction.py validation`. The full test command above installs torch and transformers for tiny CPU fixtures.

The active tests include core production tests, deterministic stub/fake-model checks, parser/solver checks, and portable-wrapper safety/recovery tests. Optional torch tests use small synthetic CPU fixtures, never pretrained weights or scientific prompts. Historical tests in `archive/` depend on old local layouts and are not part of this command.

## 5. Optional fresh MPS recollection

This path is **not needed** to reproduce the reported statistics. It can consume many hours and creates new stochastic responses. Preparation alone does not load the model:

```bash
python -m prompt_fragility.repro.collect prepare --output outputs/fresh_001
python -m prompt_fragility.repro.collect status --output outputs/fresh_001
```

Install `requirements-mps.txt` and separately obtain the exact pinned Hugging Face snapshot before intentionally generating responses. The backend always uses `local_files_only=True`, with `trust_remote_code=False`. No credentials or weights are in this repository. The configured device is MPS; the collector refuses unsupported hardware or MPS CPU fallback.

Explicit model-call opt-in is required:

```bash
python -m prompt_fragility.repro.collect run --output outputs/fresh_001 --kind main --through 4 --session-seconds 3600 --allow-model-calls
python -m prompt_fragility.repro.collect status --output outputs/fresh_001 --kind main
```

Re-entering `run` resumes the validated durable prefix. `--through` is the total desired prefix, not the number of additional responses. Inspect the first four saved outputs/checks in a fresh process before continuing. The full panel endpoints are 3,960 for `main`, 40 for `stability`, and 1,152 for `supplement_a`; `--session-seconds` bounds each process. Main predictors must be fixed before collecting the stability/supplement panels for a new study. This collector does not turn a published-data recollection into a new blinded confirmatory experiment.

A fresh-run ledger reserves session time before execution, retains interrupted spending, and rejects reservations past 65 hours. It is separate from the immutable historical accounting and is never used to erase past spending. The wrapper provides serial collection with the same per-response model settings. Historical parallel execution source is in `archive/signed_main_execution_2026-11-22/`; serial elapsed times must not be compared as if they were the recorded two-worker benchmark.

The portable wrapper has been checked offline. No new Qwen responses were generated when packaging this release. New stochastic outputs are not guaranteed bit-for-bit identical across hardware, operating systems or runtime versions.

## If a check fails

Keep the failed output and saved inputs. Check hashes, package versions and the reported failing field. Do not edit saved outcomes, tune a new method against the test results, silently loosen the comparison tolerance, or replace the historical result. Use a separate output folder for a documented investigation.
