# Execution runbook

## November milestones

| Window | Deliverable | Exit condition |
|---|---|---|
| Nov 1–6 | implementation, human checker, Colab pilot | real timings and usable failure distribution; review protocol |
| Nov 7–13 | frozen main collection | quota, provenance, complete panels and resume/determinism checks |
| Nov 14–20 | H1/H2, negative controls, error/cost analysis | frozen tables, curves and bootstrap intervals |
| Nov 21–27 | English paper/poster | review, revision and re-review |
| Nov 28–30 | independent reproduction and final integrity | verified citations/numbers; submission-ready sources/PDFs |

## Colab free-GPU procedure

Use `notebooks/colab_pilot.ipynb` only after approving its upload. It reads a locally uploaded, reviewable ZIP; it does not mount Google Drive or push to GitHub. Choose a free GPU runtime, record its type and available memory, and stop if no CUDA device or less than 12 GiB is available. The project requires FP16; do not silently substitute quantization or CPU/MPS.

The first install uses `requirements-colab.txt`; record `pip freeze` and hardware immediately. The pinned public model snapshot is downloaded from Hugging Face to the transient runtime. No project data are sent to an inference API. Initial downloads and first warmup are recorded separately from warm timings. Colab is not guaranteed to provide a particular GPU or uninterrupted capacity.

The code package and pilot manifest require approval before a Colab upload. Complete independent validation locally and retain the checker, review notes and receipts there. Copy only the expected manifest SHA256 into the notebook. It accepts only manifest.jsonl and stops on a missing or mismatched digest; production structural checks also run. This verifies file identity and does not certify human review. After collection, download the run archive through Colab's file browser and retain it locally. This is a deliberate manual transfer; no background cloud synchronization is configured.

For resume, first upload an approved saved run directory and use exactly the same config, manifest, model revision, environment and GPU fingerprint. A changed device/environment cannot silently append timings to the old run; start a separate measurement run. `max_records` permits bounded batches for preflight; incomplete runs cannot fit or audit. `inference.max_runtime_s`, if set before freezing configuration, caps each invocation between records and can overrun by one record. It is **not** a provider billing cap or a cumulative spend authorization. No automated restart loop.

## Before main

1. Verify two repeated CUDA runs return identical answer tokens/features within the declared precision tolerance and same split selection; preserve separate directories. Compare uninterrupted vs interrupted/resumed output provenance. Record the tolerances and any GPU-specific limitation before main freeze.
2. Inspect `pilot_summary.json`, including label prevalence and costs. On a paid quote, use `pilot-summary --hourly-rate RATE` only after verifying the quote. On free Colab, use measured total runtime and session availability; the USD calculator deliberately requires a positive paid rate and is not a promise of free capacity.
3. Choose N from 400/600/800, set main `candidates=2*N` and `eligible_target=N`; freeze config with user review. Generate using the pilot exclusion manifest. Complete independent validation for the new manifest.
4. Obtain approval for the exact main upload package and location. A prior approval applies only to its listed files/hashes and destination.

## Analysis and reproducibility

Once panels are complete, run `fit`, `audit`, `report`. Preserve response JSONL, features, runtime metadata, config, manifests and derived hashes. The scientific configs use 10,000 bootstrap draws; the smoke config uses 100 for software testing. Do not reuse smoke artifacts in a manuscript.

Main results must include B0 versus B0+h, the strongest validation-selected policy, random/breadth-first, paid peeks, per-family H2, failure composition, cost decomposition and uncertainty. Run prespecified negative controls before interpreting positive results: grouped training-label permutation and feature-to-source shuffling, with independent saved configurations and no test-driven selection. These controls remain part of the analysis milestone and must be recorded separately from primary hypothesis results.

Use `control --control-kind label_permutation` and `control --control-kind feature_shuffle` with the same frozen main config/run. They refit using training-only shuffled labels/features, preserve validation/test inputs, and save under `runs/<run>/controls/`. A single seeded control is a diagnostic, not a calibrated permutation p-value. Equal-call-budget curves and difficulty-stratified random policies are possible follow-ups, not frozen primary requirements; the primary comparison reports actual call counts and includes learned difficulty baselines.

Fit and benchmark prediction/sorting on the same runtime hardware used for the panel if claiming a single-hardware deployment cost. Sorting charges are measured once at fit time and frozen for replay. The paid-peek second-sort charge uses all groups as a conservative input size; it is not a proven timing upper bound. Preserve separate hardware provenance if a later analysis intentionally changes this condition.

## Authorship and uploads

Paper/poster: Ruihan Sun only. Git author/committer: verified user identity `rsun17 <sunruihan0619@gmail.com>`. No AI author or coauthor trailer. Initial private repository: `rsun17/prompt-fragility-probes`; no Actions, automated uploads, releases or publication. Before any push/upload, present exact paths, diff/archive hash, destination and Git author/committer, and wait for explicit consent. Cloud approval never authorizes a Git push, or vice versa.

## Publication boundary

Paper/poster drafts and all personal validation materials remain local. A clean publication root excludes them from ancestor commits as well as the current tree. The packaging script scans every reachable commit and fails if a forbidden path appears. Local-only backup refs must never be pushed with --all or --mirror. Use the explicit main ref for an approved Git push. Colab still requires separate upload approval.
