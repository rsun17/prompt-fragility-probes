# Prompt Fragility Probes

**Author: Ruihan Sun.** CMSC 35200 research implementation, November 2026.

Question: among cases whose original answer passed a correctness check, can information from that one answer improve the number of distinct failures discovered under a fixed, fully costed metamorphic-testing budget?

**Current status: local implementation and synthetic engineering validation. No Qwen pilot, empirical result, publication claim, or independent human validation has been completed.** GitHub and cloud uploads are separately controlled by the author.

## Local setup and engineering check

```bash
python3 -m venv "$HOME/.venvs/prompt-fragility-probes"
source "$HOME/.venvs/prompt-fragility-probes/bin/activate"
python -m pip install -e '.[test]'
python -m pytest -q
python -m prompt_fragility demo --config configs/smoke.json --run runs/smoke
```

`runs/smoke/report/` contains visibly marked **synthetic** charts and CSVs. Fixture predictions, representations, failures, and timings test the software; they cannot support H1 or H2.

Keep the environment outside a cloud-synced Desktop directory to avoid package file-read stalls.

## Five stages

```bash
python -m prompt_fragility generate --config configs/pilot.json --run runs/pilot
python -m prompt_fragility validate --config configs/pilot.json --run runs/pilot
# First validate the dataset locally; use the expected SHA256 from the approved upload manifest.
python -m prompt_fragility infer --config configs/pilot.json --run runs/pilot --backend hf --manifest-sha256 EXPECTED_SHA256
python -m prompt_fragility pilot-summary --config configs/pilot.json --run runs/pilot
```

The real backend requires CUDA, a locally cached pinned model, and an externally supplied manifest SHA256. It validates the same bytes it passes to inference, and records technical file verification only. Independent checker code, human review records and receipts remain local; the hash check does not attest that human review occurred. Use the Colab notebook after upload approval. Model weights are never committed. There is no automatic Git synchronization, paid job submission, cloud storage mount, or remote logging.

After pilot review, freeze an affordable main configuration and generate a new manifest using `--exclude runs/pilot/manifest.jsonl`. `configs/main.json` is the **800-group planning candidate**, not authorization or a measurement-based sample-size decision. Then run `infer`, `fit`, `audit`, and `report` with that frozen configuration and main run path. Main analysis rejects incomplete panels and cannot train on pilot data. Repeating inference resumes the same immutable run; changing scientific configuration requires a new directory.

## Research and operation documents

- [Frozen protocol and revision rationale](docs/PROTOCOL.md)
- [Colab and November runbook](docs/RUNBOOK.md)
- [Data contracts](docs/CONTRACTS.md)
- [Prior-work verification ledger](docs/LITERATURE.md)

Manuscript/poster drafts and personal validation materials stay in ignored local directories, excluded from the entire publishable Git history. The repository contains the experiment implementation and technical checks. Original proposal and course materials remain outside this repository.

## Analysis boundaries

H1 uses any failure among twelve variants. H2 independently refits each two-family training experiment and audits four variants from the held-out family. Hyperparameters and baselines are selected on validation only. Test inference is frozen before test outcome evaluation. Paired bootstrap resamples structure groups and reruns the policy, conditional on the trained models, fixed panels, and measured runtime.

The replay measures a counterfactual audit under batch-size-one warm serial conditions. The research still collects complete panels. It does not demonstrate realized research-dollar savings or general safety.

Only Ruihan Sun is named as an author. Applicable course or venue rules on assistance disclosure are handled separately from authorship. No license is assigned until the author chooses one.
