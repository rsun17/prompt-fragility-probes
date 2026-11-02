# Implementation verification checkpoint

This is software verification before the first real pilot. It provides no evidence for H1, H2 or publication value.

## Completed

- **82 tests passed at the original implementation checkpoint** in the prepared local environment. Coverage includes Boolean equivalence/grouping, complete panels, split and family leakage, cross-fitting, preprocessing, correctness probes, parser/token positions, atomic checkpoints, corrupt-artifact rejection, budget boundaries, paid-peek cost/credit, frozen bootstrap ordering, negative controls, quota and the original receipt guards. Updated digest/history tests are recorded below after execution.
- Actual tiny instantiated Qwen2 CPU generation was compared with direct-forward prelabel logits and postlabel hidden states. It used local random weights and did not download the 3B model.
- A timing regression verifies that CPU feature extraction and copies are charged to the prompt/answer feature costs, rather than hidden in the common source scan.
- The five-stage synthetic CLI ran end to end, followed by both training-only negative controls. Reports are separately saved and explicitly marked synthetic/control.
- Discovery curves, H1/H2 interval plots, and error/cost charts were generated and visually inspected. CSVs and PDF/PNG figure artifacts are generated from frozen audit JSON.
- Colab notebook code cells parse and contain no saved outputs. An explicit source-archive SHA256 check precedes extraction; the updated notebook checks an external manifest SHA256 before real inference, without receiving personal validation records. Restart after installing pinned dependencies is required.
- The separate pilot manifest contains 100 source groups / 1,300 records. Gold: 50 YES, 25 contradicted NO, 25 undetermined NO; modes: 50 chain, 50 general Boolean. Simple literal-forward chaining solves 100% of chain cases and 50% of this pilot's general cases. These are generator diagnostics only.

Test command:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /Users/rsun/.codex/environments/prompt-fragility-probes/bin/python -m pytest -q
```

Observed local versions: macOS arm64, Python 3.13; NumPy 2.4.4, SciPy 1.17.1, scikit-learn 1.8.0, Matplotlib 3.10.9, PyTorch 2.11.0, Transformers 4.57.6, pytest 8.4.2. Colab's target package versions are separately pinned in `requirements-colab.txt`; that environment has not yet been executed. The original Desktop `.venv` had file-read stalls. The working environment was installed outside the Desktop and verified by the CLI and complete suite.

## Not completed

- Independent checker and English-template review; personal workflow and records remain local.
- Full Qwen2.5-3B model/tokenizer execution, FP16 CUDA determinism and interrupted/resumed GPU comparisons.
- Colab GPU allocation, real pilot labels, runtime/cost measurements or main sample-size selection.
- Real main experiment, 10,000-replicate empirical intervals or independently verified results.
- Empirical manuscript/poster, official NeurIPS style acquisition, paper/poster PDF compilation and layout verification, scholarly integrity/review stages.
- Any source/data upload. The remote was verified private and empty at the original checkpoint.

The main configuration is a candidate, not a frozen empirical design. User stage review and exact upload approval remain required.

## Local validation and publication boundary update — November 2, 2026

- **96 tests passed**, including the complete prior suite, external manifest-hash checks, rejection before backend loading, structural validation after a matching digest, and use of one verified byte snapshot.
- The synthetic five-stage CLI completed again after the interface change. No real GPU inference or human attestation was performed.
- Personal validation workflow and instructions moved to ignored local storage. Public inference writes only technical file-verification metadata and accepts no reviewer, checker or receipt arguments.
- The Colab notebook accepts only the approved manifest and an independently supplied expected SHA256. Its code cells parse and contain no saved outputs or personal receipt upload.
- Packaging tests construct a history with a deleted private file and verify that it is rejected. A clean parentless publication root is required; private backup refs stay local.
