# Final-study data and code contracts

The current entrypoints are `prompt_fragility.repro.replay`, `.refit`, and the optional `.collect`. `fragility` and the Colab notebook expose the earlier workflow and remain historical.

| Artifact | Required identity and role |
|---|---|
| `pool.jsonl` | `record_id`, `source_id`, `structure_id`, split, family, AST/hash, gold, exact rendered prompt |
| `schedule.jsonl` | Fixed pool identity plus role, block, draw and `sample_seed`; order is frozen |
| `responses.jsonl` | Exact scheduled identity, model config hash, response/tokens, timing, both parser outcomes, feature location/hash and row hash |
| `features/*.npz` | Eight finite vectors: prompt/answer at layers 9,18,27,36; 2,048 elements per vector; no pickle |
| `analysis/predictions.json` | Test source IDs and fixed baseline/augmented/class predictions; no outcomes used as prediction inputs |
| `analysis/selection.json` | Training/validation choice evidence and grouped folds |
| `analysis/results.json` | Historical evaluation output, kept unchanged |
| `data/MANIFEST.json` | SHA-256 and byte count for every exported data file |
| `provenance/SOURCE_HASHES.json` | Original relative source path/hash and extraction details for unchanged scientific functions |

Response rows retain their original hashes and bytes. `data/main/stability/` contains the 40 extra original feature responses. Each exported input file is checked before and after replay. Old and new measurement panels have disjoint record IDs and random seeds.

The public scientific protocol omits its old operational upload-authorization field. Runtime metadata omits local executable paths. The numerical accounting export omits operational prose while preserving every charged amount through the stated historical cutoff. Original files remain local and unchanged.

No model-generated label is supplied to the independent truth-table checker. Test gold/correctness is excluded from learner inputs, except when computing evaluation labels after predictions are fixed. Training-only correctness-probe labels are explicitly permitted by the protocol.
