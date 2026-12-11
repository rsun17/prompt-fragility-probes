# Implementation contracts

This is an implementation-stage research project. Synthetic fixtures never constitute empirical results.

Package: `prompt_fragility` (Python 3.11+). Configuration is JSON. Shared constants: families `reorder`, `rename`, `template`; splits `train`, `validation`, `test` (or `pilot`).

## Manifest

`generate.make_manifest(config, exclude_structures=None) -> list[dict]` and `generate.validate_manifest(records) -> dict`.
Each record has `record_id`, `source_id`, `structure_id`, `split`, `family` (`original` or a family), `panel_order` (-1 for original, otherwise 0..11 interleaved by family), `prompt`, `gold` (`YES`/`NO`), `ast`, `n_atoms`, `n_premises`. Twelve distinct non-original renderings per source. Identity and splits precede inference. `config['dataset']` contains `seed`, `candidates`, `max_atoms`, `variants_per_family` (4), `split_ratios` ([.6,.2,.2]), and `phase` (`smoke`, `pilot`, `main`). Pilot records use split pilot. Source ID is stable; structure identity must be alpha-renaming/premise-order invariant. Exclusion set contains structure IDs from earlier pilot/manifests.

## Inference

`inference.run_inference(config, records, output_dir, *, backend='hf', max_records=None) -> dict` writes append-only `responses.jsonl`, `runtime.json`, and `features/*.npz` (atomic before response). Config contains `model`: `name` (`id` also accepted), pinned `revision`, `dtype` ('float16'), `device` ('cuda'), `layers` ([9,18,27,36]), `max_new_tokens` (128), `batch_size` (1); `dataset.eligible_target` optional, candidate cap is manifest; `run_id` defaults to phase + hash prefix; `config_hash` supplied by CLI.

Each response record includes manifest identity fields, `response`, `answer`, `correct`, `error_type` (null/semantic/missing/ambiguous/truncated), `elapsed_s` (warm synchronized serial generate runtime), `input_tokens`, `output_tokens`, `config_hash`, `backend`, `synthetic`, `observables` (numeric dict including margin, entropy, answer_logprob, predicted_yes, lengths, counts, missingness), `feature_costs` (`prompt_s`, `answer_s`, overhead actual measured), and relative `feature_path` for original responses only. NPZ arrays `prompt_9`, `answer_9`, etc. `answer_s` includes the full replay required for answer features; `prompt_s` is independently measured prompt-only replay. Confidence measured before consuming label; answer h after consuming actual label. Invalid source features use last non-special token. All rows retain raw responses.

Run originals in preassigned splits; stop screening at per-split eligible quotas (60/20/20 of target) or candidate cap. Run variants ONLY for source-correct selected originals. Resume refuses any config/manifest/model/runtime incompatibility, validates existing IDs and features, and never duplicates a response. Timings from different hardware/software environments must not be silently pooled. `fixture` backend is allowed only phase smoke, marked synthetic everywhere, and independent from scientific inference. No networking, purchases or uploads in project code.

## Learning

`learning.fit_predict(config, source_rows, panel_rows, *, feature_dir, utility) -> dict`.
Source rows include ALL screened originals (failed train sources needed for correctness probe). Panel rows contain completed variants. Root loads JSONL; feature_dir is the run directory. `utility(scores, eligible_source_rows, panel_rows, policy='ranked', feature_kind='none', prediction_s=0.0) -> float` supplied by root audit layer, scores as `{source_id: float}`; returns validation discovery rate at 20% measured runtime including feature costs.

Return JSON-serializable metadata and per-source scores for every original-only predictor and B0+h on validation/test, selected predictor B0 and strongest baseline policy, chosen hyperparameters, training cost and ranking/prediction cost measurements. H1 uses Y_any12. H2 independently refits each family exclusion, using two per-family Y_any4 observations per training group; validation utility averaged separately across the two seen families. Never reuse all-family selections in H2. All stacking/correctness/preprocessing fit inside grouped training folds. Candidate layers and alpha grid fixed in config. Any incomplete panel is a hard error (not silently interpreted as a pass).

CLI real inference requires an external `--manifest-sha256`. `validation.load_verified_manifest()` checks file identity and production invariants from one byte snapshot, then passes those parsed records to inference. Only technical `manifest_verification.json` metadata is written. Personal validation workflow, checker, review records and receipts are local-only. Hash identity is not evidence of human review.
