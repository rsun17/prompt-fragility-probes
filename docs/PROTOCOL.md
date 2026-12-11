# Final signed-degradation protocol

## Question and chronology

H1 retains the original proposal's core question: does hidden-state information from one independently sampled original response improve prediction of signed mean accuracy degradation beyond a strong validation-selected baseline?

Early greedy formatting pilots and a failure-discovery redesign were superseded before this main experiment. Pilot structures are excluded from the main panel. On November 22, before the main data collection, the 0.5 estimated noise-ratio threshold was changed from a gate to a reported diagnostic. The fixed balanced panel and H1 remained intact. A post-results Supplement A refined measurements on existing test structures; it did not redefine the original main result. H2 and subsequent saved-data diagnoses are exploratory.

## Units and labels

- 120 unique structures, split 60 training / 24 validation / 36 test before model responses.
- Satisfiable Boolean entailment, at most eight atoms, balanced YES/NO labels and chain/general-Boolean generation modes.
- One original feature response per structure; its correctness does not determine inclusion.
- Two measurement blocks, A and B. Each block contains four independent original responses plus one response to each of four variants in each of three rewrite families: reorder, rename, template.
- 32 measurements plus one feature response per structure: 3,960 main responses.
- The feature response is excluded from accuracy-label measurement.
- For family f, delta_f = measured original accuracy minus measured family-f accuracy. H1 predicts the mean of the three delta_f values. Accuracy improvements produce negative values and are retained.
- Family-level effects and the largest estimated family decline are diagnostic summaries. Opposing directions may cancel in the signed mean; noisy family maxima are not population worst-case guarantees.

Logical equivalence is checked by the production solver and a separately implemented exhaustive truth-table checker. The exported checker receives only ASTs and record IDs. Human semantic-review records are not included.

## Model and answer handling

The exact model revision and generation settings are in `data/main/config.json`. The final sampling policy is temperature 0.7, top-p 1, top-k 0, repetition penalty 1, one beam, FP16, batch one, maximum 1,024 tokens. MPS uses eager attention. No quantization or outcome-dependent stopping is applied.

The original explanation prompt requests a final YES/NO answer. `normalized_answer_v1` applies the fixed, conservative normalization rules in `src/prompt_fragility/answer_readout.py`; `strict_final_v1` is the sensitivity reading. Ambiguous, missing, and truncated answers count as incorrect. Normalization is not semantic grading and never rescues a truncated response.

Prompt and answer representations are saved for layers 9, 18, 27, and 36. Valid answers use the frozen label-token alignment; unreadable responses use the specified last-token fallback, with missing confidence recorded explicitly. All feature, parser, and confidence checks are technical measurements, not human attestations.

## Fitting and selection

Only training/validation measurement targets enter fitting. All transforms and vocabularies are fitted on the corresponding training rows. Gold and correctness fields are removed from validation/test feature views; the correctness-probe baseline uses training original-response correctness only.

Baseline candidates include a training mean, observable-feature ridge and trees, original-answer TF-IDF ridge, prompt-representation ridge, and a training-only correctness probe. The candidate grids are fixed in the config: ridge alpha {0.1,1,10,100,1000}, text vocabulary limits {128,512,2048,4096}, tree depths {1,2,3,4}, and three grouped folds. Observable features include the available confidence, length, and visible difficulty signals. Raw margin/entropy scores are not treated as calibrated predictions of signed degradation.

The lowest validation MSE selects B0. Training residuals come from grouped out-of-fold B0 predictions. A standardized answer-state ridge correction is selected on validation from the fixed layers/alpha grid, giving B0+h. No test outcomes are used to choose this model. The final H1 baseline is answer-text ridge (alpha 100, vocabulary limit 128); the correction uses layer 36 and alpha 1000.

For H2, each family is held out in turn; training targets average the other two families. Evaluation uses the held-out family's signed change. All H2 intervals use synchronized structure resampling, and all H2 conclusions are exploratory. One training-target permutation is a diagnostic control, not a calibrated permutation p-value.

## Evaluation and stability

H1 reports mean squared error and baseline MSE minus augmented MSE, with 10,000 paired group-bootstrap replicates (seed 2026112205). Positive gains favor hidden states. The interval conditions on the fitted predictors, observed measurement procedure, and test structures; it does not incorporate variation from refitting all models or sampling all possible rewrites.

After predictions were fixed, 20 prespecified test structures received two additional original feature responses: 40 responses total. Prediction ranges and ranking/averaging diagnostics assess single-response instability. Stability is reported and is not an extra H1 admission gate.

Supplement A adds two balanced blocks, C and D, on the same 36 test structures: 1,152 responses. Main predictions remain fixed. Old-only, new-only, and pooled targets are evaluated with shared bootstrap indices, under both answer parsers. This is post-results measurement refinement, not independent confirmation on new structures.

Three-response averaging uses the same 20 stability structures and fixed per-response predictions. Current-response correctness and failure-source decomposition were specified after the main result and use separate exploratory training/validation-selected readouts. More favorable diagnostic comparisons must not be presented as support for the original H1.

## Execution and accounting

Historical measurement collection used two independent label workers; internal-feature extraction ran alone. Each worker retained batch size one. Per-record seeds, an ordered durable writer, and recovery checks prevented duplicated scientific observations. Cache cleanup checked that CPU/MPS random-generator states were unchanged.

The final collected records, seeds, feature arrays, and runtime observations are retained verbatim where possible. Derived public technical metadata removes local executable paths and operational notes. The 60-hour plan and 65-hour ceiling include the migrated study ledger; the exact numerical scope is documented in `data/system/budget_sessions.json`.
