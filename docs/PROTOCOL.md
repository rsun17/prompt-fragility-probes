# Research protocol v0.1 — awaiting pilot freeze

Owner and sole author: Ruihan Sun. Internal delivery: 2026-11-30. Effort: at least 20 hours/week. GPU spending ceiling: USD 100 (pilot 15, main 65, reserve 20). First environment: existing Colab free GPU quota. No paid fallback is authorized.

## Revision from the original proposal

The original proposal studies signed degradation under repeated stochastic decoding. The accepted revision asks whether a single original answer helps allocate a limited budget for discovering failures under equivalent prompts. It retains the frozen model, hidden-state probes, and reorder/rename/template families, but uses greedy decoding and a binary fixed-panel event. Repeated identical-original consistency and random-decoding A/B sampling are removed. This is a substantive research revision, not an empirical finding. Original PDFs and TeX remain untouched outside this repository.

## Estimand and population

The population is source-correct, satisfiable Boolean entailment problems with at most eight atoms. YES means every satisfying assignment entails the query; NO includes both contradicted and undetermined queries. Controlled English uses explicit scope and inclusive OR. The generator balances gold labels within each prescreening split as closely as possible, mixing NO subtypes. Label balance after correctness screening is not forced. All statements concern this generated distribution.

Generator `boolean_mixture_v2` fixes an approximately 50/50 mixture of implication chains and general satisfiable Boolean constraints within each logical-status stratum. Queries remain literals; original premise order is shuffled. This replaces the initial implementation whose complex expressions were only distractors. A literal-forward-chaining diagnostic is reported by `validate_manifest`; it is not used to reject samples or tune an accuracy target. The pilot has 50 cases of each mode. Interpretation must account for both modes rather than claiming unrestricted Boolean reasoning.

One source per structural group; one of train/validation/test is assigned before model calls. The structural fingerprint is invariant to alpha-renaming, premise ordering and commutative operand ordering. A graph-color fingerprint can reject nonisomorphic collisions conservatively; it is not a complete characterization of semantic or task-family similarity. This limitation must be reported. Pilot uses a distinct split and seed; main generation excludes every pilot fingerprint.

The v2 group key additionally ignores outer query polarity to keep complementary-query siblings together. Exact AST hashes are retained separately. Associative equivalences and arbitrary logically equivalent formulas are not exhaustively canonicalized. Name substitutions use four fixed disjoint pools, so tokenizer effects belong in the error analysis.

Model: Qwen/Qwen2.5-3B-Instruct at `aa8e72537993ba99e69dfaafa59ed015b17504d1`; matching tokenizer; FP16; CUDA eager attention; greedy generation; batch size 1; at most 128 output tokens. Log software/hardware and effective generation parameters. Required final format: `Answer: YES` or `Answer: NO`. Semantic errors, missing/ambiguous labels and truncation are recorded separately. The primary failure event includes all errors; report their breakdown before interpreting utility.

Each family has four distinct nonoriginal variants. The manifest fixes interleaved family order: reorder-1, rename-1, template-1, ..., template-4. Each group contributes at most one discovery. Stop that group at its first observed failure.

## H1 and models

`Y_any12 = 1` if at least one of the twelve variants fails. H1 compares B0+h to the strongest validation-selected baseline policy at 20% of the complete eligible test-panel runtime. Baselines include random group order, random breadth-first testing, margin, entropy, observable difficulty/length, answer text, prompt-token states, and a correctness probe trained only on training originals (including their incorrect cases).

Select predictive B0 on validation, generate grouped out-of-fold B0 residuals on training, and fit hidden-state ridge correction. Layers: 9/18/27/36. Ridge grid: 0.1/1/10/100/1000. Correctness-probe predictions used in fitting must themselves be cross-fitted within the appropriate outer training fold. Vocabulary, imputation, scaling and hyperparameters must not use test outcomes.

An additional two-paid-peek comparator is a declared adaptation of confidence-based prompt screening, not an exact MuCS reproduction. It uses the first two scheduled variants, immediately credits a discovered failure and stops that group, otherwise ranks remaining groups by uncertainty in the mean normalized YES probability. Both calls are charged, and already queried items are not repeated. It enters H1 only and is reported separately from the original-only baseline selection.

## H2

For each held-out family, independently repeat training and validation using the other two families. Training includes two family-specific rows per group; each label is any failure among four variants. All fold splits remain grouped by structure. Validation averages two separate four-variant family audit episodes, including screening cost in each. Evaluate the held-out four-variant episode on held-out structures. No H1-selected layer or held-out-family outcome is reused for H2 tuning.

## Cost and uncertainty

Reference panel time sums measured generation plus common per-query processing, excluding prompt/answer representation replay. Original screening is a common sunk prerequisite and is separately reported for all screened candidates. Selected prompt/answer feature replay, prediction and sorting are deducted from the incremental audit budget. Collecting all candidate features is research overhead; policy replay charges only each policy's inputs. Report startup, warmup, complete source scan, training, feature capture and exhaustive panel collection, with hardware and batch size. Do not call simulated savings actual money saved.

If a query ends after the budget boundary, its attempt is charged but its result earns no discovery at that budget. No later query is started. Random policies use the fixed seed list in configuration. Primary interval: 10,000 paired structure-group bootstrap replicates with policy ordering and budget replay recomputed. Fit models and panels remain fixed; this is not uncertainty over retraining, stochastic decoding or arbitrary future paraphrases. All three H2 comparisons share resampling indices for their secondary average. No claim of three independent replications or unadjusted family-wide significance.

## Pilot and stopping

Pilot: 100 independent candidate groups, all excluded from main. Measure source pass rate, any-failure prevalence, error types, actual wall time and feature cost. Do not choose difficulty based on whether probes win. Main target is the largest of 400/600/800 that fits `1.25 * estimated_main_cost <= 65`, with at most 2N candidates and split quotas 60/20/20. Free Colab runtime availability is a separate feasibility constraint; zero hourly billing does not guarantee completion. If a split quota cannot be met within its candidate allotment, stop and report infeasibility rather than silently overscreening.

Required before main: user-authored independent checker agrees; human template review complete; parsing/token alignment verified; deterministic GPU repeat/resume check passes; pilot has analyzable source-correct groups and both positive/negative failure events; cost and protocol reviewed. No test-driven optional stopping, added samples for significance, or repeated difficulty tuning against the test set. If the minimum design is unaffordable or labels are uninformative, deliver a measurement/feasibility-boundary study.

## Reporting gates

Target paper: 9 pages of NeurIPS-style body (course range 8–10) plus references. Poster: default 48 × 36 inches landscape pending course dimensions. Course final date is not verified; November 30 is internal. Publication potential depends on meaningful gains beyond strong baselines and full costs; no causal or general reliability claim. Second model or external task follows course completion only if warranted.

Real result interpretation, user validation, paper stage approval, citation/data integrity review, peer review, revision, re-review and final integrity check remain required. Engineering fixtures do not fulfill any empirical gate.
