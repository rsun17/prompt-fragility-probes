# Data inventory and interpretation

There are 5,152 scientific responses: 3,960 main-study responses (120 feature responses plus 3,840 outcome measurements), 40 independent stability feature responses, and 1,152 Supplement A outcome measurements. The additional panels reuse existing structures. They do not increase the independent main-test sample beyond 36.

`data/main/` contains the 120-structure panel, its 12 rewrites per structure, both fixed measurement blocks, and frozen analysis artifacts. `excluded_from_main.json` lists all 100 pilot structure IDs without including their old experimental responses. No main item was selected based on original-response correctness.

`data/supplement_a/` contains only the two additional balanced blocks for all 36 test structures. The 1,152 old test measurements can be selected from main responses and are not duplicated here. The fixed prediction file is retained for provenance.

`data/three_response/` contains fixed 3-by-20 prediction arrays and exploratory comparisons. `data/offline_diagnostics/` contains fixed correctness/failure-source prediction arrays, selection evidence and transparent baseline-class comparisons. All test outcomes are published for reproducibility; none of these data should be treated as a fresh unseen evaluation set for subsequent model selection.

`data/system/` contains 1,152 supplemental per-answer memory observations, the runtime-session records, and a numerical export of the study budget through the supplemental verification. Process allocation snapshots do not measure whole-machine peak memory. Session wall times include startup/coordination as recorded and cannot establish a controlled speedup.

Raw scientific records, features, predictions and historical results are copied unchanged. Derived system metadata and protocol exports are labeled in the documentation/provenance. No model weights or serialized fitted estimators are included. The public replay and refit commands require no private notebook, authoring file, approval receipt or human-review record.

One original feature row retains a failed full-forward confidence comparison. Its alignment and hidden-state checks passed; two saved incremental-token replays and the corrected production verifier resolved the numerical comparison without generating a new response or editing the original row. `data/main/technical_checks/` preserves that numerical evidence, and the portable replay explicitly verifies it. This is a technical computation record, not a manual-review record.
