# Release checks

1. Compare the proposed tree with the verified GitHub `main` base commit.
2. Reject papers, posters, recordings, human-review records, credentials, caches, fitted-model pickles and model weights from the payload.
3. Verify exported data hashes, unique IDs/seeds, split isolation, model revision/config hashes and both answer parsers.
4. Regenerate all fixed main prompts and schedules, and check every variant with the independent truth-table implementation.
5. Replay original H1, exploratory H2/control, stability, Supplement A, three-response diagnostics, correctness/failure-source diagnoses and baseline-class transparency.
6. Refit the frozen numerical predictors from saved features and compare selections/predictions without reading test outcomes for fitting.
7. Run active unit/integration checks, including damaged-data rejection and saved-prefix recovery using synthetic engines.
8. Repeat the documented commands from a relocated copy with no original private run folders available through the entrypoints.
9. Verify that original repository files and all historical experimental results remain unchanged.
10. Present the exact manifest, diff, repository/branch and commit identity before any upload.

The release validation is software and saved-data reproduction. It is neither new scientific evidence nor a new human semantic-review attestation.
