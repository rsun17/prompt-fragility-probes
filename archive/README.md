# Historical technical source archive

Except for replacing one absolute Python-executable path with `sys.executable`, these Python files are exact copies of the technical execution and analysis code used while the study was conducted. Their original hashes/relative paths appear in `provenance/SOURCE_HASHES.json`. This archive includes no human-review record, authorization receipt, paper, poster or recording.

The original launchers expected local `runs/` and `private_validation/` operational layouts. They are preserved as source provenance and should not be invoked as the portable workflow. Use `python -m prompt_fragility.repro.replay` and `.refit` for complete saved-data reproduction, or the documented `.collect` serial wrapper for an intentional fresh recollection.

The mathematical helper functions used by the portable analysis were extracted without editing their bodies. Imports and file routing were separated from local operational dependencies. The original two-worker scheduler, MPS memory guard, budget accounting, direct confidence verification, and recovery tests are retained here for inspection. The portable wrapper is new packaging code, not the historical runtime whose performance is reported.
