
# Reproduction and run provenance

This release candidate implements a nested evaluation protocol. Match archived results to the corresponding historical script, raw input fingerprint and fold files. Correcting early stopping, triplets and optimization changes estimates relative to earlier implementations.

Each fold writes a split table, configuration, environment versions, code and input SHA-256 values, epoch log, test predictions, metrics, expert weights and best/last checkpoints. Inner cross-fitted base predictions are stored in inner_oof.npz. A complete status is written after all result files. The code records the Git commit when run from a checkout.

`--resume` requires the same configuration, data and code hashes. A matching completed fold is reused, and an interrupted fold resumes from its last saved epoch. `--force` explicitly restarts training for the chosen fold. Independently fingerprinted base fits remain reusable. If a process left a .running marker, verify it has exited before removing that marker from its fold directory.

The outer evaluation excludes test observations from checkpoint selection, feature fitting and phenotype scale estimation. Fold means and pooled prediction metrics are different estimands. The summary uses sample SD across valid folds. Fit-only cross-fitted predictions are a separate output.
