
# Troubleshooting

- A sample ID mismatch requires inspecting source IDs and genotype orientation before setting positional mode.
- Check the number of observed traits within each training partition if cross-fitting rejects a sparse target.
- Set CPU threads and XGBoost thread counts explicitly to match available resources.
- A fingerprint error indicates a different run. Choose a fresh output directory, restore the original inputs, or intentionally restart with force.
- If a checkpoint fails to load, verify the run environment and the paired base estimator artifact came from the same fold.
