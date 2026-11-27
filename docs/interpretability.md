
# Genomic interpretation

The attribute command supports the unperturbed soybean14460 fold with both fitted priors. It combines absolute RidgeCV coefficients, XGBoost feature importances and the sum over held-out samples of absolute genotype times the genotype gradient of the fused prediction. Each branch is divided by its maximum when positive. The final combination uses the stored per-trait ensemble weights. Inputs are checked against the training fingerprint.

Exported SNP indices are zero-based matrix columns. Verify a dataset-specific marker map and genome build before joining these indices to annotation or QTL tables. For a regional perturbation, supply a verified column list to fixed masking and rerun the affected folds. Use the same folds and equal-size control lists to assess excess predictive loss. Attribution, positional overlap and predictive loss describe model behavior and nominate follow-up hypotheses.
