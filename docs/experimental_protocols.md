
# Experimental protocols

Outer fold indices follow shuffled KFold. A reproducible subset of the outer training rows monitors early stopping. Both prior models use labels and scaling from their own inner fitting partition, then are refit on the outer fit subset. The fit subset supplies the common fusion target scale.

Component configurations include the neural base, base plus the cross-fitted token, an OOF plus local-only model, an OOF plus global-only model, and the full ensemble. The deep branch is reported in each run. Missingness masks are applied to monitor and held-out features by the same seeded procedure. The prior models and the deep branch see the masked features. Fixed masking replaces the specified columns during fitting, monitoring and prediction. Fit-mode replacement estimates the constant per column from the fit rows only. The training-fraction protocol subsamples before making the monitor split.

SNP-order runs change column order with the same seeded permutation across folds. RidgeCV and XGBoost are fitted again because XGBoost column subsampling can depend on order. Hyperedge sweeps share base fits only when the input fingerprints, folds, transforms, seed, runtime and prior settings match. A locus selected using full-cohort attribution yields exploratory results.
