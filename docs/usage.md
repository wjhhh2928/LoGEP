
# Command line usage

Use `logep --help` and `logep COMMAND --help` for arguments. The training commands require `--dataset`. The output defaults to results and the input root defaults to data. The selected fold is one-based. The CLI accepts one explicit hyperedge count for train and ablate and a list for sweep. The actual run writes the resolved settings to each fold.

- `train` fits one configuration. Use `--condition base|oof|local|global|full` to select an architecture.
- `sweep` changes hyperedge count and reuses compatible base fits.
- `ablate --experiment component|snp-order|training-ratio|missing` runs the requested condition. `--condition` selects one architecture and `--ratios` or `--rates` selects fractions.
- `summarize --experiment-dir PATH --output FILE.csv` groups completed folds by run and trait, then reports mean, sample SD and valid fold count for each metric.
- `plot --source TABLE.csv --x COLUMN --y COLUMN --output FIGURE.png` plots an existing table and exports the plotted fields.
- `predict --fold-dir PATH --genotypes NEW.npy --output FILE.csv` takes genotypes in the same SNP order and emits one row per input sample.
- `attribute --fold-dir PATH --data-root PATH --output FILE.csv` calculates fold attribution for the unperturbed soybean14460 model.

Provide `--positional` only after verifying row order for tables without sample IDs. Use `--mask-file FILE` to replace specific zero-based column indices for fresh training and test prediction. Use --mask-replacement fit-mode to estimate one constant per column on the fit partition. The default constant is zero. Use directories you control for checkpoint and training artifacts. Local joblib artifacts can execute code when loaded.
