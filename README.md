
# LoGEP

LoGEP predicts multiple crop phenotypes from genotype matrices. It combines cross-fitted RidgeCV and XGBoost predictions with a one-dimensional feature pyramid, local sequence aggregation, learned global hyperedges and a multi-gate mixture of experts. The final prediction combines the three branches with learned trait-level weights. The coordinate-free local and global aggregations model predictive features.

## Installation

Use Python 3.10 or newer in a clean environment. Install the CPU build of PyTorch or a CUDA build compatible with the experimental system, then install LoGEP.

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

## Quick start

This diagnostic generates 50 synthetic samples and runs one fold on CPU with Ridge enabled and the XGBoost input replaced by its fold-local mean.

```bash
logep train --dataset synthetic --config configs/models/synthetic.yaml --fold 1 --output synthetic-results
logep summarize --experiment-dir synthetic-results --output synthetic-summary.csv
logep plot --source synthetic-summary.csv --x hyperedges --y pcc_mean --group trait --output synthetic-pcc.png
```

For a complete synthetic Ridge/XGBoost fold use the same command with the default prior configuration and a separate output directory.

## Data and training

Prepare paired files as described in [Data preparation](docs/data_preparation.md). Supported dataset profiles are `soybean14460`, `maize244`, `soybean192`, `rice529` and `wheat406`.

```bash
logep train --dataset rice529 --data-root data --positional --hyperedges 10
logep sweep --dataset rice529 --data-root data --positional --hyperedges 10 11 12 --dry-run
logep ablate --dataset rice529 --data-root data --positional --experiment component --condition local --fold 1
logep ablate --dataset soybean14460 --data-root data --positional --experiment snp-order --condition full
logep ablate --dataset soybean14460 --data-root data --positional --experiment training-ratio --ratios 0.8
```

A training run defaults to five outer folds for one dataset and one hyperedge count. Supply `--fold`, `--epochs`, `--batch-size`, `--seed`, `--device` or a YAML configuration to change the requested run. Use `--resume` with the original configuration. See the [CLI guide](docs/usage.md) and [reproduction guide](docs/reproduction.md).

## Repository structure

- `logep/` contains data readers, model, losses, nested evaluation, CLI and analysis.
- `configs/` contains model and dataset settings.
- `tests/` contains synthetic CPU tests.
- `scripts/` contains the checksum-verifying benchmark downloader.
- `docs/` describes data preparation, evaluation and genomic interpretation.

Each fold records its resolved configuration, provenance, split, fit and monitor logs, test predictions, fold metrics, mean expert gates, and local checkpoints. The archive reports PCC, MAE and RMSE per trait. Training memory scales with the sample-by-marker matrix. Read [Installation](docs/installation.md) for tested environment details and [Genomic interpretation](docs/interpretability.md) for soybean14460 attribution and candidate masking.

## Citation and contact

Cite the archived software version and commit used for an analysis. [CITATION.cff](CITATION.cff) supplies software metadata. Use GitHub Issues after the repository opens.

The software distribution license is pending rights-holder selection. See [Third-party notices](THIRD_PARTY_NOTICES.md).
