
# Installation

Use Python 3.10+, a compatible PyTorch build and the dependencies in pyproject.toml. Install with `python -m pip install -e ".[test]"` from the repository root. Conda users can run `conda env create -f environment.yml` from the root and activate `logep`.

The local diagnostic environment uses Windows with Python 3.10.9, PyTorch 1.12.1 CPU , scikit-learn 1.2.1 and XGBoost 2.1.4. See the test report delivered with a validated build for dependent backends and runtime results. A compatible CUDA build is required for `--device cuda`. GPU training and timings require a separate run.
