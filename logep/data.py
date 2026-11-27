
"""Read genotype and phenotype pairs while making alignment explicit."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATASETS = ("soybean14460", "maize244", "soybean192", "rice529", "wheat406", "synthetic")


@dataclass
class Data:
    x: np.ndarray
    y: np.ndarray
    ids: np.ndarray
    traits: list[str]
    paths: tuple[Path, Path]


def _table(path, **kwargs):
    return pd.read_csv(path, sep="\t" if path.suffix.lower() == ".tsv" else ",", **kwargs)


def load_data(directory, dataset, *, positional=False, genotype=None, phenotype=None,
              missing_genotype=None):
    folder = Path(directory) / dataset
    if genotype is None:
        genotype = folder / f"{dataset}_gen.npy"
        if not genotype.is_file():
            genotype = genotype.with_suffix(".csv")
    genotype = Path(genotype)
    phenotype = Path(phenotype) if phenotype else folder / f"{dataset}_phe.csv"
    y = _table(phenotype, dtype={"sample_id": str})
    have_ids = "sample_id" in y
    x_ids = None
    if genotype.suffix.lower() == ".npy":
        x = np.load(genotype, allow_pickle=False).astype(np.float32, copy=False)
    elif have_ids and not positional:
        table = _table(genotype, dtype={"sample_id": str})
        if "sample_id" not in table:
            raise ValueError("The genotype table requires a sample_id column")
        x_ids = pd.Index(table.pop("sample_id"), name="sample_id")
        x = table.to_numpy(dtype=np.float32)
    else:
        x = _table(genotype, header=None, dtype=np.float32).to_numpy()
    if have_ids:
        y_ids = pd.Index(y.pop("sample_id"), name="sample_id")
        if y_ids.hasnans or not y_ids.is_unique:
            raise ValueError("Phenotype sample IDs must be unique and present")
    if x_ids is not None:
        if x_ids.hasnans or not x_ids.is_unique or set(x_ids) != set(y_ids):
            raise ValueError("Genotype and phenotype sample IDs must match one to one")
        y.index = y_ids
        y = y.reindex(x_ids)
        ids = x_ids.to_numpy(dtype=str)
    elif positional:
        ids = y_ids.to_numpy(dtype=str) if have_ids else np.arange(len(y)).astype(str)
    else:
        raise ValueError("Use sample_id in both CSVs, or explicitly accept positional order")
    if x.ndim != 2 or x.shape[0] != len(y) or x.shape[1] < 16 or not y.shape[1]:
        raise ValueError("Expected aligned sample rows, at least 16 SNPs and one trait")
    if missing_genotype is not None:
        x = np.where(x == missing_genotype, 0, x)
    if np.isinf(x).any():
        raise ValueError("Infinite genotypes are unsupported")
    x = np.nan_to_num(x, nan=0.0)
    targets = y.to_numpy(np.float32)
    if np.isinf(targets).any():
        raise ValueError("Infinite phenotypes are unsupported")
    return Data(x, targets, ids, list(y.columns), (genotype, phenotype))


def synthetic(directory, seed=42):
    folder = Path(directory) / "synthetic"
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 3, size=(50, 32))
    y = x[:, :2] + rng.normal(size=(50, 2))
    ids = [f"synthetic_{i:03}" for i in range(len(x))]
    for kind, values, columns in [
        ("gen", x, [f"snp_{i}" for i in range(x.shape[1])]),
        ("phe", y, ["synthetic_trait_a", "synthetic_trait_b"]),
    ]:
        table = pd.DataFrame(values, columns=columns)
        table.insert(0, "sample_id", ids)
        table.to_csv(folder / f"synthetic_{kind}.csv", index=False)
