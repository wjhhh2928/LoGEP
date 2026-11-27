
"""Local prediction, attribution and result export."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import yaml

from .data import load_data
from .model import LoGEP
from .training import CONDITIONS, apply_transform, base_predict, hash_file, infer, load_weights, make_loader


def load_fold(directory):
    directory = Path(directory)
    cfg = yaml.safe_load((directory / "resolved_config.yaml").read_text())
    saved = load_weights(directory / "best.pt")
    base = joblib.load(directory / "base.joblib")
    if saved["fingerprint"] != base["fingerprint"]:
        raise ValueError("Model and prior estimators originate from different folds")
    model = LoGEP(len(base["traits"]), cfg["hyperedges"], cfg, CONDITIONS[cfg["condition"]])
    model.load_state_dict(saved["model"])
    return cfg, model.eval(), base


def prepared_inputs(x, cfg, base):
    if x.ndim != 2 or x.shape[1] != base["width"] or np.isinf(x).any():
        raise ValueError("Expected the model's original SNP column count and order")
    if cfg["missing_genotype"] is not None:
        x = np.where(x == cfg["missing_genotype"], 0, x)
    x = apply_transform(np.nan_to_num(x, nan=0.0), base["permutation"], cfg["mask"], base["mask_values"])
    estimators = base["estimators"]
    priors = base_predict(estimators, x, len(base["traits"]))
    if estimators:
        priors = tuple((a - base["mean"]) / base["scale"] for a in priors)
    return x, priors


def predict(directory, genotypes, output):
    cfg, model, base = load_fold(directory)
    raw = np.load(genotypes, allow_pickle=False).astype("float32")
    x, priors = prepared_inputs(raw, cfg, base)
    y = np.zeros((len(x), len(base["traits"])), dtype="float32")
    finals, _, _ = infer(model, make_loader(x, priors, y, cfg["batch_size"]), "cpu")
    pd.DataFrame(finals * base["scale"] + base["mean"], columns=base["traits"]).to_csv(output, index=False)


def _normalise(values):
    maximum = np.max(values)
    return values / maximum if maximum > 0 else values


def attribution(directory, data_root, output):
    cfg, model, base = load_fold(directory)
    if cfg["dataset"] != "soybean14460" or cfg["shuffle_snps"] or cfg["mask"] or cfg["missing_rate"]:
        raise ValueError("Attribution requires the unperturbed soybean14460 model")
    if cfg["condition"] != "full" or cfg["base_mode"] != "ridge-xgb":
        raise ValueError("Combined attribution requires the full Ridge and XGBoost ensemble")
    data = load_data(data_root, cfg["dataset"], positional=cfg["positional"],
                     missing_genotype=cfg["missing_genotype"])
    provenance = json.loads((Path(directory) / "provenance.json").read_text())
    if [hash_file(p) for p in data.paths] != provenance["data_sha256"]:
        raise ValueError("Attribution input fingerprint differs from the training input")
    split = pd.read_csv(Path(directory) / "split.csv")
    idx = split.loc[split.subset == "test", "row_index"].to_numpy()
    x, priors = prepared_inputs(data.x[idx], cfg, base)
    loader = make_loader(x, priors, data.y[idx], cfg["batch_size"])
    all_traits = []
    weights = torch.softmax(model.global_ensemble_weights / cfg["gate_temperature"], -1).detach().numpy()
    for i, trait in enumerate(base["traits"]):
        gradient = np.zeros(x.shape[1], dtype=np.float64)
        for batch, ridge, xgb, _ in loader:
            batch.requires_grad_(True)
            prediction, _, _, _ = model(batch, ridge, xgb)
            derivative, = torch.autograd.grad(prediction[:, i].sum(), batch)
            gradient += (derivative * batch).abs().sum(dim=0).detach().numpy()
        learner = base["estimators"][i]
        scores = np.vstack([_normalise(np.abs(learner[0].coef_)),
                            _normalise(learner[1].feature_importances_), _normalise(gradient)])
        all_traits.append(pd.DataFrame({"trait": trait, "snp_index_0based": np.arange(x.shape[1]),
                                       "ridge_score": scores[0], "xgb_score": scores[1],
                                       "deep_gradient_input_score": scores[2],
                                       "weighted_attribution": weights[i] @ scores}))
    pd.concat(all_traits, ignore_index=True).to_csv(output, index=False)


def summarize(directory, output):
    frames = []
    directory = Path(directory)
    for path in sorted(directory.rglob("fold_metrics.csv")):
        status = path.with_name("status.json")
        cfg_path = path.with_name("resolved_config.yaml")
        if not status.is_file() or not json.loads(status.read_text())["complete"]:
            continue
        cfg = yaml.safe_load(cfg_path.read_text())
        frame = pd.read_csv(path)
        frame.insert(0, "run", str(path.parent.parent.relative_to(directory)) if path.parent != directory else ".")
        for key in ("dataset", "condition", "hyperedges", "seed"):
            frame[key] = cfg[key]
        frames.append(frame)
    if not frames:
        raise ValueError("No completed folds found")
    combined = pd.concat(frames, ignore_index=True)
    keys = ["run", "dataset", "condition", "hyperedges", "seed", "trait", "branch"]
    if combined.duplicated(keys + ["fold"]).any():
        raise ValueError("Duplicate run and fold records")
    records = combined.groupby(keys, dropna=False)[["pcc", "mae", "rmse"]]
    result = records.agg(["mean", "std", "count"])
    result.columns = ["_".join(c) for c in result.columns]
    result.to_csv(output)


def plot_table(source, output, x, y, group=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = pd.read_csv(source)
    cols = [x, y] + ([group] if group else [])
    source_output = Path(output).with_suffix(".source.csv")
    if source_output.resolve() == Path(source).resolve():
        raise ValueError("Choose an output name different from the input")
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    datasets = data.groupby(group, sort=False) if group else [(None, data)]
    for key, subset in datasets:
        ax.plot(subset[x], subset[y], linestyle="none", marker="o", label=key)
    if group:
        ax.legend()
    ax.set(xlabel=x.replace("_", " "), ylabel=y.replace("_", " "))
    fig.savefig(output, dpi=180)
    plt.close(fig)
    data[cols].to_csv(source_output, index=False)
