
"""Nested evaluation, cache validation and resumable fold training."""

import hashlib
import inspect
import importlib.metadata as metadata
import json
import os
import platform
import random
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, train_test_split
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .losses import DynamicMultiTaskLoss, trait_triplet
from .metrics import fold_metrics
from .model import LoGEP

DEFAULTS = dict(seed=42, folds=5, inner_folds=5, monitor_fraction=0.1, epochs=250,
                patience=40, batch_size=16, learning_rate=0.0004, device="auto",
                cnn_base_dim=32, patch_size=15, patch_stride=5, local_window_sizes=[15, 11],
                num_experts=4, expert_dim=64, triplet_margin_scale=0.15, triplet_weight=0.05,
                gate_temperature=1.0, hyperedges=10, base_mode="ridge-xgb",
                xgb_jobs=1, xgb_estimators=100, augmentation=True)
CONDITIONS = {
    "base": (False, False, False, False),
    "oof": (True, False, False, False),
    "oof-hg": (True, True, True, False),
    "full": (True, True, True, True),
}


def hash_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def signature(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def load_weights(path, device="cpu"):
    # Old torch releases can read these locally generated checkpoints via pickle.
    kwargs = {"weights_only": True} if "weights_only" in inspect.signature(torch.load).parameters else {}
    return torch.load(path, map_location=device, **kwargs)


def environment():
    versions = {"python": platform.python_version(), "platform": platform.platform(),
                "cuda": torch.version.cuda}
    for package in ("numpy", "pandas", "scikit-learn", "torch", "xgboost", "joblib"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def provenance(data):
    directory = Path(__file__).resolve().parent
    hashes = {p.name: hash_file(p) for p in sorted(directory.glob("*.py"))}
    try:
        root = subprocess.check_output(["git", "rev-parse", "--show-toplevel"],
                                       cwd=directory, text=True, stderr=subprocess.DEVNULL).strip()
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=directory, text=True, stderr=subprocess.DEVNULL
        ).strip() if Path(root).resolve() == directory.parent else None
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {"data_sha256": [hash_file(p) for p in data.paths], "code_sha256": hashes,
            "git_commit": commit, "environment": environment()}


@contextmanager
def atomic(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path, payload):
    with atomic(path) as temp:
        temp.write_text(json.dumps(payload, indent=2), encoding="utf8")


def split_indices(count, cfg, ratio=1.0):
    if not 0 < ratio <= 1:
        raise ValueError("Training ratio must be in (0, 1]")
    outer = KFold(cfg["folds"], shuffle=True, random_state=cfg["seed"])
    for fold, (train, test) in enumerate(outer.split(np.arange(count)), 1):
        rng = np.random.default_rng(cfg["seed"] + fold)
        retained = np.sort(rng.permutation(train)[:int(len(train) * ratio)])
        fit, monitor = train_test_split(retained, test_size=cfg["monitor_fraction"],
                                        random_state=cfg["seed"] + fold)
        if len(fit) < 3:
            raise ValueError("At least three fit samples are needed after the monitor split")
        yield fold, np.sort(fit), np.sort(monitor), test


def target_scale(values):
    if not np.isfinite(values).any(axis=0).all():
        raise ValueError("Every trait must have an observed value in each outer fit set")
    mean, std = np.nanmean(values, axis=0), np.nanstd(values, axis=0)
    return mean, np.where(std > 0, std, 1)


def fit_estimators(x, targets, cfg):
    mean, std = target_scale(targets[:, None])
    z = (targets - mean[0]) / std[0]
    ridge = RidgeCV(alphas=np.logspace(0, 6, 30)).fit(x, z)
    booster = None
    if cfg["base_mode"] == "ridge-xgb":
        from xgboost import XGBRegressor
        booster = XGBRegressor(n_estimators=cfg["xgb_estimators"], max_depth=5, learning_rate=0.05,
                               subsample=0.85, colsample_bytree=0.85, reg_lambda=2,
                               min_child_weight=3, n_jobs=cfg["xgb_jobs"],
                               random_state=cfg["seed"]).fit(x, z)
    return ridge, booster, float(mean[0]), float(std[0])


def estimator_predict(learners, x):
    ridge, booster, mean, scale = learners
    ridge_raw = ridge.predict(x) * scale + mean
    xgb_raw = np.full(len(x), mean) if booster is None else booster.predict(x) * scale + mean
    return ridge_raw, xgb_raw


def cross_fit(x, y, evaluation, cfg):
    ridge_oof = np.full_like(y, np.nan)
    xgb_oof = np.full_like(y, np.nan)
    fitted = []
    for trait, values in enumerate(y.T):
        observed = np.isfinite(values)
        if observed.sum() < 2:
            raise ValueError(f"Trait index {trait} has fewer than two fit observations")
        cv = KFold(min(cfg["inner_folds"], int(observed.sum())), shuffle=True,
                   random_state=cfg["seed"])
        for train, holdout in cv.split(x):
            legal = train[observed[train]]
            if not len(legal):
                raise ValueError(f"No observed training labels for trait index {trait} in an inner fold")
            learners = fit_estimators(x[legal], values[legal], cfg)
            ridge_oof[holdout, trait], xgb_oof[holdout, trait] = estimator_predict(learners, x[holdout])
        fitted.append(fit_estimators(x[observed], values[observed], cfg))
    if not np.isfinite(ridge_oof).all() or not np.isfinite(xgb_oof).all():
        raise RuntimeError("Cross-fitting failed to cover all fit rows")
    return (ridge_oof, xgb_oof), base_predict(fitted, evaluation, y.shape[1]), fitted


def base_predict(fitted, x, traits):
    if not fitted:
        return tuple(np.zeros((len(x), traits), dtype=np.float32) for _ in range(2))
    ridge, xgb = zip(*(estimator_predict(learner, x) for learner in fitted))
    return np.column_stack(ridge), np.column_stack(xgb)


def fit_mask_values(xfit, mask, replacement):
    if replacement == "zero":
        return np.zeros(len(mask), dtype=xfit.dtype)
    values = []
    for idx in mask:
        dosage, counts = np.unique(xfit[:, idx], return_counts=True)
        values.append(dosage[counts.argmax()])
    return np.array(values, dtype=xfit.dtype)


def apply_transform(x, permutation, mask, mask_values=0):
    result = x[:, permutation].copy() if permutation is not None else x.copy()
    if mask:
        result[:, mask] = mask_values
    return result


def make_loader(x, features, target, batch_size, shuffle=False):
    values = [torch.as_tensor(item, dtype=torch.float32) for item in (x, *features, target)]
    return DataLoader(TensorDataset(*values), batch_size=batch_size, shuffle=shuffle)


def seed_all(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
          torch.cuda.manual_seed_all(seed)


def augment(x):
    x = x.clone()
    for row in x:
        if random.random() < 0.3:
            length = max(1, int(len(row) * 0.05))
            start = random.randrange(len(row) - length + 1)
            row[start:start + length] = 0
        if random.random() < 0.3:
            row[torch.rand_like(row) < 0.01] = 0
    return x


def infer(model, loader, device):
    finals, deeps, gates = [], [], []
    model.eval()
    with torch.no_grad():
        for x, r, b, _ in loader:
            prediction, deep, _, features = model(x.to(device), r.to(device), b.to(device))
            finals.append(prediction.cpu().numpy())
            deeps.append(deep.cpu().numpy())
            gates.append(torch.stack([gate(features) for gate in model.mmoe.gates], dim=1).cpu().numpy())
    return np.vstack(finals), np.vstack(deeps), np.concatenate(gates)


def run_fold(data, cfg, fold, fit, monitor, test, destination, cache_dir, origin, resume, force):
    destination.mkdir(parents=True, exist_ok=True)
    state_id = signature({"configuration": cfg, "provenance": origin,
                          "fit": fit.tolist(), "monitor": monitor.tolist(), "test": test.tolist()})
    status = destination / "status.json"
    last = destination / "last.pt"
    required = ("best.pt", "base.joblib", "predictions.csv", "fold_metrics.csv", "expert_weights.csv",
                "training_log.csv", "split.csv", "inner_oof.npz", "provenance.json", "resolved_config.yaml")
    try:
        lock_fd = os.open(destination / ".running", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise RuntimeError(f"Fold has an active or stale lock: {destination / '.running'}") from error
    os.close(lock_fd)
    try:
        previous = json.loads(status.read_text()) if status.exists() else {}
        if previous and not force:
            if previous["fingerprint"] != state_id or not resume:
                raise ValueError("Existing fold requires compatible --resume or explicit --force")
            if previous["complete"] and all((destination / p).is_file() for p in required):
                return "reused"
        save_json(status, {"complete": False, "fingerprint": state_id})
        if force:
            last.unlink(missing_ok=True)
        _train_fold(data, cfg, fold, fit, monitor, test, destination, cache_dir,
                    origin, state_id, last, resume and not force)
        save_json(status, {"complete": True, "fingerprint": state_id})
        return "completed"
    finally:
        (destination / ".running").unlink()


def _train_fold(data, cfg, fold, fit, monitor, test, dest, cache_dir, origin, state_id, last, resume):
    with atomic(dest / "resolved_config.yaml") as path:
        path.write_text(yaml.safe_dump(cfg), encoding="utf8")
    save_json(dest / "provenance.json", origin)
    split = pd.DataFrame([(data.ids[i], int(i), subset) for subset, idx in
                          (("fit", fit), ("monitor", monitor), ("test", test)) for i in idx],
                         columns=["sample_id", "row_index", "subset"])
    with atomic(dest / "split.csv") as path:
        split.to_csv(path, index=False)
    flags = CONDITIONS[cfg["condition"]]
    rng = np.random.default_rng(cfg["seed"] + fold)
    permutation = np.random.default_rng(cfg["seed"]).permutation(data.x.shape[1]) if cfg["shuffle_snps"] else None
    mask = cfg["mask"]
    evaluate = np.r_[monitor, test]
    original_fit = data.x[fit]
    mask_values = fit_mask_values(original_fit, mask, cfg["mask_replacement"])
    xfit = apply_transform(original_fit, permutation, mask, mask_values)
    xeval = apply_transform(data.x[evaluate], permutation, mask, mask_values)
    if cfg["missing_rate"]:
        xeval[rng.random(xeval.shape) < cfg["missing_rate"]] = 0
    yfit, yeval = data.y[fit], data.y[evaluate]
    mean, scale = target_scale(yfit)
    if flags[0]:
        base_key = signature({"origin": origin, "fit": fit.tolist(), "eval": evaluate.tolist(),
                              "variant": {k: cfg[k] for k in ("seed", "inner_folds", "base_mode",
                                  "xgb_jobs", "xgb_estimators", "mask", "mask_replacement", "shuffle_snps", "missing_rate",
                                  "missing_genotype", "positional")}, "fold": fold})
        cache = cache_dir / f"{base_key}.joblib"
        if cache.is_file() and not cfg.get("rebuild_base_cache", False):
            train_raw, eval_raw, estimators = joblib.load(cache)
        else:
            train_raw, eval_raw, estimators = cross_fit(xfit, yfit, xeval, cfg)
            with atomic(cache) as path:
                joblib.dump((train_raw, eval_raw, estimators), path, compress=1)
        train_base = tuple((pred - mean) / scale for pred in train_raw)
        eval_base = tuple((pred - mean) / scale for pred in eval_raw)
    else:
        estimators = []
        train_base = base_predict([], xfit, yfit.shape[1])
        eval_base = base_predict([], xeval, yfit.shape[1])
    with atomic(dest / "base.joblib") as path:
        joblib.dump({"estimators": estimators, "mean": mean, "scale": scale,
                     "permutation": permutation, "mask_values": mask_values, "traits": data.traits, "width": data.x.shape[1],
                     "fingerprint": state_id}, path, compress=1)
    with atomic(dest / "inner_oof.npz") as path, path.open("wb") as handle:
        if flags[0]:
            np.savez_compressed(handle, sample_id=data.ids[fit], ridge=train_raw[0], xgb=train_raw[1])
        else:
            np.savez_compressed(handle, sample_id=np.array([], dtype=str))
    nmon = len(monitor)
    fit_loader = make_loader(xfit, train_base, (yfit - mean) / scale, cfg["batch_size"], True)
    monitor_loader = make_loader(xeval[:nmon], [p[:nmon] for p in eval_base],
                                 ((yeval - mean) / scale)[:nmon], cfg["batch_size"])

    seed_all(cfg["seed"] + fold)
    device = torch.device(cfg["device"])
    model = LoGEP(len(data.traits), cfg["hyperedges"], cfg, flags).to(device)
    mtl = DynamicMultiTaskLoss(len(data.traits)).to(device)
    parameters = list(model.parameters()) + list(mtl.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=cfg["learning_rate"], weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=50, T_mult=2, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    start, best, stale, history = 0, float("inf"), 0, []
    best_path = dest / "best.pt"
    if resume and last.is_file():
        saved = load_weights(last, device)
        if saved["fingerprint"] != state_id or not best_path.is_file():
            raise ValueError("Checkpoint provenance mismatch or missing best checkpoint")
        model.load_state_dict(saved["model"])
        mtl.load_state_dict(saved["loss"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        start, best, stale, history = (saved[k] for k in ("epoch", "best", "stale", "history"))
    for epoch in range(start, cfg["epochs"]):
        if stale >= cfg["patience"]:
            break
        seed_all(cfg["seed"] + fold * 100000 + epoch)
        model.train()
        train_losses = []
        for x, r, b, y in fit_loader:
            # A trailing singleton can collapse the deepest sequence to one position.
            if len(x) == 1 and (x.shape[1] + cfg["patch_stride"] - 1) // cfg["patch_stride"] < 8:
                x, r, b, y = (value.repeat(2, 1) for value in (x, r, b, y))
                singleton = True
            else:
                singleton = False
            x, r, b, y = (value.to(device) for value in (x, r, b, y))
            if cfg["augmentation"]:
                x = augment(x)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                final, deep, _, emb = model(x, r, b)
                no_triplet = emb.sum() * 0
                triplet = no_triplet if singleton else trait_triplet(emb, y, cfg["triplet_margin_scale"])
                loss = mtl(final, y) + 0.5 * mtl(deep, y) + cfg["triplet_weight"] * triplet
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(loss.detach().item())
        scheduler.step()
        model.eval()
        monitor_loss, count = 0., 0
        with torch.no_grad():
            for x, r, b, y in monitor_loader:
                final, _, _, _ = model(x.to(device), r.to(device), b.to(device))
                y = y.to(device)
                valid = torch.isfinite(y)
                monitor_loss += F.smooth_l1_loss(final[valid], y[valid], reduction="sum").item()
                count += int(valid.sum())
        if not count or not np.isfinite(monitor_loss):
            raise ValueError("Monitor has no finite loss")
        score = monitor_loss / count
        history.append({"epoch": epoch + 1, "fit_loss": float(np.mean(train_losses)), "monitor_loss": score})
        weights = {"model": model.state_dict(), "loss": mtl.state_dict(), "fingerprint": state_id}
        if score < best:
            best, stale = score, 0
            with atomic(best_path) as path:
                torch.save(weights, path)
        else:
            stale += 1
        with atomic(last) as path:
            torch.save(dict(weights, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                            scaler=scaler.state_dict(), epoch=epoch+1, best=best, stale=stale,
                            history=history), path)

    saved = load_weights(best_path, device)
    if saved["fingerprint"] != state_id:
        raise ValueError("Best checkpoint provenance mismatch")
    model.load_state_dict(saved["model"])
    test_loader = make_loader(xeval[nmon:], [a[nmon:] for a in eval_base], yeval[nmon:], cfg["batch_size"])
    finals, deeps, gates = infer(model, test_loader, device)
    traits = len(data.traits)
    predictions = pd.DataFrame({
        "sample_id": np.repeat(data.ids[test], traits), "fold": fold,
        "trait": data.traits * len(test), "observed": yeval[nmon:].ravel(),
        "predicted": (finals * scale + mean).ravel(), "deep_predicted": (deeps * scale + mean).ravel(),
        "ridge_predicted": eval_raw[0][nmon:].ravel() if flags[0] else np.nan,
        "xgb_predicted": eval_raw[1][nmon:].ravel() if flags[0] and cfg["base_mode"] == "ridge-xgb" else np.nan,
    })
    experts = pd.DataFrame(gates.mean(axis=0), columns=[f"expert_{i+1}" for i in range(gates.shape[2])])
    experts.insert(0, "trait", data.traits)
    for name, frame in (("predictions", predictions), ("fold_metrics", fold_metrics(predictions)),
                        ("expert_weights", experts), ("training_log", pd.DataFrame(history))):
        with atomic(dest / f"{name}.csv") as path:
            frame.to_csv(path, index=False)
