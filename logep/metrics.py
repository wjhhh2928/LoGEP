
"""Regression metrics on finite pairs in original phenotype units."""

import numpy as np
import pandas as pd


def scores(observed, predicted):
    valid = np.isfinite(observed) & np.isfinite(predicted)
    y, p = observed[valid].astype(float), predicted[valid].astype(float)
    pcc = mae = rmse = np.nan
    if len(y):
        residual = p - y
        mae, rmse = np.abs(residual).mean(), np.sqrt(np.square(residual).mean())
    if len(y) > 1 and min(p.std(), y.std()) > 0:
        pcc = np.corrcoef(y, p)[0, 1]
    return {"n": len(y), "pcc": pcc, "mae": mae, "rmse": rmse}


def fold_metrics(predictions):
    records = []
    for (fold, trait), frame in predictions.groupby(["fold", "trait"], sort=False):
        for branch in ("predicted", "deep_predicted", "ridge_predicted", "xgb_predicted"):
            records.append({"fold": fold, "trait": trait, "branch": branch,
                            **scores(frame.observed.to_numpy(), frame[branch].to_numpy())})
    return pd.DataFrame(records)
