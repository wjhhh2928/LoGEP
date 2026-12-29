
import importlib.util
import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from logep.analysis import attribution, plot_table, predict, summarize
from logep.analysis import plot_table, predict, summarize
from logep.cli import parser, run
from logep.data import load_data, synthetic
from logep.losses import DynamicMultiTaskLoss, trait_triplet, triplet_pairs
from logep.metrics import scores
from logep.model import LoGEP
from logep.training import CONDITIONS, DEFAULTS, apply_transform, cross_fit, fit_mask_values, load_weights, split_indices

torch.set_num_threads(1)


def test_alignment_and_duplicate_detection(tmp_path):
    synthetic(tmp_path)
    d = load_data(tmp_path, "synthetic")
    x, y = d.paths
    original = pd.read_csv(y)
    original.iloc[::-1].to_csv(y, index=False)
    changed = load_data(tmp_path, "synthetic")
    np.testing.assert_array_equal(d.y, changed.y)
    pd.concat([original, original.iloc[:1]]).to_csv(y, index=False)
    with pytest.raises(ValueError, match="unique"):
        load_data(tmp_path, "synthetic")
    assert x.is_file()


def test_splits_cover_and_never_mix():
    splits = list(split_indices(50, DEFAULTS))
    assert len(splits) == 5
    for _, fit, monitor, test in splits:
        assert len(set(np.r_[fit, monitor, test])) == 50
    np.testing.assert_array_equal(np.sort(np.concatenate([s[3] for s in splits])), np.arange(50))


def test_cross_fit_does_not_use_own_label():
    cfg = dict(DEFAULTS, base_mode="ridge-only")
    rng = np.random.default_rng(4)
    x = rng.normal(size=(20, 5))
    y = rng.normal(size=(20, 1))
    y[3] = np.nan
    a, _, _ = cross_fit(x, y, x[:2], cfg)
    y[0] += 1000
    b, _, _ = cross_fit(x, y, x[:2], cfg)
    np.testing.assert_allclose(a[0][0], b[0][0])
    assert np.isfinite(a[0]).all()


def test_loss_mining_and_optimization():
    target = torch.tensor([[0., 1.], [1., 2.], [3., 5.], [float("nan"), float("nan")]])
    a, p, n, _ = triplet_pairs(target)
    assert len(a) == 3
    assert torch.all((p != a) & (n != a) & (p != n))
    _, p_tied, n_tied, _ = triplet_pairs(torch.zeros(4, 2))
    assert torch.all(p_tied != n_tied)
    e = torch.randn(4, 8, requires_grad=True)
    trait_triplet(e, target, 0.15).backward()
    assert torch.isfinite(e.grad).all()
    assert trait_triplet(e[:1], target[:1], 0.15).item() == 0
    loss = DynamicMultiTaskLoss(2)
    optimizer = torch.optim.AdamW(loss.parameters())
    before = loss.log_vars.detach().clone()
    loss(torch.full((4, 2), 10.), target).backward()
    assert torch.isfinite(loss.log_vars.grad).all()
    optimizer.step()
    assert not torch.equal(before, loss.log_vars)


@pytest.mark.parametrize("edges", [3, 10])
def test_architecture(edges):
    options = dict(DEFAULTS, cnn_base_dim=4, expert_dim=8)
    model = LoGEP(2, edges, options, CONDITIONS["full"])
    inputs, prior = torch.rand(3, 32), torch.rand(3, 2)
    fused, deep, weights, shared = model(inputs, prior, prior)
    assert fused.shape == deep.shape == (3, 2)
    assert model.fpn_branch.global_hg.hyperedge_queries.shape[1] == edges
    torch.testing.assert_close(weights.sum(-1), torch.ones(2))
    for gate in model.mmoe.gates:
        torch.testing.assert_close(gate(shared).sum(-1), torch.ones(3))
    fused.mean().backward()
    assert model.fpn_branch.global_hg.hyperedge_queries.grad is not None


def test_mask_and_metrics():
    x = np.ones((3, 6))
    masked = apply_transform(x, None, [1, 4])
    assert not masked[:, [1, 4]].any()
    assert x.all()
    fit = np.array([[0., 1.], [2., 1.], [2., 0.]])
    expected = fit_mask_values(fit, [0, 1], "fit-mode")
    np.testing.assert_array_equal(expected, [2., 1.])
    np.testing.assert_array_equal(apply_transform(np.zeros((2, 2)), None, [0, 1], expected),
                                  np.array([[2., 1.], [2., 1.]]))
    a = np.arange(5.)
    assert scores(a, -a)["pcc"] == pytest.approx(-1)
    assert np.isnan(scores(a, a*0)["pcc"])
    assert scores(a, a+2)["rmse"] == 2


@pytest.mark.parametrize("base_mode", ["ridge-only", "ridge-xgb"])
def test_end_to_end(tmp_path, base_mode):
    if base_mode == "ridge-xgb" and not importlib.util.find_spec("xgboost"):
        pytest.skip("XGBoost is unavailable")
    cfg = tmp_path / "test.yaml"
    cfg.write_text(yaml.safe_dump(dict(base_mode=base_mode, cnn_base_dim=4, expert_dim=8,
                                      xgb_estimators=2, epochs=1)))
    root, result = tmp_path / "data", tmp_path / "result"
    args = ["--dataset", "synthetic", "--data-root", str(root), "--output", str(result),
            "--config", str(cfg), "--fold", "1", "--device", "cpu"]
    run(parser().parse_args(["sweep", *args, "--hyperedges", "3", "4"]))
    assert len(list((result / ".base_cache").glob("*.joblib"))) == 1
    folds = sorted(result.glob("*/fold_1"))
    fold = folds[0]
    ck = load_weights(fold / "best.pt")
    assert torch.count_nonzero(ck["loss"]["log_vars"]) == 2
    run(parser().parse_args(["sweep", *args, "--hyperedges", "3", "4", "--resume"]))
    state = fold / "status.json"
    stat = json.loads(state.read_text())
    stat["complete"] = False
    state.write_text(json.dumps(stat))
    run(parser().parse_args(["sweep", *args, "--hyperedges", "3", "4", "--resume"]))
    assert json.loads(state.read_text())["complete"]
    with pytest.raises(ValueError, match="requires compatible"):
        run(parser().parse_args(["sweep", *args, "--hyperedges", "3", "--epochs", "2", "--resume"]))
    if base_mode == "ridge-xgb":
        attribution(fold, root, tmp_path / "attr.csv")
        assert len(pd.read_csv(tmp_path / "attr.csv")) == 32 * 2
    # A data change invalidates reuse of the same output directory.
    path = root / "synthetic" / "synthetic_phe.csv"
    table = pd.read_csv(path)
    table.iloc[0, 1] += 1
    table.to_csv(path, index=False)
    with pytest.raises(ValueError, match="requires compatible"):
        run(parser().parse_args(["sweep", *args, "--hyperedges", "3", "4", "--resume"]))
    d = load_data(root, "synthetic")
    np.save(tmp_path / "gen.npy", d.x[:3])
    predict(fold, tmp_path / "gen.npy", tmp_path / "inference.csv")
    assert pd.read_csv(tmp_path / "inference.csv").shape == (3, 2)
    summarize(result, tmp_path / "summary.csv")
    plot_table(tmp_path / "summary.csv", tmp_path / "plot.png", "hyperedges", "pcc_mean")
    assert (tmp_path / "plot.source.csv").is_file()
