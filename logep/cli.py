
"""Command-line entry point for LoGEP."""

import argparse
from pathlib import Path

import torch
import yaml

from .analysis import attribution, plot_table, predict, summarize
from .data import DATASETS, load_data, synthetic
from .training import CONDITIONS, DEFAULTS, provenance, run_fold, split_indices


def run(args):
    cfg = DEFAULTS.copy()
    if args.config:
        overrides = yaml.safe_load(args.config.read_text(encoding="utf8"))
        if not isinstance(overrides, dict) or set(overrides) - cfg.keys():
            raise ValueError("Configuration contains unknown settings or is empty")
        cfg.update(overrides)
    for name in ("seed", "epochs", "batch_size", "device"):
        value = getattr(args, name)
        if value is not None:
            cfg[name] = value
    if cfg["device"] == "auto":
        cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    if cfg["device"] == "cpu":
        torch.set_num_threads(args.cpu_threads)
    if cfg["base_mode"] not in ("ridge-xgb", "ridge-only") or (
        cfg["base_mode"] == "ridge-only" and args.dataset != "synthetic"
    ):
        raise ValueError("Ridge-only mode is reserved for synthetic diagnostics")
    if not (0 < cfg["monitor_fraction"] < 1 and cfg["batch_size"] >= 2
            and cfg["folds"] >= 2 and cfg["inner_folds"] >= 2
            and cfg["epochs"] >= 1 and cfg["patience"] >= 1):
        raise ValueError("Invalid split, batch size, epoch or patience setting")
    if args.fold is not None and not 1 <= args.fold <= cfg["folds"]:
        raise ValueError("--fold is one-based and must be within the outer fold count")
    if args.dataset == "synthetic" and not (args.data_root / "synthetic" / "synthetic_gen.csv").exists():
        synthetic(args.data_root)
    data = load_data(args.data_root, args.dataset, positional=args.positional,
                     missing_genotype=args.missing_genotype)
    if ((data.x.shape[1] + cfg["patch_stride"] - 1) // cfg["patch_stride"]) < 4:
        raise ValueError("Genotype width is too small for two pooling stages")
    if cfg["cnn_base_dim"] < 2 or cfg["cnn_base_dim"] % 2 or any(
        k < 1 or k % 2 == 0 for k in cfg["local_window_sizes"]
    ):
        raise ValueError("CNN width must be positive and even and local windows positive and odd")
    if cfg["patch_size"] % 2 == 0:
        raise ValueError("Patch size must be odd")
    mask = []
    if args.mask_file:
        mask = sorted({int(v) for v in args.mask_file.read_text().split()})
        if not mask or min(mask) < 0 or max(mask) >= data.x.shape[1]:
            raise ValueError("Mask indices must be zero-based and in bounds")
    if mask and args.command == "ablate" and args.experiment == "snp-order":
        raise ValueError("Run fixed masking separately from SNP order perturbation")
    edges = ([args.hyperedges or cfg["hyperedges"]]
             if args.command != "sweep" else args.hyperedges)
    experiment = args.experiment if args.command == "ablate" else "train"
    conditions = ([args.condition] if args.condition else list(CONDITIONS)) if experiment in (
        "component", "snp-order") else [args.condition or "full"]
    ratios = (args.ratios or [0.8]) if experiment == "training-ratio" else [1.0]
    rates = (args.rates or [0.1, 0.3, 0.5]) if experiment == "missing" else [0.0]
    orders = (False, True) if experiment == "snp-order" else (False,)
    if any(not 0 <= rate < 1 for rate in rates) or min(edges) < 1:
        raise ValueError("Invalid missing rate or hyperedge count")
    origin = None if args.dry_run else provenance(data)
    for ratio in ratios:
        splits = list(split_indices(len(data.x), cfg, ratio))
        for rate in rates:
            for order in orders:
                for condition in conditions:
                    for he in edges:
                        resolved = dict(cfg, dataset=args.dataset, condition=condition, hyperedges=he,
                                        mask=mask, mask_replacement=args.mask_replacement, positional=args.positional,
                                        missing_genotype=args.missing_genotype, missing_rate=rate,
                                        shuffle_snps=order, train_ratio=ratio, experiment=experiment)
                        name = f"{args.dataset}_{experiment}_{condition}_he{he}_r{ratio:g}_m{rate:g}_s{int(order)}"
                        for fold, fit, monitor, test in splits:
                            if args.fold is not None and fold != args.fold:
                                continue
                            directory = args.output / name / f"fold_{fold}"
                            if args.dry_run:
                                print(f"{name} fold {fold} fit={len(fit)} monitor={len(monitor)} test={len(test)}")
                                continue
                            print(name, fold, run_fold(data, resolved, fold, fit, monitor, test,
                                  directory, args.output / ".base_cache", origin, args.resume, args.force))


def parser():
    result = argparse.ArgumentParser(prog="logep")
    commands = result.add_subparsers(dest="command", required=True)
    for name in ("train", "ablate", "sweep"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--dataset", choices=DATASETS, required=True)
        cmd.add_argument("--data-root", type=Path, default=Path("data"))
        cmd.add_argument("--output", type=Path, default=Path("results"))
        cmd.add_argument("--config", type=Path)
        cmd.add_argument("--hyperedges", type=int, nargs="+" if name == "sweep" else None,
                         required=name == "sweep")
        for param in ("fold", "seed", "epochs", "batch-size"):
            cmd.add_argument(f"--{param}", type=int)
        cmd.add_argument("--device", choices=("auto", "cpu", "cuda"))
        cmd.add_argument("--cpu-threads", type=int, default=1)
        cmd.add_argument("--positional", action="store_true")
        cmd.add_argument("--missing-genotype", type=float)
        cmd.add_argument("--mask-file", type=Path)
        cmd.add_argument("--mask-replacement", choices=("zero", "fit-mode"), default="zero")
        cmd.add_argument("--dry-run", action="store_true")
        conflict = cmd.add_mutually_exclusive_group()
        conflict.add_argument("--resume", action="store_true")
        conflict.add_argument("--force", action="store_true")
        cmd.add_argument("--condition", choices=CONDITIONS)
        if name == "ablate":
            cmd.add_argument("--experiment", choices=("component", "snp-order", "training-ratio", "missing"),
                             required=True)
            cmd.add_argument("--ratios", type=float, nargs="+")
            cmd.add_argument("--rates", type=float, nargs="+")
    summary = commands.add_parser("summarize")
    summary.add_argument("--experiment-dir", type=Path, required=True)
    summary.add_argument("--output", type=Path, required=True)
    plot = commands.add_parser("plot")
    plot.add_argument("--source", type=Path, required=True)
    plot.add_argument("--output", type=Path, required=True)
    plot.add_argument("--x", required=True)
    plot.add_argument("--y", required=True)
    plot.add_argument("--group")
    for name, source in (("predict", "genotypes"), ("attribute", "data-root")):
        cmd = commands.add_parser(name)
        cmd.add_argument("--fold-dir", type=Path, required=True)
        cmd.add_argument(f"--{source}", type=Path, required=True)
        cmd.add_argument("--output", type=Path, required=True)
    return result


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        if args.command in ("train", "sweep", "ablate"):
            run(args)
        elif args.command == "summarize":
            summarize(args.experiment_dir, args.output)
        elif args.command == "plot":
            plot_table(args.source, args.output, args.x, args.y, args.group)
        elif args.command == "predict":
            predict(args.fold_dir, args.genotypes, args.output)
        else:
            attribution(args.fold_dir, args.data_root, args.output)
    except (ValueError, OSError, ImportError, RuntimeError) as error:
        cli.exit(2, f"logep: {error}\n")


if __name__ == "__main__":
    main()
