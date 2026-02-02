"""
size_sweep.py

Runs the same training sweep as run_experiments.py, but across multiple train_subset sizes.
Outputs are stored under results/size_sweep/size_<N>/runs/...
"""

from __future__ import annotations

import argparse
import time
from typing import Dict, List

import torch

from src.config import CFG
from src.utils import set_seed, save_json, ensure_dir
from src.data import get_dataloaders
from src.models import LogReg, MLP
from src.train import train_model, evaluate


def _format_seconds(seconds: float) -> str:
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    rem = seconds - 60 * minutes
    return f"{minutes}m {rem:.1f}s"


def _run_for_noise(
    model_name: str,
    seed: int,
    noise: float,
    train_subset: int,
    val_subset: int,
    test_subset: int,
    results_root: str,
) -> Dict[str, float]:
    start = time.perf_counter()
    print(f"Start: model={model_name} seed={seed} noise={noise:.1f} train_subset={train_subset}")
    set_seed(seed)

    noise_tag = f"{noise:.1f}"
    out_dir = f"{results_root}/runs/{model_name}/noise_{noise_tag}/seed_{seed}"
    ckpt_dir = f"{out_dir}/checkpoints"
    ensure_dir(out_dir)
    ensure_dir(ckpt_dir)

    train_loader, val_loader, test_loader, is_noisy_mask, train_meta = get_dataloaders(
        CFG.batch_size,
        train_subset,
        val_subset,
        test_subset,
        seed=seed,
        noise_rate=noise,
    )

    if model_name == "logreg":
        model = LogReg()
        model = train_model(
            model,
            train_loader,
            val_loader,
            CFG.device,
            CFG.lr_lr,
            CFG.epochs_lr,
            checkpoint_dir=ckpt_dir,
            checkpoint_every=1,
        )
    elif model_name == "mlp":
        model = MLP(hidden_size=CFG.hidden_size)
        model = train_model(
            model,
            train_loader,
            val_loader,
            CFG.device,
            CFG.lr_mlp,
            CFG.epochs_mlp,
            checkpoint_dir=ckpt_dir,
            checkpoint_every=1,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    test = evaluate(model, test_loader, CFG.device)
    elapsed = time.perf_counter() - start
    print(f"Eval: {test} | runtime: {_format_seconds(elapsed)}")

    save_json(
        f"{out_dir}/metrics.json",
        {"model": model_name, "noise": noise, "seed": seed, "runtime_s": float(elapsed), **test},
    )
    save_json(
        f"{out_dir}/noise_info.json",
        {
            "noise": noise,
            "train_subset": int(len(is_noisy_mask)),
            "num_noisy": int(is_noisy_mask.sum().item()),
            "frac_noisy": float(is_noisy_mask.float().mean().item()),
        },
    )
    torch.save(train_meta, f"{out_dir}/noise_payload.pt")
    save_json(
        f"{out_dir}/checkpoints_info.json",
        {
            "checkpoint_dir": ckpt_dir,
            "epochs": int(CFG.epochs_lr if model_name == "logreg" else CFG.epochs_mlp),
            "pattern": "epoch_###.pt plus final.pt",
        },
    )
    return {"runtime_s": float(elapsed), **test}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run training sweeps across multiple train_subset sizes.")
    p.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=list(CFG.size_sweep_train_subsets),
        help="Train subset sizes to sweep.",
    )
    p.add_argument("--results_root_base", type=str, default="results/size_sweep")
    p.add_argument("--val_subset", type=int, default=CFG.val_subset)
    p.add_argument("--test_subset", type=int, default=CFG.test_subset)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    sizes: List[int] = [int(s) for s in args.sizes]
    seeds: List[int] = list(CFG.seeds)

    for train_subset in sizes:
        results_root = f"{args.results_root_base}/size_{train_subset}"
        print(f"=== Size sweep | train_subset={train_subset} | results_root={results_root} ===")

        for model_name in ["logreg", "mlp"]:
            for seed in seeds:
                for noise in CFG.noise_levels:
                    _run_for_noise(
                        model_name=model_name,
                        seed=seed,
                        noise=float(noise),
                        train_subset=train_subset,
                        val_subset=int(args.val_subset),
                        test_subset=int(args.test_subset),
                        results_root=results_root,
                    )


if __name__ == "__main__":
    main()
