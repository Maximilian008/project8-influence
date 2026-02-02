# src/run_experiments.py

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


def run_logreg_for_noise(seed: int, noise: float) -> Dict[str, float]:
    start = time.perf_counter()
    print(f"Start: model=logreg seed={seed} noise={noise:.1f}")
    set_seed(seed)

    noise_tag = f"{noise:.1f}"
    out_dir = f"results/runs/logreg/noise_{noise_tag}/seed_{seed}"
    ckpt_dir = f"{out_dir}/checkpoints"
    ensure_dir(out_dir)
    ensure_dir(ckpt_dir)

    train_loader, val_loader, test_loader, is_noisy_mask, train_meta = get_dataloaders(
        CFG.batch_size,
        CFG.train_subset,
        CFG.val_subset,
        CFG.test_subset,
        seed=seed,
        noise_rate=noise,
    )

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

    test = evaluate(model, test_loader, CFG.device)

    elapsed = time.perf_counter() - start
    print(f"Eval: {test} | runtime: {_format_seconds(elapsed)}")

    save_json(
        f"{out_dir}/metrics.json",
        {"model": "logreg", "noise": noise, "seed": seed, "runtime_s": float(elapsed), **test},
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
            "epochs": int(CFG.epochs_lr),
            "pattern": "epoch_###.pt plus final.pt",
        },
    )
    return {"runtime_s": float(elapsed), **test}


def run_mlp_for_noise(seed: int, noise: float) -> Dict[str, float]:
    start = time.perf_counter()
    print(f"Start: model=mlp seed={seed} noise={noise:.1f}")
    set_seed(seed)

    noise_tag = f"{noise:.1f}"
    out_dir = f"results/runs/mlp/noise_{noise_tag}/seed_{seed}"
    ckpt_dir = f"{out_dir}/checkpoints"
    ensure_dir(out_dir)
    ensure_dir(ckpt_dir)

    train_loader, val_loader, test_loader, is_noisy_mask, train_meta = get_dataloaders(
        CFG.batch_size,
        CFG.train_subset,
        CFG.val_subset,
        CFG.test_subset,
        seed=seed,
        noise_rate=noise,
    )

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

    test = evaluate(model, test_loader, CFG.device)

    elapsed = time.perf_counter() - start
    print(f"Eval: {test} | runtime: {_format_seconds(elapsed)}")

    save_json(
        f"{out_dir}/metrics.json",
        {"model": "mlp", "noise": noise, "seed": seed, "runtime_s": float(elapsed), **test},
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
            "epochs": int(CFG.epochs_mlp),
            "pattern": "epoch_###.pt plus final.pt",
        },
    )
    return {"runtime_s": float(elapsed), **test}


def main():
    overall_start = time.perf_counter()

    seeds: List[int] = list(CFG.seeds)  # from config

    print("=== LogReg sweep over noise levels ===")
    for seed in seeds:
        for noise in CFG.noise_levels:
            run_logreg_for_noise(seed, float(noise))

    print("=== MLP sweep over noise levels ===")
    for seed in seeds:
        for noise in CFG.noise_levels:
            run_mlp_for_noise(seed, float(noise))

    overall_elapsed = time.perf_counter() - overall_start
    print(f"=== Done | total runtime: {_format_seconds(overall_elapsed)} ===")


if __name__ == "__main__":
    main()
