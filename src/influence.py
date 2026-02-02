# src/influence.py
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision
from captum.influence import TracInCPFast

from src.data import get_default_transform

# ----------------------------
# Utilities
# ----------------------------

def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _write_json(path: Path, obj: Dict) -> None:
    _ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def _device_from_arg(name: str) -> torch.device:
    name = name.lower().strip()
    if name == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(name)


def _sorted_checkpoint_paths(checkpoints_dir: Path) -> List[Path]:
    epoch_paths = sorted(checkpoints_dir.glob("epoch_*.pt"))
    final_path = checkpoints_dir / "final.pt"
    paths = epoch_paths + ([final_path] if final_path.exists() else [])
    if not paths:
        raise FileNotFoundError(f"No checkpoints found in: {checkpoints_dir}")
    return paths


def _load_state_dict_from_checkpoint(ckpt_path: Path) -> Dict[str, torch.Tensor]:
    obj = torch.load(str(ckpt_path), map_location="cpu")
    if isinstance(obj, dict) and "model_state_dict" in obj:
        return obj["model_state_dict"]
    if isinstance(obj, dict) and all(isinstance(v, torch.Tensor) for v in obj.values()):
        return obj
    raise ValueError(
        f"Checkpoint format not recognized at {ckpt_path}. "
        f"Expected a state_dict or dict with 'model_state_dict'."
    )


def _checkpoints_load_func_factory(model: nn.Module) -> Callable[[nn.Module, str], float]:
    def _load_func(m: nn.Module, checkpoint_path: str) -> float:
        sd = _load_state_dict_from_checkpoint(Path(checkpoint_path))
        m.load_state_dict(sd)
        m.eval()
        return 1.0
    return _load_func


def _find_last_linear_layer(model: nn.Module) -> nn.Module:
    last_linear = None
    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            last_linear = mod
    if last_linear is None:
        raise ValueError("Could not find an nn.Linear layer in the model (needed as final_fc_layer).")
    return last_linear


def _roc_auc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """
    Compute ROC AUC without sklearn.
    labels: 0/1, scores: higher => more positive
    """
    scores = scores.detach().cpu().float()
    labels = labels.detach().cpu().long()

    pos = labels == 1
    neg = labels == 0
    n_pos = int(pos.sum().item())
    n_neg = int(neg.sum().item())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = torch.argsort(scores)
    sorted_scores = scores[order]
    sorted_labels = labels[order]

    ranks = torch.empty_like(sorted_scores)
    i = 0
    rank = 1
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = (rank + (rank + (j - i))) / 2.0
        ranks[i:j + 1] = avg_rank
        rank += (j - i + 1)
        i = j + 1

    sum_ranks_pos = ranks[sorted_labels == 1].sum().item()
    u = sum_ranks_pos - (n_pos * (n_pos + 1)) / 2.0
    auc = u / (n_pos * n_neg)
    return float(auc)


# ----------------------------
# Dataset: FashionMNIST subset + synthetic random label noise
# ----------------------------

@dataclass
class NoisySubset:
    dataset: torch.utils.data.Dataset
    is_noisy: torch.Tensor
    clean_labels: torch.Tensor
    noisy_labels: torch.Tensor
    subset_indices: torch.Tensor


class NoisyFashionMNIST(torch.utils.data.Dataset):
    def __init__(self, base_dataset: torch.utils.data.Dataset, noisy_labels: torch.Tensor):
        self.base_dataset = base_dataset
        self.noisy_labels = noisy_labels.long()

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int):
        x, _ = self.base_dataset[idx]
        y = self.noisy_labels[idx]
        return x, y


def _make_noisy_subset(root: str, train_subset: int, noise: float, seed: int) -> NoisySubset:
    tfm = get_default_transform()
    full = torchvision.datasets.FashionMNIST(root=root, train=True, download=True, transform=tfm)

    g = torch.Generator()
    g.manual_seed(seed)
    perm = torch.randperm(len(full), generator=g)
    subset_indices = perm[:train_subset]

    subset_base = torch.utils.data.Subset(full, subset_indices.tolist())

    full_targets = torch.as_tensor(full.targets, dtype=torch.long)
    clean_labels = full_targets[subset_indices].clone()

    num_noisy = int(round(noise * train_subset))
    g2 = torch.Generator()
    g2.manual_seed(seed + 1337)
    noisy_positions = torch.randperm(train_subset, generator=g2)[:num_noisy]

    noisy_labels = clean_labels.clone()
    is_noisy = torch.zeros(train_subset, dtype=torch.bool)

    if num_noisy > 0:
        is_noisy[noisy_positions] = True
        g3 = torch.Generator()
        g3.manual_seed(seed + 7331)
        orig = noisy_labels[noisy_positions]
        r = torch.randint(low=0, high=9, size=(num_noisy,), generator=g3)
        new = r + (r >= orig).long()
        noisy_labels[noisy_positions] = new

    noisy_dataset = NoisyFashionMNIST(subset_base, noisy_labels)

    return NoisySubset(
        dataset=noisy_dataset,
        is_noisy=is_noisy,
        clean_labels=clean_labels,
        noisy_labels=noisy_labels,
        subset_indices=subset_indices,
    )


def _load_noisy_subset_from_payload(payload_path: Path, data_root: str) -> NoisySubset:
    payload = torch.load(str(payload_path), map_location="cpu")
    train_idx = payload.get("train_idx")
    noisy_labels = payload.get("noisy_labels")
    clean_labels = payload.get("clean_labels")
    is_noisy = payload.get("is_noisy")

    if not all(isinstance(x, torch.Tensor) for x in [train_idx, noisy_labels, clean_labels, is_noisy]):
        raise ValueError(f"Invalid noise payload format: {payload_path}")
    if not (train_idx.numel() == noisy_labels.numel() == clean_labels.numel() == is_noisy.numel()):
        raise ValueError(f"Noise payload has inconsistent lengths: {payload_path}")

    tfm = get_default_transform()
    full = torchvision.datasets.FashionMNIST(root=data_root, train=True, download=True, transform=tfm)
    subset_base = torch.utils.data.Subset(full, train_idx.tolist())
    noisy_dataset = NoisyFashionMNIST(subset_base, noisy_labels)

    return NoisySubset(
        dataset=noisy_dataset,
        is_noisy=is_noisy,
        clean_labels=clean_labels,
        noisy_labels=noisy_labels,
        subset_indices=train_idx,
    )


# ----------------------------
# Model loading
# ----------------------------

def _build_model(model_name: str) -> nn.Module:
    model_name = model_name.lower().strip()

    try:
        import src.models as models  # type: ignore

        if hasattr(models, "build_model"):
            return models.build_model(model_name)  # type: ignore

        if model_name in ("logreg", "logistic", "logistic_regression"):
            for cand in ["LogReg", "LogisticRegression", "LogisticRegressionModel"]:
                if hasattr(models, cand):
                    return getattr(models, cand)()  # type: ignore

        if model_name in ("mlp",):
            for cand in ["MLP", "MLPClassifier", "MLPModel"]:
                if hasattr(models, cand):
                    return getattr(models, cand)()  # type: ignore

    except Exception:
        pass

    if model_name in ("logreg", "logistic", "logistic_regression"):
        return nn.Sequential(nn.Flatten(), nn.Linear(28 * 28, 10))

    if model_name == "mlp":
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256),
            nn.ReLU(),
            nn.Linear(256, 10),
        )

    raise ValueError(f"Unknown model name: {model_name}")


# ----------------------------
# Main influence computation
# ----------------------------

def run_self_influence(
    model_name: str,
    noise: float,
    seed: int,
    train_subset: int,
    batch_size: int,
    data_root: str,
    results_root: str,
) -> None:
    run_dir = Path(results_root) / "runs" / model_name / f"noise_{noise:.1f}" / f"seed_{seed}"
    checkpoints_dir = run_dir / "checkpoints"
    out_dir = run_dir / "influence"
    _ensure_dir(out_dir)

    ckpt_paths = _sorted_checkpoint_paths(checkpoints_dir)

    # IMPORTANT: TracInCPFast is most reliable on CPU (avoids device mismatch).
    device = torch.device("cpu")

    model = _build_model(model_name).to(device)
    model.eval()

    payload_path = run_dir / "noise_payload.pt"
    if payload_path.exists():
        noisy_subset = _load_noisy_subset_from_payload(payload_path, data_root=data_root)
    else:
        noisy_subset = _make_noisy_subset(
            root=data_root,
            train_subset=train_subset,
            noise=noise,
            seed=seed,
        )

    checkpoints_load_func = _checkpoints_load_func_factory(model)
    final_fc_layer = _find_last_linear_layer(model)

    tracin = TracInCPFast(
        model=model,
        final_fc_layer=final_fc_layer,
        train_dataset=noisy_subset.dataset,
        checkpoints=[str(p) for p in ckpt_paths],
        checkpoints_load_func=checkpoints_load_func,
        loss_fn=nn.CrossEntropyLoss(reduction="sum"),
        batch_size=batch_size,
    )

    t0 = time.perf_counter()
    self_infl = tracin.self_influence()
    t1 = time.perf_counter()
    runtime_s = float(t1 - t0)

    scores = self_infl.detach().cpu().float()
    is_noisy = noisy_subset.is_noisy.detach().cpu()
    auc = _roc_auc(scores, is_noisy.long())

    noisy_scores = scores[is_noisy]
    clean_scores = scores[~is_noisy]

    train_subset_eff = int(noisy_subset.is_noisy.numel())
    summary = {
        "model": model_name,
        "noise": float(noise),
        "seed": int(seed),
        "train_subset": train_subset_eff,
        "num_noisy": int(is_noisy.sum().item()),
        "batch_size": int(batch_size),
        "device": "cpu",
        "num_checkpoints": int(len(ckpt_paths)),
        "runtime_s": runtime_s,
        "self_influence": {
            "mean_noisy": float(noisy_scores.mean().item()) if len(noisy_scores) > 0 else float("nan"),
            "mean_clean": float(clean_scores.mean().item()) if len(clean_scores) > 0 else float("nan"),
            "median_noisy": float(noisy_scores.median().item()) if len(noisy_scores) > 0 else float("nan"),
            "median_clean": float(clean_scores.median().item()) if len(clean_scores) > 0 else float("nan"),
            "auc_noisy_detection": float(auc),
        },
    }

    _write_json(out_dir / "self_influence_summary.json", summary)

    torch.save(
        {
            "scores": scores,
            "is_noisy": is_noisy,
            "clean_labels": noisy_subset.clean_labels.cpu(),
            "noisy_labels": noisy_subset.noisy_labels.cpu(),
            "subset_indices": noisy_subset.subset_indices.cpu(),
        },
        out_dir / "self_influence.pt",
    )

    plt.figure()
    if len(clean_scores) > 0:
        plt.hist(clean_scores.numpy(), bins=50, alpha=0.7, label="clean")
    if len(noisy_scores) > 0:
        plt.hist(noisy_scores.numpy(), bins=50, alpha=0.7, label="noisy")
    plt.title(f"Self-influence ({model_name}, noise={noise}, seed={seed})")
    plt.xlabel("self-influence score")
    plt.ylabel("count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "self_influence_hist.png")
    plt.close()

    topk = min(25, len(scores))
    top_idx = torch.topk(scores, k=topk, largest=True).indices
    top_table = []
    for rank, i in enumerate(top_idx.tolist(), start=1):
        top_table.append(
            {
                "rank": rank,
                "subset_pos": int(i),
                "full_train_index": int(noisy_subset.subset_indices[i].item()),
                "score": float(scores[i].item()),
                "is_noisy": bool(is_noisy[i].item()),
                "clean_label": int(noisy_subset.clean_labels[i].item()),
                "noisy_label": int(noisy_subset.noisy_labels[i].item()),
            }
        )
    _write_json(out_dir / "top_self_influence.json", {"top": top_table})

    print(f"Saved influence outputs in: {out_dir}")
    print(f"  runtime: {runtime_s:.2f}s | auc (noisy detection): {auc:.3f}")
    if len(noisy_scores) > 0:
        print(
            f"  mean self-influence noisy={noisy_scores.mean().item():.4f} clean={clean_scores.mean().item():.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="logreg", choices=["logreg", "mlp"])
    parser.add_argument("--noise", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train_subset", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--data_root", type=str, default="data")
    parser.add_argument("--results_root", type=str, default="results")
    args = parser.parse_args()

    requested = _device_from_arg(args.device)
    if requested.type != "cpu":
        print(f"Heads-up: TracInCPFast runs on CPU to avoid device mismatch (requested {requested}).")

    print(
        f"Influence run: self_influence | model={args.model} noise={args.noise} seed={args.seed} device=cpu"
    )

    run_self_influence(
        model_name=args.model,
        noise=float(args.noise),
        seed=int(args.seed),
        train_subset=int(args.train_subset),
        batch_size=int(args.batch_size),
        data_root=args.data_root,
        results_root=args.results_root,
    )


if __name__ == "__main__":
    main()
