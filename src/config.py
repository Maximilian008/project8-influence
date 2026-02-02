from dataclasses import dataclass
from typing import List
import torch

def get_device() -> torch.device:
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

@dataclass
class Config:
    # Repro
    seeds: List[int] = (3, 4, 5)

    # Data sizes (start small; later increase)
    batch_size: int = 128
    train_subset: int = 5000
    val_subset: int = 1000
    test_subset: int = 1000

    # Noise sweep (later)
    noise_levels: List[float] = (0.0, 0.1, 0.2, 0.4)

    # Logistic regression training
    lr_lr: float = 1e-2
    epochs_lr: int = 5

    # MLP training (later)
    lr_mlp: float = 1e-3
    epochs_mlp: int = 8
    hidden_size: int = 256

    # Influence budget (later)
    infl_test_points: int = 50
    top_k: List[int] = (10, 50, 100)

    # Size sweep candidates (for stability/robustness checks)
    size_sweep_train_subsets: List[int] = (5000, 10000, 20000, 40000, 60000)

    device: torch.device = get_device()

CFG = Config()
