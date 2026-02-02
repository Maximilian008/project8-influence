# src/train.py

import os
from typing import Dict, Optional

import torch
import torch.nn as nn

from src.utils import ensure_dir


def acc(logits: torch.Tensor, y: torch.Tensor) -> float:
    return (logits.argmax(1) == y).float().mean().item()


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader, device: torch.device) -> Dict[str, float]:
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_acc = 0.0
    n = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = loss_fn(logits, y)

        bs = x.size(0)
        total_loss += float(loss.item()) * bs
        total_acc += float(acc(logits, y)) * bs
        n += bs

    return {"loss": total_loss / n, "acc": total_acc / n}


def _save_checkpoint(
    model: torch.nn.Module,
    epoch: int,
    checkpoint_dir: str,
    filename: Optional[str] = None,
) -> str:
    ensure_dir(checkpoint_dir)
    if filename is None:
        filename = f"epoch_{epoch:03d}.pt"
    path = os.path.join(checkpoint_dir, filename)

    payload = {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
    }
    torch.save(payload, path)
    return path


def train_model(
    model: torch.nn.Module,
    train_loader,
    val_loader,
    device: torch.device,
    lr: float,
    epochs: int,
    checkpoint_dir: Optional[str] = None,
    checkpoint_every: int = 1,
) -> torch.nn.Module:
    """
    Trains a model and optionally saves checkpoints after each epoch.

    checkpoint_dir: if provided, saves torch checkpoints to that folder:
      - epoch_001.pt, epoch_002.pt, ...
      Each checkpoint contains {"epoch": ..., "model_state_dict": ...}
    """
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    for ep in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()

        val = evaluate(model, val_loader, device)
        print(f"Epoch {ep}/{epochs} | val loss {val['loss']:.4f} | val acc {val['acc']:.4f}")

        if checkpoint_dir is not None and (ep % checkpoint_every == 0):
            _save_checkpoint(model=model, epoch=ep, checkpoint_dir=checkpoint_dir)

    # also save a final checkpoint (redundant if last epoch already saved, but convenient)
    if checkpoint_dir is not None:
        _save_checkpoint(model=model, epoch=epochs, checkpoint_dir=checkpoint_dir, filename="final.pt")

    return model
