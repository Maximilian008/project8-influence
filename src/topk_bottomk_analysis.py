from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import torch


# -------------------------
# Data structures
# -------------------------

@dataclass
class TopBottomRow:
    model: str
    seed: int
    noise: float

    k: int
    k_eff: int
    n: int

    train_subset: Optional[int]
    num_noisy: int
    frac_noisy: float  # baseline

    # Top-K
    noisy_in_topk: int
    frac_noisy_topk: float
    enrichment_topk: Optional[float]  # top_frac / baseline

    # Bottom-K
    noisy_in_bottomk: int
    frac_noisy_bottomk: float
    enrichment_bottomk: Optional[float]  # bottom_frac / baseline

    # Contrast
    frac_diff_top_minus_bottom: float  # top_frac - bottom_frac
    enrichment_ratio_top_over_bottom: Optional[float]  # top_enrichment / bottom_enrichment


# -------------------------
# Helpers
# -------------------------

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def to_int(x: Any) -> Optional[int]:
    if x is None:
        return None
    try:
        return int(x)
    except Exception:
        return None


def stable_unique(items: Iterable[Any]) -> List[Any]:
    seen = set()
    out: List[Any] = []
    for it in items:
        if it in seen:
            continue
        seen.add(it)
        out.append(it)
    return out


def sort_noise(vals: Iterable[float]) -> List[float]:
    return sorted([float(v) for v in vals])


def is_nan(x: Any) -> bool:
    return isinstance(x, float) and math.isnan(x)


# -------------------------
# Discovery of runs
# -------------------------

def find_run_roots(results_root: Path) -> List[Path]:
    pattern = str(results_root / "runs" / "*" / "noise_*" / "seed_*" / "influence" / "self_influence.pt")
    paths = [Path(p) for p in glob.glob(pattern)]
    run_roots = [p.parent.parent for p in paths]  # .../seed_y
    return sorted(run_roots)


def parse_run_identifiers(run_root: Path) -> Tuple[str, float, int]:
    model = run_root.parent.parent.name
    noise_str = run_root.parent.name.replace("noise_", "")
    seed_str = run_root.name.replace("seed_", "")
    return model, float(noise_str), int(seed_str)


def load_train_subset_from_noise_info(run_root: Path) -> Optional[int]:
    path = run_root / "noise_info.json"
    if not path.exists():
        return None
    ni = load_json(path)
    return to_int(ni.get("train_subset"))


# -------------------------
# Loading influence payload
# -------------------------

def load_scores_and_mask(influence_dir: Path) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Expected saved format (your repo):
      dict with keys: scores (Tensor [N]), is_noisy (Tensor [N] bool or 0/1)
    """
    path = influence_dir / "self_influence.pt"
    if not path.exists():
        return None, None

    obj = torch.load(path, map_location="cpu")

    if not isinstance(obj, dict):
        return None, None

    scores = obj.get("scores", None)
    mask = obj.get("is_noisy", None)

    if not isinstance(scores, torch.Tensor) or not isinstance(mask, torch.Tensor):
        return None, None

    scores_t = scores.detach().cpu().flatten().float()
    mask_t = mask.detach().cpu().flatten()
    if mask_t.dtype != torch.bool:
        mask_t = mask_t.bool()

    return scores_t, mask_t


# -------------------------
# Computation
# -------------------------

def compute_topk(scores: torch.Tensor, is_noisy: torch.Tensor, k: int) -> Tuple[int, int, float]:
    n = int(scores.numel())
    k_eff = min(int(k), n)
    if k_eff <= 0:
        return 0, 0, 0.0
    idx = torch.topk(scores, k=k_eff, largest=True).indices
    noisy_count = int(is_noisy[idx].sum().item())
    frac = noisy_count / float(k_eff)
    return noisy_count, k_eff, float(frac)


def compute_bottomk(scores: torch.Tensor, is_noisy: torch.Tensor, k: int) -> Tuple[int, int, float]:
    n = int(scores.numel())
    k_eff = min(int(k), n)
    if k_eff <= 0:
        return 0, 0, 0.0
    idx = torch.topk(scores, k=k_eff, largest=False).indices
    noisy_count = int(is_noisy[idx].sum().item())
    frac = noisy_count / float(k_eff)
    return noisy_count, k_eff, float(frac)


def build_rows_for_run(run_root: Path, ks: List[int]) -> List[TopBottomRow]:
    model, noise, seed = parse_run_identifiers(run_root)
    influence_dir = run_root / "influence"

    scores, mask = load_scores_and_mask(influence_dir)
    if scores is None or mask is None:
        print(f"Heads-up: missing scores/is_noisy in {influence_dir}")
        return []

    n = int(scores.numel())
    if int(mask.numel()) != n:
        print(f"Heads-up: shape mismatch in {run_root}: scores={n}, is_noisy={int(mask.numel())}")
        return []

    train_subset = load_train_subset_from_noise_info(run_root)
    if train_subset is None:
        train_subset = n

    num_noisy = int(mask.sum().item())
    frac_noisy = float(num_noisy / float(n)) if n > 0 else float("nan")

    rows: List[TopBottomRow] = []
    for k in ks:
        top_noisy, k_eff_top, top_frac = compute_topk(scores, mask, k)
        bot_noisy, k_eff_bot, bot_frac = compute_bottomk(scores, mask, k)

        # k_eff should match (both min(k, n))
        k_eff = min(int(k), n)
        if k_eff_top != k_eff or k_eff_bot != k_eff:
            # just in case
            k_eff = min(k_eff_top, k_eff_bot)

        enr_top: Optional[float] = None
        enr_bot: Optional[float] = None
        enr_ratio: Optional[float] = None

        if frac_noisy > 0 and not math.isnan(frac_noisy):
            enr_top = float(top_frac / frac_noisy)
            enr_bot = float(bot_frac / frac_noisy)
            if enr_bot > 0 and not math.isnan(enr_bot):
                enr_ratio = float(enr_top / enr_bot)

        rows.append(
            TopBottomRow(
                model=model,
                seed=seed,
                noise=float(noise),
                k=int(k),
                k_eff=int(k_eff),
                n=int(n),
                train_subset=int(train_subset) if train_subset is not None else None,
                num_noisy=int(num_noisy),
                frac_noisy=float(frac_noisy),
                noisy_in_topk=int(top_noisy),
                frac_noisy_topk=float(top_frac),
                enrichment_topk=enr_top,
                noisy_in_bottomk=int(bot_noisy),
                frac_noisy_bottomk=float(bot_frac),
                enrichment_bottomk=enr_bot,
                frac_diff_top_minus_bottom=float(top_frac - bot_frac),
                enrichment_ratio_top_over_bottom=enr_ratio,
            )
        )

    return rows


def collect_all_rows(results_root: Path, ks: List[int]) -> List[TopBottomRow]:
    run_roots = find_run_roots(results_root)
    out: List[TopBottomRow] = []
    for rr in run_roots:
        out.extend(build_rows_for_run(rr, ks))
    return out


# -------------------------
# CSV export
# -------------------------

def write_csv(rows: List[TopBottomRow], out_path: Path) -> None:
    ensure_dir(out_path.parent)
    fieldnames = list(asdict(rows[0]).keys()) if rows else [f.name for f in TopBottomRow.__dataclass_fields__.values()]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            d = asdict(r)
            w.writerow({k: ("" if d[k] is None else d[k]) for k in fieldnames})


# -------------------------
# Plotting
# -------------------------

def plot_top_bottom_fraction(
    rows: List[TopBottomRow],
    model: str,
    k: int,
    title: str,
    out_path: Path,
) -> None:
    ensure_dir(out_path.parent)

    filt = [r for r in rows if r.model == model and r.k == k]
    if not filt:
        print(f"Info: no rows for model={model}, k={k}; skipping plot {out_path.name}")
        return

    seeds = stable_unique(sorted([r.seed for r in filt]))
    noises = sort_noise(stable_unique([r.noise for r in filt]))

    plt.figure()

    for s in seeds:
        # Top
        xs_t, ys_t = [], []
        # Bottom
        xs_b, ys_b = [], []

        for n in noises:
            cand = [r for r in filt if r.seed == s and abs(r.noise - n) < 1e-6]
            if not cand:
                continue
            r0 = cand[0]
            xs_t.append(float(n))
            ys_t.append(float(r0.frac_noisy_topk))
            xs_b.append(float(n))
            ys_b.append(float(r0.frac_noisy_bottomk))

        if xs_t and ys_t:
            plt.plot(xs_t, ys_t, marker="o", label=f"top-k | seed {s}")
        if xs_b and ys_b:
            plt.plot(xs_b, ys_b, marker="o", linestyle="--", label=f"bottom-k | seed {s}")

    plt.title(title)
    plt.xlabel("noise rate")
    plt.ylabel("fraction noisy")
    plt.xticks(noises)
    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_contrast(
    rows: List[TopBottomRow],
    model: str,
    k: int,
    title: str,
    out_path: Path,
) -> None:
    ensure_dir(out_path.parent)

    filt = [r for r in rows if r.model == model and r.k == k]
    if not filt:
        print(f"Info: no rows for model={model}, k={k}; skipping plot {out_path.name}")
        return

    seeds = stable_unique(sorted([r.seed for r in filt]))
    noises = sort_noise(stable_unique([r.noise for r in filt]))

    plt.figure()
    for s in seeds:
        xs, ys = [], []
        for n in noises:
            cand = [r for r in filt if r.seed == s and abs(r.noise - n) < 1e-6]
            if not cand:
                continue
            r0 = cand[0]
            y = r0.frac_diff_top_minus_bottom
            if isinstance(y, float) and is_nan(y):
                continue
            xs.append(float(n))
            ys.append(float(y))
        if xs and ys:
            plt.plot(xs, ys, marker="o", label=f"seed {s}")

    plt.title(title)
    plt.xlabel("noise rate")
    plt.ylabel("top_frac - bottom_frac")
    plt.xticks(noises)
    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def make_plots(rows: List[TopBottomRow], out_dir: Path, ks: List[int]) -> None:
    models = stable_unique([r.model for r in rows])
    for m in models:
        for k in ks:
            plot_top_bottom_fraction(
                rows,
                model=m,
                k=k,
                title=f"{m.upper()} | Top-{k} vs Bottom-{k} noisy fraction",
                out_path=out_dir / f"top_bottom_noisy_frac_{m}_k{k}.png",
            )
            plot_contrast(
                rows,
                model=m,
                k=k,
                title=f"{m.upper()} | (Top-{k} - Bottom-{k}) noisy fraction vs noise",
                out_path=out_dir / f"top_bottom_contrast_{m}_k{k}.png",
            )


# -------------------------
# CLI
# -------------------------

def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute Top-K and Bottom-K noisy fractions from self-influence.")
    p.add_argument("--ks", nargs="+", type=int, default=[50, 100, 200], help="K values (default: 50 100 200).")
    p.add_argument("--results_root", type=str, default="results")
    p.add_argument("--out_dir", type=str, default="")
    return p.parse_args(list(argv))


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    ks = [int(k) for k in args.ks]

    results_root = Path(args.results_root).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (results_root / "plots" / "topk_bottomk")
    ensure_dir(out_dir)

    rows = collect_all_rows(results_root, ks)
    if not rows:
        print("No rows computed. Check results/runs/**/influence/self_influence.pt exists.")
        return

    rows_sorted = sorted(rows, key=lambda r: (r.model, r.k, r.seed, r.noise))

    csv_path = out_dir / "topk_bottomk_summary.csv"
    write_csv(rows_sorted, csv_path)
    make_plots(rows_sorted, out_dir, ks)

    print(f"Saved summary: {csv_path}")
    print(f"Saved plots in: {out_dir}")

    for m in stable_unique([r.model for r in rows_sorted]):
        ms = [r for r in rows_sorted if r.model == m]
        seeds = stable_unique(sorted([r.seed for r in ms]))
        noises = sort_noise(stable_unique([r.noise for r in ms]))
        print(f"Summary: model={m} | seeds={seeds} | noise_levels={noises} | ks={ks}")


if __name__ == "__main__":
    main()
