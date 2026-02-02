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
class TopKRow:
    model: str
    seed: int
    noise: float

    k: int
    k_eff: int

    train_subset: Optional[int]
    num_noisy: Optional[int]
    frac_noisy: Optional[float]

    noisy_in_topk: Optional[int]
    frac_noisy_topk: Optional[float]
    enrichment: Optional[float]  # frac_noisy_topk / frac_noisy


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


def to_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        return float(x)
    except Exception:
        return None


def is_nan(x: Any) -> bool:
    return isinstance(x, float) and math.isnan(x)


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


# -------------------------
# Discovery of runs
# -------------------------

def find_run_roots(results_root: Path) -> List[Path]:
    """
    Finds run roots like:
      results/runs/<model>/noise_<x>/seed_<y>
    by searching for influence artifacts.
    """
    pattern = str(results_root / "runs" / "*" / "noise_*" / "seed_*" / "influence" / "self_influence.pt")
    paths = [Path(p) for p in glob.glob(pattern)]
    run_roots = [p.parent.parent for p in paths]  # .../seed_y
    return sorted(run_roots)


def parse_run_identifiers(run_root: Path) -> Tuple[str, float, int]:
    # run_root: .../results/runs/<model>/noise_<x>/seed_<y>
    model = run_root.parent.parent.name
    noise_str = run_root.parent.name.replace("noise_", "")
    seed_str = run_root.name.replace("seed_", "")
    return model, float(noise_str), int(seed_str)


# -------------------------
# Loading scores + noisy mask
# -------------------------

def load_self_influence_payload(influence_dir: Path) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Loads per-sample self-influence scores and per-sample is_noisy mask from self_influence.pt.

    Expected format (your project):
      dict keys: ['scores', 'is_noisy', 'clean_labels', 'noisy_labels', 'subset_indices']
      scores: Tensor shape (train_subset,)
      is_noisy: Tensor shape (train_subset,) bool
    """
    path = influence_dir / "self_influence.pt"
    if not path.exists():
        return None, None

    obj = torch.load(path, map_location="cpu")

    scores: Optional[torch.Tensor] = None
    is_noisy: Optional[torch.Tensor] = None

    if isinstance(obj, torch.Tensor):
        # If someone stored only scores as a tensor, we cannot compute top-k noisy without mask.
        scores = obj.flatten().float()
        return scores, None

    if isinstance(obj, dict):
        if "scores" in obj and isinstance(obj["scores"], torch.Tensor):
            scores = obj["scores"].flatten().float()
        if "is_noisy" in obj and isinstance(obj["is_noisy"], torch.Tensor):
            # may be bool or 0/1
            is_noisy = obj["is_noisy"].flatten()
            if is_noisy.dtype != torch.bool:
                is_noisy = is_noisy.bool()
        return scores, is_noisy

    # Fallback: try to coerce to tensor
    try:
        scores = torch.tensor(obj, dtype=torch.float32).flatten()
        return scores, None
    except Exception:
        return None, None


def load_train_subset_from_noise_info(run_root: Path) -> Optional[int]:
    # optional metadata only
    path = run_root / "noise_info.json"
    if not path.exists():
        return None
    ni = load_json(path)
    return to_int(ni.get("train_subset"))


# -------------------------
# Computation
# -------------------------

def compute_topk(scores: torch.Tensor, is_noisy: torch.Tensor, ks: List[int]) -> Dict[int, Tuple[int, int, float]]:
    """
    Returns dict: k -> (noisy_in_topk, k_eff, frac_noisy_topk)
    """
    n = int(scores.numel())
    out: Dict[int, Tuple[int, int, float]] = {}

    for k in ks:
        k_eff = min(int(k), n)
        if k_eff <= 0:
            out[int(k)] = (0, 0, 0.0)
            continue

        top_idx = torch.topk(scores, k=k_eff, largest=True).indices
        noisy_in_topk = int(is_noisy[top_idx].sum().item())
        frac_noisy_topk = noisy_in_topk / float(k_eff)
        out[int(k)] = (noisy_in_topk, k_eff, float(frac_noisy_topk))

    return out


def build_rows_for_run(run_root: Path, ks: List[int]) -> List[TopKRow]:
    model, noise, seed = parse_run_identifiers(run_root)
    influence_dir = run_root / "influence"

    scores, is_noisy = load_self_influence_payload(influence_dir)
    if scores is None or is_noisy is None:
        print(f"Heads-up: can't compute Top-K for {run_root} (missing scores or is_noisy in self_influence.pt).")
        return []

    scores = scores.detach().cpu().float()
    is_noisy = is_noisy.detach().cpu().bool()

    n = int(scores.numel())
    if int(is_noisy.numel()) != n:
        print(f"Heads-up: shape mismatch in {run_root}: scores={n}, is_noisy={int(is_noisy.numel())}")
        return []

    train_subset = load_train_subset_from_noise_info(run_root)
    if train_subset is None:
        train_subset = n

    num_noisy = int(is_noisy.sum().item())
    frac_noisy = float(num_noisy / float(n)) if n > 0 else float("nan")

    stats = compute_topk(scores, is_noisy, ks)

    rows: List[TopKRow] = []
    for k in ks:
        noisy_in_topk, k_eff, frac_topk = stats[int(k)]
        enr: Optional[float] = None
        if frac_noisy > 0 and not math.isnan(frac_noisy):
            enr = float(frac_topk / frac_noisy)

        rows.append(
            TopKRow(
                model=model,
                seed=seed,
                noise=float(noise),
                k=int(k),
                k_eff=int(k_eff),
                train_subset=int(train_subset) if train_subset is not None else None,
                num_noisy=int(num_noisy),
                frac_noisy=float(frac_noisy),
                noisy_in_topk=int(noisy_in_topk),
                frac_noisy_topk=float(frac_topk),
                enrichment=enr,
            )
        )

    # sanity warning if k_eff < requested max K
    max_k = max(int(k) for k in ks) if ks else 0
    if n < max_k:
        print(f"Heads-up: only {n} scores in {run_root}; requested up to K={max_k}. Using k_eff=min(K,n).")

    return rows


def collect_all_rows(results_root: Path, ks: List[int]) -> List[TopKRow]:
    run_roots = find_run_roots(results_root)
    out: List[TopKRow] = []
    for rr in run_roots:
        out.extend(build_rows_for_run(rr, ks))
    return out


# -------------------------
# CSV export
# -------------------------

def write_csv(rows: List[TopKRow], out_path: Path) -> None:
    ensure_dir(out_path.parent)
    fieldnames = list(asdict(rows[0]).keys()) if rows else [f.name for f in TopKRow.__dataclass_fields__.values()]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            d = asdict(r)
            w.writerow({k: ("" if d[k] is None else d[k]) for k in fieldnames})


# -------------------------
# Plotting
# -------------------------

def plot_metric_vs_noise(
    rows: List[TopKRow],
    model: str,
    k: int,
    metric: str,
    title: str,
    ylabel: str,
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
        xs: List[float] = []
        ys: List[float] = []
        for n in noises:
            cand = [r for r in filt if r.seed == s and abs(r.noise - n) < 1e-6]
            if not cand:
                continue
            r0 = cand[0]
            y = getattr(r0, metric)
            if y is None:
                continue
            if isinstance(y, float) and is_nan(y):
                continue
            xs.append(float(n))
            ys.append(float(y))
        if xs and ys:
            plt.plot(xs, ys, marker="o", label=f"seed {s}")

    plt.title(title)
    plt.xlabel("noise rate")
    plt.ylabel(ylabel)
    plt.xticks(noises)
    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def make_plots(rows: List[TopKRow], out_dir: Path, ks: List[int]) -> None:
    models = stable_unique([r.model for r in rows])

    for m in models:
        for k in ks:
            plot_metric_vs_noise(
                rows,
                model=m,
                k=k,
                metric="frac_noisy_topk",
                title=f"{m.upper()} | Top-{k} noisy fraction vs label noise",
                ylabel="fraction noisy in Top-K",
                out_path=out_dir / f"topk_noisy_frac_vs_noise_{m}_k{k}.png",
            )
            plot_metric_vs_noise(
                rows,
                model=m,
                k=k,
                metric="enrichment",
                title=f"{m.upper()} | Top-{k} enrichment vs label noise",
                ylabel="(Top-K noisy frac) / (baseline noisy frac)",
                out_path=out_dir / f"topk_enrichment_vs_noise_{m}_k{k}.png",
            )


# -------------------------
# CLI
# -------------------------

def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute Top-K noisy fraction among most self-influential training samples.")
    p.add_argument(
        "--ks",
        nargs="+",
        type=int,
        default=[50, 100, 200],
        help="Top-K values to compute (default: 50 100 200).",
    )
    p.add_argument("--results_root", type=str, default="results")
    p.add_argument("--out_dir", type=str, default="")
    return p.parse_args(list(argv))


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    ks = [int(k) for k in args.ks]

    results_root = Path(args.results_root).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (results_root / "plots" / "topk")
    ensure_dir(out_dir)

    rows = collect_all_rows(results_root, ks)
    if not rows:
        print("No Top-K rows computed.")
        print("  Check that influence artifacts exist under results/runs/**/influence/self_influence.pt")
        return

    rows_sorted = sorted(rows, key=lambda r: (r.model, r.k, r.seed, r.noise))

    csv_path = out_dir / "topk_summary.csv"
    write_csv(rows_sorted, csv_path)
    make_plots(rows_sorted, out_dir, ks)

    print(f"Saved summary: {csv_path}")
    print(f"Saved plots in: {out_dir}")

    models = stable_unique([r.model for r in rows_sorted])
    for m in models:
        ms = [r for r in rows_sorted if r.model == m]
        seeds = stable_unique(sorted([r.seed for r in ms]))
        noises = sort_noise(stable_unique([r.noise for r in ms]))
        print(f"Summary: model={m} | seeds={seeds} | noise_levels={noises} | ks={ks}")


if __name__ == "__main__":
    main()
