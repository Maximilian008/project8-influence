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
class ESRow:
    model: str
    seed: int
    noise: float

    train_subset: Optional[int]
    num_noisy: Optional[int]
    frac_noisy: Optional[float]

    mean_noisy: Optional[float]
    mean_clean: Optional[float]
    std_noisy: Optional[float]
    std_clean: Optional[float]

    mean_diff: Optional[float]     # mean(noisy) - mean(clean)
    cohen_d: Optional[float]       # standardized mean diff

    perm_B: Optional[int]
    perm_alt: Optional[str]
    perm_p: Optional[float]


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
    Your saved format:
      dict with keys: scores (Tensor [N]), is_noisy (Tensor [N] bool)
    """
    path = influence_dir / "self_influence.pt"
    if not path.exists():
        return None, None

    obj = torch.load(path, map_location="cpu")

    if isinstance(obj, dict):
        scores = obj.get("scores", None)
        is_noisy = obj.get("is_noisy", None)

        if isinstance(scores, torch.Tensor):
            scores_t = scores.detach().cpu().flatten().float()
        else:
            scores_t = None

        if isinstance(is_noisy, torch.Tensor):
            mask_t = is_noisy.detach().cpu().flatten()
            if mask_t.dtype != torch.bool:
                mask_t = mask_t.bool()
        else:
            mask_t = None

        return scores_t, mask_t

    # fallback (not expected in your repo)
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().flatten().float(), None

    return None, None


# -------------------------
# Stats
# -------------------------

def safe_std(x: torch.Tensor) -> float:
    # population std isn't desired here; use sample std (unbiased) when possible
    if x.numel() <= 1:
        return float("nan")
    return float(x.float().std(unbiased=True).item())


def cohen_d(noisy: torch.Tensor, clean: torch.Tensor) -> float:
    """
    Cohen's d = (mean1 - mean0) / pooled_sd
    pooled_sd uses unbiased (n-1) variances.
    """
    n1 = int(noisy.numel())
    n0 = int(clean.numel())
    if n1 < 2 or n0 < 2:
        return float("nan")

    m1 = noisy.float().mean().item()
    m0 = clean.float().mean().item()

    s1 = noisy.float().std(unbiased=True).item()
    s0 = clean.float().std(unbiased=True).item()

    # pooled variance
    pooled_var = (((n1 - 1) * (s1 ** 2)) + ((n0 - 1) * (s0 ** 2))) / float(n1 + n0 - 2)
    if pooled_var <= 0:
        return float("nan")

    return float((m1 - m0) / math.sqrt(pooled_var))


def permutation_test_mean_diff(
    scores: torch.Tensor,
    is_noisy: torch.Tensor,
    B: int,
    alternative: str,
    rng_seed: int,
) -> float:
    """
    Permutation test on mean difference with fixed group sizes.
    statistic = mean(group1) - mean(group0)
    alternative: 'greater' | 'two-sided' | 'less'
    """
    scores = scores.detach().cpu().float()
    is_noisy = is_noisy.detach().cpu().bool()

    n = int(scores.numel())
    n1 = int(is_noisy.sum().item())
    n0 = n - n1

    if n1 == 0 or n0 == 0:
        return float("nan")

    obs = float(scores[is_noisy].mean().item() - scores[~is_noisy].mean().item())

    total_sum = float(scores.sum().item())
    g = torch.Generator()
    g.manual_seed(int(rng_seed))

    extreme = 0
    for _ in range(int(B)):
        perm = torch.randperm(n, generator=g)
        idx1 = perm[:n1]
        sum1 = float(scores[idx1].sum().item())
        mean1 = sum1 / float(n1)
        mean0 = (total_sum - sum1) / float(n0)
        stat = mean1 - mean0

        if alternative == "greater":
            if stat >= obs:
                extreme += 1
        elif alternative == "less":
            if stat <= obs:
                extreme += 1
        else:  # two-sided
            if abs(stat) >= abs(obs):
                extreme += 1

    # add-one smoothing to avoid p=0
    p = (extreme + 1) / float(B + 1)
    return float(p)


# -------------------------
# Computation over runs
# -------------------------

def build_row_for_run(run_root: Path, B: int, alternative: str) -> Optional[ESRow]:
    model, noise, seed = parse_run_identifiers(run_root)
    influence_dir = run_root / "influence"

    scores, mask = load_scores_and_mask(influence_dir)
    if scores is None or mask is None:
        print(f"Heads-up: missing scores/is_noisy in {influence_dir}")
        return None

    n = int(scores.numel())
    if int(mask.numel()) != n:
        print(f"Heads-up: shape mismatch in {run_root}: scores={n}, is_noisy={int(mask.numel())}")
        return None

    train_subset = load_train_subset_from_noise_info(run_root)
    if train_subset is None:
        train_subset = n

    noisy = scores[mask]
    clean = scores[~mask]

    num_noisy = int(mask.sum().item())
    frac_noisy = float(num_noisy / float(n)) if n > 0 else float("nan")

    mean_noisy = float(noisy.mean().item()) if noisy.numel() > 0 else float("nan")
    mean_clean = float(clean.mean().item()) if clean.numel() > 0 else float("nan")
    std_noisy = safe_std(noisy) if noisy.numel() > 0 else float("nan")
    std_clean = safe_std(clean) if clean.numel() > 0 else float("nan")

    mean_diff = float(mean_noisy - mean_clean) if (not math.isnan(mean_noisy) and not math.isnan(mean_clean)) else float("nan")
    d = cohen_d(noisy, clean)

    # deterministic per-run RNG seed
    # (keeps your results reproducible)
    rng_seed = 100_000 + (0 if model == "logreg" else 50_000) + (seed * 1000) + int(round(noise * 100))

    p = permutation_test_mean_diff(scores, mask, B=B, alternative=alternative, rng_seed=rng_seed)

    return ESRow(
        model=model,
        seed=seed,
        noise=float(noise),
        train_subset=int(train_subset) if train_subset is not None else None,
        num_noisy=int(num_noisy),
        frac_noisy=float(frac_noisy),
        mean_noisy=mean_noisy,
        mean_clean=mean_clean,
        std_noisy=std_noisy,
        std_clean=std_clean,
        mean_diff=mean_diff,
        cohen_d=float(d),
        perm_B=int(B),
        perm_alt=str(alternative),
        perm_p=float(p),
    )


def collect_rows(results_root: Path, B: int, alternative: str) -> List[ESRow]:
    run_roots = find_run_roots(results_root)
    rows: List[ESRow] = []
    for rr in run_roots:
        r = build_row_for_run(rr, B=B, alternative=alternative)
        if r is not None:
            rows.append(r)
    return rows


# -------------------------
# CSV export
# -------------------------

def write_csv(rows: List[ESRow], out_path: Path) -> None:
    ensure_dir(out_path.parent)
    fieldnames = list(asdict(rows[0]).keys()) if rows else [f.name for f in ESRow.__dataclass_fields__.values()]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            d = asdict(r)
            w.writerow({k: ("" if d[k] is None else d[k]) for k in fieldnames})


# -------------------------
# Plotting
# -------------------------

def plot_lines_per_seed(
    rows: List[ESRow],
    model: str,
    y_getter: str,
    title: str,
    ylabel: str,
    out_path: Path,
    transform: Optional[str] = None,  # None | "neglog10"
) -> None:
    ensure_dir(out_path.parent)

    filt = [r for r in rows if r.model == model]
    if not filt:
        print(f"Info: no rows for model={model}; skipping plot {out_path.name}")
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
            y = getattr(r0, y_getter)

            if y is None:
                continue
            if isinstance(y, float) and is_nan(y):
                continue

            yv = float(y)
            if transform == "neglog10":
                if yv <= 0 or math.isnan(yv):
                    continue
                yv = -math.log10(yv)

            xs.append(float(n))
            ys.append(float(yv))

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


def make_all_plots(rows: List[ESRow], out_dir: Path) -> None:
    models = stable_unique([r.model for r in rows])
    for m in models:
        plot_lines_per_seed(
            rows,
            model=m,
            y_getter="cohen_d",
            title=f"{m.upper()} | Cohen's d (noisy vs clean) vs label noise",
            ylabel="Cohen's d",
            out_path=out_dir / f"effectsize_cohen_d_vs_noise_{m}.png",
        )
        plot_lines_per_seed(
            rows,
            model=m,
            y_getter="perm_p",
            title=f"{m.upper()} | Permutation test p-value vs label noise",
            ylabel="-log10(p)  (higher = more significant)",
            out_path=out_dir / f"effectsize_perm_p_vs_noise_{m}.png",
            transform="neglog10",
        )


# -------------------------
# CLI
# -------------------------

def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute effect sizes + permutation tests for self-influence (noisy vs clean).")
    p.add_argument("--num_permutations", type=int, default=2000, help="Number of permutations per run (default: 2000).")
    p.add_argument(
        "--alternative",
        type=str,
        default="greater",
        choices=["greater", "two-sided", "less"],
        help="Permutation test alternative (default: greater, i.e., noisy > clean).",
    )
    p.add_argument("--results_root", type=str, default="results")
    p.add_argument("--out_dir", type=str, default="")
    return p.parse_args(list(argv))


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(sys.argv[1:] if argv is None else argv)

    results_root = Path(args.results_root).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (results_root / "plots" / "effect_size")
    ensure_dir(out_dir)

    rows = collect_rows(results_root, B=int(args.num_permutations), alternative=str(args.alternative))
    if not rows:
        print("No rows computed.")
        print("  Check that influence artifacts exist under results/runs/**/influence/self_influence.pt")
        return

    rows_sorted = sorted(rows, key=lambda r: (r.model, r.seed, r.noise))

    csv_path = out_dir / "effect_size_summary.csv"
    write_csv(rows_sorted, csv_path)
    make_all_plots(rows_sorted, out_dir)

    print(f"Saved summary: {csv_path}")
    print(f"Saved plots in: {out_dir}")

    models = stable_unique([r.model for r in rows_sorted])
    for m in models:
        ms = [r for r in rows_sorted if r.model == m]
        seeds = stable_unique(sorted([r.seed for r in ms]))
        noises = sort_noise(stable_unique([r.noise for r in ms]))
        print(f"Summary: model={m} | seeds={seeds} | noise_levels={noises}")
        if any((r.num_noisy == 0) for r in ms):
            print("  FYI: noise=0.0 has no noisy points; d and p-value are expected to be NaN/undefined there.")


if __name__ == "__main__":
    main()
