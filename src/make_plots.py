"""
make_plots.py

Collects training + influence summaries from results/runs/** and generates:
- results/plots/summary.csv  (one table for report)
- AUC vs noise plots (per model)
- Mean/median self-influence gap vs noise plots (per model)
- Optional: training acc vs noise plots (per model)

Robust to:
- missing runs (e.g., seed=1 influence not computed yet)
- NaN values (e.g., AUC at noise=0.0 is undefined because num_noisy=0)
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt


# -------------------------
# Data structures
# -------------------------

@dataclass
class Row:
    model: str
    seed: int
    noise: float

    train_subset: Optional[int] = None
    num_noisy: Optional[int] = None
    frac_noisy: Optional[float] = None

    train_runtime_s: Optional[float] = None
    test_loss: Optional[float] = None
    test_acc: Optional[float] = None

    infl_device: Optional[str] = None
    infl_num_checkpoints: Optional[int] = None
    infl_runtime_s: Optional[float] = None

    mean_noisy: Optional[float] = None
    mean_clean: Optional[float] = None
    median_noisy: Optional[float] = None
    median_clean: Optional[float] = None
    auc_noisy_detection: Optional[float] = None

    mean_gap: Optional[float] = None
    median_gap: Optional[float] = None


# -------------------------
# Helpers
# -------------------------

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def is_nan(x: Any) -> bool:
    try:
        return isinstance(x, float) and math.isnan(x)
    except Exception:
        return False


def to_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        v = float(x)
        if math.isnan(v):
            return float("nan")
        return v
    except Exception:
        return None


def to_int(x: Any) -> Optional[int]:
    if x is None:
        return None
    try:
        return int(x)
    except Exception:
        return None


def load_json(path: Path) -> Dict[str, Any]:
    # Python json can parse NaN/Infinity if present
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def fmt_csv_val(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, float) and math.isnan(x):
        return "nan"
    return str(x)


def sort_noise(vals: List[float]) -> List[float]:
    return sorted(vals, key=lambda z: float(z))


def stable_unique(items: List[Any]) -> List[Any]:
    seen = set()
    out = []
    for it in items:
        if it in seen:
            continue
        seen.add(it)
        out.append(it)
    return out


# -------------------------
# Collection logic
# -------------------------

def find_influence_summaries(results_root: Path) -> List[Path]:
    # results_root is .../results
    pattern = str(results_root / "runs" / "*" / "noise_*" / "seed_*" / "influence" / "self_influence_summary.json")
    return [Path(p) for p in glob.glob(pattern)]


def infer_run_root(summary_path: Path) -> Path:
    # .../seed_X/influence/self_influence_summary.json -> .../seed_X
    return summary_path.parent.parent


def load_row_from_run(summary_path: Path) -> Row:
    run_root = infer_run_root(summary_path)

    infl = load_json(summary_path)
    model = str(infl.get("model"))
    noise = float(infl.get("noise"))
    seed = int(infl.get("seed"))

    row = Row(model=model, noise=noise, seed=seed)

    # Influence metadata
    row.infl_device = infl.get("device")
    row.infl_num_checkpoints = to_int(infl.get("num_checkpoints"))
    row.infl_runtime_s = to_float(infl.get("runtime_s"))

    si = infl.get("self_influence", {}) or {}
    row.mean_noisy = to_float(si.get("mean_noisy"))
    row.mean_clean = to_float(si.get("mean_clean"))
    row.median_noisy = to_float(si.get("median_noisy"))
    row.median_clean = to_float(si.get("median_clean"))
    row.auc_noisy_detection = to_float(si.get("auc_noisy_detection"))

    if row.mean_noisy is not None and row.mean_clean is not None and not (is_nan(row.mean_noisy) or is_nan(row.mean_clean)):
        row.mean_gap = float(row.mean_noisy) - float(row.mean_clean)
    else:
        row.mean_gap = float("nan") if (row.mean_noisy is not None or row.mean_clean is not None) else None

    if row.median_noisy is not None and row.median_clean is not None and not (is_nan(row.median_noisy) or is_nan(row.median_clean)):
        row.median_gap = float(row.median_noisy) - float(row.median_clean)
    else:
        row.median_gap = float("nan") if (row.median_noisy is not None or row.median_clean is not None) else None

    # Noise info
    noise_info_path = run_root / "noise_info.json"
    if noise_info_path.exists():
        ni = load_json(noise_info_path)
        row.train_subset = to_int(ni.get("train_subset"))
        row.num_noisy = to_int(ni.get("num_noisy"))
        row.frac_noisy = to_float(ni.get("frac_noisy"))

    # Training metrics
    metrics_path = run_root / "metrics.json"
    if metrics_path.exists():
        m = load_json(metrics_path)
        row.train_runtime_s = to_float(m.get("runtime_s"))
        row.test_loss = to_float(m.get("loss"))
        row.test_acc = to_float(m.get("acc"))

    return row


def collect_rows(results_root: Path) -> List[Row]:
    paths = find_influence_summaries(results_root)
    rows: List[Row] = []
    for p in paths:
        try:
            rows.append(load_row_from_run(p))
        except Exception as e:
            print(f"Heads-up: couldn't parse {p} | {e}")
    return rows


# -------------------------
# CSV export
# -------------------------

def write_csv(rows: List[Row], out_path: Path) -> None:
    ensure_dir(out_path.parent)
    fieldnames = list(asdict(rows[0]).keys()) if rows else [f.name for f in Row.__dataclass_fields__.values()]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            d = asdict(r)
            writer.writerow({k: fmt_csv_val(d.get(k)) for k in fieldnames})


# -------------------------
# Plotting
# -------------------------

def plot_lines_per_seed(
    rows: List[Row],
    model: str,
    y_getter: str,
    title: str,
    ylabel: str,
    out_path: Path,
    skip_nan: bool = True,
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
        xs = []
        ys = []
        for n in noises:
            candidates = [r for r in filt if r.seed == s and abs(r.noise - n) < 1e-12]
            if not candidates:
                continue
            r = candidates[0]
            y = getattr(r, y_getter)
            if y is None:
                continue
            if skip_nan and isinstance(y, float) and math.isnan(y):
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


def make_all_plots(rows: List[Row], out_dir: Path) -> None:
    models = stable_unique([r.model for r in rows])
    for m in models:
        plot_lines_per_seed(
            rows, m,
            y_getter="test_acc",
            title=f"{m.upper()} | Test accuracy vs label noise",
            ylabel="test accuracy",
            out_path=out_dir / f"training_acc_vs_noise_{m}.png",
        )
        plot_lines_per_seed(
            rows, m,
            y_getter="auc_noisy_detection",
            title=f"{m.upper()} | AUC(noisy detection) vs label noise",
            ylabel="AUC",
            out_path=out_dir / f"influence_auc_vs_noise_{m}.png",
        )
        plot_lines_per_seed(
            rows, m,
            y_getter="mean_gap",
            title=f"{m.upper()} | Mean(self-infl noisy - clean) vs label noise",
            ylabel="mean gap",
            out_path=out_dir / f"influence_mean_gap_vs_noise_{m}.png",
        )
        plot_lines_per_seed(
            rows, m,
            y_getter="median_gap",
            title=f"{m.upper()} | Median(self-infl noisy - clean) vs label noise",
            ylabel="median gap",
            out_path=out_dir / f"influence_median_gap_vs_noise_{m}.png",
        )


# -------------------------
# Main
# -------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Make overview plots from influence summaries.")
    p.add_argument("--results_root", type=str, default="results")
    p.add_argument("--out_dir", type=str, default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    results_root = Path(args.results_root).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (results_root / "plots" / "overview")
    ensure_dir(out_dir)

    # Collect from results_root (not project_root) so custom results_root works.
    rows = collect_rows(results_root)

    if not rows:
        # Give the user a helpful diagnostic
        print("No influence summary files found.")
        print("  Expected under: results/runs/**/influence/self_influence_summary.json")
        print("  Quick check command:")
        print("  find results/runs -name self_influence_summary.json | head")
        return

    rows_sorted = sorted(rows, key=lambda r: (r.model, r.seed, r.noise))

    csv_path = out_dir / "summary.csv"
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
        nan_auc = [r for r in ms if isinstance(r.auc_noisy_detection, float) and math.isnan(r.auc_noisy_detection)]
        if nan_auc:
            print("  FYI: AUC=NaN is expected when num_noisy=0 (noise=0.0).")


if __name__ == "__main__":
    main()
