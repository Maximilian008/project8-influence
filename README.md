Project 8 — Influence Functions (TracIn) under Label Noise
===========================================================

Overview
--------
This project checks whether noisy training examples are more influential than clean ones
using Captum's TracInCPFast self-influence on FashionMNIST with:
- Logistic Regression
- MLP (1 hidden layer, 256 units)

Noise is injected only into the training split (symmetric random label noise with a distinct label).
Influence is computed on the training set using TracIn self-influence (training-trajectory influence).
Workflow: train → save checkpoints → compute self-influence → aggregate & plot.
Canonical report source (Overleaf-ready): `overleaf_upload/main.tex`.


Setup
-----
Create/activate a Python 3.9+ environment and install dependencies:

    python3 -m pip install -r requirements.txt

Optional (for prettier tables):

    python3 -m pip install pandas tabulate

If Matplotlib warns about a non-writable config directory, set:

    export MPLCONFIGDIR=/tmp/matplotlib_cache

Environment versions used are captured in `environment.md`.


Main Commands (Base Runs)
-------------------------
1) Train models across seeds and noise levels:

    python3 -m src.run_experiments
    # uses seeds/noise from src/config.py

2) Compute TracIn self-influence for each run:

    for model in logreg mlp; do
      for noise in 0.0 0.1 0.2 0.4; do
        for seed in 0 1 2 3 4; do
          python3 -m src.influence \
            --model $model --noise $noise --seed $seed \
            --train_subset 5000 --batch_size 2048
        done
      done
    done

3) Generate plots and summary tables:

    python3 -m src.make_plots
    python3 -m src.topk_analysis
    python3 -m src.topk_bottomk_analysis
    python3 -m src.effect_size_analysis


Size-Sweep Commands (Optional)
------------------------------
Run size sweep training:

    python3 -m src.size_sweep --sizes 5000 10000 20000 40000 60000

Compute influence for each size:

    for size in 5000 10000 20000 40000 60000; do
      for model in logreg mlp; do
        for noise in 0.0 0.1 0.2 0.4; do
          for seed in 0 1 2 3 4; do
            python3 -m src.influence \
              --model $model --noise $noise --seed $seed \
              --train_subset $size --batch_size 2048 \
              --results_root results/size_sweep/size_${size}
          done
        done
      done
    done

Generate plots for each size:

    for size in 5000 10000 20000 40000 60000; do
      python3 -m src.make_plots --results_root results/size_sweep/size_${size}
      python3 -m src.topk_analysis --results_root results/size_sweep/size_${size}
      python3 -m src.topk_bottomk_analysis --results_root results/size_sweep/size_${size}
      python3 -m src.effect_size_analysis --results_root results/size_sweep/size_${size}
    done


Outputs / Folder Structure
--------------------------
Training + influence artifacts:

    results/runs/<model>/noise_<x>/seed_<s>/
      - checkpoints/*.pt
      - metrics.json
      - noise_info.json
      - noise_payload.pt   (exact noisy labels used for training)
      - influence/self_influence.pt
      - influence/self_influence_summary.json

Aggregate plots/tables:

    results/plots/overview/summary.csv
    results/plots/topk/topk_summary.csv
    results/plots/topk_bottomk/topk_bottomk_summary.csv
    results/plots/effect_size/effect_size_summary.csv
    results/plots/FINAL_results_table.csv
    results/plots/FINAL_results_table_pretty.md

Overleaf assets (report-ready):

    overleaf_upload/main.tex
    overleaf_upload/references.bib
    overleaf_upload/figures/*.png  (copied from results/plots/**)

If you compile locally, run LaTeX from inside `overleaf_upload/` so the bibliography resolves.


How to Reproduce Tables/Figures
-------------------------------
1) Run training and influence (see Main Commands).
2) Generate plots/tables (make_plots + topk + effect_size).
3) Final table files are in `results/plots/FINAL_results_table.*`.
4) Copy report figures into `overleaf_upload/figures/` from `results/plots/**` if needed.

Note: The current `summary.csv` contains seeds {0,1,2,3,4}. If you add more seeds,
regenerate the tables so the aggregates match.
