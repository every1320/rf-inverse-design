#!/usr/bin/env bash
# Full reproduction (~40 min on a 2-core laptop CPU). Requires requirements-dev.txt.
set -e
cd "$(dirname "$0")"
python training/make_datasets.py                  # ~15 min, writes data/*.npz (~40 MB, not in git)
for t in match_lc_lp match_lc_hp match_ms_stub; do python training/train_mdn.py $t 60; done
for t in filter_lc_bp3 filter_ms_stub3; do python training/train_mdn.py $t 100; done
python experiments/e01_validate.py                # simulator vs scikit-rf
python experiments/e02_benchmark.py               # AI vs optimisers
python experiments/e03_tolerance.py               # Monte-Carlo yield
python experiments/make_figures.py
python docs/make_pipeline_figure.py
python docs/build_report.py         # docs/RF_Inverse_Design_Lab_Report.pdf
