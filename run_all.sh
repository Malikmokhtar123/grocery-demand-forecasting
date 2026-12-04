#!/bin/bash
# Reproduces every experiment in the report, in order.
#
# Usage, from the repo root after putting the M5 csv files in data/raw/ (see README):
#   bash run_all.sh               # run every step whose outputs are not all there
#   FORCE=1 bash run_all.sh       # rerun every step, even if its outputs exist
#   DRY_RUN=1 bash run_all.sh     # only print which steps would run or be skipped
#
# A step is skipped only when ALL of its outputs exist:
#   data            data/processed/m5_foods_tx.npz and its _summary.json
#   baselines       results/metrics_baselines.json, the four baseline arrays in
#                   results/preds/ and both LightGBM model files in results/
#   neural run TAG  results/runs/TAG.json, results/preds/TAG.npy and checkpoints/TAG.pt
# The repo ships the JSON metrics but not the arrays, model files or checkpoints, so on a
# fresh clone every step runs. A rerun overwrites the published files in results/, demo/
# and presentation/charts/; compare with `git diff --stat results/ demo/ presentation/charts/`
# and restore with `git checkout -- results/ demo/ presentation/charts/`.
# Total time on a 2-core CPU: about 3 hours.
set -euo pipefail
cd "$(dirname "$0")"
FORCE=${FORCE:-0}
DRY_RUN=${DRY_RUN:-0}
PY=${PYTHON:-python}

# Print the first file that does not exist; return 1 if they all exist.
first_missing() {
  for f in "$@"; do
    if [ ! -f "$f" ]; then echo "$f"; return 0; fi
  done
  return 1
}

# step NAME LOGFILE OUTPUT... -- COMMAND...
step() {
  local name=$1 log=$2; shift 2
  local outs=()
  while [ "$1" != "--" ]; do outs+=("$1"); shift; done
  shift
  local why
  if [ "$FORCE" = 1 ]; then
    why="FORCE=1"
  elif why=$(first_missing "${outs[@]}"); then
    why="missing $why"
  else
    echo "skip  $name (all outputs exist)"
    return 0
  fi
  echo "run   $name ($why)"
  if [ "$DRY_RUN" = 1 ]; then echo "      $* > logs/$log"; return 0; fi
  "$@" > "logs/$log" 2>&1
}

# Steps that only read finished results; they always run (seconds each).
always() {
  echo "run   $*"
  if [ "$DRY_RUN" != 1 ]; then "$@"; fi
}

nn() {  # nn TAG ARGS...
  local tag=$1; shift
  step "$tag" "$tag.log" results/runs/$tag.json results/preds/$tag.npy checkpoints/$tag.pt \
    -- $PY src/train_nn.py --tag "$tag" "$@"
}

if [ "$DRY_RUN" != 1 ]; then mkdir -p logs results; fi

# 1. data
step data data.log data/processed/m5_foods_tx.npz data/processed/m5_foods_tx_summary.json \
  -- $PY src/data.py --raw data/raw --out data/processed/m5_foods_tx.npz

# 2. baselines: seasonal naive, moving average, LightGBM direct and recursive
step baselines baselines.log results/metrics_baselines.json \
  results/preds/seasonal_naive.npy results/preds/moving_avg_28.npy \
  results/preds/lightgbm.npy results/preds/lightgbm_recursive.npy \
  results/lightgbm_model.txt results/lightgbm_recursive_model.txt \
  -- $PY src/run_baselines.py --recursive

# 3. main comparison, 3 seeds each
for seed in 0 1 2; do
  nn lstm_s$seed --config configs/lstm.yaml --seed $seed
  nn tft_s$seed  --config configs/tft.yaml  --seed $seed
  nn mlp_s$seed  --config configs/mlp.yaml  --seed $seed
done

# 4. loss function (LSTM)
nn lstm_mse_s0     --config configs/lstm.yaml --seed 0 --set loss=mse
nn lstm_poisson_s0 --config configs/lstm.yaml --seed 0 --set loss=poisson

# 5. input ablations (TFT)
nn tft_noprice_s0 --config configs/tft.yaml --seed 0 --set drop_price=true
nn tft_nocal_s0   --config configs/tft.yaml --seed 0 --set drop_calendar=true
nn tft_noids_s0   --config configs/tft.yaml --seed 0 --set drop_ids=true

# 6. history length (LSTM)
nn lstm_L28_s0 --config configs/lstm.yaml --seed 0 --set L=28
nn lstm_L56_s0 --config configs/lstm.yaml --seed 0 --set L=56

# 7. tables, charts and the demo page (need the arrays from steps 2 and 3)
always $PY src/summarize.py
always $PY src/report_tables.py
always $PY presentation/make_charts.py
always $PY src/export_demo.py
