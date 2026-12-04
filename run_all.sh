#!/bin/bash
# Reproduces every experiment in the report, in order.
# Usage, from the repo root after putting the M5 csv files in data/raw/ (see README):
#   bash run_all.sh
# Total time on a 2-core CPU: about 3 hours.
set -e
cd "$(dirname "$0")"
mkdir -p logs results

run() {
  tag=$1; shift
  if [ -f results/runs/$tag.json ]; then echo "skip $tag (done)"; return; fi
  echo "== $tag"
  python src/train_nn.py --tag $tag "$@" > logs/$tag.log 2>&1
}

# 1. data
python src/data.py --raw data/raw --out data/processed/m5_foods_tx.npz

# 2. baselines: seasonal naive, moving average, LightGBM direct and recursive
python src/run_baselines.py --recursive > logs/baselines.log 2>&1

# 3. main comparison, 3 seeds each
for seed in 0 1 2; do
  run lstm_s$seed --config configs/lstm.yaml --seed $seed
  run tft_s$seed  --config configs/tft.yaml  --seed $seed
  run mlp_s$seed  --config configs/mlp.yaml  --seed $seed
done

# 4. loss function (LSTM)
run lstm_mse_s0     --config configs/lstm.yaml --seed 0 --set loss=mse
run lstm_poisson_s0 --config configs/lstm.yaml --seed 0 --set loss=poisson

# 5. input ablations (TFT)
run tft_noprice_s0 --config configs/tft.yaml --seed 0 --set drop_price=true
run tft_nocal_s0   --config configs/tft.yaml --seed 0 --set drop_calendar=true
run tft_noids_s0   --config configs/tft.yaml --seed 0 --set drop_ids=true

# 6. history length (LSTM)
run lstm_L28_s0 --config configs/lstm.yaml --seed 0 --set L=28
run lstm_L56_s0 --config configs/lstm.yaml --seed 0 --set L=56

# 7. tables, charts and the demo page
python src/summarize.py
python presentation/make_charts.py
python src/export_demo.py
