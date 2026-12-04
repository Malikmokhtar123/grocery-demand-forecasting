# Deep Learning for Item-Level Grocery Demand Forecasting

CSCE 5218 Deep Learning, Fall 2026 final project (Malik Mokhtar).

I forecast daily unit sales 28 days ahead for every FOODS item in the three Texas stores of Walmart's M5 dataset (4,311 item-store series), and compare three neural networks (an MLP, an LSTM encoder-decoder, and a Temporal Fusion Transformer that I implemented from the paper) with a seasonal naive forecast, a 28-day moving average and two LightGBM models. All models are scored on the same held-out 28-day test window, Apr 25 to May 22, 2016.

* Report: `report/Grocery_Demand_Forecasting_Report.pdf`
* Presentation video (with demo): https://youtu.be/lQEMtBjRYyQ
* Demo dashboard: `demo/index.html` (open it in a browser, no server needed)

## Results

| Model | Runs | WRMSSE | MAE | RMSE | WAPE (%) | MAPE, store x dept (%) | MAPE, store (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Seasonal naive | 1 | 1.075 | 1.404 | 3.001 | 78.6 | 18.0 | 12.4 |
| Moving average (28 days) | 1 | 0.848 | 1.197 | 2.476 | 67.0 | 16.7 | 12.4 |
| LightGBM, direct | 1 | 0.841 | 1.223 | 2.572 | 68.5 | **11.5** | 8.6 |
| LightGBM, recursive | 1 | **0.820** | 1.235 | **2.384** | 69.1 | 12.2 | **8.4** |
| MLP | 3 | 0.850 ± 0.005 | 1.192 ± 0.003 | 2.402 ± 0.023 | 66.7 ± 0.2 | 15.3 ± 1.5 | 10.9 ± 1.6 |
| LSTM encoder-decoder | 3 | 0.840 ± 0.008 | 1.185 ± 0.004 | 2.441 ± 0.071 | 66.3 ± 0.2 | 15.4 ± 2.0 | 12.7 ± 2.1 |
| Temporal Fusion Transformer | 3 | 0.842 ± 0.005 | **1.179 ± 0.005** | 2.402 ± 0.016 | **66.0 ± 0.3** | 16.3 ± 1.7 | 14.1 ± 2.1 |

The recursive LightGBM had the best WRMSSE. The LSTM and the TFT tied at about 0.84 (within seed noise), about 2.5% behind it, and the TFT had the lowest MAE of these seven models. The LSTM and TFT beat the 28-day moving average by less than 0.01 WRMSSE, and the MLP did not beat it. The report's analysis suggests most of the gap to LightGBM comes from the overall level: test-month sales rose 8.3% over the validation month and the networks forecast about 12% low.

Lower is better for every metric. Bold marks the best value in each column. Neural models: mean ± standard deviation over 3 seeds. Baselines are deterministic (LightGBM seed 0). The presentation video shows the seed-0 runs (TFT 0.844, LSTM 0.844, MLP 0.857).

* **WRMSSE**: the M5 metric restricted to the item-store level (M5 level 12), not the full 12-level hierarchy. Each series' RMSE is divided by the RMSE of a one-day naive forecast over its own history, then weighted by its dollar sales in the 28 days before the forecast. WRMSSE = 1 means errors on that historical reference scale.
* **MAE, RMSE**: units per item per day, over all 4,311 x 28 forecasts.
* **WAPE**: total absolute error divided by total sales.
* **MAPE**: item-level MAPE is undefined because 52% of test item-days are zero, so it is computed on the 9 store x department daily totals and on the 3 store totals.

Full tables, ablations and per-run details: `results/tables.md`, `results/summary.json`, `results/runs/*.json`.

## Repository layout

```
configs/                 model configs (lstm.yaml, tft.yaml, mlp.yaml)
src/data.py              builds data/processed/m5_foods_tx.npz from the raw M5 CSVs
src/metrics.py           WRMSSE, MAE, RMSE, WAPE, aggregate MAPE, intermittent vs steady split
src/baselines.py         seasonal naive and moving average
src/lgbm_model.py        LightGBM: direct (sales features at least 28 days old) and recursive (lags from 1 day)
src/run_baselines.py     runs and scores the non-neural baselines
src/nn_data.py           window sampling for the neural models
src/models.py            MLP, LSTM encoder-decoder, Temporal Fusion Transformer, losses
src/train_nn.py          trains one neural model, early stops on validation, scores on test
src/predict.py           inference CLI for one item and store
src/summarize.py         collects every result into results/summary.json and results/tables.md
src/report_tables.py     prints the report's result tables from the result files
src/export_demo.py       builds the interactive demo page (demo/index.html)
run_all.sh               runs every experiment in the report, in order
results/                 metrics for every run (predictions and model files are not committed)
report/                  the final report (PDF)
presentation/            slide, chart and video scripts, charts, slides PDF, speaking script
demo/index.html          the dashboard shown in the video
```

## Setup

Tested with Python 3.13.18 on a 2-core CPU with 8 GB of RAM (no GPU). Exact package versions are pinned in `requirements.txt`:

```
pip install -r requirements.txt
```

## Getting the data

The data is not in this repo. Download the M5 Forecasting: Accuracy files from Kaggle
(https://www.kaggle.com/competitions/m5-forecasting-accuracy/data, accept the competition rules first)
and put these three files in `data/raw/`:

```
calendar.csv
sell_prices.csv
sales_train_evaluation.csv
```

The same files are also in the public repo https://github.com/Nixtla/m5-forecasts (`datasets/m5.zip`), which is where I got them.

## Reproducing the experiments

Run everything from the repo root.

```
# 1. preprocess (about 10 seconds)
python src/data.py --raw data/raw --out data/processed/m5_foods_tx.npz

# 2. baselines: seasonal naive, moving average, LightGBM direct and recursive (about 15 minutes)
python src/run_baselines.py --recursive

# 3. neural models, one run each (5 to 20 minutes each on 2 CPU cores)
python src/train_nn.py --config configs/lstm.yaml --seed 0 --tag lstm_s0
python src/train_nn.py --config configs/tft.yaml  --seed 0 --tag tft_s0
python src/train_nn.py --config configs/mlp.yaml  --seed 0 --tag mlp_s0

# 4. tables
python src/summarize.py
python src/report_tables.py
```

Or run every experiment in the report (3 seeds per neural model plus all ablations, about 3 hours on 2 cores):

```
bash run_all.sh               # runs every step whose outputs are not all there
DRY_RUN=1 bash run_all.sh     # prints which steps would run or be skipped, runs nothing
FORCE=1 bash run_all.sh       # reruns every step
```

### What is committed and what the pipeline rebuilds

| Path | In the repo | Made by |
| --- | --- | --- |
| `results/runs/*.json`, `results/metrics_baselines.json`, `results/summary.json`, `results/tables.md` | yes (the published numbers) | `train_nn.py`, `run_baselines.py`, `summarize.py` |
| `demo/index.html`, `presentation/charts/*.png`, `results/example_forecast.png` | yes | `export_demo.py`, `make_charts.py`, `predict.py --plot` |
| `data/processed/` | no | `data.py` |
| `results/preds/*.npy` (test forecasts) | no | `run_baselines.py`, `train_nn.py` |
| `results/lightgbm_model.txt`, `results/lightgbm_recursive_model.txt` | no | `run_baselines.py` |
| `checkpoints/*.pt` | no | `train_nn.py` |
| `logs/` | no | `run_all.sh` |

`run_all.sh` skips a step only when every output of that step exists. For a neural run that means `results/runs/TAG.json`, `results/preds/TAG.npy` and `checkpoints/TAG.pt`; for the baselines, `results/metrics_baselines.json`, the four baseline arrays and both LightGBM model files. The repo has the JSON files but not the arrays, model files or checkpoints, so on a fresh clone every step runs and all of the files above are rebuilt. The charts, the demo page, the steady vs. intermittent table in `report_tables.py` and `predict.py` all need those rebuilt files.

A rerun overwrites the published JSON files, charts and demo page. To compare a rerun with the published numbers use `git diff --stat results/ demo/ presentation/charts/`, and to go back to them use `git checkout -- results/ demo/ presentation/charts/`. Small differences in the last digits are possible on other hardware or thread counts.

Any config value can be overridden from the command line, which is how the ablations are run:

```
python src/train_nn.py --config configs/lstm.yaml --tag lstm_mse_s0 --set loss=mse
python src/train_nn.py --config configs/tft.yaml  --tag tft_noprice_s0 --set drop_price=true
python src/train_nn.py --config configs/lstm.yaml --tag lstm_L28_s0 --set L=28
```

A few runs were made with `--set threads=1` (when two jobs shared the CPU); this only changes speed. `max_minutes` is a wall-clock cap; every reported run stopped by early stopping before reaching it.

## Inference and demo

```
python src/predict.py --checkpoint checkpoints/tft_s0.pt --item FOODS_3_586 --store TX_2 --plot results/example_forecast.png
python src/export_demo.py   # writes demo/index.html
```

Checkpoints are written to `checkpoints/` by `train_nn.py` (so `bash run_all.sh` or a single `train_nn.py` run creates them) and are not committed.

## Protocol

* Splits are by time only: train d_1 to d_1885 (Jan 29, 2011 to Mar 27, 2016), validation d_1886 to d_1913 (Mar 28 to Apr 24, 2016), test d_1914 to d_1941 (Apr 25 to May 22, 2016).
* Training targets for every model are the last 730 training days, Mar 29, 2014 to Mar 27, 2016.
* Neural models: after each epoch, one 28-day forecast for every series made at the close of Mar 27, 2016 is scored by WRMSSE on the validation month; the best epoch is kept (patience 4).
* LightGBM models: early stopping on Tweedie loss over the validation days (patience 50 rounds). For the recursive model, each validation day uses the true sales before it, so this scores one-day-ahead forecasts, not the 28-day recursive forecast it is tested on.
* Test: every model forecasts the 28 test days at the close of Apr 24, 2016, using sales up to that day only, and is scored once. No model is refit on the validation month.
* Per-series scaling and the mean price used for price features come from training days only.
* Future prices are given to the models as known inputs. The data contains the prices actually charged, so this assumes the store knows its planned prices for the next four weeks when it forecasts.

## References

1. Makridakis, Spiliotis and Assimakopoulos (2022). M5 accuracy competition: Results, findings, and conclusions. International Journal of Forecasting 38(4).
2. Lim, Arik, Loeff and Pfister (2021). Temporal Fusion Transformers for interpretable multi-horizon time series forecasting. International Journal of Forecasting 37(4).
3. Hochreiter and Schmidhuber (1997). Long short-term memory. Neural Computation 9(8).
4. Ke et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. NeurIPS 30.
5. Hyndman and Koehler (2006). Another look at measures of forecast accuracy. International Journal of Forecasting 22(4).
6. Walmart and the M Open Forecasting Center (2020). M5 Forecasting: Accuracy. Kaggle.
