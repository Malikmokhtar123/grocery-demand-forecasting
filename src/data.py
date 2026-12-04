"""Data pipeline for M5 FOODS x Texas stores.

Reads the raw M5 CSVs, keeps the FOODS category in TX_1, TX_2 and TX_3,
joins the calendar and weekly prices, and writes one compact .npz file that
every model (baselines, LightGBM, MLP, LSTM, TFT) reads.

Day indices in this file are 0-based: d_1 in the CSV is index 0.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

# Splits from the proposal (1-based M5 day numbers, inclusive)
TRAIN_END = 1885   # d_1 .. d_1885
VAL_END = 1913     # d_1886 .. d_1913
TEST_END = 1941    # d_1914 .. d_1941
HORIZON = 28

EVENT_TYPES = ["none", "Cultural", "National", "Religious", "Sporting"]


def build(raw_dir: str, out_path: str, cat: str = "FOODS", state: str = "TX"):
    sales = pd.read_csv(os.path.join(raw_dir, "sales_train_evaluation.csv"))
    sales = sales[(sales.cat_id == cat) & (sales.state_id == state)].reset_index(drop=True)
    day_cols = [f"d_{i}" for i in range(1, TEST_END + 1)]
    Y = sales[day_cols].to_numpy(dtype=np.float32)          # (N, T)
    N, T = Y.shape

    cal = pd.read_csv(os.path.join(raw_dir, "calendar.csv")).iloc[:T].copy()
    wday = (cal.wday.to_numpy() - 1).astype(np.int64)        # 0..6 (0 = Saturday in M5)
    month = (cal.month.to_numpy() - 1).astype(np.int64)      # 0..11
    ev = cal.event_type_1.fillna("none").to_numpy()
    event_type = np.array([EVENT_TYPES.index(e) for e in ev], dtype=np.int64)
    snap = cal[f"snap_{state}"].to_numpy().astype(np.float32)

    # Weekly prices -> daily (N, T); NaN where the item was not on sale yet
    prices = pd.read_csv(os.path.join(raw_dir, "sell_prices.csv"))
    prices = prices[prices.store_id.str.startswith(state) & prices.item_id.str.startswith(cat)]
    key = sales.store_id + "|" + sales.item_id
    prices["key"] = prices.store_id + "|" + prices.item_id
    pw = prices.pivot_table(index="key", columns="wm_yr_wk", values="sell_price")
    pw = pw.reindex(key.values)
    weeks = cal.wm_yr_wk.to_numpy()
    week_pos = {w: i for i, w in enumerate(pw.columns)}
    price = pw.to_numpy(dtype=np.float32)[:, [week_pos[w] for w in weeks]]  # (N, T)
    has_price = ~np.isnan(price)

    # First day each item was actually on sale (first non-zero sale); leading
    # zeros before it are "not stocked yet", not real zero demand.
    nz = Y > 0
    first_sale = np.where(nz.any(1), nz.argmax(1), T - 1).astype(np.int64)

    # Fill missing prices with the item's nearest known price (back then forward)
    pdf = pd.DataFrame(price.T).bfill().ffill()
    price_f = pdf.to_numpy(dtype=np.float32).T
    # Price features use statistics from the training period only (no leakage)
    tr = slice(0, TRAIN_END)
    mean_price = np.nanmean(np.where(has_price[:, tr], price[:, tr], np.nan), axis=1)
    mean_price = np.where(np.isnan(mean_price), price_f[:, 0], mean_price).astype(np.float32)
    price_rel = np.log(price_f / mean_price[:, None]).astype(np.float32)        # relative price level
    price_chg = np.zeros_like(price_rel)
    price_chg[:, 1:] = np.log(price_f[:, 1:] / price_f[:, :-1])                 # day-over-day change

    # Per-series scale: mean daily sales from first sale to end of TRAIN (no leakage)
    idx = np.arange(T)[None, :]
    live_train = (idx >= first_sale[:, None]) & (idx < TRAIN_END)
    scale = (Y * live_train).sum(1) / np.maximum(live_train.sum(1), 1)
    scale = np.maximum(scale, 0.05).astype(np.float32)

    item_codes, item_idx = np.unique(sales.item_id, return_inverse=True)
    dept_codes, dept_idx = np.unique(sales.dept_id, return_inverse=True)
    store_codes, store_idx = np.unique(sales.store_id, return_inverse=True)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    np.savez_compressed(
        out_path, Y=Y, price=price_f, has_price=has_price, price_rel=price_rel, price_chg=price_chg,
        wday=wday, month=month, event_type=event_type, snap=snap,
        first_sale=first_sale, scale=scale,
        item_idx=item_idx, dept_idx=dept_idx, store_idx=store_idx,
        ids=np.array(sales.item_id + "_" + sales.store_id),
        item_codes=item_codes, dept_codes=dept_codes, store_codes=store_codes,
        dates=cal.date.to_numpy().astype(str),
    )
    summary = {
        "series": int(N), "days": int(T), "rows": int(N * T),
        "items": int(len(item_codes)), "stores": store_codes.tolist(), "depts": dept_codes.tolist(),
        "zero_share_all": float((Y == 0).mean()),
        "zero_share_test": float((Y[:, VAL_END:TEST_END] == 0).mean()),
        "mean_daily_units": float(Y[:, VAL_END:TEST_END].mean()),
        "date_range": [str(cal.date.iloc[0]), str(cal.date.iloc[-1])],
    }
    print(json.dumps(summary, indent=2))
    return summary


class M5Data:
    """Light wrapper around the .npz file."""

    def __init__(self, path: str):
        z = np.load(path, allow_pickle=True)
        for k in z.files:
            setattr(self, k, z[k])
        self.N, self.T = self.Y.shape


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed/m5_foods_tx.npz")
    a = ap.parse_args()
    s = build(a.raw, a.out)
    with open(os.path.splitext(a.out)[0] + "_summary.json", "w") as f:
        json.dump(s, f, indent=2)
