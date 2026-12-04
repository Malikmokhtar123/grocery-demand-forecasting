"""Build the demo dashboard (demo/index.html) from saved test-window predictions.

The page is self-contained: data is inlined as JSON, charts are plain SVG.
It shows the top-selling series per store (by dollar sales), store totals,
the leaderboard and the TFT's learned variable importance.
"""
import argparse
import json
import os

import numpy as np

from data import M5Data, VAL_END, HORIZON
from metrics import Evaluator

MODELS = [  # (key, label, prediction file)
    ("tft", "TFT", "tft_s0"),
    ("lstm", "LSTM", "lstm_s0"),
    ("mlp", "MLP", "mlp_s0"),
    ("lgbm", "LightGBM", "lightgbm_recursive"),
    ("ma28", "Moving avg (28d)", "moving_avg_28"),
    ("snaive", "Seasonal naive", "seasonal_naive"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/m5_foods_tx.npz")
    ap.add_argument("--results", default="results")
    ap.add_argument("--per_store", type=int, default=150)
    ap.add_argument("--out", default="demo/index.html")
    a = ap.parse_args()
    d = M5Data(a.data)
    o = VAL_END
    ev = Evaluator(d, origin=o)
    preds, board = {}, []
    for key, label, f in MODELS:
        path = f"{a.results}/preds/{f}.npy"
        if not os.path.exists(path):
            continue
        p = np.clip(np.load(path).astype(np.float64), 0, None)
        preds[key] = p
        m = ev(p)
        board.append({"key": key, "label": label, **{k: round(v, 3) for k, v in m.items()}})

    dollars = (d.Y[:, o - 28:o] * d.price[:, o - 28:o]).sum(1)
    series = []
    for s in range(3):
        idx = np.where(d.store_idx == s)[0]
        top = idx[np.argsort(-dollars[idx])[:a.per_store]]
        for i in top:
            series.append({
                "id": str(d.ids[i]), "item": str(d.item_codes[d.item_idx[i]]),
                "store": str(d.store_codes[s]), "dept": str(d.dept_codes[d.dept_idx[i]]),
                "hist": np.round(d.Y[i, o - 56:o], 1).tolist(),
                "actual": np.round(d.Y[i, o:o + HORIZON], 1).tolist(),
                "f": {k: np.round(v[i], 2).tolist() for k, v in preds.items()},
            })
    totals = []
    for s in range(3):
        m = d.store_idx == s
        totals.append({
            "id": f"All FOODS, {d.store_codes[s]}", "item": "All FOODS items", "store": str(d.store_codes[s]),
            "dept": "FOODS", "hist": np.round(d.Y[m, o - 56:o].sum(0), 0).tolist(),
            "actual": np.round(d.Y[m, o:o + HORIZON].sum(0), 0).tolist(),
            "f": {k: np.round(v[m].sum(0), 0).tolist() for k, v in preds.items()},
        })
    imp = {}
    tft_run = f"{a.results}/runs/tft_s0.json"
    if os.path.exists(tft_run):
        imp = json.load(open(tft_run)).get("variable_importance", {})
    payload = {
        "dates": [str(x) for x in d.dates[o - 56:o + HORIZON]],
        "models": [{"key": k, "label": l} for k, l, f in MODELS if k in preds],
        "board": board, "series": totals + series, "importance": imp,
    }
    tpl = open(os.path.join(os.path.dirname(__file__), "demo_template.html")).read()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fh:
        fh.write(tpl.replace("/*__DATA__*/null", json.dumps(payload, separators=(",", ":"))))
    print("wrote", a.out, f"{os.path.getsize(a.out)/1e6:.1f} MB", len(payload["series"]), "series")


if __name__ == "__main__":
    main()
