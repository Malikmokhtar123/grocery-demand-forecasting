"""Run the non-neural baselines and score them on the test window."""
import argparse
import json
import os
import time

import numpy as np

from data import M5Data, TRAIN_END, VAL_END
from metrics import Evaluator
from baselines import seasonal_naive, moving_average
import lgbm_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/m5_foods_tx.npz")
    ap.add_argument("--out", default="results")
    ap.add_argument("--lgbm_history_days", type=int, default=730)
    ap.add_argument("--skip_lgbm", action="store_true")
    ap.add_argument("--recursive", action="store_true", help="also run the recursive LightGBM")
    a = ap.parse_args()
    os.makedirs(f"{a.out}/preds", exist_ok=True)
    d = M5Data(a.data)
    ev = Evaluator(d, origin=VAL_END)            # test window d_1914..d_1941
    res = {}

    for name, fn in [("seasonal_naive", seasonal_naive), ("moving_avg_28", moving_average)]:
        t0 = time.time()
        p = fn(d.Y, VAL_END)
        res[name] = {"test": ev(p), "predict_seconds": time.time() - t0}
        np.save(f"{a.out}/preds/{name}.npy", p.astype(np.float32))
        print(name, res[name]["test"])

    if a.recursive:
        p, model, info = lgbm_model.fit_predict_recursive(
            d, TRAIN_END - a.lgbm_history_days, TRAIN_END, VAL_END, origin=VAL_END)
        res["lightgbm_recursive"] = {"test": ev(p), **info}
        np.save(f"{a.out}/preds/lightgbm_recursive.npy", p.astype(np.float32))
        model.save_model(f"{a.out}/lightgbm_recursive_model.txt")
        print("lightgbm_recursive", res["lightgbm_recursive"]["test"])

    if not a.skip_lgbm:
        p, model, info = lgbm_model.fit_predict(
            d, TRAIN_END - a.lgbm_history_days, TRAIN_END, VAL_END, origin=VAL_END)
        res["lightgbm"] = {"test": ev(p), **{k: v for k, v in info.items()}}
        np.save(f"{a.out}/preds/lightgbm.npy", p.astype(np.float32))
        model.save_model(f"{a.out}/lightgbm_model.txt")
        print("lightgbm", res["lightgbm"]["test"])

    path = f"{a.out}/metrics_baselines.json"
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(res)
    json.dump(old, open(path, "w"), indent=2)


if __name__ == "__main__":
    main()
