"""Collect every result into results/summary.json and results/tables.md."""
import glob
import json
import os
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = f"{ROOT}/results"

LABELS = {"seasonal_naive": "Seasonal naive", "moving_avg_28": "Moving average (28d)",
          "lightgbm": "LightGBM (direct, lag ≥ 28)", "lightgbm_recursive": "LightGBM (recursive)",
          "mlp": "MLP", "lstm": "LSTM encoder-decoder", "tft": "Temporal Fusion Transformer"}


def mins(s):
    return f"{s/60:.1f} min" if s >= 60 else (f"{s:.0f} s" if s >= 1 else "< 1 s")


def main():
    base = json.load(open(f"{RES}/metrics_baselines.json"))
    runs = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(f"{RES}/runs/*.json")}
    main_rows = []
    for k in ["seasonal_naive", "moving_avg_28", "lightgbm", "lightgbm_recursive"]:
        if k in base:
            t = base[k]["test"]
            main_rows.append({"key": k, "label": LABELS[k], "deep": False, "WRMSSE": t["WRMSSE_L12"],
                              "MAE": t["MAE"], "RMSE": t["RMSE"], "MAPE": t["MAPE_store_dept_%"],
                              "WAPE": t["WAPE_%"], "MAPE_store": t["MAPE_store_%"],
                              "train": mins(base[k].get("fit_seconds", 0)) if "fit_seconds" in base[k] else "none",
                              "params": None, "seeds": 1})
    # neural models: mean over seeds of the main config
    seeds = defaultdict(list)
    for tag, r in runs.items():
        for m in ["mlp", "lstm", "tft"]:
            if tag.startswith(f"{m}_s"):
                seeds[m].append(r)
    for m in ["mlp", "lstm", "tft"]:
        rs = seeds.get(m, [])
        if not rs:
            continue
        g = lambda k: [r["test"][k] for r in rs]
        row = {"key": m, "label": LABELS[m], "deep": True, "seeds": len(rs),
               "WRMSSE": float(np.mean(g("WRMSSE_L12"))), "WRMSSE_std": float(np.std(g("WRMSSE_L12"))),
               "MAE": float(np.mean(g("MAE"))), "MAE_std": float(np.std(g("MAE"))),
               "RMSE": float(np.mean(g("RMSE"))), "RMSE_std": float(np.std(g("RMSE"))),
               "MAPE": float(np.mean(g("MAPE_store_dept_%"))), "WAPE": float(np.mean(g("WAPE_%"))),
               "MAPE_store": float(np.mean(g("MAPE_store_%"))),
               "train": mins(np.mean([r["train_seconds"] for r in rs])),
               "train_seconds": float(np.mean([r["train_seconds"] for r in rs])),
               "predict_seconds": float(np.mean([r["predict_seconds"] for r in rs])),
               "params": rs[0]["params"], "epochs": [r["epochs_run"] for r in rs],
               "segments": rs[0]["test_by_segment"]}
        main_rows.append(row)

    abl = []
    for tag, r in sorted(runs.items()):
        if tag.endswith("_s0") and tag.count("_") >= 2:
            abl.append({"tag": tag, "WRMSSE": r["test"]["WRMSSE_L12"], "MAE": r["test"]["MAE"],
                        "RMSE": r["test"]["RMSE"], "MAPE": r["test"]["MAPE_store_dept_%"],
                        "val_WRMSSE": r["best_val_WRMSSE"], "train_seconds": r["train_seconds"]})
    out = {"dataset": json.load(open(f"{ROOT}/data/processed/m5_foods_tx_summary.json")),
           "main": main_rows, "ablations": abl,
           "segments": {k: v["test_by_segment"] for k, v in runs.items() if k.endswith("_s0")},
           "tft_importance": runs.get("tft_s0", {}).get("variable_importance", {}),
           "lightgbm_importance": base.get("lightgbm_recursive", {}).get("gain_importance", {})}
    nar = f"{ROOT}/presentation/narrative.json"
    if os.path.exists(nar):
        out.update(json.load(open(nar)))
    json.dump(out, open(f"{RES}/summary.json", "w"), indent=2)

    lines = ["| Model | Seeds | WRMSSE | MAE | RMSE | WAPE % | MAPE store×dept % | MAPE store % | Train |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in main_rows:
        sd = lambda k: f" ± {r[k+'_std']:.3f}" if r.get(k + "_std") is not None and r["seeds"] > 1 else ""
        lines.append(f"| {r['label']} | {r['seeds']} | {r['WRMSSE']:.3f}{sd('WRMSSE')} | {r['MAE']:.3f}{sd('MAE')} | "
                     f"{r['RMSE']:.3f}{sd('RMSE')} | {r['WAPE']:.1f} | {r['MAPE']:.1f} | {r['MAPE_store']:.1f} | {r['train']} |")
    lines += ["", "| Run | WRMSSE | MAE | RMSE | MAPE % | best val WRMSSE | train |", "|---|---|---|---|---|---|---|"]
    for a in abl:
        lines.append(f"| {a['tag']} | {a['WRMSSE']:.3f} | {a['MAE']:.3f} | {a['RMSE']:.3f} | {a['MAPE']:.1f} | "
                     f"{a['val_WRMSSE']:.3f} | {mins(a['train_seconds'])} |")
    open(f"{RES}/tables.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
