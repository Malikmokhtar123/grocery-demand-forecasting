"""Print the report's result tables (markdown) straight from the result files."""
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = f"{ROOT}/results"
base = json.load(open(f"{R}/metrics_baselines.json"))
runs = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(f"{R}/runs/*.json")}


def seeds(m):
    return [runs[k] for k in sorted(runs) if k.startswith(f"{m}_s") and k[len(m) + 2:].isdigit()]


def ms(vals, d=3):
    vals = np.array(vals, dtype=float)
    return f"{vals.mean():.{d}f} ± {vals.std():.{d}f}" if len(vals) > 1 else f"{vals.mean():.{d}f}"


def main_table():
    rows = []
    for k, label in [("seasonal_naive", "Seasonal naive"), ("moving_avg_28", "Moving average (28 days)"),
                     ("lightgbm", "LightGBM, direct"), ("lightgbm_recursive", "LightGBM, recursive")]:
        t = base[k]["test"]
        rows.append((label, "1", f"{t['WRMSSE_L12']:.3f}", f"{t['MAE']:.3f}", f"{t['RMSE']:.3f}",
                     f"{t['WAPE_%']:.1f}", f"{t['MAPE_store_dept_%']:.1f}", f"{t['MAPE_store_%']:.1f}", t["WRMSSE_L12"]))
    for m, label in [("mlp", "MLP"), ("lstm", "LSTM encoder-decoder"), ("tft", "Temporal Fusion Transformer")]:
        rs = seeds(m)
        g = lambda key: [r["test"][key] for r in rs]
        rows.append((label, str(len(rs)), ms(g("WRMSSE_L12")), ms(g("MAE")), ms(g("RMSE")), ms(g("WAPE_%"), 1),
                     ms(g("MAPE_store_dept_%"), 1), ms(g("MAPE_store_%"), 1), float(np.mean(g("WRMSSE_L12")))))
    best = min(r[-1] for r in rows)
    out = ["| Model | Runs | WRMSSE | MAE | RMSE | WAPE (%) | MAPE, store x dept (%) | MAPE, store (%) |",
           "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        cells = list(r[:-1])
        if r[-1] == best:
            cells = [f"**{c}**" for c in cells]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def ablation(tags, labels):
    out = ["| Variant | WRMSSE | MAE | RMSE | MAPE, store x dept (%) | Best val. WRMSSE | Epochs |",
           "| --- | --- | --- | --- | --- | --- | --- |"]
    for t, l in zip(tags, labels):
        if t not in runs:
            out.append(f"| {l} | (not run) | | | | | |")
            continue
        r = runs[t]
        x = r["test"]
        out.append(f"| {l} | {x['WRMSSE_L12']:.3f} | {x['MAE']:.3f} | {x['RMSE']:.3f} | {x['MAPE_store_dept_%']:.1f} | "
                   f"{r['best_val_WRMSSE']:.3f} | {r['epochs_run']} |")
    return "\n".join(out)


def efficiency():
    out = ["| Model | Parameters | Train time (min) | Epochs | Predict all 4,311 series (s) |",
           "| --- | --- | --- | --- | --- |"]
    for k, label in [("lightgbm", "LightGBM, direct"), ("lightgbm_recursive", "LightGBM, recursive")]:
        b = base[k]
        out.append(f"| {label} | {b['best_iter']} trees | {b['fit_seconds']/60:.1f} | | {b['predict_seconds']:.1f} |")
    for m, label in [("mlp", "MLP"), ("lstm", "LSTM"), ("tft", "TFT")]:
        rs = seeds(m)
        out.append(f"| {label} | {rs[0]['params']:,} | {ms([r['train_seconds']/60 for r in rs], 1)} | "
                   f"{ms([r['epochs_run'] for r in rs], 1)} | {ms([r['predict_seconds'] for r in rs], 1)} |")
    return "\n".join(out)


def segments():
    import sys
    sys.path.insert(0, f"{ROOT}/src")
    from data import M5Data, VAL_END
    from metrics import Evaluator, intermittent_mask
    d = M5Data(f"{ROOT}/data/processed/m5_foods_tx.npz")
    ev = Evaluator(d, origin=VAL_END)
    im = intermittent_mask(d, VAL_END)
    y = d.Y[:, VAL_END:VAL_END + 28]
    out = ["| Model | MAE, steady (1,534) | MAE, intermittent (2,777) | Forecast total vs. actual |",
           "| --- | --- | --- | --- |"]
    for k, label in [("seasonal_naive", "Seasonal naive"), ("moving_avg_28", "Moving average"),
                     ("lightgbm", "LightGBM, direct"), ("lightgbm_recursive", "LightGBM, recursive"),
                     ("mlp_s0", "MLP (seed 0)"), ("lstm_s0", "LSTM (seed 0)"), ("tft_s0", "TFT (seed 0)")]:
        p = np.clip(np.load(f"{R}/preds/{k}.npy").astype(np.float64), 0, None)
        s = ev.by_segment(p, im)
        bias = (p.sum() / y.sum() - 1) * 100
        out.append(f"| {label} | {s['regular']['MAE']:.3f} | {s['intermittent']['MAE']:.3f} | {bias:+.1f}% |")
    return "\n".join(out)


if __name__ == "__main__":
    print("MAIN\n" + main_table())
    print("\nLOSS\n" + ablation(["lstm_s0", "lstm_poisson_s0", "lstm_mse_s0"], ["Tweedie (p = 1.5), default", "Poisson", "Squared error"]))
    print("\nINPUTS\n" + ablation(["tft_s0", "tft_noprice_s0", "tft_nocal_s0", "tft_noids_s0"],
                                  ["All inputs", "No price features", "No calendar or SNAP", "No item, dept or store IDs"]))
    print("\nHISTORY\n" + ablation(["lstm_L28_s0", "lstm_L56_s0", "lstm_s0"], ["28 days", "56 days", "112 days (default)"]))
    print("\nEFFICIENCY\n" + efficiency())
    try:
        print("\nSEGMENTS\n" + segments())
    except FileNotFoundError as e:
        # needs data/processed/*.npz and results/preds/*.npy, which are not committed
        print(f"\nSEGMENTS skipped: {e.filename} not found (run bash run_all.sh first)")
