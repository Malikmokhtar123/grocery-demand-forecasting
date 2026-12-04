"""Charts used on the slides and in the report (PNG, matching the slide style)."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/src")
from data import M5Data, TRAIN_END, VAL_END, HORIZON  # noqa: E402

for f in font_manager.findSystemFonts():
    if "Inter" in os.path.basename(f):
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Inter", "font.size": 15, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#c9ccd1", "axes.labelcolor": "#4b5563",
                     "xtick.color": "#6b7280", "ytick.color": "#6b7280", "figure.facecolor": "#ffffff",
                     "axes.facecolor": "#ffffff"})
OUT = f"{ROOT}/presentation/charts"
os.makedirs(OUT, exist_ok=True)
C = {"actual": "#1d2330", "tft": "#d1495b", "lstm": "#2e86ab", "mlp": "#7b5ea7", "lgbm": "#3b8b5a",
     "ma28": "#e09f3e", "snaive": "#9aa0a6"}

d = M5Data(f"{ROOT}/data/processed/m5_foods_tx.npz")
dates = np.array(d.dates, dtype="datetime64[D]")


def sales_history():
    tot = d.Y.sum(0)
    wk = np.convolve(tot, np.ones(7) / 7, mode="same")
    fig, ax = plt.subplots(figsize=(16.8, 3.5), dpi=100)
    ax.plot(dates, tot, color="#c3c7cd", lw=0.8)
    ax.plot(dates[3:-3], wk[3:-3], color="#1d2330", lw=2)
    ax.axvspan(dates[TRAIN_END], dates[VAL_END - 1], color="#e09f3e", alpha=.25, lw=0)
    ax.axvspan(dates[VAL_END], dates[-1], color="#d1495b", alpha=.25, lw=0)
    ax.set_ylabel("units sold per day")
    ax.set_title("Total daily FOODS sales, 3 Texas stores (gray: daily, black: 7-day average)",
                 loc="left", fontsize=16, color="#4b5563")
    ax.set_ylim(0, tot.max() * 1.05)
    ax.margins(x=0.005)
    fig.tight_layout()
    fig.savefig(f"{OUT}/sales_history.png")
    plt.close(fig)


def test_window(models):
    """Store-level totals: actual vs each model over the test window."""
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.0), dpi=100, sharey=False)
    o = VAL_END
    x = dates[o - 28:o + HORIZON]
    for s, ax in enumerate(axes):
        m = d.store_idx == s
        ax.plot(x[:28], d.Y[m, o - 28:o].sum(0), color="#b5b9c0", lw=2)
        ax.plot(x[27:], d.Y[m, o - 1:o + HORIZON].sum(0), color=C["actual"], lw=2.6, label="actual")
        for key, label, path in models:
            p = np.load(path)
            ax.plot(x[28:], p[m].sum(0), color=C[key], lw=2, label=label)
        ax.axvline(x[28], color="#c9ccd1", ls="--", lw=1)
        ax.set_title(str(d.store_codes[s]), loc="left", fontsize=17, fontweight="bold", color="#1d2330")
        ax.tick_params(axis="x", labelrotation=0, labelsize=12)
        ax.xaxis.set_major_locator(matplotlib.dates.WeekdayLocator(interval=2))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %d"))
    axes[0].set_ylabel("units per day (store total)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=15, loc="upper center", ncol=len(l), bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(f"{OUT}/test_window_stores.png")
    plt.close(fig)


if __name__ == "__main__":
    sales_history()
    mods = [("ma28", "moving avg", f"{ROOT}/results/preds/moving_avg_28.npy"),
            ("lgbm", "LightGBM", f"{ROOT}/results/preds/lightgbm_recursive.npy"),
            ("lstm", "LSTM", f"{ROOT}/results/preds/lstm_s0.npy")]
    if os.path.exists(f"{ROOT}/results/preds/tft_s0.npy"):
        mods.append(("tft", "TFT", f"{ROOT}/results/preds/tft_s0.npy"))
    test_window(mods)
    print("charts in", OUT)
