"""Inference CLI: forecast the next 28 days for one item at one store.

Example:
    python src/predict.py --checkpoint checkpoints/tft_s0.pt --item FOODS_3_090 --store TX_2
    python src/predict.py --checkpoint checkpoints/lstm_s0.pt --item FOODS_3_586 --store TX_1 --origin 1914

--origin is the M5 day number of the first forecast day (default d_1914, the test window).
If actual sales exist for those days, they are printed next to the forecast.
"""
import argparse
import os

import numpy as np
import torch

from data import M5Data, HORIZON
from models import MODELS, to_mean
from nn_data import WindowMaker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--item", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--origin", type=int, default=1914, help="M5 day number of the first forecast day")
    ap.add_argument("--data", default="data/processed/m5_foods_tx.npz")
    ap.add_argument("--plot", default=None, help="optional path for a PNG plot")
    a = ap.parse_args()

    d = M5Data(a.data)
    sid = f"{a.item}_{a.store}"
    hits = np.where(d.ids == sid)[0]
    if len(hits) == 0:
        raise SystemExit(f"unknown series {sid}")
    i = int(hits[0])
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = MODELS[cfg["model"]](n_items=len(d.item_codes), L=cfg["L"], **cfg.get("model_args", {}),
                                 drop_ids=cfg.get("drop_ids", False))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    wm = WindowMaker(d, L=cfg["L"], drop_price=cfg.get("drop_price", False),
                     drop_calendar=cfg.get("drop_calendar", False))
    o = a.origin - 1                                   # 0-based
    with torch.no_grad():
        b = wm.batch(np.array([i]), np.array([o]))
        f = (to_mean(cfg["loss"], model(b)) * b["scale"][:, None]).numpy()[0]

    actual = d.Y[i, o:o + HORIZON] if o + HORIZON <= d.T else None
    print(f"{cfg['model'].upper()} forecast for {sid} (dept {d.dept_codes[d.dept_idx[i]]}), "
          f"history mean {d.scale[i]:.2f} units/day")
    print(f"{'date':<12}{'forecast':>10}{'actual':>8}")
    for h in range(HORIZON):
        act = f"{actual[h]:>8.0f}" if actual is not None else ""
        print(f"{d.dates[o + h]:<12}{f[h]:>10.2f}{act}")
    if actual is not None:
        print(f"28-day total: forecast {f.sum():.0f}, actual {actual.sum():.0f}, "
              f"MAE {np.abs(f - actual).mean():.2f}")
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        hist = d.Y[i, o - 56:o]
        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.plot(range(-56, 0), hist, color="#888", label="history")
        if actual is not None:
            ax.plot(range(HORIZON), actual, color="#222", label="actual")
        ax.plot(range(HORIZON), f, color="#d1495b", lw=2, label=cfg["model"].upper())
        ax.axvline(0, color="#bbb", ls="--")
        ax.set_title(sid)
        ax.legend()
        fig.tight_layout()
        os.makedirs(os.path.dirname(a.plot) or ".", exist_ok=True)
        fig.savefig(a.plot, dpi=120)
        print("saved", a.plot)


if __name__ == "__main__":
    main()
