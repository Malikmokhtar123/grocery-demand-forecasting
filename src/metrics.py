"""Evaluation metrics on the 28-day test window.

Item-level MAE and RMSE (units/day), WAPE, MAPE on aggregated store x
department daily totals (item-level MAPE is undefined because most item-days
are zero), and a bottom-level WRMSSE (the official M5 Level-12 formula,
restricted to the series in scope).
"""
import numpy as np
import pandas as pd

from data import VAL_END, TEST_END, HORIZON


def rmsse_denominator(Y, first_sale, end):
    """Mean squared one-step naive error on each series' own history."""
    N = Y.shape[0]
    den = np.zeros(N, dtype=np.float64)
    for i in range(N):
        h = Y[i, first_sale[i]:end].astype(np.float64)
        d = np.diff(h)
        den[i] = np.mean(d ** 2) if len(d) > 0 else 1.0
    return np.maximum(den, 1e-6)


def dollar_weights(Y, price, start, end):
    dollars = (Y[:, start:end] * price[:, start:end]).sum(1).astype(np.float64)
    return dollars / dollars.sum()


class Evaluator:
    def __init__(self, data, origin=VAL_END):
        """origin: 0-based index of the first forecast day (VAL_END -> d_1914)."""
        self.d = data
        self.origin = origin
        self.y = data.Y[:, origin:origin + HORIZON].astype(np.float64)
        self.den = rmsse_denominator(data.Y, data.first_sale, origin)
        self.w = dollar_weights(data.Y, data.price, origin - HORIZON, origin)
        # store x dept groups for aggregate MAPE
        self.groups = pd.Series(data.store_idx * 10 + data.dept_idx)

    def __call__(self, pred):
        p = np.clip(pred.astype(np.float64), 0, None)
        e = p - self.y
        mae = np.abs(e).mean()
        rmse = np.sqrt((e ** 2).mean())
        wape = np.abs(e).sum() / self.y.sum()
        rmsse = np.sqrt((e ** 2).mean(1) / self.den)
        wrmsse = float((self.w * rmsse).sum())
        # aggregate MAPE: store x dept daily totals (9 series x 28 days, no zeros)
        ya = pd.DataFrame(self.y).groupby(self.groups.values).sum().to_numpy()
        pa = pd.DataFrame(p).groupby(self.groups.values).sum().to_numpy()
        mape_sd = float(np.mean(np.abs(pa - ya) / ya) * 100)
        # store-level totals (3 series)
        st = pd.Series(self.d.store_idx)
        ys = pd.DataFrame(self.y).groupby(st.values).sum().to_numpy()
        ps = pd.DataFrame(p).groupby(st.values).sum().to_numpy()
        mape_store = float(np.mean(np.abs(ps - ys) / ys) * 100)
        return {
            "MAE": float(mae), "RMSE": float(rmse), "WAPE_%": float(wape * 100),
            "MAPE_store_dept_%": mape_sd, "MAPE_store_%": mape_store, "WRMSSE_L12": wrmsse,
        }

    def by_segment(self, pred, intermittent_mask):
        """Errors for intermittent vs regular series."""
        out = {}
        p = np.clip(pred.astype(np.float64), 0, None)
        for name, m in [("intermittent", intermittent_mask), ("regular", ~intermittent_mask)]:
            e = p[m] - self.y[m]
            out[name] = {"series": int(m.sum()), "MAE": float(np.abs(e).mean()),
                         "RMSE": float(np.sqrt((e ** 2).mean())),
                         "WAPE_%": float(np.abs(e).sum() / max(self.y[m].sum(), 1e-9) * 100)}
        return out


def intermittent_mask(data, end, window=365, thresh=0.5):
    """A series is 'intermittent' if over half its last-year days were zero."""
    return (data.Y[:, end - window:end] == 0).mean(1) > thresh
