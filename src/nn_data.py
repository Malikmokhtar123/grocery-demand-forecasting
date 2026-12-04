"""Window sampling for the neural models.

A sample is one series i and one forecast origin o (0-based index of the first
forecast day). The encoder sees days [o-L, o), the decoder the 28 days
[o, o+28). Targets are divided by the series' training-period mean so slow and
fast sellers share one model; predictions are multiplied back.
"""
import numpy as np
import torch

from data import HORIZON

N_WDAY, N_MONTH, N_EVENT = 7, 12, 5


class WindowMaker:
    def __init__(self, d, L=112, drop_price=False, drop_calendar=False):
        self.d, self.L, self.H = d, L, HORIZON
        self.drop_price, self.drop_calendar = drop_price, drop_calendar
        T = d.T
        idx = np.arange(T)[None, :]
        self.on_sale = (idx >= d.first_sale[:, None]).astype(np.float32)
        self.y_scaled = (d.Y / d.scale[:, None]).astype(np.float32)
        self.log_scale = np.log(d.scale).astype(np.float32)

    def batch(self, series, origins):
        """Return a dict of tensors for the given (series, origin) pairs."""
        d, L, H = self.d, self.L, self.H
        t = origins[:, None] + np.arange(-L, H)[None, :]          # (B, L+H)
        s = series[:, None]
        y = self.y_scaled[s, t]                                     # (B, L+H)
        cont = np.stack([
            np.broadcast_to(d.snap[t], t.shape),
            d.price_rel[s, t], d.price_chg[s, t], self.on_sale[s, t],
        ], -1).astype(np.float32)                                   # (B, L+H, 4)
        cat = np.stack([d.wday[t], d.month[t], d.event_type[t]], -1).astype(np.int64)  # (B, L+H, 3)
        if self.drop_price:
            cont[..., 1:3] = 0.0
        if self.drop_calendar:
            cont[..., 0] = 0.0
            cat[:] = 0
        static_cat = np.stack([d.item_idx[series], d.dept_idx[series], d.store_idx[series]], -1)
        static_real = self.log_scale[series][:, None]
        return {
            "y_past": torch.from_numpy(np.ascontiguousarray(y[:, :L])),
            "y_future": torch.from_numpy(np.ascontiguousarray(y[:, L:])),
            "cont": torch.from_numpy(np.ascontiguousarray(cont)),
            "cat": torch.from_numpy(np.ascontiguousarray(cat)),
            "static_cat": torch.from_numpy(static_cat.astype(np.int64)),
            "static_real": torch.from_numpy(static_real),
            "scale": torch.from_numpy(d.scale[series]),
        }

    def train_pairs(self, end, n, rng, min_origin=0):
        """Sample n (series, origin) pairs with the whole window inside [.., end)
        and the encoder starting on or after the item's first sale."""
        d = self.d
        lo = np.maximum(d.first_sale + self.L, min_origin)
        hi = end - self.H                                            # inclusive
        ok = np.where(lo <= hi)[0]
        span = (hi - lo[ok] + 1).astype(np.float64)
        series = rng.choice(ok, size=n, p=span / span.sum())
        origins = lo[series] + (rng.random(n) * (hi - lo[series] + 1)).astype(np.int64)
        return series, origins
