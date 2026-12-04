"""Neural forecasters: MLP, LSTM encoder-decoder, Temporal Fusion Transformer.

All three map (past sales, known covariates, static IDs) to 28 outputs in
scaled units. With count losses (Tweedie/Poisson) the output is log(mean).
The TFT is our own compact PyTorch implementation of Lim et al. (2021):
gated residual networks, variable selection networks, static covariate
encoders, an LSTM encoder-decoder, static enrichment and interpretable
multi-head attention.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from nn_data import N_WDAY, N_MONTH, N_EVENT

N_CONT = 4  # snap, price_rel, price_chg, on_sale


class StaticEmb(nn.Module):
    def __init__(self, n_items, n_depts=3, n_stores=3, d_item=16, d_small=3, drop_ids=False):
        super().__init__()
        self.item = nn.Embedding(n_items, d_item)
        self.dept = nn.Embedding(n_depts, d_small)
        self.store = nn.Embedding(n_stores, d_small)
        self.drop_ids = drop_ids
        self.dim = d_item + 2 * d_small + 1

    def forward(self, static_cat, static_real):
        e = torch.cat([self.item(static_cat[:, 0]), self.dept(static_cat[:, 1]),
                       self.store(static_cat[:, 2])], -1)
        if self.drop_ids:
            e = torch.zeros_like(e)
        return torch.cat([e, static_real], -1)


class CalEmb(nn.Module):
    def __init__(self, d=4):
        super().__init__()
        self.wday = nn.Embedding(N_WDAY, d)
        self.month = nn.Embedding(N_MONTH, d)
        self.event = nn.Embedding(N_EVENT, d)
        self.dim = 3 * d

    def forward(self, cat):
        return torch.cat([self.wday(cat[..., 0]), self.month(cat[..., 1]), self.event(cat[..., 2])], -1)


# ---------------------------------------------------------------- MLP
class MLP(nn.Module):
    def __init__(self, n_items, L=112, H=28, hidden=256, dropout=0.1, **kw):
        super().__init__()
        self.L, self.H = L, H
        self.static = StaticEmb(n_items, drop_ids=kw.get("drop_ids", False))
        self.cal = CalEmb(2)
        d_in = L + H * (N_CONT + self.cal.dim) + self.static.dim
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, H))

    def forward(self, b):
        L = self.L
        fut = torch.cat([b["cont"][:, L:], self.cal(b["cat"][:, L:])], -1).flatten(1)
        x = torch.cat([b["y_past"], fut, self.static(b["static_cat"], b["static_real"])], -1)
        return self.net(x)


# ---------------------------------------------------------------- LSTM encoder-decoder
class LSTMSeq2Seq(nn.Module):
    def __init__(self, n_items, L=112, H=28, hidden=64, layers=2, dropout=0.1, **kw):
        super().__init__()
        self.L, self.H = L, H
        self.static = StaticEmb(n_items, drop_ids=kw.get("drop_ids", False))
        self.cal = CalEmb(4)
        d_known = N_CONT + self.cal.dim + self.static.dim
        self.enc = nn.LSTM(1 + d_known, hidden, layers, batch_first=True, dropout=dropout)
        self.dec = nn.LSTM(d_known, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, b):
        L = self.L
        st = self.static(b["static_cat"], b["static_real"])
        known = torch.cat([b["cont"], self.cal(b["cat"])], -1)
        known = torch.cat([known, st[:, None, :].expand(-1, known.shape[1], -1)], -1)
        enc_in = torch.cat([b["y_past"][..., None], known[:, :L]], -1)
        _, state = self.enc(enc_in)
        out, _ = self.dec(known[:, L:], state)
        return self.head(out).squeeze(-1)


# ---------------------------------------------------------------- TFT
class GLU(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.fc = nn.Linear(d_in, 2 * d_out)

    def forward(self, x):
        a, b = self.fc(x).chunk(2, -1)
        return a * torch.sigmoid(b)


class GRN(nn.Module):
    """Gated residual network (Lim et al., eq. 2-4)."""

    def __init__(self, d_in, d_hidden, d_out=None, d_ctx=None, dropout=0.1):
        super().__init__()
        d_out = d_out or d_in
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.ctx = nn.Linear(d_ctx, d_hidden, bias=False) if d_ctx else None
        self.fc2 = nn.Linear(d_hidden, d_hidden)
        self.drop = nn.Dropout(dropout)
        self.glu = GLU(d_hidden, d_out)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x, c=None):
        h = self.fc1(x)
        if self.ctx is not None and c is not None:
            h = h + self.ctx(c)
        h = self.fc2(F.elu(h))
        return self.norm(self.skip(x) + self.glu(self.drop(h)))


class VSN(nn.Module):
    """Variable selection network: soft weights over input variables."""

    def __init__(self, n_vars, d, d_ctx=None, dropout=0.1):
        super().__init__()
        self.weights = GRN(n_vars * d, d, n_vars, d_ctx, dropout)
        self.var_grns = nn.ModuleList([GRN(d, d, d, None, dropout) for _ in range(n_vars)])

    def forward(self, xs, c=None):
        # xs: (..., n_vars, d)
        w = torch.softmax(self.weights(xs.flatten(-2), c), -1)            # (..., n_vars)
        h = torch.stack([g(xs[..., i, :]) for i, g in enumerate(self.var_grns)], -2)
        return (w.unsqueeze(-1) * h).sum(-2), w


class InterpretableMHA(nn.Module):
    """Multi-head attention with a value projection shared across heads."""

    def __init__(self, d, n_heads, dropout=0.1):
        super().__init__()
        self.h, self.dk = n_heads, d // n_heads
        self.q = nn.ModuleList([nn.Linear(d, self.dk) for _ in range(n_heads)])
        self.k = nn.ModuleList([nn.Linear(d, self.dk) for _ in range(n_heads)])
        self.v = nn.Linear(d, self.dk)
        self.out = nn.Linear(self.dk, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, k, mask):
        v = self.v(k)
        heads, attns = [], []
        for i in range(self.h):
            s = self.q[i](q) @ self.k[i](k).transpose(1, 2) / self.dk ** 0.5
            a = torch.softmax(s.masked_fill(mask, -1e9), -1)
            attns.append(a)
            heads.append(self.drop(a) @ v)
        return self.out(torch.stack(heads).mean(0)), torch.stack(attns).mean(0)


class TFT(nn.Module):
    PAST_VARS = ["sales", "snap", "price_rel", "price_chg", "on_sale", "weekday", "month", "event"]
    FUT_VARS = ["snap", "price_rel", "price_chg", "on_sale", "weekday", "month", "event"]
    STATIC_VARS = ["item", "dept", "store", "volume"]

    def __init__(self, n_items, L=112, H=28, d=32, heads=4, dropout=0.1, **kw):
        super().__init__()
        self.L, self.H, self.d = L, H, d
        self.drop_ids = kw.get("drop_ids", False)
        # static inputs -> d each
        self.s_item, self.s_dept, self.s_store = nn.Embedding(n_items, d), nn.Embedding(3, d), nn.Embedding(3, d)
        self.s_vol = nn.Linear(1, d)
        self.static_vsn = VSN(4, d, None, dropout)
        self.ctx_sel, self.ctx_enr, self.ctx_h, self.ctx_c = [GRN(d, d, d, None, dropout) for _ in range(4)]
        # time-varying inputs -> d each
        self.p_sales = nn.Linear(1, d)
        self.p_cont = nn.ModuleList([nn.Linear(1, d) for _ in range(4)])
        self.e_wday, self.e_month, self.e_event = nn.Embedding(N_WDAY, d), nn.Embedding(N_MONTH, d), nn.Embedding(N_EVENT, d)
        self.past_vsn = VSN(8, d, d, dropout)
        self.fut_vsn = VSN(7, d, d, dropout)
        self.enc = nn.LSTM(d, d, batch_first=True)
        self.dec = nn.LSTM(d, d, batch_first=True)
        self.lstm_glu, self.lstm_norm = GLU(d, d), nn.LayerNorm(d)
        self.enrich = GRN(d, d, d, d, dropout)
        self.attn = InterpretableMHA(d, heads, dropout)
        self.attn_glu, self.attn_norm = GLU(d, d), nn.LayerNorm(d)
        self.ff = GRN(d, d, d, None, dropout)
        self.out_glu, self.out_norm = GLU(d, d), nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)
        self.last_weights = {}

    def _known(self, cont, cat):
        parts = [self.p_cont[i](cont[..., i:i + 1]) for i in range(4)]
        parts += [self.e_wday(cat[..., 0]), self.e_month(cat[..., 1]), self.e_event(cat[..., 2])]
        return torch.stack(parts, -2)                                     # (B, T, 7, d)

    def forward(self, b):
        L, H = self.L, self.H
        sc = b["static_cat"]
        s_in = torch.stack([self.s_item(sc[:, 0]), self.s_dept(sc[:, 1]), self.s_store(sc[:, 2]),
                            self.s_vol(b["static_real"])], -2)
        if self.drop_ids:
            s_in = torch.cat([torch.zeros_like(s_in[:, :3]), s_in[:, 3:]], 1)
        s, s_w = self.static_vsn(s_in)
        c_sel, c_enr, c_h, c_c = self.ctx_sel(s), self.ctx_enr(s), self.ctx_h(s), self.ctx_c(s)

        known = self._known(b["cont"], b["cat"])
        past_in = torch.cat([self.p_sales(b["y_past"][..., None]).unsqueeze(-2), known[:, :L]], -2)
        x_past, w_past = self.past_vsn(past_in, c_sel[:, None, :].expand(-1, L, -1))
        x_fut, w_fut = self.fut_vsn(known[:, L:], c_sel[:, None, :].expand(-1, H, -1))

        h0 = (c_h[None], c_c[None])
        e_out, state = self.enc(x_past, h0)
        d_out, _ = self.dec(x_fut, state)
        x = torch.cat([x_past, x_fut], 1)
        lstm = self.lstm_norm(x + self.lstm_glu(torch.cat([e_out, d_out], 1)))

        enr = self.enrich(lstm, c_enr[:, None, :].expand(-1, L + H, -1))
        q = enr[:, L:]                                                     # queries: future steps only
        T = L + H
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)[L:]     # causal
        a, attn = self.attn(q, enr, mask)
        a = self.attn_norm(q + self.attn_glu(a))
        f = self.ff(a)
        f = self.out_norm(lstm[:, L:] + self.out_glu(f))
        self.last_weights = {"static": s_w.detach(), "past": w_past.detach().mean(1),
                             "future": w_fut.detach().mean(1), "attention": attn.detach()}
        return self.head(f).squeeze(-1)


MODELS = {"mlp": MLP, "lstm": LSTMSeq2Seq, "tft": TFT}


# ---------------------------------------------------------------- losses
def loss_fn(name, out, y, weight=None, p=1.5):
    if name == "tweedie":
        l = -y * torch.exp(out * (1 - p)) / (1 - p) + torch.exp(out * (2 - p)) / (2 - p)
    elif name == "poisson":
        l = torch.exp(out) - y * out
    elif name == "mse":
        l = (out - y) ** 2
    else:
        raise ValueError(name)
    l = l.mean(1)
    if weight is not None:
        l = l * weight / weight.mean()
    return l.mean()


def to_mean(name, out):
    """Network output -> predicted mean in scaled units."""
    return torch.exp(out) if name in ("tweedie", "poisson") else torch.relu(out)
