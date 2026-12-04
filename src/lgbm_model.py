"""LightGBM baseline (the classic M5 'lag-28' global model).

One gradient-boosted tree model over all series. Every sales feature is lagged
by at least 28 days, so all 28 forecast days can be predicted in one pass from
the history available at the forecast origin (no recursion, no leakage).
Objective: Tweedie (variance power 1.1), as in many top M5 entries.
"""
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from data import HORIZON

LAGS = [28, 35, 42, 49, 56]
ROLL = [7, 14, 28, 56]


def _features(d, days):
    """Long-format feature frame for every series on the given 0-based day indices."""
    Y = d.Y
    N = d.N
    cs = np.concatenate([np.zeros((N, 1), np.float64), np.cumsum(Y, 1, dtype=np.float64)], 1)
    frames = []
    for t in days:
        f = {
            "item": d.item_idx, "dept": d.dept_idx, "store": d.store_idx,
            "wday": np.full(N, d.wday[t]), "month": np.full(N, d.month[t]),
            "mday": np.full(N, int(str(d.dates[t])[-2:])),
            "event": np.full(N, d.event_type[t]), "snap": np.full(N, d.snap[t]),
            "price": d.price[:, t], "price_rel": d.price_rel[:, t],
            "price_chg_wk": np.log(d.price[:, t] / d.price[:, max(t - 7, 0)]),
            "age": t - d.first_sale,
        }
        for L in LAGS:
            f[f"lag{L}"] = Y[:, t - L]
        for w in ROLL:  # rolling mean of the window ending at lag 28
            f[f"rmean28_{w}"] = (cs[:, t - 28 + 1] - cs[:, t - 28 + 1 - w]) / w
        f["day"] = np.full(N, t)
        f["sid"] = np.arange(N)
        f["y"] = Y[:, t] if t < Y.shape[1] else np.nan
        frames.append(pd.DataFrame(f))
    df = pd.concat(frames, ignore_index=True)
    return df


SHORT_LAGS = [1, 2, 3, 4, 5, 6, 7, 14, 21, 28]
SHORT_ROLL = [7, 14, 28, 56]


def _features_recursive(d, days, Y):
    """Features with short lags (1..7) for the recursive LightGBM. `Y` may hold
    predictions in place of actuals for days after the forecast origin."""
    N = d.N
    cs = np.concatenate([np.zeros((N, 1), np.float64), np.cumsum(Y, 1, dtype=np.float64)], 1)
    frames = []
    for t in days:
        f = {
            "item": d.item_idx, "dept": d.dept_idx, "store": d.store_idx,
            "wday": np.full(N, d.wday[t]), "month": np.full(N, d.month[t]),
            "mday": np.full(N, int(str(d.dates[t])[-2:])),
            "event": np.full(N, d.event_type[t]), "snap": np.full(N, d.snap[t]),
            "price": d.price[:, t], "price_rel": d.price_rel[:, t],
            "price_chg_wk": np.log(d.price[:, t] / d.price[:, max(t - 7, 0)]),
            "age": t - d.first_sale,
        }
        for L in SHORT_LAGS:
            f[f"lag{L}"] = Y[:, t - L]
        for w in SHORT_ROLL:
            f[f"rmean1_{w}"] = (cs[:, t] - cs[:, t - w]) / w
            f[f"rmean28_{w}"] = (cs[:, t - 28 + 1] - cs[:, t - 28 + 1 - w]) / w
        f["y"] = Y[:, t]
        frames.append(pd.DataFrame(f))
    return pd.concat(frames, ignore_index=True)


def fit_predict_recursive(d, train_start, train_end, val_end, origin, seed=0, log=print):
    """Recursive LightGBM: trained one day ahead on true lags, then rolled
    forward 28 days feeding its own predictions back in as lags."""
    t0 = time.time()
    Y = d.Y.astype(np.float64)
    tr = _features_recursive(d, range(train_start, train_end), Y)
    tr = tr[tr.age >= 0]
    va = _features_recursive(d, range(train_end, val_end), Y)
    feats = [c for c in tr.columns if c != "y"]
    cat = ["item", "dept", "store", "wday", "month", "event"]
    params = dict(objective="tweedie", tweedie_variance_power=1.1, learning_rate=0.05,
                  num_leaves=127, min_data_in_leaf=100, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=0.1,
                  seed=seed, verbose=-1, num_threads=2)
    dtr = lgb.Dataset(tr[feats], tr["y"], categorical_feature=cat, free_raw_data=True)
    dva = lgb.Dataset(va[feats], va["y"], categorical_feature=cat, reference=dtr)
    model = lgb.train(params, dtr, num_boost_round=1500, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)])
    fit_s = time.time() - t0
    t1 = time.time()
    Yh = Y.copy()
    Yh[:, origin:] = np.nan
    for t in range(origin, origin + HORIZON):
        x = _features_recursive(d, [t], np.nan_to_num(Yh))
        Yh[:, t] = model.predict(x[feats], num_iteration=model.best_iteration)
    pred = Yh[:, origin:origin + HORIZON]
    inf_s = time.time() - t1
    log(f"LightGBM-recursive: {len(tr):,} rows, best_iter={model.best_iteration}, "
        f"fit {fit_s:.0f}s, predict {inf_s:.1f}s")
    imp = dict(zip(feats, model.feature_importance("gain").tolist()))
    return pred, model, {"train_rows": len(tr), "best_iter": model.best_iteration,
                         "fit_seconds": fit_s, "predict_seconds": inf_s, "gain_importance": imp}


FEATS = None


def fit_predict(d, train_start, train_end, val_end, origin, seed=0, log=print):
    """Train on days [train_start, train_end), early-stop on [train_end, val_end),
    then forecast the 28 days starting at `origin`."""
    global FEATS
    t0 = time.time()
    tr = _features(d, range(train_start, train_end))
    tr = tr[tr.age >= 0]                         # drop pre-launch days
    va = _features(d, range(train_end, val_end))
    FEATS = [c for c in tr.columns if c not in ("y", "day", "sid")]
    cat = ["item", "dept", "store", "wday", "month", "event"]
    params = dict(objective="tweedie", tweedie_variance_power=1.1, learning_rate=0.05,
                  num_leaves=127, min_data_in_leaf=100, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=0.1,
                  seed=seed, verbose=-1, num_threads=2)
    dtr = lgb.Dataset(tr[FEATS], tr["y"], categorical_feature=cat, free_raw_data=True)
    dva = lgb.Dataset(va[FEATS], va["y"], categorical_feature=cat, reference=dtr)
    model = lgb.train(params, dtr, num_boost_round=1500, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)])
    fit_s = time.time() - t0
    t1 = time.time()
    te = _features(d, range(origin, origin + HORIZON))
    p = model.predict(te[FEATS], num_iteration=model.best_iteration)
    pred = p.reshape(HORIZON, d.N).T
    inf_s = time.time() - t1
    log(f"LightGBM: {len(tr):,} train rows, best_iter={model.best_iteration}, "
        f"fit {fit_s:.0f}s, predict {inf_s:.1f}s")
    imp = dict(zip(FEATS, model.feature_importance("gain").tolist()))
    return pred, model, {"train_rows": len(tr), "best_iter": model.best_iteration,
                         "fit_seconds": fit_s, "predict_seconds": inf_s, "gain_importance": imp}
