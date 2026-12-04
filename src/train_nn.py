"""Train one neural forecaster (MLP, LSTM or TFT) and score it on the test window.

Protocol (identical for every model):
  * training windows: forecast days inside the last 730 days of TRAIN (<= d_1885)
  * validation: one forecast from origin d_1886 for every series; early stopping on WRMSSE
  * test: one forecast from origin d_1914 (days d_1914..d_1941), scored once at the end
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import yaml

from data import M5Data, TRAIN_END, VAL_END
from metrics import Evaluator, intermittent_mask
from models import MODELS, loss_fn, to_mean
from nn_data import WindowMaker


def predict(model, wm, origin, loss, bs=1024):
    model.eval()
    N = wm.d.N
    preds, weights = [], {"static": [], "past": [], "future": []}
    with torch.no_grad():
        for i in range(0, N, bs):
            s = np.arange(i, min(i + bs, N))
            b = wm.batch(s, np.full(len(s), origin))
            out = to_mean(loss, model(b)) * b["scale"][:, None]
            preds.append(out.numpy())
            if getattr(model, "last_weights", None):
                for k in weights:
                    weights[k].append(model.last_weights[k].numpy())
    imp = {k: np.concatenate(v).mean(0).tolist() for k, v in weights.items() if v}
    return np.concatenate(preds), imp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--set", nargs="*", default=[], help="override config keys, e.g. loss=mse L=56")
    ap.add_argument("--data", default="data/processed/m5_foods_tx.npz")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    tag = a.tag or f"{cfg['model']}_s{a.seed}"
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)
    torch.set_num_threads(cfg.get("threads", 2))

    d = M5Data(a.data)
    wm = WindowMaker(d, L=cfg["L"], drop_price=cfg.get("drop_price", False),
                     drop_calendar=cfg.get("drop_calendar", False))
    Model = MODELS[cfg["model"]]
    model = Model(n_items=len(d.item_codes), L=cfg["L"], **cfg.get("model_args", {}),
                  drop_ids=cfg.get("drop_ids", False))
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=1)
    ev_val = Evaluator(d, origin=TRAIN_END)
    ev_test = Evaluator(d, origin=VAL_END)
    loss_name = cfg["loss"]
    print(f"[{tag}] params={n_params:,} cfg={cfg}", flush=True)

    best, best_state, bad, hist = 1e9, None, 0, []
    t0 = time.time()
    for ep in range(cfg["epochs"]):
        model.train()
        s, o = wm.train_pairs(TRAIN_END, cfg["samples_per_epoch"], rng,
                              min_origin=TRAIN_END - cfg.get("history_days", 730))
        perm = rng.permutation(len(s))
        tl, nb = 0.0, 0
        for i in range(0, len(s), cfg["batch_size"]):
            j = perm[i:i + cfg["batch_size"]]
            b = wm.batch(s[j], o[j])
            out = model(b)
            w = b["scale"] if cfg.get("weight_by_scale", True) else None
            loss = loss_fn(loss_name, out, b["y_future"], w, cfg.get("tweedie_p", 1.5))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item()
            nb += 1
        pv, _ = predict(model, wm, TRAIN_END, loss_name)
        mv = ev_val(pv)
        sched.step(mv["WRMSSE_L12"])
        hist.append({"epoch": ep, "train_loss": tl / nb, **{f"val_{k}": v for k, v in mv.items()},
                     "minutes": (time.time() - t0) / 60})
        print(f"[{tag}] ep{ep} loss={tl/nb:.4f} val WRMSSE={mv['WRMSSE_L12']:.4f} "
              f"MAE={mv['MAE']:.4f} ({(time.time()-t0)/60:.1f} min)", flush=True)
        if mv["WRMSSE_L12"] < best - 1e-4:
            best, best_state, bad = mv["WRMSSE_L12"], copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
        if (time.time() - t0) / 60 > cfg.get("max_minutes", 1e9):
            print(f"[{tag}] time budget reached", flush=True)
            break
    train_s = time.time() - t0
    model.load_state_dict(best_state)

    t1 = time.time()
    pt, imp = predict(model, wm, VAL_END, loss_name)
    inf_s = time.time() - t1
    mt = ev_test(pt)
    seg = ev_test.by_segment(pt, intermittent_mask(d, VAL_END))
    print(f"[{tag}] TEST {mt}", flush=True)

    os.makedirs(f"{a.out}/preds", exist_ok=True)
    os.makedirs(f"{a.out}/runs", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    np.save(f"{a.out}/preds/{tag}.npy", pt.astype(np.float32))
    torch.save({"state_dict": model.state_dict(), "cfg": cfg}, f"checkpoints/{tag}.pt")
    names = {}
    if cfg["model"] == "tft":
        from models import TFT
        names = {"static": TFT.STATIC_VARS, "past": TFT.PAST_VARS, "future": TFT.FUT_VARS}
    rec = {"tag": tag, "seed": a.seed, "cfg": cfg, "params": n_params, "train_seconds": train_s,
           "predict_seconds": inf_s, "best_val_WRMSSE": best, "epochs_run": len(hist),
           "test": mt, "test_by_segment": seg, "history": hist,
           "variable_importance": {k: dict(zip(names.get(k, range(len(v))), v)) for k, v in imp.items()}}
    json.dump(rec, open(f"{a.out}/runs/{tag}.json", "w"), indent=2, default=str)


if __name__ == "__main__":
    main()
