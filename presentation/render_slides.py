"""Render the presentation slides (1920x1080 PNG) from the saved results."""
import glob
import json
import os
import sys

from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "presentation", "slides")
os.makedirs(OUT, exist_ok=True)
R = json.load(open(f"{ROOT}/results/summary.json"))  # written by src/summarize.py

ACC = "#d1495b"
CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body { width: 1920px; height: 1080px; background: #f7f7f5; color: #1d2330;
       font-family: 'Inter', sans-serif; position: relative; overflow: hidden; }
.pad { position: absolute; inset: 0; padding: 92px 120px 120px; }
.kicker { font-size: 24px; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; color: %(acc)s; margin-bottom: 22px; }
h1 { font-size: 66px; line-height: 1.08; font-weight: 800; letter-spacing: -.02em; max-width: 1640px; }
h2 { font-size: 37px; font-weight: 700; margin-bottom: 18px; }
p, li { font-size: 35px; line-height: 1.42; color: #2b3240; }
ul { list-style: none; }
li { padding-left: 34px; position: relative; margin-bottom: 14px; }
li:before { content: ''; position: absolute; left: 0; top: 20px; width: 12px; height: 12px; border-radius: 3px; background: %(acc)s; }
.muted { color: #6b7280; }
.foot { position: absolute; left: 120px; right: 120px; bottom: 44px; display: flex; justify-content: space-between;
        font-size: 20px; color: #8a909a; border-top: 1px solid #e3e5e8; padding-top: 18px; }
.card { background: #fff; border: 1px solid #e3e5e8; border-radius: 18px; padding: 34px 38px; }
.grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 40px; margin-top: 46px; }
.big { font-size: 70px; font-weight: 800; letter-spacing: -.02em; color: #1d2330; line-height: 1; }
.lbl { font-size: 24px; color: #6b7280; margin-top: 10px; line-height: 1.3; }
table { border-collapse: collapse; width: 100%%; font-size: 31px; }
th { text-align: right; color: #6b7280; font-weight: 600; font-size: 22px; padding: 12px 18px; border-bottom: 2px solid #d9dce1; }
td { text-align: right; padding: 13px 18px; border-bottom: 1px solid #e6e8eb; font-variant-numeric: tabular-nums; }
th:first-child, td:first-child { text-align: left; }
tr.win td { font-weight: 800; background: #fbeff1; }
.tag { display: inline-block; font-size: 19px; font-weight: 600; padding: 4px 12px; border-radius: 999px; margin-left: 12px; vertical-align: middle; }
.tag.dl { background: #fbe3e7; color: #a0303f; }
.tag.base { background: #eceff3; color: #555c68; }
""" % {"acc": ACC}


def page(n, body):
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>{CSS}</style></head>
<body><div class="pad">{body}</div>
<div class="foot"><span>Malik Mokhtar · CSCE 5218 Deep Learning · Group 2</span><span>{n}</span></div></body></html>"""


def fmt(x, d=3):
    return f"{x:.{d}f}"


def slides():
    S = []
    # 1 Title
    S.append(f"""
<div style="position:absolute; left:120px; top:290px; right:120px">
  <div class="kicker">CSCE 5218 · Final project</div>
  <h1 style="font-size:92px; max-width:1500px">Deep Learning for Item-Level Grocery Demand Forecasting</h1>
  <p style="font-size:38px; margin-top:34px" class="muted">LSTM and Temporal Fusion Transformer vs. strong baselines on Walmart's M5 data</p>
  <p style="font-size:34px; margin-top:70px"><b>Malik Mokhtar</b> &nbsp;·&nbsp; University of North Texas &nbsp;·&nbsp; Fall 2026</p>
</div>""")
    # 2 Problem
    S.append(f"""
<div class="kicker">01 · The problem</div>
<h1>Predict how many units of every grocery item each store will sell, every day, 4 weeks ahead</h1>
<div class="grid2" style="margin-top:60px">
  <div class="card" style="padding:44px 46px"><h2>Why it matters</h2><ul>
    <li>Order too little: empty shelves, lost sales</li>
    <li>Order too much: perishable food spoils</li>
    <li>Many stores still order with "same as last week" or a 30-day average</li></ul></div>
  <div class="card" style="padding:44px 46px"><h2>The prediction task</h2><ul>
    <li><b>Input:</b> last 112 days of sales, plus calendar, SNAP days, price, item and store IDs</li>
    <li><b>Output:</b> 28 daily unit forecasts</li>
    <li>One global model for all 4,311 series</li></ul></div>
</div>""")
    # 3 Dataset
    d = R["dataset"]
    S.append(f"""
<div class="kicker">02 · Dataset</div>
<h1>Walmart M5: FOODS category in the 3 Texas stores</h1>
<div style="display:grid; grid-template-columns:repeat(4,1fr); gap:28px; margin-top:40px">
  <div class="card"><div class="big">{d['series']:,}</div><div class="lbl">item × store series<br>(1,437 products, 3 depts)</div></div>
  <div class="card"><div class="big">1,941</div><div class="lbl">days of daily sales<br>Jan 2011 to May 2016</div></div>
  <div class="card"><div class="big">{d['rows']/1e6:.1f}M</div><div class="lbl">rows, plus calendar,<br>events, SNAP, prices</div></div>
  <div class="card"><div class="big">{d['zero_share_test']*100:.0f}%</div><div class="lbl">of test item-days<br>sold zero units</div></div>
</div>
<img src="../charts/sales_history.png" style="width:1680px; margin-top:24px; border-radius:14px; border:1px solid #e3e5e8">
<div style="margin-top:22px">
  <div style="display:flex; height:60px; border-radius:12px; overflow:hidden; font-size:25px; font-weight:700; color:#fff">
    <div style="flex:1885; background:#4b5563; display:flex; align-items:center; padding-left:26px">Train · d_1 to d_1885 (Jan 2011 to Mar 27, 2016)</div>
    <div style="flex:150; background:#e09f3e; display:flex; align-items:center; justify-content:center">Val</div>
    <div style="flex:150; background:{ACC}; display:flex; align-items:center; justify-content:center">Test</div>
  </div>
  <p class="muted" style="font-size:24px; margin-top:12px">Split by time only. Validation = Mar 28 to Apr 24, 2016 (early stopping). Test = Apr 25 to May 22, 2016, scored once at the end.</p>
</div>""")
    # 4 Existing work
    S.append(f"""
<div class="kicker">03 · Existing work I built on</div>
<h1>What already existed</h1>
<div class="grid2" style="margin-top:60px">
  <div class="card"><h2>Prior work</h2><ul>
    <li><b>M5 competition</b> (Makridakis et al., 2022): gradient-boosted trees like LightGBM won most top spots</li>
    <li><b>Temporal Fusion Transformer</b> (Lim et al., 2021): attention model for static, past and known-future inputs</li>
    <li><b>LSTM</b> (Hochreiter &amp; Schmidhuber, 1997)</li></ul></div>
  <div class="card"><h2>Libraries and data</h2><ul>
    <li>PyTorch, LightGBM, NumPy, pandas</li>
    <li>M5 data (Kaggle; public mirror)</li>
    <li><b>Not used:</b> no forecasting library (no pytorch-forecasting), no pretrained weights, no competition code</li></ul></div>
</div>""")
    # 5 Our work
    S.append(f"""
<div class="kicker">04 · My own work</div>
<h1>What I built</h1>
<div class="grid2" style="grid-template-columns:1.15fr 1fr; margin-top:60px">
  <div class="card"><h2>Models</h2><ul>
    <li><b>TFT written from scratch</b> in PyTorch from the paper: variable selection, gated residual nets, interpretable attention</li>
    <li>LSTM encoder-decoder and an MLP</li>
    <li>Tweedie loss for zero-heavy sales counts</li>
    <li>LightGBM baselines with my own lag, price and calendar features (direct and recursive)</li></ul></div>
  <div class="card"><h2>Pipeline and evaluation</h2><ul>
    <li>Data pipeline: reshaping, price joins, leading-zero handling, leakage-free scaling</li>
    <li>Metrics: WRMSSE, MAE, RMSE, MAPE</li>
    <li>Ablations: loss, inputs, history length</li>
    <li>Inference CLI and an interactive demo</li></ul></div>
</div>""")
    # 6 Results table
    rows = R["main"]
    best = min(r["WRMSSE"] for r in rows)
    trs = ""
    for r in rows:
        tg = '<span class="tag dl">deep</span>' if r["deep"] else '<span class="tag base">baseline</span>'
        trs += (f'<tr class="{"win" if r["WRMSSE"] == best else ""}"><td>{r["label"]}{tg}</td>'
                f'<td>{fmt(r["WRMSSE"])}</td><td>{fmt(r["MAE"])}</td><td>{fmt(r["RMSE"], 2)}</td>'
                f'<td>{r["MAPE"]:.1f}%</td><td>{r["train"]}</td></tr>')
    S.append(f"""
<div class="kicker">05 · Results on the held-out test window</div>
<h1>{R['headline']}</h1>
<div class="card" style="margin-top:40px; padding:18px 30px">
<table><tr><th>Model</th><th>WRMSSE ↓</th><th>MAE ↓</th><th>RMSE ↓</th><th>MAPE ↓</th><th>Train time</th></tr>{trs}</table></div>
<p class="muted" style="font-size:23px; margin-top:18px">{R['table_note']}</p>""")
    # 7 Analysis
    S.append(f"""
<div class="kicker">06 · Why, and where it fails</div>
<h1 style="font-size:56px">{R['analysis_title']}</h1>
<img src="../charts/test_window_stores.png" style="width:1680px; margin-top:22px; border-radius:14px; border:1px solid #e3e5e8">
<div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:26px; margin-top:24px">
  {''.join(f'<div class="card" style="padding:24px 30px"><h2 style="font-size:28px; margin-bottom:8px">{c["title"]}</h2><p style="font-size:24px; line-height:1.33">{c["html"]}</p></div>' for c in R['analysis_cards'])}
</div>""")
    # 8 Demo title card
    S.append(f"""
<div style="position:absolute; left:120px; top:330px">
  <div class="kicker">07 · Demo</div>
  <h1 style="font-size:84px">The working system</h1>
  <p class="muted" style="font-size:36px; margin-top:26px">Inference CLI and an interactive forecast dashboard</p>
</div>""")
    # 9 Takeaways
    S.append(f"""
<div class="kicker">08 · Takeaways</div>
<h1>{R['takeaway_title']}</h1>
<div class="card" style="margin-top:46px"><ul>{''.join(f'<li>{t}</li>' for t in R['takeaways'])}</ul></div>
""")
    return S


def main():
    only = set(int(x) for x in sys.argv[1:])
    S = slides()
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1920, "height": 1080})
        for i, body in enumerate(S, 1):
            if only and i not in only:
                continue
            html = page(i, body)
            path = f"{OUT}/slide{i:02d}.html"
            open(path, "w").write(html)
            pg.goto("file://" + path)
            pg.wait_for_timeout(150)
            pg.screenshot(path=f"{OUT}/slide{i:02d}.png")
        b.close()
    print("rendered", len(S), "slides to", OUT)


if __name__ == "__main__":
    main()
