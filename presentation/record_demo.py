"""Film the demo: a terminal running the inference CLI, then the dashboard.

Frames are JPEG screenshots of headless Chromium taken while a scripted
sequence of real interactions runs; a drawn cursor shows where clicks happen.
Writes presentation/demo_frames/*.jpg and presentation/demo_frames/frames.txt
(an ffmpeg concat list with per-frame durations).
"""
import html
import json
import os
import subprocess
import sys
import time

from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FR = f"{ROOT}/presentation/demo_frames"
os.makedirs(FR, exist_ok=True)
for f in os.listdir(FR):
    os.remove(os.path.join(FR, f))

CURSOR = """
(() => { const c = document.createElement('div'); c.id='__cur';
  c.innerHTML = '<svg width="34" height="34" viewBox="0 0 24 24"><path d="M3 2l7.5 19 2.6-7.9L21 10.5z" fill="#111" stroke="#fff" stroke-width="1.6"/></svg>';
  c.style.cssText='position:fixed;left:768px;top:432px;z-index:99999;pointer-events:none;transition:none';
  document.body.appendChild(c);
  const r = document.createElement('div'); r.id='__ring';
  r.style.cssText='position:fixed;width:46px;height:46px;border-radius:50%;border:3px solid #d1495b;z-index:99998;pointer-events:none;opacity:0';
  document.body.appendChild(r); })();
"""

frames = []  # (path, duration)


class Cam:
    def __init__(self, pg):
        self.pg, self.n = pg, 0
        self.cx, self.cy = 960, 540

    def shot(self, dur):
        p = f"{FR}/f{self.n:05d}.jpg"
        self.pg.screenshot(path=p, type="jpeg", quality=92)
        frames.append((p, dur))
        self.n += 1

    def hold(self, seconds):
        self.shot(seconds * float(os.environ.get("HOLD_SCALE", "1.0")))

    def move(self, x, y, seconds=0.6, fps=15):
        seconds *= float(os.environ.get("MOVE_SCALE", "1.0"))
        steps = max(2, int(seconds * fps))
        x0, y0 = self.cx, self.cy
        for i in range(1, steps + 1):
            t = i / steps
            e = t * t * (3 - 2 * t)
            xx, yy = x0 + (x - x0) * e, y0 + (y - y0) * e
            self.pg.evaluate(f"document.getElementById('__cur').style.left='{xx}px';document.getElementById('__cur').style.top='{yy}px'")
            self.shot(1 / fps)
        self.cx, self.cy = x, y

    def click_fx(self):
        for op, size in [(0.9, 30), (0.6, 46), (0.25, 60)]:
            self.pg.evaluate(f"""(()=>{{const r=document.getElementById('__ring');r.style.opacity={op};
              r.style.width='{size}px';r.style.height='{size}px';r.style.left=({self.cx}-{size}/2+4)+'px';r.style.top=({self.cy}-{size}/2+4)+'px';}})()""")
            self.shot(1 / 15)
        self.pg.evaluate("document.getElementById('__ring').style.opacity=0")

    def center(self, sel):
        b = self.pg.locator(sel).first.bounding_box()
        return b["x"] + b["width"] / 2, b["y"] + b["height"] / 2


def terminal_page(cmd, out_lines):
    body = "".join(f"<div>{html.escape(l)}</div>" for l in out_lines)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    body{{margin:0;width:1920px;height:1080px;background:#f7f7f5;font-family:Inter,sans-serif}}
    .win{{position:absolute;left:150px;top:90px;width:1620px;height:900px;background:#14161b;border-radius:16px;box-shadow:0 30px 80px rgba(0,0,0,.25);overflow:hidden}}
    .bar{{height:46px;background:#23262d;display:flex;align-items:center;padding-left:18px;gap:10px}}
    .dot{{width:14px;height:14px;border-radius:50%}}
    .t{{color:#9aa0a6;font-size:17px;margin-left:16px}}
    pre,.out{{font-family:'DejaVu Sans Mono',monospace;font-size:22px;line-height:1.38;color:#e6e6e6;margin:0;padding:0 30px}}
    .cmd{{color:#9be29b;padding:22px 30px 10px}}
    .out div{{white-space:pre}}
    </style></head><body><div class="win"><div class="bar"><span class="dot" style="background:#ff5f57"></span>
    <span class="dot" style="background:#febc2e"></span><span class="dot" style="background:#28c840"></span>
    <span class="t">grocery-forecasting: bash</span></div>
    <div class="cmd" id="cmd"></div><div class="out" id="out" style="display:none">{body}</div></div></body></html>"""


def main():
    global frames
    ckpt, item, store = sys.argv[1], sys.argv[2], sys.argv[3]
    cmd = f"python src/predict.py --checkpoint {ckpt} --item {item} --store {store}"
    out = subprocess.run(["python3", "src/predict.py", "--checkpoint", ckpt, "--item", item, "--store", store],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    t0 = time.time()
    out_show = out[:2] + out[2:2 + 14] + ["   ..."] + out[-1:]
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1920, "height": 1080})
        # --- terminal
        tp = f"{FR}/term.html"
        open(tp, "w").write(terminal_page(cmd, out_show))
        pg.goto("file://" + tp)
        cam = Cam(pg)
        full = "$ " + cmd
        for k in range(0, len(full) + 1, 3):
            pg.evaluate(f"document.getElementById('cmd').textContent={json.dumps(full[:k])}")
            cam.shot(1 / 30)
        cam.hold(0.5)
        pg.evaluate("document.getElementById('out').style.display='block'")
        cam.hold(float(os.environ.get("TERM_HOLD", "7.0")))
        split_at = len(frames)
        # --- dashboard (125% zoom so the text is readable in a 1080p video)
        pg = b.new_page(viewport={"width": 1536, "height": 864}, device_scale_factor=1.25)
        cam.pg = pg
        cam.cx, cam.cy = 768, 432
        pg.goto("file://" + f"{ROOT}/demo/index.html")
        pg.wait_for_timeout(300)
        pg.evaluate(CURSOR)
        cam.hold(2.5)
        # pick a top item in store 1
        x, y = cam.center("#item"); cam.move(x, y, 0.7); cam.click_fx()
        pg.select_option("#item", index=1); cam.hold(3.2)
        # toggle seasonal naive on, moving average off
        x, y = cam.center(".chip[data-key=snaive]"); cam.move(x, y, 0.6); cam.click_fx()
        pg.click(".chip[data-key=snaive]"); cam.hold(1.4)
        x, y = cam.center(".chip[data-key=ma28]"); cam.move(x, y, 0.5); cam.click_fx()
        pg.click(".chip[data-key=ma28]"); cam.hold(2.0)
        x, y = cam.center(".chip[data-key=snaive]"); cam.move(x, y, 0.5); cam.click_fx()
        pg.click(".chip[data-key=snaive]"); cam.hold(0.8)
        # switch store, then search an item
        x, y = cam.center("#store"); cam.move(x, y, 0.7); cam.click_fx()
        pg.select_option("#store", "TX_3"); pg.select_option("#item", index=2); cam.hold(2.8)
        x, y = cam.center("#search"); cam.move(x, y, 0.7); cam.click_fx()
        q = os.environ.get("DEMO_SEARCH", "FOODS_2_")
        for k in range(1, len(q) + 1):
            pg.fill("#search", q[:k]); pg.dispatch_event("#search", "input"); cam.shot(1 / 10)
        cam.hold(2.8)
        # glance at leaderboard and TFT importance
        x, y = cam.center("#board"); cam.move(x, y, 0.8); cam.hold(2.6)
        x, y = cam.center("#imp"); cam.move(x, y, 0.8); cam.hold(2.6)
        b.close()
    parts = {"term": frames[:split_at], "dash": frames[split_at:]}
    for name, fr in parts.items():
        with open(f"{FR}/frames_{name}.txt", "w") as f:
            for path, dur in fr:
                f.write(f"file '{path}'\nduration {dur:.4f}\n")
            f.write(f"file '{fr[-1][0]}'\n")
        print(f"{name}: {len(fr)} frames, {sum(d for _, d in fr):.1f} s")
    print(f"captured in {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
