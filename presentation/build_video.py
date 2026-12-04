"""Assemble the final presentation video from slide PNGs, demo frames and narration.

Each scene lasts as long as its narration plus a short pad. One encoded file
per scene (same size, fps and encoder), joined with the concat demuxer, then
the narration track is added.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = f"{ROOT}/presentation"
AUD = f"{P}/audio"
TMP = f"{P}/build"
os.makedirs(TMP, exist_ok=True)
LEAD, TAIL = 0.3, 0.4          # silence before / after each narration segment
CRF = os.environ.get("CRF", "30")
EXTRA_LEAD = {"demo_dash": 2.6}   # let the dashboard appear before the voice starts
ENC = ["-c:v", "libx264", "-preset", "veryfast", "-crf", CRF, "-pix_fmt", "yuv420p", "-r", "30",
       "-g", "300", "-tune", "stillimage"]

# (scene name, visual, audio segment)
SCENES = [
    ("title", "slide01.png", "a01"), ("problem", "slide02.png", "a02"), ("data", "slide03.png", "a03"),
    ("existing", "slide04.png", "a04"), ("ours", "slide05.png", "a05"), ("results", "slide06.png", "a06"),
    ("analysis", "slide07.png", "a07"), ("demo_term", "term", "a08"), ("demo_dash", "dash", "a09"),
    ("takeaways", "slide09.png", "a10"),
]


def dur(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-2000:])
        raise SystemExit(f"failed: {' '.join(cmd[:6])}")


def frames_list(name, target):
    """Rewrite a demo frame list so it lasts exactly `target` seconds (stretch the last hold)."""
    lines = open(f"{P}/demo_frames/frames_{name}.txt").read().strip().split("\n")
    items = []
    for i in range(0, len(lines) - 1, 2):
        items.append([lines[i], float(lines[i + 1].split()[1])])
    total = sum(d for _, d in items)
    items[-1][1] += max(0.0, target - total)
    path = f"{TMP}/{name}_timed.txt"
    with open(path, "w") as f:
        for fl, d in items:
            f.write(f"{fl}\nduration {d:.4f}\n")
        f.write(items[-1][0] + "\n")
    return path, max(total, target)


def main():
    parts, timeline = [], []
    t = 0.0
    leads = []
    for name, vis, a in SCENES:
        ad = dur(f"{AUD}/{a}.wav")
        lead = EXTRA_LEAD.get(name, LEAD)
        leads.append(lead)
        D = lead + ad + TAIL
        out = f"{TMP}/{name}.mp4"
        tmp = f"{TMP}/{name}.part.mp4"
        if vis.endswith(".png"):
            run(["ffmpeg", "-y", "-v", "error", "-framerate", "30", "-i", f"{P}/slides/{vis}", "-vf",
                 f"format=yuv420p,loop=-1:1,trim=duration={D:.3f}", *ENC, tmp])
        else:
            lst, D = frames_list(vis, D)
            run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst, "-vf",
                 "fps=30,format=yuv420p", "-t", f"{D:.3f}", *ENC, tmp])
        os.replace(tmp, out)
        parts.append((out, D, ad, a))
        timeline.append({"scene": name, "start": round(t, 2), "seconds": round(D, 2)})
        t += D
    # narration track: each segment placed at its scene start + LEAD
    filt, inputs = [], []
    for k, (out, D, ad, a) in enumerate(parts):
        inputs += ["-i", f"{AUD}/{a}.wav"]
        start = sum(p[1] for p in parts[:k]) + leads[k]
        filt.append(f"[{k}:a]aresample=44100,aformat=channel_layouts=mono,adelay={int(start*1000)}:all=1[s{k}]")
    filt.append("".join(f"[s{k}]" for k in range(len(parts))) +
                f"amix=inputs={len(parts)}:normalize=0,atrim=duration={t:.3f},loudnorm=I=-16:TP=-1.5:LRA=11,aresample=44100[mix]")
    run(["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", ";".join(filt), "-map", "[mix]",
         "-c:a", "aac", "-b:a", os.environ.get("ABR", "64k"), "-ac", "1", f"{TMP}/narration.m4a"])
    with open(f"{TMP}/concat.txt", "w") as f:
        for out, *_ in parts:
            f.write(f"file '{out}'\n")
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", f"{TMP}/concat.txt", "-c", "copy",
         f"{TMP}/video_only.mp4"])
    final = os.environ.get("OUT", f"{P}/Grocery_Demand_Forecasting_Presentation.mp4")
    run(["ffmpeg", "-y", "-v", "error", "-i", f"{TMP}/video_only.mp4", "-i", f"{TMP}/narration.m4a",
         "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "copy", "-movflags", "+faststart", final + ".part.mp4"])
    os.replace(final + ".part.mp4", final)
    json.dump(timeline, open(f"{TMP}/timeline.json", "w"), indent=1)
    print(f"total {t:.1f} s, {os.path.getsize(final)/1e6:.2f} MB -> {final}")
    for x in timeline:
        print(x)


if __name__ == "__main__":
    main()
