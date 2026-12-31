"""Look at the few demo clips (the LaVie-base clip listed in videos.csv is not on disk) that exist on this machine and can be linked to scored clips.

For each linked clip: its score percentile among the real clips of the same benchmark and window
(share of real clips with a lower score; the score is higher for clips that look generated),
its motion step and the percentile of that step among the reals, and 4 frames from the first
2 s (1 s for the 1 s generators) for a visual check.

Outputs: figdata/demo_clips.csv, report/figs/demo/<name>.png (4 frames side by side).
"""
from __future__ import annotations

import csv
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
STALL = ROOT.parents[1]
DEMO = STALL / "datasets" / "demo_dataset"
OUT_FIG = ROOT / "report" / "figs" / "demo"
OUT_FIG.mkdir(parents=True, exist_ok=True)

S = np.load(ROOT / "figdata" / "scores.npz")
M = np.load(ROOT / "cache" / "motion.npz")
METHODS = ("STALL", "HardNB", "TideNB", "TideNB-K")

# demo id -> (bench, win, source, stem, label)
LINKS = [
    ("1087", "GV", "2s", "Gen2", "gen2_666_2s", "fake/Gen2/1087.mp4"),
    ("1822", "GV", "2s", "Gen2", "gen2_136_2s", "fake/Gen2/1822.mp4"),
    ("1343", "GV", "2s", "Gen2", "gen2_3_2s", "fake/Gen2/1343.mp4"),
    ("4734", "GV", "2s", "Sora", "sora_55_2s", "fake/Sora/4734.mp4"),
    ("7450", "GV", "1s", "HotShot", "hotshot_469_1s", "fake/HotShot/7450.mp4"),
    ("7796", "GV", "1s", "MoonValley", "MoonValley_241_1s", "fake/MoonValley/7796.mp4"),
    ("21059", "VF", "2s", "Text2Video-Zero", "1002478_2s", "fake/Text2Video-Zero/21059.mp4"),
    ("28865", "VF", "2s", "ModelScope", "3002842_2s", "fake/ModelScope/28865.mp4"),
    ("26490", "VF", "2s", "VideoCrafter2", "2000805_2s", "fake/VideoCrafter2/26490.mp4"),
    ("6770", "GV", "2s", "MSR-VTT", "video5859_2s", "real/MSR-VTT/6770.mp4"),
    ("8807", "GV", "2s", "MSR-VTT", "video3936_2s", "real/MSR-VTT/8807.mp4"),
]
REAL_SRC = {"GV": ["MSR-VTT"], "VF": ["DiDeMo", "Panda70M"]}


def stems(bench: str, win: str, src: str) -> np.ndarray:
    return np.load(ROOT / "cache" / "feat" / f"{bench}__{win}__{src}.npz")["stems"]


def real_scores(bench: str, win: str, method: str) -> np.ndarray:
    return np.concatenate([S[f"{bench}|{win}|{r}|{method}"] for r in REAL_SRC[bench]])


def real_steps(bench: str, win: str) -> np.ndarray:
    return np.concatenate([M[f"{bench}|{win}|{r}|step"] for r in REAL_SRC[bench]])


def frames(path: Path, seconds: float, name: str) -> None:
    with tempfile.TemporaryDirectory() as td:
        fps = 4.0 / seconds
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-t", f"{seconds}", "-i", str(path),
                        "-vf", f"fps={fps},scale=-2:150", str(Path(td) / "f_%02d.png")], check=True)
        imgs = [Image.open(p).convert("RGB") for p in sorted(Path(td).glob("f_*.png"))[:4]]
    w = sum(im.width for im in imgs) + 6 * (len(imgs) - 1)
    sheet = Image.new("RGB", (w, 150), "white")
    x = 0
    for im in imgs:
        sheet.paste(im, (x, 0))
        x += im.width + 6
    sheet.save(OUT_FIG / f"{name}.png")


def main() -> None:
    rows = []
    for did, bench, win, src, stem, rel in LINKS:
        st = stems(bench, win, src)
        i = int(np.where(st == stem)[0][0])
        row = {"id": did, "bench": bench, "win": win, "src": src, "stem": stem}
        for m in METHODS:
            v = S[f"{bench}|{win}|{src}|{m}"][i]
            row[f"pct_{m}"] = float((real_scores(bench, win, m) < v).mean())
        step = M[f"{bench}|{win}|{src}|step"][i]
        row["step"] = float(step)
        row["step_pct_real"] = float((real_steps(bench, win) < step).mean())
        rows.append(row)
        frames(DEMO / rel, 1.0 if win == "1s" else 2.0, f"{src}_{did}")
    with open(ROOT / "figdata" / "demo_clips.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'clip':28s} {'STALL':>6s} {'HardNB':>6s} {'TideNB':>6s} {'Full':>6s} | step  step%real")
    for r in rows:
        print(f"{r['bench']}/{r['src']}/{r['id']:<14s}"[:28].ljust(28),
              *(f"{r['pct_' + m]:6.2f}" for m in METHODS), f"| {r['step']:5.2f} {r['step_pct_real']:5.2f}")


if __name__ == "__main__":
    main()
