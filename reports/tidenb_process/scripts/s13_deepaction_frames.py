"""Step 13: frame strips of the DeepAction clips we looked at (the clips listed in s11_deepaction_pick.py).
The videos are not in the repository. They come from the Hugging Face dataset faridlab/deepaction_v1
(generated clips: CC BY 4.0; real clips: Pexels license), saved as <model>_<prompt>_<variant>.mp4.
For each video: 4 frames spread evenly over the whole clip (not the 2 s window that STALL scores),
each scaled to a height of 150 px, side by side with a 4 px gap.
Run:  python -X utf8 scripts/s13_deepaction_frames.py <video_dir>
Output: report/figs/deepaction/<model>_<prompt>_<variant>.png
Needs ffmpeg and ffprobe on PATH, and Pillow.
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

N, H, GAP = 4, 150, 4
OUT = Path(__file__).resolve().parents[1] / "report" / "figs" / "deepaction"


def duration(p: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(p)],
                       capture_output=True, text=True, check=True)
    return float(json.loads(r.stdout)["format"]["duration"])


def frame(p: Path, t: float) -> Image.Image:
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(p), "-frames:v", "1",
                        "-vf", f"scale=-2:{H}", "-f", "image2pipe", "-vcodec", "png", "-"],
                       capture_output=True, check=True)
    return Image.open(io.BytesIO(r.stdout)).convert("RGB")


def main() -> None:
    src = Path(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.glob("*.mp4")):
        d = duration(p)
        frames = [frame(p, d * (k + 0.5) / N) for k in range(N)]
        strip = Image.new("RGB", (sum(f.width for f in frames) + GAP * (N - 1), H), "white")
        x = 0
        for f in frames:
            strip.paste(f, (x, 0))
            x += f.width + GAP
        strip.save(OUT / f"{p.stem}.png", optimize=True)
        print(f"{p.stem}: {d:.2f} s -> {strip.width}x{strip.height}")


if __name__ == "__main__":
    main()
