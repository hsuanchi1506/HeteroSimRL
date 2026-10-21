"""Put tiled videos (``render_offline.py`` output, one row per task) side by side into one comparison mp4.

Each input becomes a panel with a title (and an optional second line) above it; one column on the left names the
rows (tasks). Inputs are scaled to the same tile size, so the rows line up: compare a task across panels by
reading along its row. A shorter input holds its last frame. Needs ffmpeg on PATH and Pillow; titles can be in
any language the font covers (e.g. Microsoft JhengHei or Noto Sans TC for Chinese).

    python scripts/compare_videos.py --videos hetero_ep200.mp4 homo_ep200.mp4 \\
        --titles "Hetero ep 200" "Homo ep 200" --rows peg gear nut --out compare_ep200.mp4

Also writes ``<out>.jpg``, the frame at ``--poster_s`` (default: the last frame), for the page's poster image.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG = (24, 26, 30)
TITLE_RGB = (235, 235, 235)
SUB_RGB = (170, 175, 182)


def probe(path: Path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    num, den = map(int, s["r_frame_rate"].split("/"))
    return s["width"], s["height"], num / den


def read_frames(path: Path, w: int, h: int):
    """Frames scaled to w x h (RGB uint8)."""
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"scale={w}:{h}:flags=area",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    n = w * h * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    p.wait()


def hex_rgb(s: str):
    s = s.lstrip("#")
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))


def main():
    parser = argparse.ArgumentParser(description="Side-by-side comparison of tiled task videos.")
    parser.add_argument("--videos", type=Path, nargs="+", required=True)
    parser.add_argument("--titles", nargs="+", required=True, help="One per video.")
    parser.add_argument("--subtitles", nargs="+", default=None, help="Optional second header line, one per video.")
    parser.add_argument("--colors", nargs="+", default=None, help="Title colors (hex), one per video.")
    parser.add_argument("--rows", nargs="+", required=True, help="Row (task) names, top to bottom; '\\n' breaks a line.")
    parser.add_argument("--cols", type=int, default=3, help="Tiles per row in each input.")
    parser.add_argument("--tile", type=int, nargs=2, default=[240, 180], help="Output tile width and height.")
    parser.add_argument("--font", default="C:/Windows/Fonts/msjh.ttc")
    parser.add_argument("--font_bold", default="C:/Windows/Fonts/msjhbd.ttc")
    parser.add_argument("--poster_s", type=float, default=None, help="Poster frame time (s); default: last frame.")
    parser.add_argument("--crf", type=int, default=24)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    n = len(args.videos)
    assert len(args.titles) == n and (args.subtitles is None or len(args.subtitles) == n)
    infos = [probe(v) for v in args.videos]
    fps = infos[0][2]
    assert all(abs(f - fps) < 1e-3 for _, _, f in infos), f"frame rates differ: {infos}"

    tw, th = args.tile
    rows = [r.replace("\\n", "\n") for r in args.rows]
    pw, ph = args.cols * tw, len(rows) * th
    label_w, gap, margin = 104, 16, 8
    head_h = 70 if args.subtitles else 48
    W = label_w + n * pw + (n - 1) * gap + margin
    H = head_h + ph + margin
    W, H = W + W % 2, H + H % 2
    x0 = [label_w + i * (pw + gap) for i in range(n)]

    title_font = ImageFont.truetype(args.font_bold, 24)
    sub_font = ImageFont.truetype(args.font, 17)
    row_font = ImageFont.truetype(args.font_bold, 19)
    colors = [hex_rgb(c) for c in args.colors] if args.colors else [TITLE_RGB] * n
    base = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(base)
    for i in range(n):
        cx = x0[i] + pw / 2
        d.text((cx, 8), args.titles[i], font=title_font, fill=colors[i], anchor="ma")
        d.rectangle([x0[i], head_h - 6, x0[i] + pw - 1, head_h - 3], fill=colors[i])
        if args.subtitles:
            d.text((cx, 38), args.subtitles[i], font=sub_font, fill=SUB_RGB, anchor="ma")
    for r, name in enumerate(rows):
        cy = head_h + r * th + th / 2
        d.multiline_text((label_w / 2, cy), name, font=row_font, fill=TITLE_RGB, anchor="mm", align="center",
                         spacing=4)
    base = np.asarray(base).copy()

    gens = [read_frames(v, pw, ph) for v in args.videos]
    last = [None] * n
    args.out.parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", f"{fps:g}", "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", str(args.crf),
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.out)], stdin=subprocess.PIPE)
    frames, poster = 0, None
    poster_idx = None if args.poster_s is None else int(round(args.poster_s * fps))
    while True:
        got = False
        for i, g in enumerate(gens):
            f = next(g, None)
            if f is not None:
                last[i], got = f, True
        if not got:
            break
        img = base.copy()
        for i in range(n):
            img[head_h:head_h + ph, x0[i]:x0[i] + pw] = last[i]
        enc.stdin.write(img.tobytes())
        if poster_idx is None or frames == poster_idx:
            poster = img
        frames += 1
    enc.stdin.close()
    enc.wait()
    Image.fromarray(poster).save(args.out.with_suffix(".jpg"), quality=85)
    print(f"[INFO] wrote {args.out} ({frames} frames, {W}x{H}, {fps:g} fps) and {args.out.with_suffix('.jpg').name}")


if __name__ == "__main__":
    main()
