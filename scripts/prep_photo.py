#!/usr/bin/env python3
"""
Prepare a profile picture for clean ASCII conversion (PIL + numpy only):

  1. flatten onto white (transparent areas become background)
  2. crop square around the non-white subject
  3. stretch tones so light areas go blank and dark lines stay dense
  4. keep some local contrast so thin lines (hair, eyes, laptop) survive

Output: source-prepped.png (grayscale), consumed by make_ascii_svg.py.

    python scripts/prep_photo.py <input.png> [output.png]
"""
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
INP = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "source-photo.png")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "source-prepped.png")

# pixels brighter than this are treated as background
BG_CUTOFF = 238

im = Image.open(INP).convert("RGBA")

# 1. flatten onto white
white = Image.new("RGBA", im.size, (255, 255, 255, 255))
flat = Image.alpha_composite(white, im).convert("RGB")
gray = np.array(flat.convert("L")).astype(np.float32)

# 2. crop square around the subject
mask = gray < BG_CUTOFF
ys, xs = np.where(mask)
if len(xs) == 0:
    ys, xs = np.array([0, gray.shape[0] - 1]), np.array([0, gray.shape[1] - 1])
side = max(xs.max() - xs.min(), ys.max() - ys.min()) + 20
cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
canvas = np.full((side, side), 255.0, np.float32)
x0, y0 = cx - side // 2, cy - side // 2
sx0, sy0 = max(x0, 0), max(y0, 0)
sx1, sy1 = min(x0 + side, gray.shape[1]), min(y0 + side, gray.shape[0])
canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = gray[sy0:sy1, sx0:sx1]

# 3. tone stretch over the subject
subject = canvas < BG_CUTOFF
lo, hi = np.percentile(canvas[subject], [2, 95]) if subject.any() else (0, 255)
tone = np.clip((canvas - lo) / max(hi - lo, 1), 0, 1)

# 4. local-contrast ridge boost: darken thin dark lines a little
blur = tone.reshape(side, side)
k = max(3, side // 40)
pad = np.pad(blur, k, mode="edge")
cs = np.cumsum(np.cumsum(pad, axis=0), axis=1)
cs = np.pad(cs, ((1, 0), (1, 0)), mode="constant")
win = 2 * k + 1
ave = (cs[win:, win:] - cs[:-win, win:] - cs[win:, :-win] + cs[:-win, :-win]) / (win * win)
ave = ave[:side, :side]
ridge = np.clip(ave - tone, 0, 1)
tone = np.clip(tone - 0.55 * ridge, 0, 1)

out = (tone * 255).astype(np.uint8)
out[~subject] = 255

Image.fromarray(out, mode="L").save(OUT)
print("wrote", OUT, out.shape)
