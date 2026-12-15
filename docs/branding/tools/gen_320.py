"""Eventide full-colour 320x240 logo, pixel-exact (PNG + matching SVG).

4 px event grid (3 px pixel + 1 px gap); wordmark drawn in the same event
pixels so it renders identically everywhere without a font.
"""
import math, random, sys
from PIL import Image

random.seed(11)
W, H, G, P = 320, 240, 4, 3
HZ = 124                     # horizon (multiple of G)
CX, CY, R = 160, HZ, 46
ON, OFF, TXT = (255, 179, 71), (79, 209, 255), (233, 230, 245)
hexc = lambda c: "#%02x%02x%02x" % c

SKY = [(0.0, (7, 11, 31)), (0.55, (27, 22, 64)), (1.0, (74, 31, 69))]
SEA = [(0.0, (10, 13, 34)), (1.0, (5, 6, 15))]

def lerp_stops(stops, t):
    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        if t <= t1:
            f = (t - t0) / (t1 - t0)
            return tuple(round(a + (b - a) * f) for a, b in zip(c0, c1))
    return stops[-1][1]

px = []  # (x, y, colour, opacity) — x,y = top-left of the 3x3 pixel

def cell_iter(y0, y1):
    for gy in range(y0, y1, G):
        for gx in range(0, W, G):
            yield gx, gy, gx + G / 2, gy + G / 2

taken = set()
def add(gx, gy, c, o=1.0):
    if (gx, gy) not in taken:
        taken.add((gx, gy)); px.append((gx, gy, c, o))

# current rim: OFF on trailing top edge, ON near horizon
for gx, gy, x, y in cell_iter(0, HZ):
    if abs(math.hypot(x - CX, y - CY) - R) < G * 0.6:
        ang = math.degrees(math.atan2(CY - y, x - CX))
        add(gx, gy, OFF if 35 < ang < 145 else ON)
# time-surface trail
for dy, op, keep in [(8, 0.55, 0.75), (16, 0.32, 0.55), (24, 0.16, 0.4)]:
    for gx, gy, x, y in cell_iter(0, HZ):
        if (abs(math.hypot(x - CX, y - (CY - dy)) - R) < G * 0.55 and y < CY - dy - 12
                and math.hypot(x - CX, y - CY) > R and random.random() < keep):
            add(gx, gy, OFF, op)
# horizon
for gx in range(16, W - 16, G):
    if random.random() < 0.92:
        near = abs(gx + 2 - CX) < R + 6
        add(gx, HZ, ON if near else (255, 226, 184), 1.0 if near else 0.4)
# reflection
for i, gy in enumerate(range(HZ + 2 * G, HZ + 2 * G + 12 * G, G)):
    half = (R - 4) * (1 - i / 12) ** 1.3 + 4
    for gx in range(0, W, G):
        if abs(gx + 2 - CX) < half and random.random() < 0.88 - i * 0.06:
            add(gx, gy, ON if (i + gx // G) % 3 else OFF, max(0.25, 1 - i * 0.075))
# background activity / stars
for _ in range(22):
    gx, gy = random.randrange(8, W - 8, G), random.randrange(8, 72, G)
    if math.hypot(gx - CX, gy - CY) > R + 36:
        add(gx, gy, random.choice([ON, OFF, (255, 255, 255)]), round(random.uniform(0.35, 0.85), 2))

# pixel wordmark
GLYPH = {
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "N": ["10001", "11001", "11001", "10101", "10011", "10011", "10001"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "I": ["111", "010", "010", "010", "010", "010", "111"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
}
word = "EVENTIDE"
cols = sum(len(GLYPH[ch][0]) for ch in word) + 2 * (len(word) - 1)
x0 = (W // G - cols) // 2 * G
y0 = 196
cx = x0
for ch in word:
    g = GLYPH[ch]
    for r, row in enumerate(g):
        for c, bit in enumerate(row):
            if bit == "1":
                add(cx + c * G, y0 + r * G, TXT)
    cx += (len(g[0]) + 2) * G

# ---------- PNG ----------
img = Image.new("RGB", (W, H))
pix = img.load()
for y in range(H):
    base = lerp_stops(SKY, y / HZ) if y < HZ else lerp_stops(SEA, (y - HZ) / (H - HZ))
    for x in range(W):
        c = base
        if y < HZ:  # sun glow
            d = math.hypot(x - CX, y - CY)
            if d < R - 3:
                a = 0.55 - 0.47 * (d / (R - 3))
                f = d / (R - 3)
                glow = (255, round(122 - 61 * f), round(61 + 49 * f))
                c = tuple(round(b + (g - b) * a) for b, g in zip(c, glow))
        pix[x, y] = c
for gx, gy, col, o in px:
    for y in range(gy, gy + P):
        for x in range(gx, gx + P):
            if 0 <= x < W and 0 <= y < H:
                b = pix[x, y]
                pix[x, y] = tuple(round(bb + (cc - bb) * o) for bb, cc in zip(b, col))

out = sys.argv[1]
img.save(f"{out}/eventide-320x240.png", optimize=True)

# ---------- SVG ----------
rects = "\n".join(
    f'    <rect x="{gx}" y="{gy}" width="{P}" height="{P}" fill="{hexc(c)}"' + ("" if o >= 0.99 else f' opacity="{o}"') + "/>"
    for gx, gy, c, o in px)
svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Eventide">
  <title>Eventide</title>
  <defs>
    <linearGradient id="e320-sky" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="{hexc(SKY[0][1])}"/><stop offset="0.55" stop-color="{hexc(SKY[1][1])}"/><stop offset="1" stop-color="{hexc(SKY[2][1])}"/>
    </linearGradient>
    <linearGradient id="e320-sea" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="{hexc(SEA[0][1])}"/><stop offset="1" stop-color="{hexc(SEA[1][1])}"/>
    </linearGradient>
    <radialGradient id="e320-sun" cx="{CX}" cy="{CY}" r="{R - 3}" gradientUnits="userSpaceOnUse">
      <stop offset="0" stop-color="#ff7a3d" stop-opacity="0.55"/><stop offset="1" stop-color="#ff3d6e" stop-opacity="0.08"/>
    </radialGradient>
    <clipPath id="e320-above"><rect width="{W}" height="{HZ}"/></clipPath>
  </defs>
  <rect width="{W}" height="{HZ}" fill="url(#e320-sky)"/>
  <rect y="{HZ}" width="{W}" height="{H - HZ}" fill="url(#e320-sea)"/>
  <circle cx="{CX}" cy="{CY}" r="{R - 3}" fill="url(#e320-sun)" clip-path="url(#e320-above)"/>
  <g shape-rendering="crispEdges">
{rects}
  </g>
</svg>
"""
open(f"{out}/eventide-320x240.svg", "w", newline="\n").write(svg)
print(len(px), "pixels")
