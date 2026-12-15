"""Eventide 320x240 animated GIF: the sun sets and the water shimmers, shown only
through the logo's own event pixels.

- Sun rim: pixels on the rim fire each frame. Leading (lower) edge = ON (amber),
  trailing (upper) edge = OFF (cyan).
- Trail: each pixel remembers when the rim last left it (a time surface) and
  fades with age, so the old OFF events smear out above the sinking sun.
- Water: each reflection pixel follows a travelling ripple; it shows while the
  ripple is above threshold, ON when brightening, OFF when darkening. The
  reflection narrows as less of the sun is above the horizon.
- Stars twinkle: ON while brightening, OFF while dimming.
- Wordmark: TEXT_MODE (argv[3]) = assemble (default), scan, glint or none.
- Horizon glow builds as the sun sets, fades back, then TAIL frames of empty dusk.

Usage: python gen_gif.py <out_dir> [contact_sheet.png | -] [assemble|scan|glint|none]
"""
import math, random, sys
import numpy as np
from PIL import Image

W, H, G, P = 320, 240, 4, 3
HZ = 124
CX, R = 160, 46
ON, OFF, TXT = np.array([255, 179, 71.]), np.array([79, 209, 255.]), np.array([233, 230, 245.])

CY0, CY1 = -R - 4, HZ + R + 4          # just above the frame -> fully set
LINGER = 0                              # frames the set scene sits still
HOLD = 24                               # then frames to fade back
TAIL = 20                               # empty dusk after everything has faded
DELAY = 50                              # ms

# Speed decays exponentially from V0 towards a slow crawl VMIN (time constant
# TAU_V), so the sun drops fast through the sky. On top of that, a brake of
# strength TOUCH_BRAKE slows it while its lower edge is within about
# TOUCH_WIDTH px of the horizon, so it lingers as it touches the water.
V0, TAU_V, VMIN = 4.5, 22.0, 1.16
TOUCH_BRAKE, TOUCH_WIDTH = 0.55, 16.0

_path = [float(CY0)]
while _path[-1] < CY1:
    _t = len(_path) - 1
    _v = VMIN + (V0 - VMIN) * math.exp(-_t / TAU_V)
    _v *= 1 - TOUCH_BRAKE * math.exp(-((_path[-1] + R - HZ) / TOUCH_WIDTH) ** 2)
    _path.append(_path[-1] + _v)
_path[-1] = float(CY1)
DESC = len(_path) - 1                   # frames for the full set
TOUCH_T = next(i for i, y in enumerate(_path) if y + R >= HZ)   # frame the sun meets the water
FRAMES = DESC + LINGER + HOLD + TAIL
FADE0 = DESC + LINGER

def sun_y(t):
    return _path[min(t, DESC)]

TAU = 12.0         # trail decay (frames)
TRAIL_MAX = 0.6

# ---------- static background ----------
SKY = [(0.0, (7, 11, 31)), (0.55, (27, 22, 64)), (1.0, (74, 31, 69))]
SEA = [(0.0, (10, 13, 34)), (1.0, (10, 13, 34))]   # flat: the text sits on the water
def lerp_stops(stops, t):
    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        if t <= t1:
            f = (t - t0) / (t1 - t0)
            return [a + (b - a) * f for a, b in zip(c0, c1)]
    return list(stops[-1][1])
# horizon afterglow: the sky's lower stops brighten as the sun goes down
SKY_LIT = [(0.0, (7, 11, 31)), (0.55, (50, 28, 78)), (1.0, (172, 72, 76))]
bg = np.zeros((H, W, 3))
for y in range(HZ, H):
    bg[y] = lerp_stops(SEA, (y - HZ) / (H - HZ))

def sky_rows(glow):
    stops = [(t0, [a + (b - a) * glow for a, b in zip(c0, c1)])
             for (t0, c0), (_, c1) in zip(SKY, SKY_LIT)]
    return np.array([lerp_stops(stops, y / HZ) for y in range(HZ)])
yy, xx = np.mgrid[0:H, 0:W]

# ---------- static pixels: stars, wordmark ----------
static = []
letters = []   # wordmark pixels, drawn by text_pixels() per TEXT_MODE
rng = random.Random(11)
# stars: each twinkles; it fires ON while brightening, OFF while dimming
stars = []
for _ in range(60):
    gx, gy = rng.randrange(8, W - 8, G), rng.randrange(8, 76, G)
    if abs(gx + 2 - CX) > R + 14 and len(stars) < 24:
        stars.append((gx, gy, rng.uniform(0.12, 0.35), rng.uniform(0, 6.283), rng.uniform(0.35, 0.85)))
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
cx = (W // G - cols) // 2 * G
for ch in word:
    for r, row in enumerate(GLYPH[ch]):
        for c, bit in enumerate(row):
            if bit == "1":
                letters.append((cx + c * G, 196 + r * G))
    cx += (len(GLYPH[ch][0]) + 2) * G
horizon_keep = {gx: rng.random() < 0.92 for gx in range(16, W - 16, G)}

# per-cell fixed hash for stable sparse dropout
def h(gx, gy):
    return ((gx * 73856093) ^ (gy * 19349663)) % 1000 / 1000.0

# ---------- wordmark animation ----------
TEXT_MODE = sys.argv[3] if len(sys.argv) > 3 else "assemble"
WX0 = min(x for x, _ in letters); WX1 = max(x for x, _ in letters)
trng = random.Random(5)
appear = {xy: TOUCH_T + trng.uniform(0, 30) for xy in letters}   # assemble: fires in from horizon contact
vanish = {xy: trng.uniform(FADE0 + 2, FADE0 + HOLD - 4) for xy in letters}

def text_pixels(t, vis):
    out = []
    hold_f = 0.0 if t <= FADE0 else 0.5 * (1 - math.cos(math.pi * min(1, (t - FADE0) / HOLD)))
    for gx, gy in letters:
        if TEXT_MODE == "scan":
            # a band of events sweeps across: ON leading edge, OFF trailing edge,
            # leaving the word fully lit; it dims back during the hold
            front = WX0 - 8 + (t - 8) * 6.0
            dx = front - gx
            if dx < 0:
                out.append((gx, gy, TXT, 0.35))
            elif dx < 8:
                out.append((gx, gy, ON, 1.0))
            elif dx < 16:
                out.append((gx, gy, OFF, 0.9))
            else:
                out.append((gx, gy, TXT, 1.0 - 0.65 * hold_f))
        elif TEXT_MODE == "assemble":
            # pixels fire in (ON) at random times until the word is whole,
            # then fire out (OFF) at random during the hold
            a, v = appear[(gx, gy)], vanish[(gx, gy)]
            if t < a or t >= v + 2:
                continue
            if t < a + 2:
                out.append((gx, gy, ON, 1.0))
            elif t >= v:
                out.append((gx, gy, OFF, 0.9))
            else:
                out.append((gx, gy, TXT, 1.0))
        elif TEXT_MODE == "glint":
            # letter pixels under the sun's reflection ripple with the water
            span = (R + 4) * vis ** 0.7
            if abs(gx + 2 - CX) < span:
                c, i = gx // G, 18 + (gy - 196) // G
                ph = 0.9 * c + 1.7 * i + 6.3 * h(gx, gy)
                v = math.sin(ph - 0.3 * t) + 0.6 * math.sin(0.37 * c + 2.1 * i + 0.16 * t)
                if v > 0.3:
                    dv = -0.3 * math.cos(ph - 0.3 * t) + 0.6 * 0.16 * math.cos(0.37 * c + 2.1 * i + 0.16 * t)
                    out.append((gx, gy, ON if dv > 0 else OFF, 1.0))
                    continue
            out.append((gx, gy, TXT, 1.0))
        else:
            out.append((gx, gy, TXT, 1.0))
    return out

# ---------- time surface ----------
last_rim = {}   # (gx,gy) -> frame index the rim last covered it

def render(t):
    img = bg.copy()
    cy = sun_y(t)
    if t == 0:
        last_rim.clear()
    # horizon glow: faint while the sun is in the sky, a quick surge as its
    # lower edge touches the water, then keeps building until it has set
    dip = cy + R - HZ                       # px of the sun below the horizon
    sky_p = min(1.0, max(0.0, (cy - CY0) / (HZ - R - CY0)))
    sm = min(1.0, max(0.0, (dip + 6) / 30.0))
    surge = sm * sm * (3 - 2 * sm)
    glow_amt = 0.15 * sky_p + 0.6 * surge + 0.25 * min(1.0, max(0.0, dip / (2 * R)))
    if t > FADE0:  # after lingering, the afterglow fades back to the starting dusk
        glow_amt *= 0.5 * (1 + math.cos(math.pi * min(1, (t - FADE0) / HOLD)))
    img[:HZ] = sky_rows(glow_amt)[:, None, :]

    # fast frames can move the rim more than one cell: sample in between so
    # the time surface has no gaps
    if t > 0:
        prev = sun_y(t - 1)
        n = max(1, math.ceil(abs(cy - prev) / 1.5))
        for k in range(1, n):
            cyk = prev + (cy - prev) * k / n
            for gy in range(0, HZ, G):
                for gx in range(0, W, G):
                    if abs(math.hypot(gx + 2 - CX, gy + 2 - cyk) - R) < G * 0.6:
                        last_rim[(gx, gy)] = t - 1 + k / n

    # sun glow (the sun body), only above the horizon
    d = np.hypot(xx - CX, yy - cy)
    m = (d < R - 3) & (yy < HZ)
    f = np.clip(d / (R - 3), 0, 1)
    a = 0.55 - 0.47 * f
    glow = np.stack([np.full_like(f, 255), 122 - 61 * f, 61 + 49 * f], -1)
    img[m] = img[m] + (glow[m] - img[m]) * a[m, None]

    px = []
    rim_now = set()
    for gy in range(0, HZ, G):
        for gx in range(0, W, G):
            x, y = gx + 2, gy + 2
            dd = math.hypot(x - CX, y - cy)
            if abs(dd - R) < G * 0.6:
                rim_now.add((gx, gy))
                last_rim[(gx, gy)] = t
                ang = math.degrees(math.atan2(cy - y, x - CX))
                px.append((gx, gy, OFF if 35 < ang < 145 else ON, 1.0))
    # trail: OFF events left behind above the sun, decaying
    for (gx, gy), lt in list(last_rim.items()):
        if (gx, gy) in rim_now:
            continue
        age = t - lt
        if math.hypot(gx + 2 - CX, gy + 2 - cy) < R:      # now inside the sun
            continue
        op = TRAIL_MAX * math.exp(-age / TAU)
        if op < 0.08:
            del last_rim[(gx, gy)]
            continue
        if h(gx, gy) < 0.6 - age / (TAU * 2.5):             # thins as it ages
            px.append((gx, gy, OFF, op))

    # how much of the sun is above the horizon (0..1)
    vis = float(np.clip((HZ - (cy - R)) / (2 * R), 0, 1))
    # the reflection and lit horizon build up as the sun comes into view
    vis *= float(np.clip((cy + R) / (2 * R), 0, 1))
    # horizon: amber where the sun meets / lights it
    span = R * vis ** 0.6 + 6 if vis > 0 else 0
    for gx, keep in horizon_keep.items():
        if keep:
            near = abs(gx + 2 - CX) < span
            px.append((gx, HZ, ON if near else np.array([255, 226, 184.]), 1.0 if near else 0.4))

    # water shimmer
    if vis > 0:
        s = vis ** 0.7
        for i in range(12):
            gy = HZ + 2 * G + i * G
            half = ((R - 4) * (1 - i / 12) ** 1.3 + 4) * s
            if half < 2:
                continue
            thresh = -0.35 + i * 0.09 + (1 - s) * 0.3
            for gx in range(0, W, G):
                c = gx // G
                if abs(gx + 2 - CX) >= half:
                    continue
                ph = 0.9 * c + 1.7 * i + 6.3 * h(gx, gy)
                v = math.sin(ph - 0.3 * t) + 0.6 * math.sin(0.37 * c + 2.1 * i + 0.16 * t)
                if v > thresh:
                    dv = -0.3 * math.cos(ph - 0.3 * t) + 0.6 * 0.16 * math.cos(0.37 * c + 2.1 * i + 0.16 * t)
                    px.append((gx, gy, ON if dv > 0 else OFF, max(0.25, 1 - i * 0.075)))

    for gx, gy, w, ph, peak in stars:
        dv = math.cos(w * t + ph)
        if abs(dv) > 0.4:
            px.append((gx, gy, ON if dv > 0 else OFF, peak * (abs(dv) - 0.2) / 0.8))

    px += text_pixels(t, vis)
    for gx, gy, col, op in static + px:
        sl = img[gy:gy + P, gx:gx + P]
        sl += (col - sl) * op
    return Image.fromarray(np.clip(img + 0.5, 0, 255).astype(np.uint8))

frames = [render(t) for t in range(FRAMES)]
# one shared palette keeps colours stable between frames (no flicker)
picks = list(range(0, FRAMES, 6))
pal_src = Image.new("RGB", (W, H * len(picks)))
for k, idx in enumerate(picks):
    pal_src.paste(frames[idx], (0, H * k))
pal = pal_src.quantize(colors=256, method=Image.Quantize.MAXCOVERAGE, dither=Image.Dither.NONE)
q = [fr.quantize(palette=pal, dither=Image.Dither.NONE) for fr in frames]
out = sys.argv[1]
suffix = "" if TEXT_MODE == "assemble" else f"-{TEXT_MODE}"   # default is the shipped GIF
q[0].save(f"{out}/eventide-320x240{suffix}.gif", save_all=True, append_images=q[1:],
          duration=DELAY, loop=0, optimize=False, disposal=1)
if len(sys.argv) > 2 and sys.argv[2] != "-":  # contact sheet for review
    sheet = Image.new("RGB", (W * 4, H * 2))
    for k, idx in enumerate(np.linspace(0, FRAMES - 1, 8).astype(int)):
        sheet.paste(frames[idx], ((k % 4) * W, (k // 4) * H))
    sheet.save(sys.argv[2])
print(FRAMES, "frames,", FRAMES * DELAY / 1000, "s")
