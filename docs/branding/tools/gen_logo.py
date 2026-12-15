"""Generate the Eventide logo: a sunset over water rendered as event-camera pixels.

Physics nod: the sun is sinking, so its upper rim (where bright sky turns dark)
fires OFF events (cool) and the leading lower rim / water fires ON events (warm).
Older OFF events above the sun fade out, like a time-surface decay.
"""
import math, random, sys

random.seed(7)
G = 6            # event "pixel" pitch
P = 4.6          # drawn pixel size
CX, CY, R = 128, 150, 52
HORIZON = 150
ON, OFF = "#ffb347", "#4fd1ff"

def cell(v):  # snap to grid centre
    return (math.floor(v / G) + 0.5) * G

px = []  # (x, y, colour, opacity)

# Time-surface trail: OFF events from previous sun positions (older = fainter)
for k, (dy, op, keep) in enumerate([(30, 0.18, 0.35), (20, 0.32, 0.5), (10, 0.55, 0.7)]):
    cy = CY - dy
    for gx in range(0, 256, G):
        for gy in range(0, HORIZON, G):
            x, y = gx + G / 2, gy + G / 2
            d = math.hypot(x - CX, y - cy)
            inside_now = math.hypot(x - CX, y - CY) < R - 1
            if abs(d - R) < G * 0.55 and y < cy and not inside_now and random.random() < keep:
                px.append((x, y, OFF, op))

# Current rim: OFF on the trailing (upper) edge, ON near the horizon
for gx in range(0, 256, G):
    for gy in range(0, HORIZON, G):
        x, y = gx + G / 2, gy + G / 2
        d = math.hypot(x - CX, y - CY)
        if abs(d - R) < G * 0.6:
            ang = math.degrees(math.atan2(CY - y, x - CX))  # 90 = top
            col = OFF if 35 < ang < 145 else ON
            px.append((x, y, col, 1.0))

# Horizon line of ON events
for gx in range(18, 238, G):
    x = gx + G / 2
    if random.random() < 0.9:
        px.append((x, HORIZON + G / 2, ON if abs(x - CX) < R + 8 else "#ffe2b8", 0.95 if abs(x - CX) < R + 8 else 0.4))

# Reflection: broken rows that narrow and thin out with depth
for i, gy in enumerate(range(HORIZON + 2 * G, 232, G)):
    y = gy + G / 2
    half = (R - 6) * (1 - i / 14) ** 1.3 + 6
    density = 0.85 - i * 0.06
    for gx in range(0, 256, G):
        x = gx + G / 2
        if abs(x - CX) < half and random.random() < density:
            col = ON if (i + gx // G) % 3 else OFF
            px.append((x, y, col, max(0.25, 1 - i * 0.07)))

# Background activity noise in the sky (reads as first stars)
for _ in range(14):
    x, y = cell(random.uniform(30, 226)), cell(random.uniform(28, 80))
    if math.hypot(x - CX, y - CY) > R + 40:
        px.append((x, y, random.choice([ON, OFF, "#ffffff"]), random.uniform(0.35, 0.8)))

def pixels_svg(indent="    "):
    out = []
    for x, y, c, o in px:
        op = "" if o >= 0.99 else f' opacity="{o:.2f}"'
        out.append(f'{indent}<rect x="{x - P/2:.1f}" y="{y - P/2:.1f}" width="{P}" height="{P}" rx="0.8" fill="{c}"{op}/>')
    return "\n".join(out)

DEFS = f"""  <defs>
    <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#070b1f"/>
      <stop offset="0.45" stop-color="#1b1640"/>
      <stop offset="0.59" stop-color="#4a1f45"/>
      <stop offset="0.59" stop-color="#0a0d22"/>
      <stop offset="1" stop-color="#05060f"/>
    </linearGradient>
    <radialGradient id="sun" cx="0.5" cy="0.85" r="0.75">
      <stop offset="0" stop-color="#ff7a3d" stop-opacity="0.55"/>
      <stop offset="1" stop-color="#ff3d6e" stop-opacity="0.08"/>
    </radialGradient>
    <clipPath id="above"><rect x="0" y="0" width="256" height="{HORIZON + 1}"/></clipPath>
    <clipPath id="tile"><rect width="256" height="256" rx="52"/></clipPath>
  </defs>"""

MARK = f"""  <g clip-path="url(#tile)">
    <rect width="256" height="256" fill="url(#sky)"/>
    <circle cx="{CX}" cy="{CY}" r="{R - 3}" fill="url(#sun)" clip-path="url(#above)"/>
{pixels_svg()}
  </g>"""

mark = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256" width="256" height="256" role="img" aria-label="Eventide">
  <title>Eventide</title>
{DEFS}
{MARK}
</svg>
"""

lockup = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 256" width="900" height="256" role="img" aria-label="Eventide">
  <title>Eventide</title>
{DEFS}
{MARK}
  <g font-family="'Inter','Segoe UI','Helvetica Neue',Arial,sans-serif">
    <text x="300" y="150" font-size="104" font-weight="300" letter-spacing="14" fill="#e9e6f5">EVENTIDE</text>
    <g>
      <rect x="304" y="176" width="5" height="5" rx="0.8" fill="{OFF}"/>
      <rect x="314" y="176" width="5" height="5" rx="0.8" fill="{ON}"/>
      <rect x="324" y="176" width="5" height="5" rx="0.8" fill="{ON}" opacity="0.6"/>
      <rect x="334" y="176" width="5" height="5" rx="0.8" fill="{OFF}" opacity="0.35"/>
      <text x="350" y="183" font-size="20" font-weight="400" letter-spacing="6" fill="#8c86b0">EVENT-BASED VISION</text>
    </g>
  </g>
</svg>
"""

outdir = sys.argv[1]
open(f"{outdir}/eventide-mark.svg", "w", newline="\n").write(mark)
open(f"{outdir}/eventide-logo.svg", "w", newline="\n").write(lockup)
print(len(px), "event pixels")
