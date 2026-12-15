"""Eventide favicon: the logo on a 16x16 event grid (2 units per pixel in a 32 viewBox)."""
import math, sys

ON, OFF = "#ffb347", "#4fd1ff"
N = 16
CX, CY, R = 7.5, 9.0, 5.0   # cell-space; centre sits on the horizon
HZ = 9                       # horizon row

cells = {}  # (col,row) -> (colour, opacity)

def put(c, r, col, op=1.0):
    if 0 <= c < N and 0 <= r < N and (c, r) not in cells:
        cells[(c, r)] = (col, op)

# Current sun rim (above horizon)
for r in range(HZ):
    for c in range(N):
        d = math.hypot(c - CX, r + 0.5 - CY)
        if abs(d - R) < 0.55:
            ang = math.degrees(math.atan2(CY - (r + 0.5), c - CX))
            put(c, r, OFF if 40 < ang < 140 else ON)

# One faint OFF trail arc (where the sun was)
for r in range(HZ):
    for c in range(N):
        d = math.hypot(c - CX, r + 0.5 - (CY - 2))
        if abs(d - R) < 0.5 and r + 0.5 < CY - 2 - 2 and math.hypot(c - CX, r + 0.5 - CY) > R:
            put(c, r, OFF, 0.4)

# Horizon
for c in range(2, 14):
    put(c, HZ, ON, 1.0 if abs(c - CX) <= R + 0.5 else 0.45)

# Reflection rows
for i, (half, op) in enumerate([(4, 0.95), (3, 0.75), (2, 0.55), (1, 0.4)]):
    r = HZ + 2 + i
    for c in range(N):
        if abs(c - CX) <= half and not (i == 0 and c == 6) and not (i == 1 and c == 9):
            put(c, r, OFF if (c + i) % 4 == 0 else ON, op)

rects = "\n".join(
    f'    <rect x="{c*2+0.2:.1f}" y="{r*2+0.2:.1f}" width="1.6" height="1.6" fill="{col}"'
    + ("" if op >= 0.99 else f' opacity="{op}"') + "/>"
    for (c, r), (col, op) in sorted(cells.items(), key=lambda kv: (kv[0][1], kv[0][0]))
)

svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" width="32" height="32" role="img" aria-label="Eventide">
  <title>Eventide</title>
  <defs>
    <linearGradient id="fav-sky" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#0b0f2a"/>
      <stop offset="0.56" stop-color="#4a1f45"/>
      <stop offset="0.6" stop-color="#090b1d"/>
      <stop offset="1" stop-color="#05060f"/>
    </linearGradient>
  </defs>
  <rect width="32" height="32" rx="6" fill="url(#fav-sky)"/>
  <g shape-rendering="crispEdges">
{rects}
  </g>
</svg>
"""
open(sys.argv[1], "w", newline="\n").write(svg)
print(len(cells), "cells")
