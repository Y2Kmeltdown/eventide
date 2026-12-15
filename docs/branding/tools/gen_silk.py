"""Eventide single-colour PCB silkscreen mark.

No colour or opacity: ON events = solid squares, OFF events = hollow squares,
fading = dropped pixels. 16x16 grid in a 32-unit viewBox.
Hollow squares have 0.4-unit walls -> >=0.15 mm when printed >=12 mm wide.
"""
import math, sys

N = 16
CX, CY, R = 7.5, 9.0, 5.0
HZ = 9
cells = {}  # (c,r) -> "on" | "off"

def put(c, r, kind):
    if 0 <= c < N and 0 <= r < N and (c, r) not in cells:
        cells[(c, r)] = kind

for r in range(HZ):
    for c in range(N):
        d = math.hypot(c - CX, r + 0.5 - CY)
        if abs(d - R) < 0.55:
            ang = math.degrees(math.atan2(CY - (r + 0.5), c - CX))
            put(c, r, "off" if 40 < ang < 140 else "on")

# trail arc, every other pixel (stippled = fading)
for r in range(HZ):
    for c in range(N):
        d = math.hypot(c - CX, r + 0.5 - (CY - 2))
        if (abs(d - R) < 0.5 and r + 0.5 < CY - 4
                and math.hypot(c - CX, r + 0.5 - CY) > R and c % 2 == 0):
            put(c, r, "off")

for c in range(2, 14):
    if abs(c - CX) <= R + 0.5 or c % 2 == 0:
        put(c, HZ, "on")

for i, (half, step) in enumerate([(4, 1), (3, 1), (2, 2), (1, 2)]):
    r = HZ + 2 + i
    for c in range(N):
        if abs(c - CX) <= half and (c + i) % step == 0 and not (i == 0 and c == 6) and not (i == 1 and c == 9):
            put(c, r, "off" if (c + i) % 4 == 0 else "on")

parts = []
for (c, r), kind in sorted(cells.items(), key=lambda kv: (kv[0][1], kv[0][0])):
    x, y = c * 2 + 0.3, r * 2 + 0.3
    if kind == "on":
        parts.append(f"M{x:.1f} {y:.1f}h1.4v1.4h-1.4z")
    else:  # outer square + inner hole (evenodd)
        parts.append(f"M{x:.1f} {y:.1f}h1.4v1.4h-1.4z M{x+0.4:.1f} {y+0.4:.1f}h0.6v0.6h-0.6z")

svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" width="32mm" height="32mm" role="img" aria-label="Eventide">
  <title>Eventide (silkscreen)</title>
  <path fill="#000" fill-rule="evenodd" d="{' '.join(parts)}"/>
</svg>
"""
open(sys.argv[1], "w", newline="\n").write(svg)
print(len(cells), "cells")
