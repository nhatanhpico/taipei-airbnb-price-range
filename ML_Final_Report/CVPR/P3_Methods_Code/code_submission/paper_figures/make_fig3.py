"""Figure 3: (a) histogram of the September prices on equal-width log10 bins, (b) listings by host size.

Reads data/processed/eligible_2026-09-28.parquet (written by src/preprocess_snapshots.py) and writes a
standalone TikZ file. Compile it with pdflatex.

    uv run python paper_figures/make_fig3.py
"""
import math
import statistics
import sys
from pathlib import Path

import pandas as pd

from figstyle import (DASH_REF, FONT_PANEL, FONT_TICK, LW_AXIS, LW_GRID, LW_REF, POSTAMBLE, TICK_MAJOR,
                      TICK_MINOR, preamble)

ROOT = Path(__file__).resolve().parents[1]
out = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).with_name('figure3.tex'))
sep = pd.read_parquet(ROOT / 'data/processed/eligible_2026-09-28.parquet')
prices = sorted(sep['price_quote_price_per_night'].astype(float))
N = len(prices)
assert N == 1306
median, pmax = statistics.median(prices), max(prices)
size = sep.groupby('host_id')['id'].transform('size')      # eligible listings of the same host
host_cats = [(label, int(size.between(a, b).sum())) for label, a, b in (
    ('1', 1, 1), ('2', 2, 2), ('3--5', 3, 5), ('6--10', 6, 10), ('11--20', 11, 20), ('${>}20$', 21, 10**6))]
assert sum(c for _, c in host_cats) == N

u = [math.log10(p) for p in prices]

W0, W1 = 0.0, 8.10
HA = 1.30
LX0, LX1 = math.log10(450), math.log10(150000)
def axl(l):
    return W0 + (l - LX0) / (LX1 - LX0) * (W1 - W0)
def ax(v):
    return axl(math.log10(v))

# histogram on equal-width log10 bins (each bar = number of listings in that price interval)
BW = 0.06                                    # bin width in log10 units (a factor of about 1.15)
edges = []
e = math.floor(LX0 / BW) * BW
while e < LX1:
    edges.append(e); e += BW
counts = [sum(1 for ui in u if a_ <= ui < a_ + BW) for a_ in edges]
assert sum(counts) == N
peak = max(counts)

L = []
A = L.append
A(preamble('decorations.pathreplacing'))

YA0 = 2.80
A(r'\begin{scope}[yshift=%.3fcm]' % YA0)
for v in (1000, 10000, 100000):
    A(r'\draw[grid, line width=%.2fpt] (%.3f,0) -- (%.3f,%.3f);' % (LW_GRID, ax(v), ax(v), HA))
for a_, n in zip(edges, counts):
    if n:
        x0, x1 = axl(max(a_, LX0)), axl(min(a_ + BW, LX1))
        A(r'\fill[h3] (%.4f,0) rectangle (%.4f,%.4f);' % (x0 + 0.006, x1 - 0.006, 0.78 * HA * n / peak))
xm = ax(pmax)
A(r'\draw[slate, line width=0.5pt, -{Stealth[length=3pt,width=2.6pt]}] (%.3f,%.3f) -- (%.3f,%.3f);' % (xm, 0.62, xm, 0.05))  # leader down to the bar of the single most expensive listing
A(r'\node[anchor=south east, font=%s, inner sep=1.2pt] at (%.3f,%.3f) {Max 109,053};' % (FONT_TICK, xm + 0.12, 0.62))
mx = ax(median)
A(r'\draw[slate, line width=%.2fpt, dash pattern=%s] (%.3f,0) -- (%.3f,%.3f);' % (LW_REF, DASH_REF, mx, mx, HA))
A(r'\node[anchor=west, font=%s, inner sep=1.5pt] at (%.3f,%.3f) {Median 2,568};' % (FONT_TICK, mx, HA - 0.08))
# log axis: major ticks with labels, minor ticks at 2..9 x 10^k
A(r'\draw[axis, line width=%.2fpt] (%.3f,0) -- (%.3f,0);' % (LW_AXIS, W0, W1))
for v in (1000, 10000, 100000):
    A(r'\draw[axis, line width=%.2fpt] (%.3f,0) -- (%.3f,%.3f);' % (LW_AXIS, ax(v), ax(v), -TICK_MAJOR))
    A(r'\node[anchor=north, font=%s, inner sep=1.5pt] at (%.3f,%.3f) {%s};' % (FONT_TICK, ax(v), -TICK_MAJOR, format(v, ',')))
for base in (100, 1000, 10000, 100000):
    for k in range(2, 10):
        v = k * base
        if 450 < v < 150000:
            A(r'\draw[axis, line width=0.35pt] (%.3f,0) -- (%.3f,%.3f);' % (ax(v), ax(v), -TICK_MINOR))
A(r'\node[anchor=north, inner sep=0pt] at (%.3f,-0.36) {Price (TWD per night, log scale)};' % ((W0 + W1) / 2))
A(r'\node[anchor=south west, inner sep=0pt, font=%s] at (%.3f,%.3f) {(a) Nightly Price};' % (FONT_PANEL, W0, HA + 0.12))
A(r'\end{scope}')

# ---- (b) one 100% stacked bar ----------------------------------------------------------------
BH, BY = 0.42, 0.54
cols = ['h1', 'h2', 'h3', 'h4', 'h5', 'h6']
txt = ['ink', 'ink', 'ink', 'ink', 'white', 'white']
x = W0
segs = []
for (lab, c), col, tc in zip(host_cats, cols, txt):
    w = (W1 - W0) * c / N
    A(r'\fill[%s] (%.4f,%.3f) rectangle (%.4f,%.3f);' % (col, x, BY, x + w, BY + BH))
    A(r'\node[font=%s, text=%s, inner sep=0pt] at (%.4f,%.3f) {%d\%%};' % (FONT_TICK, tc, x + w / 2, BY + BH / 2, round(100.0 * c / N)))
    A(r'\node[anchor=north, font=%s, inner sep=1.5pt] at (%.4f,%.3f) {%s};' % (FONT_TICK, x + w / 2, BY - 0.02, lab))
    segs.append((x, x + w))
    x += w
for a, _ in segs[1:]:
    A(r'\draw[white, line width=0.6pt] (%.4f,%.3f) -- (%.4f,%.3f);' % (a, BY, a, BY + BH))
A(r'\node[anchor=north, inner sep=0pt] at (%.3f,%.3f) {Eligible listings of the same host};' % ((W0 + W1) / 2, BY - 0.42))
yb = BY + BH + 0.10
A(r'\draw[ink, line width=%.2fpt, decorate, decoration={brace, amplitude=3pt}] (%.4f,%.3f) -- (%.4f,%.3f);'
  % (LW_REF, segs[1][0] + 0.02, yb, segs[-1][1] - 0.02, yb))
A(r'\node[anchor=south, font=%s, inner sep=1.5pt] at (%.4f,%.3f) {90\%% of eligible listings belong to multi-listing hosts};'
  % (FONT_TICK, (segs[1][0] + segs[-1][1]) / 2, yb + 0.12))
A(r'\node[anchor=south west, inner sep=0pt, font=%s] at (%.3f,%.3f) {(b) Listings by Host Size};' % (FONT_PANEL, W0, yb + 0.66))
A(POSTAMBLE)
open(out, 'w', encoding='utf-8', newline='\n').write('\n'.join(L))
print('wrote', out, 'N', N, 'median', median, 'max', pmax, 'bins', len(edges), 'peak bin', peak,
      'shares', [round(100 * c / N, 1) for _, c in host_cats])
