"""Chart of Table 5: coverage by price band, QR-LightGBM to CalRange.

Reads reports/figures/EVAL_coverage_ci_by_subgroup.csv (written by src/final_results.py) and writes a
standalone TikZ file. Compile it with pdflatex. CalRange values that reach 80% are bold.

    uv run python paper_figures/make_table5_chart.py
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
csv_path = ROOT / 'reports/figures/EVAL_coverage_ci_by_subgroup.csv'
out = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).with_name('table5_chart.tex'))
D = {}
for r in csv.DictReader(open(csv_path, encoding='utf-8')):
    if r['grouping'] == 'price_band' and r['model'] in ('B1 with reviews', 'CQR with reviews'):
        m = 'qr' if r['model'].startswith('B1') else 'cal'
        D[(r['run'], r['subgroup'], m)] = tuple(100 * float(r[k]) for k in ('coverage_mean', 'ci95_low', 'ci95_high'))
assert len(D) == 18
bands = [('lower', r'\$'), ('middle', r'\$\$'), ('upper', r'\$\$\$')]          # cheap, middle, expensive
runs = [('mar_jun', r'Mar$\to$Jun'), ('jun_sep', r'Jun$\to$Sep'), ('pilot', 'Sep pilot')]

# ---- column layout (cm); total width as before (about 8.37 cm) -------------------------------
XBAND = (0.00, 0.78)       # Band column
XSET = (0.78, 2.12)        # Setting column
XL = XSET[1]               # vertical rule left of the plot
XR = 6.62                  # vertical rule left of the value column (value block about 18 % of the width)
XEND = 8.28
X0, X1 = XL + 0.16, XR - 0.16   # plotting range for 20 % .. 100 %
LO, HI = 20.0, 100.0
def x(c):                   # linear map: coverage (%) -> cm
    return X0 + (c - LO) / (HI - LO) * (X1 - X0)
CB = sum(XBAND) / 2
CS = sum(XSET) / 2
VX = (XR + XEND) / 2

DY, GAP = 0.315, 0.18
YMID, YTOP = GAP / 2, GAP / 2 + 0.66   # same padding above the first row as between groups
YH = (YMID + YTOP) / 2
ybot = -(3 * 3 * DY + 2 * GAP) - GAP / 2   # and below the last row

L = []
A = L.append
A(r'''\documentclass[tikz,border={1pt 1pt 1pt 0pt}]{standalone}% no border above, so the top rule is the top edge (like a booktabs table)
\usepackage[T1]{fontenc}
\usepackage{mathptmx}
\usetikzlibrary{arrows.meta}
\definecolor{ink}{HTML}{222222}
\definecolor{hdr}{HTML}{F5F5F5}
\definecolor{band}{HTML}{27674B}
\definecolor{qr}{HTML}{93979C}% interval colour
\definecolor{qrdot}{HTML}{5F6368}% darker solid dot for QR-LightGBM
\definecolor{cal}{HTML}{E27924}
\definecolor{hit}{HTML}{2F7480}% dark teal: reaches the target (teal = at or above 80% in Tables 4 and 6)
\begin{document}
\begin{tikzpicture}[font=\footnotesize, text=ink]''')

# header background and rules
A(r'\draw[ink, line width=0.8pt] (0,%.3f) -- (%.3f,%.3f);' % (YTOP, XEND, YTOP))
A(r'\draw[ink, line width=0.45pt] (0,%.3f) -- (%.3f,%.3f);' % (YMID, XEND, YMID))
A(r'\draw[ink, line width=0.8pt] (0,%.3f) -- (%.3f,%.3f);' % (ybot, XEND, ybot))
for xv in (XL, XR):
    A(r'\draw[ink, line width=0.35pt] (%.3f,%.3f) -- (%.3f,%.3f);' % (xv, ybot, xv, YTOP))
# headers
A(r'\node[font=\footnotesize\bfseries, inner sep=0pt] at (%.3f,%.3f) {Band};' % (CB, YH))
A(r'\node[font=\footnotesize\bfseries, inner sep=0pt] at (%.3f,%.3f) {Setting};' % (CS, YH))
A(r'\node[font=\footnotesize, inner sep=0pt, align=center] at (%.3f,%.3f) {\textsc{\textbf{CalRange}}\\[0.5pt]Cov.\ (\%%)};' % (VX, YH - 0.03))
xt = x(80)
A(r'\node[font=\fontsize{6}{7}\selectfont\bfseries, inner sep=0pt] at (%.3f,%.3f) {T\kern0.09em A\kern0.09em R\kern0.09em G\kern0.09em E\kern0.09em T};' % (xt, YH + 0.13))
A(r'\node[font=\small\bfseries, inner sep=0pt] at (%.3f,%.3f) {80\%%};' % (xt, YH - 0.11))
# 80 % reference line through the plotting area
A(r'\draw[ink, line width=0.5pt, dash pattern=on 2.2pt off 1.6pt] (%.3f,%.3f) -- (%.3f,%.3f);' % (xt, ybot, xt, YMID))

ys = {}
for g, (bk, sym) in enumerate(bands):
    gtop = -g * (3 * DY + GAP)
    gbot = gtop - 3 * DY
    if g:
        ysep = gtop + GAP / 2
        A(r'\draw[ink, line width=0.3pt] (0,%.3f) -- (%.3f,%.3f);' % (ysep, XEND, ysep))
    A(r'\node[font=\footnotesize\bfseries, text=band, inner sep=0pt] at (%.3f,%.3f) {%s};' % (CB, (gtop + gbot) / 2, sym))
    for r_, (rk, rname) in enumerate(runs):
        y = gtop - (r_ + 0.5) * DY
        ys[(bk, rk)] = y
        A(r'\node[font=\footnotesize, inner sep=0pt, anchor=base] at (%.3f,%.3f) {%s};' % (CS, y - 0.075, rname))

hits = []
for (bk, rk), y in ys.items():
    q, qlo, qhi = D[(rk, bk, 'qr')]
    c, clo, chi = D[(rk, bk, 'cal')]
    # 95 % intervals: one geometry for both methods (thin, semi-transparent, rounded ends)
    A(r'\draw[qr, opacity=0.38, line width=1.9pt, line cap=round] (%.3f,%.3f) -- (%.3f,%.3f);' % (x(qlo), y, x(qhi), y))
    A(r'\draw[cal, opacity=0.38, line width=1.9pt, line cap=round] (%.3f,%.3f) -- (%.3f,%.3f);' % (x(clo), y, x(chi), y))
    # calibration shift
    A(r'\draw[ink, line width=0.45pt, -{Stealth[length=2.6pt,width=2.3pt]}] (%.3f,%.3f) -- (%.3f,%.3f);' % (x(q) + 0.075, y, x(c) - 0.095, y))
    A(r'\filldraw[draw=white, fill=qrdot, line width=0.3pt] (%.3f,%.3f) circle (1.85pt);' % (x(q), y))
    A(r'\filldraw[draw=white, fill=cal, line width=0.3pt] (%.3f,%.3f) circle (1.85pt);' % (x(c), y))
    if c >= 80:
        hits.append((bk, rk, round(c, 1)))
        A(r'\node[font=\footnotesize\bfseries, text=hit, inner sep=0pt, anchor=base] at (%.3f,%.3f) {%.1f};' % (VX, y - 0.075, c))
    else:
        A(r'\node[font=\footnotesize, inner sep=0pt, anchor=base] at (%.3f,%.3f) {%.1f};' % (VX, y - 0.075, c))

# x axis: ticks hang from the bottom rule; the 80 tick is bold
for c in (20, 40, 60, 80, 100):
    A(r'\draw[ink, line width=0.4pt] (%.3f,%.3f) -- (%.3f,%.3f);' % (x(c), ybot, x(c), ybot - 0.06))
    A(r'\node[anchor=north, font=\footnotesize%s, inner sep=1.5pt] at (%.3f,%.3f) {%d};' % (r'\bfseries' if c == 80 else '', x(c), ybot - 0.06, c))
yl = ybot - 1.16
A(r'\node[inner sep=0pt, font=\footnotesize] at (%.3f,%.3f) {Coverage of test prices (\%%)};' % ((X0 + X1) / 2, (ybot - 0.43 + yl + 0.13) / 2 + 0.05))  # centred between tick labels and legend

# legend, centred under the figure
items = [(r'\filldraw[draw=white, fill=qrdot, line width=0.3pt] (%.3f,%.3f) circle (1.85pt);', r'\textsc{QR-LightGBM}', 2.62),
         (r'\filldraw[draw=white, fill=cal, line width=0.3pt] (%.3f,%.3f) circle (1.85pt);', r'\textsc{CalRange}', 2.02),
         (None, r'95\% interval', 2.15)]
total = sum(w for *_, w in items)
xc = XEND / 2 - total / 2
A(r'\begin{scope}[font=\footnotesize]')
for sym, lab, w in items:
    if sym:
        A(sym % (xc + 0.06, yl))
        A(r'\node[anchor=west, inner sep=0pt] at (%.3f,%.3f) {%s};' % (xc + 0.18, yl, lab))
    else:
        A(r'\draw[qr, opacity=0.38, line width=1.9pt, line cap=round] (%.3f,%.3f) -- (%.3f,%.3f);' % (xc + 0.04, yl, xc + 0.26, yl))
        A(r'\draw[cal, opacity=0.38, line width=1.9pt, line cap=round] (%.3f,%.3f) -- (%.3f,%.3f);' % (xc + 0.36, yl, xc + 0.58, yl))
        A(r'\node[anchor=west, inner sep=0pt] at (%.3f,%.3f) {%s};' % (xc + 0.68, yl, lab))
    xc += w
A(r'\end{scope}')
A(r'\end{tikzpicture}')
A(r'\end{document}')
open(out, 'w', encoding='utf-8', newline='\n').write('\n'.join(L) + '\n')
print('wrote', out, 'reach 80:', hits, 'value block share %.1f%%' % (100 * (XEND - XR) / XEND))
