"""Plotting style for Figure 3 (TikZ, generated from Python).

One place for fonts, sizes, line widths, marker sizes, colours, gridlines and export settings, in the
visual language of Figures 1 and 2 (Times text via mathptmx,
\\scriptsize ticks, bold \\footnotesize panel titles, no plotting background panels).
"""

# ---- colours (HEX) --------------------------------------------------------------------------
COLORS = {
    'ink':      '323232',   # text and axes, as in Figures 1 and 2 (RGB 50,50,50)
    'axis':     '7A828A',   # axis lines and ticks
    'grid':     'E1E6E9',   # subtle gridlines
    'slate':    '596675',   # secondary slate: median line, rug marks, secondary labels
    'cal':      'E27924',   # established CalRange orange of Figures 1 and 2 (RGB 226,121,36)
    'calsoft':  'F2A352',   # lighter CalRange orange (Figure 2 "ext"), used for interval bands
    'qr':       '93979C',   # QR-LightGBM baseline grey
    'miss':     'BA5045',   # muted red: calibrated coverage below the 80% target
    'dens':     'C2874F',   # Figure 3(a) density line (warm brown)
    'densfill': 'F6E6D5',   # Figure 3(a) density fill
    # Figure 3(b): host-size categories (neutral grey for single-listing hosts, warm sequence otherwise)
    'h1': 'D4D6D8', 'h2': 'F3E2CD', 'h3': 'E8C6A0', 'h4': 'DAAD7D', 'h5': 'C58D5E', 'h6': 'A96F46',
}

# ---- sizes ----------------------------------------------------------------------------------
FONT_BODY = r'\footnotesize'          # axis titles, group labels
FONT_TICK = r'\scriptsize'            # tick labels, annotations
FONT_PANEL = r'\footnotesize\bfseries' # panel titles "(a) ..."
LW_AXIS = 0.5                          # pt
LW_GRID = 0.4
LW_DATA = 0.8
LW_REF = 0.6                           # reference lines (median, 80% target)
DASH_REF = 'on 2.2pt off 1.6pt'
MARKER_R = 1.75                        # pt, dot radius
TICK_MAJOR, TICK_MINOR = 0.06, 0.035   # cm


def preamble(extra_libs=''):
    """Standalone TikZ preamble with every shared colour defined (export: vector PDF, Type 1 fonts)."""
    lines = [r'\documentclass[tikz,border=1pt]{standalone}',
             r'\usepackage[T1]{fontenc}',
             r'\usepackage{mathptmx}',
             r'\usetikzlibrary{arrows.meta%s}' % (',' + extra_libs if extra_libs else '')]
    lines += [r'\definecolor{%s}{HTML}{%s}' % (k, v) for k, v in COLORS.items()]
    lines += [r'\begin{document}', r'\begin{tikzpicture}[font=%s]' % FONT_BODY]
    return '\n'.join(lines)


POSTAMBLE = '\\end{tikzpicture}\n\\end{document}\n'
