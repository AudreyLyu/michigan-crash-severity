"""Schematic figures (no data): Figure 1 (the three questions) and Figure 2 (study overview).

Style:
  Comic Sans text; one dotted outer frame with dotted section dividers; section titles "A. ..." on grey tabs;
  navy dashed component boxes named underneath; small dotted-border list items with an icon each;
  rounded blue token squares, salmon trapezoids for models and products, a yellow box with a dark border for the
  decision; black text on pastel fills; thick dark arrows.
Colour meaning (same as the data figures): salmon/red = the product as used and where it fails; blue = the fix;
yellow = the decision; grey = context.
All coordinates are inches on an isotropic canvas, so circles and icons are never stretched.
Usage: python analysis/make_schematics.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.transforms import ScaledTranslation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as mf  # noqa: E402  (colours, save, even-spacing text helper)

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Comic Sans MS", "DejaVu Sans"]})

P, TEXT, save, txt = mf.P, mf.TEXT, mf.save, mf.txt
RED, BLUE, GREY = P["red"], P["blue"], P["grey"]
K = "#222222"                                        # text
LINE = "#333333"                                     # solid box borders
DASH = "#2E3A4F"                                     # dashed component boxes
ARROW = "#555555"
TABBG = "#ECF0F3"
TOK_L, TOK_M, TOK_D, TOK_G = "#A9DCF6", "#3DB0EC", "#0B6FB0", "#CFCFCF"
SAL, SAL_L = "#EDB59B", "#F9DCCF"
BLU_L = "#D3EDFB"
YEL = "#FFE680"
MUTED = "#555555"
ROAD, STREET, MAPBG, NIGHT = "#A9A9A9", "#DADADA", "#F4F4F1", "#E3E8F0"


# --------------------------------------------------------------------------------------------- canvas and layout
def canvas(h):
    fig = plt.figure(figsize=(TEXT, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, TEXT); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def rbox(ax, x, y, w, h, fc="none", ec=LINE, lw=0.8, ls="-", r=0.03, z=2, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                ls=ls, zorder=z, **kw))


def dotted(ax, xs, ys):
    ax.plot(xs, ys, color="#444444", lw=0.8, ls=(0, (1, 1.5)), zorder=1, solid_capstyle="round")


def frame(ax, x0, y0, x1, y1):
    rbox(ax, x0, y0, x1 - x0, y1 - y0, ec="#444444", lw=0.8, ls=(0, (1, 1.5)), r=0.05, z=1)


def group(ax, x, y, w, h, label=None, fs=6.0):
    """Navy dashed component box; its name sits underneath."""
    rbox(ax, x, y, w, h, ec=DASH, lw=0.85, ls=(0, (3.2, 1.8)), r=0.04, z=1)
    if label:
        txt(ax, x + w / 2, y - 0.085, label, fontsize=fs, ha="center", va="center", color=K)


def _bb(ax, t):
    return t.get_window_extent(renderer=ax.figure.canvas.get_renderer()).transformed(ax.transData.inverted())


def tab(ax, x, ytop, letter, title, fs=6.8, h=0.19):
    """Section title "A. Title" on a grey tab hanging from ytop at left edge x."""
    y = ytop - h / 2
    t1 = ax.text(x + 0.06, y, f"{letter}.", fontsize=fs, fontweight="bold", va="center_baseline", color=K, zorder=4)
    t2 = ax.text(_bb(ax, t1).x1 + 0.04, y, title, fontsize=fs, va="center_baseline", color=K, zorder=4)
    ax.add_patch(Rectangle((x, ytop - h), _bb(ax, t2).x1 - x + 0.07, h, fc=TABBG, ec="none", zorder=3))


def chip(ax, x, y, parts, fc, ec=LINE, fs=5.8, h=0.16, align="left", lw=0.8, r=0.025):
    """Box around one line of text with mixed weights; x is the left (or right) edge, y the centre."""
    ts, widths = [], []
    for s, w in parts:
        t = ax.text(0, y, s, fontsize=fs, fontweight=w, va="center_baseline", ha="left", color=K, zorder=5)
        ts.append(t); widths.append(_bb(ax, t).width)
    gap = 0.03
    total = sum(widths) + gap * (len(ts) - 1) + 0.12
    x0 = {"left": x, "right": x - total, "center": x - total / 2}[align]
    cx = x0 + 0.06
    for t, w in zip(ts, widths):
        t.set_x(cx); cx += w + gap
    rbox(ax, x0, y - h / 2, total, h, fc=fc, ec=ec, lw=lw, r=r, z=4)
    return x0, x0 + total


def arrow(ax, p0, p1, c=ARROW, lw=1.4, hl=0.5, hw=0.3, ms=8, z=6, ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=f"-|>,head_length={hl},head_width={hw}", color=c, lw=lw, ls=ls,
                                 mutation_scale=ms, zorder=z, shrinkA=0, shrinkB=0, clip_on=False))


def trapezoid(ax, cx, ytop, ybot, wtop, wbot, label, fs=6.0, fc=SAL):
    ax.add_patch(Polygon([[cx - wtop / 2, ytop], [cx + wtop / 2, ytop], [cx + wbot / 2, ybot], [cx - wbot / 2, ybot]],
                         closed=True, fc=fc, ec="none", zorder=3))
    txt(ax, cx, (ytop + ybot) / 2, label, fontsize=fs, ha="center", va="center", color=K, zorder=4)


def badge(ax, x, y, kind, r=0.04):
    """Round badge drawn in inches: 'pass' (grey tick), 'fail' (red cross), 'fix' (blue arrow)."""
    tr = ax.figure.dpi_scale_trans + ScaledTranslation(x, y, ax.transData)
    col = {"pass": GREY, "fail": RED, "fix": BLUE}[kind]
    kw = dict(transform=tr, clip_on=False)
    ax.add_patch(Circle((0, 0), r, fc=col, ec="none", zorder=8, **kw))
    line = dict(color="white", lw=1.05, solid_capstyle="round", solid_joinstyle="round", zorder=9, **kw)
    u = r / 0.047
    if kind == "pass":
        ax.plot([-0.021 * u, -0.006 * u, 0.022 * u], [0.000 * u, -0.015 * u, 0.016 * u], **line)
    elif kind == "fail":
        d = 0.0155 * u
        ax.plot([-d, d], [-d, d], **line); ax.plot([-d, d], [d, -d], **line)
    else:
        ax.plot([-0.022 * u, 0.006 * u], [0, 0], **line)
        ax.add_patch(Polygon([[0.025 * u, 0], [0.004 * u, 0.017 * u], [0.004 * u, -0.017 * u]], closed=True,
                             fc="white", ec="white", lw=0.5, joinstyle="round", zorder=9, **kw))


def items(ax, x, w, ys, rows, fs=5.5, h=0.135):
    """Dotted-border list items, each with a badge icon (the example's embedder list)."""
    fill = {"pass": "white", "fail": SAL_L, "fix": BLU_L}
    for y, (kind, text) in zip(ys, rows):
        rbox(ax, x, y - h / 2, w, h, fc=fill[kind], ec="#8A8A8A", lw=0.6, ls=(0, (1, 1.2)), r=0.02, z=3)
        badge(ax, x + 0.085, y, kind)
        txt(ax, x + 0.16, y, text, fontsize=fs, va="center", color=K, zorder=5)


def token(ax, x, y, fc, s=0.06):
    rbox(ax, x - s / 2, y - s / 2, s, s, fc=fc, ec="none", r=0.012, z=4)


# icons for list items and check names
def icon_bars(ax, x, y, s=0.085):
    for k, (hgt, c) in enumerate([(0.35, TOK_M), (0.65, TOK_M), (1.0, TOK_D)]):
        ax.add_patch(Rectangle((x - s / 2 + k * 0.36 * s, y - s / 2), 0.26 * s, hgt * s, fc=c, ec="none", zorder=6))
    ax.plot([x - s / 2 - 0.005, x + s / 2 + 0.005], [y - s / 2, y - s / 2], color=K, lw=0.6, zorder=6)


def icon_split(ax, x, y, s=0.085):
    ax.add_patch(Circle((x - 0.24 * s, y), 0.2 * s, fc=SAL, ec="none", zorder=6))
    ax.add_patch(Circle((x + 0.24 * s, y), 0.2 * s, fc=TOK_M, ec="none", zorder=6))
    ax.plot([x, x], [y - 0.5 * s, y + 0.5 * s], color=K, lw=0.6, zorder=6)


def icon_clock(ax, x, y, s=0.085):
    ax.add_patch(Circle((x, y), 0.45 * s, fc="white", ec=TOK_M, lw=0.9, zorder=6))
    ax.plot([x, x], [y, y + 0.3 * s], color=K, lw=0.6, zorder=7)
    ax.plot([x, x + 0.22 * s], [y, y], color=K, lw=0.6, zorder=7)


# pictograms
def car(ax, x, y, horiz=True, c="#5E5E5E", L=0.058, W=0.027):
    w, h = (L, W) if horiz else (W, L)
    rbox(ax, x - w / 2, y - h / 2, w, h, fc=c, ec="none", r=0.008, z=5, lw=0)


def severe(ax, x, y, s=17, z=7):
    ax.scatter([x], [y], marker="*", s=s, color=RED, edgecolors="white", linewidths=0.35, zorder=z)


def minor(ax, x, y, s=5, z=6):
    ax.scatter([x], [y], marker="o", s=s, color="#9A9A9A", edgecolors="white", linewidths=0.25, zorder=z)


def tree(ax, x, y, h=0.12):
    ax.add_patch(Polygon([[x - 0.035, y + 0.022], [x + 0.035, y + 0.022], [x, y + h]], fc="#9DB59A", ec="none", zorder=3))
    ax.add_patch(Rectangle((x - 0.006, y), 0.012, 0.022, fc="#8A7A66", ec="none", zorder=3))


def building(ax, x, y, w, h):
    ax.add_patch(Rectangle((x, y), w, h, fc="#CDD3DB", ec="none", zorder=2))
    for i in range(int((w - 0.015) / 0.05)):
        for j in range(int((h - 0.025) / 0.06)):
            ax.add_patch(Rectangle((x + 0.02 + i * 0.05, y + 0.03 + j * 0.06), 0.022, 0.028, fc="#F5E3A0", ec="none",
                                   zorder=3))


def lamp(ax, x, y, h=0.2):
    ax.plot([x, x], [y, y + h], color="#6D6D6D", lw=0.8, zorder=4)
    ax.plot([x, x + 0.055], [y + h, y + h], color="#6D6D6D", lw=0.8, zorder=4)
    ax.add_patch(Polygon([[x + 0.03, y + h], [x + 0.08, y + h], [x + 0.055, y + h - 0.028]], fc="#F2C94C", ec="none",
                         zorder=5))
    ax.add_patch(Polygon([[x + 0.055, y + h - 0.028], [x - 0.03, y + 0.008], [x + 0.14, y + 0.008]], fc="#FFF1BF",
                         ec="none", alpha=0.85, zorder=1.5))


def person(ax, x, y, h=0.17, c=K):
    s = h / 1.75
    ax.add_patch(Circle((x, y + 1.55 * s), 0.2 * s, fc=c, ec="none", zorder=6))
    ax.plot([x, x], [y + 0.7 * s, y + 1.35 * s], color=c, lw=1.1, solid_capstyle="round", zorder=6)
    ax.plot([x - 0.3 * s, x, x + 0.3 * s], [y + 1.0 * s, y + 1.25 * s, y + 1.0 * s], color=c, lw=0.8, zorder=6)
    ax.plot([x - 0.25 * s, x, x + 0.28 * s], [y, y + 0.7 * s, y], color=c, lw=0.9, zorder=6)


def deer(ax, x, y, s=0.085, c="#7A5C3E"):
    ax.add_patch(Ellipse((x, y + 0.82 * s), 1.25 * s, 0.5 * s, fc=c, ec="none", zorder=6))
    ax.plot([x + 0.48 * s, x + 0.72 * s], [y + 0.95 * s, y + 1.45 * s], color=c, lw=1.5, solid_capstyle="round", zorder=6)
    ax.add_patch(Ellipse((x + 0.86 * s, y + 1.52 * s), 0.4 * s, 0.22 * s, angle=-15, fc=c, ec="none", zorder=6))
    for dx in (-0.45, -0.3, 0.3, 0.45):
        ax.plot([x + dx * s, x + dx * s], [y + 0.65 * s, y], color=c, lw=0.8, zorder=6)
    ax.plot([x + 0.7 * s, x + 0.6 * s, x + 0.48 * s], [y + 1.62 * s, y + 2.0 * s, y + 2.12 * s], color=c, lw=0.6, zorder=6)
    ax.plot([x + 0.63 * s, x + 0.82 * s], [y + 1.88 * s, y + 2.08 * s], color=c, lw=0.6, zorder=6)


def moon(ax, x, y, r=0.034, bg=NIGHT):
    ax.add_patch(Circle((x, y), r, fc="#F2C94C", ec="none", zorder=3))
    ax.add_patch(Circle((x + 0.42 * r, y + 0.25 * r), r * 0.86, fc=bg, ec="none", zorder=4))


# --------------------------------------------------------------------------------------------- Figure 1
SW = (TEXT - 0.06) / 3                                   # section width (three equal sections)


def section_axes(fig, k, H):
    """Axes over section k whose local x runs from 0.03 to 0.03 + SW (the same inches as section 0)."""
    a = fig.add_axes([(0.03 + k * SW - 0.03) / TEXT, 0, (SW + 0.03) / TEXT, 1])
    a.set_xlim(0.0, SW + 0.03); a.set_ylim(0, H); a.axis("off")
    return a


def panel_night(ax, gy0, gh, gx=0.10, gw=2.18):
    group(ax, gx, gy0, gw, gh, "Night crashes from two mechanisms")
    cy0, ch, cw = 1.37, 0.435, 1.035
    lx, rx = gx + 0.04, gx + gw - 0.04 - cw
    for cx0 in (lx, rx):
        rbox(ax, cx0, cy0, cw, ch, fc=NIGHT, ec="none", r=0.03, z=0.5, lw=0)
    lc, rc = lx + cw / 2, rx + cw / 2
    txt(ax, lc, 1.745, "rural, unlit", fontsize=5.6, fontweight="bold", ha="center", va="center", color=K)
    txt(ax, lc, 1.655, "deer: many, rarely severe", fontsize=4.9, ha="center", va="center", color=MUTED)
    moon(ax, lx + cw - 0.07, 1.745)
    ax.plot([lx + 0.04, lx + cw - 0.04], [1.415, 1.415], color=ROAD, lw=2.2, zorder=2, solid_capstyle="butt")
    for dx in (0.1, 0.18, 0.85, 0.93):
        tree(ax, lx + dx, 1.43)
    deer(ax, lc, 1.43, s=0.077)
    for dx, dy in [(-0.2, -0.025), (-0.11, 0.015), (0.12, -0.03), (0.2, 0.015), (-0.3, -0.035), (0.31, -0.025)]:
        minor(ax, lc + dx, 1.415 + dy)
    txt(ax, rc, 1.745, "urban, lit", fontsize=5.6, fontweight="bold", ha="center", va="center", color=K)
    txt(ax, rc, 1.655, "pedestrians: fewer, severe", fontsize=4.9, ha="center", va="center", color=MUTED)
    ax.plot([rx + 0.04, rx + cw - 0.04], [1.415, 1.415], color=ROAD, lw=2.2, zorder=2, solid_capstyle="butt")
    building(ax, rx + 0.05, 1.43, 0.13, 0.15); building(ax, rx + cw - 0.18, 1.43, 0.13, 0.18)
    lamp(ax, rx + 0.3, 1.42, h=0.15)
    person(ax, rc + 0.12, 1.42)
    severe(ax, rc - 0.02, 1.405); severe(ax, rc + 0.24, 1.41)
    tx, ty0, ty1 = gx + 0.55, 1.27, 1.065                  # pooled-model trapezoid
    trapezoid(ax, tx, ty0, ty1, 0.86, 0.5, "Pooled model", fs=5.6)
    arrow(ax, (lc - 0.02, cy0 - 0.01), (tx - 0.04, ty0 + 0.005), lw=1.2)
    arrow(ax, (rx + 0.1, cy0 - 0.01), (tx + 0.3, ty0 + 0.005), lw=1.2)
    arrow(ax, (tx + 0.33, 1.165), (tx + 0.5, 1.165), lw=1.2)
    chip(ax, tx + 0.52, 1.165, [("unlit darkness looks safer", "normal")], fc=SAL_L, fs=5.1, h=0.14)
    chip(ax, gx + gw / 2, 0.82, [("same hour, by road user:", "normal"), ("worse for pedestrians", "bold")],
         fc=BLU_L, fs=5.1, h=0.14, align="center")


def panel_roads(ax, gy0, gh, gx=0.10, gw=2.18):
    group(ax, gx, gy0, gw, gh, "Road-diet candidates vs. where crashes are")
    x0, x1, y0, y1 = gx + 0.04, gx + gw - 0.04, gy0 + 0.04, gy0 + gh - 0.04
    rbox(ax, x0, y0, x1 - x0, y1 - y0, fc=MAPBG, ec="none", r=0.03, z=0, lw=0)
    for xx in (0.45, 0.95, 2.02):
        ax.plot([xx, xx], [y0, y1], color=STREET, lw=0.55, zorder=1)
    for yy in (0.84, 1.62):
        ax.plot([x0, x1], [yy, yy], color=STREET, lw=0.55, zorder=1)
    ax.add_patch(Rectangle((x0, 1.315), x1 - x0, 0.09, fc=ROAD, ec="none", zorder=2))
    ax.add_patch(Rectangle((1.485, y0), 0.09, y1 - y0, fc=ROAD, ec="none", zorder=2))
    ax.plot([x0, x1], [1.36, 1.36], color="white", lw=0.4, ls=(0, (3, 3)), zorder=3)
    ax.plot([1.53, 1.53], [y0, y1], color="white", lw=0.4, ls=(0, (3, 3)), zorder=3)
    rs = np.random.default_rng(3)
    for xx in np.linspace(0.2, 2.18, 14):
        if abs(xx - 1.53) > 0.08:
            car(ax, xx + rs.uniform(-0.02, 0.02), 1.34 if rs.random() < 0.5 else 1.38)
    for yy in np.linspace(0.82, 1.76, 8):
        if abs(yy - 1.36) > 0.08:
            car(ax, 1.51 if rs.random() < 0.5 else 1.55, yy + rs.uniform(-0.015, 0.015), horiz=False)
    ax.add_patch(Rectangle((x0, 0.935), 1.485 - x0, 0.09, fc=ROAD, ec="none", zorder=2))
    ax.plot([x0, 1.485], [0.98, 0.98], color="white", lw=0.4, ls=(0, (3, 3)), zorder=3)
    car(ax, 0.5, 0.96); car(ax, 1.15, 1.0)
    rbox(ax, x0, 0.915, 1.485 - x0 - 0.015, 0.13, fc=SAL, ec=RED, lw=0.6, r=0.015, z=3.5, alpha=0.6)
    need = [(1.0, 1.29), (1.46, 1.29), (1.46, 1.08), (1.60, 1.08), (1.60, 1.29), (2.06, 1.29), (2.06, 1.43),
            (1.60, 1.43), (1.60, 1.74), (1.46, 1.74), (1.46, 1.43), (1.0, 1.43)]
    ax.add_patch(Polygon(need, closed=True, fc=TOK_L, ec=BLUE, lw=0.6, alpha=0.65, joinstyle="round", zorder=3.5))
    for (x, y) in [(1.08, 1.39), (1.25, 1.33), (1.40, 1.40), (1.68, 1.33), (1.83, 1.39), (1.96, 1.32), (1.55, 1.55),
                   (1.52, 1.68), (1.55, 1.18), (0.42, 1.38), (0.72, 1.33)]:
        severe(ax, x, y)
    severe(ax, 0.8, 0.99)
    txt(ax, 0.18, 1.165, "screen's first choice:\nspare capacity, low traffic", fontsize=5.2, color=RED, va="center",
        zorder=9)
    txt(ax, 1.655, 1.0, "ranked by\ncrash history", fontsize=5.0, color=BLUE, va="center", zorder=9)
    severe(ax, 0.2, 1.725, s=20)
    txt(ax, 0.255, 1.725, "future fatal/serious crash", fontsize=5.0, color=K, va="center", zorder=9,
        bbox=dict(boxstyle="square,pad=0.05", fc=MAPBG, ec="none"))


def panel_prediction(ax, gy0, gh, gx=0.10, gw=2.18):
    group(ax, gx, gy0, gw, gh, "Ranking skill over time (1 square = 10%)")
    cxs = [gx + 0.37, gx + 1.09, gx + 1.81]
    phases = [("T0", "before the crash", "road, place,\ntime of day", "planning"),
              ("T1", "at notification", "+ who is involved,\nlight, weather", "triage"),
              ("T2", "after investigation", "+ alcohol, speed,\nbelt use", "explanation")]
    filled = [1, 8, 10]                                   # tenths of the attainable skill (PR-AUC), rounded
    pitch = 0.072
    for k, (cx, (tier, when, known, dec), n) in enumerate(zip(cxs, phases, filled)):
        txt(ax, cx, 1.775, tier, fontsize=5.9, fontweight="bold", ha="center", va="center", color=K)
        txt(ax, cx, 1.69, when, fontsize=4.9, ha="center", va="center", color=K)
        txt(ax, cx, 1.555, known, fontsize=4.6, ha="center", va="center", color=MUTED, linespacing=1.15)
        for i in range(10):
            row, col = divmod(i, 2)
            fc = (SAL if k == 0 else TOK_M) if i < n else TOK_G
            token(ax, cx + (col - 0.5) * pitch, 1.1 + row * pitch, fc)
        ax.plot([cx, cx], [0.94, 0.995], color=ARROW, lw=0.9, zorder=6)
        txt(ax, cx, 0.835, dec, fontsize=5.4, ha="center", va="center", color=RED if k == 0 else K,
            fontweight="bold" if k == 0 else "normal")
    arrow(ax, (gx + 0.06, 0.965), (gx + gw - 0.05, 0.965), lw=1.2)
    xc = (cxs[0] + cxs[1]) / 2
    severe(ax, xc, 0.965, s=36, z=9)
    txt(ax, xc, 1.045, "crash", fontsize=4.9, ha="center", va="center", color=RED)


def fig_motivation():
    """Figure 1: one panel per question (H1-H3 night, H4-H5 roads, prediction timing)."""
    H = 2.14
    fig, ax = canvas(H)
    xs = [0.03 + k * SW for k in range(4)]
    top = H - 0.03
    frame(ax, xs[0], 0.03, xs[3], top)
    for x in xs[1:3]:
        dotted(ax, [x, x], [0.03, top])
    spec = [(("A", "Night"), [("H1–H3:", "bold"), ("is night worse, and why?", "normal")], panel_night,
             [("pass", "Night crashes are more often fatal or serious"),
              ("fail", "Pooled models: deer make the dark look safe"),
              ("fix", "Darkness matters for pedestrians: light crossings")]),
            (("B", "Roads"), [("H4–H5:", "bold"), ("which roads carry crashes?", "normal")], panel_roads,
             [("pass", "Screen categories track spare capacity"),
              ("fail", "As a priority list: below random for K/A"),
              ("fix", "Choose road-diet sites by crash history")]),
            (("C", "Prediction"), [("how early can we tell?", "normal")], panel_prediction,
             [("pass", "Full-report models predict severity well"),
              ("fail", "Little of the skill exists before the crash"),
              ("fix", "Plan with location history; triage with reports")])]
    gy0, gh = 0.725, 1.12
    iy = [0.47, 0.31, 0.15]
    for k, (ttl, question, panel, rows) in enumerate(spec):
        a = section_axes(fig, k, H)
        tab(a, 0.06, top - 0.025, *ttl)
        chip(a, SW - 0.04, top - 0.12, question, fc=YEL, align="right")
        panel(a, gy0, gh)
        items(a, 0.10, 2.18, iy, rows)
    save(fig, "fig0_motivation")


# --------------------------------------------------------------------------------------------- Figure 2
def icon_moon(ax, x, y, s=0.085):
    moon(ax, x, y, r=0.42 * s, bg="white")


def icon_person(ax, x, y, s=0.085):
    person(ax, x, y - 0.5 * s, h=1.05 * s)


def icon_lanes(ax, x, y, s=0.085):
    for dx in (-0.35, 0.0, 0.35):
        ax.plot([x + dx * s, x + dx * s], [y - 0.5 * s, y + 0.5 * s], color=K if dx else TOK_M,
                lw=0.8 if dx else 0.7, ls="-" if dx else (0, (1.5, 1)), zorder=6)


def fig_framework():
    """Figure 2: study overview. Data -> question, method, result -> use; one row per question."""
    m = mf._macros()
    p1 = lambda name: m[name].split(" [")[0]                  # point estimate of a macro "x [lo, hi]"
    H = 2.24
    fig, ax = canvas(H)
    xs = [0.03, 1.36, 5.38, TEXT - 0.03]
    top = H - 0.03
    frame(ax, xs[0], 0.03, xs[3], top)
    for x in xs[1:3]:
        dotted(ax, [x, x], [0.03, top])
    for x, (L, t) in zip(xs[:3], [("A", "Data"), ("B", "Questions, Methods, Results"), ("C", "Use")]):
        tab(ax, x + 0.03, top - 0.025, L, t)
    rh, step = 0.31, 0.35
    yc = [H - 0.57 - k * step for k in range(5)]

    # A. four SEMCOG layers, linked into two analysis tables
    gx, gw = 0.11, 1.15
    gtop = yc[0] + rh / 2 + 0.02
    group(ax, gx, gtop - 0.8, gw, 0.8, "SEMCOG layers", fs=5.6)
    layer_rows = [("Crashes, 2016–2025", severe), ("Road inventory", icon_lanes),
                  ("Pavement ratings", icon_bars), ("Excess-capacity screen", icon_split)]
    for k, (label, ic) in enumerate(layer_rows):
        y = gtop - 0.12 - k * 0.18
        rbox(ax, gx + 0.04, y - 0.065, gw - 0.08, 0.13, fc="white", ec="#8A8A8A", lw=0.6, ls=(0, (1, 1.2)), r=0.02, z=3)
        if ic is severe:
            severe(ax, gx + 0.12, y, s=18, z=6)
        else:
            ic(ax, gx + 0.12, y, s=0.075)
        txt(ax, gx + 0.2, y, label, fontsize=5.0, va="center", color=K, zorder=5)
    ly0 = gtop - 0.8 - 0.3
    arrow(ax, (gx + gw / 2, gtop - 0.8 - 0.155), (gx + gw / 2, ly0 + 0.005), lw=1.2)
    trapezoid(ax, gx + gw / 2, ly0, ly0 - 0.22, 0.95, 0.6, "Linkage", fs=5.6)
    txt(ax, gx + gw / 2, ly0 - 0.38, f"{m['NCrashesMillion']}M crashes,\n{m['NCorridorSegments']} segments",
        fontsize=5.0, ha="center", va="center", color=K)
    bus = 1.43
    ax.plot([gx + gw / 2 + 0.3, bus], [ly0 - 0.11, ly0 - 0.11], color=ARROW, lw=1.3, zorder=5)
    ax.plot([bus, bus], [yc[-1], yc[0]], color=ARROW, lw=1.3, zorder=5, solid_capstyle="round")

    # B. one row per question: question, method, result
    cols = [(1.50, 1.16), (2.77, 1.20), (4.08, 1.22)]
    for (x, w), t in zip(cols, ["question", "method", "result"]):
        txt(ax, x + w / 2, yc[0] + rh / 2 + 0.095, t, fontsize=5.1, ha="center", va="center", color=MUTED)
    rows = [("H1–H2", icon_moon, "Night severity", "Are night crashes more\nsevere, and why?",
             "logit of K/A by hour;\nKHB decomposition of\nthe night vs. midday gap",
             f"night OR {p1('KHBTotalORRegion')}; Detroit {p1('KHBTotalORDetroit')};\n"
             f"recorded factors explain\n{m['KHBExplainedRegion']}% ({m['KHBExplainedDetroit']}% Detroit)",
             "night programs: impairment,\ncrash types, lighting"),
            ("H3", icon_person, "Darkness", "Worse for pedestrians\nand on unlit roads?",
             "same clock hour and\ndaylight-saving windows;\ndeer strikes indicated",
             f"pedestrians only: OR {p1('DarkPedRegion')}\n(Detroit {p1('DarkPedDetroit')}); pooled model\nreverses without deer",
             "light pedestrian crossings;\nindicate animal crashes"),
            ("H4–H5", icon_bars, "Road features", "Which features go with\nmore crashes per mile?",
             "negative binomial models\nof segment-years at\nequal volume per lane",
             f"K/A per mile: Detroit {p1('IRRDetroitKARegion')}x,\ntrunklines {p1('IRRTrunklineKARegion')}x; "
             f"poor\npavement: no link",
             "focus on Detroit arterials\nand state trunklines"),
            ("H4", icon_lanes, "Excess capacity", "Do road-diet candidates\ncarry severe crashes?",
             "rank by screen vs. crash\nhistory (EB); score on\n2021–2025 K/A crashes",
             f"screen top 10%: {m['CapScreenTenRegion']}% of K/A\n(random: 10%); EB within\n"
             f"category 1: {m['TwoStageRatioRegion']}x",
             "choose road-diet sites\nby crash history"),
            ("Pred.", icon_clock, "Prediction", "How early can severity\nbe predicted?",
             "logit and boosted trees\nby information tier;\ntest on 2024–2025",
             f"{m['ASFZeroRegion']}% of the skill before\nthe crash, {m['ASFOneRegion']}% at\nnotification",
             "plan with location history;\ntriage with crash reports")]
    group(ax, 1.47, yc[-1] - rh / 2 - 0.035, 3.865, yc[0] - yc[-1] + rh + 0.07)
    fx, fw = 5.50, 1.38
    fills = ["white", "#E6E6E6", SAL_L]
    for y, (tag, icon, topic, q, meth, res, use) in zip(yc, rows):
        arrow(ax, (bus, y), (cols[0][0] - 0.005, y), lw=1.2, hl=0.45, hw=0.27)
        for (x, w), fc in zip(cols, fills):
            rbox(ax, x, y - rh / 2, w, rh, fc=fc, ec=LINE, lw=0.75, r=0.022, z=3)
        (x1, w1), (x2, w2), (x3, w3) = cols
        x_end = chip(ax, x1 + 0.04, y + 0.085, [(tag, "bold")], fc=YEL, fs=4.7, h=0.105, lw=0.6, r=0.018)[1]
        icon(ax, x_end + 0.075, y + 0.085, s=0.075)
        ax.text(x_end + 0.14, y + 0.085, topic, fontsize=5.4, fontweight="bold", va="center_baseline", color=K, zorder=5)
        txt(ax, x1 + 0.05, y - 0.055, q, fontsize=4.9, va="center", color=K, zorder=5, linespacing=1.12)
        txt(ax, x2 + 0.05, y, meth, fontsize=4.9, va="center", color=K, zorder=5, linespacing=1.12)
        txt(ax, x3 + 0.05, y, res, fontsize=4.9, va="center", color=K, zorder=5, linespacing=1.12)
        arrow(ax, (x1 + w1 + 0.005, y), (x2 - 0.005, y), lw=1.1, hl=0.45, hw=0.27)
        arrow(ax, (x2 + w2 + 0.005, y), (x3 - 0.005, y), lw=1.1, hl=0.45, hw=0.27)
        # C. what each result is for
        rbox(ax, fx, y - rh / 2, fw, rh, fc=BLU_L, ec=LINE, lw=0.75, r=0.022, z=3)
        txt(ax, fx + 0.07, y, use, fontsize=4.9, va="center", color=K, zorder=5, linespacing=1.12)
        arrow(ax, (x3 + w3 + 0.005, y), (fx - 0.005, y), lw=1.2, hl=0.45, hw=0.27)
    save(fig, "fig1_framework")


if __name__ == "__main__":
    fig_motivation()
    fig_framework()
