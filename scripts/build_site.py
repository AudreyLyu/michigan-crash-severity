"""Write docs/ (project page, its data and figures) from the result tables and the numbers of the paper."""
import json
import re
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
T, DOCS = ROOT / "outputs" / "tables", ROOT / "docs"
ACC, MARK, GREY, INK, SOFT = "#48636f", "#a3604f", "#b4bcc0", "#2f2926", "#6b615a"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": SOFT, "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": INK, "text.color": INK, "svg.fonttype": "path"})


def save(fig, name):
    fig.tight_layout(pad=0.4)
    fig.savefig(DOCS / "img" / f"{name}.svg", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def hours():
    d = pd.read_csv(T / "24_hourly_ka.csv")
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    order = [*range(12, 24), *range(12)]
    for scope, color, label in (("Seven counties", GREY, "seven counties"), ("Detroit", ACC, "Detroit")):
        y = 100 * d[d.scope.eq(scope)].set_index("hour").share.loc[order]
        ax.plot(range(24), y.to_numpy(), color=color, lw=2.4)
        ax.text(*((6.4, 4.0) if color == ACC else (8.3, 1.7)), label, color=color if color == ACC else SOFT, ha="right" if color == ACC else "left", fontweight="bold" if color == ACC else "normal")
    ax.axvspan(9.5, 17.5, color="#eaeeef", zorder=0)
    ax.set_xticks([0, 6, 12, 18], ["noon", "6 p.m.", "midnight", "6 a.m."])
    ax.set_xlim(0, 23)
    ax.set_ylim(0)
    ax.set_ylabel("Severe crashes (%)")
    save(fig, "hours")


def darkness():
    d = pd.read_csv(T / "20_darkness_same_hour.csv").set_index(["scope", "group"])
    fig, ax = plt.subplots(figsize=(5.8, 2.7))
    rows = [("Pedestrians, seven counties", "Seven counties", "pedestrian", MARK), ("Pedestrians, Detroit", "Detroit", "pedestrian", MARK),
            ("Other crashes, seven counties", "Seven counties", "non-pedestrian", SOFT), ("Other crashes, Detroit", "Detroit", "non-pedestrian", SOFT)]
    for k, (_, scope, group, color) in enumerate(rows):
        r = d.loc[(scope, group)]
        ax.plot([r.lo, r.hi], [k, k], color=color, lw=2)
        ax.plot(r.OR, k, "o", color=color, ms=7)
        ax.text(max(r.hi, 1) * 1.05, k, f"{r.OR:.2f}", va="center", color=color, fontweight="bold")
    ax.axvline(1, color=INK, lw=0.9, ls="--")
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
    ax.minorticks_off()
    ax.set_xlim(0.5, 5)
    ax.set_yticks(range(4), [x[0] for x in rows])
    ax.set_ylim(3.6, -0.6)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Odds of a severe outcome, darkness against daylight")
    save(fig, "darkness")


def counts():
    d = pd.read_csv(T / "31_count_models.csv").query("test == 'later years'").set_index("model")
    names = [("constant", "One rate for the city"), ("road class", "Rate per road class"), ("regression", "Regression, road data"),
             ("boosting", "Boosted trees, road data"), ("own history", "The road’s own history")]
    fig, ax = plt.subplots(figsize=(5.8, 2.7))
    for k, (m, _) in enumerate(names):
        c = ACC if m == "own history" else GREY
        ax.barh(k, d.deviance[m], color=c, height=0.62)
        ax.text(d.deviance[m] + 0.03, k, f"{d.deviance[m]:.2f}", va="center", fontweight="bold" if c == ACC else "normal")
    ax.set_yticks(range(len(names)), [x[1] for x in names])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 2.5)
    ax.set_xlabel("Prediction error on 2024–2025 (Poisson deviance)")
    save(fig, "counts")


def stages(m):
    fig, ax = plt.subplots(figsize=(5.8, 2.5))
    v = [float(m["ASFZeroRegion"]), float(m["ASFOneRegion"]), 100.0]
    for k, x in enumerate(v):
        ax.barh(k, 100, color="#eaeeef", height=0.6)
        ax.barh(k, x, color=ACC, height=0.6)
        ax.text(x + 1.5 if x < 90 else 98, k, f"{x:.0f}%", va="center", ha="left" if x < 90 else "right", color=INK if x < 90 else "white", fontweight="bold")
    ax.set_yticks(range(3), ["Before the crash:\nroad, place, time", "At notification:\nwho, light, weather", "After investigation:\nalcohol, belts, speed"])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of the attainable skill (%)")
    save(fig, "stages")


def main():
    m = {k: v.replace("$-$", "−") for k, v in re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", (ROOT / "paper/numbers.tex").read_text())}
    m["HistoryCut"] = f"{100 * (1 - float(m['DevHistory']) / float(m['DevConstant'])):.0f}"
    page = (ROOT / "scripts/page_template.html").read_text()
    missing = {k for k in re.findall(r"\{\{(\w+)\}\}", page) if k not in m}
    if missing:
        raise KeyError(f"numbers missing for the page: {missing}")
    (DOCS / "index.html").write_text(re.sub(r"\{\{(\w+)\}\}", lambda x: m[x[1]], page))
    c = pd.read_csv(T / "14_screen_capture_curves.csv").query("scope == 'Seven counties'")
    c = c.pivot(index="budget_share_of_miles", columns="ranking", values="captured_share").mul(100).round(2)
    c = c.rename(columns={"screen order (random within category)": "screen_order", "Empirical Bayes, all crashes": "crash_history"})[["screen_order", "crash_history"]]
    c.rename_axis("share_of_miles").to_csv(DOCS / "capture_curves.csv")
    (DOCS / "data.js").write_text(f"const SCREEN = {json.dumps(c.screen_order.tolist())};\nconst HISTORY = {json.dumps(c.crash_history.tolist())};\n")
    hours(), darkness(), counts(), stages(m)
    if (ROOT / "paper/main.pdf").exists():
        shutil.copy(ROOT / "paper/main.pdf", DOCS / "paper.pdf")
    print("page written")


if __name__ == "__main__":
    main()
