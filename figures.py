"""Figures 1 to 5 of the paper from results/, written to figures/ as PNG (600 dpi) and PDF."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from records import HERE, RESULTS

N = json.loads((RESULTS / "numbers.json").read_text())
BLUE, ORANGE, AQUA, INK, SOFT, GRID, AXIS = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MM = 1 / 25.4
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "legend.fontsize": 7.5, "pdf.fonttype": 42, "xtick.major.size": 0, "ytick.major.size": 0})


def save(fig, name):
    fig.savefig(HERE / "figures" / f"{name}.png", dpi=600)
    fig.savefig(HERE / "figures" / f"{name}.pdf")
    plt.close(fig)


def dots(ax, x, entries, color, marker, label, size=5.5):
    v, low, high = (np.array([e[k] for e in entries]) for k in ("value", "low", "high"))
    ax.errorbar(x, v, yerr=[v - low, high - v], fmt=marker, ms=size, color=color, elinewidth=1.4, mec="white", mew=0.7, label=label, zorder=3)


def figure1():
    h = pd.read_csv(RESULTS / "heliostats.csv")
    tower = (50.91339203683997, 6.387824563513243)
    east = np.radians(h["lon"] - tower[1]) * 6371000 * np.cos(np.radians(tower[0]))
    north = np.radians(h["lat"] - tower[0]) * 6371000
    fig, (a, b) = plt.subplots(1, 2, figsize=(190 * MM, 82 * MM), width_ratios=[1, 1.35], layout="constrained")
    for group, color, marker in (("development", BLUE, "o"), ("test 1", ORANGE, "s"), ("test 2", AQUA, "^")):
        k = h["group"] == group
        a.scatter(east[k], north[k], s=17, color=color, marker=marker, edgecolor="white", linewidth=0.4, label=f"{group.capitalize()} ({k.sum()})", zorder=3)
    k = h["group"] == "AJ23"
    a.scatter(east[k], north[k], s=60, facecolor="none", edgecolor=INK, linewidth=1.2, label="AJ23", zorder=4)
    a.plot(0, 0, marker="*", ms=11, color=INK, ls="none", zorder=4)
    a.annotate("Tower", (0, 0), xytext=(7, -3), textcoords="offset points", fontsize=7.5)
    a.set(xlabel="East of tower (m)", ylabel="North of tower (m)", title="(a) Heliostats", aspect="equal")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=2, handletextpad=0.2, columnspacing=1)
    b.set(xlim=(-130, 26), ylim=(-0.35, 4.9), title="(b) Tests on one image", xlabel="Days before the test image")
    b.spines["left"].set_visible(False)
    b.grid(False)
    b.set_yticks([])
    b.set_xticks([-120, -90, -60, -30, 0], ["120", "90", "60", "30", "0"])
    rng = np.random.default_rng(3)
    old, new = np.sort(rng.uniform(-118, -48, 7)), np.sort(rng.uniform(-19, -2, 7))
    rows = [(4, "Ageing: recent model", new, BLUE, "7 recent images"), (3.2, "Ageing: aged model", old, ORANGE, "7 old images, same mirror directions"),
            (2.0, "Repair: old model", old, ORANGE, "all old images"), (1.2, "Repair: fresh update", new[-3:], BLUE, "old model + 3 latest images"), (0.4, "Repair: placebo", old[[1, 3, 5]], AQUA, "old model + 3 old images, same directions")]
    for y, name, x, color, note in rows:
        b.axhline(y - 0.12, xmin=0, xmax=(0 + 130) / 156, color=AXIS, lw=0.8, zorder=1)
        b.plot(x, np.full(len(x), y - 0.12), "o", ms=5.5, color=color, mec="white", mew=0.6, zorder=3)
        b.plot(0, y - 0.12, "D", ms=6, color=INK, mec="white", mew=0.6, zorder=4)
        b.text(-129, y + 0.13, name, fontsize=7.5, color=INK, weight="bold", va="bottom")
        b.text(-1, y + 0.13, note, fontsize=7, color=SOFT, va="bottom", ha="right")
    b.text(3, 3.88, "test image", fontsize=7.5, va="center")
    save(fig, "figure1")


def figure2():
    ages = ["20-45", "45-75", "75-120", "150-210", "240-300", "335-395"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(190 * MM, 82 * MM), width_ratios=[1.45, 1], layout="constrained")
    x = np.arange(len(ages))
    get = lambda case: [N["ageing"][f"{case} | all | {q}"] for q in ages]
    dots(a, x - 0.17, get("all images"), BLUE, "o", "All images")
    dots(a, x, get("one side"), ORANGE, "s", "One side of the largest break")
    dots(a, x + 0.17, get("synthetic step, one side"), SOFT, "D", "Synthetic step without ageing, one side", 4.5)
    a.axhline(1, color=SOFT, lw=1.1, ls=(0, (6, 4)), zorder=1)
    a.set_yscale("log")
    a.set_yticks([0.8, 1, 1.5, 2, 3], ["0.8", "1", "1.5", "2", "3"])
    a.minorticks_off()
    a.set_ylim(0.72, 4.3)
    a.set_xticks(x, [f"{q.replace('-', '–')}\n{e['n']} | {o['n']}" for q, e, o in zip(ages, get("all images"), get("one side"))])
    a.grid(axis="x", visible=False)
    a.set(xlabel="Age of the calibration images (days), heliostats: all | one side", ylabel="Aged / recent error", title="(a) Error against age")
    a.legend(loc="upper left", handletextpad=0.3, borderaxespad=0.1)
    t = pd.read_csv(RESULTS / "ageing.csv")
    t = t[(t["case"] == "all images") & t["age"].isin([60, 90]) & (t["group"] != "AJ23")].groupby("heliostat")[["recent", "aged"]]
    m = t.median()[t.size() >= 5]
    lim = (0.2, 12)
    print("figure 2b, heliostats outside the axes:", ((m > lim[1]) | (m < lim[0])).any(axis=1).sum())
    b.plot(lim, lim, color=SOFT, lw=1.1, ls=(0, (6, 4)), zorder=1)
    b.scatter(m["recent"], m["aged"], s=15, color=BLUE, edgecolor="white", linewidth=0.4, zorder=3, alpha=0.85)
    b.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Error with recent images (mrad)", ylabel="Error with images 45–120 days old (mrad)", title=f"(b) {len(m)} heliostats", aspect="equal")
    b.set_xticks([0.3, 1, 3, 10], ["0.3", "1", "3", "10"])
    b.set_yticks([0.3, 1, 3, 10], ["0.3", "1", "3", "10"])
    b.minorticks_off()
    b.text(0.23, 9.6, f"aged worse: {(m['aged'] > m['recent']).mean():.0%}", fontsize=7.5, va="top")
    b.text(6.2, 5.0, "equal", fontsize=7, color=SOFT, rotation=45, ha="center", va="center")
    save(fig, "figure2")


def figure3():
    fig, a = plt.subplots(figsize=(120 * MM, 76 * MM), layout="constrained")
    kinds = [("fresh1/old", "1 fresh\nimage"), ("fresh3/old", "3 fresh\nimages"), ("fresh5/old", "5 fresh\nimages"), ("placebo3/old", "3 old images\n(placebo)")]
    x = np.arange(4)
    dots(a, x - 0.09, [N["repair"][f"60 days | all | {k}"] for k, _ in kinds], BLUE, "o", "All images")
    dots(a, x + 0.09, [N["repair"][f"60 days, one side | all | {k}"] for k, _ in kinds], ORANGE, "s", "One side of the largest break")
    a.axhline(1, color=SOFT, lw=1.1, ls=(0, (6, 4)), zorder=1)
    a.text(-0.42, 1.012, "old model without update", fontsize=7, color=SOFT)
    a.set_xticks(x, [q for _, q in kinds])
    a.set(ylim=(0.45, 1.3), xlim=(-0.45, 3.45), ylabel="Error relative to the old model")
    a.grid(axis="x", visible=False)
    a.legend(loc="upper left", ncols=2, handletextpad=0.3)
    save(fig, "figure3")


def figure4():
    fig, a = plt.subplots(figsize=(120 * MM, 76 * MM), layout="constrained")
    for case, color, name in (("all images", BLUE, "All images"), ("one side", ORANGE, "One side of the largest break")):
        e = N["interval"][f"{case} | all"]
        d = np.array([int(k) for k in e["curve"]])
        s, low, high = (np.array([c[k] for c in e["curve"].values()]) for k in ("score", "low", "high"))
        k = d <= 180
        a.fill_between(d[k], low[k], high[k], color=color, alpha=0.12, lw=0)
        a.plot(d[k], s[k], color=color, lw=1.8, label=f"{name} ({e['n']} heliostats)", ls="-" if case == "all images" else (0, (5, 1.5)))
    a.axvline(30, ymax=0.82, color=SOFT, lw=1.1, ls=(0, (6, 4)), zorder=1)
    a.text(31, 1.53, "30 days", fontsize=7.5, color=SOFT, va="bottom")
    a.set_xscale("log")
    a.set_xticks([7, 14, 30, 60, 90, 180], ["7", "14", "30", "60", "90", "180"])
    a.minorticks_off()
    a.set(xlabel="Shortest time between two calibrations (days)", ylabel="Mean RMS mirror error (mrad)", ylim=(1.5, 2.7), xlim=(6.7, 190))
    a.legend(loc="upper left")
    save(fig, "figure4")


def figure5():
    fig, (a, b) = plt.subplots(1, 2, figsize=(190 * MM, 76 * MM), layout="constrained")
    t = pd.read_csv(RESULTS / "pargmann.csv")
    t = t[(t["test"] == "A") & (t["model"] == "13 parameters")]
    v, aj = t.loc[t["group"] != "AJ23", "time"], t.loc[t["group"] == "AJ23", "time"].iloc[0]
    a.hist(np.clip(v, -1.5, 3), bins=np.arange(-1.5, 3.01, 0.125), color=BLUE, edgecolor="white", linewidth=0.8, zorder=3)
    a.axvline(0, color=AXIS, lw=0.9, zorder=2)
    top = a.get_ylim()[1]
    for x, name, y in ((aj, f"AJ23 {aj:.2f}", 0.99), (v.median(), f"median {v.median():.2f}", 0.90)):
        a.axvline(x, color=INK, lw=1.2, ls=(0, (6, 4)) if name[0] == "m" else "-", zorder=4)
        a.annotate(name, (x, top * y), xytext=(22 if name[0] == "A" else 14, 0), textcoords="offset points", fontsize=7.5, va="center", arrowprops=dict(arrowstyle="-", color=INK, lw=0.7))
    a.set(xlabel="Growth of the error with time (mrad per year)", ylabel="Heliostats", title=f"(a) Training on one image, {len(v)} heliostats")
    a.set_xticks([-1, 0, 1, 2, 3], ["−1", "0", "1", "2", "≥3"])
    a.grid(axis="x", visible=False)
    q = N["rolling"]["all"]
    names = [("fixed", "First 60\nimages"), ("rolling", "Latest 60\nimages"), ("difference", "Difference on\nthe same images")]
    dots(b, np.arange(3), [q[k] for k, _ in names], BLUE, "o", "Measured")
    for x, (k, _) in enumerate(names):
        b.fill_between([x - 0.28, x + 0.28], q[k]["null_low"], q[k]["null_high"], color=SOFT, alpha=0.3, lw=0, label="Synthetic data without ageing" if x == 0 else None)
    b.axhline(0, color=AXIS, lw=0.9, zorder=1)
    b.set_xticks(range(3), [n for _, n in names])
    b.set(xlim=(-0.5, 2.5), ylim=(-0.25, 0.65), ylabel="Growth of the error (mrad per year)", title=f"(b) Training on 60 images, {q['fixed']['n']} heliostats")
    b.grid(axis="x", visible=False)
    b.legend(loc="upper left")
    save(fig, "figure5")


if __name__ == "__main__":
    (HERE / "figures").mkdir(exist_ok=True)
    for f in (figure1, figure2, figure3, figure4, figure5):
        f()
