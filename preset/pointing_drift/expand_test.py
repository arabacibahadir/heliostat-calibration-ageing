"""Preset test on 220 new random heliostats: who ages fast, how often to calibrate.

Written on 2026-12-22 before any file of these heliostats was downloaded for this test. Developed on the
first 140 heliostats (scope_scan_matched.py, interval_dev.py).
Heliostats: all PAINT heliostats except the 134 of the first sample, the 60 of replicate.py and AJ23 are
shuffled with seed 11. The first 220 with 60 or more calibration images are taken. Records only, same
filter as replicate.py (published spot centres agree within 0.5 m).

Readings, 95 % intervals over heliostats:
T1 ageing       45-120 days, matched directions. CONFIRMED if aged/recent has a lower limit above 1.2.
T2 persistence  rank correlation of matched drift, first against second half of the images. REAL if the
                lower limit is above 0.2, ABSENT if the upper limit is below 0.2, else UNCLEAR.
T3 interval     one interval for all heliostats, replay of interval.py.
                MONTHLY IS ENOUGH if score(90 days)/score(30 days) has a lower limit above 1.05 and
                score(30 days)/score(14 days) an upper limit below 1.10 (a loss of 10 % is the
                practical limit, as in T4). Otherwise NO CLEAR RULE.
T4 individual   T ~ drift ** -0.6 from the first half, against one interval for all at equal visits, mean of
                the bases 30, 45, 60, 90 and 120 days. USEFUL if the upper limit is below 0.95, NOT USEFUL
                if the lower limit is above 0.90, else UNCLEAR. Development gave gains of 0 to 7 %.
Reported without a reading: ageing at 335-395 days, ageing at 45-120 days for heliostats with fewer than
100 images, share of images above 2 mrad per interval.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import replicate
from interval import Replay
from pilot import ROOT
from scope_scan import spearman
from scope_scan_matched import one as matched
from sensitivity import Heliostat, age_one, load, ratio

HERE = Path(__file__).parent
DATA = HERE / "data_expand"
COUNT, LEAST = 220, 60
GRID = np.unique(np.round(np.geomspace(7, 365, 40)))
BASES = (30, 45, 60, 90, 120)


def choose(pool):
    catalog = json.loads((ROOT / "data" / "catalog.json").read_text())
    names = sorted(l["href"].split("/")[-2] for l in catalog["links"] if l["rel"] == "child" and "heliostat" in l["href"])
    used = {p.stem for p in (ROOT / "data" / "collections").glob("*.json")} | set(json.loads((HERE / "data" / "chosen.json").read_text()))
    names = [n for n in names if n not in used]
    np.random.default_rng(11).shuffle(names)
    chosen, looked = [], 0
    while len(chosen) < COUNT:
        batch, looked = names[looked:looked + 48], looked + 48
        for name, coll in zip(batch, pool.map(lambda n: replicate.get(n, "collections"), batch)):
            if coll and len(replicate.item_links(coll)) >= LEAST and len(chosen) < COUNT:
                chosen.append(name)
    print("heliostats looked at", looked, "chosen", len(chosen), flush=True)
    return chosen


def download():
    start = time.time()
    replicate.DATA = DATA
    with ThreadPoolExecutor(replicate.WORKERS) as pool:
        chosen = choose(pool)
        (DATA / "chosen.json").write_text(json.dumps(chosen))
        list(pool.map(lambda n: replicate.get(n, "properties"), chosen))
        jobs = []
        for name in chosen:
            for href in replicate.item_links(replicate.get(name, "collections")):
                prefix = href.replace("-calibration-item-stac.json", "")
                jobs += [(f"{prefix}-{s}", DATA / name / f"{prefix.split('/')[-1]}-{s}") for s in
                         ("calibration-item-stac.json", "calibration-properties.json")]
        print("files", len(jobs), flush=True)
        missing = 0
        for i, r in enumerate(pool.map(lambda job: replicate.fetch(*job), jobs)):
            missing += r is None
            if i % 5000 == 0:
                print("done", i, "seconds", round(time.time() - start), flush=True)
    print("missing", missing, "seconds", round(time.time() - start), flush=True)


def replay(job):
    _, name, g, q = job
    if len(g) < 60:
        return None
    r = Replay(Heliostat(name, g, q))
    if not np.isfinite(r.drift) or r.span < 120:
        return None
    res = [r.run(t) for t in GRID]
    return r.drift, [v for v, _ in res], [np.sqrt(e.mean()) for _, e in res], [(e > 4).mean() for _, e in res]


def limits(draws):
    return np.percentile(draws, [2.5, 97.5])


def intervals(rows):
    drift = np.array([r[0] for r in rows])
    visits, score, share = (np.array([r[i] for r in rows], float) for i in (1, 2, 3))
    at = lambda t: np.abs(np.log(GRID)[None] - np.log(np.clip(np.atleast_1d(t), 7, 365))[:, None]).argmin(1)
    for t in (14, 21, 30, 45, 60, 90, 120, 180):
        k = at(t)[0]
        print(f"  every {t:3d} days: visits {visits[:, k].mean():.1f}, score {score[:, k].mean():.2f} mrad, images above 2 mrad {share[:, k].mean():.0%}")
    rng = np.random.default_rng(0)
    picks = rng.integers(0, len(rows), (2000, len(rows)))
    quotient = lambda a, b: (score[:, at(a)[0]].mean() / score[:, at(b)[0]].mean(), *limits([score[p, at(a)[0]].mean() / score[p, at(b)[0]].mean() for p in picks]))
    long, short = quotient(90, 30), quotient(30, 14)
    print("T3 score(90)/score(30) %.3f [%.3f, %.3f], score(30)/score(14) %.3f [%.3f, %.3f]:" % (*long, *short),
          "MONTHLY IS ENOUGH" if long[1] > 1.05 and short[2] < 1.10 else "NO CLEAR RULE")
    weight = (drift / np.exp(np.log(drift).mean())) ** 0.6
    own = [(np.arange(len(rows)), at(b / weight)) for b in BASES]

    def gain(p):
        v, s = visits[p].mean(0)[::-1], score[p].mean(0)[::-1]
        return np.mean([score[i, k][p].mean() / np.interp(visits[i, k][p].mean(), v, s) for i, k in own])
    low, high = limits([gain(p) for p in picks])
    print("T4 own interval against one interval %.3f [%.3f, %.3f]:" % (gain(np.arange(len(rows))), low, high),
          "USEFUL" if high < 0.95 else "NOT USEFUL" if low > 0.90 else "UNCLEAR", len(rows), "heliostats")


def decide(jobs):
    print("heliostats", len(jobs), "images", sum(len(j[2]) for j in jobs))
    few = {j[1] for j in jobs if len(j[2]) < 100}
    with ProcessPoolExecutor(6) as pool:
        age = pd.concat(pool.map(age_one, jobs), ignore_index=True)
        pairs = pd.DataFrame(pool.map(matched, jobs), columns=["name", "drift", "noise", "first", "second", "mix1", "mix2", "images"])
        rows = [r for r in pool.map(replay, jobs) if r]
    mid = age[age["age"].isin([60, 90])]
    a = ratio(mid, "aged", "recent")
    print("T1 ageing at 45-120 days %.2f [%.2f, %.2f], %d heliostats:" % a, "CONFIRMED" if a[1] > 1.2 else "NOT CONFIRMED")
    for label, s in (("20-45 days", age[age["age"] == 30]), ("335-395 days", age[age["age"] == 365]), ("45-120 days, fewer than 100 images", mid[mid["heliostat"].isin(few)])):
        if (s.groupby("heliostat").size() >= 5).sum() >= 5:
            print("   ageing at %s %.2f [%.2f, %.2f], %d heliostats" % (label, *ratio(s, "aged", "recent")))
    text = spearman(pairs["first"], pairs["second"])
    low, high = (float(x) for x in text.split("[")[1].split("]")[0].split(","))
    print("T2 persistence", text + ":", "REAL" if low > 0.2 else "ABSENT" if high < 0.2 else "UNCLEAR")
    intervals(rows)


if __name__ == "__main__":
    if "download" in sys.argv:
        download()
    elif "dry" in sys.argv:
        decide([j for j in load() if j[1] != "AJ23"])
    else:
        names = json.loads((DATA / "chosen.json").read_text())
        t = replicate.records([DATA / n for n in names], DATA / "properties")
        t.to_csv(DATA / "records.csv", index=False)
        decide([("new 220", h, g, str(DATA / "properties")) for h, g in t.groupby("heliostat")])
