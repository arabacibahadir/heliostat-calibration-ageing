"""Main results for each heliostat, written to results/*.csv. Parts run on their own:
python3 compute.py heliostats | ageing | repair | interval | pargmann | rolling
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from heliostat import GRID, SIDE, UPDATE, WORKERS, Heliostat, best_break, replay, tests_of
from records import RESULTS, jobs, raw_records
from time_tests import pargmann_one, rolling_one

WINDOWS = {30: (20, 45), 60: (45, 75), 90: (75, 120), 180: (150, 210), 270: (240, 300), 365: (335, 395)}


def ages(h, rest, side):
    """Age window, error with recent images and error with aged images for every test image."""
    for k in range(len(h.day)):
        gap = np.where(side == side[k], h.day[k] - h.day, -1)
        recent = np.flatnonzero((gap >= 0.5) & (gap < 20))
        if len(recent) < 5:
            continue
        for age, (low, high) in WINDOWS.items():
            old = np.flatnonzero((gap >= low) & (gap < high))
            a, b = h.pairs(recent, old, 5, 15) if len(old) >= 5 else ([], [])
            if len(a) >= 5:
                yield age, h.error(h.fit(a, rest=rest), k, rest), h.error(h.fit(b, rest=rest), k, rest)


def ageing_one(job):
    """Records and synthetic data without ageing (shuffled residuals, one step of 3 mrad at a random date)."""
    group, name, g, act = job
    h = Heliostat(name, g, act)
    b, index = best_break(h), np.arange(len(h.day))
    if b is None:
        return pd.DataFrame()
    rng = np.random.default_rng(sum(map(ord, name)))
    fake = h.rest[rng.permutation(len(h.day))]
    step = index >= rng.integers(SIDE, len(h.day) - SIDE)
    fake = fake + (h.jac[:, :, [5, 6]] @ (rng.normal(size=2) * 3e-3)) * step[:, None]
    cases = {"all images": (h.rest, index >= 0), "one side": (h.rest, index >= b), "synthetic step": (fake, index >= 0), "synthetic step, one side": (fake, index >= best_break(h, fake))}
    return pd.DataFrame([(group, case, name, *r) for case, (rest, side) in cases.items() for r in ages(h, rest, side)], columns=["group", "case", "heliostat", "age", "recent", "aged"])


def repair_one(job):
    """Old images are at least 180 days old (all) or 60 days old (both cases of the split comparison)."""
    group, name, g, act = job
    h, rows = Heliostat(name, g, act), []
    b, index = best_break(h), np.arange(len(h.day))
    cases = [("180 days", 180, np.zeros(len(index))), ("60 days", 60, np.zeros(len(index)))]
    cases += [("60 days, one side", 60, index >= b)] if b is not None else []
    for case, old_days, side in cases:
        for k in tests_of(h, old_days):
            gap = np.where(side == side[k], h.day[k] - h.day, -1)
            old, last = np.flatnonzero(gap >= old_days), np.flatnonzero((gap >= 0.5) & (gap <= 30))
            if len(old) < 30 or len(last) < 3:
                continue
            p, row = h.fit(old), {"group": group, "heliostat": name, "case": case}
            up = dict(spread=UPDATE, centre=p)
            row["old"] = h.error(p, k)
            for m in (1, 3, 5):
                if len(last) >= m:
                    row[f"fresh{m}"] = h.error(h.fit(last[-m:], **up), k)
            _, twin = h.pairs(last[-3:], old, 5)
            if len(twin) == 3:
                row["placebo3"] = h.error(h.fit(np.array(twin), **up), k)
            rows.append(row)
    return pd.DataFrame(rows)


def interval_one(job):
    """gap: days from the end of the first half to the last image, divided by the number of calibrations."""
    group, name, g, act = job
    g = g.sort_values("time")
    b, out = best_break(Heliostat(name, g, act)), []
    parts = {"all images": g} | ({"one side": g.iloc[:b] if b >= len(g) - b else g.iloc[b:]} if b is not None else {})
    for case, part in parts.items():
        r = replay(name, part, act)
        if r:
            span = (part["time"].iloc[-1] - part["time"].iloc[len(part) // 2 - 1]).days
            out += [(group, name, case, r[0], t, v, s, x, span / max(v, 1)) for t, v, s, x in zip(GRID, *r[1:])]
    return pd.DataFrame(out, columns=["group", "heliostat", "case", "drift", "interval", "visits", "score", "above2", "gap"])


def heliostats(every):
    """results/heliostats.csv and Supplementary Table S1."""
    from json import loads

    from records import DATA
    where, records = loads((DATA / "heliostats.json").read_text()), raw_records().groupby("heliostat").size()
    r = pd.DataFrame([(group, name, *where[name]["position"], g["distance"].median(), len(g), records[name], g["time"].min(), g["time"].max(), g["time"].dt.date.nunique()) for group, name, g, _ in every],
                     columns=["group", "heliostat", "lat", "lon", "alt", "distance", "images", "records", "first", "last", "days"])
    r.to_csv(RESULTS / "heliostats.csv", index=False)
    s = r[r["group"] != "AJ23"][["group", "heliostat", "distance", "records", "images", "first", "last"]].round({"distance": 1})
    s.assign(first=s["first"].dt.date, last=s["last"].dt.date).rename(columns={"distance": "distance_to_target_m", "images": "records_used", "first": "first_record", "last": "last_record"}).to_csv(RESULTS / "table_S1.csv", index=False)


if __name__ == "__main__":
    part, every = sys.argv[1], jobs()
    RESULTS.mkdir(exist_ok=True)
    if part == "heliostats":
        heliostats(every)
    else:
        work = {"ageing": ageing_one, "repair": repair_one, "interval": interval_one, "pargmann": pargmann_one, "rolling": rolling_one}[part]
        with ProcessPoolExecutor(WORKERS) as pool:
            pd.concat([r for r in pool.map(work, every, chunksize=4) if len(r)], ignore_index=True).to_csv(RESULTS / f"{part}.csv", index=False)
    print("done", part)
