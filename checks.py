"""Extra numbers of the text, written to results/checks.json: ageing by year of the test image, reasons for dropped
records, realised time between calibrations, and whether the drift is shared between heliostats (Section 3.2)."""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from heliostat import WORKERS, Heliostat, Replay, best_break
from records import RESULTS, jobs, raw_records
from summary import ratio

WINDOWS = {"20-45": [(20, 45)], "45-120": [(45, 75), (75, 120)]}


def one(job):
    """Same ageing test as compute.ages, but the day of the test image is kept."""
    _, name, g, act = job
    h, rows, gaps = Heliostat(name, g, act), [], []
    b, index = best_break(h), np.arange(len(h.day))
    cases = {"all images": index >= 0} | ({"one side": index >= b} if b is not None else {})
    for case, side in cases.items():
        for k in index:
            gap = np.where(side == side[k], h.day[k] - h.day, -1)
            recent = np.flatnonzero((gap >= 0.5) & (gap < 20))
            for label, parts in WINDOWS.items():
                for low, high in parts:
                    old = np.flatnonzero((gap >= low) & (gap < high))
                    if min(len(recent), len(old)) < 5:
                        continue
                    x, y = h.pairs(recent, old, 5, 15)
                    if len(x) >= 5:
                        rows.append((name, case, label, h.day[k], h.error(h.fit(x), k), h.error(h.fit(y), k)))
    if len(h.day) >= 60:
        r = Replay(h)
        if r.usable:
            for t in (7, 14, 29, 88):
                last, between = r.date[r.split - 1], []
                for d in r.days:
                    if d - last >= t:
                        between.append(d - last)
                        last = d
                gaps.append((name, t, np.median(between) if between else np.nan))
    return rows, gaps


def shifts(job):
    """Change of the error against the image of the closest mirror direction (within 2 degrees) 180 to 400 days earlier."""
    _, name, g, act = job
    h, out = Heliostat(name, g, act), []
    r, distance = h.rest * 1000, g.sort_values("time")["distance"].values
    for k in range(len(h.day)):
        old = np.flatnonzero((h.day[k] - h.day >= 180) & (h.day[k] - h.day <= 400))
        if len(old):
            c = h.n[old] @ h.n[k]
            if c.max() > np.cos(np.radians(2)):
                out.append((name, h.day[k], *(r[k] - r[old[np.argmax(c)]]), distance[0]))
    return out


def agreement(v, window=7):
    """Correlation of the change between different heliostats measured at most 7 days apart, both axes."""
    d, rng = np.clip(v[["d1", "d2"]].values, -10, 10), np.random.default_rng(0)
    hel, day = pd.factorize(v["heliostat"])[0], v["day"].values
    i, j = np.triu_indices(len(v), 1)
    ok = (np.abs(day[i] - day[j]) <= window) & (hel[i] != hel[j])
    i, j, out = i[ok], j[ok], {"pairs": int(ok.sum())}
    for k, label in enumerate(("elevation", "cross-elevation")):
        r = lambda w: (w * d[i, k] * d[j, k]).sum() / np.sqrt((w * d[i, k] ** 2).sum() * (w * d[j, k] ** 2).sum())
        draws = []
        for _ in range(300):
            c = np.bincount(rng.integers(0, hel.max() + 1, hel.max() + 1), minlength=hel.max() + 1)
            draws.append(r(c[hel[i]] * c[hel[j]]))
        out[label] = {"value": r(np.ones(len(i))), "low": np.percentile(draws, 2.5), "high": np.percentile(draws, 97.5)}
    return out


def main():
    every = jobs(aj23=False)
    with ProcessPoolExecutor(WORKERS) as pool:
        done = list(pool.map(one, every, chunksize=4))
        late = pd.DataFrame([x for r in pool.map(shifts, sorted(every, key=lambda j: j[1]), chunksize=4) for x in r], columns=["heliostat", "day", "d1", "d2", "distance"])
    r = pd.DataFrame([x for a, _ in done for x in a], columns=["heliostat", "case", "window", "day", "recent", "aged"])
    gaps = pd.DataFrame([x for _, b in done for x in b], columns=["heliostat", "interval", "gap"])
    r["year"] = pd.to_datetime(r["day"], unit="D").dt.year
    out = {"year": {}, "same heliostats": {}, "gap": gaps.groupby("interval")["gap"].median().to_dict()}
    for (case, window), t in r.groupby(["case", "window"]):
        years = {y: t[t["year"] == y] for y in (2022, 2023)}
        both = set.intersection(*(set(v.groupby("heliostat").size().loc[lambda s: s >= 5].index) for v in years.values()))
        for y, v in years.items():
            out["year"][f"{case} | {window} | {y}"] = {**ratio(v, "aged", "recent"), "share": len(v) / len(t)}
            out["same heliostats"][f"{case} | {window} | {y}"] = ratio(v[v["heliostat"].isin(both)], "aged", "recent")
    out["same week"] = agreement(late)
    size = late.assign(s=np.hypot(late["d1"], late["d2"])).groupby("heliostat")["s"].agg(["median", "size"]).query("size >= 5")["median"]
    x, y, rng = np.log(late.groupby("heliostat")["distance"].first()[size.index].values), np.log(size.values), np.random.default_rng(0)
    boot = [np.polyfit(x[k], y[k], 1)[0] for k in (rng.integers(0, len(x), len(x)) for _ in range(2000))]
    out["distance slope"] = {"value": np.polyfit(x, y, 1)[0], "low": np.percentile(boot, 2.5), "high": np.percentile(boot, 97.5), "n": len(x)}
    r = raw_records().query("heliostat != 'AJ23'")
    out["one centre missing"] = int(r[["utis_lat", "helios_lat"]].isna().any(axis=1).sum())
    (RESULTS / "checks.json").write_text(json.dumps(out, indent=1, default=float))
    for part in ("year", "same heliostats"):
        for k, v in out[part].items():
            print(part, k, "none" if v is None else "%.2f [%.2f, %.2f] n %d" % (v["value"], v["low"], v["high"], v["n"]), "share %.2f" % v["share"] if v and "share" in v else "")
    print({k: out[k] for k in ("gap", "same week", "distance slope", "one centre missing")})


if __name__ == "__main__":
    main()
