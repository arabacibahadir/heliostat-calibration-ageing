"""Solar One test (Mavis 1988, SAND87-8003, pages 3-64 to 3-72) repeated on the Jülich records, exploratory.

There, 95 heliostats got one bias correction and were measured again for up to 5 months without a new
correction. The spread of the errors over the field was compared between dates and did not change.
Here every day with 3 or more images is such a start: a model trained on all earlier images (30 or more) is
updated with 3 images of that day, and later images are grouped by age. "one side" keeps all images on one
side of the largest break. Reported: half the 16-84 % range of the error per axis over all heliostats (10 random
images per heliostat), relative to 1-20 days. Writes results/solar_one.json.
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from heliostat import UPDATE, WORKERS, Heliostat, best_break
from records import RESULTS, jobs

AGES = {"1-20": (1, 20), "45-75": (45, 75), "105-135": (105, 135), "135-165": (135, 165)}


def one(job):
    _, name, g, act = job
    h, rows = Heliostat(name, g, act), []
    date, b = np.floor(h.day), best_break(h)
    cases = {"all images": np.zeros(len(date))} | ({"one side": np.arange(len(date)) >= b} if b is not None else {})
    for case, side in cases.items():
        for d in np.unique(date):
            k = np.flatnonzero(date == d)[:3]
            before = np.flatnonzero((date < d) & (side == side[k[0]]))
            if len(k) < 3 or len(before) < 30 or len(set(side[k])) > 1:
                continue
            x = h.fit(k, spread=UPDATE, centre=h.fit(before))
            for age, (low, high) in AGES.items():
                t = np.flatnonzero((h.day - d >= low) & (h.day - d < high) & (side == side[k[0]]))
                rows += [(name, case, age, *v) for v in (h.rest[t] - h.jac[t] @ x) * 1000]
    return pd.DataFrame(rows, columns=["heliostat", "case", "age", "el", "xel"])


def main():
    with ProcessPoolExecutor(WORKERS) as pool:
        r = pd.concat(pool.map(one, jobs(aj23=False)), ignore_index=True)
    half, rng, out = lambda v: np.diff(np.percentile(v, [16, 84]))[0] / 2, np.random.default_rng(0), {}
    for (case, age), _ in r.groupby(["case", "age"]):
        if age == "1-20":
            continue
        t = r[r["case"] == case]
        names = sorted(set(t.loc[t["age"] == age, "heliostat"]) & set(t.loc[t["age"] == "1-20", "heliostat"]))
        for axis in ("el", "xel"):
            part = {a: {h: v.values for h, v in t[t["age"] == a].groupby("heliostat")[axis]} for a in ("1-20", age)}
            pick = lambda a, who: np.concatenate([rng.choice(part[a][h], 10) for h in who])
            draws = np.array([[half(pick(age, who)), half(pick("1-20", who))] for who in (rng.choice(names, len(names)) for _ in range(1000))])
            q = draws[:, 0] / draws[:, 1]
            out[f"{case} | {age} | {axis}"] = {"n": len(names), "late": np.median(draws[:, 0]), "early": np.median(draws[:, 1]), "value": np.median(q), "low": np.percentile(q, 2.5), "high": np.percentile(q, 97.5)}
    (RESULTS / "solar_one.json").write_text(json.dumps(out, indent=1, default=float))
    for k, e in out.items():
        print(k, "n %d, %.2f to %.2f mrad, ratio %.2f [%.2f, %.2f]" % (e["n"], e["early"], e["late"], e["value"], e["low"], e["high"]))


if __name__ == "__main__":
    main()
