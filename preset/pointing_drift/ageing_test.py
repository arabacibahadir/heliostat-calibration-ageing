"""Forward tests with the kinematic model. Every number uses only images older than the test image.

Ageing: the same test image is predicted by two models with equally many training images and matched
sun coverage. One is trained on recent images (0.5-90 days old), the other on images at least 180 days
old, chosen one by one as the closest mirror direction to each recent image (within 5 degrees).
Repair: the model trained on all images at least 180 days old is updated with the latest 1, 3 or 5
images (0.5-30 days old). The update may move zero offsets and base tilt, lengths stay nearly fixed.
Placebo: the same update with old images (180 days or more) of the same mirror directions as the 3
fresh ones. It shows how much of the gain comes from sun position and not from freshness.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import kinematics as kin
from pilot import ROOT

OLD_DAYS, MIN_MATCH, MIN_OLD, MAX_TESTS = 180, 10, 30, 40
MATCH_ANGLE = 5  # degrees between mirror directions
UPDATE = np.array([2, 2, 2, 0.3, 0.3, 2, 2, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02]) * 1e-3
FRESH = (1, 3, 5)


def size(p, counts, n, act):
    return np.linalg.norm(kin.difference(n, kin.normal(p, counts, act)), axis=1) * 1000


def heliostat(args):
    name, g, properties = args
    act = json.loads((Path(properties) / f"{name}.json").read_text())["kinematics_properties"]["actuators"]
    g = g.sort_values("time")
    day = g["time"].values.astype("datetime64[s]").astype(float) / 86400
    counts, n = g[["c1", "c2"]].values.astype(float), g[["nx", "ny", "nz"]].values
    start = kin.fit(counts[:30], n[:30], act) if len(g) >= 30 else np.zeros(13)
    rows, cache = [], {}
    tests = np.flatnonzero(day - day[0] >= OLD_DAYS)
    if len(tests) > MAX_TESTS:
        tests = tests[np.linspace(0, len(tests) - 1, MAX_TESTS).astype(int)]
    for k in tests:
        old = np.flatnonzero(day <= day[k] - OLD_DAYS)
        recent = np.flatnonzero((day <= day[k] - 0.5) & (day >= day[k] - 90))
        row = {"heliostat": name, "time": g["time"].iloc[k], "distance": g["distance"].iloc[k]}
        if len(recent) >= MIN_MATCH and len(old) >= MIN_MATCH:
            cosine, a, b = n[recent] @ n[old].T, [], []
            for i in np.argsort(-cosine.max(1)):
                j = int(np.argmax(cosine[i]))
                if cosine[i, j] < np.cos(np.radians(MATCH_ANGLE)):
                    continue
                a.append(recent[i]); b.append(old[j]); cosine[:, j] = -1
            if len(a) >= MIN_MATCH:
                row["recent"] = size(kin.fit(counts[a], n[a], act, start), counts[[k]], n[[k]], act)[0]
                row["aged"] = size(kin.fit(counts[b], n[b], act, start), counts[[k]], n[[k]], act)[0]
        if len(old) >= MIN_OLD:
            key = len(old)
            if key not in cache:
                cache[key] = kin.fit(counts[old], n[old], act, start)
            p = cache[key]
            row["static"] = size(p, counts[[k]], n[[k]], act)[0]
            last = np.flatnonzero((day <= day[k] - 0.5) & (day >= day[k] - 30))
            for m in FRESH:
                if len(last) >= m:
                    f = last[-m:]
                    row[f"fresh{m}"] = size(kin.fit(counts[f], n[f], act, p, (p, UPDATE)), counts[[k]], n[[k]], act)[0]
                    if m == 3:
                        cosine, twin = n[f] @ n[old].T, []
                        for i in range(3):
                            j = int(np.argmax(cosine[i]))
                            twin += [old[j]] if cosine[i, j] > np.cos(np.radians(MATCH_ANGLE)) else []
                            cosine[:, j] = -1
                        if len(twin) == 3:
                            row["placebo3"] = size(kin.fit(counts[twin], n[twin], act, p, (p, UPDATE)), counts[[k]], n[[k]], act)[0]
        rows.append(row)
    return pd.DataFrame(rows)


def ratio(r, top, bottom, label, repeats=4000):
    """Median over heliostats of (median error top / median error bottom), interval over heliostats."""
    both = r.dropna(subset=[top, bottom])
    counts = both.groupby("heliostat").size()
    both = both[both["heliostat"].isin(counts[counts >= 5].index)]
    m = both.groupby("heliostat")[[top, bottom]].median()
    logs = np.log(m[top] / m[bottom]).values
    rng = np.random.default_rng(0)
    draws = np.exp(logs[rng.integers(0, len(logs), (repeats, len(logs)))].mean(1))
    low, high = np.percentile(draws, [2.5, 97.5])
    print(f"{label:34s} {top} {m[top].median():.2f} / {bottom} {m[bottom].median():.2f} mrad, ratio {np.exp(logs.mean()):.2f} [{low:.2f}, {high:.2f}],"
          f" above 1 for {(logs > 0).mean():.0%} of {len(logs)} heliostats, images {len(both)}")
    return low, high


def run(t, properties):
    with ProcessPoolExecutor(6) as pool:
        r = pd.concat(pool.map(heliostat, [(h, g, str(properties)) for h, g in t.groupby("heliostat")]), ignore_index=True)
    return r


def report(r):
    ageing = ratio(r, "aged", "recent", "ageing, equal sun coverage")
    repair = {m: ratio(r, f"fresh{m}", "static", f"repair with {m} fresh image(s)") for m in FRESH}
    fresh = ratio(r, "fresh3", "placebo3", "fresh against placebo update")
    ratio(r, "placebo3", "static", "placebo against no update")
    return ageing, repair, fresh


if __name__ == "__main__":
    t = pd.read_csv(Path(__file__).parent / "counts.csv", parse_dates=["time"])
    r = run(t, ROOT / "data" / "properties")
    report(r)
    r.to_csv(Path(__file__).parent / "ageing_dev.csv", index=False)
