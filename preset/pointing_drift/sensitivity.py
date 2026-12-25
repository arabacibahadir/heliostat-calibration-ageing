"""Sensitivity of the ageing result: calibration age, settings, and the weak Test B of rival_method.py.

The kinematic model is linearised around the fit of each heliostat, so thousands of fits take seconds.
"check" compares this shortcut with the published numbers of the preset test before anything else is used.

Readings fixed on 2026-12-22 before any result of the parts age, settings and fixed60 was seen:
age       The same image is predicted from images 0.5-20 days old and from images of one age window, with
          equal image counts (5 to 15) and matched mirror directions (5 degrees). D = aged error squared
          minus recent error squared, median over heliostats.
          FAST FIRST if D(90) / D(270) has a lower limit above 1/3 (equal growth of variance gives 1/3),
          STEADY if its upper limit is below 1/3, UNCLEAR otherwise.
settings  ROBUST if on the 60 test heliostats every setting keeps the ageing ratio with a lower limit above
          1.2 and fresh3/placebo3 with an upper limit below 0.85 (the limits of the preset test).
fixed60   Test B again, but every image is also predicted from the 60 latest images before it. Both models
          see the same test image, so its difficulty cancels.
          EXPLAINED if the yearly growth of (fixed - rolling) has an interval above 0 and lies above
          all trials with made-up data without ageing, NOT EXPLAINED otherwise.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import kinematics as kin
from ageing_test import MAX_TESTS, MIN_OLD, UPDATE
from pilot import ROOT
from rival_method import SIX, middle, slopes

HERE = Path(__file__).parent
WINDOWS = {30: (20, 45), 60: (45, 75), 90: (75, 120), 180: (150, 210), 270: (240, 300), 365: (335, 395)}
BASE = dict(old=180, angle=5, match=10, spread=kin.PRIOR, noise=kin.NOISE, split=0.5)
SETTINGS = {"base": {}, "old 90 days": dict(old=90), "old 270 days": dict(old=270), "match 3 degrees": dict(angle=3), "match 10 degrees": dict(angle=10),
            "at least 5 images": dict(match=5), "at least 15 images": dict(match=15), "prior spread halved": dict(spread=kin.PRIOR / 2),
            "prior spread doubled": dict(spread=kin.PRIOR * 2), "noise halved": dict(noise=kin.NOISE / 2), "noise doubled": dict(noise=kin.NOISE * 2),
            "6 free parameters": dict(spread=SIX)}
TRIALS = 20


class Heliostat:
    def __init__(self, name, g, properties):
        act = json.loads((Path(properties) / f"{name}.json").read_text())["kinematics_properties"]["actuators"]
        g = g.sort_values("time")
        self.name, self.n = name, g[["nx", "ny", "nz"]].values
        c = g[["c1", "c2"]].values.astype(float)
        self.day = g["time"].values.astype("datetime64[s]").astype(float) / 86400
        self.sun = np.radians(g[["el", "az"]].values)
        self.full = kin.fit(c, self.n, act)
        base = kin.normal(self.full, c, act)
        self.rest = kin.difference(self.n, base)
        self.jac = np.stack([(self.rest - kin.difference(self.n, kin.normal(self.full + kin.STEP * np.eye(13)[k], c, act))) / kin.STEP for k in range(13)], -1)

    def fit(self, k, spread=kin.PRIOR, noise=kin.NOISE, centre=None, rest=None):
        """Parameter shift from the full fit, same cost as kinematics.fit. The prior centre is the published geometry."""
        centre = -self.full if centre is None else centre
        r0, j = (self.rest if rest is None else rest)[k] / noise, self.jac[k] / noise * spread
        x = centre / spread
        for _ in range(8):
            size = np.linalg.norm(r0 - j @ x, axis=1)
            w = np.minimum(1, 2 / np.maximum(size, 1e-9))[:, None, None]
            a = (j * w).reshape(-1, 13)
            x = np.linalg.solve(a.T @ j.reshape(-1, 13) + np.eye(13), a.T @ r0.ravel() + centre / spread)
        return x * spread

    def error(self, x, k, rest=None):
        return np.linalg.norm((self.rest if rest is None else rest)[k] - self.jac[k] @ x, axis=-1) * 1000

    def pairs(self, first, second, angle, most=None):
        """Closest mirror directions, each image used once."""
        cosine, a, b = self.n[first] @ self.n[second].T, [], []
        for i in np.argsort(-cosine.max(1)):
            j = int(np.argmax(cosine[i]))
            if cosine[i, j] >= np.cos(np.radians(angle)):
                a.append(first[i]); b.append(second[j]); cosine[:, j] = -1
        return a[:most], b[:most]


def load():
    from replicate import records
    folders = [p for f in ("data", "data_new", "data_distance") for p in sorted((ROOT / f).glob("[A-Z][A-Z][0-9]*"))]
    first, q1 = records(folders, ROOT / "data" / "properties"), str(ROOT / "data" / "properties")
    second, q2 = pd.read_csv(HERE / "data" / "records.csv", parse_dates=["time"]), str(HERE / "data" / "properties")
    out = [("first 80", h, g, q1) for h, g in first.groupby("heliostat")]
    return out + [("AJ23" if h == "AJ23" else "test 60", h, g, q2) for h, g in second.groupby("heliostat")]


def tests_of(h, old):
    k = np.flatnonzero(h.day - h.day[0] >= old)
    return k[np.linspace(0, len(k) - 1, MAX_TESTS).astype(int)] if len(k) > MAX_TESTS else k


def settings_one(job):
    group, name, g, q, wanted = job
    h, rows = Heliostat(name, g, q), []
    for label in wanted:
        s = {**BASE, **SETTINGS[label]}
        opt, near = dict(spread=s["spread"], noise=s["noise"]), np.cos(np.radians(s["angle"]))
        for k in tests_of(h, s["old"]):
            old = np.flatnonzero(h.day <= h.day[k] - s["old"])
            recent = np.flatnonzero((h.day <= h.day[k] - 0.5) & (h.day >= h.day[k] - min(90, s["old"] - 1)))
            row = {"group": group, "heliostat": name, "setting": label}
            if min(len(recent), len(old)) >= s["match"]:
                a, b = h.pairs(recent, old, s["angle"])
                if len(a) >= s["match"]:
                    row["recent"], row["aged"] = h.error(h.fit(a, **opt), k), h.error(h.fit(b, **opt), k)
            if len(old) >= MIN_OLD:
                p = h.fit(old, **opt)
                row["static"] = h.error(p, k)
                f = np.flatnonzero((h.day <= h.day[k] - 0.5) & (h.day >= h.day[k] - 30))[-3:]
                if len(f) == 3:
                    up = dict(spread=np.minimum(UPDATE, s["spread"]), noise=s["noise"], centre=p)
                    row["fresh3"] = h.error(h.fit(f, **up), k)
                    cosine, twin = h.n[f] @ h.n[old].T, []
                    for i in range(3):
                        j = int(np.argmax(cosine[i]))
                        twin += [old[j]] if cosine[i, j] > near else []
                        cosine[:, j] = -1
                    if len(twin) == 3:
                        row["placebo3"] = h.error(h.fit(twin, **up), k)
            rows.append(row)
    return pd.DataFrame(rows)


def age_one(job):
    group, name, g, q = job
    h, rows = Heliostat(name, g, q), []
    for k in range(len(h.day)):
        gap = h.day[k] - h.day
        recent = np.flatnonzero((gap >= 0.5) & (gap < 20))
        if len(recent) < 5:
            continue
        for age, (low, high) in WINDOWS.items():
            a, b = h.pairs(recent, np.flatnonzero((gap >= low) & (gap < high)), 5, 15) if ((gap >= low) & (gap < high)).sum() >= 5 else ([], [])
            if len(a) >= 5:
                rows.append((group, name, age, h.error(h.fit(a), k), h.error(h.fit(b), k)))
    return pd.DataFrame(rows, columns=["group", "heliostat", "age", "recent", "aged"])


def fixed_one(job):
    group, name, g, q = job
    if len(g) < 100 or name == "AJ23":
        return pd.DataFrame()
    h = Heliostat(name, g, q)
    rng, out = np.random.default_rng(sum(map(ord, name))), []
    later = np.arange(80, len(h.day))
    years = (h.day[later] - h.day[59]) / 365.25
    latest = {k: np.flatnonzero(h.day <= h.day[k] - 0.5)[-60:] for k in later}
    keys = {k: v[-1] for k, v in latest.items()}
    far = np.array([np.linalg.norm(h.sun[:60] - s, axis=1).min() for s in h.sun[later]])
    far_rolling = np.array([np.linalg.norm(h.sun[latest[k]] - h.sun[k], axis=1).min() for k in later])
    for trial in range(-1, TRIALS):
        rest = h.rest if trial < 0 else h.rest[rng.permutation(len(h.day))]
        fixed = h.error(h.fit(np.arange(60), rest=rest), later, rest)
        fits = {}
        for k in later:
            if keys[k] not in fits:
                fits[keys[k]] = h.fit(latest[k], rest=rest)
        rolling = np.array([h.error(fits[keys[k]], k, rest) for k in later])
        one = np.zeros(len(later))
        cut = lambda e: slopes(e, far, years, one)[1]
        gap = np.column_stack([np.minimum(fixed, 20) - np.minimum(rolling, 20), far - far_rolling, years])
        gap = gap - gap.mean(0)
        near = (far < 0.17) & (far_rolling < 0.17) & (years > 0.5)
        out.append((group, name, trial, cut(fixed), cut(rolling), np.linalg.lstsq(gap[:, 1:], gap[:, 0], rcond=None)[0][1],
                    np.median(fixed[near]) / np.median(rolling[near]) if near.sum() >= 5 else np.nan))
    return pd.DataFrame(out, columns=["group", "heliostat", "trial", "fixed", "rolling", "difference", "near_ratio"])


def ratio(r, top, bottom, repeats=4000):
    both = r.dropna(subset=[top, bottom])
    m = both.groupby("heliostat")[[top, bottom]].median()[both.groupby("heliostat").size() >= 5]
    logs = np.log(m[top] / m[bottom]).values
    draws = np.exp(logs[np.random.default_rng(0).integers(0, len(logs), (repeats, len(logs)))].mean(1))
    return np.exp(logs.mean()), *np.percentile(draws, [2.5, 97.5]), len(logs)


def report_settings(r, labels):
    good = True
    for group in ("test 60", "first 80"):
        print(group)
        for label in labels:
            s = r[(r["group"] == group) & (r["setting"] == label)]
            a, f = ratio(s, "aged", "recent"), ratio(s, "fresh3", "placebo3")
            ok = a[1] > 1.2 and f[2] < 0.85
            good &= ok or group != "test 60"
            print(f"  {label:22s} ageing {a[0]:.2f} [{a[1]:.2f}, {a[2]:.2f}] ({a[3]} heliostats) | fresh/placebo {f[0]:.2f} [{f[1]:.2f}, {f[2]:.2f}] ({f[3]}) {'ok' if ok else 'FAILS'}")
    return good


def report_age(r):
    main = r[r["heliostat"] != "AJ23"]
    m = main.groupby(["heliostat", "age"])[["recent", "aged"]].median()[main.groupby(["heliostat", "age"]).size() >= 5]
    for age in WINDOWS:
        s, v = main[main["age"] == age], m.xs(age, level="age")
        a = ratio(s, "aged", "recent")
        parts = [ratio(s[s["group"] == g], "aged", "recent") for g in ("first 80", "test 60")]
        print(f"{age:4d} days: recent {v['recent'].median():.2f}, aged {v['aged'].median():.2f} mrad, ratio {a[0]:.2f} [{a[1]:.2f}, {a[2]:.2f}], {a[3]} heliostats, {len(s)} images"
              f" | first 80 {parts[0][0]:.2f} [{parts[0][1]:.2f}, {parts[0][2]:.2f}], test 60 {parts[1][0]:.2f} [{parts[1][1]:.2f}, {parts[1][2]:.2f}]")
    d = (m["aged"] ** 2 - m["recent"] ** 2).unstack("age")
    rng = np.random.default_rng(0)
    draws = np.array([np.nanmedian(d.values[rng.integers(0, len(d), len(d))], 0) for _ in range(4000)])
    for i, age in enumerate(d.columns):
        print(f"D({age}) = {np.nanmedian(d[age]):.2f} [{np.percentile(draws[:, i], 2.5):.2f}, {np.percentile(draws[:, i], 97.5):.2f}] mrad^2")
    i, j = list(d.columns).index(90), list(d.columns).index(270)
    low, high = np.percentile(draws[:, i] / draws[:, j], [2.5, 97.5])
    print(f"D(90) / D(270) = {np.nanmedian(d[90]) / np.nanmedian(d[270]):.2f} [{low:.2f}, {high:.2f}], equal growth gives 0.33")
    print("READING age:", "FAST FIRST" if low > 1 / 3 else "STEADY" if high < 1 / 3 else "UNCLEAR")


def report_fixed(r):
    real, fake = r[r["trial"] < 0], r[r["trial"] >= 0]
    print("heliostats", len(real))
    for column in ("fixed", "rolling", "difference", "near_ratio"):
        null = fake.groupby("trial")[column].median()
        print(f"{column:10s} real {middle(real[column])}, above {int(column == 'near_ratio')} for {(real[column].dropna() > (column == 'near_ratio')).mean():.0%} | no ageing {null.min():.2f} to {null.max():.2f}")
    low = float(middle(real["difference"]).split("[")[1].split(",")[0])
    top = fake.groupby("trial")["difference"].median().max()
    print("READING fixed60:", "EXPLAINED" if low > 0 and real["difference"].median() > top else "NOT EXPLAINED")


def main(part):
    jobs = load()
    with ProcessPoolExecutor(3 if part != "check" else 6) as pool:
        if part in ("check", "settings"):
            labels = ["base"] if part == "check" else list(SETTINGS)
            r = pd.concat(pool.map(settings_one, [(*j, labels) for j in jobs]), ignore_index=True)
            good = report_settings(r, labels)
            print("published: test 60 ageing 1.93 [1.57, 2.43], fresh/placebo 0.48 [0.40, 0.56]; first 80 ageing 2.26 [1.90, 2.74], 0.45 [0.37, 0.54]" if part == "check"
                  else f"READING settings: {'ROBUST' if good else 'NOT ROBUST'}")
        else:
            r = pd.concat(pool.map(age_one if part == "age" else fixed_one, jobs), ignore_index=True)
            (report_age if part == "age" else report_fixed)(r)
            r.to_csv(HERE / "data" / f"sensitivity_{part}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
