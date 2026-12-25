"""Preset tests of the paper (Table 4), Table A1 and the comparison with air temperature. Writes results/preset_*.json.
python3 preset_tests.py group1 | settings | order | group2 | temperature

group1       ageing (images at least 180 days old) and repair in test group 1 with the full kinematic model
settings     the same tests with the linearised model and changed settings
order        weekly replay in test group 1: which heliostat should be calibrated first?
group2       ageing at 45-120 days, persistence of drift, common and individual intervals in test group 2
temperature  exploratory: offsets against air temperature, development group, test group 1 and AJ23

This file repeats the tests in a short form. The scripts as they were fixed before the tests, with their thresholds and
checksums, are in preset/. compute.py must have written results/ageing.csv and results/interval.csv before group2.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from math import erf

import numpy as np
import pandas as pd

import kinematics as kin
from heliostat import GRID, UPDATE, WORKERS, Heliostat, days, drift_size, tests_of
from records import RESULTS, air_temperature, jobs
from summary import ratio
from time_tests import SIX

BASE = dict(old=180, angle=5, match=10, spread=kin.PRIOR, noise=kin.NOISE)
SETTINGS = {"base": {}, "old 90 days": dict(old=90), "old 270 days": dict(old=270), "match 3 degrees": dict(angle=3), "match 10 degrees": dict(angle=10),
            "at least 5 images": dict(match=5), "at least 15 images": dict(match=15), "prior spread halved": dict(spread=kin.PRIOR / 2),
            "prior spread doubled": dict(spread=kin.PRIOR * 2), "noise halved": dict(noise=kin.NOISE / 2), "noise doubled": dict(noise=kin.NOISE * 2),
            "6 free parameters": dict(spread=SIX)}


def closest(n, first, old, angle):
    """For each image of first the closest old image, at most the given angle apart."""
    cosine, twin = n[first] @ n[old].T, []
    for i in range(len(first)):
        j = int(np.argmax(cosine[i]))
        twin += [old[j]] if cosine[i, j] > np.cos(np.radians(angle)) else []
        cosine[:, j] = -1
    return twin


class Full(Heliostat):
    """Same interface as Heliostat, but with the full kinematic model fitted only to the training images."""

    def __init__(self, name, g, act):
        g = g.sort_values("time")
        self.name, self.act, self.day = name, act, days(g["time"])
        self.n, self.c = g[["nx", "ny", "nz"]].values, g[["c1", "c2"]].values.astype(float)
        self.first = kin.fit(self.c[:30], self.n[:30], act) if len(g) >= 30 else np.zeros(13)

    def fit(self, k, spread=kin.PRIOR, noise=kin.NOISE, centre=None):
        prior = None if centre is None else (centre, spread)
        return kin.fit(self.c[k], self.n[k], self.act, self.first if centre is None else centre, prior)

    def error(self, p, k):
        return np.linalg.norm(kin.difference(self.n[[k]], kin.normal(p, self.c[[k]], self.act))) * 1000


def main_tests(h, s):
    """Ageing and repair as fixed for test group 1. s: one entry of SETTINGS."""
    s, rows = {**BASE, **s}, []
    opt = dict(spread=s["spread"], noise=s["noise"])
    for k in tests_of(h, s["old"]):
        old = np.flatnonzero(h.day <= h.day[k] - s["old"])
        recent = np.flatnonzero((h.day <= h.day[k] - 0.5) & (h.day >= h.day[k] - min(90, s["old"] - 1)))
        row = {"heliostat": h.name}
        if min(len(recent), len(old)) >= s["match"]:
            a, b = h.pairs(recent, old, s["angle"])
            if len(a) >= s["match"]:
                row["recent"], row["aged"] = h.error(h.fit(a, **opt), k), h.error(h.fit(b, **opt), k)
        if len(old) >= 30:
            p = h.fit(old, **opt)
            row["old"] = h.error(p, k)
            f = np.flatnonzero((h.day <= h.day[k] - 0.5) & (h.day >= h.day[k] - 30))[-3:]
            if len(f) == 3:
                up, twin = dict(spread=np.minimum(UPDATE, s["spread"]), noise=s["noise"], centre=p), closest(h.n, f, old, s["angle"])
                row["fresh3"] = h.error(h.fit(f, **up), k)
                if len(twin) == 3:
                    row["placebo3"] = h.error(h.fit(twin, **up), k)
        rows.append(row)
    return rows


def group1_one(job):
    return [("full model", r) for r in main_tests(Full(*job[1:]), {})]


def settings_one(job):
    h = Heliostat(*job[1:])
    return [(label, r) for label, s in SETTINGS.items() for r in main_tests(h, s)]


def group1(pool, every, one=group1_one):
    rows, out = [x for r in pool.map(one, [j for j in every if j[0] == "test 1"]) for x in r], {}
    for label in dict.fromkeys(a for a, _ in rows):
        t = pd.DataFrame([r for a, r in rows if a == label])
        out[label] = {"ageing": ratio(t, "aged", "recent"), "fresh3/placebo3": ratio(t, "fresh3", "placebo3")}
    return out


def settings(pool, every):
    return group1(pool, every, settings_one)


TRAIN, SHARE, SEEDS = 30, 0.2, 6
RECEIVER = 4.7  # m, side of a square receiver of about 22 m2, a round figure for the Jülich tower


def prepare(job):
    """Residual and derivatives at the model fitted to the first images, first image of every later week."""
    _, name, g, act = job
    g = g.sort_values("time")
    if len(g) < TRAIN + 10:
        return None
    day, c, n = days(g["time"]), g[["c1", "c2"]].values.astype(float), g[["nx", "ny", "nz"]].values
    p = kin.fit(c[:TRAIN], n[:TRAIN], act)
    e = kin.difference(n, kin.normal(p, c, act))
    jac = np.stack([(e - kin.difference(n, kin.normal(p + kin.STEP * np.eye(13)[k], c, act))) / kin.STEP for k in range(13)], -1)
    w = np.minimum(1, 2 / np.maximum(np.linalg.norm(e[:TRAIN] / kin.NOISE, axis=1), 1e-9))
    info = np.einsum("tik,til,t->kl", jac[:TRAIN], jac[:TRAIN], w) / kin.NOISE ** 2 + np.diag(1 / kin.PRIOR ** 2)
    week = ((day - 18600) // 7).astype(int)
    first = (np.arange(len(g)) >= TRAIN) & np.r_[True, week[1:] != week[:-1]]
    return {"distance": g["distance"].iloc[0], "day": day[first], "week": week[first], "e": e[first], "jac": jac[first], "start": day[TRAIN - 1], "cov": np.linalg.inv(info)}


def loss(error, distance):
    """Share of a Gaussian beam that misses a square receiver when the mirror is off by error (rad). Beam area: 7.3 m2 at
    130 m, growing with distance ** 0.34, from the measured spots. The loss without error is removed."""
    sigma = np.sqrt(7.3 * (distance / 130) ** 0.34 / (4 * np.pi))
    phi = lambda x: 0.5 * (1 + np.vectorize(erf)(x / np.sqrt(2)))
    inside = lambda m: phi((RECEIVER / 2 - m) / sigma) - phi((-RECEIVER / 2 - m) / sigma)
    return 1 - inside(2 * np.asarray(error) * distance) / inside(0.0)


class State:
    """Kalman filter on the 13 parameters. The drift rate is learned from the surprise of each update."""

    def __init__(self, h):
        self.h, self.x, self.p, self.day, self.rate, self.seen = h, np.zeros(13), h["cov"].copy(), h["start"], 1.0, 0

    def ahead(self, day):
        return self.p + np.diag(UPDATE ** 2) * self.rate * max(day - self.day, 0) / 60

    def risk(self, k):
        return np.trace(self.h["jac"][k] @ self.ahead(self.h["day"][k]) @ self.h["jac"][k].T)

    def error(self, k):
        return self.h["e"][k] - self.h["jac"][k] @ self.x

    def update(self, k):
        j, nu, p = self.h["jac"][k], self.error(k), self.ahead(self.h["day"][k])
        s = j @ p @ j.T + np.eye(2) * kin.NOISE ** 2
        surprise = nu @ np.linalg.solve(s, nu) / 2
        # running mean of the surprise, pulled to 1 as if two ordinary images had been seen
        self.rate = np.clip(self.rate * (2 + self.seen + min(surprise, 25)) / (3 + self.seen), 0.1, 30)
        self.seen = min(self.seen + 1, 6)
        if surprise > 6:  # a jump: let the filter follow it
            p = p + np.diag(UPDATE ** 2) * surprise
            s = j @ p @ j.T + np.eye(2) * kin.NOISE ** 2
        gain = p @ j.T @ np.linalg.inv(s)
        self.x, self.p, self.day = self.x + gain @ nu, p - gain @ j @ p, self.h["day"][k]


def order_one(args):
    """Light loss of every heliostat and week, scored before the update of that week."""
    field, rule, seed = args
    rng, states, where = np.random.default_rng(seed), [State(h) for h in field], {}
    for i, h in enumerate(field):
        for k, w in enumerate(h["week"]):
            where.setdefault(w, []).append((i, k))
    rows, credit = [], 0.0
    for week in sorted(where):
        items = [where[week][i] for i in rng.permutation(len(where[week]))]
        far = np.array([field[i]["distance"] for i, _ in items])
        rows += [(rule, seed, i, q) for (i, _), q in zip(items, loss(np.array([np.linalg.norm(states[i].error(k)) for i, k in items]), far) * 100)]
        credit += SHARE * len(items)
        n = int(credit)
        credit -= n
        score = {"oldest": lambda: np.array([-states[i].day for i, _ in items]),
                 "oldest far": lambda: np.array([field[i]["day"][k] - states[i].day + 1 for i, k in items]) * far ** 2,
                 "learned": lambda: np.array([states[i].risk(k) for i, k in items]) * far ** 2}[rule]()
        for q in np.argsort(-score, kind="stable")[:n]:
            states[items[q][0]].update(items[q][1])
    return rows


def order(pool, every):
    field = [x for x in pool.map(prepare, sorted((j for j in every if j[0] == "test 1"), key=lambda j: j[1])) if x and len(x["day"]) >= 5]
    rows = [x for r in pool.map(order_one, [(field, r, s) for r in ("oldest", "oldest far", "learned") for s in range(SEEDS)]) for x in r]
    m, out = pd.DataFrame(rows, columns=["rule", "seed", "h", "loss"]).groupby(["rule", "h"])["loss"].agg(["sum", "size"]), {"heliostats": len(field)}
    for a, b in (("learned", "oldest"), ("learned", "oldest far")):
        x, y = m.loc[a].reindex(m.loc[b].index).values.T, m.loc[b].values.T
        f = lambda k: (x[0][k].sum() / x[1][k].sum()) / (y[0][k].sum() / y[1][k].sum())
        rng, n = np.random.default_rng(0), x.shape[1]
        draws = [f(rng.integers(0, n, n)) for _ in range(4000)]
        out[f"{a}/{b}"] = {"value": f(np.arange(n)), "low": np.percentile(draws, 2.5), "high": np.percentile(draws, 97.5)}
    return out


def halves(job):
    """Drift in the first and second half of the images, and in two random halves."""
    group, name, g, act = job
    h = Heliostat(name, g, act)
    k, half = np.arange(len(h.day)), len(h.day) // 2
    mix = np.random.default_rng(sum(map(ord, name))).permutation(k)
    return (group, *(drift_size(h, x) for x in (k[:half], k[half:], np.sort(mix[:half]), np.sort(mix[half:]))))


def spearman(x, y, repeats=4000):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    r = lambda k: np.corrcoef(pd.Series(x[k]).rank(), pd.Series(y[k]).rank())[0, 1]
    draws = [r(k) for k in np.random.default_rng(0).integers(0, len(x), (repeats, len(x)))]
    return {"value": r(np.arange(len(x))), "low": np.percentile(draws, 2.5), "high": np.percentile(draws, 97.5), "n": len(x)}


def individual(t):
    """Intervals T ~ drift ** -0.6 against one common interval at the same mean number of calibrations."""
    visits, score = (t.pivot(index="heliostat", columns="interval", values=c).values for c in ("visits", "score"))
    drift = t.groupby("heliostat")["drift"].first().values
    weight, row = (drift / np.exp(np.log(drift).mean())) ** 0.6, np.arange(len(drift))
    at = lambda d: np.abs(np.log(GRID)[None] - np.log(np.clip(d, 7, 365))[:, None]).argmin(1)
    own = [at(b / weight) for b in (30, 45, 60, 90, 120)]

    def gain(p):
        v, s = visits[p].mean(0)[::-1], score[p].mean(0)[::-1]
        return np.mean([score[row, k][p].mean() / np.interp(visits[row, k][p].mean(), v, s) for k in own])
    draws = [gain(p) for p in np.random.default_rng(0).integers(0, len(row), (2000, len(row)))]
    return {"value": gain(row), "low": np.percentile(draws, 2.5), "high": np.percentile(draws, 97.5), "n": len(row)}


def group2(pool, every):
    d = pd.DataFrame(pool.map(halves, [j for j in every if j[1] != "AJ23"], chunksize=4), columns=["group", "first", "second", "mix1", "mix2"])
    new, out = d["group"] == "test 2", {}
    out["persistence"] = {k: spearman(v["first"], v["second"]) for k, v in (("test 2", d[new]), ("development and test 1", d[~new]), ("all", d))}
    out["persistence"]["all, random halves"] = spearman(d["mix1"], d["mix2"])
    a = pd.read_csv(RESULTS / "ageing.csv").query("group == 'test 2' and case == 'all images' and age in (60, 90)")
    i = pd.read_csv(RESULTS / "interval.csv").query("group == 'test 2' and case == 'all images'")
    return out | {"ageing 45-120 days": ratio(a, "aged", "recent"), "individual/common interval": individual(i)}


def temperature_one(job):
    """Per axis: slope in mrad per 10 K from images at most 20 days apart, and the shift after one year, for all pairs
    and for pairs with a temperature difference below 4 K."""
    h, out = Heliostat(*job[1:]), []
    a, temp = np.linalg.solve(h.jac[:, :, 5:7], h.rest[..., None])[..., 0] * 1000, air_temperature(h.day)
    i, j = np.triu_indices(len(h.day), 1)
    gap, dt = h.day[j] - h.day[i], temp[j] - temp[i]
    for axis in (0, 1):
        y = a[:, axis]
        d = np.diff(y)[np.diff(h.day) <= 2]
        noise = max(1.4826 * np.median(np.abs(d)) / np.sqrt(2), 0.05) if len(d) >= 8 else np.nan
        middle = pd.Series(y).rolling(5, center=True, min_periods=3).median().values
        y = np.where(np.abs(y - middle) > 5 * noise, middle, y)  # a single bad image is not a shift
        y = np.clip(y, np.median(y) - 15, np.median(y) + 15)
        near, year, v = (gap <= 20) & (np.abs(dt) >= 5), (gap >= 335) & (gap <= 395), np.abs(y[i] - y[j])
        same = year & (np.abs(dt) < 4)
        out.append((axis + 1, (dt[near] * np.clip(y[j] - y[i], -5, 5)[near]).sum() / (dt[near] ** 2).sum() * 10 if near.sum() >= 20 else np.nan,
                    np.sqrt(np.median(v[year & (gap < 395)] ** 2)) if (year & (gap < 395)).sum() >= 8 else np.nan, np.sqrt(np.median(v[same] ** 2)) if same.sum() >= 5 else np.nan))
    return out


def temperature(pool, every):
    t = pd.DataFrame([x for r in pool.map(temperature_one, [j for j in every if j[0] != "test 2" and len(j[2]) >= 60]) for x in r], columns=["axis", "mrad per 10 K", "shift after a year", "same, within 4 K"])
    return {f"axis {k}": {c: {"median": g[c].median(), "n": int(g[c].notna().sum())} for c in g.columns[1:]} for k, g in t.groupby("axis")}


if __name__ == "__main__":
    part = sys.argv[1]
    with ProcessPoolExecutor(WORKERS) as pool:
        result = {"group1": group1, "settings": settings, "order": order, "group2": group2, "temperature": temperature}[part](pool, jobs())
    (RESULTS / f"preset_{part}.json").write_text(json.dumps(result, indent=1, default=float))
    for k, v in result.items():
        print(k, json.dumps(v, default=float))
