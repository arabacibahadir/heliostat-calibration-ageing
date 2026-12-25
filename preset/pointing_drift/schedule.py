"""Replay of weekly calibration with a limited budget: which heliostat should be calibrated first?

Each heliostat gets a kinematic model from its first 30 images. Afterwards one image per heliostat and
week is available. Every week all available heliostats are scored BEFORE any update (mirror error in
mrad), then a rule picks a fixed share of them and only their image is used to update the model.
The update is a Kalman filter on the 13 model parameters. A rule sees only images it picked before.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from math import erf
from pathlib import Path

import numpy as np
import pandas as pd

import kinematics as kin
from ageing_test import UPDATE

TRAIN = 30
RULES = ("none", "random", "oldest", "oldest far", "last error", "adaptive", "adaptive far", "oracle", "oracle loss", "all")
SIDE = 4.7  # m, side of a square receiver of about 22 m2, a round figure for the Jülich tower


def prepare(args):
    """Residual and Jacobian of every image at the model fitted to the first images."""
    name, g, properties = args
    act = json.loads((Path(properties) / f"{name}.json").read_text())["kinematics_properties"]["actuators"]
    g = g.sort_values("time")
    if len(g) < TRAIN + 10:
        return None
    day = g["time"].values.astype("datetime64[s]").astype(float) / 86400
    c, n = g[["c1", "c2"]].values.astype(float), g[["nx", "ny", "nz"]].values
    p = kin.fit(c[:TRAIN], n[:TRAIN], act)
    e = kin.difference(n, kin.normal(p, c, act))
    jac = np.stack([(e - kin.difference(n, kin.normal(p + kin.STEP * np.eye(13)[k], c, act))) / kin.STEP for k in range(13)], -1)
    r = e[:TRAIN] / kin.NOISE
    w = np.minimum(1, 2 / np.maximum(np.linalg.norm(r, axis=1), 1e-9))
    info = np.einsum("tik,til,t->kl", jac[:TRAIN], jac[:TRAIN], w) / kin.NOISE ** 2 + np.diag(1 / kin.PRIOR ** 2)
    week = ((day - 18600) // 7).astype(int)
    after = np.arange(len(g)) >= TRAIN
    first = after & np.r_[True, week[1:] != week[:-1]]
    return {"name": name, "distance": g["distance"].iloc[0], "day": day[first], "week": week[first], "e": e[first], "jac": jac[first],
            "start_day": day[TRAIN - 1], "cov": np.linalg.inv(info)}


def loss(error, distance):
    """Share of a Gaussian beam that misses a square receiver when the mirror is off by error (rad).

    The beam moves by twice the mirror error, along one receiver axis. Beam area follows the measured
    spots: 7.3 m2 at 130 m, growing with distance ** 0.34. The unavoidable loss without error is removed.
    """
    sigma = np.sqrt(7.3 * (distance / 130) ** 0.34 / (4 * np.pi))
    phi = lambda x: 0.5 * (1 + np.vectorize(erf)(x / np.sqrt(2)))
    inside = lambda m: phi((SIDE / 2 - m) / sigma) - phi((-SIDE / 2 - m) / sigma)
    return 1 - inside(2 * np.asarray(error) * distance) / inside(0.0)


class State:
    def __init__(self, h):
        self.h, self.x, self.p, self.day = h, np.zeros(13), h["cov"].copy(), h["start_day"]
        self.rate, self.seen, self.last = 1.0, 0, 0.0

    def ahead(self, day, rate):
        return self.p + np.diag(UPDATE ** 2) * rate * max(day - self.day, 0) / 60

    def risk(self, k, adaptive):
        p = self.ahead(self.h["day"][k], self.rate if adaptive else 1.0)
        return np.trace(self.h["jac"][k] @ p @ self.h["jac"][k].T)

    def error(self, k):
        return self.h["e"][k] - self.h["jac"][k] @ self.x

    def update(self, k):
        j, nu = self.h["jac"][k], self.error(k)
        p = self.ahead(self.h["day"][k], self.rate)
        s = j @ p @ j.T + np.eye(2) * kin.NOISE ** 2
        surprise = nu @ np.linalg.solve(s, nu) / 2
        # Drift rate: running mean of the surprise, pulled to 1 as if two ordinary images had been seen.
        self.rate = np.clip(self.rate * (2 + self.seen + min(surprise, 25)) / (3 + self.seen), 0.1, 30)
        self.seen = min(self.seen + 1, 6)
        if surprise > 6:  # a jump: let the filter follow it
            p = p + np.diag(UPDATE ** 2) * surprise
            s = j @ p @ j.T + np.eye(2) * kin.NOISE ** 2
        gain = p @ j.T @ np.linalg.inv(s)
        self.x, self.p, self.day = self.x + gain @ nu, p - gain @ j @ p, self.h["day"][k]
        self.last = np.linalg.norm(nu)


def items_day(state, k):
    return state.h["day"][k] - state.day


def replay(args):
    heliostats, rule, share, seed = args
    rng = np.random.default_rng(seed)
    states = [State(h) for h in heliostats]
    where = {}
    for i, h in enumerate(heliostats):
        for k, w in enumerate(h["week"]):
            where.setdefault(w, []).append((i, k))
    rows, credit = [], 0.0
    for week in sorted(where):
        items = [where[week][i] for i in rng.permutation(len(where[week]))]
        size = np.array([np.linalg.norm(states[i].error(k)) for i, k in items]) * 1000
        far = np.array([heliostats[i]["distance"] for i, _ in items])
        lost = loss(size / 1000, far) * 100
        rows += [(i, week, s, q) for (i, _), s, q in zip(items, size, lost)]
        credit += share * len(items)
        n = len(items) if rule == "all" else 0 if rule == "none" else int(credit)
        credit -= int(credit)
        score = {"none": lambda: size, "all": lambda: size, "random": lambda: rng.random(len(items)), "oracle": lambda: size, "oracle loss": lambda: lost,
                 "oldest far": lambda: np.array([(items_day(states[i], k) + 1) for i, k in items]) * far ** 2,
                 "adaptive far": lambda: np.array([states[i].risk(k, True) for i, k in items]) * far ** 2,
                 "oldest": lambda: np.array([-states[i].day for i, _ in items]),
                 "last error": lambda: np.array([states[i].last if states[i].seen else 1.0 for i, _ in items]),
                 "adaptive": lambda: np.array([states[i].risk(k, True) for i, k in items])}[rule]()
        for q in np.argsort(-score, kind="stable")[:n]:
            i, k = items[q]
            states[i].update(k)
    return pd.DataFrame(rows, columns=["h", "week", "error", "loss"]).assign(rule=rule, share=share, seed=seed)


def run(t, properties, shares=(0.05, 0.1, 0.2, 0.4), seeds=6, rules=RULES):
    with ProcessPoolExecutor(6) as pool:
        h = [x for x in pool.map(prepare, [(n, g, str(properties)) for n, g in t.groupby("heliostat")]) if x and len(x["day"]) >= 5]
        jobs = [(h, r, s, k) for r in rules for s in (shares if r not in ("none", "all") else shares[:1]) for k in range(seeds if r not in ("none", "all") else 1)]
        out = pd.concat(pool.map(replay, jobs), ignore_index=True)
    print("heliostats", len(h), "scored heliostat-weeks", sum(len(x["day"]) for x in h), "weeks", len({w for x in h for w in x["week"]}))
    return out


def summary(r):
    per = r.assign(error=r["error"].clip(upper=20)).groupby(["rule", "share", "seed"])["error"]
    s = pd.DataFrame({"mean": per.mean(), "median": per.median(), "p90": per.quantile(.9), "above 2 mrad": per.agg(lambda v: (v > 2).mean()),
                      "loss %": r.groupby(["rule", "share", "seed"])["loss"].mean()})
    return s.groupby(["share", "rule"]).mean().round(2)


def compare(r, a, b, share, metric="error", repeats=4000):
    """Ratio of the mean error (or loss) under two rules, interval over heliostats."""
    r = r[r["share"] == share].assign(error=r["error"].clip(upper=20))
    m = r.groupby(["rule", "h"])[metric].agg(["sum", "size"])
    x, y = (m.loc[k].reindex(m.loc[b].index) for k in (a, b))
    f = lambda k: (x["sum"].values[k].sum() / x["size"].values[k].sum()) / (y["sum"].values[k].sum() / y["size"].values[k].sum())
    rng, n = np.random.default_rng(0), len(x)
    draws = [f(rng.integers(0, n, n)) for _ in range(repeats)]
    return f(np.arange(n)), *np.percentile(draws, [2.5, 97.5])


if __name__ == "__main__":
    from pilot import ROOT
    from replicate import records
    folders = [p for f in ("data", "data_new", "data_distance") for p in sorted((ROOT / f).glob("[A-Z][A-Z][0-9]*"))]
    r = run(records(folders, ROOT / "data" / "properties"), ROOT / "data" / "properties")
    print(summary(r).to_string())
    for share in (0.05, 0.1, 0.2, 0.4):
        for metric, rules in (("error", ("adaptive", "oracle")), ("loss", ("oldest far", "adaptive", "adaptive far", "oracle loss"))):
            print(share, metric, "against oldest:", " | ".join(f"{a} " + "%.2f [%.2f, %.2f]" % compare(r, a, "oldest", share, metric) for a in rules))
        print(share, "loss, adaptive far against oldest far: %.2f [%.2f, %.2f]" % compare(r, "adaptive far", "oldest far", share, "loss"))
