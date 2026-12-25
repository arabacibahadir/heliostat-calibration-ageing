"""Repeat of the time tests of Pargmann et al. (2025, 10.1016/j.solener.2024.113094), Section 3.5.

Test A: the model is trained on one image and predicts all others. Test B: the first 60 images train the model, 20 are
left out and the rest is predicted. The error is related to the distance in sun position (rad) and in time (years).
rolling: every image of test B is also predicted from the 60 latest images before it, which cancels its difficulty.
"""
import numpy as np
import pandas as pd

import kinematics as kin
from heliostat import Heliostat, days

SIX = np.where(np.isin(np.arange(13), [0, 1, 2, 3, 5, 6]), kin.PRIOR, 1e-9)
MODELS = {"6 parameters": SIX, "13 parameters": kin.PRIOR}
NEAR, STARTS, TRIALS = 0.17, 40, 20


def tracking(p, c, n, act):
    return np.arccos(np.clip((n * kin.normal(p, c, act)).sum(1), -1, 1)) * 1000


def rank_corr(a, b):
    return np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1]


def slopes(error, sun, years, group):
    """Error = level per training set + b * sun distance + c * time in years. Errors are capped at 20 mrad."""
    y, x = np.minimum(error, 20), np.column_stack([sun, years])
    f = pd.DataFrame(np.column_stack([y, x])).groupby(group).transform(lambda v: v - v.mean()).values
    return np.linalg.lstsq(f[:, 1:], f[:, 0], rcond=None)[0]


def interval(a, repeats=400):
    """Interval of both slopes for one heliostat, resampling calendar days."""
    rng, dates = np.random.default_rng(1), np.unique(a[:, 4])
    where = {d: np.flatnonzero(a[:, 4] == d) for d in dates}
    draws = []
    for _ in range(repeats):
        k = np.concatenate([where[d] for d in rng.choice(dates, len(dates))])
        draws.append(slopes(a[k, 0], a[k, 1], a[k, 2], a[k, 3]))
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    return {"sun_low": low[0], "sun_high": high[0], "time_low": low[1], "time_high": high[1]}


def pargmann_one(job):
    group, name, g, act = job
    if len(g) < 60:
        return pd.DataFrame()
    g = g.sort_values("time")
    c, n = g[["c1", "c2"]].values.astype(float), g[["nx", "ny", "nz"]].values
    sun, year = np.radians(g[["el", "az"]].values), days(g["time"]) / 365.25
    day = np.floor(year * 365.25)
    rng, rows = np.random.default_rng(0), []
    middle = lambda v, least: np.median(v) if len(v) >= least else np.nan
    for label, spread in MODELS.items():
        prior, parts = (np.zeros(13), spread), []
        for k in rng.permutation(len(g))[:STARTS]:
            p = kin.fit(c[[k]], n[[k]], act, prior=prior)
            other = np.arange(len(g)) != k
            parts.append(np.column_stack([tracking(p, c, n, act), np.linalg.norm(sun - sun[k], axis=1), np.abs(year - year[k]), np.full(len(g), k), day])[other])
        a = np.vstack(parts)
        b, near = slopes(*a[:, :4].T), a[a[:, 1] < NEAR]
        row = {"test": "A", "model": label, "sun": b[0], "time": b[1], "r_sun": rank_corr(a[:, 0], a[:, 1]), "r_time": rank_corr(a[:, 0], a[:, 2]),
               "near_early": middle(near[near[:, 2] < 30 / 365.25, 0], 20), "near_late": middle(near[near[:, 2] > 180 / 365.25, 0], 20)}
        rows.append(row | (interval(a) if name == "AJ23" else {}))
        if len(g) >= 100:
            e = tracking(kin.fit(c[:60], n[:60], act, prior=prior), c, n, act)[80:]
            d, t = np.array([np.linalg.norm(sun[:60] - s, axis=1).min() for s in sun[80:]]), year[80:] - year[59]
            s = slopes(e, d, t, np.zeros(len(e)))
            row = {"test": "B", "model": label, "sun": s[0], "time": s[1], "r_sun": rank_corr(e, d), "r_time": rank_corr(e, t),
                   "near_early": middle(e[(d < NEAR) & (t < 0.25)], 5), "near_late": middle(e[(d < NEAR) & (t > 0.5)], 5)}
            rows.append(row | (interval(np.column_stack([e, d, t, np.zeros(len(e)), day[80:]])) if name == "AJ23" else {}))
    return pd.DataFrame([{"group": group, "heliostat": name, **r} for r in rows])


def rolling_one(job):
    """trial -1: records. Other trials: residuals in random order, so there is no ageing."""
    group, name, g, act = job
    if len(g) < 100 or name == "AJ23":
        return pd.DataFrame()
    h = Heliostat(name, g, act)
    rng, out = np.random.default_rng(sum(map(ord, name))), []
    later = np.arange(80, len(h.day))
    years = (h.day[later] - h.day[59]) / 365.25
    latest = {k: np.flatnonzero(h.day <= h.day[k] - 0.5)[-60:] for k in later}
    keys = {k: v[-1] for k, v in latest.items()}
    far = np.array([np.linalg.norm(h.sun[:60] - s, axis=1).min() for s in h.sun[later]])
    far_rolling = np.array([np.linalg.norm(h.sun[latest[k]] - h.sun[k], axis=1).min() for k in later])
    for trial in range(-1, TRIALS):
        rest = h.rest if trial < 0 else h.rest[rng.permutation(len(h.day))]
        fixed, fits = h.error(h.fit(np.arange(60), rest=rest), later, rest), {}
        for k in later:
            if keys[k] not in fits:
                fits[keys[k]] = h.fit(latest[k], rest=rest)
        rolling = np.array([h.error(fits[keys[k]], k, rest) for k in later])
        cut = lambda e: slopes(e, far, years, np.zeros(len(later)))[1]
        gap = np.column_stack([np.minimum(fixed, 20) - np.minimum(rolling, 20), far - far_rolling, years])
        gap = gap - gap.mean(0)
        out.append((group, name, trial, cut(fixed), cut(rolling), np.linalg.lstsq(gap[:, 1:], gap[:, 0], rcond=None)[0][1]))
    return pd.DataFrame(out, columns=["group", "heliostat", "trial", "fixed", "rolling", "difference"])
