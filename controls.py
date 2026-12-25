"""Controls added after the results were known, written to results/controls_*.json. Parts run on their own:
python3 controls.py season | empty | breaks | visits | replay | model | shared
season  the 45-120 day test without the busiest months, with a time block bootstrap, at closer sun positions
        and at similar air temperature
empty   the ageing test on synthetic data without any change, for every age window
breaks  one or several sudden changes against real records, one or more breaks removed
visits  replay with other error measures and with three images per visit, from the last 30 days or from one day
replay  the same replay with the full kinematic model, fitted only to images before each test image
model   test 2 with the full kinematic model fitted to the training images only, repair with a placebo that the old
        model has not seen
shared  is the drift shared by heliostats when both dates of the change are close?
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import kinematics as kin
from heliostat import SIDE, UPDATE, WORKERS, Heliostat, Replay, best_break, offsets, tests_of
from records import RESULTS, air_temperature, jobs
from summary import ratio

WINDOWS = ((45, 75), (75, 120))
BUSY = ["2022-07", "2022-08"]
TRIALS = 20
# number of sudden changes and spread of one change per axis in mrad; walk: spread of the change over 60 days
KINDS = {"no change": (0, 0), "2 changes": (2, 3), "3 changes": (3, 3), "5 changes": (5, 3), "8 changes": (8, 2), "12 changes": (12, 2),
         "5 shared dates": ("shared", 3), "5 before 2023": ("early", 3), "uneven number": ("uneven", 3), "5 heavy tails": ("heavy", 3), "5 large changes": (5, 5), "gradual drift": ("walk", 1)}
FIRST, LAST, END_2022 = 18993, 19880, 19358  # 2022-01-01, 2024-06-06 and 2023-01-01 in days since 1970
AGES = {"20-45": ((20, 45),), "45-120": WINDOWS, "335-395": ((335, 395),)}
STEPS = (14, 29, 60, 88)


def tests(h, rest, side, windows=WINDOWS):
    """Test image, window start, recent set, aged set and both errors for every prediction at 45-120 days."""
    for k in range(len(h.day)):
        gap = np.where(side == side[k], h.day[k] - h.day, -1)
        recent = np.flatnonzero((gap >= 0.5) & (gap < 20))
        if len(recent) < 5:
            continue
        for low, high in windows:
            old = np.flatnonzero((gap >= low) & (gap < high))
            a, b = h.pairs(recent, old, 5, 15) if len(old) >= 5 else ([], [])
            if len(a) >= 5:
                yield k, a, b, h.error(h.fit(a, rest=rest), k, rest), h.error(h.fit(b, rest=rest), k, rest)


def distances(h):
    e, a = h.sun.T
    sun = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]).T
    return np.degrees(np.arccos(np.clip(sun @ sun.T, -1, 1)))


def empty_one(job):
    trial, (_, name, g, act) = job
    h = Heliostat(name, g, act)
    away, rest = distances(h), quiet(h)[np.random.default_rng([trial, 1, *map(ord, name)]).permutation(len(h.day))]
    return [(trial, name, label, away[k, y].min() <= away[k, x].min(), r, o) for label, w in AGES.items() for k, x, y, r, o in tests(h, rest, np.zeros(len(h.day)), w)]


def empty(r):
    t, out = pd.DataFrame(r, columns=["trial", "heliostat", "age", "close", "recent", "aged"]), {}
    for label, s in t.groupby("age"):
        for case, x in (("all", s), ("aged as close to the sun", s[s["close"]])):
            v = [ratio(y, "aged", "recent", 10)["value"] for _, y in x.groupby("trial")]
            out[f"{label} | {case}"] = {"value": np.mean(v), "low": min(v), "high": max(v), "trials": len(v)}
    return out


def season_one(job):
    _, name, g, act = job
    h, out = Heliostat(name, g, act), []
    away = distances(h)
    temp = air_temperature(h.day)
    b, index = best_break(h), np.arange(len(h.day))
    for case, side in {"all images": index >= 0, "one side": index >= b}.items():
        out += [(name, case, k, h.day[k], away[k, x].min(), away[k, y].min(), temp[x].mean() - temp[y].mean(), abs(temp[k] - temp[x].mean()), abs(temp[k] - temp[y].mean()), r, o) for k, x, y, r, o in tests(h, h.rest, side)]
    return out


def blocks(t, by, repeats=1000):
    """Interval of the ageing factor when calendar blocks and heliostats are both resampled."""
    rng, x = np.random.default_rng(0), t[["heliostat", "recent", "aged"]].reset_index(drop=True)
    where = [np.flatnonzero(t[by].values == b) for b in t[by].unique()]
    draws = []
    for _ in range(repeats):
        g = x.iloc[np.concatenate([where[i] for i in rng.integers(0, len(where), len(where))])].groupby("heliostat")
        m = g.median()[g.size() >= 5]
        v = np.log(m["aged"] / m["recent"]).values
        draws.append(v[rng.integers(0, len(v), len(v))].mean())
    low, high = np.exp(np.percentile(draws, [2.5, 97.5]))
    return {"low": low, "high": high, "blocks": len(where)}


def season(r):
    t = pd.DataFrame(r, columns=["heliostat", "case", "image", "day", "near_recent", "near_aged", "warmer", "heat_recent", "heat_aged", "recent", "aged"])
    date, out = pd.to_datetime(t["day"], unit="D"), {}
    t["month"], t["week"] = date.dt.strftime("%Y-%m"), (t["day"] // 7).astype(int)
    for case, s in t.groupby("case"):
        q = lambda v: ratio(v, "aged", "recent")
        busy, months = s["month"].isin(BUSY), {m: q(v) for m, v in s.groupby("month")}
        out[case] = {"base": q(s), "without busy months": q(s[~busy]), "busy share": busy.mean(), "test images": len(s.drop_duplicates(["heliostat", "image"])), "predictions": len(s), "without temperature": int((s["warmer"].isna() | s["heat_recent"].isna()).sum()),
                     "aged as close to the sun": q(s[s["near_aged"] <= s["near_recent"]]), "aged as close to the sun and temperature": q(s[(s["near_aged"] <= s["near_recent"]) & (s["heat_aged"] <= s["heat_recent"])]), "once per image": q(s.drop_duplicates(["heliostat", "image"])),
                     "near_recent": s["near_recent"].median(), "near_aged": s["near_aged"].median(),
                     "temperature 4 K": q(s[s["warmer"].abs() < 4]), "temperature 2 K": q(s[s["warmer"].abs() < 2]),
                     "week blocks": blocks(s, "week"), "month blocks": blocks(s, "month"), "months": {m: v for m, v in months.items() if v}}
    info = pd.read_csv(RESULTS / "heliostats.csv").query("group != 'AJ23'").set_index("heliostat")
    size = t[t["case"] == "all images"].groupby("heliostat").size()
    kept = info.index.isin(size[size >= 5].index)
    out["selection"] = {"used": int(kept.sum()), "dropped": int((~kept).sum()), **{f"{c} {w}": info.loc[k, c].median() for c in ("days", "distance") for w, k in (("used", kept), ("dropped", ~kept))}}
    third = pd.qcut(info.loc[kept, "images"], 3, labels=["few", "middle", "many"])
    out["selection"] |= {k: ratio(t[(t["case"] == "all images") & t["heliostat"].isin(third[third == k].index)], "aged", "recent") for k in ("few", "many")}
    return out


def segments(a, breaks):
    """Part of the record of each image. The split that lowers the absolute deviation most is taken again and again."""
    cost, parts = lambda v: np.abs(v - np.median(v, 0)).sum(), [(0, len(a))]
    for _ in range(breaks):
        options = [(cost(a[s:e]) - cost(a[s:k]) - cost(a[k:e]), s, k, e) for s, e in parts for k in range(s + SIDE, e - SIDE)]
        if not options:
            break
        _, s, k, e = max(options)
        parts.remove((s, e))
        parts += [(s, k), (k, e)]
    return np.searchsorted(sorted(s for s, _ in parts), np.arange(len(a)), side="right")


def quiet(h):
    """Short-term scatter: residual minus the median residual of the closest mirror directions within 10 days."""
    out = np.zeros_like(h.rest)
    for k in range(len(h.day)):
        near = np.flatnonzero((np.abs(h.day - h.day[k]) <= 10) & (np.arange(len(h.day)) != k))
        near = near[np.argsort(-(h.n[near] @ h.n[k]))[:6]]
        if len(near):
            out[k] = (h.rest[k] - np.median(h.rest[near], 0)) / np.sqrt(1 + 1 / len(near))
    return out


def made_up(h, scatter, kind, rng, trial):
    count, size = kind
    start, end = h.day[0], h.day[-1]
    if count == "walk":
        off = np.cumsum(rng.normal(size=(len(h.day), 2)) * np.sqrt(np.diff(h.day, prepend=start) / 60)[:, None], 0) * size
    else:
        if count == "shared":  # field campaigns at the same dates for all heliostats, 10 days spread
            dates = np.random.default_rng([trial, 2]).uniform(FIRST, LAST, 5) + rng.normal(0, 10, 5)
        elif count == "early":
            dates = rng.uniform(start, min(end, END_2022), 5) if start < END_2022 else []
        elif count == "uneven":  # five changes on average, many heliostats with none and some with more than ten
            dates = rng.uniform(start, end, rng.poisson(rng.gamma(0.7, 5 / 0.7)))
        else:
            dates = rng.uniform(start, end, 5 if count == "heavy" else count)
        off = np.zeros((len(h.day), 2))
        for d in dates:
            step = rng.standard_t(2, 2) / 1.5 if count == "heavy" else rng.normal(size=2)
            off += (h.day >= d)[:, None] * step * size
    return scatter[rng.permutation(len(h.day))] + (h.jac[:, :, [5, 6]] @ (off * 1e-3)[:, :, None])[:, :, 0]


def breaks_one(job):
    trial, (_, name, g, act) = job
    h, out = Heliostat(name, g, act), []
    if len(h.day) <= 2 * SIDE:
        return out
    if trial < 0:
        a = offsets(h, h.rest)
        return [(trial, name, "real", b, r, o) for b in range(5) for *_, r, o in tests(h, h.rest, segments(a, b))]
    rng, scatter = np.random.default_rng([trial, *map(ord, name)]), quiet(h)
    for label, kind in KINDS.items():
        rest = made_up(h, scatter, kind, rng, trial)
        a = offsets(h, rest)
        out += [(trial, name, label, b, r, o) for b in (0, 1, 3) for *_, r, o in tests(h, rest, segments(a, b))]
    return out


def breaks(r):
    t = pd.DataFrame(r, columns=["trial", "heliostat", "kind", "removed", "recent", "aged"])
    out = {f"real | {b}": ratio(s, "aged", "recent") for b, s in t[t["trial"] < 0].groupby("removed")}
    for (kind, b), s in t[t["trial"] >= 0].groupby(["kind", "removed"]):
        v = [ratio(x, "aged", "recent", 10)["value"] for _, x in s.groupby("trial")]
        out[f"{kind} | {b}"] = {"value": np.mean(v), "low": min(v), "high": max(v), "trials": len(v), "draws": v}
    # draws that lie inside the 95 % intervals of the records with zero, one and three splits at the same time
    for kind in KINDS:
        inside = [(np.array(out[f"{kind} | {b}"]["draws"]) >= out[f"real | {b}"]["low"]) & (np.array(out[f"{kind} | {b}"]["draws"]) <= out[f"real | {b}"]["high"]) for b in (0, 1, 3)]
        out[f"{kind} | like the records"] = {"count": int(np.all(inside, 0).sum())}
    return out


def visits_one(job, full=False):
    _, name, g, act = job
    if len(g) < 60:
        return []
    h, out = Heliostat(name, g, act), []
    r = Replay(h)
    if not r.usable:
        return []
    start, error, update = r.start, h.error, lambda p, k: h.fit(k, spread=UPDATE, centre=p)
    if full:
        c = g.sort_values("time")[["c1", "c2"]].values.astype(float)
        start = kin.fit(c[:r.split], h.n[:r.split], act)
        error = lambda p, k: np.linalg.norm(kin.difference(h.n[k], kin.normal(p, c[k], act)), axis=1) * 1000
        update = lambda p, k: kin.fit(c[k], h.n[k], act, p, (p, UPDATE))
    for policy in ("images of the day", "latest three", "same day"):
        for step in STEPS:
            p, last, errors, used, dates, mixed, fresh = start, r.date[r.split - 1], [], [], [], 0, np.arange(len(h.day)) >= r.split
            for d in r.days:
                k = np.flatnonzero(r.date == d)
                k = k[k >= r.split]
                errors.append(error(p, k))
                if d - last < step:
                    continue
                if policy == "latest three":
                    k = np.flatnonzero(fresh & (h.day <= h.day[k[-1]]) & (h.day > h.day[k[-1]] - 30))[-3:]
                if policy != "images of the day" and len(k) < 3:
                    continue
                fresh[k[:3]] = False
                mixed += len(np.unique(r.date[k[:3]])) > 1
                p, last = update(p, k[:3]), d
                used.append(min(len(k), 3))
                dates.append(d)
            e = np.concatenate(errors)
            rms = lambda cap: np.sqrt((np.minimum(e, cap) ** 2).mean())
            out.append((name, policy, step, len(used), sum(used), sum(n == 3 for n in used), rms(10), rms(np.inf), np.median(e), (e > 2).mean(), (e > 5).mean(), r.drift <= 0.1001, r.span / max(len(used), 1), np.median(np.diff(dates)) if len(dates) > 1 else np.nan, mixed, e))
    return out


def replay_one(job):
    return visits_one(job, full=True)


def visits(r):
    t = pd.DataFrame(r, columns=["heliostat", "policy", "step", "visits", "images", "full", "capped", "uncapped", "median", "above 2", "above 5", "floor", "gap", "between", "mixed", "errors"])
    get = lambda policy, step, c: t[(t["policy"] == policy) & (t["step"] == step)].set_index("heliostat")[c]

    def against(x, y):
        k = np.random.default_rng(0).integers(0, len(x), (2000, len(x)))
        d = x.values[k].mean(1) / y[x.index].values[k].mean(1)
        return {"value": x.mean() / y.mean(), "low": np.percentile(d, 2.5), "high": np.percentile(d, 97.5), "n": len(x)}
    out = {"drift at floor": int(get("images of the day", 29, "floor").sum())}
    for policy in t["policy"].unique():
        for c in ("capped", "uncapped", "median", "above 2", "above 5"):
            out[f"{policy} | {c} | 30/14"], out[f"{policy} | {c} | 90/30"] = (against(get(policy, a, c), get(policy, b, c)) for a, b in ((29, 14), (88, 29)))
        for step in STEPS:
            n = get(policy, step, "visits").sum()
            out[f"{policy} | {step}"] = {"images per visit": get(policy, step, "images").sum() / n, "three images": get(policy, step, "full").sum() / n, "several days": get(policy, step, "mixed").sum() / n, "visits": get(policy, step, "visits").mean(), "gap": get(policy, step, "gap").median(), "between": get(policy, step, "between").median(), "pooled median": np.median(np.concatenate(get(policy, step, "errors"))),
                                         **{c: get(policy, step, c).mean() for c in ("capped", "median", "above 2", "above 5")}}
    for step in STEPS:
        out[f"latest three / images of the day | {step}"] = against(get("latest three", step, "capped"), get("images of the day", step, "capped"))
    # three images of one day against the other two versions at the same mean number of visits
    grid = {(p, c): np.array([get(p, s, c).values for s in STEPS[::-1]]) for p in t["policy"].unique() for c in ("visits", "capped")}

    def equal(k, other):
        v, s = grid[other, "visits"][:, k].mean(1), grid[other, "capped"][:, k].mean(1)
        return grid["same day", "capped"][-1, k].mean() / np.interp(grid["same day", "visits"][-1, k].mean(), v, s)
    for other in ("images of the day", "latest three"):
        n, rng = grid[other, "visits"].shape[1], np.random.default_rng(0)
        d = [equal(rng.integers(0, n, n), other) for _ in range(2000)]
        out[f"same day / {other} | equal visits"] = {"value": equal(np.arange(n), other), "low": np.percentile(d, 2.5), "high": np.percentile(d, 97.5), "n": n}
    return out


def model_one(job):
    group, name, g, act = job
    h, full, repair = Heliostat(name, g, act), [], []
    if group == "test 2":
        c, fits = g.sort_values("time")[["c1", "c2"]].values.astype(float), {}
        for k, a, b, _, _ in tests(h, h.rest, np.zeros(len(h.day))):
            e = []
            for x in (a, b):
                x = tuple(sorted(x))
                if x not in fits:
                    fits[x] = kin.fit(c[list(x)], h.n[list(x)], act)
                e.append(np.linalg.norm(kin.difference(h.n[[k]], kin.normal(fits[x], c[[k]], act))) * 1000)
            full.append((name, *e))
    for k in tests_of(h, 60):
        gap = h.day[k] - h.day
        old, last = np.flatnonzero(gap >= 60), np.flatnonzero((gap >= 0.5) & (gap <= 30))[-3:]
        twin = h.pairs(last, old, 5)[1] if len(last) == 3 and len(old) >= 33 else []
        if len(twin) == 3:
            p = h.fit(np.setdiff1d(old, twin))
            repair.append((name, h.error(p, k), *(h.error(h.fit(np.array(x), spread=UPDATE, centre=p), k) for x in (last, twin))))
    return [(full, repair)]


def model(r):
    full = pd.DataFrame([x for a, _ in r for x in a], columns=["heliostat", "recent", "aged"])
    t = pd.DataFrame([x for _, b in r for x in b], columns=["heliostat", "old", "fresh3", "placebo3"])
    five = pd.read_csv(RESULTS / "repair.csv").query("group != 'AJ23' and case == '60 days'").dropna(subset=["fresh5"])
    return {"full model, test 2": ratio(full, "aged", "recent"), "fresh5/fresh3": ratio(five, "fresh5", "fresh3"),
            **{f"unseen placebo | {a}/{b}": ratio(t, a, b) for a, b in (("fresh3", "old"), ("placebo3", "old"), ("fresh3", "placebo3"))}}


def shared_one(job):
    h, out = Heliostat(*job[1:]), []
    n, v, day = h.n, h.rest * 1000, h.day
    for k in range(len(day)):
        old = np.flatnonzero((day[k] - day >= 180) & (day[k] - day <= 400))
        if len(old):
            b = old[np.argmax(n[old] @ n[k])]
            if n[b] @ n[k] > np.cos(np.radians(2)):
                out.append((job[1], day[b], day[k], *np.clip(v[k] - v[b], -10, 10)))
    return out


def shared(r, window=7):
    t = pd.DataFrame(r, columns=["heliostat", "start", "end", "d1", "d2"]).sort_values("end")
    who, start, end = pd.factorize(t["heliostat"])[0], t["start"].values, t["end"].values
    i, j = np.triu_indices(len(t), 1)
    ok = (end[j] - end[i] <= window) & (np.abs(start[j] - start[i]) <= window) & (who[i] != who[j])
    i, j, out, rng = i[ok], j[ok], {"pairs": int(ok.sum())}, np.random.default_rng(0)
    for c, label in (("d1", "elevation"), ("d2", "cross-elevation")):
        x, y = t[c].values[i], t[c].values[j]
        r = lambda w: (w * x * y).sum() / np.sqrt((w * x * x).sum() * (w * y * y).sum())
        draws = []
        for _ in range(300):
            n = np.bincount(rng.integers(0, who.max() + 1, who.max() + 1), minlength=who.max() + 1)
            draws.append(r(n[who[i]] * n[who[j]]))
        out[label] = {"value": r(np.ones(len(i))), "low": np.percentile(draws, 2.5), "high": np.percentile(draws, 97.5)}
    return out


if __name__ == "__main__":
    part, every = sys.argv[1], jobs(aj23=False)
    work = {"season": season_one, "empty": empty_one, "breaks": breaks_one, "visits": visits_one, "replay": replay_one, "model": model_one, "shared": shared_one}[part]
    first = {"breaks": -1, "empty": 0}.get(part)
    todo = every if first is None else [(trial, j) for trial in range(first, TRIALS) for j in every]
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = [x for r in pool.map(work, todo, chunksize=4) for x in r]
    result = {"season": season, "empty": empty, "breaks": breaks, "visits": visits, "replay": visits, "model": model, "shared": shared}[part](rows)
    (RESULTS / f"controls_{part}.json").write_text(json.dumps(result, indent=1, default=float))
    for k, v in result.items():
        print(k, json.dumps(v, default=lambda x: round(float(x), 3)) if part != "breaks" else {a: round(float(b), 3) for a, b in v.items() if a != "draws"})
