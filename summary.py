"""Main numbers of the paper from results/*.csv. Writes results/numbers.json."""
import json

import numpy as np
import pandas as pd

from records import RESULTS

AGES = {"20-45": [30], "45-75": [60], "75-120": [90], "45-120": [60, 90], "150-210": [180], "240-300": [270], "335-395": [365]}
CASES = ("all images", "one side", "synthetic step", "synthetic step, one side")
GROUPS = ("development", "test 1", "test 2", "all")


def pick(t, group):
    return t[t["group"] != "AJ23"] if group == "all" else t[t["group"] == group]


def ratio(t, top, bottom, repeats=4000):
    """Geometric mean over heliostats of the ratio of median errors, 95 % interval over heliostats."""
    t = t.dropna(subset=[top, bottom])
    m = t.groupby("heliostat")[[top, bottom]].median()[t.groupby("heliostat").size() >= 5]
    if len(m) < 5:
        return None
    x = np.log(m[top] / m[bottom]).values
    d = np.exp(x[np.random.default_rng(0).integers(0, len(x), (repeats, len(x)))].mean(1))
    return {"value": np.exp(x.mean()), "low": np.percentile(d, 2.5), "high": np.percentile(d, 97.5), "n": len(x), "images": len(t),
            "top": m[top].median(), "bottom": m[bottom].median(), "above": (x > 0).mean()}


def spread(v, repeats=4000, middle=np.median):
    v = np.asarray(v.dropna())
    d = middle(v[np.random.default_rng(0).integers(0, len(v), (repeats, len(v)))], axis=1)
    return {"value": middle(v), "low": np.percentile(d, 2.5), "high": np.percentile(d, 97.5), "n": len(v)}


def main():
    a, r, i = (pd.read_csv(RESULTS / f"{n}.csv") for n in ("ageing", "repair", "interval"))
    out = {"ageing": {}, "repair": {}, "interval": {}, "pargmann": {}, "rolling": {}}
    for case in CASES:
        for group in GROUPS:
            for label, sel in AGES.items():
                out["ageing"][f"{case} | {group} | {label}"] = ratio(pick(a[(a["case"] == case) & a["age"].isin(sel)], group), "aged", "recent")
    for case in r["case"].unique():
        for group in GROUPS:
            t = pick(r[r["case"] == case], group)
            for top, bottom in (("fresh1", "old"), ("fresh3", "old"), ("fresh5", "old"), ("placebo3", "old"), ("fresh3", "placebo3")):
                out["repair"][f"{case} | {group} | {top}/{bottom}"] = ratio(t, top, bottom)
            out["repair"][f"{case} | {group} | fresh3/old, same images as the placebo"] = ratio(t.dropna(subset=["placebo3"]), "fresh3", "old")
    for case in i["case"].unique():
        for group in GROUPS:
            t = pick(i[i["case"] == case], group)
            s, v, x = (t.pivot(index="heliostat", columns="interval", values=c) for c in ("score", "visits", "above2"))
            gap = t.pivot(index="heliostat", columns="interval", values="gap")
            near = lambda d: s.columns[np.abs(np.log(s.columns) - np.log(d)).argmin()]
            k = np.random.default_rng(0).integers(0, len(s), (2000, len(s)))
            entry = {"n": len(s), "curve": {}}
            for d in s.columns:
                c = s[d].values[k].mean(1)
                entry["curve"][int(d)] = {"score": s[d].mean(), "low": np.percentile(c, 2.5), "high": np.percentile(c, 97.5), "visits": v[d].mean(), "above2": x[d].mean(), "gap": gap[d].median()}
            for up, down in ((90, 30), (30, 14), (180, 30)):
                p, q = s[near(up)].values, s[near(down)].values
                c = p[k].mean(1) / q[k].mean(1)
                entry[f"{up}/{down}"] = {"value": p.mean() / q.mean(), "low": np.percentile(c, 2.5), "high": np.percentile(c, 97.5)}
            out["interval"][f"{case} | {group}"] = entry
    t = pd.read_csv(RESULTS / "pargmann.csv")
    for test in "AB":
        for model in t["model"].unique():
            s = t[(t["test"] == test) & (t["model"] == model)]
            for group in GROUPS:
                g = pick(s, group)
                e = {c: spread(g[c]) for c in ("sun", "time")} | {"r_sun": g["r_sun"].median(), "r_time": g["r_time"].median(), "positive": (g["time"] > 0).mean()}
                e["near"] = spread(np.exp(np.log(g["near_late"] / g["near_early"])))
                out["pargmann"][f"{test} | {model} | {group}"] = e
            aj = s[s["group"] == "AJ23"].iloc[0]
            out["pargmann"][f"{test} | {model} | AJ23"] = {c: aj[c] for c in ("sun", "sun_low", "sun_high", "time", "time_low", "time_high", "near_early", "near_late")}
    t = pd.read_csv(RESULTS / "rolling.csv")
    for group in GROUPS:
        g = pick(t, group)
        real, fake = g[g["trial"] < 0], g[g["trial"] >= 0]
        out["rolling"][group] = {c: spread(real[c]) | {"null_low": fake.groupby("trial")[c].median().min(), "null_high": fake.groupby("trial")[c].median().max()} for c in ("fixed", "rolling", "difference")}
    t = pick(a[(a["case"] == "all images") & a["age"].isin(AGES["45-120"])], "all")
    m = t.groupby("heliostat")[["recent", "aged"]].median()[t.groupby("heliostat").size() >= 5]
    x = np.log(m["aged"] / m["recent"])
    far = pd.read_csv(RESULTS / "heliostats.csv").set_index("heliostat")["distance"][m.index]
    out["spread"] = {"p10": np.exp(np.percentile(x, 10)), "p90": np.exp(np.percentile(x, 90)), "above2_recent": (t["recent"] > 2).mean(), "above2_aged": (t["aged"] > 2).mean(),
                     "rank_distance": np.corrcoef(x.rank(), far.rank())[0, 1]}
    print("spread between heliostats", out["spread"])
    (RESULTS / "numbers.json").write_text(json.dumps(out, indent=1, default=float))
    f = lambda e: "none" if e is None else "%.2f [%.2f, %.2f] n %d" % (e["value"], e["low"], e["high"], e["n"]) + (" | %.2f / %.2f, images %d, above 1 %.0f %%" % (e["top"], e["bottom"], e["images"], 100 * e["above"]) if "top" in e else "")
    for part in ("ageing", "repair"):
        for k, e in out[part].items():
            print(part, k, f(e))
    for k, e in out["interval"].items():
        print("interval", k, "n", e["n"], {q: "%.3f [%.3f, %.3f]" % tuple(e[q].values()) for q in ("90/30", "30/14", "180/30")})
    for k, e in out["pargmann"].items():
        print("pargmann", k, {q: f(w) if isinstance(w, dict) else round(w, 2) for q, w in e.items()})
    for k, e in out["rolling"].items():
        print("rolling", k, {q: f(w) + " null %.2f to %.2f" % (w["null_low"], w["null_high"]) for q, w in e.items()})


if __name__ == "__main__":
    main()
