"""Control for scope_scan.py: are fast and slow heliostats real, or a sun position or model effect?

Only image pairs with mirror directions within 5 degrees are used. The raw error difference of a pair then
holds drift and noise, but almost no model misfit. The random halves are a noise ceiling: the images of
a heliostat are split at random instead of by time. Exploratory.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from scope_scan import spearman
from sensitivity import Heliostat, load


def size(h, k):
    i, j = np.triu_indices(len(k), 1)
    i, j = k[i], k[j]
    same = (h.n[i] * h.n[j]).sum(1) > np.cos(np.radians(5))
    gap, v = h.day[j] - h.day[i], ((h.rest[i] - h.rest[j]) ** 2).sum(1) * 1e6
    far, close = v[same & (gap >= 30) & (gap <= 120)], v[same & (gap <= 3)]
    if min(len(far), len(close)) < 10:
        return np.nan, np.nan
    return max(np.median(far) - np.median(close), 0.01), np.median(close)


def one(job):
    _, name, g, q = job
    h = Heliostat(name, g, q)
    k = np.arange(len(h.day))
    mix = np.random.default_rng(sum(map(ord, name))).permutation(k)
    half = len(k) // 2
    return (name, *size(h, k), size(h, k[:half])[0], size(h, k[half:])[0], size(h, np.sort(mix[:half]))[0], size(h, np.sort(mix[half:]))[0], len(k))


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        r = pd.DataFrame(pool.map(one, [j for j in load() if j[1] != "AJ23"]), columns=["name", "drift", "noise", "first", "second", "mix1", "mix2", "images"])
    v = np.sqrt(r["drift"].dropna())
    print("matched drift at 30-120 days, mrad: 10 %% %.2f, median %.2f, 90 %% %.2f, %d heliostats" % (*np.percentile(v, [10, 50, 90]), len(v)))
    print("first half against second half in time:", spearman(r["first"], r["second"]))
    print("random halves (ceiling):              ", spearman(r["mix1"], r["mix2"]))
    print("drift against short-term noise:       ", spearman(r["drift"], r["noise"]))
    both = r.dropna(subset=["first", "second"])
    fast = both["first"] >= both["first"].quantile(2 / 3)
    slow = both["first"] <= both["first"].quantile(1 / 3)
    print("second-half drift, mrad: fast third of the first half %.2f, slow third %.2f" % (np.sqrt(both.loc[fast, "second"].median()), np.sqrt(both.loc[slow, "second"].median())))
