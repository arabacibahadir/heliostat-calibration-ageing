"""Calibration interval replay: how often, and should each heliostat have its own interval?

The first half of the images of a heliostat gives its starting model and its drift speed. The second half
is replayed in time. A visit uses up to 3 images of one day and updates the model as in ageing_test.py.
Every image is predicted before it can be used. Policies, compared at equal numbers of visits:
- same       every heliostat is visited every T days
- history    T is shorter for heliostats that drifted fast in the first half (T ~ drift ** -power)
- reactive   T starts equal and is shortened after a visit that found a large error, stretched otherwise
Score: root mean square error per heliostat (errors capped at 10 mrad), then the mean over heliostats.
"""
import numpy as np

from ageing_test import UPDATE
from scope_scan_matched import size

SHORTEST, LONGEST = 7, 365
BASES = (14, 21, 30, 45, 60, 90, 120, 180)


class Replay:
    def __init__(self, h):
        self.h, n = h, len(h.day)
        self.split = n // 2
        self.start = h.fit(np.arange(self.split))
        self.drift = np.sqrt(size(h, np.arange(self.split))[0])
        self.date = np.floor(h.day)
        self.days = np.unique(self.date[self.split:])
        self.span = self.days[-1] - self.days[0]

    def run(self, interval, gain=0.0, target=1.0):
        """Returns visits and squared errors. gain 0 keeps the interval fixed."""
        h, p, last, step = self.h, self.start, self.date[self.split - 1], interval
        out, visits = [], 0
        for d in self.days:
            k = np.flatnonzero(self.date == d)
            k = k[k >= self.split]
            e = h.error(p, k)
            out.append(np.minimum(e, 10) ** 2)
            if d - last >= step:
                p = h.fit(k[:3], spread=UPDATE, centre=p)
                visits, last = visits + 1, d
                if gain:
                    step = np.clip(step * (target / max(np.median(e[:3]), 0.1)) ** gain, max(SHORTEST, interval / 4), min(LONGEST, interval * 4))
        return visits, np.concatenate(out)


def curve(replays, make, bases=BASES):
    """(visits per heliostat and year, score per heliostat) for every base interval."""
    rows = []
    for base in bases:
        res = [r.run(*make(r, base)) for r in replays]
        rows.append((np.array([v for v, _ in res]), np.array([np.sqrt(e.mean()) for _, e in res])))
    return rows
