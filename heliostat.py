"""Linearised heliostat model, search for the largest break, and the replay of the recalibration interval."""
import os

import numpy as np

import kinematics as kin

# Prior spread of an update: rotations and zero offsets in rad, lengths in m.
UPDATE = np.array([2, 2, 2, 0.3, 0.3, 2, 2, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02]) * 1e-3
MAX_TESTS = 40  # test images per heliostat in the repair test
SIDE = 15  # images on each side of a break
GRID = np.unique(np.round(np.geomspace(7, 365, 40)))  # minimum intervals of the replay in days
WORKERS = max(1, (os.cpu_count() or 2) - 2)


def days(t):
    return t.values.astype("datetime64[s]").astype(float) / 86400


class Heliostat:
    """The model is linearised around the fit to all images, so thousands of fits take seconds."""

    def __init__(self, name, g, actuators):
        g = g.sort_values("time")
        self.name, self.n = name, g[["nx", "ny", "nz"]].values
        c = g[["c1", "c2"]].values.astype(float)
        self.day = days(g["time"])
        self.sun = np.radians(g[["el", "az"]].values)
        self.full = kin.fit(c, self.n, actuators)
        self.rest = kin.difference(self.n, kin.normal(self.full, c, actuators))
        self.jac = np.stack([(self.rest - kin.difference(self.n, kin.normal(self.full + kin.STEP * np.eye(13)[k], c, actuators))) / kin.STEP for k in range(13)], -1)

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


def tests_of(h, old):
    k = np.flatnonzero(h.day - h.day[0] >= old)
    return k[np.linspace(0, len(k) - 1, MAX_TESTS).astype(int)] if len(k) > MAX_TESTS else k


def offsets(h, rest):
    """Zero offsets of both axes in mrad that would explain the error of each image, clipped at 8 mrad."""
    j = h.jac[:, :, [5, 6]]
    a = np.stack([np.linalg.solve(x.T @ x + 1e-6 * np.eye(2), x.T @ y) for x, y in zip(j, rest)]) * 1000
    return np.clip(a - np.median(a, 0), -8, 8)


def best_break(h, rest=None):
    """Index of the split that lowers the absolute deviation of both offsets most."""
    a = offsets(h, h.rest if rest is None else rest)
    spread = lambda v: np.abs(v - np.median(v, 0)).sum()
    return min(range(SIDE, len(a) - SIDE), key=lambda k: spread(a[:k]) + spread(a[k:])) if len(a) > 2 * SIDE else None


def drift_size(h, k):
    """Drift variance in mrad^2 between images 30 to 120 days apart, minus that at most 3 days apart."""
    i, j = np.triu_indices(len(k), 1)
    i, j = k[i], k[j]
    same = (h.n[i] * h.n[j]).sum(1) > np.cos(np.radians(5))
    gap, v = h.day[j] - h.day[i], ((h.rest[i] - h.rest[j]) ** 2).sum(1) * 1e6
    far, close = v[same & (gap >= 30) & (gap <= 120)], v[same & (gap <= 3)]
    return max(np.median(far) - np.median(close), 0.01) if min(len(far), len(close)) >= 10 else np.nan


class Replay:
    """The first half of the images gives the starting model, the second half is replayed in time. A calibration uses up
    to 3 images of one day. Every image is predicted before it can be used. Errors are capped at 10 mrad."""

    def __init__(self, h):
        self.h, n = h, len(h.day)
        self.split = n // 2
        self.start = h.fit(np.arange(self.split))
        self.drift = np.sqrt(drift_size(h, np.arange(self.split)))
        self.date = np.floor(h.day)
        self.days = np.unique(self.date[self.split:])
        self.span = self.days[-1] - self.days[0]
        self.usable = bool(np.isfinite(self.drift) and self.span >= 120)

    def run(self, interval):
        """Number of calibrations and squared errors."""
        h, p, last, out, visits = self.h, self.start, self.date[self.split - 1], [], 0
        for d in self.days:
            k = np.flatnonzero(self.date == d)
            k = k[k >= self.split]
            out.append(np.minimum(h.error(p, k), 10) ** 2)
            if d - last >= interval:
                p = h.fit(k[:3], spread=UPDATE, centre=p)
                visits, last = visits + 1, d
        return visits, np.concatenate(out)


def replay(name, g, actuators):
    """Drift, and for each interval of GRID the calibrations, the score and the share of errors above 2 mrad."""
    if len(g) < 60:
        return None
    r = Replay(Heliostat(name, g, actuators))
    if not r.usable:
        return None
    res = [r.run(t) for t in GRID]
    return r.drift, [v for v, _ in res], [np.sqrt(e.mean()) for _, e in res], [(e > 4).mean() for _, e in res]
