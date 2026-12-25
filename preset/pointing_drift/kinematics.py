"""Rigid-body model of a PAINT heliostat: motor counts -> mirror normal, fitted with priors.

Free parameters are deviations from the published values: three small base rotations, tilt of the
second axis (two), zero offsets of both axes, and stroke, pivot and offset lengths of both actuators.
"""
import numpy as np

# Prior spread: rotations and zero offsets in rad, lengths in m.
PRIOR = np.array([0.02, 0.02, 0.2, 0.02, 0.02, 0.05, 0.05, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005])
NOISE = 0.7e-3  # rad, spread of one good measurement
STEP = 1e-6


def rotate(axis, angle, v):
    """Rotate vectors v about a coordinate axis (0 east, 1 north, 2 up); angle may be an array."""
    c, s = np.cos(angle), np.sin(angle)
    a, b = [(1, 2), (2, 0), (0, 1)][axis]
    out = v.copy()
    out[:, a], out[:, b] = c * v[:, a] - s * v[:, b], s * v[:, a] + c * v[:, b]
    return out


def joint(counts, a, d_zero, d_stroke, d_pivot, d_offset):
    pivot, offset = a["pivot_radius"] + d_pivot, a["offset"] + d_offset
    start = a["initial_stroke_length"] + d_stroke
    law = lambda s: np.arccos(np.clip((offset ** 2 + pivot ** 2 - s ** 2) / (2 * offset * pivot), -1, 1))
    change = law(counts / a["increment"] + start) - law(start)
    return a["initial_angle"] + d_zero + (change if a["clockwise_axis_movement"] == 0 else -change)


def normal(p, counts, actuators):
    one = joint(counts[:, 0], actuators[0], p[5], *p[7:10])
    two = joint(counts[:, 1], actuators[1], p[6], *p[10:13])
    v = np.tile([0.0, -1.0, 0.0], (len(counts), 1))
    v = rotate(2, two, v)
    v = rotate(1, p[4], rotate(0, p[3], v))
    v = rotate(0, one - np.pi / 2, v)  # axis 1 counts from the zenith
    return rotate(0, p[0], rotate(1, p[1], rotate(2, p[2], v)))


def difference(measured, model):
    """Measured minus modelled direction in rad: elevation and cross-elevation."""
    el = np.arcsin(np.clip(measured[:, 2], -1, 1))
    az = np.arctan2(measured[:, 0], -measured[:, 1])
    up = np.column_stack([-np.sin(el) * np.sin(az), np.sin(el) * np.cos(az), np.cos(el)])
    side = np.column_stack([np.cos(az), np.sin(az), np.zeros(len(az))])
    d = measured - model
    return np.column_stack([(d * up).sum(1), (d * side).sum(1)])


def fit(counts, measured, actuators, start=None, prior=None, steps=12):
    """Damped least squares with Huber weights. prior: (centre, spread)."""
    centre, spread = prior if prior is not None else (np.zeros(13), PRIOR)
    p = centre.copy() if start is None else start.copy()
    damping, best = 1e-3, np.inf
    residual = lambda q: difference(measured, normal(q, counts, actuators)) / NOISE

    def cost(r, q):
        s = np.linalg.norm(r, axis=1)
        return np.where(s < 2, 0.5 * s ** 2, 2 * s - 2).sum() + 0.5 * (((q - centre) / spread) ** 2).sum()

    r = residual(p)
    best = cost(r, p)
    for _ in range(steps):
        jac = np.stack([(residual(p + STEP * np.eye(13)[k]) - r) / STEP for k in range(13)], -1)
        w = np.sqrt(np.minimum(1, 2 / np.maximum(np.linalg.norm(r, axis=1), 1e-9)))[:, None]
        a = np.vstack([(jac * w[..., None]).reshape(-1, 13) * spread, np.eye(13)])
        b = -np.r_[(r * w).ravel(), (p - centre) / spread]
        gram, rhs = a.T @ a, a.T @ b
        for _ in range(6):
            q = p + spread * np.linalg.solve(gram + damping * np.diag(np.diag(gram)), rhs)
            rq = residual(q)
            c = cost(rq, q)
            if c < best:
                break
            damping *= 6
        else:
            return p
        done = best - c < 1e-4 * best
        p, r, best, damping = q, rq, c, damping / 5
        if done:
            break
    return p
