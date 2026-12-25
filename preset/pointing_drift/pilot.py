"""Pilot: does heliostat pointing drift between calibrations, and is the drift mechanical?

Rules written before any result was seen (2026-12-22):
- The mirror normal is measured from sun, heliostat position and UTIS spot centre. The motor counts
  give a second normal through the published actuator geometry. Their difference (mrad, two axes)
  is fitted per heliostat with a quadratic surface in the two motor angles. What is left is the error.
- Drift: half the mean squared change of the error between two images of one heliostat whose mirror
  normals differ by less than 2 degrees, as a function of the time gap.
- DRIFT EXISTS if gaps of 180-400 days have at least 1.5 times the variance of gaps up to 7 days
  (lower limit of the interval over heliostats).
- MECHANICAL if the drift part falls with distance more slowly than distance**-0.5. An error of the
  camera or target is fixed in metres and falls as distance**-1, a mechanical one is flat in mrad.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "mirror_temperature"
FOLDERS = ("data", "data_new", "data_distance")
GAPS = [0, 1, 7, 30, 90, 180, 400, 900]
MAX_ANGLE = 2.0
rng = np.random.default_rng(0)


def local(point, origin):
    lat, lon, alt = np.moveaxis(np.asarray(point, float), -1, 0)
    return np.stack([np.radians(lon - origin[1]) * 6371000 * np.cos(np.radians(origin[0])) * 1.00168,
                     np.radians(lat - origin[0]) * 6371000 * 1.0008, alt - origin[2]], -1)


def motor_angle(counts, a):
    stroke = counts / a["increment"] + a["initial_stroke_length"]
    law = lambda s: np.arccos(np.clip((a["offset"] ** 2 + a["pivot_radius"] ** 2 - s ** 2) / (2 * a["offset"] * a["pivot_radius"]), -1, 1))
    change = law(stroke) - law(a["initial_stroke_length"])
    return a["initial_angle"] + (change if a["clockwise_axis_movement"] == 0 else -change)


def read():
    rows = []
    for folder in FOLDERS:
        spots = pd.read_csv(ROOT / folder / "spots.csv", parse_dates=["time"])
        spots = spots[spots["border"] < 0.10]
        for name, g in spots.groupby("heliostat"):
            prop = json.loads((ROOT / "data" / "properties" / f"{name}.json").read_text())
            act = prop["kinematics_properties"]["actuators"]
            for r in g.itertuples():
                p = json.loads((ROOT / folder / name / f"{r.id}-calibration-properties.json").read_text())
                if "UTIS" not in p.get("focal_spot", {}):
                    continue
                m = p["motor_position"]
                spot = local(p["focal_spot"]["UTIS"], prop["heliostat_position"])
                rows.append((name, r.id, r.time, r.target, r.sun_el, r.sun_az, *spot,
                             motor_angle(m["axis_1_motor_position"], act[0]), motor_angle(m["axis_2_motor_position"], act[1])))
    return pd.DataFrame(rows, columns=["heliostat", "id", "time", "target", "el", "az", "e", "n", "u", "m1", "m2"])


def normals(t):
    el, az = np.radians(t["el"].values), np.radians(t["az"].values)
    # PAINT azimuth: zero in the south, negative towards the west
    sun = np.stack([np.cos(el) * np.sin(az), -np.cos(el) * np.cos(az), np.sin(el)], -1)
    aim = t[["e", "n", "u"]].values
    distance = np.linalg.norm(aim, axis=1)
    normal = sun + aim / distance[:, None]
    return normal / np.linalg.norm(normal, axis=1, keepdims=True), distance


if __name__ == "__main__":
    t = read()
    normal, t["distance"] = normals(t)
    t[["nx", "ny", "nz"]] = normal
    t["elevation"], t["azimuth"] = np.arcsin(normal[:, 2]), np.arctan2(normal[:, 0], -normal[:, 1])
    t.to_csv(Path(__file__).parent / "normals.csv", index=False)
    print(len(t), "images", t["heliostat"].nunique(), "heliostats")
    print(t[["el", "az", "elevation", "azimuth", "m1", "m2", "distance"]].describe().round(3).to_string())
    for h, g in list(t.groupby("heliostat"))[:4]:
        print(h, "corr m1/m2 with elevation and azimuth", g[["elevation", "azimuth", "m1", "m2"]].corr().round(3).values[:2, 2:].tolist())
