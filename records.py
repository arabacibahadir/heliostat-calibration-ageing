"""Calibration records of the study: download from the PAINT database, tables in data/, and loading.

python3 records.py download   fetch all files of the listed heliostats into raw/ (about 114,000 small files, no images)
python3 records.py build      write data/records.csv.gz, data/heliostats.json and data/air_temperature.csv from raw/

The tables are part of this repository, so both steps are optional. PAINT may have changed since December 2026.
"""
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA, RAW, RESULTS = HERE / "data", HERE / "raw", HERE / "results"
BASE = "https://paint-database.org/WRI1030197/"
WORKERS = 12
MAX_SPLIT = 0.5  # m, largest distance between the two published spot centres
COLUMNS = ["heliostat", "id", "time", "sun_elevation", "sun_azimuth", "utis_lat", "utis_lon", "utis_alt", "helios_lat", "helios_lon", "helios_alt", "count_1", "count_2"]


def fetch(url, path):
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                body = response.read()
            if body[:15].lower().startswith(b"<!doctype html"):
                return None  # the server answers missing files with its home page
            tmp = path.with_suffix(path.suffix + ".part")
            tmp.write_bytes(body)
            tmp.rename(path)
            return path
        except Exception as error:
            last = error
            time.sleep(1 + attempt)
    print("failed", url, last)
    return None


def download():
    names = json.loads((DATA / "heliostats.json").read_text())
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(lambda n: fetch(f"{BASE}{n}/Properties/{n}-heliostat-properties.json", RAW / "properties" / f"{n}.json"), names))
        lists = dict(zip(names, pool.map(lambda n: fetch(f"{BASE}{n}/Calibration/{n}-calibration-collection-stac.json", RAW / "collections" / f"{n}.json"), names)))
        todo = [(BASE + "Weather/dwd-weather.h5", RAW / "dwd-weather.h5")]
        for name, path in lists.items():
            for link in json.loads(path.read_text())["links"]:
                if link["rel"] == "item":
                    prefix = link["href"].replace("-calibration-item-stac.json", "")
                    todo += [(f"{prefix}-{s}", RAW / name / f"{prefix.split('/')[-1]}-{s}") for s in ("calibration-item-stac.json", "calibration-properties.json")]
        print("files", len(todo), flush=True)
        print("missing", sum(r is None for r in pool.map(lambda job: fetch(*job), todo)))


def build():
    """One row per calibration record, also for the records that the filter drops later."""
    old, rows, table = json.loads((DATA / "heliostats.json").read_text()), [], {}
    for name, entry in old.items():
        p = json.loads((RAW / "properties" / f"{name}.json").read_text())
        table[name] = {"group": entry["group"], "position": p["heliostat_position"], "actuators": p["kinematics_properties"]["actuators"]}
        for path in sorted((RAW / name).glob("*-calibration-properties.json")):
            item = path.with_name(path.name.replace("calibration-properties", "calibration-item-stac"))
            when = json.loads(item.read_text())["properties"]["datetime"] if item.exists() else None
            c = json.loads(path.read_text())
            spots, m = c.get("focal_spot", {}), c["motor_position"]
            rows.append((name, path.name.split("-")[0], when, c["sun_elevation"], c["sun_azimuth"], *spots.get("UTIS", [None] * 3), *spots.get("HeliOS", [None] * 3),
                         m["axis_1_motor_position"], m["axis_2_motor_position"]))
    pd.DataFrame(rows, columns=COLUMNS).to_csv(DATA / "records.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    (DATA / "heliostats.json").write_text("{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in table.items()) + "\n}\n")
    temperature().rename("temperature").rename_axis("time").to_csv(DATA / "air_temperature.csv")
    print("records", len(rows), "heliostats", len(table))


def temperature():
    """Hourly air temperature (degrees C) at station 15000 of the German Weather Service, from relative humidity and
    vapour pressure with the Magnus formula, because the weather file of PAINT holds no temperature."""
    import h5py
    with h5py.File(RAW / "dwd-weather.h5") as handle:
        group = handle["15000"]
        series = lambda name: pd.Series(group[f"{name}/value"][:], index=pd.to_datetime([t.decode() for t in group[f"{name}/time"][:]], utc=True))
        table = pd.DataFrame({"rh": series("humidity_1h"), "e": series("pressure_vapor_1h")})
    x = np.log(table["e"] / (table["rh"] / 100) / 6.112)
    return (243.12 * x / (17.62 - x)).dropna()


def air_temperature(day):
    """Air temperature at times given in days since 1970, not a number outside the weather record."""
    t = pd.read_csv(DATA / "air_temperature.csv", parse_dates=["time"], float_precision="round_trip")
    return np.interp(day, t["time"].values.astype("datetime64[s]").astype(float) / 86400, t["temperature"].values, left=np.nan, right=np.nan)


def local(point, origin):
    """East, north and up in metres from the heliostat."""
    lat, lon, alt = np.moveaxis(np.asarray(point, float), -1, 0)
    return np.stack([np.radians(lon - origin[1]) * 6371000 * np.cos(np.radians(origin[0])) * 1.00168,
                     np.radians(lat - origin[0]) * 6371000 * 1.0008, alt - origin[2]], -1)


def normals(t):
    """Measured mirror normal (law of reflection) and distance to the target."""
    el, az = np.radians(t["el"].values), np.radians(t["az"].values)
    # PAINT azimuth: zero in the south, negative towards the west
    sun = np.stack([np.cos(el) * np.sin(az), -np.cos(el) * np.cos(az), np.sin(el)], -1)
    aim = t[["e", "n", "u"]].values
    distance = np.linalg.norm(aim, axis=1)
    normal = sun + aim / distance[:, None]
    return normal / np.linalg.norm(normal, axis=1, keepdims=True), distance


def raw_records():
    return pd.read_csv(DATA / "records.csv.gz", dtype={"id": str}, float_precision="round_trip")


def jobs(aj23=True):
    """One (group, name, records, actuators) per heliostat, only records with two spot centres that agree."""
    where, out = json.loads((DATA / "heliostats.json").read_text()), []
    for name, r in raw_records().groupby("heliostat", sort=False):
        if name == "AJ23" and not aj23:
            continue
        r = r.dropna(subset=["time", "utis_lat", "helios_lat"])
        a, b = (local(r[[f"{s}_lat", f"{s}_lon", f"{s}_alt"]].values, where[name]["position"]) for s in ("utis", "helios"))
        t = pd.DataFrame({"heliostat": name, "id": r["id"].values, "time": pd.to_datetime(r["time"].values, utc=True), "el": r["sun_elevation"].values, "az": r["sun_azimuth"].values,
                          "e": a[:, 0], "n": a[:, 1], "u": a[:, 2], "c1": r["count_1"].values, "c2": r["count_2"].values})[np.linalg.norm(a - b, axis=1) <= MAX_SPLIT]
        n, t["distance"] = normals(t)
        t[["nx", "ny", "nz"]] = n
        out.append((where[name]["group"], name, t.reset_index(drop=True), where[name]["actuators"]))
    return out


if __name__ == "__main__":
    {"download": download, "build": build}[sys.argv[1]]()
