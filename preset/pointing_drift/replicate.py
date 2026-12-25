"""Preset test of calibration ageing on 60 random new heliostats plus AJ23.

Written on 2026-12-22 before any calibration record of these heliostats was downloaded. Model, tests
and settings were developed on the first 80 heliostats (ageing_test.py): ageing 2.26 [1.90, 2.74],
fresh against placebo 0.45 [0.37, 0.54].

Heliostats: all PAINT heliostats outside the 134 of the first sample are shuffled with seed 7. The
first 60 with 100 or more calibration images are taken. AJ23, the heliostat of Pargmann et al.
(10.1016/j.solener.2024.113094), is added for comparison and never counts in the decision.
Records: no images. An image is used if the two published spot centres (UTIS, HeliOS) agree within
0.5 m. No other image is removed.
Decision, intervals over heliostats:
- GO           if ageing has a lower limit above 1.2 and fresh3/placebo3 an upper limit below 0.85
- AGEING ONLY  if the first holds and the second does not
- NO AGEING    if ageing has an upper limit below 1.2
- UNCLEAR      otherwise
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import ageing_test
from pilot import ROOT, local, normals

sys.path.insert(0, str(ROOT))
from download import BASE, fetch, item_links  # noqa: E402

DATA = Path(__file__).parent / "data"
MAX_SPLIT = 0.5
WORKERS = 12


def get(name, kind):
    part = {"collections": f"Calibration/{name}-calibration-collection-stac.json",
            "properties": f"Properties/{name}-heliostat-properties.json"}[kind]
    path = fetch(f"{BASE}{name}/{part}", DATA / kind / f"{name}.json")
    return json.loads(path.read_text()) if path else None


def choose(pool):
    catalog = json.loads((ROOT / "data" / "catalog.json").read_text())
    names = sorted(l["href"].split("/")[-2] for l in catalog["links"] if l["rel"] == "child" and "heliostat" in l["href"])
    sample = {p.stem for p in (ROOT / "data" / "collections").glob("*.json")}
    names = [n for n in names if n not in sample and n != "AJ23"]
    np.random.default_rng(7).shuffle(names)
    chosen, looked = [], 0
    while len(chosen) < 60:
        batch, looked = names[looked:looked + 48], looked + 48
        for name, coll in zip(batch, pool.map(lambda n: get(n, "collections"), batch)):
            if coll and len(item_links(coll)) >= 100 and len(chosen) < 60:
                chosen.append(name)
    print("heliostats looked at", looked, "chosen", len(chosen))
    return chosen + ["AJ23"]


def download():
    start = time.time()
    with ThreadPoolExecutor(WORKERS) as pool:
        chosen = choose(pool)
        (DATA / "chosen.json").write_text(json.dumps(chosen))
        list(pool.map(lambda n: get(n, "properties"), chosen))
        jobs = []
        for name in chosen:
            for href in item_links(get(name, "collections")):
                prefix = href.replace("-calibration-item-stac.json", "")
                jobs += [(f"{prefix}-{s}", DATA / name / f"{prefix.split('/')[-1]}-{s}") for s in
                         ("calibration-item-stac.json", "calibration-properties.json")]
        print("files", len(jobs), flush=True)
        missing = sum(r is None for r in pool.map(lambda job: fetch(*job), jobs))
    print("missing", missing, "seconds", round(time.time() - start))


def records(folders, properties):
    rows = []
    for folder in folders:
        name = folder.name
        where = json.loads((properties / f"{name}.json").read_text())["heliostat_position"]
        for path in sorted(folder.glob("*-calibration-properties.json")):
            item = path.with_name(path.name.replace("calibration-properties", "calibration-item-stac"))
            p = json.loads(path.read_text())
            spots = p.get("focal_spot", {})
            if not item.exists() or not {"UTIS", "HeliOS"} <= set(spots):
                continue
            a, b = local(spots["UTIS"], where), local(spots["HeliOS"], where)
            if np.linalg.norm(a - b) > MAX_SPLIT:
                continue
            m = p["motor_position"]
            rows.append((name, path.name.split("-")[0], json.loads(item.read_text())["properties"]["datetime"], p["sun_elevation"], p["sun_azimuth"],
                         *a, m["axis_1_motor_position"], m["axis_2_motor_position"]))
    t = pd.DataFrame(rows, columns=["heliostat", "id", "time", "el", "az", "e", "n", "u", "c1", "c2"])
    t["time"] = pd.to_datetime(t["time"], utc=True)
    n, t["distance"] = normals(t)
    t[["nx", "ny", "nz"]] = n
    return t


def decide(t, properties):
    r = ageing_test.run(t, properties)
    main = r[r["heliostat"] != "AJ23"]
    print("images", len(t), "heliostats", t["heliostat"].nunique())
    ageing, _, fresh = ageing_test.report(main)
    verdict = ("GO" if fresh[1] < 0.85 else "AGEING ONLY") if ageing[0] > 1.2 else "NO AGEING" if ageing[1] < 1.2 else "UNCLEAR"
    print("DECISION:", verdict)
    return r


if __name__ == "__main__":
    if "download" in sys.argv:
        download()
    elif "dry" in sys.argv:  # same loader and filter on the development heliostats
        folders = [p for f in ("data", "data_new", "data_distance") for p in sorted((ROOT / f).glob("[A-Z][A-Z][0-9]*"))]
        decide(records(folders, ROOT / "data" / "properties"), ROOT / "data" / "properties")
    else:
        names = json.loads((DATA / "chosen.json").read_text())
        t = records([DATA / n for n in names], DATA / "properties")
        t.to_csv(DATA / "records.csv", index=False)
        r = decide(t, DATA / "properties")
        r.to_csv(DATA / "ageing.csv", index=False)
        a = r[r["heliostat"] == "AJ23"]
        print("AJ23, not in the decision: medians in mrad", a[["recent", "aged", "static", "fresh1", "fresh3", "placebo3"]].median().round(2).to_dict(),
              "paired images", len(a.dropna(subset=["recent", "aged"])))
