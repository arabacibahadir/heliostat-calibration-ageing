"""Download a small PAINT subset: focal spot images of 20 heliostats plus DWD weather.

Heliostats are chosen by image count only, never by image content or temperature.
"""
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://paint-database.org/WRI1030197/"
DATA = Path(__file__).parent / "data"
SAMPLE_STEP = 14
N_HELIOSTATS = 20
WORKERS = 8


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


def collection(name):
    url = f"{BASE}{name}/Calibration/{name}-calibration-collection-stac.json"
    path = fetch(url, DATA / "collections" / f"{name}.json")
    return name, json.loads(path.read_text()) if path else None


def item_links(coll):
    return [link["href"] for link in coll["links"] if link["rel"] == "item"]


def main():
    start = time.time()
    catalog = json.loads(fetch(BASE + "WRI1030197-catalog-stac.json", DATA / "catalog.json").read_text())
    names = sorted(
        link["href"].split("/")[-2]
        for link in catalog["links"]
        if link["rel"] == "child" and "heliostat" in link["href"]
    )
    print("heliostats in catalogue", len(names))
    with ThreadPoolExecutor(WORKERS) as pool:
        colls = {n: c for n, c in pool.map(collection, names[::SAMPLE_STEP]) if c}
        ranked = sorted(colls, key=lambda n: -len(item_links(colls[n])))
        chosen = sorted(ranked[:N_HELIOSTATS])
        print("sampled", len(colls), "chosen", {n: len(item_links(colls[n])) for n in chosen})
        jobs = [(BASE + "Weather/dwd-weather.h5", DATA / "dwd-weather.h5")]
        for name in chosen:
            for href in item_links(colls[name]):
                prefix = href.replace("-calibration-item-stac.json", "")
                image_id = prefix.split("/")[-1]
                for suffix in ("calibration-item-stac.json", "calibration-properties.json",
                               "cropped.png", "flux.png"):
                    jobs.append((f"{prefix}-{suffix}", DATA / name / f"{image_id}-{suffix}"))
        print("files", len(jobs), flush=True)
        results = list(pool.map(lambda job: fetch(*job), jobs))
    (DATA / "chosen.json").write_text(json.dumps(chosen))
    print("missing", sum(r is None for r in results), "seconds", round(time.time() - start))


if __name__ == "__main__":
    main()
