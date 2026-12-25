"""Preset test of the calibration order on the 60 heliostats of replicate.py (without AJ23).

Written on 2026-12-22 after schedule.py was developed on the first 80 heliostats and before it was run
on these 60. They were used before for the ageing test, never for a calibration order.
Primary comparison, chosen on the first 80 heliostats: 20 % of the available heliostats per week,
mean light loss, rule "adaptive far" (learned drift rate, sun position, distance) against "oldest".
First 80 heliostats: 0.74 [0.64, 0.88].
Decision, interval over heliostats:
- SMART ORDER WINS  if the upper limit is below 0.95
- NO REAL GAIN      if the lower limit is above 0.95
- UNCLEAR           otherwise
Learning itself counts only if "adaptive far" against "oldest far" also has an upper limit below 1.
"""
from pathlib import Path

import pandas as pd

import schedule

DATA = Path(__file__).parent / "data"

if __name__ == "__main__":
    t = pd.read_csv(DATA / "records.csv", parse_dates=["time"])
    r = schedule.run(t[t["heliostat"] != "AJ23"], DATA / "properties")
    print(schedule.summary(r).to_string())
    main = schedule.compare(r, "adaptive far", "oldest", 0.2, "loss")
    learn = schedule.compare(r, "adaptive far", "oldest far", 0.2, "loss")
    print("PRIMARY adaptive far / oldest: %.2f [%.2f, %.2f]" % main)
    print("LEARNING adaptive far / oldest far: %.2f [%.2f, %.2f]" % learn, "counts" if learn[2] < 1 else "does not count")
    print("DECISION:", "SMART ORDER WINS" if main[2] < 0.95 else "NO REAL GAIN" if main[1] > 0.95 else "UNCLEAR")
    for share in (0.05, 0.1, 0.2, 0.4):
        for metric in ("error", "loss"):
            print(share, metric, "against oldest:", " | ".join(f"{a} " + "%.2f [%.2f, %.2f]" % schedule.compare(r, a, "oldest", share, metric) for a in ("random", "oldest far", "adaptive", "adaptive far", "oracle loss")))
