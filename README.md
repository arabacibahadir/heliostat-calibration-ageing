# Ageing of heliostat calibrations

Analysis code for the paper "Ageing of heliostat calibrations: pointing error, repair with fresh images and
recalibration interval from 360 heliostats". It measures how the pointing error of heliostats at the solar tower in
Jülich grows with the age of the calibration images, how well a few fresh images repair an old model, and what a longer
recalibration interval costs.

## Run

Python 3.11 or newer.

```bash
pip install -r requirements.txt
```

The records are included, so nothing has to be downloaded. The scripts write to `results/` and `figures/`. Order:

| Step | Command | Writes | Paper |
|---|---|---|---|
| 1 | `python3 compute.py PART` with `heliostats`, `ageing`, `repair`, `interval`, `pargmann`, `rolling` | `PART.csv`, `table_S1.csv` | Table 1, Table S1 |
| 2 | `python3 summary.py` | `numbers.json` | Sections 3.1, 3.3 to 3.5, Table A2 |
| 3 | `python3 checks.py` | `checks.json` | Ageing by year (3.1), shared shifts (3.2) |
| 4 | `python3 controls.py PART` with `season`, `empty`, `breaks`, `visits`, `replay`, `model`, `shared` | `controls_PART.json` | Tables 2 and 3, Sections 2.3 and 3.1 to 3.4 |
| 5 | `python3 preset_tests.py PART` with `group1`, `settings`, `order`, `group2`, `temperature` | `preset_PART.json` | Table 4, Table A1, Sections 3.4 and 4.3 |
| 6 | `python3 solar_one.py` | `solar_one.json` | Section 3.6 |
| 7 | `python3 figures.py` | `figures/` | Figures 1 to 5 |

Most parts take seconds to a minute on a laptop with ten cores. `controls.py breaks` needs about 15 minutes. The figures
use the Arial font.

## Files

- `records.py`: download from PAINT, tables in `data/`, record filter, measured mirror normal
- `kinematics.py`: rigid-body model with 13 parameters and its fit
- `heliostat.py`: linearised model, matched image pairs, search for the largest break, replay of the interval
- `time_tests.py`: repeat of the time tests of Pargmann et al. (2025)
- `preset/`: archive of the scripts of the preset tests as they were fixed before each test, with thresholds and SHA-256
  checksums. The code was fixed on 22 December 2026 at 15:21 UTC (test group 1), 15:44 UTC (order of calibration) and
  18:39 UTC (test group 2). The archive does not run on its own and leaves out `scope_scan.py`, from which only a rank
  correlation function was used. `preset_tests.py` repeats the tests in a short form.

## Data

- `data/records.csv.gz`: 57,536 calibration records of 361 heliostats (sun position, both published spot centres, motor
  counts). The filter in `records.py` keeps 56,859 of them.
- `data/heliostats.json`: group, position and actuator geometry of each heliostat
- `data/air_temperature.csv`: hourly air temperature at station 15000 of the German Weather Service, calculated from
  relative humidity and vapour pressure
- `results/`: the results behind the paper

The records come from the [PAINT database](https://paint-database.org) of the German Aerospace Center (DLR) and the
Karlsruhe Institute of Technology (KIT), which lists the licence CDLA-2.0
([text](https://cdla.dev/permissive-2-0/)). `python3 records.py download` and `python3 records.py build` rebuild the
tables from the source. The database may have changed since December 2026.

## Notes

- Heliostat AJ23 is kept apart and is not part of any group result.
- Errors are angles of the mirror normal in mrad. The reflected beam moves by about twice this angle.
- `controls_empty.json`, `controls_breaks.json` and `controls_replay.json` come from the code before it was
  arranged into this repository.
- For heliostat AS63 two positions of the largest break fit equally well. Rounding decides between them, which changes
  repair ratios for one side of the break by about 0.001.
