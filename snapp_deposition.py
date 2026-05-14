"""
Step 2: Compute the air-quality social value of pollutant deposition by current
shrub, grass, and forest cover (NLCD 2023), relative to a counterfactual where
those land covers do not exist.

Land-cover-to-i-Tree-table mapping mirrors run.py / the Lawler reclass:
  forest    = NLCD 41+42+43         -> i-Tree Landscape (forest) deposition
  rangeland = NLCD 52+71 combined    -> i-Tree Shrubland deposition
The Grassland i-Tree table is used by run.py only for pasture (NLCD 81), which
this counterfactual does not modify, so it isn't used here.

Inputs:
  ./outputs/snapp_pixels.csv             (from snapp_pixels.py)
  ./inputs/dep/Landscape_air_pollutant_removal_ranges.csv          (forest)
  ./inputs/dep/Shrubland_Landscape_air_pollutant_removal_ranges.csv (rangeland)
  ./inputs/rcm/rcm-gemm.csv              (ISRM mortality, per short ton)

Outputs:
  ./outputs/snapp_deposition.csv         per-pollutant × land-type breakdown
  Also prints a summary to stdout.

Methodology mirrors run.py's deposition functions:
  kg_removed/yr = area_km² × (g/m²) × 1000
  deaths_avoided/yr = kg_removed/yr × mortality_per_kg
  $ value = deaths_avoided/yr × VSL × totfactor

where totfactor accumulates over a 50-year horizon at 3% discount with the same
20-year cessation lag used in run.py.
"""

import os
import math
import numpy as np
import pandas as pd

# -------------- Config (kept identical to run.py defaults) --------------
AQM = "InMAP"
CR = "gemm"
DEP_PARAM = "mean"           # only 'mean' is provided for shrub/grass
HORIZON = 50
DISCOUNT = 0.97              # i.e., 3% discount rate
VSL_2006_M = 7.4             # $2006 millions, EPA central
VSL_INFLATION_06_TO_21 = 1.40
VSL = VSL_2006_M * VSL_INFLATION_06_TO_21 * 1_000_000  # $/death in 2021$
ONE_BILLION = 1_000_000_000.0

# 20-year cessation lag, same as run.py (length 50)
CESSATION = [
    0.3, 0.425, 0.55, 0.675, 0.8,
    0.813333333, 0.826666667, 0.84, 0.853333333,
    0.866666667, 0.88, 0.893333333, 0.906666667, 0.92, 0.933333333,
    0.946666667, 0.96, 0.973333333, 0.986666667, 0.999999997, 0.999999993,
    0.99999999, 0.999999987, 0.999999983, 0.99999998, 0.999999977,
    0.999999973, 0.99999997, 0.999999967, 0.999999963, 0.99999996,
    0.999999957, 0.999999953, 0.99999995, 0.99999995, 0.99999995, 0.99999995,
    0.99999995, 0.99999995, 0.99999995, 0.99999995, 0.99999995, 0.99999995,
    0.99999995, 0.99999995, 0.99999995, 0.99999995, 0.99999995, 0.99999995,
    0.99999995,
]
assert len(CESSATION) >= HORIZON

TOTFACTOR = sum(DISCOUNT ** t * CESSATION[t] for t in range(HORIZON))

# Mapping from our pollutant label to (isrm pollutant code, deposition column)
POLLUTANTS = {
    "PM2.5": ("pm25", "PM2.5" + DEP_PARAM),
    "NOx":   ("nox",  "NO2"  + DEP_PARAM),
    "SOx":   ("so2",  "SO2"  + DEP_PARAM),
}

# -------------- Data loaders --------------
PIXELS_CSV    = "./outputs/snapp_pixels.csv"
DEP_FOREST    = "./inputs/dep/Landscape_air_pollutant_removal_ranges.csv"
DEP_RANGELAND = "./inputs/dep/Shrubland_Landscape_air_pollutant_removal_ranges.csv"
ISRM_CSV      = "./inputs/rcm/rcm-gemm.csv"
OUT_CSV       = "./outputs/snapp_deposition.csv"


def load_isrm():
    isrm = pd.read_csv(ISRM_CSV)
    # Convert deaths per short ton -> deaths per kg
    isrm["mortality"] = isrm["mortality"] / 907.185
    isrm = isrm.rename(columns={"fips": "FIPS"})
    return isrm


def load_dep_table(path, kind):
    """Load an i-Tree deposition CSV and keep only FIPS + the three columns
    we need, then drop trailing blank columns (the Grassland file has some)."""
    df = pd.read_csv(path)
    keep = ["FIPS"] + [v[1] for v in POLLUTANTS.values()]
    missing = [c for c in keep if c not in df.columns]
    if missing:
        raise ValueError(f"{kind} deposition file missing columns: {missing}")
    return df[keep].copy()


# -------------- Core calc --------------
def deposition_value(area_col, dep_df, isrm, pixels, land_label):
    """Return per-county (FIPS, pollutant, kg_removed, deaths_avoided, dollars)
    rows for one land-use category (forest / shrub / grass).
    """
    rows = []
    # Pre-fill missing deposition rates with the column mean
    for _, dep_col in POLLUTANTS.values():
        dep_df[dep_col] = dep_df[dep_col].fillna(dep_df[dep_col].mean())

    base = pixels[["FIPS", area_col]].copy()
    base = base.merge(dep_df, on="FIPS", how="left")
    # Fill counties absent from the deposition table with the mean
    for _, dep_col in POLLUTANTS.values():
        base[dep_col] = base[dep_col].fillna(base[dep_col].mean())

    for label, (isrm_pol, dep_col) in POLLUTANTS.items():
        m = isrm[(isrm.pollutant == isrm_pol) &
                 (isrm.model == AQM) &
                 (isrm.crf == CR)][["FIPS", "mortality"]]
        df = base[["FIPS", area_col, dep_col]].merge(m, on="FIPS", how="left")
        df["mortality"] = df["mortality"].fillna(df["mortality"].mean())

        # kg removed/yr = km² × g/m² × 1000  (since 1 km² × 1 g/m² = 1e3 kg)
        df["kg"] = df[area_col] * df[dep_col] * 1000.0
        df["deaths"] = df["kg"] * df["mortality"]
        df["dollars_annual"] = df["deaths"] * VSL

        for _, r in df.iterrows():
            rows.append(
                {
                    "FIPS": int(r["FIPS"]),
                    "land": land_label,
                    "pollutant": label,
                    "area_km2": float(r[area_col]),
                    "dep_g_per_m2_yr": float(r[dep_col]),
                    "kg_removed_per_yr": float(r["kg"]),
                    "deaths_avoided_per_yr": float(r["deaths"]),
                    "dollars_annual": float(r["dollars_annual"]),
                }
            )
    return rows


def main():
    print(f"Discount factor (totfactor over {HORIZON} yr, 3%, w/ cessation): {TOTFACTOR:.4f}")
    print(f"VSL (2021$): ${VSL:,.0f}")

    pixels = pd.read_csv(PIXELS_CSV)
    print(f"Loaded pixel counts: {len(pixels)} counties")
    print(
        f"  Totals: forest={pixels['forest_km2'].sum():,.0f}, "
        f"shrub={pixels['shrub_km2'].sum():,.0f}, "
        f"grass={pixels['grass_km2'].sum():,.0f} km²"
    )

    dep_forest    = load_dep_table(DEP_FOREST, "forest")
    dep_rangeland = load_dep_table(DEP_RANGELAND, "rangeland")
    print(
        f"Loaded deposition tables: "
        f"forest(Landscape)={len(dep_forest)}, "
        f"rangeland(Shrubland)={len(dep_rangeland)}"
    )

    isrm = load_isrm()
    print(f"Loaded ISRM mortality rows: {len(isrm)} (filtering to {AQM}/{CR})")

    # Strict run.py-alignment: shrub and grass both use the Shrubland (i-Tree
    # rangeland) deposition table; forest uses Landscape.
    rows = []
    rows += deposition_value("forest_km2", dep_forest,    isrm, pixels, "forest")
    rows += deposition_value("shrub_km2",  dep_rangeland, isrm, pixels, "shrub")
    rows += deposition_value("grass_km2",  dep_rangeland, isrm, pixels, "grass")

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)
    print(f"Wrote {OUT_CSV} ({len(out):,} rows)")

    # ---------- 1-year summary ----------
    summary = (
        out.groupby(["land", "pollutant"])
        .agg(
            kg_per_yr=("kg_removed_per_yr", "sum"),
            deaths_per_yr=("deaths_avoided_per_yr", "sum"),
            dollars_annual=("dollars_annual", "sum"),
        )
        .reset_index()
    )
    summary["bn_annual"] = summary["dollars_annual"] / ONE_BILLION

    print("\n=== Per land × pollutant (1-yr) ===")
    print(
        summary[["land", "pollutant", "deaths_per_yr", "bn_annual"]]
        .to_string(index=False, float_format=lambda x: f"{x:,.3f}")
    )

    tot_by_pollutant = (
        summary.groupby("pollutant")[["deaths_per_yr", "bn_annual"]]
        .sum().reset_index()
    )
    print("\n=== Totals by pollutant ===")
    print(tot_by_pollutant.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))

    tot_by_land = (
        summary.groupby("land")[["deaths_per_yr", "bn_annual"]]
        .sum().reset_index()
    )
    print("\n=== Totals by land type ===")
    print(tot_by_land.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))

    grand_deaths = summary["deaths_per_yr"].sum()
    grand_bn = summary["bn_annual"].sum()
    print("\n=== Grand totals (1-yr) ===")
    print(f"  Avoided deaths per year: {grand_deaths:,.0f}")
    print(f"  1-yr value (2021$ bn):    {grand_bn:,.2f}")
    print(
        "\n(Forest = NLCD 41+42+43 → i-Tree Landscape; shrub = NLCD 52 and\n"
        " grass = NLCD 71, both → i-Tree Shrubland — matching run.py's\n"
        " Lawler reclass mapping.)"
    )


if __name__ == "__main__":
    main()
