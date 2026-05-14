"""
Step 4: 1-year sensitivity table for the SNAPP deposition analysis. Holds the
land-cover-to-i-Tree-table mapping aligned to run.py (forest -> Landscape,
shrub/grass -> Shrubland) and varies one input at a time relative to a central
case.

Varied inputs:
  AQ model (RCM)        : InMAP / AP2 / EASIUR
  Concentration-response: gemm / acs / h6s
  VSL (2006$ M)         : 2.7 / 7.4 / 12.1   (i.e. EPA central +/- 1 stdev)
  Deposition param       : min / mean / max  (only forest table has min/max;
                                              shrub & grass always use mean)

Central case: InMAP, gemm, VSL=7.4, dep=mean. Each sensitivity row varies one
parameter and holds the rest at central.

Outputs:
  ./outputs/snapp_sensitivity.csv     (machine-readable)
  stdout                              (formatted tables)
"""

import os
import pandas as pd
import numpy as np

PIXELS_CSV    = "./outputs/snapp_pixels.csv"
DEP_FOREST    = "./inputs/dep/Landscape_air_pollutant_removal_ranges.csv"
DEP_RANGELAND = "./inputs/dep/Shrubland_Landscape_air_pollutant_removal_ranges.csv"
ISRM_CSV      = "./inputs/rcm/rcm-gemm.csv"
OUT_CSV       = "./outputs/snapp_sensitivity.csv"

VSL_INFLATION_06_TO_21 = 1.40   # BLS CPI calc, $1 (2006) -> $1.40 (2021)
ONE_BILLION = 1_000_000_000.0

POLLUTANTS = {
    # label -> (ISRM pollutant code, deposition column stem)
    "PM2.5": ("pm25", "PM2.5"),
    "NOx":   ("nox",  "NO2"),
    "SOx":   ("so2",  "SO2"),
}

# Central / "best estimate" case
CENTRAL = dict(model="InMAP", crf="gemm", vsl_2006=7.4, dep_param="mean")


def load_pixels():
    return pd.read_csv(PIXELS_CSV)


def load_isrm():
    isrm = pd.read_csv(ISRM_CSV)
    isrm["mortality"] = isrm["mortality"] / 907.185
    isrm = isrm.rename(columns={"fips": "FIPS"})
    return isrm


def load_dep(path):
    return pd.read_csv(path)


def dep_col(df, stem, dep_param):
    """Return the deposition column from `df` for the requested stem and
    param, falling back to 'mean' if the requested column is absent (e.g.
    shrub/grass tables don't have min/max)."""
    target = f"{stem}{dep_param}"
    if target in df.columns:
        return target
    return f"{stem}mean"


def compute_one(pixels, dep_forest, dep_rangeland, isrm, params):
    """Return per-pollutant per-land deaths and $ for one parameter combo."""
    model     = params["model"]
    crf       = params["crf"]
    vsl_2006  = params["vsl_2006"]
    dep_param = params["dep_param"]

    vsl = vsl_2006 * VSL_INFLATION_06_TO_21 * 1_000_000

    isrm_f = isrm[(isrm.model == model) & (isrm.crf == crf)]

    out = []
    for label, (pol, stem) in POLLUTANTS.items():
        m = isrm_f[isrm_f.pollutant == pol][["FIPS", "mortality"]].copy()
        if len(m) == 0:
            # No matching rows for this model/crf/pollutant - skip
            continue

        for land_label, area_col, dep_table in [
            ("forest", "forest_km2", dep_forest),
            ("shrub",  "shrub_km2",  dep_rangeland),
            ("grass",  "grass_km2",  dep_rangeland),
        ]:
            col = dep_col(dep_table, stem, dep_param)
            d = dep_table[["FIPS", col]].copy()
            d[col] = d[col].fillna(d[col].mean())

            df = (
                pixels[["FIPS", area_col]]
                .merge(d, on="FIPS", how="left")
                .merge(m, on="FIPS", how="left")
            )
            df[col] = df[col].fillna(df[col].mean())
            df["mortality"] = df["mortality"].fillna(df["mortality"].mean())

            kg = df[area_col] * df[col] * 1000.0
            deaths = (kg * df["mortality"]).sum()
            out.append(
                {
                    "land": land_label,
                    "pollutant": label,
                    "deaths_per_yr": deaths,
                    "bn_annual": deaths * vsl / ONE_BILLION,
                }
            )

    return pd.DataFrame(out)


def summarize(df):
    if len(df) == 0:
        return {k: float("nan") for k in (
            "deaths", "bn_total",
            "bn_PM2.5", "bn_NOx", "bn_SOx",
            "bn_forest", "bn_shrub", "bn_grass",
            "deaths_PM2.5", "deaths_NOx", "deaths_SOx",
        )}
    total_deaths = df["deaths_per_yr"].sum()
    total_bn = df["bn_annual"].sum()
    by_pol = df.groupby("pollutant")["bn_annual"].sum().to_dict()
    by_land = df.groupby("land")["bn_annual"].sum().to_dict()
    deaths_pol = df.groupby("pollutant")["deaths_per_yr"].sum().to_dict()
    return {
        "deaths": total_deaths,
        "bn_total": total_bn,
        "bn_PM2.5": by_pol.get("PM2.5", 0.0),
        "bn_NOx":   by_pol.get("NOx", 0.0),
        "bn_SOx":   by_pol.get("SOx", 0.0),
        "bn_forest": by_land.get("forest", 0.0),
        "bn_shrub":  by_land.get("shrub", 0.0),
        "bn_grass":  by_land.get("grass", 0.0),
        "deaths_PM2.5": deaths_pol.get("PM2.5", 0.0),
        "deaths_NOx":   deaths_pol.get("NOx", 0.0),
        "deaths_SOx":   deaths_pol.get("SOx", 0.0),
    }


def main():
    pixels         = load_pixels()
    dep_forest     = load_dep(DEP_FOREST)
    dep_rangeland  = load_dep(DEP_RANGELAND)
    isrm           = load_isrm()

    # Build the list of (label, params) rows.
    # Note: GEMM is only available for InMAP in the ISRM data; AP2 and EASIUR
    # only have ACS and H6S. So AQM swaps are paired with a valid CRF.
    runs = []
    runs.append(("Central case",                 CENTRAL))
    # VSL
    runs.append(("VSL low  (2.7  2006$M)",       {**CENTRAL, "vsl_2006": 2.7}))
    runs.append(("VSL high (12.1 2006$M)",       {**CENTRAL, "vsl_2006": 12.1}))
    # CRF (InMAP only)
    runs.append(("CRF = ACS  (InMAP)",           {**CENTRAL, "crf": "acs"}))
    runs.append(("CRF = H6S  (InMAP)",           {**CENTRAL, "crf": "h6s"}))
    # AQM swaps (paired with ACS, the only CRF common to all three RCMs)
    runs.append(("AQM = AP2     w/ ACS",         {**CENTRAL, "model": "AP2",    "crf": "acs"}))
    runs.append(("AQM = AP2     w/ H6S",         {**CENTRAL, "model": "AP2",    "crf": "h6s"}))
    runs.append(("AQM = EASIUR  w/ ACS",         {**CENTRAL, "model": "EASIUR", "crf": "acs"}))
    runs.append(("AQM = EASIUR  w/ H6S",         {**CENTRAL, "model": "EASIUR", "crf": "h6s"}))
    # Deposition (forest table only — shrub/grass always at mean)
    runs.append(("Dep param = min (forest)",     {**CENTRAL, "dep_param": "min"}))
    runs.append(("Dep param = max (forest)",     {**CENTRAL, "dep_param": "max"}))

    rows = []
    for label, params in runs:
        df = compute_one(pixels, dep_forest, dep_rangeland, isrm, params)
        s = summarize(df)
        rows.append({"case": label, **params, **s})
        print(f"  ran: {label}")

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)
    print(f"\nWrote {OUT_CSV}")

    fmt = lambda x: f"{x:,.2f}"
    fmt0 = lambda x: f"{x:,.0f}"

    print("\n=== Sensitivity (1-yr): totals + breakdown by land ===")
    print(
        out[
            [
                "case", "model", "crf", "vsl_2006", "dep_param",
                "deaths", "bn_total", "bn_forest", "bn_shrub", "bn_grass",
            ]
        ]
        .rename(columns={
            "vsl_2006": "vsl06",
            "deaths": "deaths/yr",
            "bn_total": "$bn total",
            "bn_forest": "$bn forest",
            "bn_shrub": "$bn shrub",
            "bn_grass": "$bn grass",
        })
        .to_string(index=False, formatters={
            "deaths/yr":  fmt0,
            "$bn total":  fmt,
            "$bn forest": fmt,
            "$bn shrub":  fmt,
            "$bn grass":  fmt,
            "vsl06":      lambda x: f"{x:.1f}",
        })
    )

    print("\n=== Sensitivity (1-yr): breakdown by pollutant ===")
    print(
        out[
            [
                "case", "model", "crf", "vsl_2006", "dep_param",
                "bn_total", "bn_PM2.5", "bn_NOx", "bn_SOx",
            ]
        ]
        .rename(columns={
            "vsl_2006": "vsl06",
            "bn_total": "$bn total",
            "bn_PM2.5": "$bn PM2.5",
            "bn_NOx":   "$bn NOx",
            "bn_SOx":   "$bn SOx",
        })
        .to_string(index=False, formatters={
            "$bn total":  fmt,
            "$bn PM2.5":  fmt,
            "$bn NOx":    fmt,
            "$bn SOx":    fmt,
            "vsl06":      lambda x: f"{x:.1f}",
        })
    )


if __name__ == "__main__":
    main()
