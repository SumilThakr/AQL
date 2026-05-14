"""
Step 1: Count shrub / grass / forest pixels per county from the 2023 Annual NLCD
TIFF and convert to km² per county.

Input:
  ../SNAPP/Annual_NLCD_LndCov_2023_CU_C1V0.tif    (NLCD 2023, 30 m, Albers)
  ../AQL_COPY_BEFORE_SECOND_RESUB/plots/tl_2014_us_county/tl_2014_us_county.shp

Output:
  ./outputs/snapp_pixels.csv with columns:
      FIPS, forest_km2, shrub_km2, grass_km2

NLCD class codes used:
  Forest    = 41 (Deciduous) + 42 (Evergreen) + 43 (Mixed)
  Shrub     = 52 (Shrub/Scrub)
  Grass     = 71 (Grassland/Herbaceous)

Each 30 m pixel = 900 m² = 9.0e-4 km².
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds, Window
from rasterio.features import rasterize
import geopandas as gpd

TIFF = "../SNAPP/Annual_NLCD_LndCov_2023_CU_C1V0.tif"
COUNTIES = "../AQL_COPY_BEFORE_SECOND_RESUB/plots/tl_2014_us_county/tl_2014_us_county.shp"
OUT_CSV = "./outputs/snapp_pixels.csv"

# Exclude non-CONUS state FPs: Alaska, Hawaii, PR, territories
NON_CONUS = {"02", "15", "60", "66", "69", "72", "78"}

FOREST_CLASSES = (41, 42, 43)
SHRUB_CLASSES = (52,)
GRASS_CLASSES = (71,)

PIXEL_AREA_KM2 = 30.0 * 30.0 / 1.0e6  # 9.0e-4 km² per pixel


def window_intersection(win, src_width, src_height):
    """Clip a Window to the raster extent. Returns None if empty."""
    col_off = max(0, int(np.floor(win.col_off)))
    row_off = max(0, int(np.floor(win.row_off)))
    col_end = min(src_width, int(np.ceil(win.col_off + win.width)))
    row_end = min(src_height, int(np.ceil(win.row_off + win.height)))
    if col_end <= col_off or row_end <= row_off:
        return None
    return Window(col_off, row_off, col_end - col_off, row_end - row_off)


def main():
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)

    print(f"Opening raster: {TIFF}")
    src = rasterio.open(TIFF)
    print(f"  CRS:        {src.crs.to_string() if src.crs else '(none)'}")
    print(f"  Size:       {src.width} x {src.height}")
    print(f"  Pixel:      {src.transform.a} m x {abs(src.transform.e)} m")
    print(f"  NoData:     {src.nodata}")

    print(f"Reading counties: {COUNTIES}")
    counties = gpd.read_file(COUNTIES)
    print(f"  Loaded {len(counties)} counties in {counties.crs}")

    counties = counties[~counties["STATEFP"].isin(NON_CONUS)].copy()
    print(f"  Restricted to CONUS: {len(counties)} counties")

    print("  Reprojecting counties to raster CRS...")
    counties = counties.to_crs(src.crs)

    counties["GEOID"] = counties["GEOID"].astype(str)
    counties["FIPS"] = counties["GEOID"].astype(int)
    counties = counties.sort_values("FIPS").reset_index(drop=True)

    rows = []
    t0 = time.time()
    n = len(counties)
    skipped = 0

    for i, row in counties.iterrows():
        geom = row.geometry
        fips = int(row["FIPS"])
        if geom is None or geom.is_empty:
            skipped += 1
            continue

        minx, miny, maxx, maxy = geom.bounds
        try:
            win = from_bounds(minx, miny, maxx, maxy, transform=src.transform)
        except Exception:
            skipped += 1
            continue

        win = window_intersection(win, src.width, src.height)
        if win is None:
            skipped += 1
            continue

        data = src.read(1, window=win)
        win_transform = src.window_transform(win)

        # Rasterize this county's geometry to the same window (center-based).
        mask = rasterize(
            [(geom, 1)],
            out_shape=data.shape,
            transform=win_transform,
            fill=0,
            dtype="uint8",
            all_touched=False,
        )
        if mask.sum() == 0:
            skipped += 1
            continue

        inside = data[mask == 1]

        # Count classes
        forest = int(np.isin(inside, FOREST_CLASSES).sum())
        shrub = int(np.isin(inside, SHRUB_CLASSES).sum())
        grass = int(np.isin(inside, GRASS_CLASSES).sum())

        rows.append(
            {
                "FIPS": fips,
                "forest_px": forest,
                "shrub_px": shrub,
                "grass_px": grass,
            }
        )

        if (i + 1) % 100 == 0 or (i + 1) == n:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (n - (i + 1)) / rate if rate > 0 else 0
            print(
                f"  [{i+1:4d}/{n}] FIPS={fips} elapsed={elapsed:6.1f}s "
                f"rate={rate:5.2f}/s ETA={eta:6.0f}s",
                flush=True,
            )

    src.close()

    print(f"Done. Wrote {len(rows)} counties, skipped {skipped}.")
    df = pd.DataFrame(rows)
    df["forest_km2"] = df["forest_px"] * PIXEL_AREA_KM2
    df["shrub_km2"] = df["shrub_px"] * PIXEL_AREA_KM2
    df["grass_km2"] = df["grass_px"] * PIXEL_AREA_KM2

    out = df[["FIPS", "forest_km2", "shrub_km2", "grass_km2"]]
    out.to_csv(OUT_CSV, index=False)
    print(f"Wrote {OUT_CSV}")
    print(
        f"  Totals (km²): forest={out['forest_km2'].sum():,.0f}, "
        f"shrub={out['shrub_km2'].sum():,.0f}, "
        f"grass={out['grass_km2'].sum():,.0f}"
    )


if __name__ == "__main__":
    main()
