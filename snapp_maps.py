"""
Step 3: Make PNG choropleth maps of avoided deaths per year by county,
from ./outputs/snapp_deposition.csv:
  1 total + 3 per-pollutant + 3 per-land-type = 7 individual PNGs
  plus one combined 7-panel PNG.

All maps share the same scheme (Jenks-like Natural Breaks via mapclassify)
within each map (each has its own legend bins), CONUS-only, Albers Equal
Area projection (EPSG:5070).

Outputs:
  ./outputs/maps/snapp_map_total.png
  ./outputs/maps/snapp_map_pm25.png
  ./outputs/maps/snapp_map_nox.png
  ./outputs/maps/snapp_map_sox.png
  ./outputs/maps/snapp_map_forest.png
  ./outputs/maps/snapp_map_shrub.png
  ./outputs/maps/snapp_map_grass.png
  ./outputs/maps/snapp_maps_combined.png
"""

import os
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import LogNorm

DEP_CSV = "./outputs/snapp_deposition.csv"
COUNTIES = "../AQL_COPY_BEFORE_SECOND_RESUB/plots/tl_2014_us_county/tl_2014_us_county.shp"
OUT_DIR = "./outputs/maps"
NON_CONUS = {"02", "15", "60", "66", "69", "72", "78"}
CRS_PLOT = "EPSG:5070"  # NAD83 / Conus Albers
CMAP = "magma_r"

# Map metadata (column key, title, output filename)
PANELS = [
    ("total",  "Total avoided deaths/yr by county",                    "snapp_map_total.png"),
    ("PM2.5",  "Avoided deaths/yr from PM$_{2.5}$ deposition",         "snapp_map_pm25.png"),
    ("NOx",    "Avoided deaths/yr from NO$_x$ deposition",             "snapp_map_nox.png"),
    ("SOx",    "Avoided deaths/yr from SO$_x$ deposition",             "snapp_map_sox.png"),
    ("forest", "Avoided deaths/yr from forest (NLCD 41+42+43)",        "snapp_map_forest.png"),
    ("shrub",  "Avoided deaths/yr from shrub  (NLCD 52)",              "snapp_map_shrub.png"),
    ("grass",  "Avoided deaths/yr from grass  (NLCD 71)",              "snapp_map_grass.png"),
]


def load_data():
    dep = pd.read_csv(DEP_CSV)
    # Pivot to per-county totals for each panel
    by_pol = dep.groupby(["FIPS", "pollutant"])["deaths_avoided_per_yr"].sum().unstack(fill_value=0.0)
    by_pol.columns = list(by_pol.columns)
    by_land = dep.groupby(["FIPS", "land"])["deaths_avoided_per_yr"].sum().unstack(fill_value=0.0)
    by_land.columns = list(by_land.columns)
    total = dep.groupby("FIPS")["deaths_avoided_per_yr"].sum().rename("total")

    df = pd.concat([total, by_pol, by_land], axis=1).reset_index()
    return df


def load_counties():
    g = gpd.read_file(COUNTIES)
    g = g[~g["STATEFP"].isin(NON_CONUS)].copy()
    g["FIPS"] = g["GEOID"].astype(int)
    g = g.to_crs(CRS_PLOT)
    return g[["FIPS", "STATEFP", "geometry"]]


def state_borders(counties_gdf):
    """Dissolve counties to state polygons (for state boundary overlay)."""
    return counties_gdf.dissolve(by="STATEFP", as_index=False)[["STATEFP", "geometry"]]


def plot_choropleth(gdf, col, title, states, ax=None, cbar=True):
    """County-level choropleth with a continuous log-scaled colormap and
    state-border overlay. Counties with value <= 0 are drawn in light gray.
    """
    own_ax = ax is None
    if own_ax:
        fig, ax = plt.subplots(figsize=(11, 7))

    zero_mask = gdf[col] <= 0
    nonzero = gdf[~zero_mask].copy()

    if len(nonzero) == 0:
        ax.set_title(title)
        ax.set_axis_off()
        return ax

    vmin = max(nonzero[col].min(), 1e-4)
    vmax = nonzero[col].max()
    norm = LogNorm(vmin=vmin, vmax=vmax)

    # Zero-valued counties first, in light gray
    gdf[zero_mask].plot(
        ax=ax, facecolor="#eeeeee", edgecolor="none", linewidth=0.0
    )
    # Continuous-color choropleth for non-zero counties
    nonzero.plot(
        column=col,
        cmap=CMAP,
        norm=norm,
        ax=ax,
        edgecolor="none",
        linewidth=0.0,
        legend=False,
    )
    # County boundaries — very thin, white
    gdf.boundary.plot(ax=ax, color="white", linewidth=0.1)
    # State boundaries — darker, thicker
    states.boundary.plot(ax=ax, color="black", linewidth=0.5)

    if cbar:
        sm = mpl.cm.ScalarMappable(cmap=CMAP, norm=norm)
        sm.set_array([])
        cb = plt.colorbar(
            sm, ax=ax, shrink=0.55, pad=0.01, aspect=18,
            orientation="vertical",
        )
        cb.set_label("deaths / yr (log scale)", fontsize=9)
        cb.ax.tick_params(labelsize=8)

    ax.set_title(title, fontsize=12)
    ax.set_axis_off()
    return ax


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    vals = load_data()
    counties = load_counties()
    states = state_borders(counties)
    gdf = counties.merge(vals, on="FIPS", how="left")
    for col in ["total", "PM2.5", "NOx", "SOx", "forest", "shrub", "grass"]:
        gdf[col] = gdf[col].fillna(0.0)

    print(
        f"Data loaded: {len(gdf)} CONUS counties, "
        f"total deaths/yr = {gdf['total'].sum():,.0f}"
    )

    # --- Individual PNGs ---
    for col, title, fname in PANELS:
        fig, ax = plt.subplots(figsize=(11, 7))
        plot_choropleth(gdf, col, title, states, ax=ax)
        nonzero = (gdf[col] > 0).sum()
        ax.text(
            0.02, 0.98,
            f"counties >0: {nonzero:,} of {len(gdf):,}\n"
            f"sum: {gdf[col].sum():,.0f} deaths/yr",
            transform=ax.transAxes, va="top", ha="left",
            fontsize=8, color="#444444",
        )
        out_path = os.path.join(OUT_DIR, fname)
        fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"  wrote {out_path}")

    # --- Combined 7-panel figure ---
    fig, axes = plt.subplots(3, 3, figsize=(22, 14))
    axes = axes.flatten()
    for i, (col, title, _) in enumerate(PANELS):
        plot_choropleth(gdf, col, title, states, ax=axes[i])
    for j in range(len(PANELS), len(axes)):
        axes[j].set_axis_off()
    fig.suptitle(
        "Avoided deaths per year from current shrub/grass/forest deposition "
        "(NLCD 2023, CONUS)",
        fontsize=14, y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    out_path = os.path.join(OUT_DIR, "snapp_maps_combined.png")
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {out_path}")


if __name__ == "__main__":
    main()
