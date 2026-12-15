#!/usr/bin/env python
"""Inventory for running PARSEC on NorESM and EC-Earth aerosol at the observation sites (same hours).

Answers, without loading any data arrays:
  1. what each model's files hold: variables with dims, units and long names, time range and step
  2. which variables could give per-mode aerosol composition, the sub-grid updraft, cloud droplet number,
     cloud fraction and thermodynamics (keyword search, printed per group)
  3. the grid cell nearest each ground site (and its distance), and how many of the site's observed cloud
     hours (inputs/<site>_parcel_inputs.nc) fall inside each model's period

Writes results/model_inventory/<model>_variables.csv and site_overlap.csv, and prints a summary.

Run on Arrhenius from the repo root (paths are the defaults; change them if your layout differs):
    python model_inventory.py
    python model_inventory.py --noresm-dir /path/to/h1_extracted --ecearth-glob "/path/ecearth_combined_*.nc"
"""
import netCDF4  # noqa: F401  first, before numpy (see the other scripts)
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sites import SITE_COORDS, SITES  # noqa: E402

BASE = "/nobackup/proj/disk/bolinc/personal/petchu"
OUT = os.path.join(HERE, "results", "model_inventory")
try:                                    # cftime decoding (model calendars are often noleap), newer and older xarray
    TIME_CODER = xr.coders.CFDatetimeCoder(use_cftime=True)
except AttributeError:
    TIME_CODER = True

GROUPS = {   # keyword regexes (case-insensitive) for the variables PARSEC would need
    "aerosol modes": r"^(nconc|nmr|sigma|nact|num_|n_|rad|rwet|rdry|r_|mode)",
    "composition": r"(so4|sulf|om_|oc|pom|soa|bc|dst|dust|du_|ss_|salt|nacl|msa|nh4|no3|mmr|hygro|kappa|vol)",
    "updraft": r"(wsub|wp2|w2|wvar|sigw|omega|updraft|w_)",
    "droplets": r"(awnc|cdnc|nd|numliq|ncl|cdn|reff|arel)",
    "cloud": r"(freql|lcloud|cloud|cldliq|clw|lwc|cc_|cfrac|frac)",
    "thermo": r"^(t|ta|ps|p|pres|z3|z|geop|q|hus|relhum|rh|hyai|hybi|hyam|hybm|p0|ap|b|lev)$|temp|press",
}


def times_of(ds):
    """Time axis as a pandas DatetimeIndex (cftime calendars converted), or None."""
    if "time" not in ds.coords and "time" not in ds.variables:
        return None
    t = ds.indexes.get("time")
    if t is None:
        return None
    try:
        return pd.DatetimeIndex(t.to_datetimeindex()) if hasattr(t, "to_datetimeindex") else pd.DatetimeIndex(t)
    except Exception:                                                               # noqa: BLE001
        return pd.DatetimeIndex([pd.Timestamp(str(x)) for x in t])


def describe(files, label):
    rows, times = [], []
    for f in files:
        try:
            with xr.open_dataset(f, decode_times=TIME_CODER) as ds:
                t = times_of(ds)
                if t is not None and len(t):
                    times.append(t)
                for v in ds.data_vars:
                    da = ds[v]
                    rows.append(dict(file=os.path.basename(f), var=v, dims=",".join(da.dims),
                                     shape="x".join(map(str, da.shape)), units=da.attrs.get("units", ""),
                                     long_name=str(da.attrs.get("long_name", ""))[:80]))
        except Exception as ex:                                                     # noqa: BLE001
            print(f"  {label}: cannot open {os.path.basename(f)}: {str(ex)[:100]}")
    tab = pd.DataFrame(rows).drop_duplicates("var") if rows else pd.DataFrame()
    t = pd.DatetimeIndex(np.unique(np.concatenate([x.values for x in times]))) if times else None
    return tab, t


def grid_of(files):
    for f in files:
        try:
            with xr.open_dataset(f, decode_times=False) as ds:
                lat = next((ds[n].values for n in ("lat", "latitude", "nav_lat") if n in ds.variables), None)
                lon = next((ds[n].values for n in ("lon", "longitude", "nav_lon") if n in ds.variables), None)
                if lat is not None and lon is not None:
                    return np.asarray(lat, float), np.asarray(lon, float)
        except Exception:                                                           # noqa: BLE001
            continue
    return None, None


def nearest(lat, lon, plat, plon):
    """Nearest grid point (1-D lat/lon axes, or 2-D fields) and great-circle distance in km."""
    lo = lon % 360 if np.nanmax(lon) > 180 else lon
    plo = plon % 360 if np.nanmax(lon) > 180 else plon
    if lat.ndim == 1 and lon.ndim == 1:
        i, j = int(np.argmin(np.abs(lat - plat))), int(np.argmin(np.abs(((lo - plo + 180) % 360) - 180)))
        glat, glon = lat[i], lon[j]
    else:
        d = (lat - plat) ** 2 + (((lo - plo + 180) % 360) - 180) ** 2 * np.cos(np.radians(plat)) ** 2
        i, j = np.unravel_index(np.nanargmin(d), d.shape)
        glat, glon = lat[i, j], lon[i, j]
    p1, p2, dl = np.radians(plat), np.radians(glat), np.radians(((glon - plon + 180) % 360) - 180)
    km = 6371.0 * np.arccos(np.clip(np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(dl), -1, 1))
    return float(glat), float(glon), km


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--noresm-dir", default=os.path.join(BASE, "data/noresm/h1_extracted"))
    ap.add_argument("--ecearth-glob", default=os.path.join(BASE, "derived/ecearth/combined/ecearth_combined_*.nc"))
    ap.add_argument("--ecearth-raw", default=os.path.join(BASE, "data/ecearth/global"),
                    help="folder with any other EC-Earth files (TM5/IFS) to search for composition/updraft")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    sets = {"noresm": sorted(glob.glob(os.path.join(a.noresm_dir, "*.nc"))),
            "ecearth": sorted(glob.glob(a.ecearth_glob)),
            "ecearth_raw": sorted(glob.glob(os.path.join(a.ecearth_raw, "**", "*.nc"), recursive=True))[:400]}
    periods, grids = {}, {}
    for name, files in sets.items():
        print(f"\n=== {name}: {len(files)} files" + (f" (first: {files[0]})" if files else ""))
        if not files:
            continue
        tab, t = describe(files, name)
        if len(tab):
            tab.to_csv(os.path.join(OUT, f"{name}_variables.csv"), index=False)
        if t is not None and len(t) > 1:
            step = pd.Series(t).diff().median()
            periods[name] = (t.min(), t.max(), t)
            print(f"  time {t.min()} .. {t.max()}, {len(t)} steps, median step {step}")
        grids[name] = grid_of(files)
        if len(tab):
            print(f"  {len(tab)} variables; by group (keyword search, check by eye):")
            for g, rx in GROUPS.items():
                hit = tab[tab["var"].str.contains(rx, flags=re.I, regex=True)]
                if len(hit):
                    names = ", ".join(f"{r['var']}[{r['dims']}]" for _, r in hit.head(40).iterrows())
                    print(f"   {g:14s} ({len(hit)}): {names}{' ...' if len(hit) > 40 else ''}")

    # sites: nearest cell and overlap with each model period
    rows = []
    for s, cfg in SITES.items():
        if cfg["kind"] == "aircraft":
            continue
        p = os.path.join(HERE, "inputs", f"{s}_parcel_inputs.nc")
        hours = None
        if os.path.exists(p):
            with xr.open_dataset(p) as d:
                hours = pd.DatetimeIndex(d["hour"].values)
        lat, lon, _ = SITE_COORDS[s]
        row = dict(site=s, kind=cfg["kind"], lat=lat, lon=lon, obs_hours=0 if hours is None else len(hours),
                   obs_first=None if hours is None else hours.min(), obs_last=None if hours is None else hours.max())
        for name in ("noresm", "ecearth"):
            if name in periods and hours is not None:
                t0, t1, t = periods[name]
                inside = hours[(hours >= t0) & (hours <= t1)]
                step = pd.Series(t).diff().median()
                near = pd.Series(t).searchsorted(inside)            # model steps within half a step of an obs hour
                ok = 0
                for h, k in zip(inside, near):
                    cands = [t[i] for i in (k - 1, k) if 0 <= i < len(t)]
                    ok += any(abs(c - h) <= step / 2 for c in cands)
                row[f"{name}_hours"] = ok
            if name in grids and grids[name][0] is not None:
                glat, glon, km = nearest(*grids[name], lat, lon)
                row[f"{name}_cell"] = f"{glat:.2f},{glon:.2f}"
                row[f"{name}_km"] = round(km)
        rows.append(row)
    ov = pd.DataFrame(rows)
    ov.to_csv(os.path.join(OUT, "site_overlap.csv"), index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print("\n=== ground sites: observed cloud hours matched to a model time step, nearest cell")
        print(ov.drop(columns=["lat", "lon"]).to_string(index=False))
    print(f"\n-> {os.path.relpath(OUT, HERE)}/")


if __name__ == "__main__":
    main()
