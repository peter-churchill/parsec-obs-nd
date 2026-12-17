#!/usr/bin/env python
"""Cut the stations needed for PARSEC-on-NorESM out of the hourly NorESM station file (run on abakus).

Keeps, for the chosen stations: the aerosol modes (NCONC, NMR, SIGMA, NACT_FRAC), droplets and cloud (AWNC,
FREQL, LCLOUD, CLDLIQ), updraft (WP2_CLUBB, WSUB), thermodynamics (T, PS, Q, RELHUM, Z3, PBLH, hybrid
coefficients), and every OsloAero mass tracer (interstitial and cloud-borne _OCW); drops deposition (DDF) and
emission (CLXF/CMXF) fields. Writes one small NetCDF to copy to Arrhenius.

    python noresm_station_subset.py                       # PAL and MHD
    python noresm_station_subset.py --stations PAL MHD SMR-II --out /share/pech2273/noresm_parsec_stations.nc
"""
import argparse
import re

import xarray as xr

SRC = "/share/sabl0586/all_stations_NorESM_OsloAero_prcp2szdst_f19_f19_noresmv211_corr_ilevall_levs_4Peter.nc"
KEEP = re.compile(r"^(NCONC\d+|NMR\d+|SIGMA\d+|NACT_FRAC\d+|AWNC|FREQL|LCLOUD|CLDLIQ|WP2_CLUBB|WSUB|T|PS|Q|"
                  r"Smax_incld|Smax_cldv|Smax_incld_supZero|"
                  r"RELHUM|Z3|PBLH|hyai|hybi|hyam|hybm|P0|"
                  r"(SO4|OM|BC|SS|DST|SOA|MSA)_[A-Z0-9]+(_OCW)?)$")
DROP = re.compile(r"(DDF|CLXF|CMXF)$")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--stations", nargs="+", default=["PAL", "MHD"])
    ap.add_argument("--out", default="/share/pech2273/noresm_parsec_PAL_MHD.nc")
    a = ap.parse_args()
    ds = xr.open_dataset(a.src)
    names = [str(s) for s in ds["station"].values]
    missing = [s for s in a.stations if s not in names]
    if missing:
        raise SystemExit(f"not in the file: {missing}; stations are {names}")
    keep = [v for v in ds.data_vars if KEEP.match(v) and not DROP.search(v)]
    sub = ds[keep].isel(station=[names.index(s) for s in a.stations])
    print(f"{len(keep)} variables, stations {a.stations}, time {str(sub.time.values[0])[:16]} .. "
          f"{str(sub.time.values[-1])[:16]} ({sub.sizes['time']} steps)")
    print("  tracers:", ", ".join(v for v in keep if re.match(r"(SO4|OM|BC|SS|DST|SOA|MSA)_", v)))
    sub.attrs.update(source=a.src, note="subset for PARSEC on NorESM aerosol (parsec-obs-nd)")
    sub = sub.load()
    try:                                   # compressed where netCDF4/h5netcdf is installed
        sub.to_netcdf(a.out, encoding={v: {"zlib": True, "complevel": 4} for v in sub.data_vars})
    except ValueError:                     # scipy backend (no netCDF4 in the env): NetCDF3, uncompressed
        sub.to_netcdf(a.out)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
