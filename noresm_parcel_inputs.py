#!/usr/bin/env python
"""PARSEC inputs from NorESM (OsloAero) at observation sites, on the model steps matching observed cloud hours.

The model run is nudged, so a model time step means the same weather as the observation. For each site:

  hours       the 3-hourly model steps within 1.5 h of an observed cloud hour (inputs/<site>_parcel_inputs.nc),
              kept where the model itself has liquid cloud: the lowest level (nearest the surface) with
              FREQL >= --freql (0.8) above --pmin hPa. That level is the model's cloud base for the parcel.
  aerosol     the model's own modes at cloud base (NCONC, NMR = number median radius, SIGMA), summed into
              dN/dlogDp on the same 10-1000 nm grid as the measurements, so fit_pnsd.py fits it into PARSEC's
              four modes exactly as it does a measured spectrum. All modes are used by default, as in the
              CCN-CDNC closure; --exclude leaves some out (the fresh BC/OM modes 12 and 14 get the bulk
              internal-mixture composition like the rest, so PARSEC treats them as more hygroscopic than
              NorESM does: --exclude 12 14 is the sensitivity run).
  composition NorComposition (PeterChurchillFunctions.py): interstitial + cloud-borne (_OCW) mass in five bulk
              classes (OA, SO4, sea salt A1+A2, dust A2, BC) at cloud base, one internal mixture for all modes;
              mapped to PARSEC's order with sulfate as (NH4)2SO4 (no ammonium in the model, as for CAMS).
  thermo      T and p at the cloud-base level (p = hyam*P0 + hybm*PS where the hybrid coefficients exist).
  updraft     sigma_w = sqrt(WP2_CLUBB) at cloud base (mean of the two interfaces around the level), w_mean 0,
              written as updrafts_noresm/<site>_w_cloudbase.nc for weight_updrafts.py (WSUB is floored at
              0.2 m/s, so it is kept only for reference).
  model Nd    AWNC / FREQL at cloud base: stored as Nd_obs, so compare_nd.py compares parcel Nd with the
              model's own droplet number.

Writes inputs_noresm/<site>_parcel_inputs.nc (same layout as inputs/, kept in its own folder so that
build_thermo / build_composition / build_updrafts never touch it) and updrafts_noresm/<site>_w_cloudbase.nc.

    python noresm_parcel_inputs.py --model-file inputs/noresm_parsec_PAL_MHD.nc
"""
import netCDF4  # noqa: F401  first, before numpy
import argparse
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sites import SITES, SPECIES  # noqa: E402

GRID_NM = np.logspace(1, 3, 81)                     # pnsd_tools.GRID_NM (10-1000 nm, 40 per decade)
STATION = {"pallas": "PAL", "mace-head": "MHD"}      # parcel site -> station name in the NorESM station file
M_SO4, M_AS = 96.06, 132.14

# NorComposition (PeterChurchillFunctions.py), unchanged lists
COMPOSITION = {
    "oc": ["SOA_NA", "SOA_A1", "OM_AC", "OM_AI", "OM_NI",
           "SOA_NA_OCW", "SOA_A1_OCW", "OM_AC_OCW", "OM_AI_OCW", "OM_NI_OCW"],
    "so4": ["SO4_NA", "SO4_A1", "SO4_A2", "SO4_AC", "SO4_PR",
            "SO4_NA_OCW", "SO4_A1_OCW", "SO4_A2_OCW", "SO4_AC_OCW", "SO4_PR_OCW"],
    "seasalt": ["SS_A1", "SS_A2", "SS_A1_OCW", "SS_A2_OCW"],
    "dust": ["DST_A2", "DST_A2_OCW"],
    "bc": ["BC_N", "BC_AX", "BC_NI", "BC_A", "BC_AI", "BC_AC",
           "BC_N_OCW", "BC_NI_OCW", "BC_A_OCW", "BC_AI_OCW", "BC_AC_OCW"],
}


def model_times(ds):
    t = ds.indexes["time"]
    if hasattr(t, "to_datetimeindex"):
        try:
            return pd.DatetimeIndex(t.to_datetimeindex(time_unit="ns"))
        except TypeError:                                   # older xarray: no time_unit keyword
            return pd.DatetimeIndex(t.to_datetimeindex())
    return pd.DatetimeIndex(t)


def to_cm3(x, name):
    """NorESM number fields come as m-3 or cm-3 depending on the field: decide from the magnitude."""
    med = np.nanmedian(x[np.isfinite(x) & (x > 0)]) if np.any(np.isfinite(x) & (x > 0)) else np.nan
    if med > 1e5:
        print(f"   {name}: median {med:.3g}, taken as m-3 -> cm-3")
        return x * 1e-6
    return x


def matched_steps(tm, hours, tol=pd.Timedelta("90min")):
    """Model step index nearest each observed hour, within tol; unique steps and how many hours each covers."""
    pos = tm.searchsorted(hours)
    idx = []
    for h, k in zip(hours, pos):
        c = [i for i in (k - 1, k) if 0 <= i < len(tm)]
        if c:
            best = min(c, key=lambda i: abs(tm[i] - h))
            if abs(tm[best] - h) <= tol:
                idx.append(best)
    s = pd.Series(idx).value_counts().sort_index()
    return s.index.to_numpy(), s.to_numpy()


def build(site, ds, a):
    st = STATION[site]
    obs = os.path.join(HERE, "inputs", f"{site}_parcel_inputs.nc")
    with xr.open_dataset(obs) as o:
        hours = pd.DatetimeIndex(o["hour"].values)
    d = ds.sel(station=st)
    tm = model_times(d)
    steps, n_obs = matched_steps(tm, hours)
    print(f"\n{site} ({st}): {len(hours)} observed cloud hours, {len(steps)} model steps within 1.5 h")
    if not len(steps):
        return

    lev = d["lev"].values.astype(float)                          # ascending pressure: last index = surface
    freql = d["FREQL"].transpose("time", "lev").values[steps]     # (step, lev)
    ok_lev = lev >= a.pmin
    cloudy = (freql >= a.freql) & ok_lev[None, :]
    has = cloudy.any(axis=1)
    cb = np.where(has, len(lev) - 1 - np.argmax(cloudy[:, ::-1], axis=1), -1)
    print(f"   model liquid cloud (FREQL >= {a.freql}, p >= {a.pmin} hPa) at {has.sum()} of {len(steps)} steps")
    steps, n_obs, cb = steps[has], n_obs[has], cb[has]
    ns = len(steps)
    if not ns:
        return
    rows = np.arange(ns)

    def at_cb(name):
        return d[name].transpose("time", "lev").values[steps][rows, cb].astype(float)

    # aerosol: sum of the model modes on the measurement grid
    modes = sorted(int(v[5:]) for v in d.data_vars if v.startswith("NCONC") and v[5:].isdigit())
    use = [m for m in modes if m not in a.exclude]
    spec = np.zeros((ns, GRID_NM.size))
    lg = np.log10(GRID_NM)
    for m in use:
        N = to_cm3(at_cb(f"NCONC{m:02d}"), f"NCONC{m:02d}")
        r = at_cb(f"NMR{m:02d}")
        r = r * 1e9 if np.nanmedian(r) < 1e-3 else r               # metres -> nm (number median RADIUS)
        sg = at_cb(f"SIGMA{m:02d}")
        ls = np.log10(sg)
        D = 2.0 * r
        ok = np.isfinite(N) & np.isfinite(D) & (D > 0) & np.isfinite(ls) & (ls > 0)
        g = np.zeros((ns, GRID_NM.size))
        g[ok] = (N[ok, None] / (np.sqrt(2 * np.pi) * ls[ok, None])
                 * np.exp(-((lg[None, :] - np.log10(D[ok, None])) ** 2) / (2 * ls[ok, None] ** 2)))
        spec += g
    print(f"   modes used: {use} (left out: {[m for m in modes if m in a.exclude]})")

    # composition: NorComposition at cloud base -> PARSEC order
    mass = {}
    for k, names in COMPOSITION.items():
        have = [n for n in names if n in d]
        miss = [n for n in names if n not in d]
        if miss:
            print(f"   composition {k}: {len(miss)} tracer(s) not in the file: {miss}")
        mass[k] = sum(at_cb(n) for n in have) if have else np.zeros(ns)
    as_mass = mass["so4"] * M_AS / M_SO4                             # sulfate as ammonium sulfate
    comp = np.zeros((ns, len(SPECIES)))
    comp[:, SPECIES.index("nh42so4")] = as_mass
    for k in ("oc", "bc", "dust", "seasalt"):
        comp[:, SPECIES.index(k)] = mass[k]
    tot = comp.sum(axis=1)
    comp = np.where(tot[:, None] > 0, comp / np.where(tot > 0, tot, 1)[:, None], np.nan)
    print("   median mass fractions: " + ", ".join(f"{s} {np.nanmedian(comp[:, i]):.2f}"
                                                    for i, s in enumerate(SPECIES) if s != "svoc"))

    # thermodynamics at the cloud-base level
    T0 = at_cb("T")
    ps = d["PS"].transpose("time").values[steps].astype(float)
    hy = {k: (d[k].values if k in d.variables else None) for k in ("hyam", "hybm", "P0")}
    if hy["hyam"] is not None and hy["hybm"] is not None:
        p0 = float(hy["P0"]) if hy["P0"] is not None else 1e5
        P0 = hy["hyam"][cb] * p0 + hy["hybm"][cb] * ps
        psrc = "noresm_hybrid"
    else:                                                          # lev is the reference pressure (hPa) at PS = 1000 hPa
        P0 = lev[cb] * 100.0 * ps / 1e5
        psrc = "noresm_sigma_approx"
        print("   no hybrid coefficients in the file: p = lev * PS / 1000 hPa (sigma approximation)")
    print(f"   cloud base: T median {np.nanmedian(T0):.1f} K, p median {np.nanmedian(P0) / 100:.0f} hPa, "
          f"level {np.median(lev[cb]):.0f} hPa (reference)")

    # updraft: sqrt(WP2_CLUBB) at the interfaces around the level
    sig = np.full(ns, np.nan)
    if "WP2_CLUBB" in d:
        w2 = d["WP2_CLUBB"].transpose("time", ...).values[steps].astype(float)   # (step, ilev), ilev = lev + 1
        if w2.shape[1] == len(lev) + 1:
            sig = np.sqrt(np.clip(0.5 * (w2[rows, cb] + w2[rows, cb + 1]), 0, None))
        else:
            sig = np.sqrt(np.clip(w2[rows, np.clip(cb, 0, w2.shape[1] - 1)], 0, None))
    wsub = at_cb("WSUB") if "WSUB" in d else np.full(ns, np.nan)
    print(f"   sigma_w = sqrt(WP2_CLUBB): median {np.nanmedian(sig):.2f} m/s (WSUB median {np.nanmedian(wsub):.2f}, "
          f"floored at 0.2)")

    # NorESM's own activated number at cloud base: sum over modes of NACT_FRAC x NCONC (NACT_FRAC is in percent)
    nact = np.zeros(ns)
    have_nact = [m for m in modes if f"NACT_FRAC{m:02d}" in d]
    if have_nact:
        fr_all = np.stack([at_cb(f"NACT_FRAC{m:02d}") for m in have_nact])
        scale = 0.01 if np.nanmax(fr_all) > 1.5 else 1.0
        for m, f_ in zip(have_nact, fr_all):
            nact += np.nan_to_num(f_ * scale) * np.nan_to_num(to_cm3(at_cb(f"NCONC{m:02d}"), f"NCONC{m:02d}"))
        print(f"   NorESM activated number (sum NACT_FRAC x NCONC over {len(have_nact)} modes, NACT_FRAC "
              f"{'percent' if scale < 1 else 'fraction'}): median {np.nanmedian(nact):.0f} cm-3")
    else:
        nact[:] = np.nan

    # NorESM's peak supersaturation at cloud base (%): the Smax its activation produced. The fields are stored
    # as fractions although labelled "m"; converted by magnitude. Smax_incld is 0 where no activation happened.
    smax = {}
    for v in ("Smax_incld", "Smax_cldv"):
        if v in d:
            x = at_cb(v)
            pos = x[np.isfinite(x) & (x > 0)]
            smax[v] = x * (100.0 if pos.size and np.nanmedian(pos) < 0.05 else 1.0)
            print(f"   {v}: >0 at {pos.size} of {ns} steps, median of those {np.nanmedian(smax[v][smax[v] > 0]):.3f} %")

    # model droplet number at cloud base
    awnc = to_cm3(at_cb("AWNC"), "AWNC")
    fr = at_cb("FREQL")
    nd = np.where(fr > 0, awnc / fr, np.nan)
    i100 = GRID_NM >= 100.0
    w = np.diff(np.log10(GRID_NM)).mean()
    n100 = (spec[:, i100] * w).sum(axis=1)
    print(f"   model Nd (AWNC/FREQL) median {np.nanmedian(nd):.0f} cm-3, model N(>100 nm) median {np.nanmedian(n100):.0f}")

    good = np.isfinite(nd) & (nd > 0) & np.isfinite(T0) & np.isfinite(P0) & np.isfinite(comp).all(axis=1) \
        & (spec.sum(axis=1) > 0)
    print(f"   {good.sum()} of {ns} steps complete (Nd, T, p, composition, aerosol)")
    hrs = tm[steps]
    dsel = lambda x: x[good]                                         # noqa: E731
    out = xr.Dataset(
        {"dNdlogDp": (("hour", "diameter"), dsel(spec), {"units": "cm-3", "long_name": "NorESM dN/dlogDp at cloud base (dry, modes summed)"}),
         "massfrac": (("hour", "species"), dsel(comp), {"units": "1", "long_name": "dry mass fractions, PARSEC order (NorComposition)"}),
         "comp_source": ("hour", np.array(["noresm_bulk"] * good.sum(), dtype=object)),
         "T0": ("hour", dsel(T0), {"units": "K"}),
         "P0": ("hour", dsel(P0), {"units": "Pa"}),
         "thermo_source": ("hour", np.array([f"noresm_cloud_base_{psrc}"] * good.sum(), dtype=object)),
         "Nd_obs": ("hour", dsel(nd), {"units": "cm-3", "long_name": "MODEL droplet number AWNC/FREQL at cloud base"}),
         "N100": ("hour", dsel(n100), {"units": "cm-3", "long_name": "model N(>100 nm) from the summed modes"}),
         "cloud_base_level_hPa": ("hour", dsel(lev[cb])),
         "n_obs_hours": ("hour", dsel(n_obs), {"long_name": "observed cloud hours matched to this model step"}),
         "sigma_w_model": ("hour", dsel(sig), {"units": "m s-1"}),
         **{f"{v}_pct": ("hour", dsel(x), {"units": "%", "long_name": f"NorESM {v} at cloud base, percent"})
            for v, x in smax.items()},
         "Nact_noresm": ("hour", dsel(nact), {"units": "cm-3", "long_name": "NorESM activated number: sum over modes of NACT_FRAC x NCONC"}),
         "WSUB": ("hour", dsel(wsub), {"units": "m s-1"})},
        coords={"hour": hrs.values[good], "diameter": ("diameter", GRID_NM, {"units": "nm"}),
                "species": ("species", SPECIES)},
        attrs={"site": site, "kind": SITES[site]["kind"], "regime": SITES[site]["regime"], "model": "NorESM2 OsloAero",
               "station": st, "model_file": os.path.abspath(a.model_file), "modes_used": str(use),
               "freql_threshold": a.freql, "pmin_hPa": a.pmin, "pnsd_truncated_nm": 0.0,
               "created": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    os.makedirs(a.outdir, exist_ok=True)
    p = os.path.join(a.outdir, f"{site}_parcel_inputs.nc")
    if os.path.exists(p):
        os.remove(p)
    out.to_netcdf(p)
    os.makedirs(a.updraft_dir, exist_ok=True)
    u = os.path.join(a.updraft_dir, f"{site}_w_cloudbase.nc")
    if os.path.exists(u):
        os.remove(u)
    xr.Dataset({"sigma_w": ("hour", dsel(sig), {"units": "m s-1"}),
                "w_mean": ("hour", np.zeros(good.sum()), {"units": "m s-1"}),
                "w_source": ("hour", np.array(["noresm_sqrt_wp2_clubb"] * good.sum(), dtype=object))},
               coords={"hour": hrs.values[good]},
               attrs={"site": site, "note": "Gaussian, zero mean; sigma_w = sqrt(WP2_CLUBB) at the model cloud base"}
               ).to_netcdf(u)
    print(f"   -> {os.path.relpath(p, HERE)}, {os.path.relpath(u, HERE)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-file", required=True, help="station subset from noresm_station_subset.py")
    ap.add_argument("--sites", nargs="+", default=list(STATION))
    ap.add_argument("--freql", type=float, default=0.8, help="liquid cloud: FREQL >= this")
    ap.add_argument("--pmin", type=float, default=600.0, help="cloud base at or below this level (hPa, reference)")
    ap.add_argument("--exclude", type=int, nargs="*", default=[],
                    help="modes left out of the aerosol (default none; e.g. 12 14 for a run without the fresh "
                         "externally mixed BC/OM modes)")
    ap.add_argument("--outdir", default=os.path.join(HERE, "inputs_noresm"))
    ap.add_argument("--updraft-dir", default=os.path.join(HERE, "updrafts_noresm"))
    a = ap.parse_args()
    try:
        coder = xr.coders.CFDatetimeCoder(use_cftime=True)
    except AttributeError:
        coder = True
    ds = xr.open_dataset(a.model_file, decode_times=coder).load()
    for s in a.sites:
        build(s, ds, a)


if __name__ == "__main__":
    main()
