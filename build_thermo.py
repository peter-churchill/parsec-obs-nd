#!/usr/bin/env python
"""Cloud-base temperature and pressure (parcel start T0, P0) from surface observations, with ERA5 as fallback.

For each hour of inputs/<site>_parcel_inputs.nc without a measured cloud-base value (NDROP built files,
Zeppelin station), in order:

  surface_dry_adiabat   surface T, RH, p (data/met/ from met_download.py) taken along a dry adiabat to the
                        measured cloud base, when cloud base is within --coupled m (300) of the surface LCL,
                        i.e. the sub-cloud layer is coupled to the surface
  station_met           in-cloud stations (Puijo, Pallas, Mt Soledad): the station's own T and p
  <model>_decoupled     model at cloud base when the cloud is decoupled from the surface
  <model>_cloud_base /  model where there is no surface met (T linear, ln p linear in height; site altitude
  <model>_station       + cloud base height, or the station). <model> is cloudnet_model (the model profiles
                        in the Cloudnet categorize files from updraft_download.py) where those exist, else
                        era5 (era5_download.py)
  surface_decoupled     surface dry adiabat for decoupled hours without ERA5

All candidates are stored (T_surface_cb, P_surface_cb, T_model, P_model, cbh_minus_lcl). The script prints
surface minus model, and at the NDROP sites both minus the measured cloud-base values, as checks.

Needs data/met/ (met_download.py) and/or data/era5/ (era5_download.py); either alone works.

Examples
--------
python build_thermo.py
python build_thermo.py --sites hyytiala norunda --dry-run
"""
import netCDF4  # noqa: F401  first, before numpy/stdlib extensions: else Python intermittently aborts (heap corruption) when netCDF4 loads later
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from era5_download import cell_name, cell_of  # noqa: E402
from sites import SITE_COORDS, SITES  # noqa: E402

G0 = 9.80665


def load_era5(site):
    lat, lon, _ = SITE_COORDS[site]
    name = cell_name(cell_of(site))
    parts = []
    for f in sorted(glob.glob(os.path.join(HERE, "data", "era5", name, f"era5_{name}_*.nc"))):
        try:
            with xr.open_dataset(f) as ds:
                tn = "valid_time" if "valid_time" in ds.dims else "time"
                ln = "pressure_level" if "pressure_level" in ds.dims else "level"
                p = ds.sel(latitude=lat, longitude=lon, method="nearest")
                for d in [d for d in p["t"].dims if d not in (tn, ln)]:
                    p = p.isel({d: 0})
                T = p["t"].transpose(tn, ln).values.astype(float)
                Z = p["z"].transpose(tn, ln).values.astype(float) / G0
                lev = p[ln].values.astype(float)
                parts.append((pd.DatetimeIndex(p[tn].values), lev, T, Z))
        except Exception as ex:                                                      # noqa: BLE001
            print(f"    skip {os.path.basename(f)}: {str(ex)[:80]}")
    return parts


def interp_at(parts, hours, z_target):
    """ERA5 T (K) and p (Pa) at height z_target (m a.s.l.) for each hour (exact hourly match)."""
    T0 = np.full(len(hours), np.nan)
    P0 = np.full(len(hours), np.nan)
    for t, lev, T, Z in parts:
        idx = pd.Index(t).get_indexer(hours)
        for i in np.where(idx >= 0)[0]:
            if not np.isfinite(z_target[i]):
                continue
            z, tt = Z[idx[i]], T[idx[i]]
            o = np.argsort(z)
            z, tt, lp = z[o], tt[o], np.log(lev[o] * 100.0)
            if z_target[i] < z[0]:                       # below the lowest level: standard lapse, hypsometric
                dz = z_target[i] - z[0]
                T0[i] = tt[0] - 0.0065 * dz
                P0[i] = np.exp(lp[0]) * np.exp(-G0 * dz / (287.05 * 0.5 * (tt[0] + T0[i])))
            elif z_target[i] <= z[-1]:
                T0[i] = np.interp(z_target[i], z, tt)
                P0[i] = np.exp(np.interp(z_target[i], z, lp))
    return T0, P0


MEASURED = ("built_file_cloud_base", "zeppelin_station")       # never replaced
# NDROP built files whose cloud-base T/p sit one station height too low: at SGP (315 m) and LASIC (340 m) they
# are 2-3 K warmer and 36-39 hPa higher than the surface dry adiabat to the same cloud base (coupled hours),
# i.e. as if cloud base height had been taken above sea level; at ENA and the EPCAPE pier (near sea level) the
# two agree within 0.5 K and 6 hPa. Their built values are kept as T_built/P_built but replaced like any
# unmeasured hour.
BUILT_SUSPECT = ("sgp", "lasic")
# surface met measured at another altitude than the site (m a.s.l.): Mt Soledad uses the pier MET
MET_ALT = {"epcmetM1.b1": 10.0}
G_CP = G0 / 1004.0                                              # dry-adiabatic lapse rate, K m-1


def _hourly(df, hours):
    df = df.copy()
    df.index = pd.DatetimeIndex(df.index).floor("h")
    return df.groupby(level=0).mean().reindex(hours)


def load_surface(site, hours):
    """Hourly surface T (K), RH (%), p (Pa) and the source name, or (None, None)."""
    from build_composition import arm_bad
    from met_download import ARM_MET
    from updraft_search import CLOUDNET_ALIASES
    met = os.path.join(HERE, "data", "met")
    for stream in ARM_MET.get(site, []):
        files = sorted(glob.glob(os.path.join(met, "arm", stream, "*.nc")) + glob.glob(os.path.join(met, "arm", stream, "*.cdf")))
        parts = []
        for f in files:
            try:
                with xr.open_dataset(f) as ds:
                    d = {}
                    for k, v in (("T", "temp_mean"), ("RH", "rh_mean"), ("P", "atmos_pressure")):
                        x = ds[v].values.astype(float)
                        x[arm_bad(ds, v)] = np.nan
                        d[k] = x
                    df = pd.DataFrame(d, index=pd.DatetimeIndex(ds["time"].values))
                    u = str(ds["atmos_pressure"].attrs.get("units", "kPa")).lower()
                    df["P"] *= 1000.0 if "kpa" in u else (100.0 if "hpa" in u or "mb" in u else 1.0)
                    if str(ds["temp_mean"].attrs.get("units", "degC")).lower() in ("degc", "c", "celsius"):
                        df["T"] += 273.15
                    parts.append(df)
            except Exception as ex:                                                  # noqa: BLE001
                print(f"    skip {os.path.basename(f)}: {str(ex)[:80]}")
        if parts:
            return _hourly(pd.concat(parts), hours), f"arm_{stream}", MET_ALT.get(stream, SITE_COORDS[site][2])
    # (MET_ALT keys are the stream names; build_site reads the altitude from the returned source name)
    for cid in CLOUDNET_ALIASES.get(site, [site]):
        files = sorted(glob.glob(os.path.join(met, "cloudnet", cid, "*.nc")))
        parts = []
        for f in files:
            try:
                with xr.open_dataset(f) as ds:
                    df = pd.DataFrame({"T": ds["air_temperature"].values.astype(float),
                                       "RH": ds["relative_humidity"].values.astype(float),
                                       "P": ds["air_pressure"].values.astype(float)},
                                      index=pd.DatetimeIndex(ds["time"].values))
                    if np.nanmax(df["RH"]) <= 1.5:
                        df["RH"] *= 100.0
                    if np.nanmedian(df["P"]) < 2000:
                        df["P"] *= 100.0
                    if np.nanmedian(df["T"]) < 150:
                        df["T"] += 273.15
                    parts.append(df)
            except Exception as ex:                                                  # noqa: BLE001
                print(f"    skip {os.path.basename(f)}: {str(ex)[:80]}")
        if parts:
            return _hourly(pd.concat(parts), hours), f"cloudnet_{cid}_weather_station", SITE_COORDS[site][2]
    f = os.path.join(met, "fmi", f"{site}.csv")
    if os.path.exists(f):
        df = pd.read_csv(f, index_col=0, parse_dates=True)
        df.index = pd.DatetimeIndex(df.index).tz_localize(None) - pd.Timedelta("1h")   # FMI stamps hour end
        T = df["TA_PT1H_AVG"] + 273.15
        # FMI pressure (PA_PT1H_AVG, p_sea) is reduced to sea level: back to the station's altitude
        # (Kenttarova surface p came out 38 hPa above the Cloudnet model before this)
        psl = df["PA_PT1H_AVG"] if "PA_PT1H_AVG" in df else df["P_SEA"]
        z, name = SITE_COORDS[site][2], "fmi_station"
        sj = f.replace(".csv", "_station.json")
        if os.path.exists(sj):                       # station other than the site (Puijo: Kuopio Savilahti)
            import json
            with open(sj) as fh:
                st = json.load(fh)
            if st.get("altitude_m") is not None:
                z = float(st["altitude_m"])
            name = "fmi_" + st["name"].replace(" ", "_")
        P = psl * 100.0 * np.exp(-G0 * z / (287.05 * (T + 0.0065 * z / 2)))
        df = pd.DataFrame({"T": T, "RH": df["RH_PT1H_AVG"], "P": P})
        return _hourly(df, hours), name, z
    return None, None, None


def load_cloudnet_model(site, hours, z_target):
    """T (K) and p (Pa) at z_target (m a.s.l.) from the model profiles in the Cloudnet categorize files
    downloaded for the updrafts (nearest model hour within 1 h; T linear, ln p linear in height).
    Also returns the model LCL (m above ground) from the lowest model level at or above the site: T, p and
    humidity there (rh, else specific humidity q), the same Magnus/125 m-per-K formula as the surface met."""
    from updraft_download import CLOUDNET_RADAR_SITES
    cid = CLOUDNET_RADAR_SITES.get(site)
    T = np.full(len(hours), np.nan)
    P = np.full(len(hours), np.nan)
    L = np.full(len(hours), np.nan)
    files = sorted(glob.glob(os.path.join(HERE, "data", "updraft", "cloudnet_categorize", cid or "-", "*.nc")))
    pos = {h: i for i, h in enumerate(hours)}
    for f in files:
        try:
            with xr.open_dataset(f) as ds:
                # portal files: profiles on model_time (hourly); files generated with CloudnetPy (e.g. Mace
                # Head 2009-12, Chilbolton 2006-10) carry them on the 30-s `time` axis: keep the step nearest
                # each full hour
                tdim = ds["temperature"].dims[0]
                mt = pd.DatetimeIndex(ds[tdim].values)
                zh = ds["model_height"].values.astype(float)
                tt = ds["temperature"].values.astype(float)
                pp = ds["pressure"].values.astype(float)
                site_alt = float(np.nanmedian(ds["altitude"].values)) if "altitude" in ds else np.nan
                if "rh" in ds:
                    hum, hkind = ds["rh"].values.astype(float), "rh"
                elif "q" in ds:
                    hum, hkind = ds["q"].values.astype(float), "q"
                else:
                    hum, hkind = None, None
            if len(mt) > 48:
                off = np.abs((mt - mt.round("h")).total_seconds())
                best = pd.Series(off, index=np.arange(len(mt))).groupby(mt.round("h")).idxmin().to_numpy()
                mt, tt, pp = mt[best], tt[best], pp[best]
                if hum is not None:
                    hum = hum[best]
                if zh.ndim == 2:
                    zh = zh[best]
            if hkind == "rh" and np.nanmax(hum) <= 1.5:      # CloudnetPy stores rh as a fraction
                hum = hum * 100.0
            for k, t in enumerate(mt):
                i = pos.get(t.round("h"))
                if i is None or not np.isfinite(z_target[i]) or abs((t - t.round("h")).total_seconds()) > 3600:
                    continue
                z = zh if zh.ndim == 1 else zh[k]
                o = np.argsort(z)
                ok = np.isfinite(tt[k][o]) & np.isfinite(pp[k][o]) & (pp[k][o] > 0)
                if ok.sum() < 3 or not (z[o][ok][0] <= z_target[i] <= z[o][ok][-1]):
                    continue
                T[i] = np.interp(z_target[i], z[o][ok], tt[k][o][ok])
                P[i] = np.exp(np.interp(z_target[i], z[o][ok], np.log(pp[k][o][ok])))
                if hum is not None:                   # model LCL from the lowest level at or above the site
                    zz, Tk, pk, hk = z[o], tt[k][o], pp[k][o], hum[k][o]
                    lev = np.flatnonzero(np.isfinite(Tk) & np.isfinite(hk) & np.isfinite(pk)
                                         & (zz >= (site_alt if np.isfinite(site_alt) else -np.inf)))
                    if lev.size:
                        j = lev[0]
                        if hkind == "rh":
                            rh = hk[j]
                        else:                         # q (kg/kg) -> vapour pressure -> RH
                            e = hk[j] * pk[j] / (0.622 + 0.378 * hk[j])
                            rh = 100.0 * e / (611.2 * np.exp(17.67 * (Tk[j] - 273.15) / (Tk[j] - 29.65)))
                        a_, b_ = 17.625, 243.04
                        tc = Tk[j] - 273.15
                        g = np.log(np.clip(rh, 1, 100) / 100.0) + a_ * tc / (b_ + tc)
                        L[i] = 125.0 * (tc - b_ * g / (a_ - g)) + (zz[j] - site_alt if np.isfinite(site_alt) else 0.0)
        except Exception as ex:                                                      # noqa: BLE001
            print(f"    skip {os.path.basename(f)}: {str(ex)[:80]}")
    return T, P, L


def moist_lapse(T, P):
    """Saturated (pseudo-)adiabatic lapse rate (K m-1)."""
    Lv, Rd, Rv, cp, eps = 2.501e6, 287.05, 461.5, 1004.0, 0.622
    es = 611.2 * np.exp(17.67 * (T - 273.15) / (T - 29.65))
    rs = eps * es / (P - es)
    return G0 * (1 + Lv * rs / (Rd * T)) / (cp + Lv ** 2 * rs * eps / (Rd * T ** 2))


def ascend_to_station(T, RH, P, dz, step=10.0):
    """From the met station up dz metres to an in-cloud station: dry adiabat to the LCL, moist above it."""
    T, P = np.asarray(T, float).copy(), np.asarray(P, float).copy()
    a, b = 17.625, 243.04
    tc = T - 273.15
    g = np.log(np.clip(RH, 1, 100) / 100.0) + a * tc / (b + tc)
    z_lcl = np.clip(125.0 * (tc - b * g / (a - g)), 0, None)
    z = np.zeros_like(T)
    dz = np.broadcast_to(dz, T.shape).astype(float)
    while True:
        left = dz - z
        go = np.isfinite(T) & (left > 1e-6)
        if not go.any():
            break
        h = np.where(go, np.minimum(step, left), 0.0)
        lapse = np.where(z >= z_lcl, moist_lapse(T, P), G_CP)
        Tn = T - lapse * h
        P = P * np.exp(-G0 * h / (287.05 * 0.5 * (T + Tn)))
        T, z = Tn, z + h
    return T, P


def surface_to_cloud_base(T, RH, P, cbh):
    """Dry adiabat from the surface to cloud base; also the LCL (Espy, 125 m per K of dew-point depression)."""
    a, b = 17.625, 243.04
    tc = T - 273.15
    g = np.log(np.clip(RH, 1, 100) / 100.0) + a * tc / (b + tc)
    td = b * g / (a - g)
    z_lcl = 125.0 * (tc - td)
    Tcb = T - G_CP * cbh
    Pcb = P * (Tcb / T) ** 3.5
    return Tcb, Pcb, z_lcl


def build_site(site, dry_run=False, coupled_m=300.0):
    path = os.path.join(HERE, "inputs", f"{site}_parcel_inputs.nc")
    if not os.path.exists(path):
        return
    with xr.open_dataset(path) as ds:
        ds = ds.load()
    hours = pd.DatetimeIndex(ds["hour"].values)
    kind = SITES[site]["kind"]
    alt = SITE_COORDS[site][2]
    cbh = ds["cloud_base_height"].values.astype(float) if "cloud_base_height" in ds else np.full(len(hours), np.nan)
    z_t = np.full(len(hours), alt) if kind == "insitu" else alt + cbh
    print(f"\n{site} ({kind}): {len(hours)} hours, station {alt:.0f} m"
          + ("" if kind == "insitu" else f", cloud base median {np.nanmedian(cbh):.0f} m above ground"))

    # model fallback: Cloudnet categorize model profiles first (no queue), ERA5 where those are missing
    T_c, P_c, lcl_model = load_cloudnet_model(site, hours, z_t)
    parts = load_era5(site)
    T_r, P_r = interp_at(parts, hours, z_t) if parts else (np.full(len(hours), np.nan),) * 2
    have_c = np.isfinite(T_c) & np.isfinite(P_c)
    T_e, P_e = np.where(have_c, T_c, T_r), np.where(have_c, P_c, P_r)
    have_e = np.isfinite(T_e) & np.isfinite(P_e)
    msrc = np.where(have_c, "cloudnet_model", "era5")
    sfc, ssrc, met_alt = load_surface(site, hours)
    if sfc is not None:
        Ts, RHs, Ps = sfc["T"].values, sfc["RH"].values, sfc["P"].values
        if kind == "insitu":
            dz = max(alt - met_alt, 0.0)          # met below the in-cloud station: dry to the LCL, moist above
            T_s, P_s = ascend_to_station(Ts, RHs, Ps, dz) if dz > 0 else (Ts, Ps)
            z_lcl = np.full(len(hours), np.nan)
            if dz > 0:
                print(f"   met station {met_alt:.0f} m, carried up {dz:.0f} m to the in-cloud station")
        else:
            T_s, P_s, z_lcl = surface_to_cloud_base(Ts, RHs, Ps, cbh)
        have_s = np.isfinite(T_s) & np.isfinite(P_s)
    else:
        T_s = P_s = z_lcl = np.full(len(hours), np.nan)
        have_s = np.zeros(len(hours), bool)
    dcoup = cbh - z_lcl
    coupled = np.abs(dcoup) <= coupled_m
    print(f"   surface met ({ssrc or 'none'}): {have_s.sum()} hours; model: {have_e.sum()} hours "
          f"(Cloudnet model {have_c.sum()}, ERA5 {int((have_e & ~have_c).sum())})"
          + ("" if kind == "insitu" or not have_s.any() else
             f"; cloud base - LCL median {np.nanmedian(dcoup):+.0f} m, coupled (|d| <= {coupled_m:.0f} m) "
             f"{int(np.sum(coupled & have_s))} of {have_s.sum()}"))

    dcoup_model = cbh - lcl_model                       # coupling from the Cloudnet model's near-surface air
    hm = np.isfinite(dcoup_model)
    if hm.any() and kind != "insitu":
        cm = np.abs(dcoup_model) <= coupled_m
        line = (f"   model LCL: {hm.sum()} hours, cloud base - LCL median {np.nanmedian(dcoup_model):+.0f} m, "
                f"coupled {int(np.sum(cm & hm))} of {hm.sum()}")
        both = hm & have_s & np.isfinite(dcoup)
        if both.sum() >= 10:
            agree = np.mean((np.abs(dcoup[both]) <= coupled_m) == cm[both])
            line += (f"; vs surface met ({both.sum()} h): LCL model - surface "
                     f"{np.nanmedian(lcl_model[both] - z_lcl[both]):+.0f} m, same class {agree:.0%}")
        print(line)

    src = ds["thermo_source"].values.astype(object).copy()
    if site in BUILT_SUSPECT and "T_built" not in ds:
        ds["T_built"] = ("hour", np.where(src == "built_file_cloud_base", ds["T0"].values, np.nan), {"units": "K"})
        ds["P_built"] = ("hour", np.where(src == "built_file_cloud_base", ds["P0"].values, np.nan), {"units": "Pa"})
    if site in BUILT_SUSPECT:
        src[src == "built_file_cloud_base"] = "placeholder"
        print("   built-file cloud-base T/p not used (BUILT_SUSPECT): replaced like unmeasured hours")
    meas = np.isin(src, MEASURED)
    T0, P0 = ds["T0"].values.copy(), ds["P0"].values.copy()
    if kind == "insitu":
        use_s, use_e = ~meas & have_s, ~meas & ~have_s & have_e
        tag_s = "station_met" if not ssrc.startswith("fmi_") or ssrc == "fmi_station" else f"{ssrc}_ascent"
        tag_e = np.char.add(msrc.astype(str), "_station")
    else:
        use_s = ~meas & have_s & (coupled | ~have_e)
        use_e = ~meas & ~use_s & have_e
        tag_s = np.where(coupled, "surface_dry_adiabat", "surface_decoupled")
        tag_e = np.char.add(msrc.astype(str), np.where(have_s, "_decoupled", "_cloud_base"))
    T0[use_s], P0[use_s] = T_s[use_s], P_s[use_s]
    T0[use_e], P0[use_e] = T_e[use_e], P_e[use_e]
    src[use_s] = tag_s if isinstance(tag_s, str) else tag_s[use_s]
    src[use_e] = tag_e if isinstance(tag_e, str) else tag_e[use_e]

    both = have_s & have_e & (coupled if kind != "insitu" else True)
    if both.sum() >= 10:
        print(f"   surface - model ({int(both.sum())} h): T {np.nanmedian(T_s[both] - T_e[both]):+.1f} K "
              f"(IQR {np.nanpercentile(T_s[both] - T_e[both], 25):+.1f}..{np.nanpercentile(T_s[both] - T_e[both], 75):+.1f}), "
              f"p {np.nanmedian(P_s[both] - P_e[both]) / 100:+.0f} hPa")
    Tb = ds["T_built"].values if "T_built" in ds else np.where(ds["thermo_source"].values == "built_file_cloud_base", ds["T0"].values, np.nan)
    Pb = ds["P_built"].values if "P_built" in ds else np.where(ds["thermo_source"].values == "built_file_cloud_base", ds["P0"].values, np.nan)
    mb = np.isfinite(Tb)
    for name, TT, PP, hv in (("surface", T_s, P_s, have_s & coupled), ("model", T_e, P_e, have_e)):
        m = mb & hv
        if m.sum() >= 10:
            print(f"   {name} - built-file cloud base ({m.sum()} h): T {np.nanmedian(TT[m] - Tb[m]):+.1f} K, "
                  f"p {np.nanmedian(PP[m] - Pb[m]) / 100:+.0f} hPa")
    print("   T0/P0 sources: " + ", ".join(f"{k} {v}" for k, v in pd.Series(src).value_counts().items()))
    if dry_run:
        return
    ds["T0"] = ("hour", T0, ds["T0"].attrs)
    ds["P0"] = ("hour", P0, ds["P0"].attrs)
    ds["thermo_source"] = ("hour", src)
    ds["T_model"] = ("hour", T_e, {"units": "K", "long_name": "Cloudnet model (else ERA5) temperature at z_target"})
    ds["P_model"] = ("hour", P_e, {"units": "Pa", "long_name": "Cloudnet model (else ERA5) pressure at z_target"})
    ds["T_surface_cb"] = ("hour", T_s, {"units": "K", "long_name": "surface T on a dry adiabat to cloud base (station T in cloud)"})
    ds["P_surface_cb"] = ("hour", P_s, {"units": "Pa"})
    ds["cbh_minus_lcl"] = ("hour", dcoup, {"units": "m", "long_name": "cloud base minus surface LCL (coupling)"})
    ds["cbh_minus_lcl_model"] = ("hour", dcoup_model, {"units": "m", "long_name":
                                 "cloud base minus LCL of the Cloudnet model's lowest level above the site"})
    ds["z_target"] = ("hour", z_t, {"units": "m a.s.l.", "long_name": "height of the ERA5 look-up"})
    tmp = path + ".tmp"
    ds.to_netcdf(tmp)
    os.replace(tmp, path)
    print(f"   -> {os.path.relpath(path, HERE)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sites", nargs="*")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--coupled", type=float, default=300.0,
                    help="max |cloud base - LCL| (m) for using the surface dry adiabat when ERA5 exists")
    a = ap.parse_args()
    sites = a.sites or sorted(os.path.basename(p).replace("_parcel_inputs.nc", "")
                              for p in glob.glob(os.path.join(HERE, "inputs", "*_parcel_inputs.nc")))
    from sites import SITES
    for s in sites:
        if SITES.get(s, {}).get("kind") == "aircraft":       # T0/P0 measured at the local cloud base
            print(f"{s}: aircraft, cloud-base T/p measured on board; skipped")
            continue
        build_site(s, a.dry_run, a.coupled)


if __name__ == "__main__":
    main()
