#!/usr/bin/env python
"""Observations, PARSEC and NorESM on the same model steps: droplet number, S(D) and D_Delta side by side.

For each site with PARSEC runs on both the observed aerosol (results_v1) and the NorESM aerosol (results_noresm),
the observed cloud hours are grouped onto the 3-hourly model step they fall in (nearest step, within 1.5 h), and
only steps present in both are kept. Per step: observed Nd, parcel Nd on the observed aerosol and the observed
N(>D) are the arithmetic means over the step's observed hours (the convention of the observational builds);
NorESM Nd (AWNC/FREQL at the model cloud base), parcel Nd on the NorESM aerosol and the NorESM N(>D) (its modes
summed, from inputs_noresm) are the model step's values.

Four droplet numbers, each against its own aerosol:
  obs            observed Nd           vs observed N(>D)
  parcel_obs     PARSEC, observed aerosol   vs observed N(>D)
  noresm         NorESM Nd             vs NorESM N(>D)
  parcel_noresm  PARSEC, NorESM aerosol     vs NorESM N(>D)
S(D) and D_Delta by the observational recipe (arm_ena_nd_pnsd.susceptibility_table: log10, equal-number bins,
regression through bin medians; D_Delta where mean log Nd = mean log N(>D)), with day-block bootstrap intervals.

Writes <out>/matched_steps.csv (one row per site and step), matched_summary.csv (per site), <site>_profiles.csv,
and matched_profiles_<weighting>.png: S(D) (top) and mean N(>D) with the four mean Nd levels (bottom), per site.

    python noresm_matched.py                 # pallas, mace-head; pdf weighting; needs OBS_REPO
"""
import netCDF4  # noqa: F401  first, before numpy
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401
import numpy as np
import pandas as pd
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sites import SITES  # noqa: E402

KEYS = [("obs", "Observed", "black", "-"),
        ("parcel_obs", "PARSEC, observed aerosol", "#D55E00", "-"),
        ("noresm", "NorESM", "#0072B2", "-"),
        ("parcel_noresm", "PARSEC, NorESM aerosol", "#56B4E9", "--"),
        ("nact_noresm", "NorESM activated number", "#009E73", "-."),
        ("parcel_noresm_wsub", "PARSEC, NorESM aerosol, single w = WSUB", "#E69F00", ":")]


def parcel_nd(resdir, site, wt):
    f = os.path.join(resdir, f"{site}_parcel_nd_obs_{wt}.nc")
    with xr.open_dataset(f) as d:
        h = pd.DatetimeIndex(d["hour"].values)
        t = pd.DataFrame({"Nd_obs": d["Nd_obs"].values, "Nd_parcel": d["Nd_parcel"].values,
                          "thermo": d["thermo_source"].values.astype(str)}, index=h)
    return t[(t["thermo"] != "placeholder") & (t["Nd_obs"] > 0) & (t["Nd_parcel"] > 0)]


def parcel_at_w(rundir, site, w, criterion, which="nd"):
    """PARSEC Nd (or peak supersaturation, which="smax") per model step at one updraft per step (NorESM's WSUB,
    the single characteristic updraft its Abdul-Razzak & Ghan activation uses), interpolated in log w / log value
    between the run grid's updrafts."""
    from weight_updrafts import load_runs
    nd_, smax_, _, _, hours = load_runs(rundir, site, criterion)
    nd = smax_ if which == "smax" else nd_
    nd.index = pd.DatetimeIndex(hours.values)
    wg = np.log10(nd.columns.to_numpy(float))
    out = pd.Series(np.nan, index=w.index)
    for t, wv in w.items():
        if t not in nd.index or not np.isfinite(wv) or wv <= 0:
            continue
        y = nd.loc[t].to_numpy(float)
        ok = np.isfinite(y) & (y > 0)
        if ok.sum() > 1:
            x = np.clip(np.log10(wv), wg[ok].min(), wg[ok].max())
            out[t] = 10 ** np.interp(x, wg[ok], np.log10(y[ok]))
    return out


def model_n_above(path, diam):
    """N(>D) per model step on the observed diameter grid, from the summed-mode dN/dlogDp."""
    with xr.open_dataset(path) as d:
        h = pd.DatetimeIndex(d["hour"].values)
        dn = d["dNdlogDp"].values.astype(float)
        g = d["diameter"].values.astype(float)
    lg = np.log10(g)
    # cumulative from the top, trapezoid in log10 D: N(>g_i) = integral from g_i to the grid end
    seg = 0.5 * (dn[:, 1:] + dn[:, :-1]) * np.diff(lg)[None, :]
    above = np.concatenate([np.cumsum(seg[:, ::-1], axis=1)[:, ::-1], np.zeros((len(dn), 1))], axis=1)
    out = np.full((len(h), len(diam)), np.nan)
    for i in range(len(h)):
        ok = above[i] > 0
        out[i] = 10 ** np.interp(np.log10(diam), lg[ok], np.log10(above[i, ok]), left=np.nan, right=np.nan)
    return pd.DataFrame(out, index=h)


def build(site, a, aq):
    from susceptibility_parcel import load_built
    obs = parcel_nd(a.obs_resdir, site, a.weighting)
    mod = parcel_nd(a.model_resdir, site, a.weighting)
    ccn_obs, diam = load_built(site, a.obs_repo)
    obs = obs[obs.index.isin(ccn_obs.index)]
    step = obs.index.round("3h")                          # nearest 3-hourly model step (00, 03, ... UTC)
    near = np.abs(obs.index - step) <= pd.Timedelta("90min")
    obs, step = obs[near], step[near]
    keep = step.isin(mod.index)
    obs, step = obs[keep], step[keep]
    if not len(obs):
        print(f"{site}: no step with both observed and model results")
        return None
    n_obs = ccn_obs.loc[obs.index].to_numpy(float)
    g = pd.DataFrame({"step": step, "Nd_obs": obs["Nd_obs"].values, "Nd_parcel_obs": obs["Nd_parcel"].values})
    agg = g.groupby("step").agg(Nd_obs=("Nd_obs", "mean"), Nd_parcel_obs=("Nd_parcel_obs", "mean"),
                                n_obs_hours=("Nd_obs", "size"))
    ccn_step = pd.DataFrame(n_obs, index=step).groupby(level=0).mean().loc[agg.index]
    steps = agg.index
    mpath = os.path.join(a.model_inputs, f"{site}_parcel_inputs.nc")
    m_above = model_n_above(mpath, diam).loc[steps]
    with xr.open_dataset(mpath) as d:
        hh = pd.DatetimeIndex(d["hour"].values)
        nact = pd.Series(d["Nact_noresm"].values, index=hh) if "Nact_noresm" in d else pd.Series(np.nan, index=hh)
        wsub = pd.Series(d["WSUB"].values, index=hh) if "WSUB" in d else pd.Series(np.nan, index=hh)
        smax_m = pd.Series(d["Smax_incld_pct"].values, index=hh) if "Smax_incld_pct" in d else None
    agg["Nd_noresm"] = mod.loc[steps, "Nd_obs"].values
    agg["Nd_parcel_noresm"] = mod.loc[steps, "Nd_parcel"].values
    agg["Nact_noresm"] = nact.reindex(steps).values
    agg["WSUB"] = wsub.reindex(steps).values
    agg["Nd_parcel_noresm_wsub"] = parcel_at_w(a.model_rundir, site, wsub.reindex(steps), a.criterion).values
    agg["Smax_parcel_wsub_pct"] = parcel_at_w(a.model_rundir, site, wsub.reindex(steps), a.criterion, "smax").values
    agg["Smax_noresm_pct"] = smax_m.reindex(steps).values if smax_m is not None else np.nan
    i100 = int(np.argmin(np.abs(diam - 100)))
    agg["N100_obs"], agg["N100_noresm"] = ccn_step.iloc[:, i100].values, m_above.iloc[:, i100].values
    agg.insert(0, "site", site)

    nd = {"obs": agg["Nd_obs"].values, "parcel_obs": agg["Nd_parcel_obs"].values,
          "noresm": agg["Nd_noresm"].values, "parcel_noresm": agg["Nd_parcel_noresm"].values,
          "nact_noresm": agg["Nact_noresm"].values, "parcel_noresm_wsub": agg["Nd_parcel_noresm_wsub"].values}
    ccn = {"obs": ccn_step.to_numpy(float), "parcel_obs": ccn_step.to_numpy(float),
           "noresm": m_above.to_numpy(float), "parcel_noresm": m_above.to_numpy(float),
           "nact_noresm": m_above.to_numpy(float), "parcel_noresm_wsub": m_above.to_numpy(float)}
    times = steps.values
    prof = pd.DataFrame({"D_nm": diam})
    row = dict(site=site, steps=len(steps), obs_hours=int(agg["n_obs_hours"].sum()),
               days=len(np.unique(steps.normalize())))
    for k, *_ in KEYS:
        if not (np.isfinite(nd[k]) & (nd[k] > 0)).sum() > 20:
            print(f"   {k}: too few positive values, skipped")
            for c in ("S", "S_lo", "S_hi"):
                prof[f"{c.replace('S', 'S_' + k, 1)}"] = np.nan
            prof[f"meanlogN_{k}"] = np.nan
            row.update({f"Nd_median_{k}": np.nan, f"meanlogNd_{k}": np.nan, f"Dd_{k}": np.nan, f"Dd_{k}_lo": np.nan,
                        f"Dd_{k}_hi": np.nan, f"S_Dd_{k}": np.nan, f"S100_{k}": np.nan})
            continue
        tab, dd = aq.susceptibility_table(ccn[k], nd[k], diam)
        sb, db = aq.bootstrap_by_day(times, ccn[k], nd[k], diam, a.n_boot)
        ci = np.array([aq._ci(sb[:, i]) for i in range(len(diam))])
        prof[f"S_{k}"], prof[f"S_{k}_lo"], prof[f"S_{k}_hi"] = tab["S"].values, ci[:, 0], ci[:, 1]
        prof[f"meanlogN_{k}"] = np.nanmean(np.log10(np.where(ccn[k] > 0, ccn[k], np.nan)), axis=0)
        lo, hi = aq._ci(db)
        okd = np.isfinite(tab["S"].values)
        s_dd = float(np.interp(np.log10(dd), np.log10(diam[okd]), tab["S"].values[okd])) if np.isfinite(dd) else np.nan
        row.update({f"Nd_median_{k}": np.median(nd[k]), f"meanlogNd_{k}": np.mean(np.log10(nd[k])),
                    f"Dd_{k}": dd, f"Dd_{k}_lo": lo, f"Dd_{k}_hi": hi, f"S_Dd_{k}": s_dd,
                    f"S100_{k}": tab["S"].values[i100]})
    lo_ = lambda x, y: np.corrcoef(np.log10(x), np.log10(y))[0, 1]           # noqa: E731
    okn = (nd["nact_noresm"] > 0) & (nd["noresm"] > 0)
    if okn.sum() > 2:
        row.update(r_noresm_nact=lo_(nd["noresm"][okn], nd["nact_noresm"][okn]),
                   ratio_noresm_nact=np.median(nd["noresm"][okn] / nd["nact_noresm"][okn]),
                   r_nact_parcel_noresm=lo_(nd["nact_noresm"][okn], nd["parcel_noresm"][okn]),
                   ratio_parcel_nact=np.median(nd["parcel_noresm"][okn] / nd["nact_noresm"][okn]))
    okw = (nd["parcel_noresm_wsub"] > 0) & (nd["nact_noresm"] > 0)
    if okw.sum() > 2:
        row.update(ratio_parcelwsub_nact=np.median(nd["parcel_noresm_wsub"][okw] / nd["nact_noresm"][okw]),
                   r_parcelwsub_nact=lo_(nd["parcel_noresm_wsub"][okw], nd["nact_noresm"][okw]),
                   WSUB_median=np.nanmedian(agg["WSUB"]))
    sm, sp = agg["Smax_noresm_pct"].to_numpy(float), agg["Smax_parcel_wsub_pct"].to_numpy(float)
    oks = np.isfinite(sm) & (sm > 0) & np.isfinite(sp) & (sp > 0)
    row["smax_steps"] = int(oks.sum())
    if oks.sum() > 2:
        row.update(Smax_noresm_median=np.median(sm[oks]), Smax_parcel_wsub_median=np.median(sp[oks]),
                   ratio_smax=np.median(sp[oks] / sm[oks]), r_smax=lo_(sm[oks], sp[oks]))
    row.update(r_obs_noresm=lo_(nd["obs"], nd["noresm"]),
               r_parcel_obs_noresm=lo_(nd["parcel_obs"], nd["parcel_noresm"]),
               r_N100_obs_noresm=lo_(agg["N100_obs"].values, agg["N100_noresm"].values),
               N100_median_obs=np.nanmedian(agg["N100_obs"]), N100_median_noresm=np.nanmedian(agg["N100_noresm"]))
    prof.to_csv(os.path.join(a.out, f"{site}_profiles.csv"), index=False, float_format="%.4g")
    print(f"{site}: {len(steps)} steps ({row['obs_hours']} observed hours, {row['days']} days)")
    for k, lab, *_ in KEYS:
        print(f"   {lab:28s} Nd median {row[f'Nd_median_{k}']:6.0f}   D_Delta {row[f'Dd_{k}']:5.0f} nm "
              f"[{row[f'Dd_{k}_lo']:.0f}, {row[f'Dd_{k}_hi']:.0f}]   S(D_Delta) {row[f'S_Dd_{k}']:.2f}   "
              f"S(100 nm) {row[f'S100_{k}']:.2f}")
    print(f"   N(>100 nm) median: observed {row['N100_median_obs']:.0f}, NorESM {row['N100_median_noresm']:.0f}; "
          f"step-to-step r(log): Nd obs vs NorESM {row['r_obs_noresm']:.2f}, "
          f"N100 obs vs NorESM {row['r_N100_obs_noresm']:.2f}, parcel obs vs parcel NorESM {row['r_parcel_obs_noresm']:.2f}")
    if "r_noresm_nact" in row:
        print(f"   NorESM Nd vs its activated number: median ratio {row['ratio_noresm_nact']:.2f}, "
              f"r(log) {row['r_noresm_nact']:.2f};  PARSEC vs NorESM activation (same aerosol): median ratio "
              f"{row['ratio_parcel_nact']:.2f}, r(log) {row['r_nact_parcel_noresm']:.2f}")
    if "ratio_smax" in row:
        print(f"   peak supersaturation at w = WSUB ({row['smax_steps']} steps with NorESM Smax > 0): NorESM "
              f"{row['Smax_noresm_median']:.3f} %, PARSEC {row['Smax_parcel_wsub_median']:.3f} %; median ratio "
              f"PARSEC/NorESM {row['ratio_smax']:.2f}, r(log) {row['r_smax']:.2f}")
    elif "Smax_noresm_pct" in agg and not np.isfinite(agg["Smax_noresm_pct"]).any():
        print("   no NorESM Smax in the inputs (rerun noresm_station_subset.py and noresm_parcel_inputs.py)")
    if "ratio_parcelwsub_nact" in row:
        print(f"   PARSEC at w = WSUB (median {row['WSUB_median']:.2f} m/s) vs NorESM activation: median ratio "
              f"{row['ratio_parcelwsub_nact']:.2f}, r(log) {row['r_parcelwsub_nact']:.2f}")
    return agg, row, prof


def figure(rows, profs, wt, path):
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left",
                         "savefig.dpi": 400, "savefig.bbox": "tight"})
    n = len(rows)
    fig, axs = plt.subplots(2, n, figsize=(7.2, 5.0), sharex=True, squeeze=False,
                            gridspec_kw={"hspace": 0.12, "wspace": 0.25, "height_ratios": [1.1, 1]})
    for j, (row, prof) in enumerate(zip(rows, profs)):
        d = prof["D_nm"].values
        a0, a1 = axs[0, j], axs[1, j]
        for k, lab, c, ls in KEYS:
            a0.plot(d, prof[f"S_{k}"], color=c, ls=ls, lw=1.3, label=lab)
            if not np.isfinite(prof[f"S_{k}"]).any():
                continue
            if k in ("obs", "noresm"):
                a0.fill_between(d, prof[f"S_{k}_lo"], prof[f"S_{k}_hi"], color=c, alpha=0.12, lw=0)
            if np.isfinite(row[f"Dd_{k}"]):
                for ax in (a0, a1):
                    ax.axvline(row[f"Dd_{k}"], color=c, ls=":", lw=0.9)
            if k in ("obs", "noresm"):
                a1.plot(d, 10 ** prof[f"meanlogN_{k}"], color=c, lw=1.3)
            if np.isfinite(row[f"meanlogNd_{k}"]):
                a1.axhline(10 ** row[f"meanlogNd_{k}"], color=c, ls=ls, lw=0.9, alpha=0.8)
        a0.axhline(0, color="0.6", lw=0.7)
        a0.axhline(1, color="0.6", lw=0.7, ls=":")
        a0.set_ylim(-0.5, 1.5)
        name = {"pallas": "Pallas", "mace-head": "Mace Head"}.get(row["site"], row["site"])
        a0.set_title(f"{name}: {row['steps']} model steps ({row['obs_hours']} observed hours)")
        a1.set_xscale("log")
        a1.set_yscale("log")
        a1.set_xlabel("Cutoff diameter D (nm)")
        a1.set_xticks([20, 50, 100, 200, 500])
        a1.set_xticklabels(["20", "50", "100", "200", "500"])
        a1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())    # no labels on the minor log ticks
        a1.set_xlim(15, 600)
        lv = [10 ** row[f"meanlogNd_{k}"] for k, *_ in KEYS if np.isfinite(row[f"meanlogNd_{k}"])]
        a1.set_ylim(min(lv) / 5, None)                             # down to a bit below the lowest Nd level
        if j == 0:
            a0.set_ylabel("Susceptibility S(D)")
            a1.set_ylabel("Mean N(>D); lines: mean Nd (cm$^{-3}$)")
    h = [plt.Line2D([], [], color=c, ls=ls, lw=1.3, label=lab) for _, lab, c, ls in KEYS]
    h.append(plt.Line2D([], [], color="0.3", ls=":", lw=0.9, label="closure diameter D$_\\Delta$"))
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3)
    fig.text(0.01, -0.12, f"Same model steps for all; parcel Nd with {wt} updraft weighting. Bottom: the "
             "observed and NorESM N(>D) curves cross their own mean Nd line at D$_\\Delta$.",
             fontsize=7, color="0.35")
    fig.savefig(path)
    print(f"-> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sites", nargs="+", default=["pallas", "mace-head"])
    ap.add_argument("--obs-resdir", default=os.path.join(HERE, "results_v1"))
    ap.add_argument("--model-resdir", default=os.path.join(HERE, "results_noresm"))
    ap.add_argument("--model-inputs", default=os.path.join(HERE, "inputs_noresm"))
    ap.add_argument("--model-rundir", default=os.path.join(HERE, "runs_noresm"))
    ap.add_argument("--criterion", type=int, default=2, help="PARSEC activation criterion (2 = AC5, as compare_nd)")
    ap.add_argument("--weighting", choices=["pdf", "flux"], default="pdf")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--obs-repo", default=os.environ.get("OBS_REPO"))
    ap.add_argument("--out", default=os.path.join(HERE, "results_noresm", "matched"))
    a = ap.parse_args()
    if not a.obs_repo:
        ap.error("give --obs-repo or set OBS_REPO")
    sys.path.insert(0, a.obs_repo)
    import arm_ena_nd_pnsd as aq
    os.makedirs(a.out, exist_ok=True)
    steps, rows, profs = [], [], []
    for s in a.sites:
        r = build(s, a, aq)
        if r is not None:
            steps.append(r[0]); rows.append(r[1]); profs.append(r[2])
    if not rows:
        raise SystemExit("nothing matched")
    pd.concat(steps).to_csv(os.path.join(a.out, "matched_steps.csv"), float_format="%.4g")
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "matched_summary.csv"), index=False, float_format="%.4g")
    figure(rows, profs, a.weighting, os.path.join(a.out, f"matched_profiles_{a.weighting}.png"))


if __name__ == "__main__":
    main()
