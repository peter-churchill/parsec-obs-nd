#!/usr/bin/env python
"""Publication figures of the susceptibility comparison (susceptibility_parcel.py summary.csv).

One point per site, coloured by how Nd was measured (as summary_figures.py); aircraft campaigns whose aerosol
spectrum starts at 60-120 nm (UHSAS or PCASP only) are open markers. One updraft weighting for the parcel model (default
pdf). Bars are the 95 % day-block bootstrap intervals from susceptibility_parcel.py (N_tot: interquartile range).

  susc_s_vs_ddelta_<w>.png      S(D_Delta) against D_Delta: observed | parcel
  susc_ddelta_vs_dact_<w>.png   D_Delta against the parcel activation diameter (closure-equivalent), 1:1 line:
                                observed D_Delta | parcel D_Delta; star: observed activation diameter (Zeppelin)
  susc_vs_ntot_<w>.png          D_Delta (top) and S(D_Delta) (bottom) against N_tot: observed | parcel
  susc_profiles_<w>.png         S(D) against cutoff diameter for every site (<site>_profiles.csv next to the summary):
                                observed (black, 95 % band) and parcel; dashed: D_Delta; panels grouped by Nd method

python susceptibility_figures.py --summary results_v1/susceptibility_parcel/summary.csv
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
from scipy.stats import spearmanr

from summary_figures import METHODS, TRUNCATED, add_quality_arg, drop_quality, pretty, style

COLOUR = {k: c for k, _, c in METHODS}
LABEL = {k: lab for k, lab, _ in METHODS}


def log_axis(ax, which, ticks):
    a = ax.xaxis if which == "x" else ax.yaxis
    getattr(ax, f"set_{which}scale")("log")
    a.set_major_locator(FixedLocator(ticks))
    a.set_minor_locator(NullLocator())
    a.set_minor_formatter(NullFormatter())
    (ax.set_xticklabels if which == "x" else ax.set_yticklabels)([f"{v:g}" if v < 1e4 else f"{v / 1e3:g}k"
                                                                  for v in ticks])


def col(t, c):
    return t[c].to_numpy(float) if c in t else np.full(len(t), np.nan)


def err(t, c, lo, hi):
    if lo not in t or hi not in t:
        return None
    e = np.vstack([t[c] - t[lo], t[hi] - t[c]]).astype(float)
    return np.where(np.isfinite(e), np.clip(e, 0, None), 0)


def rho(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4:
        return ""
    r, p = spearmanr(x[ok], y[ok])
    return f"ρ = {r:.2f} (n = {ok.sum()})"


def points(ax, t, x, y, xe=None, ye=None):
    for i in range(len(t)):
        if not (np.isfinite(x[i]) and np.isfinite(y[i])):
            continue
        c = COLOUR.get(t["kind"].iloc[i], "0.4")
        trunc = t["site"].iloc[i].replace("_aircraft", "") in TRUNCATED
        ax.errorbar(x[i], y[i], xerr=None if xe is None else xe[:, [i]], yerr=None if ye is None else ye[:, [i]],
                    ls="", color=c, elinewidth=0.6, alpha=0.45, capsize=0, zorder=1)
        ax.plot(x[i], y[i], "o", ms=4.5, mfc="white" if trunc else c, mec=c, mew=1.0 if trunc else 0.4, zorder=3)


def name(site):
    """display name; the Cloudnet record of a station that also has another Nd method says so"""
    n = pretty(site).replace(" †", "")
    return n + " (Cloudnet)" if site in ("ena_cloudnet", "sgp_cloudnet", "lasic_cloudnet") else n


def label(ax, t, x, y, sites="auto", n=3, **_):
    """Name a few sites next to their points, after the axis limits are final, with a thin leader line.
    sites="auto": the n points farthest from the panel's median point (in axes fractions), i.e. the ones a
    reader asks about; or a list of site names. The text is pushed away from the median, so it does not sit on
    the cluster, and kept inside the panel."""
    fr = ax.transAxes.inverted().transform(ax.transData.transform(np.column_stack([x, y])))
    ok = np.isfinite(fr).all(axis=1) & (fr >= 0).all(axis=1) & (fr <= 1).all(axis=1)
    if not ok.any():
        return
    c = np.median(fr[ok], axis=0)
    if isinstance(sites, str) and sites == "auto":
        d = np.where(ok, np.hypot(*(fr - c).T), -1)
        idx = [i for i in np.argsort(d)[::-1][:n] if d[i] > 0.12]       # only points clearly apart
    else:
        idx = [np.flatnonzero(t["site"].to_numpy() == s_)[0] for s_ in sites if (t["site"] == s_).any()]
        idx = [i for i in idx if ok[i]]
    for i in idx:
        v = fr[i] - c
        v = v / (np.hypot(*v) or 1.0)
        tx, ty = fr[i] + 0.10 * v                                        # text position, axes fractions
        tx, ty = float(np.clip(tx, 0.04, 0.96)), float(np.clip(ty, 0.06, 0.94))
        ax.annotate(name(t["site"].iloc[i]), (x[i], y[i]), xytext=(tx, ty), textcoords="axes fraction",
                    ha="left" if v[0] >= 0 else "right", va="center",
                    fontsize=plt.rcParams["ytick.labelsize"], color="0.2",
                    arrowprops=dict(arrowstyle="-", lw=0.5, color="0.45", shrinkA=1, shrinkB=3))


def legend(fig, y=-0.02):
    h = [Line2D([], [], marker="o", ls="", ms=5, color=c, label=lab) for k, lab, c in METHODS]
    h.append(Line2D([], [], marker="o", ls="", ms=5, mfc="white", mec="0.3", label="Spectrum from 60-120 nm"))
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, y), ncol=3, handletextpad=0.2,
               columnspacing=1.0, fontsize=plt.rcParams["legend.fontsize"])


def fig_s_vs_ddelta(t, w):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharex=True, sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, k, ttl in ((axs[0], "obs", "Observed Nd"), (axs[1], f"parcel_{w}", f"Parcel model ({w} weighting)")):
        x, y = col(t, f"Dd_{k}"), col(t, f"S_Dd_{k}")
        points(ax, t, x, y, err(t, f"Dd_{k}", f"Dd_{k}_lo", f"Dd_{k}_hi"),
               err(t, f"S_Dd_{k}", f"S_Dd_{k}_lo", f"S_Dd_{k}_hi"))
        ax.axhline(0, color="0.6", lw=0.7, zorder=0)
        ax.axhline(1, color="0.6", lw=0.7, ls=":", zorder=0)
        log_axis(ax, "x", [20, 50, 100, 200])
        ax.set_xlim(12, 400)
        label(ax, t, x, y)
        ax.set_title(f"{ttl}\n{rho(x, y)}")
        ax.set_xlabel("Closure diameter D$_\\Delta$ (nm)")
    axs[0].set_ylabel("Susceptibility S(D$_\\Delta$)")
    axs[1].tick_params(labelleft=False)
    legend(fig)
    return fig


def fig_ddelta_vs_dact(t, w):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), sharex=True, sharey=True, gridspec_kw={"wspace": 0.08})
    x = col(t, f"Dact_{w}_closure")
    lim = (10, 400)
    for ax, k, ttl in ((axs[0], "obs", "Observed D$_\\Delta$"), (axs[1], f"parcel_{w}", f"Parcel D$_\\Delta$ ({w} weighting)")):
        y = col(t, f"Dd_{k}")
        points(ax, t, x, y, None, err(t, f"Dd_{k}", f"Dd_{k}_lo", f"Dd_{k}_hi"))
        ax.plot(lim, lim, color="0.25", lw=0.8, zorder=0)
        log_axis(ax, "x", [20, 50, 100, 200])
        log_axis(ax, "y", [20, 50, 100, 200])
        ax.set(xlim=lim, ylim=lim, aspect="equal")
        label(ax, t, x, y)
        ax.set_title(f"{ttl}\n{rho(x, y)}")
        ax.set_xlabel("Parcel activation diameter (nm)")
    zo, zy = col(t, "Dact_obs_median"), col(t, "Dd_obs")
    for i in np.flatnonzero(np.isfinite(zo) & np.isfinite(zy)):
        axs[0].plot(zo[i], zy[i], "*", ms=10, color=COLOUR.get(t["kind"].iloc[i], "0.4"), mec="k", mew=0.5, zorder=4)
        axs[0].annotate(f"{pretty(t['site'].iloc[i])}: observed\nactivation diameter", (zo[i], zy[i]),
                        xytext=(-8, 8), textcoords="offset points", ha="right", va="bottom",
                        fontsize=plt.rcParams["ytick.labelsize"], color="0.2")
    axs[0].set_ylabel("Closure diameter D$_\\Delta$ (nm)")
    axs[1].tick_params(labelleft=False)
    legend(fig, y=-0.0)
    return fig


def fig_vs_ntot(t, w):
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4), sharex=True, sharey="row",
                            gridspec_kw={"wspace": 0.08, "hspace": 0.12})
    x = col(t, "Ntot_median")
    xe = err(t, "Ntot_median", "Ntot_q25", "Ntot_q75")
    for j, (k, ttl) in enumerate((("obs", "Observed Nd"), (f"parcel_{w}", f"Parcel model ({w} weighting)"))):
        for i, (yc, ylab) in enumerate(((f"Dd_{k}", "Closure diameter D$_\\Delta$ (nm)"),
                                        (f"S_Dd_{k}", "Susceptibility S(D$_\\Delta$)"))):
            ax = axs[i, j]
            y = col(t, yc)
            points(ax, t, x, y, xe, err(t, yc, f"{yc}_lo", f"{yc}_hi"))
            ax.text(0.98, 0.03 if i == 0 else 0.97, rho(x, y), transform=ax.transAxes, ha="right",
                    va="bottom" if i == 0 else "top", fontsize=plt.rcParams["legend.fontsize"], color="0.2")
            if i == 0:
                log_axis(ax, "y", [20, 50, 100, 200])
                ax.set_title(ttl)
            else:
                ax.axhline(0, color="0.6", lw=0.7, zorder=0)
                ax.axhline(1, color="0.6", lw=0.7, ls=":", zorder=0)
                log_axis(ax, "x", [30, 100, 300, 1000, 3000, 10000])
                ax.set_xlabel("Aerosol number N$_{tot}$ (cm$^{-3}$)")
            if j == 0:
                ax.set_ylabel(ylab)
            else:
                ax.tick_params(labelleft=False)
    axs[0, 0].set_xlim(20, 15000)
    for i in range(2):
        for j in range(2):
            k = "obs" if j == 0 else f"parcel_{w}"
            label(axs[i, j], t, x, col(t, f"Dd_{k}" if i == 0 else f"S_Dd_{k}"))
    legend(fig, y=0.03)
    return fig


PARCEL = "#D55E00"     # parcel profiles: a hue none of the method colours uses


SHORT_NAMES = {"schneefernerhaus": "Schneefernerh.", "epcape_soledad": "EPCAPE Soledad",   # narrow panels
               "activate_summer_aircraft": "ACTIVATE sum.", "activate_winter_aircraft": "ACTIVATE win."}


def fig_profiles(t, w, profdir, ncol=6, ylim=(-1.5, 2.0)):
    order = []
    for key, _, _ in METHODS:
        sub = t[t["kind"] == key].sort_values("Ntot_median")
        order += [r for _, r in sub.iterrows() if (Path(profdir) / f"{r['site']}_profiles.csv").exists()]
    n = len(order)
    if n == 0:
        print(f"profiles: no <site>_profiles.csv in {profdir}; figure skipped")
        return None
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(7.2, 1.18 * nrow + 0.5), sharex=True, sharey=True,
                            gridspec_kw={"wspace": 0.08, "hspace": 0.42})
    axs = np.atleast_2d(axs)
    clipped = []
    for ax, r in zip(axs.flat, order):
        p = pd.read_csv(Path(profdir) / f"{r['site']}_profiles.csv")
        d = p["D_nm"].to_numpy(float)
        so, sp = p["S_obs"].to_numpy(float), p[f"S_parcel_{w}"].to_numpy(float)
        if np.nanmin(np.r_[so, sp]) < ylim[0] or np.nanmax(np.r_[so, sp]) > ylim[1]:
            clipped.append(r["site"])
        ax.fill_between(d, p["S_obs_lo"], p["S_obs_hi"], color="0.85", lw=0, zorder=0)
        ax.axhline(0, color="0.6", lw=0.5, zorder=0)
        ax.axhline(1, color="0.6", lw=0.5, ls=":", zorder=0)
        ax.plot(d, so, color="k", lw=1.0, zorder=2)
        ax.plot(d, sp, color=PARCEL, lw=1.0, zorder=3)
        for c, k in (("k", "obs"), (PARCEL, f"parcel_{w}")):
            v = r.get(f"Dd_{k}", np.nan)
            if np.isfinite(v):
                ax.axvline(v, color=c, lw=0.7, ls="--", zorder=1)
        ax.set_title(SHORT_NAMES.get(r["site"], name(r["site"])), color=COLOUR.get(r["kind"], "0.3"),
                     fontsize=plt.rcParams["legend.fontsize"], pad=2)
    for ax in axs.flat[n:]:
        ax.set_visible(False)
    ax0 = axs.flat[0]
    log_axis(ax0, "x", [10, 30, 100])
    ax0.set_xlim(9, 350)
    ax0.set_ylim(*ylim)
    ax0.set_yticks([-1, 0, 1, 2])
    for i in range(nrow):
        for j in range(ncol):
            k = i * ncol + j
            if k >= n:
                continue
            last_in_col = k + ncol >= n
            axs[i, j].tick_params(labelbottom=last_in_col, labelleft=(j == 0))
            if last_in_col:
                axs[i, j].set_xlabel("D (nm)", fontsize=plt.rcParams["legend.fontsize"], labelpad=1)
    fig.supylabel("Susceptibility S(D) = dln N$_d$ / dln N(>D)", fontsize=plt.rcParams["axes.labelsize"], x=0.04)
    h = [Line2D([], [], color="k", lw=1.0, label="observed"),
         Patch(color="0.85", label="observed, 95 % interval"),
         Line2D([], [], color=PARCEL, lw=1.0, label=f"parcel ({w} weighting)"),
         Line2D([], [], color="0.3", lw=0.7, ls="--", label="closure diameter D$_\\Delta$")]
    h += [Patch(color=c, label=lab) for _, lab, c in METHODS]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.045), ncol=4, handlelength=1.6,
               handletextpad=0.4, columnspacing=1.0, fontsize=plt.rcParams["legend.fontsize"])
    if clipped:
        print(f"profiles: S outside {ylim} clipped at {', '.join(clipped)}")
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", default="results_v1/susceptibility_parcel/summary.csv")
    ap.add_argument("--weighting", choices=["pdf", "flux"], default="pdf")
    ap.add_argument("--outdir", help="default: the summary's folder/figures")
    ap.add_argument("--profiles", help="folder with <site>_profiles.csv (default: the summary's folder)")
    add_quality_arg(ap)
    a = ap.parse_args()
    style()
    t = pd.read_csv(a.summary)
    t = t[t["group"] == "all"] if "group" in t else t
    t = drop_quality(t, a.exclude_quality)
    out = Path(a.outdir or Path(a.summary).parent / "figures")
    out.mkdir(parents=True, exist_ok=True)
    profdir = a.profiles or Path(a.summary).parent
    for fname, f in (("susc_s_vs_ddelta", fig_s_vs_ddelta), ("susc_ddelta_vs_dact", fig_ddelta_vs_dact),
                     ("susc_vs_ntot", fig_vs_ntot),
                     ("susc_profiles", lambda tt, ww: fig_profiles(tt, ww, profdir))):
        fig = f(t.reset_index(drop=True), a.weighting)
        if fig is None:
            continue
        p = out / f"{fname}_{a.weighting}.png"
        fig.savefig(p)
        print(f"-> {p}")


if __name__ == "__main__":
    main()
