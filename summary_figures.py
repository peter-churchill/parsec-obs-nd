#!/usr/bin/env python
"""Summary figures of the parcel-vs-observed Nd comparison (compare_nd.py output).

Reads <resdir>/nd_comparison_hours.csv and draws, for one updraft weighting (default pdf) and the
observed-updraft variant, hours flagged usable only:

  nd_ratio_by_site_<weighting>.png    parcel / observed Nd per site: box (median, quartiles, 5-95 %) on a log
                                      axis, sites grouped by how Nd was measured; right panel: correlation of
                                      log Nd per site
  nd_scatter_by_method_<weighting>.png  parcel against observed Nd, one panel per measurement method, hours
                                      as hexagonal-bin counts, 1:1 line, n and r in each panel

python summary_figures.py --resdir results_v1                 # AC5 results
python summary_figures.py --resdir results_v1_ac1 --weighting flux
"""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

HERE = Path(__file__).resolve().parent

# how Nd was measured -> group label, colour (Okabe-Ito, colour-vision safe)
METHODS = [("aircraft", "Aircraft, in cloud", "#0072B2"),
           ("insitu", "Station in cloud, in situ", "#009E73"),
           ("ndrop", "Retrieval: ARM NDROP", "#E69F00"),
           ("cloudnet", "Retrieval: Cloudnet", "#CC79A7")]
SHORT = {"aircraft": "Aircraft", "insitu": "Station, in situ", "ndrop": "NDROP retrieval",
         "cloudnet": "Cloudnet retrieval"}
NICE = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100]
NAMES = {"ace-ena": "ACE-ENA", "hi-scale": "HI-SCALE", "activate": "ACTIVATE",
         "activate_winter": "ACTIVATE winter", "activate_summer": "ACTIVATE summer", "vocals": "VOCALS-REx",
         "leipzig": "Leipzig", "juelich": "Jülich", "chilbolton": "Chilbolton", "cacti": "CACTI",
         "goamazon": "GoAmazon", "camp2ex": "CAMP2EX", "naames": "NAAMES", "oracles": "ORACLES",
         "acapex": "ACAPEX", "acme-v": "ACME-V", "cset": "CSET", "socrates": "SOCRATES",
         "ena": "ENA", "ena_cloudnet": "ENA", "sgp": "SGP", "sgp_cloudnet": "SGP", "lasic": "LASIC",
         "lasic_cloudnet": "LASIC", "epcape_pier": "EPCAPE pier", "epcape_soledad": "EPCAPE Mt Soledad",
         "mace-head": "Mace Head", "ny-alesund": "Ny-Ålesund", "schneefernerhaus": "Schneefernerhaus",
         "kenttarova": "Kenttärova", "hyytiala": "Hyytiälä", "puijo": "Puijo", "pallas": "Pallas",
         "zeppelin": "Zeppelin", "norunda": "Norunda", "palaiseau": "Palaiseau", "cabauw": "Cabauw",
         "granada": "Granada", "bucharest": "Bucharest", "melpitz": "Melpitz", "bankhead": "Bankhead"}
TRUNCATED = {"acapex", "acme-v", "cset", "socrates", "vocals"}   # spectrum starts at 60-120 nm (UHSAS or PCASP)
# boxplot orientation: "orientation" from Matplotlib 3.10, "vert" before (deprecated in 3.11)
HORIZONTAL = ({"orientation": "horizontal"} if tuple(int(v) for v in matplotlib.__version__.split(".")[:2]) >= (3, 10)
              else {"vert": False})


def pretty(site):
    s = site.replace("_aircraft", "")
    name = NAMES.get(s, s.replace("_", " ").title())
    return name + (" †" if s in TRUNCATED else "")


def style(sizes=(9, 8, 7)):
    base, mid, small = sizes
    plt.rcParams.update({
        "font.size": base, "axes.titlesize": base, "axes.labelsize": base, "legend.fontsize": mid,
        "xtick.labelsize": small, "ytick.labelsize": small, "axes.titlelocation": "left",
        "axes.titleweight": "normal", "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})


EXCLUDE_DEFAULT = ["parked"]        # review ratings (sites.QUALITY) left out of the main figures and pooled numbers


def drop_quality(t, exclude, col="site"):
    """Leave out sites whose site-review rating (sites.QUALITY) is in `exclude`; prints what was dropped."""
    import sys
    sys.path.insert(0, str(HERE))
    from sites import QUALITY
    if not exclude:
        return t
    bad = t[col].map(lambda s: QUALITY.get(s, "?") in exclude)
    if bad.any():
        print(f"left out ({', '.join(exclude)} in the site reviews): {', '.join(sorted(t.loc[bad, col].unique()))}")
    return t[~bad]


def add_quality_arg(ap):
    ap.add_argument("--exclude-quality", nargs="*", default=EXCLUDE_DEFAULT,
                    help="site-review ratings to leave out (default: parked; give no value to keep every site)")


def load(resdir, weighting, exclude=()):
    t = pd.read_csv(Path(resdir) / "nd_comparison_hours.csv")
    t = drop_quality(t, exclude)
    t = t[(t["variant"] == "obs") & (t["weighting"] == weighting) & t["usable"].astype(bool)]
    t = t[(t["Nd_obs"] > 0) & (t["Nd_parcel"] > 0)].copy()
    t["ratio"] = t["Nd_parcel"] / t["Nd_obs"]
    t["method"] = t["nd_method"].astype(str)
    return t


def site_stats(t):
    g = t.groupby("site")
    s = pd.DataFrame({"n": g.size(), "method": g["method"].first(), "median": g["ratio"].median()})
    s["r"] = g.apply(lambda x: np.corrcoef(np.log(x["Nd_obs"]), np.log(x["Nd_parcel"]))[0, 1]
                     if len(x) > 2 else np.nan)
    return s


def log_ticks(ax, axis, values, labels):
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(FixedLocator(values))
    a.set_minor_locator(NullLocator())
    a.set_minor_formatter(NullFormatter())
    (ax.set_xticklabels if axis == "x" else ax.set_yticklabels)(labels)


def fig_ratio_by_site(t, weighting, min_n=5):
    s = site_stats(t)
    s = s[s["n"] >= min_n]
    rows, groups = [], []                           # top to bottom: methods in METHODS order, sites by median
    for key, label, colour in METHODS:
        sub = s[s["method"] == key].sort_values("median", ascending=False)
        if len(sub):
            groups.append((label, colour, len(rows), len(rows) + len(sub) - 1))
            rows += list(sub.index)
    ypos = {site: i for i, site in enumerate(rows)}
    # a gap of one row between method groups
    gap = {site: sum(1 for (_, _, a, _) in groups if ypos[site] >= a and a > 0) for site in rows}
    y = {site: ypos[site] + gap[site] for site in rows}
    height = 0.19 * (len(rows) + len(groups)) + 0.9
    fig, (ax, axr) = plt.subplots(1, 2, figsize=(7.2, height), sharey=True,
                                  gridspec_kw={"width_ratios": [3.2, 1], "wspace": 0.09})
    colour_of = {k: c for k, _, c in METHODS}
    for site in rows:
        r = t.loc[t["site"] == site, "ratio"].to_numpy()
        c = colour_of.get(s.loc[site, "method"], "0.4")
        ax.boxplot([r], positions=[y[site]], **HORIZONTAL, widths=0.62, whis=(5, 95), showfliers=False,
                   patch_artist=True, manage_ticks=False,
                   boxprops=dict(facecolor=c, alpha=0.35, edgecolor=c, linewidth=0.8),
                   whiskerprops=dict(color=c, linewidth=0.8), capprops=dict(color=c, linewidth=0.8),
                   medianprops=dict(color=c, linewidth=1.8))
        axr.plot(s.loc[site, "r"], y[site], "o", ms=4, color=c, clip_on=False)
    ax.axvline(1.0, color="0.25", linewidth=0.8, zorder=0)
    ax.set_xscale("log")
    lo = min(np.percentile(t.loc[t["site"] == x, "ratio"], 5) for x in rows)
    hi = max(np.percentile(t.loc[t["site"] == x, "ratio"], 95) for x in rows)
    lo, hi = min(lo, 0.5) / 1.6, max(hi, 2) * 1.25
    ax.set_xlim(lo, hi)
    ticks = [v for v in NICE if lo * 1.3 <= v <= hi / 1.5]     # keep labels clear of the panel edges
    log_ticks(ax, "x", ticks, [f"{v:g}" for v in ticks])
    ax.set_yticks([y[site] for site in rows])
    ax.set_yticklabels([f"{pretty(site)}  ({s.loc[site, 'n']})" for site in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Parcel / observed droplet number")
    ax.set_title(f"Parcel model matches in-cloud measurements, not retrievals ({weighting} weighting)")
    for label, colour, a, b in groups:            # group header just above each group's first row
        ax.text(lo * 1.04, y[rows[a]] - 0.85, label, color=colour, fontsize=plt.rcParams["legend.fontsize"],
                fontweight="bold", va="center", ha="left")
    axr.axvline(0.0, color="0.25", linewidth=0.8, zorder=0)
    axr.set_xlim(-0.5, 1.0)
    axr.set_xticks([-0.5, 0, 0.5, 1])
    axr.set_xticklabels(["−0.5", "0", "0.5", "1"])
    axr.set_xlabel("Correlation, log Nd")
    axr.tick_params(axis="y", length=0)
    axr.spines["left"].set_visible(False)
    ax.set_ylim(max(y.values()) + 0.8, -1.4)
    return fig


def fig_scatter_by_method(t, weighting):
    present = [m for m in METHODS if (t["method"] == m[0]).any()]
    fig, axes = plt.subplots(1, len(present), figsize=(7.2, 2.35), sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0.08})
    axes = np.atleast_1d(axes)
    v = np.concatenate([t["Nd_obs"].to_numpy(), t["Nd_parcel"].to_numpy()])
    lo, hi = np.percentile(v, [0.2, 99.8])        # hexbins show the bulk; the few hours beyond are counted
    lim = (10 ** (np.floor(np.log10(lo) * 2) / 2), 10 ** (np.ceil(np.log10(hi) * 2) / 2))
    outside = int(((t["Nd_obs"] < lim[0]) | (t["Nd_obs"] > lim[1]) |
                   (t["Nd_parcel"] < lim[0]) | (t["Nd_parcel"] > lim[1])).sum())
    print(f"scatter: axes {lim[0]:g}-{lim[1]:g} cm-3; {outside} of {len(t)} hours lie outside (not drawn)")
    hbs = []
    for ax, (key, label, colour) in zip(axes, present):
        x = t.loc[t["method"] == key, "Nd_obs"].to_numpy()
        yv = t.loc[t["method"] == key, "Nd_parcel"].to_numpy()
        keep = (x >= lim[0]) & (x <= lim[1]) & (yv >= lim[0]) & (yv <= lim[1])
        hb = ax.hexbin(x[keep], yv[keep], xscale="log", yscale="log", gridsize=28, extent=(np.log10(lim[0]), np.log10(lim[1]),
                       np.log10(lim[0]), np.log10(lim[1])), mincnt=1, cmap="viridis", linewidths=0)
        hbs.append(hb)
        ax.plot(lim, lim, color="0.25", linewidth=0.8)
        r = np.corrcoef(np.log(x), np.log(yv))[0, 1]
        ax.set_title(f"{SHORT[key]}\nn = {len(x)}, r = {r:.2f}", color=colour,
                     fontsize=plt.rcParams["axes.titlesize"])
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_aspect("equal")
    dec = [10.0 ** k for k in range(-1, 6) if lim[0] <= 10.0 ** k <= lim[1]]
    if len(dec) > 4:
        dec = dec[::2]
    lab = [f"{d:g}" if d < 1e4 else f"{d / 1e3:g}k" for d in dec]
    for ax in axes:
        log_ticks(ax, "x", dec, lab)
        log_ticks(ax, "y", dec, lab)
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    axes[0].set_ylabel("Parcel Nd (cm$^{-3}$)")
    fig.supxlabel("Observed Nd (cm$^{-3}$)", fontsize=plt.rcParams["axes.labelsize"], y=0.0)
    # one colour scale for every panel (each hexbin would otherwise scale to its own maximum count)
    cmax = max(float(np.nanmax(h.get_array())) for h in hbs if h.get_array().size)
    for h in hbs:
        h.set_norm(LogNorm(vmin=1, vmax=cmax))
    cb = fig.colorbar(hbs[0], ax=list(axes), fraction=0.025, pad=0.015)
    cb.set_label("Hours or passes per bin")
    cticks = [c for c in (1, 3, 10, 30, 100, 300, 1000, 3000) if c <= cmax]
    cb.set_ticks(cticks)
    cb.set_ticklabels([str(c) for c in cticks])
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=plt.rcParams["ytick.labelsize"])
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resdir", default=str(HERE / "results_v1"))
    ap.add_argument("--weighting", choices=["pdf", "flux"], default="pdf")
    ap.add_argument("--min-n", type=int, default=5, help="sites with fewer hours are left out of the box plot")
    ap.add_argument("--outdir", help="default <resdir>/figures")
    add_quality_arg(ap)
    a = ap.parse_args()
    style()
    t = load(a.resdir, a.weighting, a.exclude_quality)
    out = Path(a.outdir or Path(a.resdir) / "figures")
    out.mkdir(parents=True, exist_ok=True)
    f1 = fig_ratio_by_site(t, a.weighting, a.min_n)
    p1 = out / f"nd_ratio_by_site_{a.weighting}.png"
    f1.savefig(p1)
    f2 = fig_scatter_by_method(t, a.weighting)
    p2 = out / f"nd_scatter_by_method_{a.weighting}.png"
    f2.savefig(p2)
    print(f"-> {p1}\n-> {p2}")


if __name__ == "__main__":
    main()
