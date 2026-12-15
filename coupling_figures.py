#!/usr/bin/env python
"""Parcel vs observed Nd at the remote-sensing sites (ARM NDROP, Cloudnet), split by sub-cloud coupling.

Coupling comes from compare_nd.py (column `coupling` of <resdir>/nd_comparison_hours.csv; `coupling_source` says
whether the LCL came from surface met or, where there is none, the Cloudnet model): "coupled" when
|cloud base - LCL| <= 300 m (build_thermo.py's cbh_minus_lcl, else cbh_minus_lcl_model), "decoupled" above that,
"unknown" where neither surface met nor Cloudnet model humidity gives an LCL. The surface aerosol describes the air entering cloud base only
when the sub-cloud layer is coupled, so a closer parcel-observation match is expected there.

Writes, for one updraft weighting (default pdf), observed-updraft variant, usable hours only:
  <outdir>/nd_scatter_coupling_<weighting>.png   rows NDROP / Cloudnet; columns all, coupled, decoupled hours;
                                                 hexagonal-bin counts on one colour scale, 1:1 line;
                                                 n, r (log Nd) and median parcel/observed in each title
  <outdir>/nd_coupling_by_site_<weighting>.csv   per site and coupling class: hours, median ratio, r

python coupling_figures.py --resdir results_v1
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

from summary_figures import HERE, METHODS, add_quality_arg, load, log_ticks, pretty, style

ROWS = [m for m in METHODS if m[0] in ("ndrop", "cloudnet")]
COLS = [("all", "All hours"), ("coupled", "Coupled (|base − LCL| ≤ 300 m)"), ("decoupled", "Decoupled")]


def stats(d):
    if len(d) < 3:
        return len(d), np.nan, np.nan
    r = np.corrcoef(np.log(d["Nd_obs"]), np.log(d["Nd_parcel"]))[0, 1]
    return len(d), r, float(np.median(d["Nd_parcel"] / d["Nd_obs"]))


def fig_coupling(t):
    fig, axes = plt.subplots(len(ROWS), len(COLS), figsize=(7.2, 2.75 * len(ROWS)), sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0.1, "hspace": 0.55})
    fig.subplots_adjust(left=0.1, right=0.87, bottom=0.1, top=0.9)
    axes = np.atleast_2d(axes)
    v = np.concatenate([t["Nd_obs"].to_numpy(), t["Nd_parcel"].to_numpy()])
    lo, hi = np.percentile(v, [0.2, 99.8])
    lim = (10 ** (np.floor(np.log10(lo) * 2) / 2), 10 ** (np.ceil(np.log10(hi) * 2) / 2))
    ext = (np.log10(lim[0]), np.log10(lim[1]), np.log10(lim[0]), np.log10(lim[1]))
    hbs = []
    for i, (key, label, colour) in enumerate(ROWS):
        tm = t[t["method"] == key]
        for j, (cls, ctitle) in enumerate(COLS):
            ax = axes[i, j]
            d = tm if cls == "all" else tm[tm["coupling"] == cls]
            n, r, med = stats(d)
            x, y = d["Nd_obs"].to_numpy(), d["Nd_parcel"].to_numpy()
            keep = (x >= lim[0]) & (x <= lim[1]) & (y >= lim[0]) & (y <= lim[1])
            if keep.any():
                hbs.append(ax.hexbin(x[keep], y[keep], xscale="log", yscale="log", gridsize=24, extent=ext,
                                     mincnt=1, cmap="viridis", linewidths=0))
            ax.plot(lim, lim, color="0.25", linewidth=0.8)
            ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_aspect("equal")
            head = f"{label.split(': ')[-1]}: {ctitle.split(' (')[0].lower()}"
            ax.set_title(f"{head}\nn = {n}" + (f", r = {r:.2f}\nratio {med:.2f}" if n >= 3 else "\n"),
                         color=colour, fontsize=plt.rcParams["axes.titlesize"])
    dec = [10.0 ** k for k in range(-1, 6) if lim[0] <= 10.0 ** k <= lim[1]]
    lab = [f"{d:g}" if d < 1e4 else f"{d / 1e3:g}k" for d in dec]
    for ax in axes.flat:
        log_ticks(ax, "x", dec, lab)
        log_ticks(ax, "y", dec, lab)
    for ax in axes[:, 1:].flat:
        ax.tick_params(labelleft=False)
    for ax in axes[:-1].flat:
        ax.tick_params(labelbottom=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Parcel Nd (cm$^{-3}$)")
    fig.supxlabel("Observed Nd (cm$^{-3}$)", fontsize=plt.rcParams["axes.labelsize"], y=0.02)
    cmax = max(float(np.nanmax(h.get_array())) for h in hbs if h.get_array().size)
    for h in hbs:
        h.set_norm(LogNorm(vmin=1, vmax=cmax))
    pos = axes[-1, -1].get_position(), axes[0, -1].get_position()
    cax = fig.add_axes([0.895, pos[0].y0, 0.015, pos[1].y1 - pos[0].y0])
    cb = fig.colorbar(hbs[0], cax=cax)
    cb.set_label("Hours per bin")
    cticks = [c for c in (1, 3, 10, 30, 100, 300, 1000) if c <= cmax]
    cb.set_ticks(cticks); cb.set_ticklabels([str(c) for c in cticks]); cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=plt.rcParams["ytick.labelsize"])
    fig.text(0.01, 0.005, "Coupled: |cloud base − LCL| ≤ 300 m (LCL from surface met, else the Cloudnet model).  "
             "ratio = median parcel / observed Nd; "
             "r = correlation of log Nd",
             fontsize=plt.rcParams["xtick.labelsize"], color="0.35")
    return fig


def by_site(t):
    rows = []
    for (site, method), g in t.groupby(["site", "method"]):
        row = {"site": pretty(site), "method": method}
        for cls in ("all", "coupled", "decoupled", "unknown"):
            d = g if cls == "all" else g[g["coupling"] == cls]
            n, r, med = stats(d)
            row.update({f"n_{cls}": n, f"ratio_{cls}": round(med, 2), f"r_{cls}": round(r, 2)})
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["method", "site"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resdir", default=str(HERE / "results_v1"))
    ap.add_argument("--weighting", choices=["pdf", "flux"], default="pdf")
    ap.add_argument("--outdir", help="default <resdir>/figures")
    add_quality_arg(ap)
    a = ap.parse_args()
    style()
    t = load(a.resdir, a.weighting, a.exclude_quality)
    if "coupling" not in t:
        raise SystemExit("no `coupling` column in nd_comparison_hours.csv: rerun compare_nd.py")
    t = t[t["method"].isin([m[0] for m in ROWS])]
    out = Path(a.outdir or Path(a.resdir) / "figures")
    out.mkdir(parents=True, exist_ok=True)
    tab = by_site(t)
    pcsv = out / f"nd_coupling_by_site_{a.weighting}.csv"
    tab.to_csv(pcsv, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(tab.to_string(index=False))
    print("\nhours by method and coupling:")
    print(t.groupby(["method", "coupling"]).size().unstack(fill_value=0).to_string())
    if "coupling_source" in t:
        print("\nLCL source (coupled + decoupled hours):")
        k = t[t["coupling"].isin(["coupled", "decoupled"])]
        print(k.groupby(["method", "coupling_source", "coupling"]).size().unstack(fill_value=0).to_string())
    f = fig_coupling(t)
    p = out / f"nd_scatter_coupling_{a.weighting}.png"
    f.savefig(p)
    print(f"-> {p}\n-> {pcsv}")


if __name__ == "__main__":
    main()
