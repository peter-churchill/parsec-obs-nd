"""
fit_pnsd.py -- hourly lognormal mode fits of the measured size distributions, for PARSEC v1.0.0.

PARSEC v1.0.0 takes the aerosol only as lognormal modes (initaer = 1, at most 4 modes per type), so each
hour's dN/dlogDp in inputs/<site>_parcel_inputs.nc is fitted with Hussein's DO_FIT algorithm
(dofit_hussein.py) for first guesses with 3, 2 and 1 modes. Each guess is refined by bounded least squares
(N >= 0, D within the measured range, 1.05 <= sigma <= 3), and the number of modes is chosen with Hussein's
tolerances on the refined residual. A 4th mode is tried where the 3-mode fit falls furthest below
the data and kept if it lowers the residual by more than TOL_3N. The refinement is needed because DO_FIT's linear solve for N can give a
mode outside the measured range a large negative N; dropping that mode afterwards leaves the rest unbalanced
(seen at LASIC, whose spectrum starts at 12 nm while DO_FIT's first mode is held to 2-10 nm).

Output: inputs/<site>_pnsd_modes.nc, on the same `hour` coordinate as the parcel inputs:
  mode_D       (hour, mode=4)  geometric mean diameter [nm], modes sorted by size, NaN where dropped
  mode_sigma   (hour, mode)  geometric standard deviation
  mode_N       (hour, mode)  number concentration [cm-3]
  n_modes      (hour)
  N50/N100/N200_meas, _fit   number above 50/100/200 nm, both summed over the same measured bins [cm-3]
  Ntot_meas, Ntot_fit        number over all measured bins [cm-3]
  fit_seconds  (hour)
For PARSEC: AerK_modeN = (mode_N * 1e6 [m-3], mode_D / 2 / 1000 [um radius], mode_sigma).

  python fit_pnsd.py --site pallas --sample 300 --plot 12      # test on 300 random hours
  python fit_pnsd.py --site pallas --jobs 8                    # all hours
"""
import argparse, os, time
from multiprocessing import Pool
import numpy as np
import pandas as pd
import xarray as xr

import dofit_hussein as dh

NMODE = 4                                            # PARSEC v1.0.0: up to 4 lognormal modes per type
THRESH_NM = (50, 100, 200)


def log_widths(d_nm):
    """dlog10(D) of each bin, from geometric midpoints between bin centres."""
    ld = np.log10(d_nm)
    edges = np.concatenate([[ld[0] - (ld[1] - ld[0]) / 2], (ld[1:] + ld[:-1]) / 2, [ld[-1] + (ld[-1] - ld[-2]) / 2]])
    return np.diff(edges)


def _modes(prm):
    """(D_nm, sigma, N) arrays of the positive, finite modes of a DO_FIT result."""
    D = np.ravel(np.asarray(prm[0], float)) * 1e9
    s = np.ravel(np.asarray(prm[1], float))
    N = np.ravel(np.asarray(prm[2], float))
    ok = np.isfinite(D) & np.isfinite(s) & np.isfinite(N) & (N > 0) & (s > 1)
    return D[ok], s[ok], N[ok]


def polish(d_nm, y, D, s, N):
    """Bounded least squares on all mode parameters, starting from a DO_FIT guess.
    N >= 0, D within the measured range (x0.8 / x1.25), 1.05 <= sigma <= 3. Returns (D, s, N, SSE)."""
    from scipy.optimize import least_squares
    k = len(D)
    lo_d, hi_d = np.log10(d_nm.min() * 0.8), np.log10(d_nm.max() * 1.25)
    x0 = np.concatenate([np.clip(np.log10(D), lo_d + 1e-6, hi_d - 1e-6),
                         np.clip(np.log10(s), np.log10(1.05) + 1e-6, np.log10(3) - 1e-6), np.maximum(N, 1e-3)])
    lb = np.concatenate([np.full(k, lo_d), np.full(k, np.log10(1.05)), np.zeros(k)])
    ub = np.concatenate([np.full(k, hi_d), np.full(k, np.log10(3)), np.full(k, np.inf)])
    def res(x):
        return model(d_nm, 10 ** x[:k], 10 ** x[k:2 * k], x[2 * k:]) - y
    r = least_squares(res, x0, bounds=(lb, ub), x_scale="jac", max_nfev=400)
    x = r.x
    D, s, N = 10 ** x[:k], 10 ** x[k:2 * k], x[2 * k:]
    keep = N > 1e-3 * max(N.sum(), 1e-9)            # drop modes the refit emptied
    D, s, N = D[keep], s[keep], N[keep]
    return D, s, N, float(np.sum((model(d_nm, D, s, N) - y) ** 2))


def fit_one(args):
    """Fit one hour. Hussein's 3-, 2- and 1-mode DO_FIT results are starting guesses; each is refined
    by polish(); the number of modes is then chosen with Hussein's tolerances on the residual:
    the fewest modes whose SSE <= (1 + TOL) x the SSE with one more mode (TOL_2N for 3->2, TOL_1N for 2->1).
    Returns (array[3 (D_nm, sigma, N), NMODE] sorted by D with NaN for unused modes, seconds, how)."""
    d_nm, dndlog, tol1, tol2, tol3, fine = args
    out = np.full((3, NMODE), np.nan)
    t0 = time.perf_counter()
    Dp, y = d_nm * 1e-9, list(dndlog)
    yy = np.asarray(dndlog, float)
    guesses = []
    for name, f in (("3M", lambda: dh.DO_FIT_400_3M(Dp, y, finescanning="yes" if fine else "no")),
                    ("main", lambda: dh.MAIN_FIT(Dp, y, TOL_1N=tol1, TOL_2N=tol2, finescanning="yes" if fine else "no")),
                    ("2NA", lambda: dh.DO_FIT_400_2M_NA_(Dp, y)),
                    ("2NN", lambda: dh.DO_FIT_400_2M_NN_(Dp, y)),
                    ("1M", lambda: dh.DO_FIT_400_1M(Dp, y))):
        try:
            D, s, N = _modes(f())
            if len(D):
                guesses.append((name, D, s, N))
        except Exception:
            pass
    best = {}                                        # n_modes -> (SSE, D, s, N, guess name)
    for name, D, s, N in guesses:
        try:
            D, s, N, sse = polish(d_nm, yy, D, s, N)
        except Exception:
            continue
        k = len(D)
        if k and (k not in best or sse < best[k][0]):
            best[k] = (sse, D, s, N, name)
    # 4th mode (Hussein's TOL_3N): add a mode where the best fit falls furthest below the data,
    # trying the whole range and D >= 50 nm separately, so a weak accumulation mode next to a
    # strong small-particle peak is not left unfitted.
    if best:
        sse3, D3, s3, N3, _ = best[max(best)]
        resid = yy - model(d_nm, D3, s3, N3)
        for sel in (np.ones_like(d_nm, bool), d_nm >= 50):
            if not sel.any() or resid[sel].max() <= 0:
                continue
            j = np.flatnonzero(sel)[np.argmax(resid[sel])]
            Dn = np.append(D3, d_nm[j]); sn = np.append(s3, 1.4)
            Nn = np.append(N3, resid[j] * np.sqrt(2 * np.pi) * np.log10(1.4))
            try:
                D, s, N, sse = polish(d_nm, yy, Dn, sn, Nn)
            except Exception:
                continue
            k = len(D)
            if k and k <= NMODE and (k not in best or sse < best[k][0]):
                best[k] = (sse, D, s, N, "4th")
    how = ""
    if best:
        ks = sorted(best)
        k = ks[-1]
        for k_lo, tol in ((3, tol3), (2, tol2), (1, tol1)):     # 4 -> 3, 3 -> 2, then 2 -> 1
            if k == k_lo + 1 and k_lo in best and best[k_lo][0] <= best[k][0] * (1 + tol):
                k = k_lo
        sse, D, s, N, how = best[k]
        o = np.argsort(D)
        n = min(len(D), NMODE)
        out[0, :n], out[1, :n], out[2, :n] = D[o][:n], s[o][:n], N[o][:n]
    return out, time.perf_counter() - t0, how


def model(d_nm, D, s, N):
    """Sum of lognormal modes, dN/dlog10Dp."""
    y = np.zeros_like(d_nm, dtype=float)
    for Dm, sm, Nm in zip(D, s, N):
        if np.isfinite(Nm):
            y += Nm / (np.sqrt(2 * np.pi) * np.log10(sm)) * np.exp(-0.5 * (np.log10(d_nm / Dm) / np.log10(sm)) ** 2)
    return y


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", required=True)
    ap.add_argument("--inputs", help="parcel inputs file (default inputs/<site>_parcel_inputs.nc)")
    ap.add_argument("--out", help="output file (default inputs/<site>_pnsd_modes.nc; with --sample, results/pnsd_fits/)")
    ap.add_argument("--sample", type=int, default=0, help="fit only this many random hours (test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tol1", type=float, default=0.010, help="Hussein TOL_1N (larger -> prefer 1 mode)")
    ap.add_argument("--tol2", type=float, default=0.005, help="Hussein TOL_2N (larger -> prefer 2 modes)")
    ap.add_argument("--tol3", type=float, default=0.005, help="Hussein TOL_3N (larger -> prefer 3 modes over 4)")
    ap.add_argument("--no-fine", action="store_true", help="skip the fine scan (faster, coarser)")
    ap.add_argument("--min-bins", type=int, default=15, help="skip hours with fewer finite bins")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--reuse", help="earlier modes file: hours in it whose measured spectrum is unchanged (same "
                    "Ntot_meas) keep their fit, only the others are fitted")
    ap.add_argument("--plot", type=int, default=0, help="plot this many fits to results/pnsd_fits/<site>_fits.png")
    a = ap.parse_args()

    src = a.inputs or f"inputs/{a.site}_parcel_inputs.nc"
    ds = xr.open_dataset(src)
    d_all = ds["diameter"].values.astype(float)
    spec = ds["dNdlogDp"].values.astype(float)
    hours = ds["hour"].values
    idx = np.arange(len(hours))
    if a.sample and a.sample < len(idx):
        idx = np.sort(np.random.default_rng(a.seed).choice(idx, a.sample, replace=False))

    # earlier fits of the same hour and spectrum (--reuse): hour -> row of the old file
    old, oldrow = None, {}
    if a.reuse and os.path.exists(a.reuse):
        old = xr.open_dataset(a.reuse).load()
        oh = pd.DatetimeIndex(old["hour"].values)
        lookup = dict(zip(oh, range(len(oh))))
        for i in idx:
            j = lookup.get(pd.Timestamp(hours[i]))
            if j is None or not np.isfinite(old["fit_seconds"].values[j]):
                continue
            m = np.isfinite(spec[i])
            d, y = d_all[m], np.clip(spec[i][m], 0, None)
            if m.sum() and np.isclose(np.sum(y * log_widths(d)), old["Ntot_meas"].values[j], rtol=1e-6):
                oldrow[i] = j
        print(f"{a.site}: {len(oldrow)} of {len(idx)} hours keep their fit from {a.reuse}", flush=True)
    elif a.reuse:
        print(f"{a.site}: --reuse {a.reuse} not found; fitting every hour", flush=True)

    # bins inside the measured range of each hour (finite); negative values set to 0
    jobs, keep = [], []
    for i in idx:
        y = spec[i]
        m = np.isfinite(y)
        if m.sum() < a.min_bins or np.nansum(y) <= 0 or i in oldrow:
            continue
        jobs.append((d_all[m], np.clip(y[m], 0, None), a.tol1, a.tol2, a.tol3, not a.no_fine))
        keep.append(i)
    print(f"{a.site}: fitting {len(jobs)} of {len(idx)} hours ({len(hours)} in file), jobs={a.jobs}", flush=True)
    t0 = time.time()
    if a.jobs > 1:
        with Pool(a.jobs) as p:
            res = p.map(fit_one, jobs, chunksize=4)
    else:
        res = [fit_one(j) for j in jobs]
    print(f"  done in {time.time() - t0:.0f} s", flush=True)

    n = len(idx)
    pos = {h: k for k, h in enumerate(idx)}
    D = np.full((n, NMODE), np.nan); S = D.copy(); N = D.copy(); sec = np.full(n, np.nan)
    meas = {t: np.full(n, np.nan) for t in ("Ntot",) + tuple(f"N{x}" for x in THRESH_NM)}
    fit = {t: np.full(n, np.nan) for t in meas}
    how = np.full(n, "", dtype=object)
    for i, (prm, s, hw) in zip(keep, res):
        k = pos[i]
        D[k], S[k], N[k] = prm
        sec[k] = s
        how[k] = hw
        m = np.isfinite(spec[i])
        d, y = d_all[m], np.clip(spec[i][m], 0, None)
        w = log_widths(d)
        f = model(d, D[k], S[k], N[k])
        for t in meas:
            sel = d >= (float(t[1:]) if t != "Ntot" else 0)
            meas[t][k] = np.sum(y[sel] * w[sel])
            fit[t][k] = np.sum(f[sel] * w[sel]) if np.isfinite(N[k]).any() else np.nan

    for i, j in oldrow.items():                       # --reuse: copy the earlier fit and its summary numbers
        k = pos[i]
        D[k], S[k], N[k] = (old[v].values[j] for v in ("mode_D", "mode_sigma", "mode_N"))
        sec[k], how[k] = old["fit_seconds"].values[j], str(old["first_guess"].values[j])
        for t in meas:
            meas[t][k], fit[t][k] = old[f"{t}_meas"].values[j], old[f"{t}_fit"].values[j]

    n_modes = np.isfinite(N).sum(axis=1).astype(float)
    n_modes[~np.isfinite(sec)] = np.nan
    out = xr.Dataset(
        {"mode_D": (("hour", "mode"), D, {"units": "nm", "long_name": "geometric mean diameter"}),
         "mode_sigma": (("hour", "mode"), S, {"units": "1", "long_name": "geometric standard deviation"}),
         "mode_N": (("hour", "mode"), N, {"units": "cm-3", "long_name": "mode number concentration"}),
         "n_modes": (("hour",), n_modes),
         "fit_seconds": (("hour",), sec, {"units": "s"}),
         "first_guess": (("hour",), how.astype(str), {"long_name": "DO_FIT result the chosen fit started from"})},
        coords={"hour": hours[idx], "mode": np.arange(1, NMODE + 1)},
        attrs={"site": a.site, "source": src, "method": "Hussein et al. 2005 DO_FIT (dofit_hussein.py) as first guesses, refined by bounded least squares (N>=0); mode number by Hussein TOL_1N/TOL_2N on the refined SSE",
               "TOL_1N": a.tol1, "TOL_2N": a.tol2, "TOL_3N": a.tol3, "finescanning": int(not a.no_fine),
               "N_fit_note": "N*_fit and N*_meas are both summed over the hour's measured bins"})
    for t in meas:
        out[f"{t}_meas"] = ("hour", meas[t], {"units": "cm-3"})
        out[f"{t}_fit"] = ("hour", fit[t], {"units": "cm-3"})

    dest = a.out or (f"results/pnsd_fits/{a.site}_pnsd_modes_sample.nc" if a.sample else f"inputs/{a.site}_pnsd_modes.nc")
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    out.to_netcdf(dest)
    print(f"  wrote {dest}")

    # summary
    ok = np.isfinite(sec)
    print(f"  fit time per hour: median {np.nanmedian(sec):.2f} s, 95th pct {np.nanpercentile(sec, 95):.2f} s")
    print("  first guess used: " + ", ".join(f"{g}: {(how == g).sum()}" for g in sorted(set(how[np.isfinite(sec)]))))
    print("  modes kept: " + ", ".join(f"{m}: {(n_modes == m).sum()}" for m in range(NMODE + 1)))
    for t in meas:
        r = fit[t] / meas[t]
        r = r[ok & (meas[t] > 1)]
        if r.size:
            q = np.nanpercentile(r, [5, 25, 50, 75, 95])
            within = np.mean(np.abs(r - 1) <= 0.1)
            print(f"  {t:5s} fit/meas  p5 {q[0]:.2f}  p25 {q[1]:.2f}  median {q[2]:.3f}  p75 {q[3]:.2f}  p95 {q[4]:.2f}"
                  f"   within 10%: {within:.0%}  (n={r.size})")

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cand = [k for k in range(n) if np.isfinite(sec[k])]
        pick = np.random.default_rng(a.seed + 1).choice(cand, min(a.plot, len(cand)), replace=False)
        nc = 4; nr = int(np.ceil(len(pick) / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.6 * nr), squeeze=False, sharex=True)
        dd = np.logspace(np.log10(d_all.min()), np.log10(d_all.max()), 300)
        for ax, k in zip(axs.flat, pick):
            i = idx[k]
            ax.plot(d_all, spec[i], ".", color="0.3", ms=3, label="measured")
            for Dm, sm, Nm in zip(D[k], S[k], N[k]):
                if np.isfinite(Nm):
                    ax.plot(dd, model(dd, [Dm], [sm], [Nm]), lw=0.8, ls="--")
            ax.plot(dd, model(dd, D[k], S[k], N[k]), "k", lw=1.2, label="fit")
            ax.set_xscale("log")
            ax.set_title(f"{str(hours[i])[:13]}  N100 fit/meas {fit['N100'][k] / meas['N100'][k]:.2f}", fontsize=8)
            ax.tick_params(labelsize=7)
        for ax in axs.flat[len(pick):]:
            ax.axis("off")
        for ax in axs[-1]:
            ax.set_xlabel("D (nm)", fontsize=8)
        for ax in axs[:, 0]:
            ax.set_ylabel("dN/dlogD (cm$^{-3}$)", fontsize=8)
        fig.suptitle(f"{a.site}: Hussein DO_FIT, dashed = individual modes", fontsize=9)
        fig.tight_layout()
        png = f"results/pnsd_fits/{a.site}_fits.png"
        os.makedirs(os.path.dirname(png), exist_ok=True)
        fig.savefig(png, dpi=130)
        print(f"  wrote {png}")


if __name__ == "__main__":
    main()
