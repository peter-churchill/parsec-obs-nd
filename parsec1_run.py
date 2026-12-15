#!/usr/bin/env python
"""Run PARSEC v1.0.0 for a chunk of cloud hours on a fixed updraft grid.

Successor of parsec_run.py (PARSEC-UFO fork, binned input). PARSEC v1.0.0 takes the aerosol only as
lognormal modes, so each hour's measured size distribution enters through its fit, inputs/<site>_pnsd_modes.nc
(fit_pnsd.py, up to 4 modes). Each hour is run at every updraft in --w-grid; weight_updrafts.py applies the
measured updraft PDFs afterwards, as before.

PARSEC setup per run (everything not listed keeps the release value of the template namelists):
    aerosol      nat = 1 (internal mixture), Aer1 modes from the fit, 7 mass fractions
                 (H2SO4, NH4HSO4, (NH4)2SO4, OC, BC, dust, NaCl; our svoc fraction is added to OC)
    chemistry    initchem = 0 (organic = cis-pinonic acid), osmotic_set = 0, organic_uptake = 1
    start        initial_relhum = --rh0, with initial_temperature / initial_pressure from PARSEC's start_state
                 so that the parcel saturates at the measured cloud base (T0, P0 of the inputs file); the mode
                 number concentrations (given at cloud base) are multiplied by start_state's aerosol factor f
    ascent       adiabatic, constant updraft; ends --cloud-depth m above cloud base (stop_limit = 2)
    config       --config gt: PARSEC-GT (na = 120, variable_timestep = T, the fast configuration);
                 --config ref: PARSEC-REF (na = 400, fixed sub-step, the reference)

Outputs per run (runs_v1/<site>/chunk_*.csv), from snap_ssmax.nc (peak) and snap_time-end.nc (end):
    Smax_pct, smax_is_peak, stop_reason
    AF_ac1..AF_ac7          activated fraction at the end (frac_act, criteria AC1-AC7)
    Ndp_ac1..Ndp_ac7, Ndp_ac8   activated number at the peak [cm-3 of parcel air] (AC8 = rdc_modes_total)
    Nde_ac1..Nde_ac7        activated number at the end [cm-3 of parcel air]
    r_act_min_nm            smallest activated dry radius, AC1 at the end (as parsec_run.py's)
    N_input_cm3             fitted number at cloud base (sum of the modes), N_meas_cm3 the measured one
    AF_c1..AF_c4, Nd_c1..Nd_c4  the old criteria for weight_updrafts.py / compare_nd.py:
                            c1 = AC4 (r >= r_thr), c2 = AC5 (s_c(0) < S), c3 = AC1 (r > r_c), c4 = AC3;
                            Nd_c* = AF_c* x N_input_cm3, i.e. per cm3 of air at cloud base, as before.

Examples
--------
python parsec1_run.py --inputs inputs/ena_parcel_inputs.nc --chunk-hours 25 --print-ntasks
python parsec1_run.py --inputs inputs/ena_parcel_inputs.nc --parsec ~/PARSEC --chunk-hours 25 --task 0
"""
import netCDF4  # noqa: F401  first, before numpy/stdlib extensions (see parsec_run.py)
import argparse
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import xarray as xr

W_GRID = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]   # m s-1
FILL = -999.0                                                    # PARSEC fill value is -999.999
SPECIES_IN = ["h2so4", "nh4hso4", "nh42so4", "oc", "bc", "dust", "seasalt", "svoc"]
OLD_CRIT = {1: 4, 2: 5, 3: 1, 4: 3}                              # parsec_run.py criterion -> v1.0.0 AC number

SWITCHES = dict(initflag=1, initaer=1, initchem=0, osmotic_set=0, organic_uptake=1,
                iupadiabat="T", iupconst="T", vcycles=0, kprecip=0, irainfall="F",
                iendssmax="F", iendssmaxdescent="F", stop_limit=2, istopheight="F", l_gcm_mode="F",
                ihoutputs="F", interp="F", output_logs="F", screen_output=0,
                raw_spectra_output="F", raw_timeseries_output="F")
CONFIGS = {"gt": dict(na=120, variable_timestep="T"), "ref": dict(na=400, variable_timestep="F")}


# ----------------------------------------------------------------------------- namelists
def _set(text, key, value):
    """Replace the value of `key = <value>,` (a single value) at the start of a namelist line."""
    pat = re.compile(rf"^(\s*{re.escape(key)}\s*=\s*)[^,!\n]*", re.M)
    if not pat.search(text):
        raise KeyError(f"namelist key '{key}' not found in template")
    return pat.sub(lambda m: m.group(1) + str(value), text, count=1)


def _set_aerosol(text, modes, massfrac):
    """Replace every Aer*_ line (active or commented) of &commonsdata by aerosol type 1 with these modes."""
    a = text.index("&commonsdata")
    b = text.index("&END", a)
    block = re.sub(r"^\s*!?\s*Aer\d_\w+\s*=.*\n", "", text[a:b], flags=re.M)
    lines = [f"Aer1_Nlognorm_modes = {len(modes)},"]
    lines += [f"Aer1_mode{j + 1} = {n:.6e}, {r:.6e}, {s:.5f}," for j, (n, r, s) in enumerate(modes)]
    # full double precision: PARSEC stops if the fractions do not add up to 1 within 1e-12
    lines += ["Aer1_massfracs = " + ", ".join(f"{x:.17g}" for x in massfrac) + ","]
    return text[:a] + block + "\n".join(lines) + "\n" + text[b:]


def massfrac7(mf8):
    """Our 8 species -> PARSEC's 7 (svoc added to OC), renormalised. None if unusable."""
    mf = np.asarray(mf8, float)
    if mf.shape[-1] != 8 or not np.all(np.isfinite(mf)) or mf.sum() <= 0:
        return None
    m7 = mf[:7].copy()
    m7[3] += mf[7]
    m7 = np.clip(m7, 0, None)
    m7 /= m7.sum()
    m7[-1] = max(0.0, 1.0 - m7[:-1].sum())  # sum 1 to double precision (PARSEC's tolerance is 1e-12)
    return m7


def start_state(exe, T_cb, p_cb, rh0, es_formula=1, gas_constants_set=1):
    """PARSEC's start_state: (T_start K, p_start Pa, depth below cloud base m, aerosol factor f)."""
    env = dict(os.environ)
    if os.environ.get("PARSEC_LD_LIBRARY_PATH"):            # compiler runtime of the module build (see sbatch)
        env["LD_LIBRARY_PATH"] = os.environ["PARSEC_LD_LIBRARY_PATH"]
    p = subprocess.run([exe, f"{T_cb:.4f}", f"{p_cb:.2f}", f"{rh0:g}", str(es_formula), str(gas_constants_set)],
                       capture_output=True, text=True, timeout=30, env=env)
    v = [float(x) for x in p.stdout.split()]
    if p.returncode != 0 or len(v) != 4:
        raise RuntimeError(f"start_state failed: {p.stdout} {p.stderr}")
    return tuple(v)


def write_inputs(wd, tmpl, modes, massfrac, T_start, p_start, w, rh0, depth_below, cloud_depth, cfg, tfactor=1.0):
    inp = os.path.join(wd, "inputs")
    if not os.path.isdir(inp):
        shutil.copytree(tmpl, inp)          # once per scratch dir: defaults/, .dat files
    sw = open(os.path.join(tmpl, "namelist_switches.in")).read()
    for k, v in SWITCHES.items():
        sw = _set(sw, k, v)
    open(os.path.join(inp, "namelist_switches.in"), "w").write(sw)

    dev = open(os.path.join(tmpl, "namelist_developer.in")).read()
    dev = _set(dev, "variable_timestep", CONFIGS[cfg]["variable_timestep"])
    open(os.path.join(inp, "namelist_developer.in"), "w").write(dev)

    tlim = ((depth_below + cloud_depth + 20.0) / w * 1.5 + 120.0) * tfactor
    uv = open(os.path.join(tmpl, "namelist_UserVars.in")).read()
    for k, v in dict(time_limit=f"{tlim:.0f}", na=CONFIGS[cfg]["na"], nat=1,
                     initial_temperature=f"{T_start:.5f}", initial_pressure=f"{p_start:.3f}",
                     updraft=f"{w:g}", initial_relhum=f"{rh0:g}", entrainment_param=0,
                     cloud_depth=f"{cloud_depth:g}", initial_height=0.0, snap_all_peaks="F").items():
        uv = _set(uv, k, v)
    uv = _set_aerosol(uv, modes, massfrac)
    open(os.path.join(inp, "namelist_UserVars.in"), "w").write(uv)
    return tlim


# ----------------------------------------------------------------------------- outputs
def _val(ds, name, *idx):
    if name not in ds.variables:
        return np.nan
    v = np.ma.filled(np.ma.asarray(ds.variables[name][:]).astype(float), np.nan)
    v = v[idx] if idx else np.ravel(v)[0]
    v = float(v)
    return np.nan if (not np.isfinite(v) or v <= FILL) else v


def read_outputs(outdir):
    """Numbers from snap_ssmax.nc and snap_time-end.nc."""
    r = {}
    pe = os.path.join(outdir, "snap_time-end.nc")
    pp = os.path.join(outdir, "snap_ssmax.nc")
    if not os.path.exists(pe):
        return r
    with netCDF4.Dataset(pe) as e:
        r["stop_reason"] = str(getattr(e, "stop_reason", ""))
        r["smax_is_peak"] = int(getattr(e, "smax_is_peak", -9))
        r["Smax_end_pct"] = _val(e, "smax")
        for k in range(1, 8):
            r[f"AF_ac{k}"] = _val(e, "frac_act", k - 1, 4)
            r[f"Nde_ac{k}"] = _val(e, "fa_act", k - 1, 4)
        ra = _val(e, "ra_act", 0, 0)
        r["r_act_min_nm"] = ra * 1e9 if np.isfinite(ra) else np.nan
        ra5 = _val(e, "ra_act", 4, 0)
        r["r_act_ac5_nm"] = ra5 * 1e9 if np.isfinite(ra5) else np.nan
    if os.path.exists(pp):
        with netCDF4.Dataset(pp) as p:
            r["Smax_pct"] = _val(p, "smax")
            for k in range(1, 8):
                r[f"Ndp_ac{k}"] = _val(p, "fa_act", k - 1, 4)
            r["Ndp_ac8"] = _val(p, "rdc_modes_total")
    if r.get("smax_is_peak") != 1:          # no peak: highest S reached, flagged by smax_is_peak
        r["Smax_pct"] = r.get("Smax_end_pct", np.nan)
    return r


# ----------------------------------------------------------------------------- driver
def run_one(exe, wd, timeout):
    shutil.rmtree(os.path.join(wd, "outputs"), ignore_errors=True)
    os.makedirs(os.path.join(wd, "outputs"))
    os.makedirs(os.path.join(wd, "logs"), exist_ok=True)
    env = dict(os.environ)
    if os.environ.get("PARSEC_LD_LIBRARY_PATH"):            # module libraries for the binary only (see sbatch)
        env["LD_LIBRARY_PATH"] = os.environ["PARSEC_LD_LIBRARY_PATH"]
    t0 = time.time()
    try:
        p = subprocess.run([exe], cwd=wd, capture_output=True, text=True, timeout=timeout, env=env)
        rc, err = p.returncode, ((p.stderr or "") + (p.stdout or ""))[-300:]
    except subprocess.TimeoutExpired:
        rc, err = -9, "timeout"
    return rc, err, time.time() - t0


def reusable(a, ds, md, site, sel, mrow, tol_T=0.01, tol_P=1.0):
    """Split this inputs file's hours into those with complete, unchanged runs in a.reuse and the rest.
    Returns the remaining (sel, mrow) and the reused runs with hour_index renumbered to this inputs file."""
    import glob
    fs = sorted(glob.glob(os.path.join(a.reuse, "chunk_*.csv")))   # chunk_0..., chunk_rerun_..., chunk_reuse
    if not fs:
        print(f"{site}: --reuse: no chunk files in {a.reuse}; running every hour", file=sys.stderr)
        return sel, mrow, pd.DataFrame()
    old = pd.concat([pd.read_csv(f, parse_dates=["hour"]) for f in fs], ignore_index=True)
    old = old.drop_duplicates(["hour", "w"], keep="last")          # a rerun replaces the first attempt
    old = old[old["w"].isin(a.w_grid)]
    groups = dict(tuple(old.groupby("hour")))
    keep_sel, keep_row, parts = [], [], []
    for ih, im in zip(sel, mrow):
        hour = pd.Timestamp(ds["hour"].values[ih])
        g = groups.get(hour)
        N = md["mode_N"].values[im]
        n_in = float(np.nansum(np.where(N > 0, N, np.nan)))
        same = (g is not None and len(g) == len(a.w_grid)
                and np.allclose(g["T0"], float(ds["T0"].values[ih]), atol=tol_T, rtol=0)
                and np.allclose(g["P0"], float(ds["P0"].values[ih]), atol=tol_P, rtol=0)
                and (g["comp_source"].astype(str) == str(ds["comp_source"].values[ih])).all()
                and (g["thermo_source"].astype(str) == str(ds["thermo_source"].values[ih])).all()
                and np.allclose(g["N_input_cm3"], n_in, rtol=1e-6, atol=1e-9)
                and (g["config"].astype(str) == a.config).all() and (g["start"].astype(str) == a.start).all())
        if same:
            parts.append(g.assign(hour_index=ih))
        else:
            keep_sel.append(ih); keep_row.append(im)
    reused = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    print(f"{site}: {len(parts)} of {len(sel)} hours reused from {a.reuse}, {len(keep_sel)} to run", file=sys.stderr)
    return np.asarray(keep_sel, int), np.asarray(keep_row, int), reused


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", required=True, help="inputs/<site>_parcel_inputs.nc")
    ap.add_argument("--modes", help="mode fits (default inputs/<site>_pnsd_modes.nc next to --inputs)")
    ap.add_argument("--parsec", help="PARSEC v1.0.0 directory (contains parsec, start_state, inputs/)")
    ap.add_argument("--exe", help="PARSEC binary (default <parsec>/parsec)")
    ap.add_argument("--start-state", help="start_state binary (default <parsec>/start_state; `make start_state`)")
    ap.add_argument("--templates", help="template inputs dir (default <parsec>/inputs)")
    ap.add_argument("--config", choices=list(CONFIGS), default="gt", help="PARSEC-GT (default) or PARSEC-REF")
    ap.add_argument("--outdir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs_v1"))
    ap.add_argument("--chunk-hours", type=int, default=25)
    ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--print-ntasks", action="store_true", help="print the number of chunks and exit")
    ap.add_argument("--max-hours", type=int, help="testing: only the first N hours of the chunk")
    ap.add_argument("--w-grid", type=float, nargs="+", default=W_GRID)
    ap.add_argument("--rh0", type=float, default=98.0, help="start relative humidity (%%); cloud base stays at T0, P0")
    ap.add_argument("--start", choices=["state", "cloudbase"], default="state",
                    help="state (default): start_state below cloud base, so the parcel saturates at T0, P0 and the "
                         "numbers are scaled by its aerosol factor; cloudbase: start AT T0, P0 with --rh0 and unscaled "
                         "numbers, as parsec_run.py did (cloud base then ~40 m higher; for the old-vs-new attribution)")
    ap.add_argument("--cloud-depth", type=float, default=150.0, help="m above cloud base where the run ends")
    ap.add_argument("--subsample", type=int, default=1, help="every n-th hour (test runs)")
    ap.add_argument("--keep-workdir", action="store_true", help="debug: keep the scratch dir")
    ap.add_argument("--rerun", action="store_true",
                    help="rerun only the runs of <outdir>/<site>/chunk_*.csv that failed or had no supersaturation "
                         "peak: those stopped by the depth limit with --rerun-depth, the others (cloud base not "
                         "reached, time limit) with --rerun-time-factor x the time limit. Writes chunk_rerun_*.csv, "
                         "which sorts after the chunks, so readers that keep the last row per (hour, w) use it.")
    ap.add_argument("--reuse", metavar="DIR",
                    help="earlier runs of this site (a folder of chunk_*.csv, e.g. runs_v1_old/<site>): hours whose "
                         "inputs are unchanged (same hour, T0, P0, composition source, fitted N, all updrafts run) "
                         "are taken from there and left out of the chunks, so only new or changed hours are run")
    ap.add_argument("--reuse-only", action="store_true",
                    help="with --reuse: write <outdir>/<site>/chunk_reuse.csv (the reused runs, renumbered to this "
                         "inputs file), print the number of chunks left to run, and exit. Run once before the array")
    ap.add_argument("--rerun-depth", type=float, default=1000.0, help="m; cloud depth for runs stopped by the depth limit")
    ap.add_argument("--rerun-time-factor", type=float, default=10.0, help="time-limit factor for the other reruns")
    a = ap.parse_args()

    ds = xr.open_dataset(a.inputs)
    site = ds.attrs["site"]
    mp = a.modes or os.path.join(os.path.dirname(os.path.abspath(a.inputs)), f"{site}_pnsd_modes.nc")
    if not os.path.exists(mp):
        sys.exit(f"{mp} missing: run fit_pnsd.py --site {site} first")
    md = xr.open_dataset(mp).load()
    hours_in = pd.DatetimeIndex(ds["hour"].values)
    pos = pd.Series(np.arange(len(hours_in)), index=hours_in)
    mh = pd.DatetimeIndex(md["hour"].values)
    keep = mh.isin(hours_in)
    sel = pos[mh[keep]].to_numpy()                     # parcel-input index of each fitted hour
    mrow = np.flatnonzero(keep)                        # row in the modes file
    sel, mrow = sel[::max(1, a.subsample)], mrow[::max(1, a.subsample)]
    if a.reuse:
        sel, mrow, reused = reusable(a, ds, md, site, sel, mrow)
        if a.reuse_only:
            outdir = os.path.join(a.outdir, site)
            os.makedirs(outdir, exist_ok=True)
            if len(reused):                            # an empty file would stop every reader of chunk_*.csv
                reused.to_csv(os.path.join(outdir, "chunk_reuse.csv"), index=False)
            print(f"{site}: wrote {os.path.join(outdir, 'chunk_reuse.csv')} "
                  f"({reused['hour_index'].nunique() if len(reused) else 0} hours); "
                  f"{len(sel)} hours left to run", file=sys.stderr)
            print(math.ceil(len(sel) / a.chunk_hours))
            return
    todo = None
    if a.rerun:                                        # (hour_index -> {w: "depth" | "time"}) from the existing chunks
        import glob
        fs = sorted(glob.glob(os.path.join(a.outdir, site, "chunk_[0-9]*.csv")))
        if not fs:
            sys.exit(f"--rerun: no chunk files in {os.path.join(a.outdir, site)}")
        old = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
        bad = old[(old["status"] != "ok") | (old["smax_is_peak"] != 1)]
        bad = bad[~bad["status"].isin(["no_fit", "no_composition", "placeholder_thermo", "placeholder_composition"])]
        todo = {}
        for _, r in bad.iterrows():
            how = "depth" if str(r.get("stop_reason", "")).startswith("depth limit") else "time"
            todo.setdefault(int(r["hour_index"]), {})[float(r["w"])] = how
        k = np.isin(sel, list(todo))
        sel, mrow = sel[k], mrow[k]
        print(f"{site}: rerun of {len(bad)} runs in {len(todo)} hours "
              f"({sum(v == 'depth' for d in todo.values() for v in d.values())} deeper cloud, rest longer time limit)")
    nh = len(sel)
    ntask = math.ceil(nh / a.chunk_hours)
    if a.print_ntasks:
        print(ntask)
        return
    if a.task >= ntask:
        print(f"task {a.task} >= {ntask} chunks; nothing to do")
        return
    if not a.parsec and not (a.exe and a.templates and a.start_state):
        sys.exit("give --parsec, or all of --exe, --templates and --start-state")
    exe = os.path.abspath(a.exe or os.path.join(a.parsec, "parsec"))
    sse = os.path.abspath(a.start_state or os.path.join(a.parsec, "start_state"))
    tmpl = os.path.abspath(a.templates or os.path.join(a.parsec, "inputs"))
    for f in (exe, sse):
        if not os.access(f, os.X_OK):
            sys.exit(f"{f} not found or not executable (make; make start_state)")

    h0, h1 = a.task * a.chunk_hours, min(nh, (a.task + 1) * a.chunk_hours)
    if a.max_hours:
        h1 = min(h1, h0 + a.max_hours)
    outdir = os.path.join(a.outdir, site)
    os.makedirs(outdir, exist_ok=True)
    out_csv = os.path.join(outdir, f"chunk_{'rerun_' if a.rerun else ''}{a.task:05d}.csv")
    wd = tempfile.mkdtemp(prefix=f"parsec1_{site}_{a.task}_", dir=os.environ.get("TMPDIR", "/tmp"))
    print(f"{site}: hours {h0}-{h1 - 1} of {nh}, {len(a.w_grid)} updrafts each, config {a.config}, scratch {wd}",
          flush=True)

    rows = []
    try:
        for ih, im in zip(sel[h0:h1], mrow[h0:h1]):
            hour = pd.Timestamp(ds["hour"].values[ih])
            D = md["mode_D"].values[im]; S = md["mode_sigma"].values[im]; N = md["mode_N"].values[im]
            ok = np.isfinite(D) & np.isfinite(S) & np.isfinite(N) & (N > 0)
            T0, P0 = float(ds["T0"].values[ih]), float(ds["P0"].values[ih])
            base = dict(site=site, hour_index=ih, hour=hour, config=a.config, start=a.start,
                        N_input_cm3=float(N[ok].sum()),
                        N_meas_cm3=float(md["Ntot_meas"].values[im]) if "Ntot_meas" in md else np.nan,
                        N100_meas_cm3=float(md["N100_meas"].values[im]) if "N100_meas" in md else np.nan,
                        n_modes=int(ok.sum()), T0=T0, P0=P0,
                        comp_source=str(ds["comp_source"].values[ih]),
                        thermo_source=str(ds["thermo_source"].values[ih]))
            mf = massfrac7(ds["massfrac"].values[ih])
            tsrc, csrc = str(ds["thermo_source"].values[ih]), str(ds["comp_source"].values[ih])
            why = ("no_fit" if not ok.any() else "no_composition" if mf is None
                   else "placeholder_thermo" if "placeholder" in tsrc            # no measured cloud-base T/p
                   else "placeholder_composition" if "placeholder" in csrc       # no measured or CAMS composition
                   else "")
            if not why:
                try:
                    T_s, p_s, dz, f = start_state(sse, T0, P0, a.rh0)
                    if a.start == "cloudbase":                 # as parsec_run.py: start at T0, P0 (dz only sets time_limit)
                        T_s, p_s, f = T0, P0, 1.0
                except Exception as ex:
                    why = f"start_state: {ex}"[:200]
            if why:
                rows += [dict(base, w=w, status=why) for w in (sorted(todo[ih]) if todo is not None else a.w_grid)]
                continue
            # cloud-base number concentrations -> start (denser air), radius in um
            modes = [(N[j] * 1e6 * f, D[j] / 2000.0, S[j]) for j in np.flatnonzero(ok)]
            wlist = sorted(todo[ih]) if todo is not None else a.w_grid
            for w in wlist:
                how = todo[ih][w] if todo is not None else ""
                depth = a.rerun_depth if how == "depth" else a.cloud_depth
                tfac = a.rerun_time_factor if how == "time" else 1.0
                tlim = write_inputs(wd, tmpl, modes, mf, T_s, p_s, w, a.rh0, dz, depth, a.config, tfactor=tfac)
                rc, err, wall = run_one(exe, wd, timeout=max(600, 20 * tlim))
                r = read_outputs(os.path.join(wd, "outputs"))
                status = "ok"
                if rc != 0 or not r:
                    status = f"failed rc={rc}"
                elif "NUMERICAL FAILURE" in r.get("stop_reason", ""):
                    status = "numerical_failure"
                rows.append(dict(base, w=w, status=status, T_start=T_s, p_start=p_s, depth_below_base_m=dz,
                                 aerosol_factor=f, wall_s=round(wall, 2), rerun=how, cloud_depth_m=depth,
                                 err=err.replace("\n", " ") if status != "ok" else "", **r))
            last = rows[-len(wlist):]
            af = [x.get("AF_ac1", np.nan) for x in last]
            print(f"  {hour:%Y-%m-%d %H:%M}  N={base['N_input_cm3']:7.1f} cm-3  {base['n_modes']} modes"
                  f"  AF(AC1) {np.nanmin(af):.2f}-{np.nanmax(af):.2f}"
                  f"  {sum(x.get('wall_s', 0) for x in last):5.1f} s  {sum(x['status'] != 'ok' for x in last)} bad",
                  flush=True)
            pd.DataFrame(rows).to_csv(out_csv, index=False)      # rewrite as we go: a killed job keeps its hours
    finally:
        if not a.keep_workdir:
            shutil.rmtree(wd, ignore_errors=True)
    df = pd.DataFrame(rows)
    if len(df):
        for old, ac in OLD_CRIT.items():
            if f"AF_ac{ac}" in df:
                df[f"AF_c{old}"] = df[f"AF_ac{ac}"]
                df[f"Nd_c{old}"] = df[f"AF_c{old}"] * df["N_input_cm3"]
        df.to_csv(out_csv, index=False)
    print(f"wrote {out_csv}: {len(df)} runs, {(df['status'] != 'ok').sum() if len(df) else 0} not ok")


if __name__ == "__main__":
    main()
