#!/bin/bash
# Old (PARSEC-UFO) vs new (PARSEC v1.0.0): which difference moves S_max and Nd?
# Same ~100 Pallas hours (every 47th) at all 10 updrafts; each run switches one thing.
#
#   runs                (exists)  old model, measured bins, start at cloud base, dt 1 / dtsub 0.1 s
#   runs_attr/old_modes           old model, fitted modes on the measured bins       -> aerosol input
#   runs_attr/old_fine            old model, dt 0.1 / dtsub 0.01 s                   -> old time step
#   runs_attr/old_modes_fine      both
#   runs_attr/v1_ref_cb           v1.0.0 REF, modes, start at cloud base as the old  -> model physics (vs old_modes_fine)
#   runs_attr/v1_gt_cb            v1.0.0 GT, same                                     -> GT vs REF (vs v1_ref_cb)
#   runs_v1             (exists)  v1.0.0 GT, start_state                              -> start (vs v1_gt_cb)
#
#   bash attribution_pallas.sh submit     # from the repo root on Arrhenius
#   bash attribution_pallas.sh compare    # when the jobs are done
set -eo pipefail
SITE=pallas
SUB=47
OLD=${OLD_PARSEC:-/nobackup/proj/disk/luftlab/personal/petchu/PARSEC-UFO-stockholm}
NEW=${NEW_PARSEC:-/nobackup/proj/disk/luftlab/apps/PARSEC-v1.0.0}
IN=inputs/${SITE}_parcel_inputs.nc
MODES=inputs/${SITE}_pnsd_modes.nc

ntask_old() { python parsec_run.py --inputs $IN --chunk-hours $1 --subsample $SUB --print-ntasks; }
ntask_new() { python parsec1_run.py --inputs $IN --chunk-hours $1 --subsample $SUB --print-ntasks; }

case "$1" in
submit)
    mkdir -p logs runs_attr
    # old model: 10-hour chunks at the old time step, 3-hour chunks at the fine one
    N=$(ntask_old 10); echo "old_modes: $N tasks"
    CHUNK=10 PARSEC_DIR=$OLD OUTDIR=runs_attr/old_modes EXTRA="--subsample $SUB --modes $MODES" \
        sbatch -t 00:40:00 -J attr_om --array=0-$((N-1)) parsec_array.sbatch $SITE
    N=$(ntask_old 3); echo "old_fine: $N tasks"
    CHUNK=3 PARSEC_DIR=$OLD OUTDIR=runs_attr/old_fine EXTRA="--subsample $SUB --dt 0.1 --dtsub 0.01" \
        sbatch -t 02:00:00 -J attr_of --array=0-$((N-1)) parsec_array.sbatch $SITE
    CHUNK=3 PARSEC_DIR=$OLD OUTDIR=runs_attr/old_modes_fine EXTRA="--subsample $SUB --dt 0.1 --dtsub 0.01 --modes $MODES" \
        sbatch -t 02:00:00 -J attr_omf --array=0-$((N-1)) parsec_array.sbatch $SITE
    # v1.0.0: REF in 5-hour chunks, GT in 25-hour chunks
    N=$(ntask_new 5); echo "v1_ref_cb: $N tasks"
    CHUNK=5 PARSEC_DIR=$NEW OUTDIR=runs_attr/v1_ref_cb EXTRA="--subsample $SUB --config ref --start cloudbase" \
        sbatch -t 01:30:00 -J attr_vr --array=0-$((N-1)) parsec1_array.sbatch $SITE
    N=$(ntask_new 25); echo "v1_gt_cb: $N tasks"
    CHUNK=25 PARSEC_DIR=$NEW OUTDIR=runs_attr/v1_gt_cb EXTRA="--subsample $SUB --start cloudbase" \
        sbatch -t 00:30:00 -J attr_vg --array=0-$((N-1)) parsec1_array.sbatch $SITE
    ;;
compare)
    # each line: test vs base -> the step it isolates
    cmp() { echo; echo "================ $3: $1 vs $2"; python compare_runs.py --test $1 --base $2 --sites $SITE \
              | sed -n '/common hours/,/flux/p'; }
    cmp runs_attr/old_modes      runs                     "aerosol input (modes vs bins), old model"
    cmp runs_attr/old_fine       runs                     "old time step (0.1/0.01 vs 1/0.1 s)"
    cmp runs_attr/v1_ref_cb      runs_attr/old_modes_fine "MODEL PHYSICS (v1 REF vs old, same input, start, fine steps)"
    cmp runs_attr/v1_gt_cb       runs_attr/v1_ref_cb      "v1 GT vs REF"
    cmp runs_v1                  runs_attr/v1_gt_cb       "start_state vs start at cloud base"
    cmp runs_v1                  runs                     "TOTAL: new vs old"
    ;;
*) echo "usage: bash attribution_pallas.sh submit|compare"; exit 1;;
esac
