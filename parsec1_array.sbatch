#!/bin/bash -l
# PARSEC v1.0.0 runs for one site as a SLURM array (one chunk of cloud hours per task), parsec1_run.py.
# Needs inputs/<site>_pnsd_modes.nc (fit_pnsd.sbatch) and a PARSEC v1.0.0 build with start_state
# (make; make test; make start_state in $PARSEC_DIR).
#
# Submit from the repo root:
#   N=$(python parsec1_run.py --inputs inputs/<site>_parcel_inputs.nc --chunk-hours 50 --print-ntasks)
#   sbatch --array=0-$((N-1)) parsec1_array.sbatch <site>
#
# Test first with one task and check it with `seff <jobid>`:
#   sbatch --array=0 parsec1_array.sbatch ena
#
# Reference configuration instead of PARSEC-GT (about 10x slower; own output dir):
#   OUTDIR=runs_v1_ref EXTRA="--config ref" sbatch --array=... parsec1_array.sbatch ena
# Uniform-CAMS composition:
#   INPUTS_SUFFIX=_cams OUTDIR=runs_v1_cams sbatch --array=... parsec1_array.sbatch pallas
#   (the modes file is still inputs/<site>_pnsd_modes.nc: the size distribution is the same)
#
#SBATCH -A naiss2026-1-3-cpu
#SBATCH -p cpu
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=1G
#SBATCH -t 01:00:00
#SBATCH -J parsec1
#SBATCH -o logs/parsec1_%x_%A_%a.out

set -eo pipefail     # no -u: conda activate scripts reference unset variables
SITE=${1:?usage: sbatch --array=... parsec1_array.sbatch <site>}
CHUNK=${CHUNK:-50}

# --- edit these once (or export them before sbatch) ---
REPO=${REPO:-/nobackup/proj/disk/luftlab/personal/petchu/parsec-obs-nd}
PARSEC_DIR=${PARSEC_DIR:-/nobackup/proj/disk/luftlab/personal/petchu/PARSEC-v1.0.0}
CONDA_ENV=${CONDA_ENV:-analysis}

# Library path for the PARSEC binaries only (built against these modules); Python keeps its conda libraries.
module purge
ml buildtool-easybuild/5.2.1-hpca3ef7d197 GCC/14.3.0 OpenMPI/5.0.8 netCDF-Fortran/4.6.2
export PARSEC_LD_LIBRARY_PATH=$LD_LIBRARY_PATH
module purge

conda activate "$CONDA_ENV"

cd "$REPO"
SUF=${INPUTS_SUFFIX:-}
IND=${INPUTS_DIR:-inputs}          # inputs_noresm for the NorESM runs
python -u parsec1_run.py \
    --inputs "${IND}/${SITE}_parcel_inputs${SUF}.nc" \
    --modes "${IND}/${SITE}_pnsd_modes.nc" \
    --parsec "$PARSEC_DIR" \
    --chunk-hours "$CHUNK" \
    --task "$SLURM_ARRAY_TASK_ID" \
    --outdir "${OUTDIR:-runs_v1}" ${EXTRA:-}
