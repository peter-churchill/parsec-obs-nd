#!/bin/bash -l
# Lognormal mode fits of the hourly size distributions (fit_pnsd.py), one site per array task.
#
# Submit from the repo root, all sites with a parcel-inputs file:
#   N=$(ls inputs/*_parcel_inputs.nc | grep -vc '_parcel_inputs_')      # skips e.g. _cams copies
#   sbatch --array=0-$((N-1)) fit_pnsd.sbatch
# or named sites only:
#   SITES="pallas ena lasic" sbatch --array=0-2 fit_pnsd.sbatch
#
# Writes inputs/<site>_pnsd_modes.nc; the fit-quality summary is at the end of each log.
#
#SBATCH -A naiss2026-1-3-cpu
#SBATCH -p cpu
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem=8G
#SBATCH -t 01:00:00
#SBATCH -J fit_pnsd
#SBATCH -o logs/fit_pnsd_%A_%a.out

set -eo pipefail     # no -u: conda activate scripts reference unset variables
REPO=${REPO:-/nobackup/proj/disk/luftlab/personal/petchu/parsec-obs-nd}
CONDA_ENV=${CONDA_ENV:-analysis}
conda activate "$CONDA_ENV"
cd "$REPO"

if [ -n "${SITES:-}" ]; then
    read -r -a LIST <<< "$SITES"
else
    mapfile -t LIST < <(ls inputs/*_parcel_inputs.nc | grep -v '_parcel_inputs_' \
                        | sed -E 's#inputs/(.*)_parcel_inputs\.nc#\1#')
fi
SITE=${LIST[$SLURM_ARRAY_TASK_ID]:?no site for array index $SLURM_ARRAY_TASK_ID (${#LIST[@]} sites)}
echo "site $SITE (task $SLURM_ARRAY_TASK_ID of ${#LIST[@]}), $SLURM_CPUS_PER_TASK cores, $(date)"

# one thread per worker process; the parallelism is fit_pnsd.py's process pool
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u fit_pnsd.py --site "$SITE" --jobs "$SLURM_CPUS_PER_TASK" --plot 12 ${EXTRA:-}
echo "done $(date)"
