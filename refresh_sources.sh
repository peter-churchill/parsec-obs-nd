#!/bin/bash
# Bring the parcel runs in line with the reviewed builds (sites.py, 2026-12-10; sources_sync.py lists them).
# Each step is run by hand from the repo root, in order; check its output before the next one.
#
#   bash refresh_sources.sh prep        # login node: set the old inputs and runs of the changed sites aside
#   sbatch -t 02:00:00 -c 4 --mem=16G -A naiss2026-1-3-cpu -p cpu -o logs/refresh_build_%j.out \
#          --wrap "bash refresh_sources.sh build"      # new parcel inputs (hours from the reviewed builds)
#   bash refresh_sources.sh download    # login node (network): CAMS, ERA5, Cloudnet updrafts for the new sites
#   bash refresh_sources.sh obscomp     # login node (network): measured composition (ACSM, BC, filters) for the
#                                       # cloud days of every site; existing files are skipped
#   sbatch ... --wrap "bash refresh_sources.sh derived"  # thermo, composition, updrafts
#   bash refresh_sources.sh fit         # submits the fit array (fits of unchanged hours are copied)
#   bash refresh_sources.sh parsec      # writes chunk_reuse.csv per site and submits PARSEC for the rest
#
# Unchanged sites (sources_sync.py status "same") are not touched.
set -eo pipefail
: "${OBS_REPO:?export OBS_REPO=/nobackup/proj/disk/bolinc/personal/petchu/code/obs-ccn-nd-susceptibility}"

# built file changed (Cloudnet corrected Nd, ENA stitched, Norunda nofault, ACME-V PCASP)
CHANGED="ena hyytiala mace-head cabauw granada palaiseau ny-alesund norunda melpitz bucharest maido
         bankhead ena_cloudnet sgp_cloudnet acme-v_aircraft"
# new here (ACTIVATE winter/summer replace activate_aircraft and reuse its fits and runs)
NEW="leipzig juelich chilbolton vocals_aircraft activate_winter_aircraft activate_summer_aircraft"
ALL="$(echo $CHANGED $NEW)"
OLD_RUNS=runs_v1_old
OLD_IN=inputs_old

old_name() {   # where a site's earlier fits and runs are
    case $1 in activate_*_aircraft) echo activate_aircraft ;; *) echo "$1" ;; esac
}

case ${1:?step: prep | build | download | derived | fit | parsec} in
prep)
    mkdir -p "$OLD_RUNS" "$OLD_IN"
    for s in $CHANGED activate_aircraft; do
        [ -d "runs_v1/$s" ] && [ ! -e "$OLD_RUNS/$s" ] && mv "runs_v1/$s" "$OLD_RUNS/$s" && echo "runs_v1/$s -> $OLD_RUNS/"
        for f in inputs/${s}_parcel_inputs.nc inputs/${s}_pnsd_modes.nc; do
            [ -f "$f" ] && [ ! -e "$OLD_IN/$(basename "$f")" ] && mv "$f" "$OLD_IN/" && echo "$f -> $OLD_IN/"
        done
    done
    # the results_v1 outputs of activate_aircraft would be picked up again; compare_nd only reads runs_v1
    ;;
build)
    python -u build_parcel_inputs.py --root "$OBS_REPO" --sites $ALL
    ;;
download)
    python -u cams_download.py --sites $ALL
    python -u era5_download.py --sites leipzig juelich chilbolton
    python -u updraft_download.py --source cloudnet --sites leipzig juelich chilbolton
    python -u updraft_download.py --source cloudnet --product categorize --sites leipzig juelich chilbolton
    ;;
obscomp)
    # inventory for every site with an inputs file (the manifest must keep the unchanged sites), then download
    python -u composition_search.py
    python -u obs_composition_download.py
    ;;
derived)
    python -u build_thermo.py --sites $ALL
    python -u build_composition.py --sites $ALL
    python -u build_updrafts.py --sites $ALL
    ;;
fit)
    # one task per site; --reuse copies the fit of every hour whose spectrum is unchanged
    for s in $ALL; do
        [ -f "inputs/${s}_parcel_inputs.nc" ] || { echo "$s: no inputs, skipped"; continue; }
        SITES="$s" EXTRA="--reuse $OLD_IN/$(old_name "$s")_pnsd_modes.nc" \
            sbatch --array=0 -t 01:00:00 -J "fit_$s" fit_pnsd.sbatch
    done
    ;;
parsec)
    for s in $ALL; do
        [ -f "inputs/${s}_pnsd_modes.nc" ] || { echo "$s: no fits, skipped"; continue; }
        reuse="$OLD_RUNS/$(old_name "$s")"
        N=$(python parsec1_run.py --inputs "inputs/${s}_parcel_inputs.nc" --chunk-hours 50 \
                --reuse "$reuse" --reuse-only)
        if [ "$N" -gt 0 ]; then
            EXTRA="--reuse $reuse" sbatch --array=0-$((N-1)) -J "p1_$s" parsec1_array.sbatch "$s"
        else
            echo "$s: every hour reused, nothing to run"
        fi
    done
    ;;
*) echo "unknown step $1"; exit 1 ;;
esac
