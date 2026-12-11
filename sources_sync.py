#!/usr/bin/env python
"""Which built file the observation repo's SOURCES (plot_s_at_ddelta.py, kept up to date by the site and aircraft
reviews) uses for each source, next to the built file sites.py uses here.

Resolves every SOURCES entry as the reviews do (results/**/*_quicklook.csv -> SKIP rules -> built .nc via
cloudnet_lcl.built_file) and prints one row per source: label, method, quality, the review's built file, the
parsec-obs-nd site that matches it by name, that site's built file, and whether they agree.

    export OBS_REPO=/path/to/obs-ccn-nd-susceptibility
    python sources_sync.py                 # table
    python sources_sync.py --csv sources_sync.csv
"""
import argparse
import glob
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sites import SITES  # noqa: E402

# SOURCES label -> parsec-obs-nd site name (labels not listed: no site here yet)
NAME = {"ENA": "ena", "SGP": "sgp", "LASIC (SMPS)": "lasic", "EPCAPE pier": "epcape_pier",
        "EPCAPE Mt Soledad": "epcape_soledad", "Puijo": "puijo", "Pallas": "pallas", "Zeppelin": "zeppelin",
        "Hyytiala": "hyytiala", "Kenttarova": "kenttarova", "Norunda": "norunda", "Mace Head": "mace-head",
        "Maido": "maido", "Ny-Alesund": "ny-alesund", "Oliktok": "oliktok", "Andoya (Cloudnet)": "andoya",
        "Bankhead": "bankhead", "LASIC (Cloudnet, SMPS)": "lasic_cloudnet", "Cabauw": "cabauw",
        "Granada": "granada", "Palaiseau": "palaiseau", "Schneefernerhaus": "schneefernerhaus",
        "Bucharest": "bucharest", "Melpitz": "melpitz", "ENA (Cloudnet, SMPS)": "ena_cloudnet",
        "SGP (Cloudnet)": "sgp_cloudnet", "ACE-ENA": "ace-ena_aircraft", "HI-SCALE": "hi-scale_aircraft",
        "CACTI": "cacti_aircraft", "GoAmazon": "goamazon_aircraft", "CAMP2Ex": "camp2ex_aircraft",
        "NAAMES": "naames_aircraft", "ORACLES": "oracles_aircraft", "ACAPEX": "acapex_aircraft",
        "ACME-V": "acme-v_aircraft", "CSET": "cset_aircraft", "SOCRATES": "socrates_aircraft",
        "ACTIVATE winter": "activate_winter_aircraft", "ACTIVATE summer": "activate_summer_aircraft",
        "VOCALS-REx": "vocals_aircraft", "Leipzig": "leipzig", "Juelich": "juelich", "Chilbolton": "chilbolton"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--obs-repo", default=os.environ.get("OBS_REPO"))
    ap.add_argument("--csv", help="also write the table here")
    a = ap.parse_args()
    if not a.obs_repo:
        sys.exit("set OBS_REPO or give --obs-repo")
    sys.path.insert(0, a.obs_repo)
    cwd = os.getcwd()
    os.chdir(a.obs_repo)                      # the review code globs results/ relative to the repo
    try:
        from plot_s_at_ddelta import SOURCES, skipped
        from cloudnet_lcl import built_file
        csvs = [c.replace("\\", "/") for c in sorted(glob.glob("results/**/*_quicklook.csv", recursive=True))]
        rows = []
        for pat, label, regime, method, quality in SOURCES:
            hits = [c for c in csvs if re.search(pat, c) and not skipped(c) and "_lwpqc" not in c]
            nc = next((built_file(c) for c in hits if built_file(c)), None)
            site = NAME.get(label)
            here = SITES.get(site, {}).get("built") if site else None
            rows.append(dict(label=label, method=method, quality=quality, review_built=nc or "-",
                             site=site or "-", parsec_built=here or "-",
                             status="same" if (nc and here and os.path.normpath(nc) == os.path.normpath(here))
                             else "NEW (no site here)" if not site or site not in SITES
                             else "no build found" if not nc else "DIFFERS"))
    finally:
        os.chdir(cwd)
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 70)
    print(t.to_string(index=False))
    print("\n" + t["status"].value_counts().to_string())
    in_review = {NAME.get(r["label"]) for r in rows}
    print("\nparsec-obs-nd sites with no SOURCES entry:", sorted(s for s in SITES if s not in in_review))
    if a.csv:
        t.to_csv(a.csv, index=False)
        print(f"-> {a.csv}")


if __name__ == "__main__":
    main()
