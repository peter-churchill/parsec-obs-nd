"""Ground sites that get PARSEC parcel-model Nd.

Each entry points at the built hourly Nd file (the one the susceptibility
quicklooks read) and at the hourly size-distribution source on the common
10-1000 nm grid of pnsd_tools.GRID_NM. Paths are relative to the observation
repository (obs-ccn-nd-susceptibility, locally ARM_Data), passed to
build_parcel_inputs.py as --root or $OBS_REPO, so the same table works on the
laptop and on Arrhenius.

pnsd:  ("cache", <file in results/pnsd_cache>)    hourly dN/dlogDp already gridded
       ("ebas",  <glob of EBAS files>, <name>)     gridded with pnsd_tools.hourly_pnsd_ebas, cached as
                                                   results/pnsd_cache/<name>_ebas_pnsd_hourly.nc
       ("csv",   <Virtanen et al. PNSD csv>)      gridded on the fly with pnsd_tools.hourly_pnsd_csv
       ("built", <built file>)                     the built file's own dNdlogDp (aircraft), regridded to GRID_NM
kind:  "ndrop" (ARM NDROP retrieval), "cloudnet" (scaled-Frisch N), "insitu", "aircraft" (one row per
       near-base cloud pass from aircraft_build.py; the "hour" coordinate is the pass time)

Some sites were built only on Arrhenius (Norunda, Melpitz, Bucharest, Bankhead,
Oliktok, Maido, Andoya, the Cloudnet versions of ENA/LASIC), so their inputs must be
built there. build_parcel_inputs.py skips any site whose files are not present
and says so.
"""

SITES = {
    # --- ARM NDROP ground sites (SMPS) ---
    # ENA: the reviewed build is stitched (SMPS 2022-24, before that UHSAS x SMPS/UHSAS ratio, aerosol_overlap.py);
    # the parcel input is the SMPS spectrum, so only the SMPS hours of the stitched build get a parcel run
    "ena":            dict(kind="ndrop", regime="Marine", built="results/ena/ena_stitched_no2025.nc",
                           pnsd=("cache", "results/pnsd_cache/ena_smps_pnsd_hourly.nc")),
    "sgp":            dict(kind="ndrop", regime="Continental", built="results/sgp/sgp_2016_2025_smps.nc",
                           pnsd=("cache", "results/pnsd_cache/sgp_smps_pnsd_hourly.nc")),
    "epcape_pier":    dict(kind="ndrop", regime="Marine", built="results/epcape_pier/epc_2023_2024_smps.nc",
                           pnsd=("cache", "results/pnsd_cache/epc_smps_pnsd_hourly.nc")),
    "lasic":          dict(kind="ndrop", regime="Marine", built="results/lasic/lasic_2016_2017_smps.nc",
                           pnsd=("cache", "results/pnsd_cache/lasic_smps_pnsd_hourly.nc")),
    # --- ground in situ ---
    "puijo":          dict(kind="insitu", regime="Boreal", built="results/puijo_insitu/puijo_insitu.nc",
                           pnsd=("csv", "data/virtanen/Puijo_PNSD.csv")),
    "pallas":         dict(kind="insitu", regime="Boreal", built="results/pallas_insitu/pallas_insitu.nc",
                           pnsd=("csv", "data/virtanen/Pallas_PNSD.csv")),
    "zeppelin":       dict(kind="insitu", regime="Arctic", built="results/zeppelin_insitu/zeppelin_insitu.nc",
                           pnsd=("csv", "data/virtanen/Zeppelin_PNSD.csv")),
    "epcape_soledad": dict(kind="insitu", regime="Marine", built="results/epcape_soledad/epcape_soledad_hourly.nc",
                           pnsd=("cache", "results/pnsd_cache/epc_soledad_sems_pnsd_hourly.nc")),
    # --- Cloudnet sites: Nd corrected (cloudnet_nd_diagnostics.py: radiometer days, lowest liquid layer,
    #     N x (L_cov/LWP)^2), as the site reviews use ---
    "hyytiala":       dict(kind="cloudnet", regime="Boreal", built="results/cloudnet_nd_diag/hyytiala_nddiag_corrected_no2022.nc",
                           pnsd=("cache", "results/pnsd_cache/hyytiala_dmps_pnsd_hourly.nc")),
    # Mace Head: the reviewed hours (2009-12) are not in the SMPS cache; the review's aerosol is the EBAS record
    "mace-head":      dict(kind="cloudnet", regime="Marine", built="results/cloudnet_nd_diag/mace-head_nddiag_corrected.nc",
                           pnsd=("ebas", "data/ebas/mace-head/*.nc", "mace-head"), dmin_max=22.0),   # SMPS from 20-21 nm
    "cabauw":         dict(kind="cloudnet", regime="Continental", built="results/cloudnet_nd_diag/cabauw_nddiag_corrected.nc",
                           pnsd=("cache", "results/pnsd_cache/cabauw_mpss_pnsd_hourly.nc")),
    "granada":        dict(kind="cloudnet", regime="Continental", built="results/cloudnet_nd_diag/granada_nddiag_corrected.nc",
                           pnsd=("cache", "results/pnsd_cache/granada_smps_pnsd_hourly.nc")),
    "palaiseau":      dict(kind="cloudnet", regime="Continental", built="results/cloudnet_nd_diag/palaiseau_nddiag_corrected.nc",
                           pnsd=("cache", "results/pnsd_cache/palaiseau_smps_pnsd_hourly.nc")),
    "schneefernerhaus": dict(kind="cloudnet", regime="Continental",
                           built="results/schneefernerhaus/schneefernerhaus_cloudnet.nc",
                           pnsd=("cache", "results/pnsd_cache/schneefernerhaus_smps_pnsd_hourly.nc")),
    # Kenttarova Cloudnet was built with the Pallas total-air DMPS (FI0096G), Ny-Alesund with the Zeppelin DMPS
    "kenttarova":     dict(kind="cloudnet", regime="Boreal", built="results/kenttarova/kenttarova_cloudnet.nc",
                           pnsd=("cache", "results/pnsd_cache/pallas_dmps_pnsd_hourly.nc")),
    "ny-alesund":     dict(kind="cloudnet", regime="Arctic", built="results/cloudnet_nd_diag/ny-alesund_nddiag_corrected.nc",
                           pnsd=("cache", "results/pnsd_cache/zeppelin_dmps_pnsd_hourly.nc")),
    # --- built on Arrhenius (their built files and caches live in the Arrhenius copy of the obs repo) ---
    # Oliktok has only UHSAS (parked elsewhere); Maido and Andoya have no spectra cache yet and are skipped.
    "norunda":        dict(kind="cloudnet", regime="Boreal", built="results/norunda/norunda_cloudnet_nofault.nc",
                           pnsd=("cache", "results/pnsd_cache/norunda_dmps_pnsd_hourly.nc")),
    "melpitz":        dict(kind="cloudnet", regime="Continental", built="results/cloudnet_nd_diag/melpitz_nddiag_corrected.nc",
                           pnsd=("cache", "results/pnsd_cache/melpitz_smps_pnsd_hourly.nc")),
    "bucharest":      dict(kind="cloudnet", regime="Continental", built="results/cloudnet_nd_diag/bucharest_nddiag_corrected.nc",
                           pnsd=("cache", "results/pnsd_cache/bucharest_smps_pnsd_hourly.nc")),
    "maido":          dict(kind="cloudnet", regime="Marine", built="results/cloudnet_nd_diag/maido_nddiag_corrected.nc",
                           pnsd=("ebas", "data/ebas/maido/*.nc", "maido")),
    "andoya":         dict(kind="cloudnet", regime="Arctic", built="results/cloudnet_nd_diag/arm-andoya_nddiag_corrected.nc",
                           pnsd=("cache", "results/pnsd_cache/andoya_pnsd_hourly.nc")),
    "oliktok":        dict(kind="cloudnet", regime="Arctic", built="results/cloudnet_nd_diag/arm-oliktok_nddiag_corrected.nc",
                           pnsd=("cache", "results/pnsd_cache/oli_uhsas_pnsd_hourly.nc")),
    "bankhead":       dict(kind="cloudnet", regime="Continental", built="results/cloudnet_nd_diag/arm-bankhead_nddiag_corrected.nc",
                           pnsd=("cache", "results/pnsd_cache/bnf_smps_pnsd_hourly.nc")),
    "ena_cloudnet":   dict(kind="cloudnet", regime="Marine", built="results/cloudnet_nd_diag/arm-graciosa_nddiag_corrected.nc",
                           pnsd=("cache", "results/pnsd_cache/ena_smps_pnsd_hourly.nc")),
    "sgp_cloudnet":   dict(kind="cloudnet", regime="Continental", built="results/cloudnet_nd_diag/arm-sgp_nddiag_corrected.nc",
                           pnsd=("cache", "results/pnsd_cache/sgp_smps_pnsd_hourly.nc")),
    "lasic_cloudnet": dict(kind="cloudnet", regime="Marine", built="results/lasic/lasic_cloudnet_smps.nc",
                           pnsd=("cache", "results/pnsd_cache/lasic_smps_pnsd_hourly.nc")),
    # Cloudnet + EBAS (cloudnet_ebas_add.py; spectra gridded from data/ebas/<site>/ and cached on first use)
    "leipzig":        dict(kind="cloudnet", regime="Continental", built="results/cloudnet_nd_diag/leipzig_nddiag_corrected.nc",
                           pnsd=("ebas", "data/ebas/leipzig/DE0055B*.nc", "leipzig")),   # urban-background TDMPS
    "juelich":        dict(kind="cloudnet", regime="Continental", built="results/cloudnet_nd_diag/juelich_nddiag_corrected.nc",
                           pnsd=("ebas", "data/ebas/juelich/*.nc", "juelich")),          # BE0007R Vielsalm, 73 km
    "chilbolton":     dict(kind="cloudnet", regime="Continental", built="results/cloudnet_nd_diag/chilbolton_nddiag_corrected.nc",
                           pnsd=("ebas", "data/ebas/chilbolton/*.nc", "chilbolton")),    # GB0036R Harwell, 49 km
    # --- aircraft campaigns (aircraft_build.py with --met-dir: per-pass w, cloud-base T/p, AMS) ---
    "ace-ena_aircraft":  dict(kind="aircraft", regime="Marine", built="results/aircraft/ace-ena_aircraft.nc",
                              pnsd=("built", "results/aircraft/ace-ena_aircraft.nc")),
    "hi-scale_aircraft": dict(kind="aircraft", regime="Continental",
                              built="results/aircraft/hi-scale_aircraft_mergedaerosolsd.nc",
                              pnsd=("built", "results/aircraft/hi-scale_aircraft_mergedaerosolsd.nc")),
    # ACTIVATE: winter (cold-air outbreaks) and summer reviewed separately (S and D_Delta differ)
    "activate_winter_aircraft": dict(kind="aircraft", regime="Marine", built="results/aircraft/activate_winter.nc",
                              pnsd=("built", "results/aircraft/activate_winter.nc")),
    "activate_summer_aircraft": dict(kind="aircraft", regime="Marine", built="results/aircraft/activate_summer.nc",
                              pnsd=("built", "results/aircraft/activate_summer.nc")),
    # spectra starting at <= 20 nm (merged SD, FIMS, SMPS+LAS)
    "cacti_aircraft":    dict(kind="aircraft", regime="Continental",
                              built="results/aircraft/cacti_aircraft_mergedaerosolsd.nc",
                              pnsd=("built", "results/aircraft/cacti_aircraft_mergedaerosolsd.nc")),
    "goamazon_aircraft": dict(kind="aircraft", regime="Continental", built="results/aircraft/goamazon_aircraft_fims.nc",
                              pnsd=("built", "results/aircraft/goamazon_aircraft_fims.nc")),   # UHSAS reads ~6x low
    "camp2ex_aircraft":  dict(kind="aircraft", regime="Marine", built="results/aircraft/camp2ex_aircraft.nc",
                              pnsd=("built", "results/aircraft/camp2ex_aircraft.nc")),
    "naames_aircraft":   dict(kind="aircraft", regime="Marine", built="results/aircraft/naames_aircraft.nc",
                              pnsd=("built", "results/aircraft/naames_aircraft.nc")),
    "oracles_aircraft":  dict(kind="aircraft", regime="Marine", built="results/aircraft/oracles_aircraft.nc",
                              pnsd=("built", "results/aircraft/oracles_aircraft.nc")),
    # UHSAS only (spectrum starts at 60-80 nm): dmin_max relaxed, so the Aitken mode is missing from the input
    # (flagged by the inputs attribute pnsd_truncated_nm). VOCALS (PCASP, 127 nm) and ACME-V PCASP (95 nm) left out.
    "acapex_aircraft":   dict(kind="aircraft", regime="Marine", built="results/aircraft/acapex_aircraft_uhsas.nc",
                              pnsd=("built", "results/aircraft/acapex_aircraft_uhsas.nc"), dmin_max=80.0),
    # ACME-V: the review uses the PCASP build (from 95 nm; more passes than the UHSAS one)
    "acme-v_aircraft":   dict(kind="aircraft", regime="Arctic", built="results/aircraft/acme-v_aircraft_pcasp.nc",
                              pnsd=("built", "results/aircraft/acme-v_aircraft_pcasp.nc"), dmin_max=100.0),
    "cset_aircraft":     dict(kind="aircraft", regime="Marine", built="results/aircraft/cset_aircraft.nc",
                              pnsd=("built", "results/aircraft/cset_aircraft.nc"), dmin_max=80.0),
    "socrates_aircraft": dict(kind="aircraft", regime="Marine", built="results/aircraft/socrates_aircraft.nc",
                              pnsd=("built", "results/aircraft/socrates_aircraft.nc"), dmin_max=80.0),
    # VOCALS-REx: PCASP only, from 120 nm, so the input misses everything smaller (parcel Nd is a lower bound)
    "vocals_aircraft":   dict(kind="aircraft", regime="Marine", built="results/aircraft/vocals_aircraft.nc",
                              pnsd=("built", "results/aircraft/vocals_aircraft.nc"), dmin_max=130.0),
}

# Quality of each site's observed S(D) in the site reviews (plot_s_at_ddelta.SOURCES of the observation repo,
# 2026-12-10; sources_sync.py checks the built paths against it). "parked" and "low" are shown but marked.
QUALITY = {
    "ena": "robust", "sgp": "robust", "lasic": "robust", "epcape_pier": "robust",
    "puijo": "robust", "pallas": "robust", "zeppelin": "robust", "epcape_soledad": "parked",
    "hyytiala": "robust", "norunda": "robust", "mace-head": "moderate", "kenttarova": "moderate",
    "melpitz": "moderate", "leipzig": "moderate", "juelich": "moderate",
    "ny-alesund": "low", "bankhead": "low", "cabauw": "low", "granada": "low", "bucharest": "low",
    "chilbolton": "low",
    "maido": "parked", "oliktok": "parked", "andoya": "parked", "palaiseau": "parked",
    "schneefernerhaus": "parked", "ena_cloudnet": "parked", "sgp_cloudnet": "parked", "lasic_cloudnet": "parked",
    "activate_winter_aircraft": "robust", "activate_summer_aircraft": "robust", "ace-ena_aircraft": "robust",
    "camp2ex_aircraft": "robust", "socrates_aircraft": "robust", "cset_aircraft": "robust",
    "cacti_aircraft": "robust", "naames_aircraft": "moderate", "oracles_aircraft": "moderate",
    "vocals_aircraft": "moderate", "acme-v_aircraft": "moderate", "hi-scale_aircraft": "moderate",
    "goamazon_aircraft": "moderate", "acapex_aircraft": "low",
}


# Stations: sites that share an aerosol record (same spectra; the Cloudnet variants of the ARM sites, Kenttarova
# with the Pallas DMPS, Ny-Alesund with the Zeppelin DMPS) and differ only in how Nd is observed. Their parcel
# results are pooled per station (susceptibility_parcel.py --by station, compare_nd.py by_station). The EPCAPE
# pier and Mt Soledad stay apart: different aerosol instruments and cloud geometry. Unlisted sites are their own
# station.
STATIONS = {
    "ENA": ["ena", "ena_cloudnet"],
    "SGP": ["sgp", "sgp_cloudnet"],
    "LASIC": ["lasic", "lasic_cloudnet"],
    "Pallas": ["pallas", "kenttarova"],
    "Zeppelin": ["zeppelin", "ny-alesund"],
}
SITE_STATION = {m: st for st, ms in STATIONS.items() for m in ms}


def station_of(site):
    return SITE_STATION.get(site, site)


# (lat, lon, altitude m a.s.l.) for reanalysis look-ups (CAMS, ERA5). Mt Soledad and the pier
# share a CAMS grid cell anyway; Cloudnet variants use their parent site.
SITE_COORDS = {
    "ena": (39.092, -28.026, 30), "ena_cloudnet": (39.092, -28.026, 30),
    "sgp": (36.605, -97.486, 315), "sgp_cloudnet": (36.605, -97.486, 315),
    "lasic": (-7.967, -14.350, 340), "lasic_cloudnet": (-7.967, -14.350, 340),
    "epcape_pier": (32.867, -117.257, 10), "epcape_soledad": (32.840, -117.253, 250),
    "bankhead": (34.342, -87.338, 293),
    "puijo": (62.909, 27.655, 306), "pallas": (67.973, 24.116, 565), "kenttarova": (67.987, 24.243, 347),
    "zeppelin": (78.907, 11.888, 474), "ny-alesund": (78.923, 11.922, 8),
    "hyytiala": (61.847, 24.295, 181), "mace-head": (53.326, -9.899, 5), "cabauw": (51.970, 4.926, 0),
    "melpitz": (51.530, 12.928, 86), "palaiseau": (48.713, 2.208, 156), "bucharest": (44.348, 26.029, 93),
    "granada": (37.164, -3.605, 680), "schneefernerhaus": (47.417, 10.980, 2650), "norunda": (60.087, 17.480, 46),
    "maido": (-21.079, 55.383, 2160), "oliktok": (70.495, -149.886, 2), "andoya": (69.141, 15.684, 6),
    "leipzig": (51.353, 12.435, 125), "juelich": (50.909, 6.413, 111), "chilbolton": (51.144, -1.439, 84),
    # aircraft: a fixed point for the CAMS fill (dust, sea salt, BC); ACE-ENA flew around Graciosa, HI-SCALE
    # over SGP, ACTIVATE off the US east coast (no CAMS region yet: AMS hours only, CAMS parts set to 0)
    "ace-ena_aircraft": (39.092, -28.026, 30), "hi-scale_aircraft": (36.605, -97.486, 315),
    "activate_winter_aircraft": (35.5, -73.5, 0), "activate_summer_aircraft": (35.5, -73.5, 0),
    # the other campaigns: centre of the flights (CAMS is read at each pass's own position where available;
    # this point is the fallback and sets the pressure levels downloaded)
    "cacti_aircraft": (-32.4, -64.6, 1000), "goamazon_aircraft": (-3.2, -60.0, 50),
    "camp2ex_aircraft": (13.7, 122.0, 0), "naames_aircraft": (47.0, -57.0, 0), "oracles_aircraft": (-7.3, -1.9, 0),
    "acapex_aircraft": (37.0, -123.3, 0), "acme-v_aircraft": (70.2, -152.9, 0), "cset_aircraft": (31.5, -139.2, 0),
    "socrates_aircraft": (-51.9, 148.6, 0), "vocals_aircraft": (-20.0, -76.0, 0),
}

# PARSEC mass-fraction order (8 columns in the Stockholm fork):
# h2so4, (nh4)hso4, (nh4)2so4, OC, BC, dust, seasalt, SVOC (unified-organics column; kept 0)
SPECIES = ["h2so4", "nh4hso4", "nh42so4", "oc", "bc", "dust", "seasalt", "svoc"]

# PLACEHOLDER compositions by regime, used only until the CAMS / ACSM stage
# overwrites them. Flagged comp_source = "regime_placeholder" in the inputs file.
REGIME_COMPOSITION = {
    "Marine":      [0, 0, 0.45, 0.20, 0.01, 0.00, 0.34, 0],
    "Boreal":      [0, 0, 0.30, 0.65, 0.05, 0.00, 0.00, 0],
    "Arctic":      [0, 0, 0.55, 0.30, 0.02, 0.00, 0.13, 0],
    "Continental": [0, 0, 0.40, 0.50, 0.10, 0.00, 0.00, 0],
}

# PLACEHOLDER cloud-base thermodynamics until the sounding / reanalysis stage.
PLACEHOLDER_T0_K = 280.0
PLACEHOLDER_P0_PA = 90000.0
