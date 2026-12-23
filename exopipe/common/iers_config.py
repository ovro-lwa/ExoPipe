"""Earth orientation of the exact elevation (phase3/core/astrometry.elevation_exact_deg, iers_table).

The IERS-A table finals2000A.all (UT1-UTC and polar motion: measured to 2026-12-03, predicted to 2027-12-10) as astropy
cached it from https://datacenter.iers.org/data/9/finals2000A.all on 2026-12-08 02:21:57 UTC - the table the snapshot chat's
production judged its exact elevation floor with (astropy's default table on the nodes; the snapshot runs reproduced
exactly, 2026-12-19). Path relative to this file; a file whose sha256 differs REFUSES, and a time outside the table refuses.
A newer table is a change of these two values. Its own module, not common/pipeline_config.py: that file is pinned to
production's text (dewarp gate G-D0b, lib/dewarp/steps_common.CHILD_PINS). Stdlib only: the Python 3.6 snapshot child
loads it by path (astrometry._iers_config)."""
IERS_TABLE_FILE = 'iers/finals2000A_20261208.all'
IERS_TABLE_SHA256 = 'e39100e6c73bfac1c56ec81cf08152f39bad973947b320a21edaa6ae38a7c4cb'
