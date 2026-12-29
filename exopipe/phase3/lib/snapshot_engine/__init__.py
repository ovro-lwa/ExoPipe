"""The 10-s / 1-minute snapshot ENGINE, ported from production clv15 (Gregg 2026-11-11: the faster 10-s / 1-minute code lands
in the refactor; production clv15 and its running fleet stay untouched).

What this directory is
  The engine scripts that the snapshot fleet runs per cell (exopipe_ops/snapshot_fleet_node_v10.sh), copied from clv15 at ONE
  pinned commit and then sped up here, each speed-up proven byte-identical against the pinned production files on real hours
  (plan/STAGE_MAP_20261111.md in exopipe_ops/refactor_20261012; REVIEW.md item 8). The files keep production's names and run
  as SCRIPTS under production's interpreters, exactly as clv15's do, so a difference with production is `diff -u` of two files
  and the snapshot chat can adopt a file back unchanged:

    phase3_snapshot_search.py        subband search, 10-s and 1-minute tiers (py36: site PYTHON['py36'])
    phase3_snapshot_group_search.py  wideband Red / Green / Blue search (py36)
    phase3_snapshot_cutouts.py       photometry cutout cubes written by the search (py36)
    phase3_snapshot_inject.py        injection stamps of --inject runs (py36)
    phase3_snapshot_lightcurves.py   master-parent light curves per (subband, Stokes) (py36)
    phase3_snapshot_regrid.py        pilot-era frames onto the Master grid (py36)
    phase3_snapshot_flow.py          per-frame flow to the Master (flow interpreter, GPU)
    phase3_snapshot_cube.py          flowed-frame cubes: write (flow interpreter), verify (py36), explode
    phase3_snapshot_flow_movie.py    flow movie + series per subband (flow interpreter)
    phase3_snapshot_frame_movie.py   the 19 frame movies of a cell (flow interpreter)

The per-cell driver (refactor code, not from clv15)
    schedule.py                      tasks with prerequisites and core / memory / GPU budgets, run side by side
    cell.py                          one cell, the fleet's products, pipelined: a port of the cell body of
                                     exopipe_ops/snapshot_fleet_node_v10.sh onto the scheduler - two flow processes per GPU, and
                                     each subband's search, light curves, cubes and flow movie started when its flow ends.
                                     Writes only under its --out root; the fleet remains production's driver until cutover.

The pin (PIN_COMMIT / PIN_BLOBS below)
  clv15 e731a4a (2026-11-12) = be63765 (2026-11-11, the commit that searched the Dec 18-27 2024 cells used for the parity
  runs) plus production's two later commits to phase3_snapshot_cube.py (c868cb1: write --fluxscal divides the pixels by the
  hour-band factor and records FSAPPLD, default off; e731a4a: rescale rewrites an archived cube in Master units), ported
  2026-11-12; no other pinned file changed between the two commits. The cell driver passes no --fluxscal: where the factor
  comes from in v2 is the flux-scale ruling's implementation, not part of this port.
  clv15 12b9a71 (2026-11-13) = e731a4a plus production's _excl_scope change in phase3_snapshot_group_search.py (a non-GPU
  cell reads exclusion scope 'snapshot', which honors the [SNAPSHOT-TIERS-ONLY rows; was None, the default), ported
  2026-11-13; no other pinned file changed between the two commits.
  clv15 b3bedae (2026-11-13) = 12b9a71 plus production's two later commits to pinned files, ported 2026-11-14: 715bd0d
  (phase3_snapshot_cube.py: production installed this directory's dither-seed and memory changes, adding the opt-in write
  --stamp of the standard header and rescale's acceptance check - the ported file is production's, byte for byte; it differed
  from this directory's earlier copy in five comment lines) and b3bedae (phase3_snapshot_search.py: the 1-minute tier bins a
  block at its minute's middle, clipped to the hour's bins, so the first block no longer takes the elevation mask of the
  hour's last bin; applied to this directory's copy, its speed-ups kept). The cell driver passes no --stamp.
  clv15 5142b5c (2026-11-15) = b3bedae plus production's cube rescale gate (phase3_snapshot_cube.py: exact re-quantization
  bound of half the tile step, step no coarser than archived / F, lossless tiles bit-exact; replaces the fixed 0.05
  worst-pixel limit), ported 2026-11-17. This directory's copy is production's file at 5142b5c except for four no-memory-map
  lines (R-GREGG-20261117-NO-MMAP-OF-LUSTRE-FILES-READ-OR-WRITE: the module-level switch, memmap=False twice, Cube.flow
  reading one frame through .section); no other pinned file changed between the two commits.
  clv15 1985fc8 (2026-11-18) = 5142b5c plus production's three commits of 2026-11-18 to pinned files, ported 2026-11-23:
  6e4febe (phase3_snapshot_cutouts.py: SAMPLES gains ('LPT', 'LPTs.csv'); Gregg 2026-11-18 "Approve gen6 with the LPTs
  included"), dfb75ea (no memory map: memmap=False written out on four reads of phase3_snapshot_search.py and two of
  phase3_snapshot_frame_movie.py; production's phase3_snapshot_cube.py lines were already here, and that copy is now
  production's file at 1985fc8 plus the two module-switch lines) and 1985fc8 (phase3_snapshot_group_search.py: wideband
  weights on rescaled members, R-GREGG-20261118-WIDEBAND-WEIGHTS-ON-RESCALED-CUBES-KEEP-RULING: a member is weighted
  1/(F rms^2), F = its frame header's FSAPPLD, which _FlowCubeFrames copies from the cube's primary; a factor that is not
  positive and finite refuses; here in accumulate()'s _one, which production's loop and the per-instant speed-up share, so the
  speed-up is kept). No other pinned file changed between the two commits, and clv15 HEAD (84139b6 on 2026-11-23) holds the
  same blobs. PROVEN 2026-11-23 on real data: production's wideband cutout regeneration (clv15 HEAD,
  phase3_snapshot_group_search.py --cutouts-from-cubes Red, 00h 2025-09-06 Stokes I, member cubes rescaled with FSAPPLD
  0.956-1.049) and this directory's copy (search threads 6) wrote the same 12 output files - 11 byte-identical, the outcome
  record differing only in its 'written' time - and the same 162 cutout files (HWJ 38, 10 pc 119, LPT 2, planets 3),
  byte-identical after blanking the one DATE-CRE card; the pre-port copy (v2 b9ad9bf) on the same job differed (member weights
  in the ratio 1/FSAPPLD per subband within 6.6e-6, no LPT files, the data of every common cutout). The cutout target lists
  equal production's _targets() (389 entries: 77 HWJ, 292 10 pc, 20 LPT). The memory-map lines change no read: Cube.flow
  (.section) equals an ordinary seek-and-read of the FLOW plane, and a PB library file and a warp screen read with
  memmap=False equal the earlier default read of a node-local copy. tests/test_snapshot_engine.py adds the weight form, its
  refusal and the member-cube reader's factor. The review of PR 151 added two refusals production lacks, so this copy differs
  from production only on malformed input: an FSAPPLD that is not a number refuses like a non-positive one (production raised
  a bare ValueError), and _FlowCubeFrames refuses a frame header whose own FSAPPLD is not the cube's (production overwrote it).
  test_production_pin also checks the cutout sample lists against photometry.SAMPLE_SHA1.
  clv15 0cac4e9 (2026-12-11) = 1985fc8 plus production's two later commits to pinned files, ported 2026-12-18 (found by the
  peel chat's run of the v2 workflow, FINDING-20261216-PEEL-V2-SNAPSHOT-ENGINE-PIN-1985FC8-BEHIND-CLV15-CUTOUTS-0CAC4E9-
  LIGHTCURVES-DCC2471): dcc2471 (phase3_snapshot_lightcurves.py: extract refuses an excluded cell-band with exit 3 before it
  reads anything, the search engine's own excluded_subbands, GPU-frame re-admission honored) and 0cac4e9
  (phase3_snapshot_cutouts.py: planet_position cached per body and UTC minute and computed at the frame's own minute, Gregg
  2026-12-11 ruling item 12; before, a 10-minute bucket held the FIRST minute a process met, so planet positions depended on
  processing order by up to 0.000626 deg). Both hunks are production's, verbatim; the one other edit is the SPEED-UP 2 comment
  (a planet's position now changes per minute; the pixel cache keys on the position, so products stay identical to
  production's). No other pinned file changed between the two commits, and clv15 HEAD (b2a381b on 2026-12-18) holds the same
  blobs. photometry_cutouts.PLANET_EPHEM_QUANTUM_MIN follows (1 minute).
  clv15 8b4139f (2026-12-24) = 0cac4e9 plus production's later commit to one pinned file, ported the same day:
  phase3_snapshot_cube.py refuses to write, and fails to verify, a cube holding two frames of one integration (one DATE-OBS;
  FINDING-20261224-SNAPSHOT-CUBES-33-HOLD-THE-SAME-INTEGRATIONS-TWICE: 66 cubes of 16 cells written before the frame list kept
  one Phase 1 run's frame per integration). The hunks are production's, verbatim; no other pinned file changed between the two
  commits. The content test snapshot_cube (lib/frames/tests_snapshot.py) makes the same check on the archived cube.
  PIN_BLOBS holds the git blob id of every ported file at the pin commit. Production keeps moving: tests/test_snapshot_engine.py
  reports every pinned file production has changed since (one explicit failure naming what to port), as tests/production_pin.py
  does for the ops ports. Moving the pin is a port round.
  One change here goes ahead of the pin: the night rule of phase3_snapshot_search.py refuses a 10-second image outside the Sun
  limits of exopipe/common/sun_limits.py in every band (Gregg 2026-12-27; at the pin only in a band the solar audit marks
  QUARANTINE). Production's file needs the same change: the stacks, the chain, the forced photometry and the cutouts import its
  night rule. tests/test_sun_limits.py compares the two and reports the difference.

Still run or imported IN PLACE (not ported; resolved through the legacy clv15 root placed LAST on sys.path, or by an absolute path
in the engine itself):
  phase3_snapshot_refastro.py, phase3_snapshot_chain.py   read by the light curves (Master catalog reader, names, samples,
                                                          flow-field lookup)
  /lustre/gh/main/exopipe exopipe.phase3.coadd_full_pipeline   the exclusion reader of the wideband search (load_exclusions,
                                                          is_excluded)
  exopipe/common/phase2_refusals.py of this tree          what Phase 2 refused of the hour (Gregg 2026-12-27): the search and the
                                                          light curves refuse such a subband, no wideband is formed with it.
                                                          Ahead of the pin: production's three files need the same reader
                                                          (phase2_refused); the group search in place is refused without it
                                                          (lib/search/tier_snapshot.group_search_reads_refusals)
  image_plane_correction (flow interpreter package)       the flow solver

This module itself is import-safe and holds only the pin; nothing here is imported by the engine scripts.
"""

CLV15_REPO = '/lustre/gh/main/clv15'
PIN_COMMIT = '8b4139f7d9221ce468f79db5c36e2d204ac76c81'
PIN_BLOBS = {
    'phase3_snapshot_search.py': 'aec1a4b61cb3541c488ce5ef8e9170f0c8f313d3',
    'phase3_snapshot_group_search.py': '51675633dd061a13a10b6eb2ecfdbcc5fb7a4b48',
    'phase3_snapshot_cutouts.py': '65314d9a75d48f8c35c7dd2f4a6d37af61212b41',
    'phase3_snapshot_lightcurves.py': '8159e9eaa753ef33592df83eb5ff49d8d82a258f',
    'phase3_snapshot_cube.py': '8a113180ac0ccd6e362b644555c306ef74e05845',
    'phase3_snapshot_frame_movie.py': '7e38901d7bbb5801576518e9c4925a23ae681c58',
    'phase3_snapshot_flow_movie.py': '0407eb749f1e2fd34329d9f41a4ad8a40873572c',
    'phase3_snapshot_flow.py': 'ff7c35eb50ce120a71a68cf4f94f4ca19b0e21be',
    'phase3_snapshot_regrid.py': '9a0ef18f1d2568ed9d57ed8dc227217e8dfa3069',
    'phase3_snapshot_inject.py': '57e92129cf4c9e26ffc0b2e754e12c589990adeb',
}
