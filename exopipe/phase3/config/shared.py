"""Shared configuration sections - read by every `exopipe3` step (exopipe/phase3/config/__init__.py lists the step files).

instrument (OVRO-LWA constants, imported from exopipe/common/phase2_config.py), paths (data roots, the production-root guard,
pinned inputs) and PROTECTED, exclusions (rule parameters; data_decisions.csv itself is Gregg's), astrometry and fitting
(the shared position-error and fitting models), runner (multi-node jobs and the named chains), site (filled from the site
file named by EXOPIPE3_SITE). Edit a value here and it applies to every step; per run use --set / --config instead.
"""
import os

from exopipe.phase3.config import _Section


class instrument(_Section):
    """OVRO-LWA instrument constants used by Phase 3 (authoritative values live in common/phase2_config.py;
    architecture 0.1). Imported, not copied, so Phase 2 and Phase 3 cannot disagree."""
    from exopipe.common import phase2_config as _p2
    ALL_SUBBANDS = tuple(_p2.ALL_SUBBANDS)            # subband labels, nominal ('18MHz' ... '82MHz')
    SUBBAND_FREQ_HZ = dict(_p2.SUBBAND_FREQ_HZ)       # Hz, exact subband centres (label -> Hz)
    SUBBAND_BANDS = {k: tuple(v) for k, v in _p2.SUBBAND_BANDS.items()}   # band label -> member subbands
    INTEGRATION_S = _p2.LWA_DT                        # s, one integration
    SITE_LON_DEG = float(_p2.OVRO_LOC.lon.deg)        # deg east (west negative): the observatory, common/pipeline_config
                                                      # .OVRO_LOC (Phase 1's LST conversion uses it); core/sidereal.py
    del _p2


# the roots the front end of the per-hour driver writes (the key 'front:epoch' below, not entered)
_FRONT_ROOTS = ('/lustre/pipeline/exopipe/phase1', '/lustre/pipeline/exopipe/phase2', '/fast/gh/main/phase2',
                '/lustre/gh/main/phase3/jupiter/phase1_flagged')
# the roots the sub-LST pages write (paths.PRODUCTION_WRITES_ALLOWED 'pages:sublst:replace' and the per-hour key
# 'pages:sublst:epoch': the same stages and place, so the same roots)
_PAGES_SUBLST_ROOTS = (('/fast/gh/main/phase3/sublst_pages',)
                       + tuple(f'/data07/gh/phase3/transients/Run_SLST{h:02d}B{x}'
                               for h in range(24) for x in ('', '.versions'))
                       + ('/data07/gh/phase3/transients/Run_SLSTB.versions/.coalesce',))
# the pages of a night's page runs and staged catalog views (pages_sublst.NIGHT_OUT, on the placed runs' file system:
# Fix A of DECISION-20261218-PERHOUR-PAGES-HARDLINK-STAGING-PLACE-BY-INDEX-SUPERSESSION) and the leases of its hours.
# Only 'pages:sublst:epoch' writes it; the re-place 'pages:sublst:replace' (--lsts, no night) never does. The hard links
# need the step's user to own the carried files (gh) or to have read and write access to them (protected_hardlinks):
# under another user the hour REFUSES; it never copies
_PAGES_SUBLST_NIGHT_OUT = ('/data07/gh/phase3/transients/_sublst_pages_night',)
# the roots the sub-LST cumulative serve writes (the keys 'serve:sublst:replace', the 10-minute switch's, and
# 'serve:sublst:epoch', the per-hour chain's; neither is entered): never the transients root itself (cli._guard_out takes --out from
# serve.keyed_out_writes: the step's records), each other path exactly
_T = '/data07/gh/phase3/transients'
_SERVE_SUBLST_ROOTS = ((f'{_T}/_records/serve', f'{_T}/Run_SLSTB', f'{_T}/Run_SLSTB.versions', f'{_T}/Run_SLSTB.build',
                        f'{_T}/.sublst_cumulative_build.lock',
                        f'{_T}/review_hub/registry.json', f'{_T}/review_hub/index.html',
                        f'{_T}/review_hub/.registry.lock',
                        '/lustre/gh/main/phase3/serve/registry.json',
                        '/lustre/gh/main/phase3/serve/registered_pages.json',
                        '/lustre/gh/main/phase3/serve/.registry.lock',
                        '/lustre/gh/main/phase3/scintillation_index_cache/table_index_v2.json'))
# its way back, `serve --tier sublst --switch-to <version>`: the records, the pointer, the versions root (the labels carried
# back, the pointer log, the coalescing slot) and the build lock
_SERVE_SUBLST_BACK_ROOTS = (f'{_T}/_records/serve', f'{_T}/Run_SLSTB', f'{_T}/Run_SLSTB.versions',
                            f'{_T}/.sublst_cumulative_build.lock')
del _T
# THE WAY BACK of a deep publish: the two commands lib/serve/retired.rollback prints (cli.PERHOUR_BACKFILLS), with the roots
# each writes. The first names an earlier sealed version again (--out: _records/serve, the pointer; the versions' directory:
# the labels carried over, the coalescing slot), the second registers the former entries of the retired pages (--out; the
# two-port registry serve.TWO_PORT_DIR). They enter paths.PRODUCTION_WRITES_ALLOWED no later than the first key that
# publishes the deep run or its pages (DEEP_PUBLISH_KEYS): check_way_back refuses the configuration otherwise, at load.
DEEP_WAY_BACK_ROOTS = {
    'serve:deep:switch-to': ('/data07/gh/phase3/transients', '/fast/gh/main/phase3/Run_P3S5.versions'),
    'serve:deep:restore-pages': ('/data07/gh/phase3/transients', '/lustre/gh/main/phase3/serve')}
DEEP_PUBLISH_KEYS = ('serve:deep:switch', 'serve:deep:epoch', 'pages:deep:epoch')
# The served deep run Run_P3S5 as a versioned run (lib/serve/versions.py): its versions' directory, its work directory, which
# every deep writer writes once the run is converted, and its writer lock, beside the versions' directory.
DEEP_VERSIONS = '/fast/gh/main/phase3/Run_P3S5.versions'
DEEP_WORK = f'{DEEP_VERSIONS}/work/Run_P3S5'
DEEP_WRITER_LOCK = '/fast/gh/main/phase3/.Run_P3S5.versions.writer.lock'


# the same for the sub-LST cumulative (Run_SLSTB): one command
SUBLST_WAY_BACK_ROOTS = {'serve:sublst:switch-to': _SERVE_SUBLST_BACK_ROOTS}
SUBLST_PUBLISH_KEYS = ('serve:sublst:replace', 'serve:sublst:epoch')


def check_way_back(allowed):
    """paths.PRODUCTION_WRITES_ALLOWED (VALIDATE): with a key that publishes the deep run or the sub-LST cumulative, every
    command of its way back opens its roots too - a publish that nobody may take back does not go out."""
    allowed = allowed or {}
    for keys, back in ((DEEP_PUBLISH_KEYS, DEEP_WAY_BACK_ROOTS), (SUBLST_PUBLISH_KEYS, SUBLST_WAY_BACK_ROOTS)):
        pub = [k for k in keys if k in allowed]
        bad = [k for k, roots in back.items() if not set(roots) <= set(allowed.get(k) or ())] if pub else []
        if bad:
            raise ValueError(f'{", ".join(pub)} is entered without its way back: {", ".join(bad)} must open '
                             + '; '.join(f'{k}: {", ".join(back[k])}' for k in bad) + ' in the same commit or before')


class paths(_Section):
    """Roots of inputs and products. A step's --out / --work flags override the product and scratch roots
    for one run (parity and scratch runs never write into these)."""
    PHASE1_ROOT = '/lustre/pipeline/exopipe/phase1'
    # Per-cell Phase-1 RUN PINS (Gregg 2026-11-01, 18h 2025-05-05: "Pin to June run (Recommended)"; production clv15 facb3e8
    # phase3_snapshot_search.RUN_PINS, the file exopipe_ops c6ddafc): columns cell (<LST>_<date>), run (Run_<UTC>), ruling,
    # reason. A pinned cell resolves to its pinned Phase-1 run only and refuses when that run is absent; no file = no pins
    # (core/inputs.phase1_frames). Gregg's rulings fill it, like data_decisions.csv: read only, protected.
    PHASE1_RUN_PINS = '/lustre/gh/main/exopipe_ops/snapshot_phase1_run_pins.csv'
    # (LST, date) cells whose 10-s frames are the observatory GPU pipeline's (Gregg 2026-11-08/10; one 'LST DATE' per line, '#'
    # comments): the snapshot tiers read their exclusions with scope 'snapshot-gpu' there (core/exclusions.PerNight; production
    # coadd_full_pipeline.gpu_frame_cells, exopipe 36351ca, and clv15 phase3_snapshot_search.gpu_cells read the same file).
    SNAPSHOT_GPU_FRAME_CELLS = '/lustre/gh/main/exopipe_ops/snapshot_gpu_frame_cells.txt'
    # The frame root of those cells (production clv15 phase3_snapshot_search.GPU_FRAME_ROOT and frame_root, 2026-11-10): the
    # same <LST>/<date>/Run_*/<subband>/ layout as PHASE1_ROOT. Protected like the cell list it goes with.
    SNAPSHOT_GPU_FRAME_ROOT = '/lustre/pipeline/snapshots_gpu_pipeline'
    PHASE2_ROOT = '/lustre/pipeline/exopipe/phase2'
    # THE ROOT RULE of the per-hour front end (core/front.roots, its only reader; with front.ENABLED also the driver's
    # discovery, core/driver.discover): v2 Phase 1, Phase 2 and the copy-out write ONLY under the write roots - PHASE1_ROOT and
    # PHASE2_ROOT after the cutover (PRODUCTION_WRITES True), the test roots below in the refactor window (core/front refuses a
    # test root that is, holds or lies under PHASE1_ROOT, PHASE2_ROOT, front.PHASE2_WORK_ROOT or a PRODUCTION_ROOTS entry).
    # The front end passes them to Phase 1 and Phase 2 in the environment (exopipe/common/phase_roots.py: EXOPIPE_PHASE1_ROOT,
    # EXOPIPE_PHASE2_ROOT, EXOPIPE_PHASE2_WORK_ROOT, EXOPIPE_JUPITER_ROOT, set as pipeline_config / phase2_config /
    # jupiter_flag_qa attributes when each program starts), and the Phase 3 chain of such an hour reads them as its
    # paths.PHASE1_ROOT / PHASE2_ROOT (core/front.chain_forward). front.ENABLED False: discovery reads PHASE2_ROOT, as before.
    PHASE1_TEST_ROOT = '/lustre/gh/main/exopipe_v2_test/phase1'
    PHASE2_TEST_ROOT = '/lustre/gh/main/exopipe_v2_test/phase2'
    # Raw input of Phase 1 in the front end: <root>/<subband>/<UT date>/<UT hour>/<set>.ms or .ms.tar, one layout in both places and
    # one finder (exopipe/phase2/pipeline_utils.find_archive_files_for_subband; passed as exopipe/common/phase_roots.py
    # EXOPIPE_RAW_ROOT). RAW_BUFFER_ROOT: what the recorders write, every 10-s set with its 192 channels; the folder of a UTC hour is
    # deleted 24 h 20 min after that hour began (seen on 2026-12-29). RAW_ROOT: the archive of night-time sets averaged to 48 channels. core/new_hours.raw_root says which of them an hour
    # is read from. retention.RAW_ROOT names the archive for the retention step (its own key).
    RAW_BUFFER_ROOT = '/lustre/pipeline/slow'
    RAW_ROOT = '/lustre/pipeline/night-time/averaged'
    PHASE3_ARCHIVE_ROOT = '/lustre/pipeline/exopipe/phase3'
    DATA_DECISIONS = '/lustre/gh/main/clv15/data_decisions.csv'    # Gregg's exclusions (read only; core/exclusions)
    FIX_LEDGER = '/lustre/gh/main/clv15/fix_ledger.csv'            # Gregg's ruling ledger (read only; --ruling-for IDs)
    REFERENCE_DIR = '/lustre/gh/main/exopipe/reference'            # small publishable reference CSVs
    # Product roots that hold PRODUCTION data. While PRODUCTION_WRITES is False (the refactor window, until each
    # step's parity run passes and Gregg approves its cutover) a step refuses to write under any of them: parity and
    # scratch runs pass --out to their own roots.
    PRODUCTION_ROOTS = ('/lustre/pipeline/exopipe/phase3', '/data07/gh/phase3', '/lustre/gh/main/phase3',
                        '/fast/gh/main/phase3',   # node-local production run roots (deep forced, snapshot forced work)
                        '/lustre/gh/main/phase3_collect',                     # deep search attempts (p3s5 collect)
                        '/lustre/gh/main/exopipe_ops/snapshot_fleet_out',     # snapshot per-cell outputs
                        # production search state (markers, claims, published lists, logs): never written by the branch
                        '/lustre/gh/main/exopipe_ops/p3s5_state', '/lustre/gh/main/exopipe_ops/p3s4_state',
                        '/lustre/gh/main/exopipe_ops/snapshot_batch', '/lustre/gh/main/exopipe_ops/sublst_search_state_A',
                        '/lustre/gh/main/exopipe_ops/sublst_search_state_B')
    PRODUCTION_WRITES = False
    # NARROW CUTOVER ALLOWANCE (RULED: R-GREGG-20261118-CUTOVER-ALLOWANCE-HYBRID-MOSAIC-V5; Gregg 2026-11-18 "Approved on both -
    # go with your recommendations"): the steps and archive push classes that may write under a production root while
    # PRODUCTION_WRITES is False, each mapped to the only roots it may write under (CFG.writes_allowed: never paths.OPS_ROOT or
    # paths.CLV15_ROOT, whatever this says). A name enters only after its parity with production has passed (the pull request
    # that adds it cites the parity). The ruling covers exactly 'hybrid', 'mosaic:v5', 'archive:hybrid' and 'archive:mosaic_v5'; any other
    # name needs a new ruling. An injected run empties it (core/injected).
    #   'hybrid'          exopipe3 hybrid                          parity PR-1..PR-5 (plan/specs/hybrid.md 4)
    #   'archive:hybrid'  exopipe3 archive push --class hybrid     parity PR-5b (mirror push of the 11-11 event, 11-13 replay)
    #   'mosaic:v5'       exopipe3 mosaic --generation v5          parity PR-7a (stage, coadd), PR-7b (pkcorr, content), PR-7c
    #                                                              (caveat, render, content, conform, tables): Blue Taper R-0.75
    #   'archive:mosaic_v5' exopipe3 archive push --class mosaic_v5  check (PR-7d notes): the Q1 rebuild's pushes, class hybrid then
    #                                                              mosaic_v5, plan + apply + audit into a scratch archive root
    #                                                              (2026-11-19, RESULT-20261119-ARCHIVE-MOSAIC-V5-SCRATCH-CHECK)
    PRODUCTION_WRITES_ALLOWED = {
        'hybrid': ('/lustre/gh/main/phase3/lsrecon',),                                      # hybrid.WORK_ROOT
        'mosaic:v5': ('/lustre/gh/main/phase3/lsrecon',),                                   # beside the hybrid work runs
        'archive:hybrid': ('/lustre/pipeline/exopipe/phase3', '/lustre/gh/main/phase3/archive_ops'),   # the archive; archive.RECORDS_ROOT
        'archive:mosaic_v5': ('/lustre/pipeline/exopipe/phase3', '/lustre/gh/main/phase3/archive_ops'),
        # per-hour 10-minute keys (R-GREGG-20261214-PERHOUR-SIZE-RULE-EXTENSION-AND-PUBLISH-ALLOWANCE-APPROVED; the block below):
        # each entered after its scratch first-hour check passed (RESULT-20261214-PERHOUR-TENMIN-SCRATCH-FIRST-HOUR-TRIAL-10H-
        # 2026-12-12: frames line 1 32 units, line 2 21 units, every content test passing; flow 15 units)
        'frames:sublst:epoch': ('/lustre/gh/main/phase3/sublst',                          # paths.SUBLST_ROOT
                                '/fast/gh/main/phase3/pb_window_cache'),    # the stacker's node-local PB window cache
                                # (lib/masters/pb_apply.py P3_PB_WINDOW_CACHE default; written by the in-place stacker,
                                # unguarded: listed so the allowance names every production path the key writes)
        'flow:sublst:epoch': ('/lustre/gh/main/phase3/sublst',),
        'search:sublst:epoch': ('/lustre/gh/main/phase3/sublst',),
        # the one-time rebuild of the frozen 10-minute state's builds (cli.PERHOUR_BACKFILLS 'catalog:sublst:rebuild':
        # `catalog --tier sublst --lsts L --out F_L --stages build,buildv`, F_L = catalog_sublst.CAT_ROOT/catalog_<L>_B)
        # at the builder record version the per-hour item reads; its check: RESULT-20261217-TENMIN-FROZEN-REBUILD-CHECK-
        # 10H-RO-SANDBOX (10h rebuilt with every other production path read-only: every source catalog byte-identical).
        # The catalog root and the node's heavy-stage lock beside it.
        'catalog:sublst:rebuild': ('/fast/gh/main/phase3/sublst_catalogs', '/fast/gh/main/phase3/sublst_heavy.lock'),
        # the frozen 10-minute state's table filter at the rebuilt builds (cli.PERHOUR_BACKFILLS
        # 'catalog:sublst:tablefilter': `catalog --tier sublst --lsts L --out F_L --stages tablefilter`, the existing
        # production stage S-G24): the v2 page re-place reads the frozen catalog's table_filter.csv and table_inputs.csv
        # (P18), which the 12-12 build never wrote; its check: RESULT-20261217-TENMIN-TABLEFILTER-KEY-CHECK-10H-RO-
        # SANDBOX (10h with every other production path read-only: table_filter.csv equal row by row to production's).
        # The same roots as the rebuild.
        'catalog:sublst:tablefilter': ('/fast/gh/main/phase3/sublst_catalogs',
                                       '/fast/gh/main/phase3/sublst_heavy.lock'),
        # the sub-LST pages' one-time re-place of the 24 page runs from the frozen catalogs (2026-12-17;
        # cli.PERHOUR_BACKFILLS 'pages:sublst:replace'). Exactly what the run writes: --out
        # (pages.PRODUCTION_OUT['sublst']: the page runs, the night's staging, the lease, the run records), each
        # placed run Run_SLST<hh>B (the pointer: lib/serve/versions begin and switch guard it; switch's temporary
        # pointer beside it is written under that guard) and its versions root Run_SLST<hh>B.versions (versions,
        # holds, .lock, POINTER_LOG.jsonl, RETIRE_LOG.jsonl), and the cumulative run's coalescing slot
        # (lib/pages/tier_sublst.stage_place guards it before the placement). Never the cumulative run Run_SLSTB,
        # its versions, the night directories or the grouping (read only). No writer lock: --out is no versioned
        # run (cli.main takes none). The per-hour chain's pages (`pages --tier sublst --epochs <item>`, key
        # 'pages:sublst:epoch', below) write the same roots and enter after 'catalog:sublst:epoch', the chain step they
        # read: the entered per-hour keys of a tier stay a prefix of its chain (tests/test_runner_not_allowed.py).
        'pages:sublst:replace': _PAGES_SUBLST_ROOTS,
        # the per-hour 10-minute catalog, entered after its scratch first-hour check passed (RESULT-20261217-PERHOUR-
        # TENMIN-CATALOG-CHECK-RUN4-PASS: 10h 2026-12-12 with every production root read-only, 15 units done, no write
        # refused): the night directory (--out), the 10-minute grouping (its items' lock, tables, state, records;
        # guarded by lib/catalog/incremental_sublst.grouping_write_refusal) and the node's heavy-stage lock (the parent
        # of catalog_sublst.CAT_ROOT; created only when this key opens it, lib/catalog/tier_sublst.heavy_lock_refusal).
        # The frozen all-nights state (catalog_sublst.CAT_ROOT) is only read.
        'catalog:sublst:epoch': ('/data07/gh/phase3/transients/sublst_nights',
                                 '/data07/gh/phase3/transients/grouping_sublst',
                                 '/fast/gh/main/phase3/sublst_heavy.lock'),
        # the per-hour 10-minute pages (`pages --tier sublst --epochs <LST>_<date>`: the pages of the night whose
        # 'catalog:sublst:epoch' pass wrote its directory, for every hour that pass viewed), entered after its scratch
        # check (CHECK TO CITE: /fast/gh/claude_tmp/catcheck_20261217/run_pagesep.sh, 10h_2026-12-12, every production
        # root read-only, the placed runs a ZFS clone taken after the 10h re-place): exactly the re-place's roots. Its
        # writes beyond the re-place's are under --out: the staged catalog view of each hour (_night/<LST>/catalog,
        # links into the night pass's view root: lib/pages/night.stage_catalog) and what the page run carries from the
        # earlier page run (copies, or hard links on one file system, INTO the run: night.link_blocks, link_masters).
        # The night directories (sublst_nights), the all-nights catalogs and the earlier page runs (the placed
        # Run_SLST<hh>B, read through their pointers) are only read.
        # FIX A (DECISION-20261218-PERHOUR-PAGES-HARDLINK-STAGING-PLACE-BY-INDEX-SUPERSESSION), entered after its own
        # check (the ZFS-clone check of the 07h 2026-12-10 pass, every production root read-only, the staging root
        # inside the clone): the page runs and staged catalog views of a night move to pages_sublst.NIGHT_OUT
        # (_PAGES_SUBLST_NIGHT_OUT, the placed runs' file system: what the page run carries is a hard link there, a copy
        # refuses); the run records and leases stay under --out. The items' lock of the grouping directory is only
        # read (an flock on a read-only descriptor at the pointer switch, incremental_sublst.night_lock_read).
        'pages:sublst:epoch': _PAGES_SUBLST_ROOTS + _PAGES_SUBLST_NIGHT_OUT,
        # per-hour deep admission keys, entered after their scratch first-hour check passed (RESULT-20261214-PERHOUR-DEEP-
        # ADMISSION-SCRATCH-FIRST-HOUR-CHECK-PASSED: 18 cells of 10h admitted the night 2026-12-12, one admissions.csv row
        # each, 36 products with ADMITTED cards; 10h_Blue refused, no provisional master): the cell tree (paths.COADD_SB_ROOT:
        # <cell>/admit/, <cell>/subtracted/, <cell>/coadd_final/admissions.csv) and the deep generation root the chain's
        # steps default to (masters.DEEP_GEN_ROOT: --out, the run records, the flow manifests and logs, its .gpu_lock).
        'masters:deep:epoch': ('/data07/gh/phase3/coadd_sb', '/fast/gh/main/phase3/rebuild_20261007'),
        'flow:deep:epoch': ('/data07/gh/phase3/coadd_sb', '/fast/gh/main/phase3/rebuild_20261007'),
        # the one-time build-statistics backfill the admission needs on every production cell (cutover row 5; cli.
        # PERHOUR_BACKFILLS: `masters --tier deep --stages build-stats` over the cells, never --fresh, so it never replaces
        # a record): <cell>/coadd_final/build_stats.json, the run records under the generation root. Same check (its step
        # 0: 19 cells, 19 done).
        'masters:deep:build-stats': ('/data07/gh/phase3/coadd_sb', '/fast/gh/main/phase3/rebuild_20261007'),
        # the one-time identity records of the provisional masters (cli.PERHOUR_BACKFILLS: `masters --tier deep --stages
        # provisional-identity` over the cells, never --fresh, so it never replaces a record), without which the admission
        # refuses the cell (admit_stages.provisional_problem): <cell>/coadd_provisional/PROVENANCE.json, the run records under
        # the generation root. Its check (2026-12-22, this command form on the production paths, both roots behind
        # copy-on-write overlays, every real file system read-only): 456 of 456 cells done, 456 PROVENANCE.json and no other
        # file written in the cell tree, a separate content test of the 912 masters without a difference, the admission's
        # gate refusing 456 cells before and none after.
        'masters:deep:provisional-identity': ('/data07/gh/phase3/coadd_sb', '/fast/gh/main/phase3/rebuild_20261007'),
        # the one-time 10-minute gate-population backfill the per-hour append needs (cli.PERHOUR_BACKFILLS: `search --tier
        # sublst --stages gate-backfill --gate-backfill-write`): gate_population.csv in each published attempt under
        # paths.SUBLST_ROOT (search_B/<cell>_<S>/transients/Run_<label>/; the root is search_B alone, the committed
        # PUBLISH_SUBDIR of the committed ARM B: no other arm's or retired tree, PR #239 review). Its check: RESULT-20261214-TENMIN-GATE-BACKFILL-
        # REPORT-RUN-554-ACCEPTED-310-REFUSED (report only over the 864 attempts: 554 accepted, each reproducing its recorded
        # refusals and pinned by its archived residuals, 554 of 554 passing frozen_gate_population; 310 refused).
        'search:sublst:gate-backfill': ('/lustre/gh/main/phase3/sublst/search_B',),
        # the one-time option B adoption of the published deep searches (R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED; cli.
        # PERHOUR_BACKFILLS: `search --tier deep --stages adopt --adopt-write`): one overlay per published attempt, written once,
        # at search_run.ADOPT_ROOT/<archived attempt name>/ (its temporary sibling there too); the archived attempts are never
        # written. Its check: RESULT-20261215-OPTION-B-ADOPT-REPORT-AT-MERGED-V2-912-ACCEPTED (report only at the
        # merged code: 912 of 912 accepted; 3,317 content tests on the overlays at their final paths, all passing).
        'search:deep:adopt': ('/lustre/gh/main/phase3_collect/p3s5_adopt',),              # search_run.ADOPT_ROOT
        # the per-hour deep search (one night appended onto each cell's published attempt, option B), entered after its
        # scratch first-hour check passed (RESULT-20261215-PERHOUR-DEEP-SEARCH-SCRATCH-FIRST-HOUR-CHECK-PASSED: 36 units of
        # 10h 2026-12-12 appended, 2 refused on gate E5 as designed; G18 29 of 29; the archive gains the night's 72 frames
        # and replaces none): the collect root (search_run.COLLECT_ROOT p3s5_collect_<host>: --out, published_<S>.csv and
        # its lock, the run records; the overlays' ADOPT_ROOT below it is only read, each overlay sha1-checked at every lay),
        # the engine's work root (search_run.PRODUCTION_WORK_ROOT: the flow root and the engine's tmp too), the staged
        # attempts (search_run.PRODUCTION_ATTEMPT_ROOT) and the archive (paths.PHASE3_ARCHIVE_ROOT: the night's new search
        # frames, and the quarantine Run that takes the night's frames an earlier try left when it did not publish) with the
        # records of that quarantine (the manifests of archive.SEARCH_QUARANTINE_RECORDS_DIR, under archive.RECORDS_ROOT):
        # gate G3 asks for both, so no archived frame is replaced by a run that cannot keep it (2026-12-22: the retries of
        # the night 2026-12-12 had replaced 30 frames in place).
        'search:deep:epoch': ('/lustre/gh/main/phase3_collect', '/fast/gh/main/phase3/s2work_p3s5',
                              '/fast/gh/main/phase3/p3s5_staging/attempts', '/lustre/pipeline/exopipe/phase3',
                              '/lustre/gh/main/phase3/archive_ops/frame_quarantine'),
        # the rebase of a per-hour deep chain onto its adopted base (`search --tier deep --rebase-adopted`, cli.
        # PERHOUR_BACKFILLS; lib/search/deep_step.run_rebase), under the same ruling as the per-hour deep search (Gregg
        # 2026-12-14 item (2): "the per-hour 10-minute and deep steps may write under production roots, each step entering
        # only after its check passes"): the per-hour deep search's roots WITHOUT the archive - a rebase never writes the
        # archive (P3_ARCHIVE_WRITE=0; the frames of its re-appended nights must equal the archived ones pixel for pixel,
        # deep_step.rebase_frames), so gate G3 does not ask for it. Its check: the scratch check of 2026-12-19 (every production
        # root read-only; 11h Full I at a47ba65b, 11h Red I, 23h Red I and 23h Red V at 53d5ae6e, each published once into a
        # scratch --out): 28 of 28 frames of the re-appended nights equal their archived copies pixel for pixel; the finals
        # and ledger rows equal the current attempts' except the 6 row-line finals, now row-line rows (conform_check.on_line
        # finds 0 finals on a line), and in 23h Red I the 19 finals (772 ledger rows) of 2026-12-12, a night the original
        # append (2026-12-15T22:44Z) never searched: its wideband member admission did not find the night's wideband I image
        # ("wideband I image not found") and the append still published (deep_step.append_images_missing now refuses that);
        # the image is found now (a rebase searches with the admission and inputs of its own run; the coordinator,
        # 2026-12-19: no replay - additions need no approval).
        'search:deep:rebase': ('/lustre/gh/main/phase3_collect', '/fast/gh/main/phase3/s2work_p3s5',
                               '/fast/gh/main/phase3/p3s5_staging/attempts'),
        # the per-hour deep forced photometry (`photometry --tier deep --run P3S5 --parent-dir pass --epochs ITEM`:
        # stages frames, stage, measure, on the frames of the hour's published search attempts, read only), after its
        # sandbox check on 10h 2026-12-12 with every production root read-only
        # (RESULT-20261222-PR267-BEAM-MAP-CHECK-ON-10H-20261212): the deep run's forced root
        # photometry.OUT_ROOT['deep']/Run_P3S5, whose epoch_<item> is the step's --out (default_out; the frame lists,
        # out/forced_NNN.csv.gz, blank_NNN.csv, frames_NNN.csv, hour_account.csv, _records/photometry and the engine logs).
        # The node-local stage copies go to scratch; a stage root under a production root this key does not open refuses
        # (lib/photometry/steps_deep.stage_write_refusal).
        'photometry:deep:epoch': ('/fast/gh/main/phase3/deep_forced/Run_P3S5',),
        # the closing step before the hour's email (`peelqa --epochs ITEM`, runner.CHAIN_FINALLY): the hour's two measurements
        # from its sky peel solutions, read only. Its check: LST 02h 2026-12-13 into a scratch --out with every production root
        # read-only, 15 of 15 subbands, exit 0, every array of the 30 reductions equal to an independent run of the two tools
        # (PR #320, its review and its difference check, 2026-12-23).
        'peelqa:epoch': ('/lustre/gh/main/phase3/peel_qa',),
        # the launch file of the v2 deep search (lib/archive/quarantine.ALLOW_KEY; `archive quarantine --begin-launch`):
        # archive_quarantine.LAUNCH_EPOCH_FILE alone, under archive.RECORDS_ROOT/frame_quarantine. The per-hour deep search
        # fixes its launch epoch from it before any unit and refuses while it is absent; one launch begins the per-hour era.
        'archive:search_deep': ('/lustre/gh/main/phase3/archive_ops/frame_quarantine',),
        # THE DEEP SWITCH (cli.PERHOUR_BACKFILLS), each command once and whole. First its way back, in the order it is given
        # (the roots: DEEP_WAY_BACK_ROOTS): the served deep run named at an earlier sealed version again. Its check: rehearsed
        # 2026-12-22 on a copy of the run holding every table (code of pull request 321): five switches back, exit 0 in 28 to
        # 41 s, 1,070 of 1,073 tables and journals identical, the other three only longer; killed before and after the pointer
        # moved, the next call finished it and every label was served once.
        'serve:deep:switch-to': DEEP_WAY_BACK_ROOTS['serve:deep:switch-to'],
        # then the former registry entries of the pages that publish retired. Its check: rehearsed on the same copy after each
        # switch back: exit 0 in 2 min 24 s to 3 min 10 s, the same rows on the four pages as before the publish.
        'serve:deep:restore-pages': DEEP_WAY_BACK_ROOTS['serve:deep:restore-pages'],
        # the new search of 09h and 23h, 32 MHz, Stokes I: the roots of 'search:deep:epoch' (its replaced archive frames go
        # into the quarantine first; gate G3 asks for both). Its check: run 2026-12-22 on a scratch copy: 21 min for both
        # cells, 86 of 86 replaced frames in the quarantine with their checksums.
        'search:deep:pulsar-cells': ('/lustre/gh/main/phase3_collect', '/fast/gh/main/phase3/s2work_p3s5',
                                     '/fast/gh/main/phase3/p3s5_staging/attempts', '/lustre/pipeline/exopipe/phase3',
                                     '/lustre/gh/main/phase3/archive_ops/frame_quarantine'),
        # the run's directory becomes its first sealed version: the pointer and the records under the served-run root, the
        # directory moved into the versions' directory, that directory, the writer lock. Its check: rehearsed 2026-12-22 on a
        # copy with every table and 7 percent of the files: 30 min, 26,490 files compared by content, none different, the same
        # rows on the pages.
        'serve:deep:convert': ('/data07/gh/phase3/transients', '/fast/gh/main/phase3/Run_P3S5', DEEP_VERSIONS, DEEP_WRITER_LOCK),
        # the pass over the whole run: the work directory and the writer lock, never a sealed version; before the conversion
        # its --out is the run's plain directory, which this key does not open. Its check: the trial of 2026-12-29 on LST 10h
        # (38 published attempts, 21,004 detections, its --out in scratch): every stage to the fork ended done or without
        # input, exit 0
        'catalog:deep:rejudge': (DEEP_WORK, DEEP_WRITER_LOCK),
        # its forced photometry, the same two. Its check: the trial of 2026-12-29 on LST 10h: exit 0 in 79 s
        'forced:deep:rejudge': (DEEP_WORK, DEEP_WRITER_LOCK),
        # the catalog stages that read the forced fluxes, the same two. Its check: the trial of 2026-12-29 on LST 10h: exit 0
        # in 39 s
        'catalog:deep:union': (DEEP_WORK, DEEP_WRITER_LOCK),
        # the pages of the pass, in the work directory; the records and the lease under the served-run root. Its check: the
        # trial of 2026-12-29 on LST 10h, this form on a converted copy: both Stokes V sets built (100 pages); of Stokes I 17
        # of 120 broad-band pages were built, no sub-band page, so the page index was not merged
        'pages:deep:rebuild': ('/data07/gh/phase3/transients', DEEP_WORK, DEEP_WRITER_LOCK),
        # one new night on the served pages, after the per-hour deep catalog appended it (AFTER THE PASS: the steps refuse
        # while the served version is not one of a finished pass over all nights): the forced fluxes in the night's directory
        # (_nights/<LST>/<date>); the pages of the added nights beside the pass's own (_per_hour/pages), whose tables no
        # per-hour step writes; the version that holds both, sealed and served. Their check: tests/test_deep_added_nights.py
        # and the trial of 2026-12-29 on a reduced all-nights state of LST 10h (31 nights), 10h_2026-12-10 and 10h_2026-12-12
        # added: 393 served detections became 425 and 442, none gone, no verdict changed; a second run changed no table; killed
        # at 12 places and run again, the same tables and pages; excluded cell-nights left with that reason. The page server,
        # its registration and its verification were stand-ins
        'forced:deep:epoch': (DEEP_WORK, DEEP_WRITER_LOCK),
        'pages:deep:epoch': (DEEP_WORK, DEEP_WRITER_LOCK),
        'serve:deep:epoch': ('/data07/gh/phase3/transients', DEEP_VERSIONS, DEEP_WRITER_LOCK, '/lustre/gh/main/phase3/serve'),
        # the new version sealed and served: the pointer, the records and the review hub under the served-run root, the
        # versions' directory, the writer lock, the two-port registry. Its check: the rehearsal of 2026-12-22 on a copy of the
        # run with every table and 7 percent of its files: five publishes, exit 0; the dry form again on 2026-12-29 on a
        # converted copy of the trial of LST 10h
        'serve:deep:switch': ('/data07/gh/phase3/transients', DEEP_VERSIONS, DEEP_WRITER_LOCK, '/lustre/gh/main/phase3/serve'),
    }
    # Exact FILES under paths.OPS_ROOT that a key of PRODUCTION_WRITES_ALLOWED may write (CFG.writes_allowed): the one opening
    # of paths.OPS_ROOT, matched by equality (a named directory, or a file below a named path, opens nothing; paths.CLV15_ROOT,
    # paths.DATA_DECISIONS and paths.FIX_LEDGER never). Protected; an injected run empties it (core/injected).
    PRODUCTION_WRITES_ALLOWED_OPS_FILES = {
        'frames:sublst:epoch': ('/lustre/gh/main/exopipe_ops/sublst_nonmember_nights.txt',),   # the night's line (L-1..L-6)
        # the frozen state's rebuild and table filter append to each LST's production chain log (lib/catalog/tier_sublst
        # Ctx.chain_log, chain_log_refusal): sublst_catalog_chain_<SFX>.log, SFX '<LST>_B', and 'B' for 19h
        # (catalog_sublst.SFX_19H_LEGACY)
        'catalog:sublst:rebuild': tuple(f'/lustre/gh/main/exopipe_ops/sublst_catalog_chain_{x}.log'
                                        for x in [f'{h:02d}h_B' for h in range(24) if h != 19] + ['B']),
        'catalog:sublst:tablefilter': tuple(f'/lustre/gh/main/exopipe_ops/sublst_catalog_chain_{x}.log'
                                            for x in [f'{h:02d}h_B' for h in range(24) if h != 19] + ['B']),
    }
    # PER-HOUR PUBLISH ALLOWANCE (RULED: R-GREGG-20261214-PERHOUR-SIZE-RULE-EXTENSION-AND-PUBLISH-ALLOWANCE-APPROVED; Gregg
    # 2026-12-14 "Both approved"): "the per-hour 10-minute and deep steps may write under production roots, each step only
    # once its check (parity / scratch first-hour test) passes". A step command of the per-hour chain runner.CHAINS['epoch']
    # carries the allowance key '<step>:<tier>:epoch' (cli._perhour_key: the command as the chain runs it, --epochs given; no
    # key for the 10-second tier, a --parity or an injected run, `run` or `drive`), and every production-root guard of the
    # per-hour 10-minute and deep steps asks CFG.run_writes_allowed(path) - the flag, or that key's roots here. ENTERED:
    # 'frames:sublst:epoch' and 'flow:sublst:epoch' (2026-12-14, their scratch first-hour check passed), 'search:sublst:epoch'
    # (2026-12-14, its scratch first-hour check passed: 34 of the 36 units of 10h_2026-12-12 appended, 2 refused as
    # designed); 'masters:deep:epoch' and 'flow:deep:epoch' (2026-12-14, the deep admission's scratch first-hour check
    # passed: 18 cells admitted) with the build-statistics backfill key 'masters:deep:build-stats'; the backfill key of the
    # provisional masters' identity records 'masters:deep:provisional-identity' (2026-12-22, its sandbox check on the 456
    # cells passed); the 10-minute
    # gate-population backfill key 'search:sublst:gate-backfill' (2026-12-14); the option B adoption key 'search:deep:adopt'
    # (2026-12-15, its report-only check at the merged code passed: 912 of 912 accepted); 'search:deep:epoch' with the launch
    # key 'archive:search_deep' (2026-12-15, the per-hour deep search's scratch first-hour check passed);
    # the sub-LST pages' re-place key 'pages:sublst:replace' (2026-12-17, refactor chat, with the guards of its place
    # stage); 'catalog:sublst:epoch' (2026-12-17, its scratch first-hour check passed, every production root read-only);
    # 'pages:sublst:epoch' (2026-12-17, its scratch check with every production root read-only); the rebase key
    # 'search:deep:rebase' (the pull request that added it, its scratch check of 2026-12-19, with its entry above);
    # 'photometry:deep:epoch' (its sandbox check, RESULT-20261222-PR267-BEAM-MAP-CHECK-ON-10H-20261212);
    # 'peelqa:epoch' (2026-12-23, its scratch check on LST 02h 2026-12-13, with its entry above);
    # each other key enters in a pull request citing its passed check.
    # Planned keys and the roots each will need (the map of the pull request that added this block; every entry
    # ENTERS AFTER ITS CHECK):
    #   deep tier (/data07/gh/phase3/transients/Run_P3S5 is a link to /fast/gh/main/phase3/Run_P3S5: a guard resolves
    #   it; serve --tier deep --stages convert moves that directory to its work directory W =
    #   /fast/gh/main/phase3/Run_P3S5.versions/work/Run_P3S5 and makes the link a pointer to a version: the deep writers
    #   write W, versions.writable, never the old real path)
    #   'masters:deep:epoch'    /data07/gh/phase3/coadd_sb (paths.COADD_SB_ROOT: <cell>/admit, <cell>/subtracted,
    #                           <cell>/coadd_final of each admitted cell) + the masters generation root of the host
    #                           (/fast/gh/main/phase3/rebuild_20261007 or site MASTERS_GEN_ROOT: --out, the run records);
    #                           the install lock under OPS_ROOT exists and is only flocked (no OPS file entry)
    #                                                                                                 ENTERED 2026-12-14
    #   'flow:deep:epoch'       the masters generation root (--out: _records/flow, .gpu_lock) + /data07/gh/phase3/coadd_sb
    #                           (<cell>/admit/flow: the night's flow products; guarded in lib/flow/steps_deep.run_admit)
    #                                                                                                 ENTERED 2026-12-14
    #   'search:deep:epoch'     /lustre/gh/main/phase3_collect (search_run.COLLECT_ROOT, --out: published_<S>.csv),
    #                           /fast/gh/main/phase3/s2work_p3s5 (search_run.PRODUCTION_WORK_ROOT),
    #                           /fast/gh/main/phase3/p3s5_staging/attempts (search_run.PRODUCTION_ATTEMPT_ROOT),
    #                           /lustre/pipeline/exopipe/phase3 (paths.PHASE3_ARCHIVE_ROOT: the archived frames),
    #                           /lustre/gh/main/phase3/archive_ops/frame_quarantine (the manifests of the frames it moves out)
    #                                                                                                 ENTERED 2026-12-15
    #   'photometry:deep:epoch' /fast/gh/main/phase3/deep_forced/Run_P3S5 (epoch_<item>, --out)
    #                                          ENTERED (RESULT-20261222-PR267-BEAM-MAP-CHECK-ON-10H-20261212)
    #   'catalog:deep:epoch'    W (_nights/<LST>/<date> --out, _per_hour/nights.csv, the grouping state,
    #                           commit_pending.json)                                              enters after its check
    #   'forced:deep:epoch'     W (--out) + its writer lock
    #                           /fast/gh/main/phase3/.Run_P3S5.versions.writer.lock                 ENTERED AFTER THE PASS
    #   'pages:deep:epoch'      W (_per_hour/pages/Run_P3S5: the added nights' tables and pages, their records and
    #                           lease) + its writer lock                                             ENTERED AFTER THE PASS
    #   'serve:deep:epoch'      /data07/gh/phase3/transients (--out: _records/serve; review_hub), W and its versions
    #                           (served through the pointer) + its writer lock, /lustre/gh/main/phase3/serve
    #                           (serve.TWO_PORT_DIR: the two-port registry)                          ENTERED AFTER THE PASS
    #   the deep switch (cli.PERHOUR_BACKFILLS, whole commands, once; V = /fast/gh/main/phase3/Run_P3S5.versions, W as above)
    #   'serve:deep:convert'    /data07/gh/phase3/transients (--out: _records/serve, the pointer Run_P3S5 and its temporary
    #                           name), /fast/gh/main/phase3/Run_P3S5 (moved into W), V, its writer lock
    #                           /fast/gh/main/phase3/.Run_P3S5.versions.writer.lock                      ENTERED 2026-12-29
    #   'catalog:deep:rejudge', 'forced:deep:rejudge', 'catalog:deep:union'
    #                           W (--out) + its writer lock                                               ENTERED 2026-12-29
    #   'pages:deep:rebuild'    /data07/gh/phase3/transients (--out: _records/pages, the lease) + W + its writer lock
    #                                                                                                     ENTERED 2026-12-29
    #   'serve:deep:switch'     /data07/gh/phase3/transients (--out: _records/serve, the pointer; review_hub), V (W, the
    #                           sealed versions, the journals' store, the coalescing slot) + its writer lock,
    #                           /lustre/gh/main/phase3/serve (serve.TWO_PORT_DIR)                         ENTERED 2026-12-29
    #   'serve:deep:switch-to'  /data07/gh/phase3/transients (--out, the pointer), V                      ENTERED 2026-12-29
    #   'serve:deep:restore-pages'  /data07/gh/phase3/transients (--out), /lustre/gh/main/phase3/serve (serve.TWO_PORT_DIR)
    #                                                                                                     ENTERED 2026-12-29
    #                           These two are the way back of a deep publish (DEEP_WAY_BACK_ROOTS): they enter no later than
    #                           the first of 'serve:deep:switch', 'serve:deep:epoch' and 'pages:deep:epoch'
    #                           (check_way_back: the configuration does not load otherwise)
    #   'search:deep:pulsar-cells'  the five roots of 'search:deep:epoch': the archive (a new search replaces the archived
    #                           frames of the cells' nights) and the records of the quarantine that takes those frames first
    #                           (gate G3 refuses without both)                                           ENTERED 2026-12-29
    #   10-minute tier
    #   'frames:sublst:epoch'   /lustre/gh/main/phase3/sublst (paths.SUBLST_ROOT: <LST>/<LST>_<night>/ stacks, arm-A residuals,
    #                           <LST>_x2/ wideband, the tree entry, _records/, _plans/) + OPS file
    #                           /lustre/gh/main/exopipe_ops/sublst_nonmember_nights.txt (the night's line, rules L-1..L-6,
    #                           Gregg's option A; nonmember-list stage only)                         enters after its check
    #   'flow:sublst:epoch'     /lustre/gh/main/phase3/sublst (<LST>_x2/ refined residuals of the night, _records/)
    #                                                                                                 enters after its check
    #   'search:sublst:epoch'   /lustre/gh/main/phase3/sublst (search_B/<cell>_<S>/: the published cell, appended in place,
    #                           _superseded/ backups, _records/)                                     ENTERED 2026-12-14
    #                           Also writes, not through a guard: its node-memory and cell leases under
    #                           <runner.JOBS_ROOT>/_leases (search_sublst.LEASE_ROOT '' -> /lustre/gh/main/exopipe_ops/
    #                           jobs/_leases; tier_sublst.lease_root), the runner's record area. Not moved: the cell lease
    #                           is the mutex between every searcher of a cell, so all would have to move at once.
    #   'catalog:sublst:epoch'  /data07/gh/phase3/transients/sublst_nights (the night directory, --out),
    #                           /data07/gh/phase3/transients/grouping_sublst (the 10-minute grouping and its lock),
    #                           /fast/gh/main/phase3/sublst_heavy.lock (the node's heavy-stage lock)  ENTERED 2026-12-17
    #   'catalog:sublst:audit'  the same three (lib/catalog/audit_sublst.py, on demand, no chain step): _audit/<id>/ and
    #                           _superseded/ beside the night directories, the links at the old nights' paths, the
    #                           regrouping and its records in the served grouping                    enters after its check
    #   'catalog:sublst:allnights'  the 10-minute switch's all-nights rebuild of one re-searched LST, preflight..veto in
    #                           place (cli.PERHOUR_BACKFILLS; docs/specs/tenmin_switch.md): /fast/gh/main/phase3/
    #                           sublst_catalogs (catalog_sublst.CAT_ROOT: --out catalog_<SFX>, collect_<SFX>, state_<SFX>),
    #                           /fast/gh/main/phase3/sublst_heavy.lock, /fast/gh/main/phase3/sublst_pertie_scratch (the
    #                           window tie's own scratch default, sublst_pertie.py:452/:850; unguarded: listed so the
    #                           allowance names every production path the key writes) + OPS files sublst_catalog_chain_
    #                           <SFX>.log and sublst_parentcheck_<LST>.txt of each LST (exact; chain_log_refusal,
    #                           pcheck_refusal). The catalog directory only from absent (allnights_out_refusal)
    #                                                                       enters after its check (a sandbox run, the spec)
    #   'catalog:sublst:place'  the switch's placing of a finished staged build in the same three directories, by copy (cli.
    #                           PERHOUR_BACKFILLS; lib/catalog/place_staged): /fast/gh/main/phase3/sublst_catalogs
    #                           (catalog_/collect_/state_<SFX>, each only from absent, and --out _placing/<SFX>, the journal
    #                           and the copy until it is renamed). The heavy-stage lock is opened, never created
    #                                                                       enters after its check (a sandbox run, the spec)
    #   'catalog:sublst:omit-splice'  the switch's re-rate of the re-searched LSTs, every other row carried (cli.
    #                           PERHOUR_BACKFILLS; lib/catalog/deep_omission.splice_tenmin): /data07/gh/phase3/transients/
    #                           deep_omission_sublst_B_switch (--out, deep_omission.default_out; its cache/ and rerated/
    #                           inside). Never over a finished splice    enters after its check (a sandbox run, the spec)
    #   'catalog:sublst:regroup'  the switch's regroup of the tier-wide grouping on the splice table (cli.PERHOUR_BACKFILLS;
    #                           lib/catalog/grouping_stage.regroup_key_refusal): /data07/gh/phase3/transients/grouping_sublst
    #                           (--out, grouping_stage.default_out: its tables, state, records and the items' lock). Every
    #                           input exactly the present grouping's, the all-nights directories every LST's catalog
    #                           directory                                enters after its check (a sandbox run, the spec)
    #   'search:sublst:promote'  the switch's promotion of the 324 re-searched cells (cli.PERHOUR_BACKFILLS; lib/search/
    #                           sublst_switch, --out paths.SUBLST_ROOT exactly): /lustre/gh/main/phase3/sublst (search_B/<cell>
    #                           renamed, _quarantine/<search_sublst.SWITCH_RUN>/ with its manifests, _records/search),
    #                           /fast/gh/main/phase3/sublst_catalogs (catalog_/collect_/state_<SFX> of the nine LSTs renamed
    #                           out) and /fast/gh/main/phase3/_quarantine/<SWITCH_RUN> (search_sublst.SWITCH_CAT_QUARANTINE),
    #                           /data07/gh/phase3/transients (sublst_nights: the 23h night copies and the night set aside;
    #                           the census's re-pointed links in Run_SLST*, sublst_nights, _sublst_pages_night) and
    #                           /fast/gh/main/phase3/sublst_pages (re-pointed links); the research root is only read and
    #                           emptied of the cells it promotes                 enters after its check (a sandbox run, the spec)
    #   'pages:sublst:epoch'    /fast/gh/main/phase3/sublst_pages (pages.PRODUCTION_OUT['sublst'], --out) and,
    #                           in the place target's local directory /data07/gh/phase3/transients,
    #                           Run_SLST<hh>B and Run_SLST<hh>B.versions (00h..23h) and
    #                           Run_SLSTB.versions/.coalesce (_PAGES_SUBLST_ROOTS, as the entered re-place key
    #                           'pages:sublst:replace')                                          ENTERED 2026-12-17
    #                           + /data07/gh/phase3/transients/_sublst_pages_night (pages_sublst.NIGHT_OUT: the
    #                           night's page runs and staged views, Fix A)          enters after its clone check
    #   'serve:sublst:replace'  the 10-minute switch's cumulative serve in its two commands, every LST (cli.PERHOUR_BACKFILLS,
    #                           BACKFILL_MORE_FORMS): _SERVE_SUBLST_ROOTS, exactly what the run writes, each guarded where it
    #                           is written (G23): the records <T>/_records/serve, T = /data07/gh/phase3/transients (--out is
    #                           <T>, admitted through serve.keyed_out_writes, never <T> itself); the pointer <T>/Run_SLSTB
    #                           (the legacy run adopted before the first switch), <T>/Run_SLSTB.versions (versions, locks,
    #                           the owed catch-up, the pointer log, holds, the coalescing slot), <T>/Run_SLSTB.build and the
    #                           build lock; the review hub's registry.json, index.html and .registry.lock; the two-port
    #                           registry's three files in /lustre/gh/main/phase3/serve (the four pages; the pinned samples
    #                           p9413 / p9414 re-registered at the adopted version); serve.SUBLST_SCINT_CACHE. Temporary
    #                           files lie beside each. Never the LST runs (the build's reader hold on each of their versions
    #                           is a lease no guard checks), review_lists, pinned_pages.json, the grouping or the frames; the
    #                           TESS orbit table is read with --no-refresh. + OPS file /lustre/gh/main/exopipe_ops/
    #                           sublst_cumulative.log (production's merge log)
    #                                                                     enters with 'serve:sublst:switch-to', on Gregg's answers
    #   'serve:sublst:switch-to'  its way back, `serve --tier sublst --switch-to <version>`: _SERVE_SUBLST_BACK_ROOTS, four of
    #                           those roots; enters no later than the first key that publishes the cumulative
    #                           (SUBLST_PUBLISH_KEYS; check_way_back: the configuration does not load otherwise)
    #   'serve:sublst:epoch'    the per-hour chain's cumulative serve: _SERVE_SUBLST_ROOTS and the same OPS file
    #                           enters after 'pages:sublst:epoch', with its check and beside 'serve:sublst:switch-to'
    #   the closing step before the hour's email (runner.CHAIN_FINALLY; it has no tier)
    #   'peelqa:epoch'          /lustre/gh/main/phase3/peel_qa (paths.PEEL_QA_ROOT: --out; <LST>/<date>/ the reductions, the
    #                           hour's products and its record, _records/)                            ENTERED 2026-12-23
    #   the last step of the chain, not covered by the ruling of 2026-12-14
    #   'archive:epoch'         `archive push --epochs` (cli._allow_key; the push's own gate G2 asks for the same key):
    #                           /lustre/pipeline/exopipe/phase3, the archive, and the records /lustre/gh/main/phase3/archive_ops
    #                                                                                                  needs Gregg's ruling
    #   the front end of the driver, Phase 1 and 2 of an hour (core/front.py), before the chain; not covered by that ruling either
    #   'front:epoch'           _FRONT_ROOTS: the Phase 1 and Phase 2 trees, Phase 2's working folder on each node, and the
    #                           copies for the Jovian processing. Until it is entered every hour of the front end goes to the
    #                           test roots, and the keyed steps of its Phase 3 chain refuse it: a run with a key takes no other
    #                           Phase 1 or 2 root than the configured one                               needs Gregg's ruling
    #   No key: the 10-second tier (not covered by the ruling), every whole-cell, --parity or injected run.
    # Config keys ('section.KEY') whose values are PINNED inputs - frozen, checksummed inputs a ruling names (e.g. a
    # frozen master tree, a tier-rule pin). They are protected like the keys in PROTECTED (DESIGN 11.4, 11.6).
    PINNED_INPUTS = ()
    VALIDATE = {'PRODUCTION_WRITES_ALLOWED': check_way_back}   # a publish key only with its way back
    # Canonical shared roots used by several steps (one name each - steps reference these, never their own copy).
    # Production roots of TODAY (no renames in the refactor window).
    COADD_SB_ROOT = '/data07/gh/phase3/coadd_sb'                 # deep working tree <LST>_<scope>/{coadd_final,subtracted,flow}
    TRANSIENTS_ROOT = '/data07/gh/phase3/transients'             # deep / sub-LST run dirs Run_<label>/
    ARCHIVE_RUN = 'Run_20260909_000000'                          # current Phase 3 archive generation under PHASE3_ARCHIVE_ROOT
    SUBLST_ROOT = '/lustre/gh/main/phase3/sublst'                # sub-LST products (coadd, stacks, search_B, code_frozen)
    PEEL_QA_ROOT = '/lustre/gh/main/phase3/peel_qa'              # peelqa: <LST>/<date>/ the hour's products and its reductions
    SNAPSHOT_FLEET_OUT = '/lustre/gh/main/exopipe_ops/snapshot_fleet_out'   # snapshot per-cell outputs (production)
    SNAPSHOT_FLOW_ROOT = '/lustre/pipeline/exopipe/phase3/snapshot_flow'
    SNAPSHOT_CUBES_ROOT = '/lustre/pipeline/exopipe/phase3/snapshot_cubes'
    SNAPSHOT_REVIEW_ROOT = '/data07/gh/phase3/snapshot_search/review'       # served snapshot runs (Run_SNAP*)
    OPS_ROOT = '/lustre/gh/main/exopipe_ops'                     # job records, state files (not products)
    CLV15_ROOT = '/lustre/gh/main/clv15'
    # Deep parent-catalog unions: one PyBDSF source list (master_R075_<LST>_<scope>.gaul.csv + its .gen.json naming the Master
    # md5) per deep cell, for all 456 cells (FINDING-20261118-PARENT-UNION-OTHER-STEPS-AND-NO-MANIFEST). PARENT_UNION is THE
    # CURRENT union: every step key whose value is None reads it (hybrid_recon.CATALOGS, mosaic_content.PARENTS), and the binding
    # mirror catalog.DEEP_PARENT_DIR_DEFAULT names it. The 11-18 union was rebuilt on the Release 1 Masters (456/456 cells
    # current, RESULT-20261118-DEEP-PARENT-UNION-REFRESH). A parity run pins another union on the step's own key where that key
    # is not protected (mosaic_content.PARENTS, masters_striation.PARENTS: --set; hybrid_recon.CATALOGS is protected).
    PARENT_UNION = '/lustre/gh/main/phase3/deep_parent_catalogs_union_20261118T0130'
    # The 2026-10-14 union (stale on 47 of 456 cells after the Release 1 Master rebuilds). Still named by the keys that mirror
    # production scripts which list it (catalog.DEEP_PARENT_CANDIDATES, calibrate_bright_parent.PARENT_UNION_SOURCES: the
    # candidate sources of p3s5_parent_union.py, md5-matched per cell) and read by masters_striation.PARENTS (production
    # striation_restore.py's default) until Gregg rules which union the striation step reads.
    PARENT_UNION_20261014 = '/lustre/gh/main/phase3/deep_parent_catalogs_union_20261014T0203'
    # The digest gate (core/manifest.verify_union): a union directory is read only when the md5 of its MANIFEST.md5 is one of
    # these pins and every file it reads matches its MANIFEST.md5 line (the directory holding exactly the listed files, besides
    # MANIFEST.md5 and MASTER_MD5_DATA.tsv). Keyed by the union's directory name; a copy elsewhere with the same manifest passes.
    #   20261014T0203: its own MANIFEST.md5 of 2026-10-17 (912 files).
    #   20261118T0130: MANIFEST.md5 written 2026-11-24 by the refactor chat (912 files, 3,344,197,287 bytes, md5sum format,
    #                  names sorted); until it is placed in the directory the gate refuses every read of that union.
    PARENT_UNION_MANIFEST_MD5 = {'deep_parent_catalogs_union_20261014T0203': 'de43d6d18602071e3042fbdcbf7d842a',
                                 'deep_parent_catalogs_union_20261118T0130': '456c62706d4a773bbe9704f6d59ea330'}


# Keys no --set / --config can change (DESIGN 11.4; critique_rulings 4.1): the exclusion file and every exclusion rule
# parameter, the ruling ledger, the production-root guard, the list of pinned inputs (and, through it, each pinned
# input) and the Phase-1 run-pin file. 'section.*' protects a whole section. Change them in this file, by a commit.
PROTECTED = ('paths.DATA_DECISIONS', 'paths.FIX_LEDGER', 'paths.PRODUCTION_WRITES', 'paths.PRODUCTION_WRITES_ALLOWED',
             'paths.PRODUCTION_WRITES_ALLOWED_OPS_FILES', 'paths.PRODUCTION_ROOTS',
             'paths.PINNED_INPUTS', 'paths.PHASE1_RUN_PINS', 'paths.SNAPSHOT_GPU_FRAME_CELLS',
             'paths.SNAPSHOT_GPU_FRAME_ROOT', 'exclusions.*',
             # the parent-catalog unions and their digest pins (a step pins another union on its own key, e.g. a parity run)
             'paths.PARENT_UNION', 'paths.PARENT_UNION_20261014', 'paths.PARENT_UNION_MANIFEST_MD5')


class exclusions(_Section):
    """Exclusion rule parameters (core/exclusions.py is the only reader of data_decisions.csv)."""
    SUBBAND_ONLY = ('18MHz',)      # subbands whose exclusion does NOT propagate to their band (Gregg 2026-06-29)
    PERBAND_TAG = '[PERBAND]'      # reason tag of a per-image row: excludes only its own scope (Gregg 2026-08-26)
    # Scopes of a read (core/exclusions.py; production coadd_full_pipeline.EXCLUSION_SCOPES, exopipe a8b56d3): None = the
    # default (the co-adds, the deep tier, every reader that names no scope); 'snapshot' = the snapshot (10-s, 1-minute) and
    # sub-LST (10-minute) tiers on Phase 1 frames; 'snapshot-gpu' = those tiers on the observatory GPU pipeline's frames.
    SCOPES = (None, 'snapshot', 'snapshot-gpu')
    # reason tag of a snapshot-tier-only row (DECIDED-20261113-SNAPSHOT-OPEN-ITEMS-LOWSKY-CONFORMANCE-17H22H: the 10-s frames of
    # the cell-band lost the sky while its deep night image is healthy): skipped by the default scope, honored by 'snapshot'
    # and 'snapshot-gpu' (production SNAPSHOT_ONLY_EXCLUDE_TAG)
    SNAPSHOT_ONLY_TAG = '[SNAPSHOT-TIERS-ONLY'
    # reason tag of a row the snapshot tiers re-admit on the GPU pipeline's frames (R-GREGG-20261110-PEELING-READMIT-GPU-
    # SNAPSHOT-ONLY-OWN-CLEAN-CELLS-KEEP-OWN-FRAMES): skipped by 'snapshot-gpu' only (production SNAPSHOT_GPU_READMIT_TAG)
    GPU_READMIT_TAG = '[SNAPSHOT-GPU-READMITTED'
    # tiers whose readers read the snapshot scopes per night (core/exclusions.for_tier: 'snapshot-gpu' on a GPU-frame cell,
    # 'snapshot' on every other night); the deep tier reads the default
    SNAPSHOT_SCOPE_TIERS = ('snapshot', 'sublst', '10s', '1min', '10min')
    # reason text of a do-not-delete row (Gregg's rows "ionospheric vortex event; do not delete (Gregg 2026-06-28)": 255 rows,
    # 17 LST-hour cells on 2026-11-25): its cell's raw visibilities are never deleted (core/exclusions.do_not_delete_cells;
    # lib/retention/protect.py). data_decisions.csv has no structured column or bracket tag for it, so the reason is matched
    # as free text: case-insensitive, with hyphens, underscores and runs of white space read as one space, any verdict
    DO_NOT_DELETE_TEXT = 'do not delete'
    # FAIL CLOSED on other wording: a row with a field that matches this (case-insensitive, on the same normalized text) but
    # no field with DO_NOT_DELETE_TEXT refuses the do-not-delete read, naming its line (it may mean to protect raw data in
    # words the gate does not read). Plain 'keep' is neither: it is the readmission verdict. On 2026-11-25 no row of the live
    # file matches (its 255 deletion-related rows all say "do not delete")
    DO_NOT_DELETE_SUSPECT_RE = r"delet|keep raw|retain|preserv|don['\u2019`]t"


class astrometry(_Section):
    """Position-uncertainty model (core/astrometry.py; COADD_ASTROMETRIC_ERROR.md 2026-07-07/08, ratified)."""
    # per-axis systematic scatter (arcmin) by elevation bin (deg) and band class (S3, scaled to the S2b per-axis MAD)
    SYS_ARCMIN = {(75, 90): {'Red': 1.9, 'Green': 1.3, 'Blue': 1.0},
                  (60, 75): {'Red': 1.9, 'Green': 1.4, 'Blue': 1.1},
                  (45, 60): {'Red': 2.2, 'Green': 1.5, 'Blue': 1.1},
                  (0, 45): {'Red': 2.6, 'Green': 1.9, 'Blue': 1.4}}
    SYS_SCALE = {('V', 'Red'): 1.5}      # class scale of the systematic (build_source_catalogs_v3.SYS_SCALE)
    STAT_COEFF = 0.42                    # statistical error = STAT_COEFF x beam FWHM / S/N, per axis (S3b)
    # Association criterion (exopipe_ops/build_source_catalogs_v3.K_ASSOC, whose comment follows verbatim; multiples_fork
    # parses the value out of that file's source text today - this is the value it reads):
    # ---- association criterion (Gregg 2026-09-05, R-ASSOCIATION-RADIUS-QUADRATURE):
    # two detections/sources associate when their separation is below
    #   K_ASSOC x sqrt(stat_i^2 + sys_i^2 + stat_j^2 + sys_j^2)
    # stat = 0.42 x beam FWHM / SNR per detection (SNR floored at 5; _stat_as), sys = the detection's
    # systematic astrometric error measured from the data (below), K_ASSOC = 3.034 =
    # the 99th percentile of the Rayleigh distribution of a 2-D Gaussian offset.
    # No per-band operating radius, no floor, no cap. A source with N detections
    # carries stat = sqrt(sum w^2 stat^2) / sum w with w = 1/(stat^2 + sys^2) per detection, and the systematic
    # averaged down with the same weights (2026-09-27: this comment said w = SNR^2 and 'its band's sys'; code is inverse variance).
    K_ASSOC = 3.034                      # dimensionless multiplier of the quadrature sum (99th percentile, Rayleigh)
    # B-32 (a), Gregg 2026-10-13: ONE localization estimator and ONE error source in every tier - applied to the in-place
    # exopipe_ops/source_localization.py by the import wrap (core/wrap.py, lib/catalog/wraps/source_localization.py)
    LOC_ESTIMATOR = 'ivw-sandwich'       # the inverse-variance mean with the sandwich error sqrt(w^T V w), a non-positive
                                         # variance refuses; 'production' = GLS (inv / pinv) outside the 10-minute tier
    LOC_ERROR_SOURCE = 'fitted'          # each detection's fitted statistical error (det_stat_err_arcsec), per detection the
                                         # fitted row over a fork-tier row, none -> refuse; 'production' = first row seen, else
                                         # 0.42 x beam / SNR. Served Run_P3S5 2026-10-14 07:50: every singles detection
                                         # carries it, the multiples-fork tiers none - 52% of identities would refuse
                                         # (plan/wave2/B32_DESIGN.md; Gregg to choose: DECISIONS_PENDING C.8b)
    RULED = {'K_ASSOC': 'R-ASSOCIATION-RADIUS-QUADRATURE', 'LOC_ESTIMATOR': 'R-GREGG-20261013-REFACTOR-SHEET-DADMIT-B01-B02-B03-B05-B30-B32', 'LOC_ERROR_SOURCE': 'R-GREGG-20261013-REFACTOR-SHEET-DADMIT-B01-B02-B03-B05-B30-B32'}


class fitting(_Section):
    """Source fits shared by search, catalog and forced in every tier (core/fitting.py). CLAUDE.md 5 (Gregg 2026-10-04):
    Gaussian fit (free size and shape) at or above GAUSS_SNR; below, a template fit (empirical beam fixed, amplitude and
    position free); positions carry their errors."""
    GAUSS_SNR = 7.0                      # sigma; Gaussian at or above, template below (CLAUDE.md 5)
    RADIO_SNR_FLOOR = 4.0                # sigma; radio positions computed at |S/N| >= this (deep_forced_radio)
    # Template error scale K (68th percentile of |error| x S/N / FWHM per beam axis), (major, minor), per tier and Stokes:
    # deep: re-measured 2026-10-13 with the fixed (WCS-oriented) template and an un-mirrored axis projection, same plan,
    # frames and seeds (exopipe_ops 554b721; D5 approved, RULINGS-GREGG-20261013B-MIRROR-EXCLUSIONS-ALL-APPROVED);
    # superseded: I 0.520/0.510 (ratified 2026-10-11), V 0.575/0.531 (adopted 2026-10-11) - measured with the mirrored beam
    K_TEMPLATE = {('deep', 'I'): (0.542, 0.500),
                  ('deep', 'V'): (0.572, 0.551),
                  # sub-LST: re-measured after the mirror fix (exopipe_ops ac2d267; injection errors projected on the true
                  # beam axes, 5370179); superseded I 0.476/0.423, V 0.658/0.499 (measured with the mirrored template)
                  ('sublst', 'I'): (0.464, 0.450),
                  ('sublst', 'V'): (0.599, 0.602)}
    # snapshot tier: the template module's own K, re-measured with the template no longer mirrored (clv15 a715a1b,
    # phase3_template_fit.py:42; 97,200 trials): major 0.683 (0.639 at >= 69 MHz), minor 0.737; superseded 0.60/0.81/0.86
    K_SNAPSHOT = (0.683, 0.737)
    K_SNAPSHOT_MAJOR_HIGH = 0.639
    K_SNAPSHOT_HIGH_MHZ = 69.0
    TEMPLATE_WIN_BEAMS = 0.8             # fit window radius, x FWHM(major)
    TEMPLATE_MAX_SHIFT_BEAMS = 0.5       # bound on the shift from the peak start, x FWHM(major)
    TEMPLATE_SEARCH_BEAMS = 1.0          # peak start sought within this radius of the given position, x FWHM(major)
    # Orientation of the template beam in pixel space. 'legacy-mirrored' reproduces the production template fit, whose
    # beam is the mirror image of the header beam (pixel +x taken as east although CDELT1 < 0; refactor finding D5,
    # 2026-10-13, put to Gregg by both chats). 'wcs' is the corrected beam; switching needs Gregg's ruling and a
    # re-measured K for every tier.
    TEMPLATE_BEAM_ORIENTATION = 'wcs'    # D5 approved 2026-10-13 04:20 UTC; production clv15 44f0155. Parity against products
                                         # made before 04:20 UTC sets fitting.TEMPLATE_BEAM_ORIENTATION=legacy-mirrored
                                         # (and the superseded K) into its non-production --out.
    RULED = {'GAUSS_SNR': 'RULING-TEMPLATE-FIT-BELOW-7-SIGMA',
             'K_TEMPLATE': ('RULINGS-GREGG-20261013B-MIRROR-EXCLUSIONS-ALL-APPROVED',
                            'R-GREGG-20261013-TENMIN-TEMPLATE-K-MEASURED'),
             'TEMPLATE_BEAM_ORIENTATION': 'RULINGS-GREGG-20261013B-MIRROR-EXCLUSIONS-ALL-APPROVED'}


class fallbacks(_Section):
    """B-30 (a), Gregg 2026-10-13: no silent fallbacks (core/fallback.py). One key per fallback site - a place where code
    substituted a default for missing, unreadable or degenerate input and carried on: 'refuse' (ruled) = the site refuses,
    naming itself and its input; 'fallback' (production) = production behaviour, counted in the unit record (field
    `fallbacks`). exopipe/phase3/parity/production_20261013.cfg sets every key to 'fallback'. One section for every step
    (a site in shared code - coadd.get_midpoint_time - serves several), so it is in every step's resume hash."""
    # an image with no DATE-OBS / DATE-BEG / MJD-OBS and no YYYYMMDD_HHMMSS in its name gets 2025-01-01T00:00 UTC
    # (lib/masters/coadd.py get_midpoint_time = coadd_full_pipeline.py:187-203: masters build epochs, search identification)
    IMAGE_TIME_FALLBACK = 'refuse'
    # a residual's per-epoch source header unreadable -> its time block dropped (coadd.epoch_time_header)
    EPOCH_TIME_SOURCE_FALLBACK = 'refuse'
    # master time span: a night without a time source / header / DATE-OBS / DATE-END left out, INTTIME
    # unparsable ignored, no span or a failed write -> the template epoch time (coadd.stamp_master_span)
    MASTER_SPAN_FALLBACK = 'refuse'
    # previous master present but unreadable / no COADDOP -> the fixed-table night becomes the
    # alignment reference (coadd._select_reference)
    REFERENCE_MASTER_FALLBACK = 'refuse'
    # unreadable image header -> the night passes the post-cutover grid gate unchecked (coadd._grid_refused_dates)
    GRID_HEADER_FALLBACK = 'refuse'
    # 60-min PB map absent -> the mean of the six 10-min bins (pb_apply.subband_deep_pb)
    PB_DEEP_MAP_FALLBACK = 'refuse'
    # PB map without PBTREF -> the window beam computed at 2025-01-01 (pb_apply)
    PB_REFERENCE_TIME_FALLBACK = 'refuse'
    # no member subband with a positive weight -> an unnormalized (zero) multi-grid PB (pb_apply.wideband_pb)
    PB_WEIGHTS_FALLBACK = 'refuse'
    # master without RESTFRQ -> member beams not scaled 1/nu in the bandwidth-smearing factor (pb_apply)
    PB_RESTFRQ_FALLBACK = 'refuse'
    # preferred I master missing or corrupt -> the V clean uses the other robust (vclean_masters.pick_i_master)
    VCLEAN_I_MASTER_FALLBACK = 'refuse'
    # B-32: a band without a Master -> the localization takes 900 arcsec as its beam (source_localization.beam_as, wrapped)
    LOC_MASTER_BEAM_FALLBACK = 'refuse'
    # B-32: a failing identity is swallowed by build_localizations.py (except in the 10-minute tier) - recorded (sticky)
    LOCALIZATION_FALLBACK = 'refuse'
    # B-32 / C.8b (b), Gregg 2026-10-14: a detection only in multiples-fork tiers (no fitted error: the fork builder writes
    # none yet) is left out of the combined position, counted per identity - the RULED value is 'fallback' (counted);
    # 'refuse' would refuse the identity
    LOC_FORK_ONLY_FALLBACK = 'fallback'
    # install archive audit: no epoch_gate.csv -> no night taken as epoch-gate refused (install._archive_audit)
    INSTALL_AUDIT_EPOCH_GATE_FALLBACK = 'refuse'
    # a sub-LST 10-minute search frame written with the band center as its frequency: its stack records no frequency
    # (deep_search._frame_frequency). Gregg 2026-12-11 (ruled, item 2): a subband stack carries the night's own subband
    # frequency, recorded by the stack chain (clv15 phase3_sublst_stack.night_own_frequency: RESTFRQ/FREQAXIS/FREQSRC from
    # the night's archived 10-s frames); a wideband stack the weighted mean of its members' with the stack's own weights
    # (phase3_sublst_wideband.py) - this REPLACES the band-center fallback: 'refuse' refuses the whole sub-LST cell at its
    # first frame whose stack was built before 2026-12-11 (raised in the frame loop, as every fallback site there; rebuild
    # its stacks). 'fallback' (the parity config) = the band center, counted per published frame (epoch x Stokes)
    SUBLST_FRAME_FREQUENCY_FALLBACK = 'refuse'
    # catalog identity (pre-check of ops/p3s3_identity.py:34-39): a survivors row without a positive pos_err_arcsec ->
    # 60 arcsec (empty / 0); one NaN makes the run's search radius NaN (no row associates); inf associates every row;
    # a negative one names its identity (the 'smallest' error)
    CATALOG_IDENTITY_POS_ERR_FALLBACK = 'refuse'
    # ... a row it cannot parse is left out of every identity - a per-item drop: ruled 'counted', n = rows
    CATALOG_IDENTITY_ROW_FALLBACK = 'fallback'
    # catalog builder / incremental: the production search_i_transients.py unreadable -> the sigma-stack singleton gate's
    # threshold 7.0 (ops/build_source_catalogs_v3.py:613-617; incremental.sstack_threshold)
    CATALOG_SSTACK_THRESHOLD_FALLBACK = 'refuse'
    # catalog select (pre-check of ops/p3s2_ephem_filter.py): I rows without in-chain Jupiter / Moon separations -> the
    # filter computes them at the epoch DATE-OBS, not the frame mid-time (B-30 'ephemerides at frame mid-time')
    CATALOG_EPHEM_RETRO_FALLBACK = 'refuse'
    # ... and times an epoch with no Phase-2 / frame DATE-OBS by date + LST hour as UT (its printed count)
    CATALOG_EPHEM_TIME_FALLBACK = 'refuse'
    # |pixel| > 1e6 Jy/beam zapped to 0 (deep_search._load) - a per-item drop: ruled 'counted' (the ruling's "per-item
    # drops counted in the run record"), n = pixels
    SEARCH_ZAP_PIXELS_FALLBACK = 'fallback'
    MASTERS_BEAM_GATE_SKIP_FALLBACK = 'fallback'   # the co-add beam gate skipped below 5 readable beam areas (coadd.coadd_beam_gate);
                                                   # COUNTED, never refused (Gregg 2026-10-14)
    PB_QA_MISSING_FALLBACK = 'fallback'   # nights left out of the PB weights for want of their Phase-2 noise file (deep_stages.pb_qa_gate);
                                          # COUNTED (a wideband limit: masters_pbmaps.PB_QA_MISSING_MAX_FRAC)
    SNAPSHOT_NOISE_OUTLIER_SKIP_FALLBACK = 'fallback'   # a snapshot subband x Stokes whose 10-s noise-outlier refusal was skipped (fewer
                                                        # than search_snapshot.NOISE_OUTLIER_MIN_FRAMES); COUNTED by the step
    SNAPSHOT_WIDEBAND_SKIP_FALLBACK = 'fallback'   # a snapshot band group not searched for too few frames; COUNTED by the step
    FRAME_MOVIE_BACKGROUND_FALLBACK = 'fallback'   # a snapshot frame movie whose background used every frame with data (too few
                                                   # admitted frames); COUNTED by the frames step (Gregg 2026-10-14)
    FRAME_MOVIE_SKIP_FALLBACK = 'fallback'   # a snapshot frame-movie band not made for too few staged flowed frames; COUNTED by the
                                             # frames step (Gregg 2026-10-14)
    SEARCH_GATE_SKIP_FALLBACK = 'fallback'   # a cell-median gate skipped for want of its minimum count (deep_search._enough); COUNTED, never
                                             # refused (Gregg 2026-10-14, the refactor chat's recommendation)
    # the same skip on the per-hour path (a deep append, included_dates), whose population is the base's recorded one (the
    # build's tables; the beam and V sanity rows of gate_population.csv) and recorded 'below-minimum': the skip the whole-cell
    # search made, COUNTED under its own key (Gregg 2026-09-11 "Waive the floor. I want a complete Masters set."); a population
    # the base did not record refuses, never this site
    SEARCH_GATE_SKIP_PERHOUR_FALLBACK = 'fallback'
    # no beam (the I master's empirical-beam fit NaN, a structure-map beam <= 0) -> 7 pixels (deep_search)
    SEARCH_BEAM_FALLBACK = 'refuse'
    # destriping the V master failed -> the raw master structure map gates the search (deep_search._mstruct_maps)
    SEARCH_MSTRUCT_DESTRIPE_FALLBACK = 'refuse'
    # build_name refused -> the search frame is written with PRODNAME 'unknown' (deep_search frame header)
    SEARCH_PRODNAME_FALLBACK = 'refuse'
    # the cell's PB map missing -> the pbcorr sibling is not written, recorded as owed (deep_search)
    SEARCH_PB_SIBLING_FALLBACK = 'refuse'
    # an epoch without an alignment flow is not searched (deep_search.run_deep_cell; named after the data_decisions /
    # night-image / epoch gates, which refuse their epochs anyway), n = epochs
    SEARCH_EPOCH_FLOW_FALLBACK = 'refuse'
    # a residual that failed to build in a pool worker -> the epoch is not searched (deep_search, site in the parent),
    # n = epochs
    SEARCH_RESIDUAL_FALLBACK = 'refuse'
    # a sanity / search-tier gate could not measure an epoch -> the epoch escapes the gate (deep_search): the V gate could
    # not run, an epoch's V frame rms failed, an epoch of weights.csv without a qa3 rms, a tabled epoch (deep) or an
    # existing frame (10 min) without a stage-1 rms; n = epochs
    SEARCH_SANITY_FALLBACK = 'refuse'
    # coadd_final/weights.csv missing -> the search-frame sanity gate / the generation check / the input-provenance
    # gate's generation test / the leave-one-out masters silently not used (deep_search; one count per check skipped)
    SEARCH_WEIGHTS_FALLBACK = 'refuse'
    # an epoch frame without a (numeric) DURATION -> 600 / 3600 s (deep_search frame header)
    SEARCH_DURATION_FALLBACK = 'refuse'
    # no / unparsable epoch time -> Jupiter and Moon at 00:00 UTC of the date (deep_search._body_skycoord); the frame's
    # mid-time unreadable under search_detect / search_sublst.EPHEMERIS_TIME 'frame-mid' -> its DATE-OBS (_eph_time)
    SEARCH_EPHEMERIS_TIME_FALLBACK = 'refuse'
    # a body's position failing -> the candidate is not labelled with it (candidates.ephemeris_label, the `body` column)
    SEARCH_EPHEMERIS_LABEL_FALLBACK = 'refuse'
    # B-02 step 3a: a co-added night whose Jupiter position fails (or no weights.csv) -> the search's Jupiter track leaves it
    # out (removal_rules.jupiter_track; production's conformance does so silently), n = nights (1 for a missing weights.csv,
    # which SEARCH_WEIGHTS_FALLBACK refuses first under the ruled values)
    SEARCH_JUPITER_TRACK_FALLBACK = 'refuse'
    # the V-clean engine (search_v.main --clean_only, run by masters V-clean): V and I masters without BMAJ and no --beam
    # -> 5 pixels (the template and striation sizes). Not sites: search_v.main's primary-beam correction (beam model,
    # frequency) - apply_pb_correction's pb / true_flux are read by nothing, so no product depends on it
    VCLEAN_BEAM_FALLBACK = 'refuse'
    # a pixel block whose world coordinates fail is left out of the striation model (coadd.build_striation_model - the
    # search, its residual savers - and search_v's copy in V-clean) - a per-item drop: ruled 'counted', n = rows
    STRIATION_WCS_BLOCK_FALLBACK = 'fallback'
    # a code tree the step runs has no readable commit - this package (its GITTAG would be phase2_config's static 'clv15') or a
    # site LEGACY_CODE_ROOTS tree: not a git checkout, or git refuses it for this user ('dubious ownership' when user pipeline
    # runs a tree owned by gh) - its products would carry no commit; checked once at step start (core/record.check_code_identity;
    # plan/WAVE2_RULINGS.md 2.6)
    GITTAG_FALLBACK = 'refuse'
    # follow-up investigate, gate G30: an escalation of the dossier raised - followup/dossier.py:189-194 keeps 'error: ...' in
    # the evidence and writes the dossier without that escalation's products, and production records the candidate done (a
    # failed sub-product); reached after the unit's written outputs are recorded (steps/followup._investigate_one)
    FOLLOWUP_ESCALATION_FALLBACK = 'refuse'
    RULED = {k: 'R-GREGG-20261013-REFACTOR-SHEET-DADMIT-B01-B02-B03-B05-B30-B32' for k in ('IMAGE_TIME_FALLBACK', 'EPOCH_TIME_SOURCE_FALLBACK', 'MASTER_SPAN_FALLBACK', 'REFERENCE_MASTER_FALLBACK', 'GRID_HEADER_FALLBACK', 'PB_DEEP_MAP_FALLBACK', 'PB_REFERENCE_TIME_FALLBACK', 'PB_WEIGHTS_FALLBACK', 'PB_RESTFRQ_FALLBACK', 'VCLEAN_I_MASTER_FALLBACK', 'SEARCH_ZAP_PIXELS_FALLBACK', 'SEARCH_BEAM_FALLBACK', 'SEARCH_MSTRUCT_DESTRIPE_FALLBACK', 'SEARCH_PRODNAME_FALLBACK', 'SEARCH_PB_SIBLING_FALLBACK', 'SEARCH_EPOCH_FLOW_FALLBACK', 'SEARCH_RESIDUAL_FALLBACK', 'SEARCH_SANITY_FALLBACK', 'SEARCH_WEIGHTS_FALLBACK', 'SEARCH_DURATION_FALLBACK', 'SEARCH_EPHEMERIS_TIME_FALLBACK', 'SEARCH_EPHEMERIS_LABEL_FALLBACK', 'SEARCH_JUPITER_TRACK_FALLBACK', 'VCLEAN_BEAM_FALLBACK', 'STRIATION_WCS_BLOCK_FALLBACK', 'LOC_MASTER_BEAM_FALLBACK', 'LOCALIZATION_FALLBACK', 'INSTALL_AUDIT_EPOCH_GATE_FALLBACK', 'CATALOG_IDENTITY_POS_ERR_FALLBACK', 'CATALOG_IDENTITY_ROW_FALLBACK', 'CATALOG_SSTACK_THRESHOLD_FALLBACK', 'CATALOG_EPHEM_RETRO_FALLBACK', 'CATALOG_EPHEM_TIME_FALLBACK')}
    RULED['SEARCH_GATE_SKIP_FALLBACK'] = ('R-GREGG-20261013-REFACTOR-SHEET-DADMIT-B01-B02-B03-B05-B30-B32', 'R-GREGG-20261014-REFACTOR-DECISIONS-LIST-RECOMMENDATIONS')
    RULED['SEARCH_GATE_SKIP_PERHOUR_FALLBACK'] = ('R-BEAM-GATE-FIVE-NIGHT-FLOOR-WAIVED-THIN-CELLS-SEARCHED', 'R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS')
    RULED['FRAME_MOVIE_SKIP_FALLBACK'] = ('R-GREGG-20261013-REFACTOR-SHEET-DADMIT-B01-B02-B03-B05-B30-B32', 'R-GREGG-20261014-REFACTOR-DECISIONS-LIST-RECOMMENDATIONS')
    RULED['FRAME_MOVIE_BACKGROUND_FALLBACK'] = ('R-GREGG-20261013-REFACTOR-SHEET-DADMIT-B01-B02-B03-B05-B30-B32', 'R-GREGG-20261014-REFACTOR-DECISIONS-LIST-RECOMMENDATIONS')
    RULED['SNAPSHOT_NOISE_OUTLIER_SKIP_FALLBACK'] = ('R-GREGG-20261013-REFACTOR-SHEET-DADMIT-B01-B02-B03-B05-B30-B32', 'R-GREGG-20261014-REFACTOR-DECISIONS-LIST-RECOMMENDATIONS')
    RULED['SNAPSHOT_WIDEBAND_SKIP_FALLBACK'] = ('R-GREGG-20261013-REFACTOR-SHEET-DADMIT-B01-B02-B03-B05-B30-B32', 'R-GREGG-20261014-REFACTOR-DECISIONS-LIST-RECOMMENDATIONS')
    RULED['MASTERS_BEAM_GATE_SKIP_FALLBACK'] = ('R-GREGG-20261013-REFACTOR-SHEET-DADMIT-B01-B02-B03-B05-B30-B32', 'R-GREGG-20261014-REFACTOR-DECISIONS-LIST-RECOMMENDATIONS')
    RULED['PB_QA_MISSING_FALLBACK'] = ('R-GREGG-20261013-REFACTOR-SHEET-DADMIT-B01-B02-B03-B05-B30-B32', 'R-GREGG-20261014-REFACTOR-DECISIONS-LIST-RECOMMENDATIONS')
    RULED['LOC_FORK_ONLY_FALLBACK'] = 'R-GREGG-20261014-REFACTOR-A2B-C8B-C8C'
    RULED['GITTAG_FALLBACK'] = 'R-GREGG-20261013-REFACTOR-SHEET-DADMIT-B01-B02-B03-B05-B30-B32'
    RULED['FOLLOWUP_ESCALATION_FALLBACK'] = 'R-GREGG-20261013-REFACTOR-SHEET-DADMIT-B01-B02-B03-B05-B30-B32'
    RULED['SUBLST_FRAME_FREQUENCY_FALLBACK'] = 'R-GREGG-20261211-RECOMMENDATIONS-APPROVED-SUBLST-FREQ-ARCHIVE-RESTAMP-BEAM-13MHZ-EXACT-ZERO'


class runner(_Section):
    """Defaults for `exopipe3 run` and for every step's process environment."""
    from exopipe.phase3.core import env as _env
    ENV_DEFAULTS = dict(_env.ENV_DEFAULTS)       # applied by exopipe3 before numpy loads (core/env.py explains why)
    del _env
    FREE_CORES_CMD = 'bash /lustre/gh/main/exopipe_ops/node_free_cores.sh'   # prints the recorder-free core list
    JOBS_ROOT = '/lustre/gh/main/exopipe_ops/jobs'                            # job records of `exopipe3 run`
    SSH_PREFIX_ENV = {'SSH_AUTH_SOCK': ''}                                     # ssh from lwacalim07 (CLAUDE.md 8)
    POLL_S = 30                                                                # s, --after / status polling
    # `run submit --code COMMIT`: every step process of the job runs from a read-only `git worktree add --detach` of
    # that commit, made once per commit under this root and reused (DESIGN 11.7; replaces the sub-LST frozen code).
    CODE_WORKTREES_ROOT = '/lustre/gh/main/exopipe_ops/jobs/_code'
    CODE_REPO = None             # repository the --code commits come from; None = the repository this package runs from
    # Named chains for `run submit --chain NAME --items ...` (DESIGN 11.3): each item runs through the steps in order,
    # on one node (exit codes recorded per step; what stops an item: the next paragraph); a retried item skips its done
    # steps (CELL_REFUSAL_CHAINS: it resumes at its first step that ended neither done nor no-input and runs every later
    # step again). A step is a command-line template: {item} is replaced by the item; a
    # template without {item} gets '--cells <item>' appended. Example (for when the steps exist):
    #   'deep-cell': ['masters --tier deep --cells {item} --stages build,vclean,fluxscale,pbmaps',
    #                 'dewarp --tier deep --cells {item}', 'install --tier deep --cells {item}',
    #                 'masters --tier deep --cells {item} --stages sources']
    # Named chains (DESIGN 11.3, 12): `exopipe3 run submit --chain NAME --items ...` runs each item through these step
    # commands in order on one node; a step that ends no-input (exit 3) is recorded and the chain goes on, and an item
    # stops at its first refused (2) or error exit (core/runner.py) - except a refusal of cells in a chain of
    # CELL_REFUSAL_CHAINS (below CHAIN_FINALLY), which is recorded per cell while the chain goes on.
    # {item} is the item. The per-hour chain is the unit a merged Phase 1-2-3 controller will run (DESIGN 12.3).
    CHILD_ENV_CLEAR_PREFIXES = ('P3_', 'P3S', 'P3T', 'SUBLST_', 'SNAP_', 'FORK_', 'CATPUB_', 'NOCAT_', 'DEEP_FORCED_',
                                'FT_', 'TENMIN_', 'GEN4_', 'BDSF_')   # production switch families never inherited by a child
    CHAIN_VARS = {'deep_run': 'P3S5'}      # {deep_run} in a chain template: the current deep transient run label
    UPDATE_ORDER = (
        # `exopipe3 run update` (PR-8; spec plan/specs/hybrid.md 3.7): the 2.16 item 9 order of a partial update (the 11-13 lost-sky
        # update) as one plan of runner jobs, each after the one before: (name, item kind, step command or chain:NAME). Item kinds
        # (lib/update/plan.py): cells (the trigger cells and the band cells of their subbands), cells:sub / cells:wb / cells:full
        # (one scope class), lsts, v3 / v5 (their scopes that are mosaic_v3 / mosaic_v5 scopes), tiles (every LST of each v5
        # scope), deep (one run-wide item, taken as --tier). {hybrid_out} {v3_out} {v5_out}: the standing work runs; {item_lst}
        # {item_scope}: the parts of an <LST>_<scope> item. Every step gets --resume. An entry that writes the installed tree or
        # the archive (install, archive push) and every entry after it are submitted only with `run update --apply`.
        ('masters', 'cells', 'chain:deep-build-cell'),
        ('dewarp', 'lsts', 'dewarp --tier deep --lsts {item}'),
        ('install', 'cells', 'install --tier deep --cells {item}'),
        ('mosaic_v3', 'v3', 'mosaic --generation v3 --scopes {item} --out {v3_out}'),
        ('mosaic_v3_tables', 'deep', 'mosaic --generation v3 --tier {item} --stages tables --out {v3_out}'),
        ('push_mosaic_v3', 'deep', 'archive push --tier {item} --class mosaic_v3 --staging-root {v3_out}'),
        ('hybrid_sub', 'cells:sub', 'hybrid --stages stack,recon,wideband,hybrid,full --lsts {item_lst} --scopes {item_scope} --out {hybrid_out}'),
        ('hybrid_wb', 'cells:wb', 'hybrid --stages stack,recon,wideband,hybrid,full --lsts {item_lst} --scopes {item_scope} --out {hybrid_out}'),
        ('hybrid_full', 'cells:full', 'hybrid --stages stack,recon,wideband,hybrid,full --lsts {item_lst} --scopes {item_scope} --out {hybrid_out}'),
        # the scope units stop at conform (--until): parallel scope jobs never write the run's tables; the tables unit runs once after
        ('mosaic_v5', 'v5', 'mosaic --generation v5 --scopes {item} --until conform --hybrid-out {hybrid_out} --out {v5_out}'),
        ('mosaic_v5_tables', 'deep', 'mosaic --generation v5 --tier {item} --stages tables --hybrid-out {hybrid_out} --out {v5_out}'),
        ('tilefill', 'tiles', 'hybrid --stages tilefill --lsts {item_lst} --scopes {item_scope} --mosaic-out {v5_out} --out {hybrid_out}'),
        ('push_hybrid', 'deep', 'archive push --tier {item} --class hybrid --staging-root {hybrid_out}'),
        ('push_mosaic_v5', 'deep', 'archive push --tier {item} --class mosaic_v5 --staging-root {v5_out}'),
    )
    CHAINS = {
        # per hour: one LST hour of one night, every tier, against the installed masters (item kind: epoch 04h_2025-10-14)
        # deep frames are made by the deep search engine (frames_residuals.DEEP_PRODUCER 'search'): no frames step here.
        # First the admission of a night that is not a member of a cell's Master (R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS
        # (3), "Approved"; DECISION-20261114-PR21-ADMIT-STEPS-NOT-IN-EPOCH-CHAIN-YET): the per-night prep, its flow and
        # the admission into each cell of the LST that has to admit it. A member night (no cell has to admit it) ends these
        # three steps no-input; a cell that cannot admit it (no coadd_final/build_stats.json before the cutover backfill,
        # a master holding a night excluded now, ...) is a cell refusal and the hour goes on for the other cells.
        # The deep photometry, the incremental deep catalog and the deep pages read the parent catalogues of the deep run's
        # latest finished table pass ('pass' = catalog.PARENT_FROM_PASS, gate P-PASS; production exports that pass's
        # snapshot as P3_PARENT_DIR, ops/fork_serve_p3s5_20261008.sh:15, 33) - never a default (B-59).
        'epoch': ['masters --tier deep --stages admit-prep --epochs {item}',
                  'flow --tier deep --stages admit --epochs {item}',
                  'masters --tier deep --stages admit --epochs {item}',
                  'search --tier deep --epochs {item}',
                  'photometry --tier deep --run {deep_run} --parent-dir pass --epochs {item}',
                  # the deep catalog of ONE night under design B (lib/catalog/incremental_deep.py; design ROW64 option A,
                  # Gregg 2026-11-27 "All recommendations approved."): a gate on the frozen all-nights deep state (it
                  # REFUSES, and the item stops, until the re-search under the in-search rules and the first all-nights
                  # design-B pass have written it; no-input when the night is in that pass), the night's view of the
                  # published attempts, the night pass with the frozen pulsar evidence, the incremental grouping with the
                  # night, the delta builds. --inc-parents pass must name the all-nights pass's own parent snapshot.
                  'catalog --tier deep --incremental --resume --run {deep_run} --inc-parents pass --epochs {item}',
                  'forced --tier deep --run {deep_run} --epochs {item}',
                  # 10-second tier first: its frames, their flow, then the night's 10-second cubes (and movies), which
                  # the 10-minute stack reads (masters_sublst gate G-S02; PHASE3_ARCHITECTURE R-02). Gregg 2026-11-13.
                  'frames --tier snapshot --epochs {item}',
                  'flow --tier snapshot --epochs {item}',
                  'frames --tier snapshot --stages cube,movies --epochs {item}',
                  # 10-minute tier of ONE night against the frozen window Masters (Gregg 2026-11-12: a night that is not
                  # in a Master is searched as a non-member): the list line and the stack, the night minus the installed
                  # Masters (arm A), its x2-aligned residual (GPU), the three wideband groups, the entry in each band's tree.
                  # A subband the admission left out and a group the band rule leaves without a window end no-input
                  # or have no unit: the chain goes on. A night that IS in the window Masters (per subband; a group when
                  # any member subband is) ends these steps no-input and the chain goes on: its 10-minute products are
                  # the batch chain 'sublst-lst''s (Gregg 2026-11-13). `catalog --tier sublst --incremental` (lib/catalog/
                  # incremental_sublst.py): a gate on the frozen all-nights state (it REFUSES, and the item stops, until the
                  # first all-nights design-B pass has written it; no-input when the night is in that pass), the night
                  # pass, the night's deep-omission verdicts appended to the table (omit unit), the incremental grouping
                  # with the night, the delta builds and views (design 2.2a, 2.3a stage 1-2).
                  'frames --tier sublst --stages nonmember-list,stack,nonmember --epochs {item}',
                  'flow --tier sublst --stages refine-nonmember --epochs {item}',
                  'frames --tier sublst --stages wideband,tree-nonmember --epochs {item}',
                  # THE SIZE RULE OF A NEW NIGHT is its LST's, search_sublst.SIZE_RULE_BY_LST (a cell is judged by one
                  # rule): envelope at the 9 LSTs searched again whole under it (Gregg 2026-12-17 "The newer \"envelope\"
                  # rule", R-GREGG-20261217-TENMIN-RESEARCH-9-LSTS-UNDER-ENVELOPE-SIZE-RULE), production's fixed rule at the
                  # others (Gregg 2026-12-14 "Both approved", R-GREGG-20261214-PERHOUR-SIZE-RULE-EXTENSION-AND-PUBLISH-
                  # ALLOWANCE-APPROVED (1)) until their re-search. The three per-hour steps that read it - the search's gate
                  # epoch.size_rule_of_the_base, the catalog's one-rule check (S-G7) and the omit unit's 7-8 sigma gate, the
                  # cumulative build's G12 and its gate - read the committed mapping: no chain line overrides it, and a
                  # keyed run may not (cli.KEYED_GATE_KEYS).
                  'search --tier sublst --epochs {item}',
                  'catalog --tier sublst --incremental --resume --epochs {item}',
                  # the rest of the 10-second tier: the search (it writes the 10-s cutouts), the light curves, the night's
                  # forced photometry stage 1 (the production fleet's snapshot_forced_fleet.sh; the catalog step's gate SI-G8
                  # reads its done measure records), then the incremental catalog: its per-cell stage runs, its
                  # association phase refuses every cell (SI-G9: no ruled per-hour design), so the hour ends cells-refused
                  'search --tier snapshot --epochs {item}',
                  'curves --tier snapshot --epochs {item}',
                  'photometry --tier snapshot --epochs {item}',
                  'catalog --tier snapshot --incremental --epochs {item}',
                  'forced --tier snapshot --epochs {item}',
                  'pages --run {deep_run} --deep-parent-dir pass --epochs {item}',
                  'serve --run {deep_run} --epochs {item}',
                  # the 10-minute pages of the night (every hour its catalog pass viewed; no-input when that pass ended
                  # no-input) and the cumulative Run_SLSTB re-served from the placed hour runs with its reuses (design 2.3a
                  # stages 3 and 4); after the deep tier's, so a 10-minute refusal never holds the deep pages back
                  'pages --tier sublst --epochs {item}',
                  # (the size rule of each LST: see the 10-minute search line above)
                  'serve --tier sublst --epochs {item}',
                  'archive push --epochs {item}'],
        # the Stokes V of an hour whose Stokes V waited for a co-add of its own calibration (core/v_state.py), once that co-add is
        # installed: `exopipe3 run submit --chain epoch-v --items waiting:<LST>` (`exopipe3 run waiting` lists the nights). It needs
        # the archive's one-hour V images and the night's kept 10-minute stacks, no 10-second cube. The steps are the hour's own
        # (their allowance keys: cli.PERHOUR_CHAINS): the Stokes I units already done stand, and the 10-minute search takes Stokes V
        # alone. A night whose co-add is still of another calibration waits again. The late results are published searches: the
        # catalogs take them in the 10-minute audit pass and in the next all-nights deep pass.
        'epoch-v': ['masters --tier deep --stages admit-prep --epochs {item}',
                    'flow --tier deep --stages admit --epochs {item}',
                    'masters --tier deep --stages admit --epochs {item}',
                    'search --tier deep --epochs {item}',
                    'photometry --tier deep --run {deep_run} --parent-dir pass --epochs {item}',
                    'frames --tier sublst --stages nonmember --epochs {item}',
                    'flow --tier sublst --stages refine-nonmember --epochs {item}',
                    'frames --tier sublst --stages wideband,tree-nonmember --epochs {item}',
                    'search --tier sublst --stokes V --epochs {item}'],
        # survey build of one deep cell (item kind: cell 04h_Full); dewarp (per LST) and install follow separately
        'deep-build-cell': ['masters --tier deep --stages stage-in --cells {item}',
                            'flow --tier deep --cells {item}',
                            'masters --tier deep --stages build,pbmaps,vclean,fluxscale,verify --cells {item}'],
        # re-run every hour of a cell against its rebuilt + installed master (item kind: cell)
        'deep-rerun-cell': ['search --tier deep --cells {item}',
                            'catalog --tier deep --cells {item}'],
        # sub-LST masters of one LST (item kind: lst 09h)
        'sublst-lst': ['masters --tier sublst --lsts {item}',
                       'flow --tier sublst --lsts {item}',
                       'frames --tier sublst --lsts {item}',
                       'search --tier sublst --lsts {item}',
                       'catalog --tier sublst --lsts {item}'],
        # one snapshot cell (item kind: night cell 18h_2025-04-11)
        'snapshot-cell': ['frames --tier snapshot --cells {item}',
                          'flow --tier snapshot --cells {item}',
                          'search --tier snapshot --cells {item}',
                          'curves --tier snapshot --cells {item}',
                          'catalog --tier snapshot --cells {item}'],
    }
    # Closing steps of a chain (core/runner.py): run for every item once its chain has ended, whatever the outcome
    # (done, refused, no-input, failed, cells-refused; not while it is queued for a retry), with the item's record path for
    # {record}; their exit codes are recorded and never change the item's status. The per-hour chain closes with the ONE email
    # of the hour (Gregg 2026-11-12: "one email at the end of Phase 3 that is close to identical to the current one in
    # what is included, just with the transient and forced photometry highlights added").
    # Before the email, the hour's two measurements from its sky peel solutions (steps/peelqa.py). A closing step, not a
    # step of the chain: only the email reads its products, so its failure must not stop or hold up any step of the hour, and
    # it runs whatever the chain's outcome. The email says when it failed, was killed or is not switched on. A closing step
    # before the last one that keeps dying is given up so that the email is still sent (driver.run_finally), and one that
    # hangs is stopped (CLOSING_STEP_LIMIT_S).
    CHAIN_FINALLY = {'epoch': ['peelqa --epochs {item}', 'notify --epochs {item} --chain-record {record}']}
    # s: the longest one closing step may run under the runner; then it is stopped and the next one (the email) runs. The same
    # hour as the per-hour driver's closing job (driver.FINALLY_RESOURCES): the largest hour measured took 482 s.
    CLOSING_STEP_LIMIT_S = 3600
    # Roots a chain's steps read that must be directories on the node running an item (core/runner.py gate R-ROOTS: refused
    # before the first step, naming each root, instead of a step crashing on the missing path; a root the site file's
    # NODE_LOCAL_ROOTS give to another host refuses too). Config names ('section.KEY'), resolved at submit; hosts come only
    # from the site file. The per-hour chain: the deep masters (admission, search, photometry), the deep runs (photometry
    # source, incremental catalog, forced, pages, serve) and the served snapshot runs (forced, serve, notify).
    CHAIN_REQUIRED_ROOTS = {'epoch': ('paths.COADD_SB_ROOT', 'paths.TRANSIENTS_ROOT', 'paths.SNAPSHOT_REVIEW_ROOT'),
                            'epoch-v': ('paths.COADD_SB_ROOT', 'paths.TRANSIENTS_ROOT')}
    # Chains whose items hold many cells, where one cell's refusal does not stop the others (core/runner.py; the per-hour chain:
    # prerequisite (2) of the refactor chat's decision of 2026-11-14 to put the admission steps into it,
    # DECISION-20261114-PR21-ADMIT-STEPS-NOT-IN-EPOCH-CHAIN-YET). A step's exit 2 whose refused units all name their cell, with
    # nothing refused before or outside a unit, is recorded per cell (cell, unit, refusal code, reason) and the chain goes on
    # for the hour's other cells; every later step's units of a refused cell are refused without being opened (core/record.py,
    # code UPSTREAM-REFUSED; what the admission of the night's one-hour images refuses is no refusal for the 10-second, 1-minute and
    # 10-minute steps, runner.upstream_of). The item then ends 'cells-refused' ("COMPLETE with N refused cells (...)"), never done. Any
    # other refusal and every error stop the item as in the other chains.
    CELL_REFUSAL_CHAINS = ('epoch', 'epoch-v')
    # Chains in which a step not yet allowed to write production does not stop the item (core/runner.py NOT_ALLOWED). Before
    # the cutover a per-hour step writes production only once its key is in paths.PRODUCTION_WRITES_ALLOWED (R-GREGG-20261214-
    # PERHOUR-SIZE-RULE-EXTENSION-AND-PUBLISH-ALLOWANCE-APPROVED: each step "once its check passes"), so the tiers go live one at
    # a time. A step that cli.main refuses at its --out guard for that reason alone (cli._guard_out: nothing opened, no unit)
    # is recorded 'not-allowed' with its key, and the chain goes on to the next step; the hour's email names it. The item then
    # ends 'not-allowed' ("PARTIAL: N of M steps not allowed to write production yet (...)"), never done: not a good end for
    # --after nor for the release of the hour's raw data (driver.retention_subbands). A retry (`drive retry --code COMMIT`,
    # the commit whose allowance has entered) runs the not-allowed steps and every step that did not end done; the steps
    # that ended done keep their products (runner.rerun_steps). Every other refusal stops the item as before.
    NOT_ALLOWED_CHAINS = ('epoch', 'epoch-v')
    # A chain retry (core/runner.py rerun_steps; the Slurm driver's resume_steps): every step that did not end done runs
    # again, every step after a step that ended cells-refused runs again, and a step that ended done runs again only when
    # its name is in RETRY_RERUN_DONE[chain] and a step before it runs again. RETRY_RERUN_DONE: the steps that rebuild from
    # the state as it stands - forced re-measures the catalogues as they are, pages re-render, serve re-serves, archive push
    # pushes what is there; photometry and curves are put here too until shown to refuse without their inputs - they end
    # done whether or not the hour added anything, so a retry that re-runs an earlier step must run them again (PR #235
    # review, finding 1). RETRY_KEEP_DONE: the steps that make the hour's own products once and refuse or end no-input
    # without their inputs (the 10-minute stack L-3 without complete cubes, the 10-minute search without the admission's
    # row, the deep search and catalogue without the night's products): a retry keeps them, since re-run under another
    # commit they refuse their own published outputs (G-S01, N-11, G-C5; FINDING-20261214-V2-CHAIN-RETRY-RERUNS-DONE-STEPS).
    # Every step of a chain named here is in exactly one of the two; and the per-hour keys of a tier enter in chain order,
    # so a kept step never ran before a step it reads was allowed (tests/test_runner_not_allowed.py).
    RETRY_RERUN_DONE = {'epoch': ('photometry', 'curves', 'forced', 'pages', 'serve', 'archive'), 'epoch-v': ('photometry',)}
    RETRY_KEEP_DONE = {'epoch': ('masters', 'flow', 'search', 'catalog', 'frames'),
                       'epoch-v': ('masters', 'flow', 'search', 'frames')}


class space(_Section):
    """The space gate of the writer steps (core/space.py): cli.main reads it before a writer step runs (not a dry run) on the
    file system of each root the run writes (--out, --work, and a step's own roots), record.Run.unit again before a unit when
    the last read is older than RECHECK_S. On Lustre: the run user's quota headroom, bytes and files (`lfs quota -q -u
    <user>`), the project quota of ExoPipe's trees when PROJECT_ID is set, and the file system's free space
    (filesystem_summary of `lfs df`); on any other file system, statvfs. Below a floor, or unreadable: the run refuses
    (SPACE-QUOTA, SPACE-PROJECT, SPACE-FS, SPACE-LOCAL, SPACE-UNREADABLE; exit 2), and every later unit of the run too. Why:
    statvfs does not see Lustre user quotas, and ExoPipe will run as pipeline, whose quota the recorders write under
    (FINDING-20261117-EXOPIPE-AS-PIPELINE-SHARES-RECORDER-QUOTA). Not in any step's resume hash: a floor changes no product.
    Exempt (SPACE_GATE = False): retention, notify, status, serve; archive's moves (its push and sync are gated, on the
    archive root too). The photometry campaign keeps its own floors (photometry_campaign: 2 TiB, 200000 files, 120 TB).
    PENDING GREGG'S G2 VALUES (plan/CUTOVER_REMAINING_20261124.md): the floors below are small defaults, so that a small
    writer is not refused while Lustre still has room (the campaign's 120 TB would refuse a kilobyte writer at 110 TB free);
    the per-hour driver's bookings (need_bytes) carry the large writes."""
    LFS = 'lfs'                                  # the lfs program (a command line: 'sudo -n lfs' reads another user's quota)
    LFS_TIMEOUT_S = 120                          # s, one lfs call
    QUOTA_MIN_FREE_BYTES = 2 ** 40               # bytes (1 TiB) of the run user's (and the project's) block quota headroom:
                                                 # about 6 h of the recorders' growth (4.3 TB/day, RESULT-20261118-PIPELINE-
                                                 # QUOTA-26H-SAMPLE); PENDING G2
    QUOTA_MIN_FREE_FILES = 100000                # files of the run user's (and the project's) inode quota headroom; PENDING G2
    FS_MIN_FREE_BYTES = 10 * 10 ** 12            # bytes (10 TB) free on the Lustre file system; PENDING G2
    LOCAL_MIN_FREE_BYTES = 0                     # bytes free on any other file system (node-local /fast, /dataNN): none set
                                                 # (the steps' own statvfs preflights still refuse); a booking (need_bytes) must fit
    PROJECT_ID = None                            # Lustre project quota ID of ExoPipe's trees: none exists yet (G2)
    RECHECK_S = 300                              # s; a unit started later than this after the last read reads again


class site(_Section):
    """Filled from the site file (EXOPIPE3_SITE). Expected names (all optional; a step that needs one refuses
    with a clear message when it is unset): NODE_POOLS {pool: [host, ...]}, GPU_HOSTS [host, ...],
    NODE_LOCAL_ROOTS {host: [root, ...]}, PYTHON {'default': path, 'flow': path}, SCRATCH_ROOT {host: path}."""
    NODE_POOLS = {}
    GPU_HOSTS = []
    NODE_LOCAL_ROOTS = {}
    PYTHON = {}
    SCRATCH_ROOT = {}
    LEGACY_CODE_ROOTS = []      # refactor window: clv15 / exopipe_ops roots the steps call in place (DESIGN 11.1)
