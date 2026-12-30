"""exopipe3 forced - forced photometry at DETECTED positions and the forced-photometry review products: the deep catalogue
forced flux (catflux), the pages of the deep HWJ / 10 pc evaluation (panels), the snapshot forced event panels.

During the refactor window every stage runs the production script IN PLACE through core.legacy.run (DESIGN 11.1): results
identical to today's. The deep HWJ / 10 pc MEASUREMENT (frame list, staging, 32 shards, evaluation) is
`exopipe3 photometry --tier deep` (refactor chat decision 6); this step renders its evaluation.

Families and stages
  B  deep catflux (default for --tier deep): forced flux at each served source's CATALOGUE position on the run's own search
     frame of its best detection - the forced_jy primary-flux columns of every deep page (p3s3_forced_phot.py in place,
     p3s3_pass.sh:100-101). Runs between `catalog --until fork` and `catalog --from union` (catalog gate D-G22).
  A  deep panels (--stages panels): review pages of the rows photometry's evaluation lists above the control thresholds
     (deep_forced_panels.py in place; isolated page run). The runs it made, served on 8798/8799, were retired 2026-10-17;
     those ports now serve the deep table-flip samples (serve PAGES ('deep', 'tableflip-V' / 'tableflip-I')).
  C  snapshot (--tier snapshot): event panels of one Stokes and one cadence per run - build, fit (Gaussian at or above 7
     sigma, template below), tie, loc (review host), assoc, render, verify (review host).
  W  snapshot wide-area burst test of the forced runs (--tier snapshot --stages wide_jobs,wide_search,wide_test,wide_publish;
     lib/forced/wide_stages.py, spec docs/specs/forced_wide.md): which cataloged source, if any, makes a forced target's
     events (v3, Gregg 2026-11-03 "v3 is not perfect, but it is approved. Proceed.") -> <run>/forced_wide_v3.csv, read by
     the astrometry figure v2. Ported from the analysis scripts (review_items_20261031/forced_wide/), not run in place.
  N  the night-activity table of the astrometry figure v2 (--tier snapshot --stages activity; figure_v2/night_activity_build.py
     ported) -> night_activity_I10s.csv, night_activity_nights_I10s.csv.
  T  the HWJ / 10 pc / LPT forced-photometry pages of the 10-minute and deep tiers (--tier snapshot --stages tier_eval,tier_site,
     tier_runs; lib/forced/tier_pages.py): tier_eval = the four stage-2 evaluations of the samples (snapshot_forced_eval.py
     --tier in place); tier_forced_page_20261027.py in place - tier_site = its build + verify (the static site),
     tier_runs = its chain + verify-chain (the review runs Run_SNAPFORCED_{V,I}{10min,deep}_gen5.new; installed and served on
     p9120-p9123 by `exopipe3 serve --tier snapshot --family forced-tier`, lib/serve/forced_tier.py).
  W, N and T are campaign stages, named only (never a default), one family per invocation; their flags are --wide-*,
  --na-detections and --tier-site, --tier-forced-root, --tier-cutout-root (`exopipe3 forced --help`; lib/forced/
  wide_stages.py and tier_pages.py document inputs, outputs and gates W-* / N-* / T-*).
  sub-LST (--tier sublst): no production forced chain exists - ends NO-INPUT (exit 3).

Unit of work / item kinds: deep catflux = the run directory (all its catalogues); deep panels = one page run; snapshot = one
(Stokes, cadence) run NAME (units C_<stage>_<NAME>). Per hour (DESIGN 12.1, chain 'epoch'): --epochs <LST>_<date>
  deep      catflux on the delta catalogs of the added night (`catalog --tier deep --incremental` made them in the night's own
            directory; its frames are the published search attempts', by the shared resolver; the all-nights catalogs are
            not opened for writing); needs --run LABEL - the 'epoch' chain passes --run {deep_run}, runner.CHAIN_VARS;
            lib/forced/tier_deep.night_catflux;
  snapshot  one run per Stokes and cadence (default I,V x 10s,1min) named forced_snapshot.EPOCH_NAME, built from that hour's
            rows of the evaluations - partial, not servable; a combination without an event ends no-input. Families W and N
            have no per-hour form (refused with --epochs).
Survey (DESIGN 12.2): catflux after a full publish pass; panels after a photometry evaluation; one snapshot run per (Stokes,
cadence) over the full evaluations.

Inputs
  catflux   <out> = the deep run directory (the catalog step's --out; default <paths.TRANSIENTS_ROOT>/Run_<LABEL>):
            source_catalogs_[VI]*/*_sources_survivors.csv, the run's own vresid/ and iresid/ frames, and for Stokes I rows
            without the run's frame the cell's subtracted/ frame under paths.COADD_SB_ROOT (B-06 open; host of that root).
  panels    the rows: --deep-eval-run DIR (photometry's run, record _records/photometry/evaluate.json -> its
            targets_above_threshold.csv) or --deep-targets-csv FILE; the searched run <paths.TRANSIENTS_ROOT>/Run_<LABEL>
            (--run, required: D7) whose frames, parents and ledgers the page run links; the target lists.
  snapshot  the photometry step's evaluations (--snap-eval-sb/--snap-eval-wb, default the served generation 20261007),
            stage-1 files and cutouts, the snapshot fleet's noise tables (paths.SNAPSHOT_FLEET_OUT), the frozen gen-4 masters,
            the master catalogues (tie references), the radio catalogues (association), the zone recomputation (render).
Outputs (production names and layout unchanged; records at <out>/_records/forced/<unit>.json)
  catflux   the survivors catalogues gain forced_jy, forced_pixel_jy, forced_rms_jy, forced_method, forced_frame (class
            catalog_forced_columns), rewritten in place in <out>.
  panels    <out> = the page run (default <paths.TRANSIENTS_ROOT>/<--deep-panels-run>): links to the searched run, page PNGs,
            source_catalogs/{pages_input,*_pages_index,*_sources_survivors}, radio_posmap.json, radio_render_record.jsonl,
            tess_coverage_forced.csv, judgements/queue_forced.txt only when the content test passes (class forced_pages).
  W         <out> = the work root (default forced_wide.WORK_ROOT): jobs.json (forced_wide_jobs), events.csv
            (forced_wide_events), bursts/<S>_<identity>_<band>.npz (forced_wide_bursts), results_v3.csv (forced_wide_results),
            candidates_v3.csv (forced_wide_candidates); <review root>/<run>/forced_wide_v3.csv (forced_wide_published).
  N         <out> = night_activity.OUT_ROOT by default: night_activity_I10s.csv (night_activity_bands),
            night_activity_nights_I10s.csv (night_activity_nights).
  T         <out> = the site root (default forced_tier_pages.SITE_ROOT): <out>/eval_<tier>_[wb_]gen5_<samples>/thresholds.csv
            (forced_tier_eval, with exceedance, targets_ge4 and the evaluation's other tables); <site>/page_record.json
            (forced_tier_site, with the page, panels, yellow numbers, plots and the <site>_masters links); <review root>/
            <run>.new/queue_<S>.txt
            (forced_tier_run, one per run, with the run's fits, localization, association, cards and served tree).
  snapshot  <out> = the work root (default forced_snapshot.WORK_ROOT); work run <out>/<NAME>: queue.txt and the build tree
            (forced_event_build), forced_fits.csv (forced_fits), forced_ties.csv (forced_ties), forced_assoc_identity.csv
            (forced_assoc), missing_panels.csv and the served tree (forced_event_panels); review copy <review root>/<NAME>
            with source_catalogs/localizations.csv (forced_localization) and the served tree.
Failure modes (exit 2 = refused, the gate named in the record; exit 3 = nothing to do; exit 1 = error)
  G1 no --run / searched run missing (deep); G17-G20 panels refusals and page content test (no queue written); G21 catflux
  failure or the run's own frames missing (the publish chain stops, D10); G22 evaluation incomplete; G23 a Full row; G24 no
  cadence / two cadences; G25-G26 events not panellable (listed in skipped_events.csv; none panellable refuses); G27 fit;
  G28 tie reconstruction; G29 localization figures; G30-G31 association inputs / content test; G32-G33 render (association
  missing, panels missing); G35 a snapshot run name used twice; G36 render-host tests Y (yellow numbers) and Z2 (served
  zones); G37 an override of a value the in-place code carries as a literal (forced_*, fitting.*, astrometry.*); a stage on
  the wrong host (catflux and panels: the host holding the run's node-local data; loc and verify: the review host); a stage
  whose previous stage has no done record; a review copy under a production root while paths.PRODUCTION_WRITES is False;
  C-WORKERS a family C fit, tie or render with more processes than forced_snapshot.MAX_WORKERS (--workers, else
  forced_snapshot.NPROC; each pool reads Lustre), refused before any unit.
  W / N: W-FAMILY, W-ENV, W-HOST, W-CATDIR, W-TARGETS, W-EVENTS, W-RECORD, W-WORKERS, W-CUTROOT, W-NOCUT, W-FILE, W-POOL,
  W-PARTIAL, W-NAMED, W-RUNDIR, W-ROOT, N-INPUT (lib/forced/wide_stages.py). T: T-G35, T-EVAL, T-EXCL, T-HOST, T-SITE,
  T-BUILD, T-VERIFY, T-CHAIN, T-VERIFY-CHAIN (lib/forced/tier_pages.py).
"""
import importlib
import sys

SUMMARY = ('forced photometry at detected positions (catalogue forced flux), deep forced pages, snapshot forced event panels; '
           'the forced runs\' wide-area burst test and the night-activity table (astrometry figure v2 inputs); the HWJ / 10 pc '
           'forced-photometry pages of the 10-minute and deep tiers')
TIERS = ('deep', 'snapshot', 'sublst')
SELECTORS = ('tier', 'cells', 'stokes', 'run_label', 'epochs')
CONFIG = ('forced', 'forced_panels', 'forced_catflux', 'forced_snapshot', 'forced_assoc', 'forced_wide', 'forced_wide_search',
          'forced_wide_test', 'night_activity', 'forced_tier_pages', 'photometry', 'fitting', 'astrometry', 'exclusions',
          'paths', 'runner')
WRITES = True
TIER_MODULES = {'deep': 'exopipe.phase3.lib.forced.tier_deep', 'snapshot': 'exopipe.phase3.lib.forced.tier_snapshot'}
WIDE_MODULE = 'exopipe.phase3.lib.forced.wide_stages'      # families W and N of the snapshot tier
TIER_PAGES_MODULE = 'exopipe.phase3.lib.forced.tier_pages'  # family T of the snapshot tier


def add_arguments(p):
    g = p.add_argument_group('stages (every tier)')
    g.add_argument('--stages', metavar='LIST',
                   help='stages to run, in pipeline order whatever the order given. deep: catflux (default) or panels '
                        '(one per invocation: they write into different directories); snapshot: '
                        'build,fit,tie,loc,assoc,render,verify (default; family C), wide_jobs,wide_search,wide_test,'
                        'wide_publish (family W), activity (family N) or tier_eval,tier_site,tier_runs (family T) - one family per '
                        'invocation, W, N and T only when named')
    g.add_argument('--from', dest='stage_from', metavar='STAGE', help='first stage of the selected list')
    g.add_argument('--until', dest='stage_until', metavar='STAGE', help='last stage of the selected list')
    for mod in TIER_MODULES.values():
        importlib.import_module(mod).add_arguments(p)
    importlib.import_module(WIDE_MODULE).add_arguments(p)
    importlib.import_module(TIER_PAGES_MODULE).add_arguments(p)


def default_out(args):
    """The production directory the selected stages write into (catflux: the deep run dir; panels: the page run dir;
    snapshot: the work root). Refused for writing while paths.PRODUCTION_WRITES is False."""
    tier = getattr(args, 'tier', 'deep')
    if tier == 'sublst':
        return '/tmp/exopipe3_forced_sublst'
    mod = importlib.import_module(TIER_MODULES[tier])
    if tier == 'deep':
        from exopipe.phase3.lib.forced import common
        try:
            stages = common.selected_stages(args, 'deep')
        except ValueError:
            stages = ['catflux']
        return mod.default_out(args, stages)
    wide = importlib.import_module(WIDE_MODULE)
    try:
        fam, _st = wide.family(args)
    except Exception:                    # an unknown stage or a mixed selection: run() refuses it
        fam = 'C'
    if fam == 'T':
        return importlib.import_module(TIER_PAGES_MODULE).default_out(args)
    if fam != 'C':
        return wide.default_out(args, fam)
    return mod.default_out(args)


def run(args, run):
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.forced import common
    if args.tier == 'sublst':
        raise record.NoInput('tier sublst: no production forced chain (sublst_forced_phot.py / sublst_forced_eval.py exist '
                             'but no launcher runs them; ledger 1513/1518 notes; spec forced.md 1.1, Q15)')
    try:
        if args.tier == 'snapshot':
            wide = importlib.import_module(WIDE_MODULE)
            fam, stages = wide.family(args)
            if fam == 'T':
                # family T runs tier_forced_page_20261027.py in place: G37 applies (forced_tier_pages is an own section)
                common.check_overrides()
                rc = importlib.import_module(TIER_PAGES_MODULE).run(args, run, stages)
                return record.EXIT_DONE if (rc is None and run.dry_run) else rc
            if fam != 'C':
                # families W and N run no in-place script: G37 (overrides of in-place literals) concerns families B and C
                rc = wide.run(args, run, fam, stages)
                return record.EXIT_DONE if (rc is None and run.dry_run) else rc
        tflags = [f for f, a in importlib.import_module(WIDE_MODULE).TIER_FLAGS if getattr(args, a, None)]
        if tflags:                               # families A, B and C here; W and N refuse them in wide_stages.gate_args
            raise record.Refusal('W-FAMILY %s: a flag of family T only (--tier snapshot --stages tier_eval,tier_site,tier_runs)'
                                 % ', '.join(tflags))
        common.check_overrides()
        rc = importlib.import_module(TIER_MODULES[args.tier]).run(args, run)
    except ValueError as e:
        print('error: %s' % e, file=sys.stderr)
        return record.EXIT_ERROR
    if rc is None and run.dry_run:
        return record.EXIT_DONE          # the plan was printed and no gate refused it
    return rc
