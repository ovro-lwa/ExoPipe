"""exopipe3 photometry - photometry of the input samples (Hot/Warm Jupiters, 10 pc; the snapshot tier also the long-period
transients, photometry.SAMPLES_MEASURED) at their catalogue positions, with the 12-control local-empirical null, the a-priori
bright-source screen, control-derived thresholds and completeness.

    exopipe3 photometry --tier deep --run P3S5 --parent-dir DIR --out /fast/gh/refactor_scratch/phot/Run_P3S5   (campaign)
    exopipe3 photometry --tier deep --run P3S5 --parent-dir DIR --epochs 04h_2025-10-14 --out ...                (one hour)
    exopipe3 photometry --tier snapshot --stages measure --cells 18h_2025-04-11 --out ... --work /fast/...      (one cell)
    exopipe3 photometry --tier snapshot --stages evaluate --stage1 ROOT --eval-tag 20261013 --out ...          (campaign)
    exopipe3 photometry --tier snapshot --stages cutouts --cells '18h_*' --cutout-root NEW --out ...              (regeneration)
    exopipe3 photometry --tier deep --stages cutouts,cutmeasure --cells '08h_*' --cutout-root NEW --tier-out NEWF --out ...
    exopipe3 photometry --tier sublst --stages cutouts,cutmeasure --cells 08h_46MHz --cutout-root NEW --tier-out NEWF --out ...
    exopipe3 photometry --tier snapshot --stages cutouts,measure --cells 18h_2025-05-05 --in-place          (served, in place)
    exopipe3 photometry --tier snapshot --stages cutouts,measure --targets ADHOC=list.csv --cutout-root R --out O (ad hoc)
    exopipe3 photometry --tier snapshot --campaign --out ...        (a new cutout generation and its stage 1: lib/photometry/
                                                                     campaign.py, generation photometry_campaign.GENERATION)
    python -m exopipe.phase3.lib.photometry.campaign check --out ... (the campaign's complete-when content test, read only)

Per hour vs intermittent (DESIGN 12): per hour, --epochs <LST>_<date> measures ONE night of one LST hour - deep: the
frames, stage and measure stages over every band of that LST, restricted to that night (the Stokes V 3x noise gate still
decided over the cell's full night list), on the frames of the hour's PUBLISHED search attempts (the shared resolver,
lib/catalog/incremental_deep.hour_attempts, as the per-hour deep catalog reads them; not the searched run's links, which
never gain a new night: a departure from production, which has no per-hour photometry); snapshot: the measure stage of
that night cell (the snapshot-cell chain step after `search --tier snapshot`). The evaluation (thresholds from the
controls, completeness, the >= 4 sigma lists) is a CAMPAIGN step over a whole measurement (intermittent, DESIGN 12.2):
deep `--stages evaluate` on a run directory, snapshot `--stages evaluate` over the measured cells. Item kinds
(core/cells): deep cell 04h_Full (--cells), epoch 04h_2025-10-14 (--epochs), snapshot night cell 18h_2025-04-11[_<band>]
(--cells / --epochs). Tier sublst: the 10-minute tier cutouts and their forced measurement only, named with --stages (no
default); any other stage refused (no production engine).

Deep tier (lib/photometry/steps_deep.py). --out = the RUN directory (default <photometry.OUT_ROOT[deep]>/Run_<label>).
Inputs:  the searched run (--src-run DIR or --run LABEL -> <paths.TRANSIENTS_ROOT>/Run_<LABEL>; required, no default):
         iresid/ vresid/ <cell>/<date>_<S>_redo_resid_<band>.fits; the cell roots of photometry_frames.ROOTS_CSV
         (coadd_final/PB_deep_R075_<band>.fits for Stokes I, PB_deep_<band>.fits for V, weights.csv, the R075 master for the
         parent digest); the parent catalogues (--parent-dir, required: master_R075_<lst>_<band>.gaul.csv + .gen.json); the
         sample lists (photometry.SAMPLE_FILES, sha1-pinned); data_decisions.csv; the solar audit; parent_curve_tables.json.
Outputs: frames_07.csv (photometry_frame_list); stage: frames_09.csv (photometry_frame_list), stage_list.txt
         (photometry_stage_list), node-local copies under --stage-root; out/forced_NNN.csv.gz (photometry_table),
         out/blank_NNN.csv (photometry_blank_null), out/frames_NNN.csv (photometry_admission), NNN = shard; per hour
         hour_account.csv (photometry_hour_account: one row per (cell, Stokes, night), measured or why not); out/eval/
         {exceedance, thresholds, completeness, targets_ge4, targets_above_threshold}.csv + exceedance.png (photometry_eval).
Stages:  frames (deep_forced_frames.py in place, on the host that reads the cell roots), stage (copies the inputs this host
         cannot read; skipped when every input is readable), measure (deep_forced_phot.py, one child per shard owning cells,
         one BLAS thread each), evaluate (deep_forced_eval.py). Units: frames, stage, measure.shard_NN, evaluate; per hour also
         hour (the account) and one refused unit hour.<cell> per cell it cannot account for as measured or as a verdict on
         the night.

Snapshot tier (lib/photometry/steps_snapshot.py). --out = the snapshot forced root (default photometry.OUT_ROOT[snapshot]).
Inputs:  the photometry cutouts of the SERVED GENERATION <cutout root>/<sample>/<band>/<object>/<object>_<LST>_<UTC>_<S>.fits
         (default photometry.CUTOUT_ROOTS[snapshot] = photometry_gen6; class photometry_cutout, its content test reported per
         band); the gen-4 Master catalogues; evaluate: the stage-1 files (--stage1, default <out>/photometry.STAGE1_DIR =
         stage1_gen6),
         the search's noise medians and runinfo (paths.SNAPSHOT_FLEET_OUT), the curve constants, the tier-3 pin,
         data_decisions.csv, the refused-cell list.
Outputs: <STAGE1_DIR>/<cell>/forced_<sample>_<band>_<S>.npz (photometry_snapshot_npz) + forced_manifest.csv (photometry_manifest);
         eval_<tag>/ and eval_wb_<tag>/ (photometry_eval: exceedance, thresholds, thresholds_grid, completeness, targets_ge4,
         refused_cells, cells, drops), refused_cells_<kind>_<tag>.csv, zones_recomputed_<tag>.csv (photometry_zone_flags).
Stages:  measure (snapshot_forced_phot.py per band, --band-procs at once, node-local work dir: --work or the site
         SCRATCH_ROOT), evaluate (snapshot_forced_eval.py --kind sb and wb, then the zone flags). Units: measure.<cell>
         (measure.<cell>.<band+band> for a band subset), evaluate.<kind>.<tag>, evaluate.zones.<tag>.

Cutouts, every tier (lib/photometry/steps_cutouts.py; named in --stages, never a default): snapshot cutouts per (night cell,
band) = the 10-s cubes cut from the consolidated flow cubes by the search's own path (in place, --cutouts-from-cubes); deep /
sublst cutouts per <LST>_<band> = photometry_tier_cutouts_20261025.py, cutmeasure per LST = photometry_tier_forced_20261026.py
(in place). Written into a cutout generation (--cutout-root; cutmeasure: --tier-out) through a staging directory: identity with
the source checked first, then ONE FILE PER (sample, band, object, LST, date, Stokes) (C-STALE; --fresh quarantines superseded
files), then a per-unit manifest <root>/_manifest/<10s|deep|10min>/... (photometry_cutout_manifest) whose content tests run on
the staged files before anything is placed; the files a placement replaces move to a quarantine directory first, and a
refusal after that puts everything back. The SERVED roots (the defaults photometry.CUTOUT_ROOTS of the tier, TIER_FORCED_ROOTS) only with
--in-place, the measurement on the new cutouts chained in the same invocation (C-INPLACE; production's rule: a regeneration
writes a new root, never over the served product); a snapshot regeneration in place covers whole cells, since the chained
measure rewrites a cell's served stage 1 (its full-band manifest) only as a whole. --targets TAG=CSV[,TAG=CSV] (+ --planets):
an ad-hoc target set for cutouts and measure (P3_SNAP_CUTOUT_SAMPLES), into its own roots only (PHOT-ADHOC).
Records: <out>/_records/photometry/<unit>.json; engine logs <out>/_records/photometry/logs/. No marker files.
--dry-run: prints the plan and writes nothing; exit 2 when a gate would refuse (the plan names it), else 0. A stage whose
  inputs an EARLIER stage of the same invocation writes (stage/measure after frames, evaluate after measure) is planned from
  that stage's outputs, not from records on disk.
Failure modes (exit 2 = refused, the gate named in the record; 3 = nothing to do; 1 = error):
  run level: PHOT-ENV (caller environment sets P3S*/DEEP_FORCED_*/SF_*/FORCED_TEST_*/SUBLST_*), PHOT-SAMPLE-PIN (a sample
  list differs from its pinned sha1), PHOT-SUBLST-NO-ENGINE, PHOT-FULL (snapshot Full), a missing pinned input.
  deep: F-SRCRUN, F-PARENTDIR, a cell root not readable here; F-PARENTS / F-PB / F-NOFRAMES per cell (item refusals, the
  run goes on); F-NOFRAMES for every cell (exit 3); S-STAGE (copy failed or incomplete); M-CHAIN (no done record of the
  previous stage, a frame list changed since its record, a staged list made from another frame list, inputs not readable
  without a stage, shards missing, forced or blank files no shard record lists); F-NOFRAMES vs F-PARENTS/F-PB when the
  frame-list engine wrote no row (exit 3 only when no selected cell has a search frame, else refused); E-ORDER /
  E-POSCOLS / E-RADIO (the evaluation's own refusals); M-NOISE per hour (item refusal). Per hour, after measure, one refused
  unit hour.<cell> that names its cell, so that the chain records the step as cells-refused and goes on (core/runner.
  cell_refusals): F-MISSING (a (cell, Stokes) neither measured nor explained by any record), F-UPSTREAM (the deep search or
  the deep co-add's admission refused it: the record is quoted), F-PARENTS / F-PB (this step refused it), UPSTREAM-REFUSED (an
  earlier step of this chain item did). A night refused by a verdict (data_decisions, a refusal ledger of the search, M-NOISE, an
  admission reason of the engine) or without input upstream is named in the account and is complete, as in the search.
  Per hour, before the first stage: M-STRAY: --out holds files of a night --epochs does not name, or shard files and nothing
  that says of which hour. The shards of an earlier run of the same hour that are not this frame list's (another cell under
  the number, no such number, cut short) are moved to <out>/quarantine_superseded_photometry_<run id>/stray/ before any
  shard is measured.
  deep (not cutouts, cutmeasure): M-LOCK (another run holds --out), M-BLAS (no threadpoolctl: this process measures its units in
  threads and must hold BLAS to one).
  snapshot: SM-NOCUT (no cutout: exit 3), SM-DONE (a band refused, a REFUSED manifest row, no ok row; a crash = error),
  SM-SUBSET (a band subset over a full-band manifest), SM-STALE (npz of measured bands not rewritten; --fresh moves them
  to <out>/quarantine_superseded_photometry_<run id>/<cell>/ with a sha256 manifest - never deleted), SE-LISTED, SE-NONE,
  SE-DONE (a cell without a complete stage 1), the evaluation's own refusals, Z (no targets_ge4 rows, or a recomputed
  zone screen differs: the zone-flag file is not written).
  cutouts: C-CELLS (no --cells; a tier cell the tool does not know), C-HOST (the tier tool's inputs not readable on this
  host), C-TIER-ROOT (no served cutout root for the tier), C-ROOT (a retired generation; a production root in the window),
  C-INPLACE (a served root without --in-place, or another tier's served cutout root;
  --in-place without its measurement chained, or - snapshot - over a band subset, another manifest name, an --index, or a
  cell the chained measure does not select), C-RUN (--src-run other than the tier tool's deep run), C-NOCUBE / C-EXCLUDED /
  C-NOCUT (exit 3 per unit; C-STALE when the root still holds that (cell, band)'s files; a snapshot C-EXCLUDED before any
  engine starts), PHOT-EXCL-FILE / PHOT-EXCL-READERS (snapshot: an engine's exclusion reader failed, read another file, or
  disagrees with core/exclusions), C-ENGINE (the engine refused the unit; the group search did not build the wideband),
  C-NAMES, C-WRITE (a staged file whose fsync fails, whose on-disk size is not the size its headers imply, or that holds a
  hole), C-COUNT (snapshot: the staged files per Stokes do not account for the engine's count), C-IDENTITY, C-CONTENT /
  CM-CONTENT (the staged products' content tests), C-STALE (--fresh), C-PLACE (a failure while placing: every move undone),
  PHOT-ADHOC (an ad-hoc set into or under a served root, or with frames / stage / deep measure / evaluate), INJECTED-RUN
  GUARD (an injected run writing a root outside scratch). A unit that errors is recorded and the stage goes on with the next
  unit (exit 1 at the end). Ctrl-C or SIGTERM (cli.Terminated) during a placement undoes it (the unit recorded
  'interrupted'); the run then stops.
  campaign (--campaign): CP-SCOPE (a flag a campaign does not take: --cutout-root, --stage1, --scopes, --index,
  --manifest-name, --targets, --planets, --in-place; a band-suffixed cell; another tier), CP-STAGES (a stage other than
  cutouts, measure), CP-GEN (photometry_campaign.GENERATION not a generation name or the served one), CP-ENUM (the unit list
  cannot be read: rescale records, the subband engine's exclusion reader), CP-SPACE (quota headroom - bytes or files - or
  free space below a floor, or unreadable: at the start the campaign does not start; before a unit that unit and every later
  one refuse), CP-PIN (an engine file changed since the campaign start, or since the pin of the campaign this --out holds -
  a later invocation continues it only with the same engine code and cutout root (CP-GEN), unless --new-campaign -, or a unit
  ran another version: that unit is recorded refused and every later one refuses); stage 1 per cell and band kind: SM-HELD
  (a cutouts unit of the kind refused, failed, without a record, or a held subband: only that cell's kind waits; a unit whose inputs a gate refused - C-FLUXSCALE before the engine - is a
  GAP: the kind's stage 1 is not run, and the complete-when check lists it, COMPLETE with N gaps), SM-NOBAND (no input:
  every unit of the kind terminal and none wrote a cutout - the outcome 'no wideband' / 'no subband' recorded).
  Any failing content test refuses its unit.
"""
import importlib
import os
import sys

SUMMARY = 'photometry of input samples (HWJ, 10 pc; snapshot also LPT; flare/UCD and 25 pc listed, not measured): deep and snapshot'
TIERS = ('deep', 'snapshot', 'sublst')
SELECTORS = ('tier', 'cells', 'scopes', 'stokes', 'run_label', 'exclude_cells', 'epochs')
# The step's resume hash (cli.step_sections). photometry_campaign is not in it: its knobs are operational (space floors,
# timeouts, the I/O guard) and its GENERATION changes the roots, which every unit records as its inputs and outputs.
CONFIG = ('photometry', 'photometry_frames', 'photometry_measure', 'photometry_evaluate', 'photometry_cutouts',
          'photometry_phase2', 'photometry_fluxscale', 'catalog_snapshot', 'runner')
WRITES = True
_TIER_MODULES = {'deep': 'exopipe.phase3.lib.photometry.steps_deep', 'snapshot': 'exopipe.phase3.lib.photometry.steps_snapshot',
                 'sublst': 'exopipe.phase3.lib.photometry.steps_cutouts'}



def space_gate(args, out):
    """The space gate of this invocation (cli.space_gate_of): a campaign (--campaign) writes its cutout generation on
    photometry_campaign.SPACE_FILESYSTEM and keeps its own floors (photometry_campaign: 2 TiB, 200000 files, 120 TB; read before
    every unit, RECHECK_S 0); the campaign reports this gate's verdict and reads no lfs itself (lib/photometry/campaign.space).
    Any other invocation: --out with the floors of section space."""
    if getattr(args, 'campaign', False):
        from exopipe.phase3.config import CFG
        return [out, CFG.photometry_campaign.SPACE_FILESYSTEM], 'photometry_campaign'
    return [out], 'space'

def add_arguments(p):
    g = p.add_argument_group('stages (deep: cutouts,cutmeasure,frames,stage,measure,evaluate; snapshot: cutouts,measure,'
                             'evaluate; sublst: cutouts,cutmeasure; default photometry.DEFAULT_STAGES - cutouts and cutmeasure '
                             'only when named, sublst always named; with --epochs the per-hour set photometry.EPOCH_STAGES)')
    g.add_argument('--stages', metavar='LIST', help='stages to run, in tier order whatever the order given')
    g.add_argument('--from', dest='stage_from', metavar='STAGE', help='first stage of the selected list')
    g.add_argument('--until', dest='stage_until', metavar='STAGE', help='last stage of the selected list')
    d = p.add_argument_group('deep tier')
    d.add_argument('--src-run', metavar='DIR', help='the SEARCHED deep run directory (required unless --run LABEL)')
    d.add_argument('--parent-dir', metavar='DIR', help='the Robust -0.75 parent catalogue directory the deep table pass used '
                                                       '(frames stage; required); the value `pass` '
                                                       '(catalog.PARENT_FROM_PASS) resolves the snapshot of the --run '
                                                       'deep run\'s latest finished table pass (gate P-PASS refuses '
                                                       'otherwise; the per-hour chain passes it)')
    d.add_argument('--frames', metavar='FILE', help='measure/evaluate from this frame list instead of the frames/stage '
                                                     'record (e.g. a list built by the deep chat; its sha1 is recorded)')
    d.add_argument('--shards', type=int, help='measure: shards (default photometry_measure.SHARDS[deep] = 32; another value '
                                              'changes the blank-sky rows and is recorded as a config override)')
    d.add_argument('--stage-root', metavar='DIR', help='stage: node-local root of the copies (default --work or the site '
                                                       'SCRATCH_ROOT + photometry_frames.STAGE_SUBDIR)')
    cu = p.add_argument_group('cutouts (every tier)')
    cu.add_argument('--cutout-root', metavar='DIR', help='the cutout generation measured (snapshot measure, cutmeasure) and '
                                                         'written (cutouts): default photometry.CUTOUT_ROOTS[tier], the '
                                                         'served one')
    cu.add_argument('--tier-out', metavar='DIR', help='cutmeasure: the tier forced root of every sample (default '
                                                      'photometry.TIER_FORCED_ROOTS, per sample as served)')
    cu.add_argument('--targets', metavar='TAG=CSV[,TAG=CSV]',
                    help='an AD-HOC target set replacing the named sample lists for cutouts, snapshot measure and the '
                         'deep / 10-minute cutmeasure (passed to the engines as P3_SNAP_CUTOUT_SAMPLES; columns '
                         'common_name|name, ra_current|ra, dec_current|dec); never into a served root (give --cutout-root / '
                         '--out, and --tier-out for cutmeasure); not evaluated')
    cu.add_argument('--planets', action='store_true', help='with --targets: cut the planets too (P3_SNAP_CUTOUT_PLANETS=1)')
    cu.add_argument('--in-place', action='store_true',
                    help='cutouts / cutmeasure: regenerate the SERVED generation itself (photometry.CUTOUT_ROOTS[tier], TIER_FORCED_ROOTS '
                         '- refused without this flag: a regeneration writes a new root), its measurement chained in this '
                         'invocation (snapshot: --stages cutouts,measure into the served stage 1, whole cells only - no '
                         '<cell>_<band>, --scopes, --manifest-name or --index; deep / sublst: --stages cutouts,cutmeasure '
                         'without --tier-out)')
    s = p.add_argument_group('snapshot tier')
    s.add_argument('--campaign', action='store_true',
                   help='cutouts + measure of a NEW generation (photometry_campaign.GENERATION; its cutout root and stage-1 '
                        'directory derive from it): the units listed from the flow cubes, the engine code pinned, space and '
                        'the I/O guard checked before each unit, each cell\'s stage 1 per band kind once its cutouts units '
                        'are terminal (lib/photometry/campaign.py). --cells / --epochs narrow it to whole night cells')
    s.add_argument('--new-campaign', action='store_true',
                   help='with --campaign: start a new campaign under this --out although one is recorded there with another '
                        'engine pin or cutout root (without it such an invocation refuses, CP-PIN / CP-GEN); its check then '
                        'calls every unit done under the old pin incomplete, and the run cuts them again')
    s.add_argument('--index', metavar='FILE', help='measure: listing of cutout paths relative to --cutout-root')
    s.add_argument('--band-procs', type=int, help='measure: band processes at once in a cell (default '
                                                  'photometry_measure.BAND_PROCS[snapshot] = 8)')
    s.add_argument('--manifest-name', help='measure: name of the merged manifest (default forced_manifest.csv; a band '
                                           'subset needs another name when a full-band manifest exists)')
    s.add_argument('--stage1', metavar='DIR', help='evaluate: the stage-1 root (default <out>/photometry.STAGE1_DIR)')
    s.add_argument('--kinds', help='evaluate: sb, wb or sb,wb (default photometry_evaluate.KINDS[snapshot])')
    s.add_argument('--survey-cells', type=int, help='evaluate: survey size for the survey thresholds (default '
                                                    'photometry_evaluate.SURVEY_CELLS[snapshot] = 402; a RULED key: another '
                                                    'value needs --ruling-for or a non-production --out, and is recorded as '
                                                    'a config override)')
    s.add_argument('--refused-cells', action='append', metavar='KIND=FILE',
                   help='evaluate: the per-kind cell,reason list of cells refused before evaluation (e.g. the '
                        'refused_cells_sb_<tag>.csv of a production evaluation, to replay it); it must list every cell '
                        'photometry_evaluate.REFUSED_CELLS refuses for that kind among the selected cells (generation-4 '
                        'corrupt cutouts: a pinned cell whose stage-1 manifests name no generation-4 file is not '
                        'refused). Default: that pinned file plus the cells whose measure unit was refused')
    s.add_argument('--eval-procs', type=int, help='evaluate: cells evaluated at a time (--nproc; outputs identical)')
    s.add_argument('--eval-tag', help='evaluate: output directories eval_<tag>, eval_wb_<tag> (default the UTC date)')


def default_out(args):
    from exopipe.phase3.config import CFG
    tier = getattr(args, 'tier', 'deep')
    if tier == 'deep':
        return importlib.import_module(_TIER_MODULES['deep']).default_out(args)
    if tier in ('snapshot', 'sublst'):         # sublst: the tier cutout / cutmeasure records beside the snapshot ones
        return CFG.photometry.OUT_ROOT['snapshot']
    return '/tmp/exopipe3_photometry_%s' % tier


def keyed_no_bytecode():
    """A run holding an allowance key (the per-hour 'photometry:deep:epoch') writes no Python bytecode:
    PYTHONDONTWRITEBYTECODE=1 in the environment every engine inherits (core/legacy.run copies os.environ), and none in
    this process. The in-place engines import modules beside them and under the legacy package (deep_forced_phot.py:
    gate_inputs, deep_forced_radio under paths.OPS_ROOT; exopipe.phase3.* under /lustre/gh/main/exopipe), whose
    __pycache__ lies outside the key's roots; a stale one would be rewritten by a write no guard sees. As
    steps/serve.keyed_no_bytecode (PR #265) for the cumulative serve. True when set (a keyed run), else False."""
    from exopipe.phase3.config import CFG
    if not getattr(CFG, 'allow_key', None):
        return False
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    sys.dont_write_bytecode = True
    return True


def run(args, run):
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.photometry import steps_common as K
    keyed_no_bytecode()                    # a keyed run: no __pycache__ written beside the engines' imported code
    K.gate_tier(args.tier, args.stages)
    K.gate_env()
    K.gate_samples(args.tier)
    c = K.cfg()
    m = c.photometry_measure
    if args.tier == 'deep':
        K.gate_pinned_inputs([c.photometry_frames.ROOTS_CSV, m.PARENT_TABLES['deep'], m.SOLAR_AUDIT['deep'],
                              c.paths.DATA_DECISIONS])
    elif args.tier == 'sublst':
        K.gate_pinned_inputs([c.photometry_frames.ROOTS_CSV, c.paths.DATA_DECISIONS])
    else:
        e = c.photometry_evaluate
        K.gate_pinned_inputs([e.REFUSED_CELLS['snapshot'], e.DEEP_SEARCH_PIN['snapshot'], c.paths.DATA_DECISIONS,
                              c.catalog_snapshot.CURVE_CONSTANTS])
    try:
        flag_overrides(args, c)
        if getattr(args, 'campaign', False) and not (args.stages or args.stage_from or args.stage_until):
            args.stages = 'cutouts,measure'            # a campaign's stages (CP-STAGES refuses others)
        stages = K.resolve_stages(args, args.tier)
        if getattr(args, 'campaign', False):
            from exopipe.phase3.lib.photometry import campaign as CP
            CP.gate_args(args, stages)
        elif getattr(args, 'new_campaign', False):
            raise record.Refusal('CP-SCOPE: --new-campaign starts a new campaign: it needs --campaign')
        if 'cutouts' in stages and not getattr(args, 'targets', None):
            K.gate_samples(args.tier, cut=True)        # the cutters read photometry.SAMPLES_CUT (LPT in every tier)
        gate_adhoc_stages(args, stages)
        gate_in_place_stages(args, stages)
        K.plan(run, 'photometry --tier %s: stages %s; out %s%s' % (args.tier, ','.join(stages), run.out_root,
                                                                   ' (dry run: nothing written)' if run.dry_run else ''))
        rc = importlib.import_module(_TIER_MODULES[args.tier]).run_tier(run, args, stages)
    except ValueError as e:
        print('error: %s' % e, file=sys.stderr)
        return record.EXIT_ERROR
    if run.dry_run:            # the plan printed; a gate the real run would hit makes the dry run exit 2 as well
        wr = getattr(run, 'photometry_would_refuse', [])
        if wr:
            print('dry run: %d gate(s) would refuse: %s' % (len(wr), '; '.join(wr)[:600]), file=sys.stderr)
            return record.EXIT_REFUSED
        return record.EXIT_DONE
    return rc


ADHOC_STAGES = {'snapshot': ('cutouts', 'measure'), 'deep': ('cutouts', 'cutmeasure'), 'sublst': ('cutouts', 'cutmeasure')}


def gate_adhoc_stages(args, stages):
    """PHOT-ADHOC: an ad-hoc target set (--targets, --planets) applies to the cutouts and the measurement on them (the engines
    read P3_SNAP_CUTOUT_SAMPLES); the deep frame-table chain reads the pinned lists by literal path and the evaluation is
    defined on the tier's measured samples (photometry.SAMPLES_MEASURED[tier]) - selecting one of those with --targets
    refuses."""
    from exopipe.phase3.core import record
    if not (getattr(args, 'targets', None) or getattr(args, 'planets', False)):
        return
    if getattr(args, 'planets', False) and not getattr(args, 'targets', None):
        raise record.Refusal('PHOT-ADHOC: --planets adds the planets to an ad-hoc target set (--targets); without one the '
                             'planets are cut anyway')
    bad = [s for s in stages if s not in ADHOC_STAGES.get(args.tier, ())]
    if bad:
        raise record.Refusal('PHOT-ADHOC: --targets applies to the stages %s of tier %s, not %s'
                             % (','.join(ADHOC_STAGES.get(args.tier, ())), args.tier, ','.join(bad)))


def gate_in_place_stages(args, stages):
    """C-INPLACE: --in-place applies to a stage that writes a served root (cutouts, cutmeasure); with neither selected it would
    mean nothing - refused (the stages check the rest: steps_cutouts.gate_in_place)."""
    from exopipe.phase3.core import record
    if getattr(args, 'in_place', False) and not {'cutouts', 'cutmeasure'} & set(stages):
        raise record.Refusal('C-INPLACE: --in-place applies to the cutouts / cutmeasure stages (selected: %s)'
                             % ','.join(stages))


def flag_overrides(args, c):
    """--shards and --survey-cells change products (the blank-sky rows; the survey thresholds), so a value other than the
    config one is applied AS a config override (photometry_measure.SHARDS[deep], photometry_evaluate.SURVEY_CELLS[snapshot]):
    recorded in every unit record's config_overrides and config hash, and a RULED key refuses without --ruling-for or a
    non-production --out (config._authority) - never a silent flag."""
    from exopipe.phase3.config import ConfigRefusal
    from exopipe.phase3.core import record
    for flag, dotted, val, cur in (('--shards', 'photometry_measure.SHARDS[deep]', args.shards,
                                    c.photometry_measure.SHARDS['deep']),
                                   ('--survey-cells', 'photometry_evaluate.SURVEY_CELLS[snapshot]', args.survey_cells,
                                    c.photometry_evaluate.SURVEY_CELLS['snapshot'])):
        if val is not None and val < 1:
            raise ValueError('%s %d: must be >= 1' % (flag, val))
        if val is not None and val != cur:
            try:
                c.set(dotted, str(val), source=flag)
            except ConfigRefusal as e:
                raise record.Refusal('%s %s: %s' % (flag, val, e))
