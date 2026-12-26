"""exopipe3 catalog - candidate catalogues: harvest, merge, conformance, fitted positions, selection, association, multiples
fork, identity, localizations, names (deep); the sub-LST catalogue chain; the snapshot batch chain.

Use (per hour vs intermittent, DESIGN 12):
  per hour      exopipe3 catalog --tier deep --incremental --run P3S5 --epochs 04h_2025-10-14   under design B (the chain's
                line): ONE night of one LST hour on the frozen all-nights deep state - a gate on that state, the night's view
                of the published attempts, the night pass (preflight..select, the frozen pulsar evidence), the incremental
                grouping with the night, the delta builds (lib/catalog/incremental_deep.py; --out = the night's directory,
                catalog_incremental.DEEP_NIGHT_DIR). Under production's grouping: add one hour's detections to the
                cumulative deep catalogue by the whole-set replay (lib/catalog/incremental.py)
                exopipe3 catalog --tier sublst --incremental --epochs 17h_2025-05-08   the 10-minute tier of ONE night of
                one LST hour on the frozen all-nights state: a gate on that state, the night pass, the incremental
                grouping with the night, the delta builds and the catalog views (lib/catalog/incremental_sublst.py;
                --out = the night's directory, catalog_sublst.NIGHT_DIR)
                exopipe3 catalog --tier snapshot --incremental --epochs 12h_2024-12-21   10-s/1-min tiers: the per-cell
                pre-chain stage (prefit loop + tie pass) of the night cell; the cross-cell association refuses (SI-G9,
                no ruled design) - lib/catalog/incremental_snapshot.py
  on demand     exopipe3 catalog --tier sublst --audit ID --audit-ruling LEDGER_ID --audit-reason TEXT --audit-nights ...
                the periodic audit pass of the 10-minute tier: grouped nights judged again on the current code after a ruling
                changed a filter (lib/catalog/audit_sublst.py; --out = <night directories>/_audit/ID)
  intermittent  exopipe3 catalog --tier deep --run P3S5                     the full deep publish pass, preflight..fork
                exopipe3 forced --tier deep --run P3S5 ...                  forced photometry into the tier catalogues
                exopipe3 catalog --tier deep --run P3S5 --from union        union, identity, localizations, transient list
                exopipe3 catalog --tier sublst --lsts 05h ...  /  --tier snapshot --run Run_SNAP... --cells @CELLS
  unit of work  deep: the run (units <label>.<stage>, <label>.associate.<K>, <label>.fork.<S>); sub-LST: one LST of
                one arm; snapshot: the batch run. --cells on the deep tier is a TEST filter (needs --out outside the
                production roots).

Deep stages (--stages / --from / --until; default preflight..fork because `forced` runs between fork and union):
  preflight  per-pass parent-catalogue snapshot of every installed cell on its CURRENT master (ops/p3s5_parent_union.py);
             a cell without one REFUSES, naming `exopipe3 masters --tier deep --stages sources --cells ...` (parents are
             built only by masters); the install lease is held from here to the fork I content test
  harvest    the published search attempts (ops/p3s3_sources.py); pulls any not yet harvested (production only)
  merge      merge gate + staleness gate (ops/p3s3_merge.py, ops/p3s3_stale_exclusions.py)
  conform    publish-side conformance (ops/p3s2_conform.py, P3_CONFORM_SIZE=0, the parent snapshot)
  fitpos     fitted detection positions on the searched frames (ops/deep_fit_positions.py; P3S* labels)
  multiples  the bright-source tables of sources detected more than once (lib/catalog/multiples_tables.py): a detection only
             the singles' table removes joins the catalog when the multiples' table keeps it and its group holds a repeat in
             its own band; no-input unless catalog_grouping.MULTIPLES_TABLES names 'deep' (the parity file runs production's fork)
  select     selection (ops/select_v3.py, verdicts from master_catalog.csv), ephemeris filter (ops/p3s2_ephem_filter.py),
             split by Stokes and tier (ported)
  group      item F.3: design B grouping of every detection of each Stokes (lib/catalog/grouping_stage.py; units
             <label>.group.<S>) - identities, the multiples level, stable IDs (state <run>/_grouping_state/, the first run
             needs --group-new-state); no-input under catalog_grouping.GROUPING 'production' (the parity file)
  associate  per catalogue key V_wb, I_wb, V_sb, I_sb: association, identity merge, E statistic, promotion, unique
             J-names (ops/build_source_catalogs_v3.py; under design B the builder in place with the grouping's identities and
             the one multiples rule, lib/catalog/wraps/builder_grouping.py)
  fork       the multiples fork per Stokes, run + its content test (ops/multiples_fork.py run|check); no-input under
             catalog_grouping.MULTIPLES_RULE 'one-rule' (ONE multiples rule on every tier, Gregg 2026-10-27)
  union      the four primary tiers into source_catalogs/ (ported, D9: one row per (Stokes, source_id), 'stokes' column)
  identity   one identity per source across tiers and Stokes (ops/p3s3_identity.py); under design B the grouping's identity
             per Stokes, written from it (lib/catalog/grouping_stage.identity_writeback; p3s3_identity.py not run)
  localize   combined positions per identity (ops/build_localizations.py)
  list       TRANSIENT_LIST_<label>_<UTC>.csv + _latest (ops/p3s2_transient_list.py)

Inputs (deep): the search state <paths.OPS_ROOT>/<label>_state (published_<S>.csv, markers_<S>/), the published attempts
  under the collect roots, the masters paths.COADD_SB_ROOT (lwacalim07), the parent catalogues masters --stages sources
  built, the archived searched frames, the bright-parent tables, data_decisions.csv (core.exclusions), the sample
  catalogues; and, for every stage, ONLY the files its predecessor stages' run records list (no glob decides an input;
  DESIGN 11.5). Every exopipe_ops module runs IN PLACE through core.legacy.run (site interpreter catalog.DEEP_PYTHON).
Outputs (deep, in the run dir = --out, production relative paths): master_catalog*.csv, v_deep_ledger.csv,
  v_deep_images.csv, selected_*.csv, source_catalogs_<K>/, fork_<S>/, source_catalogs_<S>_f{wb,sb}/, source_catalogs/
  (union, localizations), TRANSIENT_LIST_*.csv; records <out>/_records/catalog/<label>.<stage>.json and stage
  directories <out>/_records/catalog/<label>/stage_<stage>/ (fresh each run; previous products moved aside, never
  deleted). Product classes: parent_snapshot, harvest_manifest, merged_record, conformant_catalog, frame_table,
  fitted_catalog, multiples_catalog, selection, grouping_table, grouping_state, source_catalog, fork_catalog, union_catalog, identity_table,
  localization_table, transient_list (+ candidate_catalog; the sub-LST and snapshot classes come with their tier modules).
  Grouping (design B): grouping_<S>/ (detections, identities, multiples, summary, events) and the state <run>/_grouping_state/.
Failure modes: exit 2 = refused by a gate, named in the record: binding check (a config literal the in-place module does
  not carry), an override of a bound or protected key, a predecessor record not current (re-run from that stage), a
  stale file the in-place module would glob, parent snapshot incomplete (D-G1), unharvested attempts outside production
  (D-G3), merge gate (D-G4..D-G8), conformance (D-G9..D-G16), fitted positions (D-G17), selection (D-G18), builds
  (D-G19), fork (D-G20, D-G23), union..list (D-G21; D-G22 no forced record newer than the builds; partial --stokes),
  grouping (D-G24: no state without --group-new-state, a re-searched window in incremental mode, the grouping's content
  tests, a builder input the grouping does not hold as selected).
  The chain stops at the first stage that does not end done. Exit 1 = error; 3 = nothing to do.
Writes outside --out: none when --out is outside the production roots (the search state is copied under
  <out>/_state/, the parent snapshot goes under <out>/_parents/); a production run also edits the search markers
  (staleness gate) and pulls unharvested attempts (harvest), as production does today.
Other tiers: sub-LST and snapshot run lib/catalog/tier_sublst.py / tier_snapshot.py (their flags are prefixed --sublst-,
  --snap-). The 10-minute grouping (item F.3): `--tier sublst --stages group --group-omission O` groups the published LST
  runs' detections (or --group-input DIR's) left after the deep omission O (the omit stage's --out; production's order,
  decision table then drop then identities: sublst_cumulative.sh:99-107) into catalog_grouping.SUBLST_DIR, ONE tier-wide
  grouping; every LST's build stage reads it and drops the same OMIT cells from its input (lib/catalog/grouping_stage.py).
  In the refactor window the snapshot per-tier localization belongs to `serve`, the fit-store row quarantine to
  `archive`, the sub-LST and deep parent catalogues to `masters --stages sources` (refactor decisions 2026-10-13).
Deep omission of the short tiers (lib/catalog/deep_omission.py; Gregg 2026-10-24, R-GREGG-20261024-DEEP-OMISSION-DESIGN-
  APPROVED-AND-10MIN-HOLD-RELEASED): `--tier snapshot --stages omit --omit-runs RUN,RUN` (the served batch runs a combined view
  assembles) and `--tier sublst --stages omit --lsts ...` (the published LST runs of the cumulative) - the decisions from the
  deep refusal record and the tier's own data, the drop and its record (deep_omission.csv, deep_omission_dropped.csv,
  deep_omission_summary.txt; classes omission_decisions, omission_record); unit '<--run or tier label>.omit'. It sits where the
  cumulative product is assembled: after each unit's chain and pages, before the cumulative catalogues, identities and pages
  (the 10-minute cumulative build of `serve --tier sublst` writes the same table and passes it to the merge, which applies
  the drop). 10-s / 1-minute: the drop is written as the kept product deep_omission_kept.csv (class omission_kept), beside
  the served counts the decisions were made with (deep_omission_served.csv, class omission_served), and is
  APPLIED by the snapshot tier's cumulative step, the combined snapshot view (`serve --tier snapshot --family comb`,
  lib/serve/snapshot_view.py: --view-omit takes this stage's --out, or its own omit stage writes the same products).
  --omit-refusals is an override of the RULED catalog_omission.REFUSALS (--ruling-for or a non-production --out).
The sample catalogs of a snapshot run (cutover row 70, lib/catalog/run_samples.py): the chain stage copies them into the run
  (sample_catalogs/ with its sample_catalogs.json, class sample_catalogs) and the omit stage's re-judging reads that record (G9b
  at the start of the omit stage without it, or when catalog_snapshot.SAMPLES is not the chain's). A run chained before the record
  existed gets it ONCE, on purpose: `--tier snapshot --stages samples-backfill --samples-run RUN --samples-from DIR --samples-why
  TEXT [--samples-ledger ID]` (--out = RUN; unit '<run>.samples-backfill'): the set is staged in the run, re-judged with no
  removals (rejudge.py --reproduce on the staging) and renamed into place only when that reproduces the chain. SB1 not a chain
  run, SB2 a record already there / a catalog missing / a copy not verified, SB3 the staged set does not reproduce the chain (the
  staging removed, no record). The worklist (read-only): `exopipe3 verify sample_catalogs --glob '<root>/Run_SNAP*/'
  --emit-failing FILE` names every run under <root> without a valid record.
"""
import importlib
import sys

SUMMARY = 'harvest, merge, conformance, fitted positions, selection, association, fork, identity, localizations, names; ' \
          'sub-LST chain; snapshot chain'
TIERS = ('deep', 'sublst', 'snapshot')
SELECTORS = ('tier', 'run_label', 'lsts', 'cells', 'stokes', 'exclude_cells', 'epochs')
WRITES = True
CONFIG = ('catalog', 'catalog_merge', 'catalog_conform', 'catalog_fitpos', 'catalog_select', 'catalog_associate',
          'catalog_fork', 'catalog_identity', 'catalog_localize', 'catalog_sublst', 'catalog_sublst_tie',
          'catalog_sublst_veto', 'catalog_snapshot', 'catalog_incremental', 'catalog_omission', 'catalog_grouping',
          'astrometry', 'fitting', 'exclusions', 'paths', 'instrument', 'runner', 'site')

_TIER_ERRORS = {}     # tier -> why its module could not be loaded (reported by run and --help)


def _tier_module(tier):
    try:
        return importlib.import_module(f'exopipe.phase3.lib.catalog.tier_{tier}')
    except Exception as e:                      # written by the catalog-tiers unit; may be absent or broken
        _TIER_ERRORS[tier] = f'{type(e).__name__}: {e}'
        return None


def _incremental_module():
    try:
        return importlib.import_module('exopipe.phase3.lib.catalog.incremental')
    except Exception as e:
        _TIER_ERRORS['incremental'] = f'{type(e).__name__}: {e}'
        return None


def _incremental_snapshot_module():
    try:
        return importlib.import_module('exopipe.phase3.lib.catalog.incremental_snapshot')
    except Exception as e:
        _TIER_ERRORS['incremental_snapshot'] = f'{type(e).__name__}: {e}'
        return None


def select_stages(all_stages, args, default_until=None):
    """The stages to run, in pipeline order, from --stages (exact set) or --from/--until (contiguous range). With neither
    --until nor --stages the range ends at ``default_until`` when it starts at or before it, else at the last stage.
    An unknown stage name raises ValueError (exit 1). Shared by the tier modules (args.stages, args.from_stage,
    args.until_stage)."""
    all_stages = list(all_stages)
    stages, a, b = getattr(args, 'stages', None), getattr(args, 'from_stage', None), getattr(args, 'until_stage', None)
    if stages:
        if a or b:
            raise ValueError('--stages is an exact set: do not combine it with --from/--until')
        want = [s.strip() for s in stages.split(',') if s.strip()]
        unknown = [s for s in want if s not in all_stages]
        if unknown:
            raise ValueError(f'unknown stage(s) {unknown}; stages: {", ".join(all_stages)}')
        return [s for s in all_stages if s in want]
    for s in (a, b):
        if s and s not in all_stages:
            raise ValueError(f'unknown stage {s!r}; stages: {", ".join(all_stages)}')
    i = all_stages.index(a) if a else 0
    if b:
        j = all_stages.index(b)
    elif default_until and default_until in all_stages and i <= all_stages.index(default_until):
        j = all_stages.index(default_until)
    else:
        j = len(all_stages) - 1
    if j < i:
        raise ValueError(f'--until {b} comes before --from {a}')
    return all_stages[i:j + 1]


def add_arguments(p):
    g = p.add_argument_group('stages and modes (every tier)')
    g.add_argument('--stages', help='run exactly these stages, in pipeline order (comma list; see the stage list above)')
    g.add_argument('--from', dest='from_stage', metavar='STAGE',
                   help='first stage of a contiguous range; the predecessor records must be done and current (else exit 2)')
    g.add_argument('--until', dest='until_stage', metavar='STAGE', help='last stage of the range')
    g.add_argument('--incremental', action='store_true',
                   help='per-hour mode: add the --epochs (<LST>_<date>) to the cumulative deep catalogue '
                        '(lib/catalog/incremental.py; results equal a full rebuild over the same epochs); --tier sublst: '
                        'ONE night of one LST hour on the frozen all-nights state (lib/catalog/incremental_sublst.py); the '
                        'deep tier under design B: the same for the deep tier (lib/catalog/incremental_deep.py)')
    d = p.add_argument_group('tier deep')
    d.add_argument('--parents', '--deep-parents', dest='deep_parents', default='snapshot', metavar='DIR|snapshot',
                   help="parent-catalogue directory passed to every stage as P3_PARENT_DIR (as the pass exports it); "
                        "'snapshot' (default) = assemble the per-pass snapshot of the current catalogues in preflight "
                        "(production: catalog.DEEP_PARENT_SNAPSHOT; otherwise under <out>/_parents/); a directory = use it "
                        "(e.g. the production pass's own snapshot in a parity run). Missing cells refuse")
    d.add_argument('--deep-frozen-from', dest='deep_frozen_from', metavar='DIR',
                   help='--incremental under design B (lib/catalog/incremental_deep.py): the all-nights deep pass whose frozen '
                        'state the night stands on (default paths.TRANSIENTS_ROOT/Run_<label>; a scratch pass for the content '
                        'test of design ROW64 section 6 step 7)')
    for tier in ('sublst', 'snapshot'):
        mod = _tier_module(tier)
        if mod is None or not hasattr(mod, 'add_arguments'):
            continue
        tg = p.add_argument_group(f'tier {tier} (lib/catalog/tier_{tier}.py)')
        try:
            mod.add_arguments(tg)
        except Exception as e:
            _TIER_ERRORS[tier] = f'add_arguments: {type(e).__name__}: {e}'
    from exopipe.phase3.lib.catalog import deep_omission
    deep_omission.add_arguments(p.add_argument_group('--stages omit, tiers snapshot and sublst (lib/catalog/deep_omission.py)'))
    from exopipe.phase3.lib.catalog import run_samples
    run_samples.add_arguments(p.add_argument_group('--stages samples-backfill, tier snapshot: the one-time sample-catalog record '
                                                   'of a run chained before it (lib/catalog/run_samples.py)'))
    from exopipe.phase3.lib.catalog import grouping_stage
    grouping_stage.add_arguments(p.add_argument_group('grouping (item F.3): deep stage group; --tier sublst --stages group '
                                                      '(lib/catalog/grouping_stage.py)'))
    from exopipe.phase3.lib.catalog import place_staged
    place_staged.add_arguments(p.add_argument_group('--stages place, tier sublst (lib/catalog/place_staged.py)'))
    from exopipe.phase3.lib.catalog import audit_sublst
    audit_sublst.add_arguments(p.add_argument_group('--audit, tier sublst (lib/catalog/audit_sublst.py)'))
    inc = _incremental_module()
    if inc is not None and hasattr(inc, 'add_arguments'):
        try:
            inc.add_arguments(p.add_argument_group('--incremental (lib/catalog/incremental.py)'))
        except Exception as e:
            _TIER_ERRORS['incremental'] = f'add_arguments: {type(e).__name__}: {e}'
    snapinc = _incremental_snapshot_module()
    if snapinc is not None:
        snapinc.add_arguments(p.add_argument_group('--incremental --tier snapshot (lib/catalog/incremental_snapshot.py)'))
    if _TIER_ERRORS:
        p.epilog = 'not loaded: ' + '; '.join(f'{k}: {v}' for k, v in sorted(_TIER_ERRORS.items()))


def default_out(args):
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.catalog import audit_sublst
    if audit_sublst.wants(args):
        return audit_sublst.default_out(args)
    if getattr(args, 'incremental', False) and args.tier == 'sublst':
        from exopipe.phase3.lib.catalog import incremental_sublst      # the night's own directory (catalog_sublst.NIGHT_DIR)
        return incremental_sublst.default_out(args)
    if getattr(args, 'incremental', False) and getattr(args, 'tier', None) == 'snapshot' \
            and _incremental_snapshot_module() is not None:
        return _incremental_snapshot_module().default_out(args)
    from exopipe.phase3.lib.catalog import incremental_deep
    if incremental_deep.wants(args):          # the deep tier under design B: the night's own directory (DEEP_NIGHT_DIR)
        return incremental_deep.default_out(args)
    if getattr(args, 'incremental', False):
        inc = _incremental_module()
        if inc is not None and hasattr(inc, 'default_out'):
            return inc.default_out(args)
    if args.tier == 'deep' or getattr(args, 'incremental', False):
        return f'{CFG.paths.TRANSIENTS_ROOT}/Run_{args.run_label or CFG.catalog.DEEP_RUN_LABEL}'
    from exopipe.phase3.lib.catalog import deep_omission, grouping_stage, place_staged, run_samples
    if deep_omission.wants(args):
        return deep_omission.default_out(args)
    if place_staged.wants(args):
        return place_staged.default_out(args)
    if run_samples.wants(args):
        return run_samples.default_out(args)
    if grouping_stage.wants(args):
        return grouping_stage.default_out(args)
    mod = _tier_module(args.tier)
    if mod is not None and hasattr(mod, 'default_out'):
        return mod.default_out(args)
    raise ValueError(f'catalog --tier {args.tier}: no default product root (lib/catalog/tier_{args.tier}.py not loaded: '
                     f'{_TIER_ERRORS.get(args.tier, "no default_out")}); give --out')


def run(args, run):
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import cells, record
    from exopipe.phase3.lib.catalog import audit_sublst
    if audit_sublst.wants(args):
        return audit_sublst.run(args, run)
    if args.incremental:
        try:
            epochs = cells.expand_epochs(args.epochs) if args.epochs else None    # items <LST>_<date> (core.cells)
        except ValueError as e:
            print(f'error: {e}', file=sys.stderr)
            return record.EXIT_ERROR
        if args.tier == 'sublst':                  # one night of one LST hour (lib/catalog/incremental_sublst.py)
            from exopipe.phase3.lib.catalog import incremental_sublst
            return incremental_sublst.run(args, run, epochs)
        if getattr(args, 'tier', None) == 'snapshot':      # the 10-s/1-min tiers: the per-cell stage; association refuses
            snapinc = _incremental_snapshot_module()
            if snapinc is None:
                print(f'catalog --incremental --tier snapshot: lib/catalog/incremental_snapshot.py not available '
                      f'({_TIER_ERRORS.get("incremental_snapshot")})', file=sys.stderr)
                return record.EXIT_ERROR
            return snapinc.run(args, run, epochs)
        # the deep tier under design B: ONE night of one LST hour on the frozen all-nights state (design ROW64 option A,
        # lib/catalog/incremental_deep.py); the whole-set replay below serves production's grouping only (it refuses design B)
        from exopipe.phase3.lib.catalog import incremental_deep
        if incremental_deep.wants(args):
            return incremental_deep.run(args, run, epochs)
        inc = _incremental_module()
        if inc is None or not hasattr(inc, 'run_incremental'):
            print(f'catalog --incremental: lib/catalog/incremental.py not available '
                  f'({_TIER_ERRORS.get("incremental", "no run_incremental")})', file=sys.stderr)
            return record.EXIT_ERROR
        return inc.run_incremental(args, run, epochs)
    if args.epochs:
        print('--epochs is the per-hour item kind: use it with --incremental', file=sys.stderr)
        return record.EXIT_ERROR
    if args.tier == 'deep':
        if not args.run_label:
            print('catalog --tier deep needs --run <label> (e.g. --run P3S5)', file=sys.stderr)
            return record.EXIT_ERROR
        try:
            stages = select_stages(CFG.catalog.DEEP_STAGES, args, CFG.catalog.DEEP_DEFAULT_UNTIL)
            from exopipe.phase3.lib.catalog import deep_chain
            return deep_chain.run(args, run, stages)
        except ValueError as e:
            print(f'error: {e}', file=sys.stderr)
            return record.EXIT_ERROR
    from exopipe.phase3.lib.catalog import deep_omission, grouping_stage, place_staged, run_samples
    if deep_omission.wants(args):
        return deep_omission.run(args, run)
    if place_staged.wants(args):
        return place_staged.run(args, run)
    if run_samples.wants(args):
        return run_samples.backfill_main(args, run)
    if grouping_stage.wants(args):
        return grouping_stage.run(args, run)
    mod = _tier_module(args.tier)
    if mod is None or not hasattr(mod, 'run'):
        print(f'catalog --tier {args.tier}: lib/catalog/tier_{args.tier}.py not available '
              f'({_TIER_ERRORS.get(args.tier, "no run(args, run)")})', file=sys.stderr)
        return record.EXIT_ERROR
    return mod.run(args, run)


# the content tests of this step's classes register on import (core/validate.OWNERS names this module)
from exopipe.phase3.lib.catalog import tests as _tests   # noqa: E402,F401
