"""`exopipe3 catalog --tier deep --incremental --epochs <LST>_<YYYY-MM-DD>`: the deep tier of ONE night of one LST hour in the
per-hour chain (runner.CHAINS['epoch']), judged and built on the frozen state of the all-nights deep pass under design B.

Design: plan/designs/ROW64_DEEP_PER_HOUR_CATALOG_DESIGN_20261126.md, option A ("a night pass on a frozen state", the 10-minute
tier's design applied to the deep tier), approved by Gregg 2026-11-27 ("All recommendations approved."). Rulings (fix ledger
R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS): (1) a new night may change an earlier source's identity and never an earlier
verdict ("no for earlier verdicts (a detection removed by a gate stays removed until the periodic audit pass)"); (2) frozen
statistics from earlier nights judge a new night, so the result does not depend on the order in which nights arrive.

The frozen state is the all-nights deep pass's run directory F (default paths.TRANSIENTS_ROOT/Run_<label>, the run --run
names; --deep-frozen-from another, e.g. a scratch pass), as its writer steps write it (frozen_dir,
versions.writer_out): a versioned run's pointer is read and written through its WORK directory - the item writes
F/_per_hour, F's grouping state and F/_nights, never the sealed version the pointer serves (OPTB_CATALOG_PLAN 2d) -
and the item writes F under the run's writer lock, shared (a snapshot never copies a half-written per-hour state; LOCKS,
below); a legacy run is F itself. Its grouping state F/<catalog_grouping.STATE_SUBDIR>, its grouping
tables F/grouping_<S>/detections.csv, the frozen record of each catalog key F/source_catalogs_<K>/builder_frozen.json (the
associate stage writes it under design B, wraps/builder_grouping.py mode `record`), and its pulsar evidence
F/pulsar_evidence.csv (conform_check.PULSAR_EVIDENCE, written by the pulsar stage). WHAT WRITES IT: FIRST_RUN.

One invocation takes ONE item; --out is the night's own directory (default catalog_incremental.DEEP_NIGHT_DIR). Units, in order
(the first that does not end done stops the item):
  <label>.night.frozen-state   THE GATE (frozen_state). It REFUSES (exit 2) unless the frozen state exists and stands, and
        writes what it found to <night directory>/frozen_state.json:
        D-I1  catalog_grouping.GROUPING is design B and catalog_conform.MODE is 'check' (the frozen records exist only under
              design B; the pulsar evidence only under 'check');
        D-I2  the all-nights pass finished: its records preflight .. select, group I and V and associate of every key are
              done (associate: or no-input), its stage `multiples` done when the multiples have bright-source tables of their
              own (catalog_grouping.MULTIPLES_TABLES) and no-input when not;
        D-I3  its grouping tables are unchanged (the sha1 its group records recorded) and its grouping state exists;
        D-I13 it was made under the size limits configured now, each Stokes its own (its merge record's size_rule): after a
              change of the limits the all-nights pass comes before any single-night build;
        D-I4  a frozen record of every key with selected rows, built on that grouping table (sha1), tier deep, at the
              runner's record version (FROZEN_VERSION 5: the record holds every detection the build did not serve, which the
              delta builds keep out, ruling (1), and the gate inputs they must share);
        D-I5  the module versions are pinned: each record's builder is one catalog_grouping.FROZEN_BUILDER_SHA1 lists;
        D-I6  the pulsar evidence is readable at the current rules version (conform_check.read_evidence);
        D-I7  the Masters each record's footprint was computed from are unchanged (size, and the modification time or,
              when only that moved, the sha1 the record holds: a byte-identical copy is no change). A changed Master is
              recorded per key and that key's delta unit REFUSES while the other keys go on - DISCREPANCY with the design,
              which asks for a per-cell refusal: a band's footprint area and sample density (F10, F11) are computed from
              every LST's Master of the band, so the key's frozen record stands on each of them;
        D-I8  exclusions tested live (core/exclusions, data_decisions.csv), here and again under the items' lock in every
              path (a rerun included): no row of the all-nights pass's fitted catalog or image table, and none of this night
              (its fitted catalog and its selected rows of each key) is in a cell-night excluded now: an exclusion in the
              all-nights pass needs a new one. The rows of ANOTHER registered night excluded since are left out: nothing of
              the item reads them, and the grouping starts from a state made again without them (_without_excluded; units
              <label>.night.regroup, .night.regroup.<S>), which the commit then puts in the place of F's. The delta record
              names the cells (left_out). A night grouped together with such rows builds no catalog any more;
        D-I9  the night is not appended twice: the nights registry F/_per_hour/nights.csv lists it from no other directory;
              every registry row names F's grouping tables (frozen_grouping 'I:<sha1>;V:<sha1>'). A registry whose rows are all
              of another frozen pass counts as empty, and the first night added to F renames it aside, the old tables' sha1 in
              its name (register_night); rows of F and of another pass in one registry, or another layout, REFUSE.
        When F's image table already holds rows of the night of this hour, the view unit ends no-input (exit 3; the chain
        goes on) if the night's view holds no other image row (the rows are the all-nights pass's, never appended a second
        time), and REFUSES a partial overlap.
  <label>.night.view   the hour's published attempts by the shared resolver (deep_chain.DeepRun.published_by_resolver),
        each cut to the night (night_view.build_deep, under <night directory>/_side/night_view) and the view's content test
        (night_view.verify_deep). D-I10: every attempt of the hour was searched 'once-in-search' at the current rules
        version or is adopted at it (option B: an archived attempt with its adoption overlay, or one appended to it;
        conform_check.rules_findings) - else REFUSES with the words why (the adopt stage, deep_step.ADOPT_STAGE,
        adopts an archived attempt). D-I11: a cell of the hour without a parent catalog in the all-nights pass's
        parent snapshot is a CELL refusal (left out of the view; the hour goes on for the other cells).
        The gap of the night pass (OPTB_CATALOG_PLAN item 2e): an attempt with no frame of the night (no row of the
        night of its Stokes in its image table or frame-noise record: an archived attempt the night was not appended to,
        an excluded cell-night, an append that ended before a frame) is left out of the view, listed in night_view.json
        `left_out` and in the unit's meta `no_frame_of_night`; when no attempt holds a frame of the night, the item ends
        no-input.
        A view without a row of the night ends the item no-input.
  <label>.preflight .. <label>.select   THE NIGHT PASS (deep_chain.DeepRun night mode: --deep-night, --deep-frozen-from,
        --deep-view): the full chain's stages on the night's rows only, read through the view, with the all-nights pass's
        parent snapshot; the pulsar stage adds the frozen evidence (no verdict for it). A merge with no row ends no-input.
        Its last two stages (LOCKED_STAGES) run under the items' lock: `multiples` (the multiples' own bright-source tables,
        lib/catalog/multiples_tables.py) finds the repeat of this night's detections among those that the catalogs of the
        all-nights pass and of every night appended before hold, and its own - not among the detections those passes left out.
        A detection whose repeat was left out before, and a detection left out before whose repeat comes with this night (ruling
        (1): no verdict on an earlier night), wait for the next all-nights pass; the night's log prints how many.
  <label>.night.group.I, .group.V   the INCREMENTAL grouping (grouping_stage.run_group, mode incremental) of every
        detection: the all-nights pass's catalog (the select stage's input), every night appended before (the registry, in its
        order) and this night's, I first (THE NAMING RULE), into a copy of the all-nights pass's state (both Stokes' state files and event
        logs, <night directory>/_side/group_state). The tables go to the night directory (grouping_<S>/), never F's (D-I3
        stays true). Only when both units end done are I, V and the registry row committed together under the lock
        (commit_grouping: a commit record F/_per_hour/commit_pending.json, rolled forward by the next holder of the lock
        if the item dies part-way); any other exit leaves F's state and registry as they were.
  <label>.night.delta.<K>   the DELTA build of each key with a frozen record (wraps/builder_grouping.py mode `delta`): a
        build directory <night>/_side/delta_<K> holding F's selected_<K>.csv followed by the selected rows of every appended
        night and this one (delta_build.merge: F's bytes kept, appended rows sorted by cand_id) and F's image table byte for
        byte (the wrap refuses another); built in <night>/_side/building_<K>/ and moved to <night>/source_catalogs_<K> only
        when the build and delta_build.content_test pass (a failed rebuild leaves the earlier catalog in place). A delta is
        CUMULATIVE since the all-nights build: the newest supersedes the earlier ones; a rerun of an earlier night holds the
        registry up to and including that night only. The night's size rule must be F's. RULING (1): the detections the
        all-nights build did not serve (its record) and those the deltas of the nights registered before did not serve
        (their builder_delta.json builder_removed; <night>/_side/held_<K>.json) stay out of every touched source
        (wraps/builder_grouping F12); an identity no night saw since the newest of those deltas is judged as that one did.
  <label>.night.record   <night directory>/deep_delta.json (DELTA): the night, the frozen pass, the nights the deltas hold,
        the grouping tables, per key the catalog directory, its builder_delta.json (sha1) and its content-test counts, the
        keys refused (D-I7) and the inputs (delta_inputs) - what the pages read. A rerun whose inputs and delta records are
        unchanged ends skipped-valid without building.
LOCKS, in one order everywhere: the items' lock F/_per_hour/<NIGHT_LOCK>, then the run's writer lock (hold_writer: SHARED, until
the process ends), then the grouping state's own. LOCKED_STAGES, the grouping, the delta builds and the record of one item hold the
first two; an item of another hour waits up to catalog_incremental.DEEP_NIGHT_LOCK_WAIT_S for the first, then refuses. It waits
WITHOUT the writer lock, so pages and serve, which take that one EXCLUSIVE, never wait for an item that waits (what the item wrote
before lies in F/_nights, which no version copies). NO DEADLOCK: that would need a process that keeps the writer lock from others
while it waits for the items' lock. pages and serve never wait for the items' lock under theirs (pages lets a live commit end
first, no_commit), forced neither, and shared holders do not exclude each other - so the item of a run not converted yet may take
the writer lock first: it has no pages of added nights, and no conversion moves the directory under the item.
AN ITEM RUN AGAIN: without --resume the gate REFUSES a night directory holding done units of an earlier attempt and a night
the registry already holds from this directory. With --resume (the chain line passes it): a night the registry holds from this
directory runs its delta builds and record again (the grouping is never run again for no new night); otherwise the view is
reused when its content test passes and the night pass resumes by its own records (DeepRun.skip_if_valid).

Not here: the first all-nights pass (FIRST_RUN) and the weekly audit pass that re-freezes the state. The steps after this one
read what it wrote through standing(): forced --tier deep --epochs (lib/forced/tier_deep.py) measures the newest night's delta
catalogs, pages --tier deep --epochs (lib/pages/overlay_deep.py) makes the catalog views, the identity, localization and
list tables and the pages of the added nights, serve puts them into the version it publishes.
"""
import contextlib
import copy
import csv
import glob
import json
import os
import shutil
import sys
import time

STAGE_GATE = 'night.frozen-state'
STAGE_VIEW = 'night.view'
STAGE_GROUP = 'night.group'
STAGE_REGROUP = 'night.regroup'          # the nights appended before grouped again without the rows excluded since
STAGE_DELTA = 'night.delta'
STAGE_RECORD = 'night.record'
NIGHT_STAGES = ('preflight', 'harvest', 'merge', 'pulsars', 'conform', 'fitpos', 'multiples', 'select')   # the night pass (DeepRun)
LOCKED_STAGES = ('multiples', 'select')  # of them, those run under the items' lock: they stand on the nights appended before
GATE_RECORD = 'frozen_state.json'        # in the night directory: the frozen state the night stood on
VIEW_DIR = os.path.join('_side', 'night_view')
VIEW_REFUSED = os.path.join('_side', 'night_view_cells_refused.json')   # the view's D-I11 cell refusals [[cell, reason]]
PER_HOUR = '_per_hour'                   # in the frozen pass's directory: the nights registry and the items' lock
NIGHTS = 'nights.csv'                    # the nights appended to the frozen state, in order
NIGHTS_COLS = ['lst', 'night', 'dir', 'frozen_grouping']   # frozen_grouping: 'I:<sha1>;V:<sha1>' of F's grouping tables
NIGHT_LOCK = '.deep_night_items.lock'
PENDING = 'commit_pending.json'          # in F/_per_hour: a grouping commit under way (the next holder of the lock rolls it
                                         # forward: commit_grouping / recover_pending)
STATE_COPY = os.path.join('_side', 'group_state')   # in the night directory: the night's copy of F's grouping state
DELTA = 'deep_delta.json'                # in the night directory: what the night's delta builds hold (the pages read it)
DELTA_VERSION = 1
# what writes the frozen state (named in every refusal of the gate)
FIRST_RUN = ('The frozen state is written by the first all-nights deep pass under design B and catalog_conform.MODE \'check\' '
             '(cutover row 64, design ROW64_DEEP_PER_HOUR_CATALOG_DESIGN_20261126 section 6; option B, '
             'R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED, OPTB_CATALOG_PLAN 2d), in this order: the adopt '
             'stage (`exopipe3 search --tier deep --stages adopt`: the adoption overlay of each archived deep '
             'attempt, done 2026-12-15); then the convert, `exopipe3 serve --tier deep --run <label> --stages '
             'convert`, which makes the served deep run a versioned run with a work directory (the pages read its '
             'sealed version until the switch; without the convert the pass refuses, deep_chain.unconverted_refusal: '
             'it would rewrite the served run in place); then the all-nights pass with the judge-again '
             '(conform_check: a rule\'s finding on an adopted night is a removal), into the deep run\'s work '
             'directory - `exopipe3 catalog '
             '--tier deep --run <label> --group-new-state` (preflight..fork), `exopipe3 forced --tier deep --run '
             '<label>`, `exopipe3 catalog --tier deep --run <label> --from union`, which writes the grouping state, '
             'source_catalogs_<K>/builder_frozen.json of every key and pulsar_evidence.csv; then the content test '
             '(OPTB_CATALOG_PLAN item 4: the work directory against the served version); then the dry form of the '
             'served-removals gate, `exopipe3 serve --tier deep --run <label> --dry-run`, which must name an approved rule of '
             'the pipeline as the cause of every served detection that the work directory no longer shows; then the switch, '
             '`exopipe3 serve --tier deep --run <label>` (the seal\'s gate served_removals_approved refuses a loss without '
             'such a cause, and a page row labeled "real" that would disappear without Gregg\'s ruling in '
             'catalog_conform.APPROVED_SERVED_REMOVALS)')
# arguments of a batch catalog run that the per-hour item sets itself
OWN_ARGS = (('stages', '--stages'), ('from_stage', '--from'), ('until_stage', '--until'), ('group_mode', '--group-mode'),
            ('group_new_state', '--group-new-state'), ('cells', '--cells'), ('exclude_cells', '--exclude-cells'),
            ('lsts', '--lsts'), ('deep_night', '--deep-night'), ('deep_view', '--deep-view'))


def _cfg():
    from exopipe.phase3.config import CFG
    return CFG


def _rec():
    from exopipe.phase3.core import record
    return record


def _real(p):
    return os.path.realpath(p)


def frozen_dir(args, cfg=None, lock=False):
    """The all-nights pass's run directory F (--deep-frozen-from, else paths.TRANSIENTS_ROOT/Run_<label>) as its
    writer steps read and write it (versions.writer_out, as cli resolves a writer step's --out): a versioned run's
    pointer -> its WORK directory (never the sealed version it serves; a pointer without one REFUSES); its work
    directory, or a run that may be converted, -> itself; any other directory unchanged. ``lock``: the run's writer
    lock taken SHARED and kept until this process ends (versions.hold_writer; a versioned or convertible run only).
    A directory that resolves into a versions root outside its work directory (a sealed version's real path given as
    --deep-frozen-from) REFUSES (versions.sealed_out): it is neither read nor written as the frozen state."""
    from exopipe.phase3.lib.serve import versions
    cfg = cfg or _cfg()
    given = getattr(args, 'deep_frozen_from', None)
    F = os.path.abspath(given) if given else \
        f'{cfg.paths.TRANSIENTS_ROOT}/Run_{getattr(args, "run_label", None) or cfg.catalog.DEEP_RUN_LABEL}'
    W = versions.writer_out(F, lock=lock)
    bad = versions.sealed_out(W)
    if bad:
        raise _rec().Refusal(f'the all-nights pass {F}: {bad}; give the deep run (its pointer) or its work directory')
    return W


def night_dir(F, lst, night, cfg=None):
    return (cfg or _cfg()).catalog_incremental.DEEP_NIGHT_DIR.format(frozen=F, lst=lst, night=night)


def default_out(args):
    """The night directory of the ONE --epochs item; with none or several, the nights' root (run refuses)."""
    from exopipe.phase3.core import cells
    cfg = _cfg()
    try:
        F = frozen_dir(args, cfg)
    except _rec().Refusal as e:         # cli reports a ValueError of the default --out (a pointer, no work directory)
        raise ValueError(f'the per-hour deep item\'s all-nights pass: {e}') from None
    items = cells.expand_epochs(args.epochs) if getattr(args, 'epochs', None) else []
    if len(items) == 1:
        lst, night = cells.parse_epoch(items[0])
        return night_dir(F, lst, night, cfg)
    return cfg.catalog_incremental.DEEP_NIGHT_DIR.split('{lst}')[0].format(frozen=F).rstrip('/')


def wants(args):
    """True when `catalog --incremental` of the deep tier is this module's: catalog_grouping.GROUPING design B (the whole-set
    replay of lib/catalog/incremental.py serves only production's grouping and refuses design B)."""
    if not getattr(args, 'incremental', False) or getattr(args, 'tier', None) not in (None, 'deep'):
        return False
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    try:
        return GS.mode().design_b
    except GS.StageRefusal:
        return getattr(args, 'tier', None) == 'deep'       # the gate names the refusal


# ---------------------------------------------------------------------------------------------------------------------
# the frozen pass's records and products
# ---------------------------------------------------------------------------------------------------------------------

def _load(F, name):
    return _rec().load_record(F, 'catalog', name) or {}


def _rows(path):
    if not os.path.isfile(path):
        return []
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def _has_rows(path):
    if not os.path.isfile(path):
        return False
    with open(path, newline='') as f:
        return sum(1 for _ in zip(range(2), f)) > 1


def grouping_tie(tables):
    """The registry's tie to the frozen pass: 'I:<sha1>;V:<sha1>' of its grouping tables ({S: {sha1}})."""
    return ';'.join(f'{S}:{tables[S]["sha1"]}' for S in ('I', 'V'))


def frozen_tie(F, label):
    """grouping_tie of the frozen pass F by its group records (the gate checks the tables against them, D-I3)."""
    return grouping_tie({S: dict(sha1=(_load(F, f'{label}.group.{S}').get('meta') or {}).get('grouping_table_sha1'))
                         for S in ('I', 'V')})


def short_tie(tie):
    """A tie to read, and for a file name: I-<12 characters of its sha1>_V-<12>."""
    return '_'.join(x.replace(':', '-')[:14] for x in tie.split(';'))


def nights_registered(F, tie):
    """[(lst, night, dir)] of F/_per_hour/nights.csv, in order (none: empty). The nights are F's only: a registry whose every row
    is of another frozen pass (its frozen_grouping is not ``tie``, grouping_tie of F's tables) counts as empty (register_night
    renames it aside). REFUSES one with rows of both, and a registry of another layout."""
    p = os.path.join(F, PER_HOUR, NIGHTS)
    if not os.path.isfile(p):
        return []
    with open(p, newline='') as f:
        r = csv.reader(f)
        hdr = next(r, None)
        rows = list(r)
    if hdr != NIGHTS_COLS or any(len(x) != len(NIGHTS_COLS) for x in rows):
        raise _rec().Refusal(f'D-I9 {p} is not the registry layout {NIGHTS_COLS} (header {hdr}): a registry of another '
                             f'version - REFUSING')
    other = [x for x in rows if x[3] != tie]
    if other and len(other) == len(rows):
        return []
    if other:
        raise _rec().Refusal(f'D-I9 {len(other)} of the {len(rows)} rows of {p} were appended to another frozen pass (its '
                             f'grouping tables {short_tie(other[0][3])}, this pass\'s {short_tie(tie)}; e.g. '
                             f'{other[0][:2]}): the registry is of two passes - REFUSING. To go on: move those rows '
                             f'to a file of their own beside it (keep them) and leave the rows of this pass')
    return [tuple(x[:3]) for x in rows]


def _tie_of(path):
    """The tie that a night's gate record (GATE_RECORD) names; None without one."""
    try:
        with open(path) as f:
            return json.load(f).get('tie')
    except (OSError, ValueError):
        return None


def register_night(F, lst, night, out, tie):
    """The night's row in the registry (the caller holds the items' lock and the writer lock). A registry of another frozen pass is
    renamed aside first and kept: nights.csv.of_<short_tie>."""
    p = os.path.join(F, PER_HOUR, NIGHTS)
    rows = nights_registered(F, tie)
    if any(L == lst and n == night for L, n, _d in rows):
        raise _rec().Refusal(f'D-I9 the night {night} of {lst} is in {p} already')
    old = [] if rows else _rows(p)
    if old:
        base = aside = f'{p}.of_{short_tie(old[-1]["frozen_grouping"])}'
        n = 1
        while os.path.lexists(aside):
            n, aside = n + 1, f'{base}.{n + 1}'
        os.rename(p, aside)
        print(f'{p}: its {len(old)} night(s) were added to an earlier all-nights pass; kept as {aside}', file=sys.stderr)
    rows.append((lst, night, _real(out)))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    from exopipe.phase3.core import placement
    with placement.atomic(p) as tmp, open(tmp, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(NIGHTS_COLS)
        w.writerows([list(x) + [tie] for x in rows])


def image_key(r):
    """An image-table row's key (delta_build.IMAGE_KEY; a table with `band` in place of `scope` read alike)."""
    return (r.get('lst') or '', r.get('scope') or r.get('band') or '', r.get('stokes') or '', r.get('date') or '')


def view_image_keys(view, label):
    """The image-table keys of a night view (every viewed attempt's cut v_deep_images.csv)."""
    from exopipe.phase3.lib.catalog import delta_build as DB
    from exopipe.phase3.lib.catalog import night_view as NV
    with open(os.path.join(view, NV.MANIFEST)) as f:
        man = json.load(f)
    return {image_key(r) for a in man['attempts'].values() for r in _rows(os.path.join(NV.run_dir(a['view'], label),
                                                                                           DB.IMAGES))}


def stage_catalog(d, label):
    """The catalog the selection and the grouping of the deep pass in ``d`` read (deep_chain sel_pred): the copy the stage
    `multiples` recorded when it is done, else the fitpos stage's; None when neither names one."""
    for stage in ('multiples', 'fitpos'):
        r = _load(d, f'{label}.{stage}')
        if stage == 'fitpos' or r.get('status') == 'done':
            return ((r.get('meta') or {}).get('copies') or {}).get('master_catalog.csv')


def selection_catalog(F, label):
    """The all-nights pass's catalog the grouping read (stage_catalog); REFUSES without one."""
    src = stage_catalog(F, label)
    if not src:
        raise _rec().Refusal(f'D-I2 the fitpos record of {F} names no fitted catalog copy. {FIRST_RUN}')
    return src


def frozen_tables(F, label):
    """{S: {path, sha1}} of the all-nights pass's two grouping tables as its group records name them; REFUSES (D-I3) a
    table that is missing or is not the one recorded."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    tables = {}
    for S in ('I', 'V'):
        meta = _load(F, f'{label}.group.{S}').get('meta') or {}
        table, sha = meta.get('grouping_table'), meta.get('grouping_table_sha1')
        if not table or not os.path.isfile(table) or not sha or GS.table_digest(table) != sha:
            raise _rec().Refusal(f'D-I3 the all-nights grouping table of Stokes {S} ({table}) is missing or is not the one its '
                                 f'group record recorded (sha1 {str(sha)[:12]}): the frozen state moved - a new all-nights '
                                 f'pass is owed. {FIRST_RUN}')
        tables[S] = dict(path=table, sha1=sha)
    return tables


def frozen_state(lst, night, label, F, out, cfg=None):
    """THE GATE (D-I1 .. D-I9 of the module text): the state the night stands on; raises record.Refusal when a part of it
    is absent or moved, record.NoInput when the all-nights pass already holds the night of this hour."""
    cfg = cfg or _cfg()
    rec = _rec()
    from exopipe.phase3.lib.catalog import conform_check as CC
    from exopipe.phase3.lib.catalog import delta_build as DB
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    from exopipe.phase3.lib.catalog import multiples_tables as MT
    from exopipe.phase3.lib.catalog.wraps import builder_grouping as BG
    try:
        m = GS.mode(cfg)
        cmode = CC.conform_mode()
    except (GS.StageRefusal, RuntimeError) as e:
        raise rec.Refusal(f'D-I1 {e}')
    if not m.design_b or cmode != 'check':
        raise rec.Refusal(f'D-I1 the per-hour deep catalog stands on design B and the check (catalog_grouping.GROUPING '
                          f'{m.grouping!r}, catalog_conform.MODE {cmode!r}): the frozen builder records exist only under '
                          f'design B, the pulsar evidence only under \'check\'')
    if not os.path.isdir(F):
        raise rec.Refusal(f'D-I2 no all-nights deep pass at {F}. {FIRST_RUN}')
    keys = list(cfg.catalog.DEEP_ASSOC_KEYS)
    tables_on = MT.active(cfg)
    want = ([f'{label}.{s}' for s in NIGHT_STAGES] + [f'{label}.group.{S}' for S in ('I', 'V')]
            + [f'{label}.associate.{K}' for K in keys])
    bad = []
    for name in want:
        st = _load(F, name).get('status')
        ok = st == 'done' or (st == 'no-input' and name.startswith(f'{label}.associate.'))
        if name == f'{label}.multiples':
            ok = st == ('done' if tables_on else 'no-input')
        if not ok:
            bad.append(f'{name} {st or "unrecorded"}')
    if bad:
        raise rec.Refusal(f'D-I2 the all-nights deep pass {F} has not finished under design B and the check ({len(bad)} '
                          f'unit(s): {", ".join(bad[:6])}{" ..." if len(bad) > 6 else ""}). {FIRST_RUN}')
    images = os.path.join(F, DB.IMAGES)
    img_rows = _rows(images)
    # the night's rows the all-nights pass holds already: the view unit ends no-input when the night's view holds no other
    # row, and REFUSES a partial overlap (never appended a second time, never half-appended)
    in_frozen = sorted({image_key(r) for r in img_rows if r.get('lst') == lst and (r.get('date') or '')[:10] == night})
    tables = frozen_tables(F, label)
    state = os.path.join(F, cfg.catalog_grouping.STATE_SUBDIR)
    if not os.path.isdir(state):
        raise rec.Refusal(f'D-I3 the all-nights pass {F} holds no grouping state {state}. {FIRST_RUN}')
    from exopipe.phase3.lib.search import size_rule as SZ
    rule = (_load(F, f'{label}.merge').get('meta') or {}).get('size_rule')
    for S in ('I', 'V'):
        have, now = SZ.record_of(rule or {}, S), SZ.configured_record('deep', stokes=S)
        if not have or not SZ.same_rule(have, now):
            raise rec.Refusal(f'D-I13 the all-nights pass {F} was made under the Stokes {S} size limits '
                              f'{have.get("md5") or have.get("rule") or "(none recorded)"}, the configured ones are '
                              f'{now["md5"] or now["rule"]}. THE ORDER: the all-nights deep pass under the present limits comes '
                              f'before any single-night build (docs/specs/deep_size_limits.md). {FIRST_RUN}')
    pinned = [x for x in cfg.catalog_grouping.FROZEN_BUILDER_SHA1 if x]
    frozen, missing, masters_changed = {}, [], {}
    for K in keys:
        sel = os.path.join(F, DB.SELECTED.format(key=K))
        if not _has_rows(sel):
            continue
        p = os.path.join(F, f'source_catalogs_{K}', DB.FROZEN_RECORD)
        try:
            with open(p) as f:
                r = json.load(f)
        except (OSError, ValueError) as e:
            missing.append(f'{K}: {p} ({type(e).__name__})')
            continue
        why = []
        if r.get('version') != BG.FROZEN_VERSION:
            why.append(f'record version {r.get("version")!r}, the runner reads {BG.FROZEN_VERSION}')
        if r.get('tier') != 'deep':
            why.append(f'tier {r.get("tier")!r}')
        if (r.get('grouping_table') or {}).get('sha1') != tables[K[0]]['sha1']:
            why.append('built on another grouping table (sha1)')
        if r.get('builder_normalized_sha1') not in pinned:
            why.append(f'D-I5 builder {str(r.get("builder_normalized_sha1"))[:12]} not pinned '
                       f'(catalog_grouping.FROZEN_BUILDER_SHA1)')
        if why:
            missing.append(f'{K}: {"; ".join(why)}')
            continue
        frozen[K] = p
        # D-I7: the Masters the footprint stands on (a byte-identical copy is no change: BG.masters_moved). The key refuses,
        # the other keys go on (_delta): every band's footprint AREA and sample density RHO are computed from every LST's
        # Master of the band, so the key's frozen record stands on each of them - no per-cell refusal is possible
        for band, entries in sorted(((r.get('footprint_inputs') or {}).get('masters') or {}).items()):
            if band in (r.get('area') or {}):
                masters_changed.setdefault(K, []).extend(f'{e[0]} {band} {e[1]}' for e in BG.masters_moved(entries))
        if not masters_changed.get(K):
            masters_changed.pop(K, None)
    if missing:
        raise rec.Refusal(f'D-I4 {len(missing)} key(s) with selected rows lack a frozen record the per-hour build can stand on '
                          f'({"; ".join(missing[:4])}). {FIRST_RUN}')
    ev = os.path.join(F, CC.PULSAR_EVIDENCE)
    try:
        n_ev = len(CC.read_evidence(ev, quiet=True))
    except CC.Refused as e:                     # conform_check's refusal is a SystemExit (its child's exit status 2)
        raise rec.Refusal(f'D-I6 the frozen pulsar evidence: {e.reason}. {FIRST_RUN}')
    src = selection_catalog(F, label)
    from exopipe.phase3.core import exclusions
    EX = exclusions.for_tier('deep', fresh=True)
    tie = grouping_tie(tables)
    regd = nights_registered(F, tie)
    # D-I8, read now (data_decisions.csv): the all-nights pass's fitted catalog and image table, and this night (registered or
    # not): its catalog (the grouping input), the detections the multiples' tables may add to it and its selected rows of
    # each key (the delta builds' input). The cells of the other registered nights are left out (_without_excluded)
    files = [src, stage_catalog(_real(out), label),
             ((_load(out, f'{label}.conform').get('meta') or {}).get('copies') or {}).get(MT.POOL)]
    files += [os.path.join(out, DB.SELECTED.format(key=K)) for K in keys]
    others = [dict(dir=d, excluded=[list(k) for k in sorted(excluded_rows(night_tables(d, label)))]) for _L, _n, d in regd
              if d != _real(out)]
    excl = {(r['lst'], r['band'], (r['date'] or '')[:10]) for p in dict.fromkeys(files) if p for r in _rows(p)
            if EX.is_excluded(r['lst'], r['band'], (r['date'] or '')[:10])}
    excl |= {(k[0], k[1], k[3][:10]) for k in map(image_key, img_rows) if EX.is_excluded(k[0], k[1], k[3][:10])}
    excl = sorted(excl)
    if excl:
        from exopipe.phase3.lib.pages import overlay_deep as OD
        raise rec.Refusal(f'D-I8 {len(excl)} cell-night(s) of the all-nights pass (fitted catalog, image table) or of this '
                          f'night are excluded now (data_decisions.csv), e.g. {excl[:3]}: an exclusion added since (exclusion '
                          f'is absolute). A cell of the all-nights pass: a new one is owed, its frozen statistics hold the '
                          f'rows. A cell of this night: {OD.rerun(label)} takes it off the pages, and the next night\'s item '
                          f'leaves it out')
    for L, n_, d in regd:
        if L == lst and n_ == night and d != _real(out):
            raise rec.Refusal(f'D-I9 the night {night} of {lst} was appended from {d}, not from {out}: one night of an hour '
                              f'has one directory')
    par = (_load(F, f'{label}.preflight').get('meta') or {}).get('parent_dir')
    if not par or not os.path.isdir(par):
        raise rec.Refusal(f'D-I2 the preflight record of {F} names no parent snapshot ({par}). {FIRST_RUN}')
    return dict(version=1, lst=lst, night=night, label=label, frozen_from=_real(F), night_dir=_real(out),
                grouping=tables, grouping_state=state, frozen_records=frozen, evidence=dict(path=ev, rows=n_ev),
                selection=src, parent_dir=par, size_rule=rule,
                nights_before=[list(x) for x in regd], grouped=any(L == lst and n_ == night for L, n_, _d in regd),
                left_out={x['dir']: x['excluded'] for x in others if x['excluded']}, regroup_from=regroup_from(others, label),
                tie=tie, in_frozen=[list(k) for k in in_frozen], masters_changed=masters_changed)


# ---------------------------------------------------------------------------------------------------------------------
# the view
# ---------------------------------------------------------------------------------------------------------------------

def hour_attempts(label, lst, cfg=None):
    """[{cell, stokes, node, att, dir}] of the hour's published attempts by the shared resolver (DeepRun.
    published_by_resolver); raises record.Refusal on an attempt it does not settle, and on one whose image files were removed
    (search.attempts.pruned: older than the rollback, so the register was moved back onto it) - a view of it would hold its rows
    without their candidates."""
    cfg = cfg or _cfg()
    from exopipe.phase3.lib.catalog import deep_chain as DC

    class _R:                                  # the attributes the resolver reads (no chain, no records)
        prod_state_dir = DC.DeepRun.prod_state_dir
        published_by_resolver = DC.DeepRun.published_by_resolver

    r = _R()
    r.cfg, r.label, r.low, r.night, r.filtered = cfg, label, label.lower(), None, True
    r.keep_cell = lambda cell: cell.split('_', 1)[0] == lst      # the hour's cells only (another hour's attempt never refuses)
    pub, bad = r.published_by_resolver()
    if bad:
        raise _rec().Refusal(f'{len(bad)} published (cell, Stokes) of {lst} not settled by the shared resolver: {bad[:4]}')
    from exopipe.phase3.lib.search import attempts as ATTS
    gone = [ATTS.pruned_words(v[2]) for m in pub.values() for v in m.values() if ATTS.pruned(v[2])]
    if gone:
        raise _rec().Refusal(f'{len(gone)} published (cell, Stokes) of {lst} cannot be viewed: {gone[:4]}')
    return [dict(cell=cell, stokes=st, node=v[0], att=v[1], dir=v[2]) for st, m in sorted(pub.items())
            for cell, v in sorted(m.items())]


def view_rows(view, night):
    """(detections, image rows) of the night in the view (its manifest's kept rows)."""
    from exopipe.phase3.lib.catalog import night_view as NV
    with open(os.path.join(view, NV.MANIFEST)) as f:
        r = json.load(f)
    return r['rows']['master_catalog.csv'][1], r['rows']['v_deep_images.csv'][1]


def v_not_searched(view, lst, night):
    """True when the night's one-hour Stokes V waits for a V Master of its own calibration (core/v_state.py): the night view holds no
    Stokes V attempt, a cell's admissions.csv says so and none has the night's Stokes V admitted. A Stokes V attempt that is
    missing for another reason is no such night."""
    from exopipe.phase3.core import v_state as VS
    from exopipe.phase3.lib.catalog import night_view as NV
    from exopipe.phase3.lib.masters import admit as A
    with open(os.path.join(view, NV.MANIFEST)) as f:
        if any(a['stokes'] == 'V' for a in json.load(f)['attempts'].values()):
            return False
    rows = [A.admitted_rows(os.path.dirname(os.path.dirname(p))).get(night, {})
            for p in glob.glob(os.path.join(_cfg().paths.COADD_SB_ROOT, f'{lst}_*', 'coadd_final', A.ADMISSIONS))
            if any(r.get('date') == night for r in A._rows(p))]
    said = [r.get('v_products') for r in rows]
    return any(map(VS.is_waiting, said)) and not any(map(VS.is_admitted, said))


def _view(run, u, st, out, cfg):
    """The view unit's body: the hour's attempts, the rules and parent gates, the view and its content test. Returns the view
    root, or None when the night has no row (the unit then ends no-input)."""
    rec = _rec()
    from exopipe.phase3.lib.catalog import conform_check as CC
    from exopipe.phase3.lib.catalog import deep_ported
    from exopipe.phase3.lib.catalog import night_view as NV
    lst, night, label = st['lst'], st['night'], st['label']
    view = os.path.join(out, VIEW_DIR)
    refused_p = os.path.join(out, VIEW_REFUSED)
    if os.path.lexists(view):
        ok, n, detail = NV.verify_deep(view)
        if not (run.resume and ok):
            u.refuse(f'the night view {view} exists' + (f' and its content test fails ({detail})' if not ok else '')
                     + ': a view is built once (run the item with --resume to reuse a view that passes its content test, '
                       'or give it an empty night directory)')
        try:
            with open(refused_p) as f:
                gone = json.load(f)
        except (OSError, ValueError) as e:
            u.refuse(f'--resume: the view {view} holds no record of its refused cells ({refused_p}: {type(e).__name__}) - '
                     f'give the item an empty night directory')
        with open(os.path.join(view, NV.MANIFEST)) as f:
            man = json.load(f)
        left = man['left_out']
        # the hour resolved again: a view is reused only for the attempts it was built from, viewed or left out (an
        # attempt published since, e.g. one holding the night of a cell left out, would otherwise lose its rows)
        was = {(a['cell'], a['stokes']): os.path.abspath(a['dir'])
               for a in list(man['attempts'].values()) + list(left.values())}
        refused_cells = {c for c, _w in gone}
        now = {(a['cell'], a['stokes']): os.path.abspath(a['dir']) for a in hour_attempts(label, lst, cfg)
               if a['cell'] not in refused_cells}
        if now != was:
            diff = [(k, was.get(k), now.get(k)) for k in sorted(set(now) | set(was)) if now.get(k) != was.get(k)]
            u.refuse(f'--resume: {len(diff)} (cell, Stokes) of {lst} resolve now to attempts other than those the '
                     f'view {view} was built from, viewed or left out ((cell, Stokes), then, now: {diff[:2]}) - give '
                     f'the item an empty night directory')
        for cell, why_ in gone:                  # the view's D-I11 cell refusals, recorded again by this attempt
            u.refuse_item(os.path.join(cfg.paths.COADD_SB_ROOT, cell), why_, gate='D-I11')
        u.meta['cells_refused'] = [c for c, _w in gone]
        u.note(f'--resume: the view {view} reused (content test PASS: {detail})')
    else:
        atts = hour_attempts(label, lst, cfg)
        if not atts:
            raise rec.NoInput(f'no published deep attempt of {lst}')
        rules = CC.rules_findings(atts)
        if rules:
            from exopipe.phase3.lib.search import deep_step as DS
            u.refuse(f'D-I10 {len(rules)} of the {len(atts)} published attempts of {lst} were neither searched under '
                     f'the in-search rules nor adopted at the current version (e.g. {rules[:2]}): the check refuses '
                     f'them (an archived attempt is adopted by {DS.ADOPT_STAGE})')
        why = {}
        _cells, miss = deep_ported.parents_missing(st['parent_dir'], cfg.paths.COADD_SB_ROOT, why)
        gone = sorted({a['cell'] for a in atts} & set(miss))
        refused = [[cell, f'D-I11 {cell}: no parent catalog in the all-nights pass\'s parent snapshot {st["parent_dir"]} '
                          f'({why.get(cell, "missing")})'] for cell in gone]
        for cell, why_ in refused:               # a cell refusal: the hour goes on for the other cells
            u.refuse_item(os.path.join(cfg.paths.COADD_SB_ROOT, cell), why_, gate='D-I11')
        atts = [a for a in atts if a['cell'] not in gone]
        if not atts:
            u.refuse(f'D-I11 no cell of {lst} has a parent catalog in {st["parent_dir"]}')
        rec.atomic_write_json(refused_p, refused, place=False)   # read again by a --resume that reuses the view
        try:
            left = NV.build_deep(atts, view, label, night)['left_out']
        except NV.NoFrame as e:                  # the night-pass gap (OPTB_CATALOG_PLAN 2e): nothing of the night
            u.meta['cells_refused'], u.meta['no_frame_of_night'] = gone, sorted(e.left_out)
            raise rec.NoInput(f'the night {night} of {lst}: {e}')
        except NV.ViewRefusal as e:
            u.refuse(f'night view: {e}')
        ok, n, detail = NV.verify_deep(view)
        u.check('night-view.content', ok, value=n, detail=detail, path=view)
        if not ok:
            u.refuse(f'the night view fails its content test: {detail}')
        u.meta['cells_refused'] = gone
    u.meta['no_frame_of_night'] = sorted(left)
    if left:
        u.note(f'{len(left)} published attempt(s) of {lst} left out of the night view ({NV.NO_FRAME}; '
               f'{NV.MANIFEST} left_out): {sorted(left)[:6]}{" ..." if len(left) > 6 else ""}')
    u.add_output(os.path.join(view, NV.MANIFEST), 'night_view_manifest', test=False)
    dets, imgs = view_rows(view, night)
    u.meta['night_rows'] = dict(detections=dets, images=imgs)
    if st.get('in_frozen'):                       # the all-nights pass holds rows of the night already
        have = {tuple(k) for k in st['in_frozen']}
        extra = sorted(view_image_keys(view, label) - have)
        if extra:
            u.refuse(f'the night {night} of {lst} is partly in the all-nights pass {st["frozen_from"]} ({len(have)} image '
                     f'row(s)) and the view holds {len(extra)} image row(s) it does not (e.g. {extra[:3]}): a night is '
                     f'appended whole or not at all - a new all-nights pass is owed')
        raise rec.NoInput(f'the night {night} of {lst} is in the all-nights pass {st["frozen_from"]} ({len(have)} rows of '
                          f'its image table, every image row of the view among them): its deep rows are that pass\'s, never '
                          f'appended a second time')
    if not dets:
        raise rec.NoInput(f'the night {night} of {lst} has no deep detection in the published attempts ({imgs} image rows)')
    return view


# ---------------------------------------------------------------------------------------------------------------------
# the night pass, the grouping, the delta builds
# ---------------------------------------------------------------------------------------------------------------------

def _night_args(args, st, view):
    a = copy.copy(args)
    a.deep_night, a.deep_frozen_from, a.deep_view, a.deep_parents = st['night'], st['frozen_from'], view, st['parent_dir']
    a.stages, a.from_stage, a.until_stage = None, None, None
    a.cells = a.exclude_cells = a.lsts = None
    a.group_mode, a.group_new_state = None, False
    a.incremental, a.epochs = False, None
    a.stokes = 'V,I'
    return a


def night_run(args, run, st, view):
    """The DeepRun of the night pass (night mode), its stages those before the items' lock (locked_run: the others)."""
    from exopipe.phase3.lib.catalog import deep_chain as DC
    return DC.DeepRun(_night_args(args, st, view), run, tuple(s for s in NIGHT_STAGES if s not in LOCKED_STAGES))


def locked_run(d, run, label, earlier):
    """The night pass's LOCKED_STAGES on the [(dir, catalog, beams)] ``earlier`` read under the items' lock; True when each
    ended done (or no-input: no multiples' tables here)."""
    d.args.deep_earlier = [x[1:] for x in earlier]
    d.stages = LOCKED_STAGES
    d.execute()
    return all(_status(run, f'{label}.{s}')[0] in ('done', 'no-input', 'skipped-valid') for s in LOCKED_STAGES)


def _status(run, name):
    for x in reversed(run.units):
        if x.name == name:
            return x.status, x.reason
    return None, None


def nights_lock(F, wait_s, what):
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    os.makedirs(os.path.join(F, PER_HOUR), exist_ok=True)
    return GS._Lock(os.path.join(F, PER_HOUR, NIGHT_LOCK), f'per-hour deep item {what}', wait_s=wait_s)


def hold_writer(args, F, cfg=None):
    """The writer lock of F's run SHARED until this process ends (frozen_dir), taken after every wait for the items' lock (LOCKS of
    the module text). REFUSES when the run was converted meanwhile: F is then no longer its work directory."""
    now = frozen_dir(args, cfg, lock=True)
    if _real(now) != _real(F):
        raise _rec().Refusal(f'the all-nights pass moved from {F} to {now} while this step ran: run it again')


def no_commit(F, label, wait_s=0):
    """Returns when no grouping commit is under way (F/_per_hour/PENDING). While another process holds the items' lock the commit
    is being made or rolled forward: waited for, up to ``wait_s``. A commit file under the free lock is a dead item's: REFUSES,
    naming the command that rolls it forward."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    pend, end = os.path.join(F, PER_HOUR, PENDING), time.time() + wait_s
    while os.path.exists(pend):
        try:
            with nights_lock(F, 0, 'a reader of the added nights'):
                if not os.path.exists(pend):
                    return
                with open(pend) as f:
                    doc = json.load(f)
                raise _rec().Refusal(f'{pend}: the grouping commit of {doc.get("lst")}_{doc.get("night")} is not finished and its '
                                     f'item has ended - the next item of `catalog --tier deep --incremental` rolls it forward; '
                                     f'run {_rerun(label, doc)}')
        except GS.StageRefusal as e:
            if time.time() >= end:
                raise _rec().Refusal(f'{pend}: a grouping commit is not finished after {wait_s:.0f} s of waiting ({e})') from None
        time.sleep(1)


def earlier_inputs(st, out, label):
    """[(dir, catalog, beams)] of the frozen pass and every night appended before this one, in that order."""
    F = st['frozen_from']
    out_ = [(F, st['selection'], os.path.join(F, 'frame_beam_bmaj.csv'))]
    for _L, _n, d in st['nights_before']:
        if d == _real(out):
            continue
        src = stage_catalog(d, label)
        if _load(d, f'{label}.fitpos').get('status') not in ('done', 'no-input') or not src:
            raise _rec().Refusal(f'the night appended before from {d} holds no done fitpos record with its catalog copy')
        out_.append((d, src, os.path.join(d, 'frame_beam_bmaj.csv')))
    return out_


def left_out_at(d, label):
    """{night directory: its cell-nights left out} when the night of the directory ``d`` was grouped (its group record)."""
    return (_load(d, f'{label}.{STAGE_GROUP}.I').get('meta') or {}).get('left_out') or {}


def regroup_from(nights, label):
    """The number of the appended ``nights`` [{dir, excluded}] whose grouping stands: the newest state that was made without
    exactly the rows excluded now is the one after that many nights (0: the all-nights pass's own). All of them: F's state is
    right as it is. Fewer after a later exclusion, and after one withdrawn (the state lacks the rows)."""
    for i in range(len(nights), 0, -1):
        if left_out_at(nights[i - 1]['dir'], label) == {x['dir']: x['excluded'] for x in nights[:i] if x['excluded']}:
            return i
    return 0


def _without_excluded(run, st, out, label):
    """The nights appended before this one without the cell-nights excluded since (st['left_out']; exclusion is absolute):
    (earlier_inputs of them, {night directory: its stand-in without those rows}, the directory of the grouping state to go on
    from). The state is made again, from the newest one that stands (regroup_from), by overlay_deep.regrouped, under
    <out>/_side/replay; None in its place when F's own stands, and for a night grouped before. None when a unit did not end
    done."""
    from exopipe.phase3.lib.pages import overlay_deep as OD
    nights = [dict(lst=L, night=n, dir=d, excluded=st['left_out'].get(d, [])) for L, n, d in st['nights_before'] if d != _real(out)]
    R = os.path.join(out, '_side', 'replay')
    if os.path.lexists(R):
        shutil.rmtree(R)
    first = None if st['grouped'] or st['regroup_from'] == len(nights) else st['regroup_from']
    got = OD.regrouped(run, label, st['frozen_from'], nights, first, R, st['grouping_state'],
                       f'{label}.{STAGE_REGROUP}', STAGE_REGROUP)
    if got is None:
        return None
    return got.ins, {x['dir']: d for x, (d, _cat) in zip(nights, got.src)}, got.state


def own_input(out, label):
    """(dir, catalog, beams) of this night (its stages `multiples` and `select` have run)."""
    src = stage_catalog(out, label)
    if not src:
        raise _rec().Refusal(f'the night pass in {out} recorded no fitted catalog copy (fitpos)')
    return _real(out), src, os.path.join(out, 'frame_beam_bmaj.csv')


def state_names():
    """The files of the deep grouping state the per-hour item advances: each Stokes' state and event log."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    return [os.path.basename(f('', 'deep', S)) for S in ('I', 'V') for f in (GS.state_path, GS.history_path)]


def copy_state(state, out):
    """The night's copy of F's deep grouping state (state_names) at <out>/STATE_COPY, each copy verified; returns (the copy's
    directory, {name: sha1 of F's file, None when absent})."""
    from exopipe.phase3.core import placement
    dst = os.path.join(out, STATE_COPY)
    if os.path.lexists(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    before = {}
    for name in state_names():
        p = os.path.join(state, name)
        before[name] = _sha1(p) if os.path.exists(p) else None
        if before[name] is not None:
            placement.copy(p, os.path.join(dst, name))
            if _sha1(os.path.join(dst, name)) != before[name]:
                raise _rec().Refusal(f'{p} changed while it was copied to {dst} - REFUSING')
    return dst, before


def _roll_forward(F, doc):
    """Place the night's grouping state (doc: the commit record) into F's state and register the night; each file whose
    sha1 is already the new one is left, one at the old sha1 is replaced (a verified copy), any other REFUSES. Holds both
    Stokes' state locks. Removes the commit record last."""
    from exopipe.phase3.core import placement
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    state, copy_ = doc['state'], doc['copy']
    with contextlib.ExitStack() as locks:
        for S in ('I', 'V'):
            locks.enter_context(GS._Lock(GS.state_lock_path(state, 'deep', S), f'per-hour deep commit {doc["lst"]}_'
                                                                                   f'{doc["night"]}'))
        for name, v in sorted(doc['files'].items()):
            dst = os.path.join(state, name)
            now = _sha1(dst) if os.path.exists(dst) else None
            if now == v['new']:
                continue
            if now != v['old']:
                raise _rec().Refusal(f'the grouping commit of {doc["lst"]} {doc["night"]}: {dst} is neither the state the '
                                     f'night was grouped on (sha1 {str(v["old"])[:12]}) nor its result '
                                     f'({str(v["new"])[:12]}), it is {str(now)[:12]} - REFUSING (the record '
                                     f'{os.path.join(F, PER_HOUR, PENDING)} is kept)')
            src = os.path.join(copy_, name)
            if v['new'] is None or not os.path.exists(src) or _sha1(src) != v['new']:
                raise _rec().Refusal(f'the grouping commit of {doc["lst"]} {doc["night"]}: the night\'s state {src} is '
                                     f'missing or changed - REFUSING (the record {os.path.join(F, PER_HOUR, PENDING)} is kept)')
            placement.copy(src, dst)
        if not any(L == doc['lst'] and n == doc['night'] for L, n, _d in nights_registered(F, doc['tie'])):
            register_night(F, doc['lst'], doc['night'], doc['dir'], doc['tie'])
    os.remove(os.path.join(F, PER_HOUR, PENDING))


def commit_grouping(F, state, copy_, before, lst, night, out, tie):
    """Commit a night's grouping (both Stokes' state files and event logs) and its registry row together (the caller holds
    the items' lock): F's state must still be the one copied (``before``); the commit record F/_per_hour/PENDING names
    every file's sha1 before and after, then _roll_forward places them and registers the night. A death part-way leaves the
    record, and the next holder of the lock rolls it forward (recover_pending) - F never holds one Stokes' new state
    without the other's and the registry row."""
    rec = _rec()
    pend = os.path.join(F, PER_HOUR, PENDING)
    if os.path.exists(pend):
        raise rec.Refusal(f'{pend}: an earlier grouping commit is not finished (recover_pending rolls it forward) - REFUSING')
    files = {}
    for name in state_names():
        p = os.path.join(state, name)
        now = _sha1(p) if os.path.exists(p) else None
        if now != before.get(name):
            raise rec.Refusal(f'{p} changed while the night {night} of {lst} was grouped on its copy - REFUSING (F unchanged)')
        q = os.path.join(copy_, name)
        files[name] = dict(old=now, new=_sha1(q) if os.path.exists(q) else None)
    doc = dict(version=1, lst=lst, night=night, dir=_real(out), tie=tie, state=state, copy=_real(copy_), files=files)
    rec.atomic_write_json(pend, doc, durable=True, place=False)   # on disk before F's state changes
    _roll_forward(F, doc)


def recover_pending(F):
    """Roll forward a grouping commit a dead item left (F/_per_hour/PENDING); returns its night or None."""
    pend = os.path.join(F, PER_HOUR, PENDING)
    if not os.path.exists(pend):
        return None
    with open(pend) as f:
        doc = json.load(f)
    _roll_forward(F, doc)
    return f'{doc["lst"]}_{doc["night"]}'


def _group(run, st, out, label, ins, state, stage=STAGE_GROUP):
    """The two group units <label>.<stage>.<S> (I, then V): the incremental grouping of every detection into ``state``, the
    night's copy of the frozen state (copy_state; commit_grouping places it). Their records name the cell-nights left out
    (st['left_out']). Returns {S: (table, sha1)} or None (a unit did not end done)."""
    from exopipe.phase3.lib.catalog import delta_build as DB
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    from exopipe.phase3.lib.catalog import known_source_windows as KW
    from exopipe.phase3.lib.catalog import multiples_tables as MT
    from exopipe.phase3.lib.catalog import tests_grouping as TG
    side = os.path.join(out, '_side', 'group_input')
    os.makedirs(side, exist_ok=True)
    det_csv, beam_csv = os.path.join(side, 'master_catalog.csv'), os.path.join(side, 'frame_beam_bmaj.csv')
    try:
        DB.merge(ins[0][1], [x[1] for x in ins[1:]], det_csv, 'grouping input')
        DB.merge_keyed(ins[0][2], [x[2] for x in ins[1:] if os.path.isfile(x[2])], beam_csv,
                       ['stokes', 'lst', 'band', 'date'], 'grouping beams')
    except DB.DeltaRefusal as e:
        with run.unit(f'{label}.{stage}.I', tier='deep', stage=stage) as u:
            u.refuse(str(e))
        return None
    order, reserved = GS.naming_order(['V', 'I'])
    tables = {}
    for S in order:
        with run.unit(f'{label}.{stage}.{S}', tier='deep', stage=stage, stokes=S, night=st['night'], lst=st['lst']) as u:
            for x in ins:
                u.add_input(x[1])
            try:
                det = GS.load_det('deep', S, det_csv, beam_csv)
                paths, summ, _res = GS.run_group(
                    det, 'deep', S, out, state, u.name, dict(master_catalog=det_csv, frame_beam=beam_csv),
                    group_mode='incremental', new_state=False,
                    check=lambda pp, S=S: TG.failures(pp, tier='deep', stokes=S, input=det_csv) + MT.failures(
                        pp['detections'], ins[-1][1], S),      # this night's own rows: an earlier night's verdict stands
                    reserved_names=reserved.get(S))
            except GS.StageRefusal as e:
                u.refuse(f'incremental grouping {S}: {e}')
            u.meta['counts'] = summ['counts']; u.note(KW.words(summ['known_sources']))
            u.meta['left_out'] = st.get('left_out') or {}
            u.meta['grouping_table'] = paths['detections']
            u.meta['grouping_table_sha1'] = paths['detections_sha1']
            u.add_output(paths['detections'], 'grouping_table', tier='deep', stokes=S, input=det_csv)
            tables[S] = (paths['detections'], paths['detections_sha1'])
        if u.status != 'done':
            return None
    return tables


def group_tables(d, label):
    """{S: (grouping table, sha1)} by the group records of the night directory ``d``."""
    m = {S: _load(d, f'{label}.{STAGE_GROUP}.{S}').get('meta') or {} for S in ('I', 'V')}
    return {S: (x.get('grouping_table'), x.get('grouping_table_sha1')) for S, x in m.items()}


def held_before(K, before, label):
    """RULING (1) "no for earlier verdicts (a detection removed by a gate stays removed until the periodic audit pass)": the
    detections of key K the per-hour deltas of the nights registered before this one did not serve ({cand_id: [why, where]};
    each night's deep_delta.json names its builder_delta.json, whose builder_removed lists them; the first night that removed a
    detection names it), the nights read / without a delta of K (one that never ran made no verdict), and the newest delta
    record read (dict(path, sha1); None without one)."""
    from exopipe.phase3.lib.catalog.wraps import builder_grouping as BG
    held, read, without, newest = {}, [], [], None
    for L, n, d in before:
        p = os.path.join(d, DELTA)
        try:
            with open(p) as f:
                k = json.load(f)['keys'].get(K)
        except (OSError, ValueError, KeyError):
            k = None
        if not k:
            without.append(f'{L}_{n}')
            continue
        q = k['delta_record']
        if _sha1(q) != k['delta_record_sha1']:
            raise _rec().Refusal(f'{q} is not the delta record {p} names (sha1): the earlier night\'s verdicts are not known - '
                                 f'REFUSING')
        with open(q) as f:
            dr = json.load(f)
        if not isinstance(dr.get('builder_removed'), dict):
            raise _rec().Refusal(f'{q} holds no builder_removed (FROZEN_VERSION {BG.FROZEN_VERSION}): the earlier night\'s '
                                 f'removals are not known - REFUSING')
        for c, why in dr['builder_removed'].items():
            held.setdefault(c, [why, f'per-hour delta of {L} {n}'])
        read.append(f'{L}_{n}')
        newest = dict(path=q, sha1=k['delta_record_sha1'])
    return held, read, without, newest


def _delta(run, d, st, out, label, K, table, sha, nights, before):
    """One key's delta build (unit <label>.night.delta.<K>). ``d``: the night pass's DeepRun (its environment and call).
    nights: the night directories the delta holds (the registry up to and including this night); before: the registry rows
    before this night (their deltas' removals are held, held_before). The catalog is built in <night>/_side/building_<K>/
    and replaces <night>/source_catalogs_<K> only when the build and its content test pass."""
    from exopipe.phase3.lib.catalog import delta_build as DB
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    from exopipe.phase3.lib.search import size_rule as SZ
    F = st['frozen_from']
    cat, counts = None, {}
    with run.unit(f'{label}.{STAGE_DELTA}.{K}', tier='deep', stage=STAGE_DELTA, key=K, night=st['night'], lst=st['lst']) as u:
        rec_p = st['frozen_records'].get(K)
        sel = DB.SELECTED.format(key=K)
        mine = [n for n in nights if _has_rows(os.path.join(n, sel))]
        if not rec_p:
            if mine:
                u.refuse(f'{K}: appended nights hold selected rows of a key the all-nights pass built nothing for: no frozen '
                         f'record to stand on - a new all-nights pass is owed')
            raise _rec().NoInput(f'{K}: no selected row in the all-nights pass or an appended night')
        moved = (st.get('masters_changed') or {}).get(K)
        if moved:
            u.refuse(f'D-I7 {K}: {len(moved)} Master image(s) its all-nights build computed the footprint from changed since '
                     f'(content, not only the modification time; e.g. {moved[:3]}): the key\'s footprint areas and sample '
                     f'densities stand on every LST\'s Master of the band, so the key refuses (the other keys go on) - a new '
                     f'all-nights pass is owed')
        B = os.path.join(out, '_side', f'delta_{K}')
        if os.path.lexists(B):
            shutil.rmtree(B)
        os.makedirs(B)
        try:
            m = DB.merge(os.path.join(F, sel), [os.path.join(n, sel) for n in mine], os.path.join(B, sel), f'delta input {K}')
        except DB.DeltaRefusal as e:
            u.refuse(f'{K}: {e}')
        shutil.copyfile(os.path.join(F, DB.IMAGES), os.path.join(B, DB.IMAGES))
        bad = GS.covers(table, os.path.join(B, sel))
        if bad:
            u.refuse(f'{K}: the grouping {table} does not hold the delta input as selected ({len(bad)}+ rows, e.g. {bad[:3]})')
        szr = SZ.record_of(d.size_rule(), K[0])
        if K[0] == 'V' and st.get('size_rule') and v_not_searched(d.view_root, st['lst'], st['night']):   # no search, so no limits of
            szr = SZ.record_of(st['size_rule'], K[0])                                             # its own: the all-nights pass's (D-I13)
        if st.get('size_rule') and (szr or {}).get('rule') != st['size_rule'].get('rule'):
            u.refuse(f'{K}: the night was searched under the size rule {(szr or {}).get("rule")!r}, the all-nights pass under '
                     f'{st["size_rule"].get("rule")!r}')
        cat = os.path.join(out, f'source_catalogs_{K}')
        try:
            held, read, without, newest = held_before(K, before, label)
        except _rec().Refusal as e:
            u.refuse(f'{K}: {e}')
        held_p = os.path.join(out, '_side', f'held_{K}.json')
        rec_ = _rec()
        rec_.atomic_write_json(held_p, dict(version=1, key=K, held=held, newest=newest, nights_read=read,
                                            nights_without_delta=without), place=False)
        u.meta['held'] = dict(detections=len(held), nights_read=read, nights_without_delta=without)
        bdir = os.path.join(out, '_side', f'building_{K}')
        if os.path.lexists(bdir):
            shutil.rmtree(bdir)
        os.makedirs(bdir)
        new = os.path.join(bdir, os.path.basename(cat))        # the same name: the builder's records name their directory
        u.add_input(rec_p)
        u.add_input(table)
        u.add_input(held_p)
        env = d.env(dict(SZ.catalog_env(szr), **GS.builder_env(table, 'deep', d.grouping_mode, sha1=sha, frozen='delta',
                                                               frozen_record=rec_p, removed_dirs=[F] + list(nights),
                                                               size_rule=szr, held=held_p)))
        rc, tail, hits = d.call(u, GS.builder_runner(), [d.script('build_source_catalogs_v3.py'), sel, new, DB.IMAGES], env,
                                os.path.join(out, f'catalogs_delta_{K}.log'), mode='w', cwd=B, keep=('GROUPING-BUILDER',))
        u.meta['grouping_builder'] = hits[-2:]
        if rc != 0 or not any(h.startswith('GROUPING-BUILDER done') for h in hits):
            u.refuse(f'{K}: the delta build failed (exit {rc}): {(hits or tail or [""])[-1]}')
        ok, detail, counts = DB.content_test(new, m['appended'], held=held)
        u.check(f'delta.content.{K}', ok, value=counts.get('sources'), detail=detail, path=cat)
        if not ok:
            u.refuse(f'{K}: the delta content test failed: {detail}')
        old = f'{cat}.replaced.{os.getpid()}'
        if os.path.lexists(cat):
            os.rename(cat, old)                  # the earlier build kept until the new one is in place
        os.rename(new, cat)
        shutil.rmtree(old, ignore_errors=True)
        shutil.rmtree(bdir, ignore_errors=True)
        u.meta['counts'] = counts
        u.add_output(os.path.join(cat, DB.DELTA_RECORD), 'builder_delta_record', test=False)
    return u, cat, counts


def _sha1(p):
    import hashlib
    h = hashlib.sha1()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _plan(st, out, label):
    yield f'view: the hour\'s published attempts cut to the night under {os.path.join(out, VIEW_DIR)}'
    yield (f'night pass: catalog --tier deep --run {label} --stages {",".join(NIGHT_STAGES)} --deep-night {st["night"]} '
           f'--deep-frozen-from {st["frozen_from"]} --deep-view <view> --parents {st["parent_dir"]} --out {out}')
    yield (f'grouping: incremental, I then V, into {st["grouping_state"]} over the all-nights catalog + '
           f'{len(st["nights_before"])} night(s) appended before + this night (tables under {out})'
           + (f', without {sum(map(len, st["left_out"].values()))} cell-night(s) of theirs excluded since'
              if st['left_out'] else ''))
    yield f'delta builds: {", ".join(sorted(st["frozen_records"]))} (cumulative since the all-nights build) under {out}'


def run(args, run, epochs):
    """The per-hour deep item (module text). Returns an exit code or None (the units decide)."""
    cfg = _cfg()
    rec = _rec()
    from exopipe.phase3.core import cells, placement
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    if not epochs or len(epochs) != 1:
        raise rec.Refusal(f'catalog --tier deep --incremental takes ONE item <LST>_<YYYY-MM-DD> per invocation (got '
                          f'{len(epochs or [])}; the per-hour chain passes one): --out is the night\'s own directory')
    lst, night = cells.parse_epoch(epochs[0])
    named = [flag for dest, flag in OWN_ARGS if getattr(args, dest, None) not in (None, '', [], False)]
    if named:
        raise rec.Refusal(f'catalog --tier deep --incremental runs its own stages and grouping: do not give {", ".join(named)}')
    label = getattr(args, 'run_label', None) or cfg.catalog.DEEP_RUN_LABEL
    args.run_label = label
    from exopipe.phase3.lib.serve import versions
    F = frozen_dir(args, cfg)                            # the work directory of a versioned run
    if not run.dry_run and not versions.work_root(F):    # a run not converted yet: no conversion moves it under the item (LOCKS)
        F = frozen_dir(args, cfg, lock=True)
    out = os.path.abspath(run.out_root)
    inside = _real(out) == _real(F) or _real(out).startswith(_real(F) + os.sep)
    if inside and not _real(out).startswith(os.path.join(_real(F), '_nights') + os.sep):
        raise rec.Refusal(f'--out {out}: the night directory is never the all-nights pass {F} itself nor a directory of it '
                          f'other than its _nights/')
    R = versions.work_root(F)
    if R and not inside and (_real(out) + os.sep).startswith(_real(R) + os.sep):
        raise rec.Refusal(f'--out {out}: inside the versions root {R} of the all-nights pass but not in its work '
                          f'directory {F} - the night directory is never written into a sealed version (its _nights/ '
                          f'is {os.path.join(F, "_nights")})')
    print(f'catalog --tier deep --incremental {lst}_{night}: night directory {out}; all-nights pass {F}', file=sys.stderr)
    if run.dry_run:
        try:
            st = frozen_state(lst, night, label, F, out, cfg)
        except rec.Refusal as e:
            print(f'[{label}.{STAGE_GATE}] REFUSES: {e}')
            return rec.EXIT_REFUSED
        except rec.NoInput as e:
            print(f'[{label}.{STAGE_GATE}] no input: {e}')
            return rec.EXIT_NO_INPUT
        print(f'[{label}.{STAGE_GATE}] frozen state found: {F}; keys {", ".join(sorted(st["frozen_records"]))}')
        for ln in _plan(st, out, label):
            print(f'  {ln}')
        return 0
    os.makedirs(out, exist_ok=True)
    # 1. THE GATE
    with run.unit(f'{label}.{STAGE_GATE}', tier='deep', lst=lst, night=night, stage=STAGE_GATE) as u:
        st = frozen_state(lst, night, label, F, out, cfg)
        for S, g in st['grouping'].items():
            u.add_input(g['path'])
        for p in st['frozen_records'].values():
            u.add_input(p)
        u.add_input(st['evidence']['path'])
        u.add_input(cfg.paths.DATA_DECISIONS)
        done_before = [s for s in NIGHT_STAGES if (rec.load_record(out, 'catalog', f'{label}.{s}') or {}).get('status') == 'done']
        if (done_before or st['grouped']) and not run.resume:
            u.refuse(f'the night directory {out} holds an earlier attempt of the item (' + (
                     'the registry holds the night from it' if st['grouped'] else f'done: {", ".join(done_before)}')
                     + '): run the item with --resume (the chain line does), or give it an empty night directory')
        # D-I12: --inc-parents (the chain passes `pass`: the deep run's latest finished table pass) names the all-nights
        # pass's own parent snapshot - the frozen statistics stand on its parent exclusion (not in the builder's record)
        from exopipe.phase3.lib.catalog import deep_records
        given = getattr(args, 'inc_parents', None)
        if given:
            par, _how, why = deep_records.resolve_parent_arg(given, F, label, cfg)
            if why or not par or _real(par) != _real(st['parent_dir']):
                u.refuse(f'D-I12 --inc-parents {given} resolves to {par} ({why or "resolved"}), not the all-nights pass\'s '
                         f'own parent snapshot {st["parent_dir"]}: the frozen statistics stand on that one - a new all-nights '
                         f'pass is owed when the parents moved on')
        p = os.path.join(out, GATE_RECORD)
        if _tie_of(p) not in (None, st['tie']):              # the directory's earlier attempt stood on another all-nights pass: its
            old = [rec.record_path(out, 'catalog', f'{label}.{s}') for s in done_before] + [os.path.join(out, VIEW_DIR)]
            for q in filter(os.path.lexists, old):           # view and night pass are made again, the old ones are kept aside
                os.rename(q, f'{q}.of_{short_tie(_tie_of(p))}')
        rec.atomic_write_json(p, st, place=False)
        u.add_output(p, 'night_frozen_state', test=False)
        u.meta['frozen_state'] = dict(frozen_from=F, keys=sorted(st['frozen_records']), nights_before=len(st['nights_before']),
                                      grouped=st['grouped'])
    if u.status != 'done':
        return None
    view = os.path.join(out, VIEW_DIR)
    if not st['grouped']:
        # 2. THE VIEW
        with run.unit(f'{label}.{STAGE_VIEW}', tier='deep', lst=lst, night=night, stage=STAGE_VIEW) as u:
            _view(run, u, st, out, cfg)
        if u.status != 'done':
            return rec.EXIT_NO_INPUT if u.status == 'no-input' else None
    # 3. THE NIGHT PASS (its stages resume by their own records with --resume)
    d = night_run(args, run, st, view)
    if not st['grouped']:
        d.execute()
        s, why = _status(run, f'{label}.merge')
        if s == 'no-input':
            print(f'catalog --tier deep --incremental {lst}_{night}: no row of the night ({why})', file=sys.stderr)
            return rec.EXIT_NO_INPUT
        if any(_status(run, f'{label}.{x}')[0] not in ('done', 'no-input', 'skipped-valid') for x in d.stages):
            return None
    # 4. THE GROUPING and 5. THE DELTA BUILDS, one item at a time
    # (a refusal before the grouping has a record of its own: the grouping records of a night that was grouped stay as they are,
    # its next run reads its tables from them)
    with contextlib.ExitStack() as held:
        try:
            held.enter_context(nights_lock(F, cfg.catalog_incremental.DEEP_NIGHT_LOCK_WAIT_S, f'{lst}_{night}'))
            hold_writer(args, F, cfg)       # after it, never before (LOCKS)
        except Exception as e:              # GS.StageRefusal: the holder named; G32 of the writer lock
            with run.unit(f'{label}.{STAGE_GROUP}.before', tier='deep', stage=STAGE_GROUP) as u:
                u.refuse(str(e))
            return None
        grouped = st['grouped']
        try:                                     # read again under the lock: another hour's item may have appended a night
            rolled = recover_pending(F)          # a grouping commit a dead item left, rolled forward first
            if rolled:
                print(f'catalog --tier deep --incremental {lst}_{night}: the unfinished grouping commit of {rolled} rolled '
                      f'forward', file=sys.stderr)
            st = frozen_state(lst, night, label, F, out, cfg)   # D-I8 and the rest again, in both paths, after any wait
            earlier = None if st['grouped'] else earlier_inputs(st, out, label)
        except (rec.Refusal, rec.NoInput, GS.StageRefusal) as e:
            with run.unit(f'{label}.{STAGE_GROUP}.before', tier='deep', stage=STAGE_GROUP) as u:
                u.refuse(f'the frozen state read again under the items\' lock: {e}')
            return None
        if st['grouped'] != grouped and rolled != f'{lst}_{night}':      # (this night's own unfinished commit: go on from it)
            with run.unit(f'{label}.{STAGE_GROUP}.before', tier='deep', stage=STAGE_GROUP) as u:
                u.refuse(f'D-I9 the registry took the night {night} of {lst} from this directory while the item ran')
            return None
        standin, state0 = {}, None
        if not st['grouped']:
            if st['left_out'] or st['regroup_from'] < len(st['nights_before']):
                got = _without_excluded(run, st, out, label)
                if got is None:
                    return None
                earlier, standin, state0 = got
            if not locked_run(d, run, label, earlier):
                return None
            # the night is grouped on a copy of F's state; I, V and the registry row are committed together, only when
            # both Stokes ended done (any other exit leaves F as it was)
            try:
                ins = earlier + [own_input(out, label)]
                copy_, before = copy_state(st['grouping_state'], out)
                for name in state_names() if state0 else ():       # grouped on the nights without the rows excluded since
                    placement.copy(os.path.join(state0, name), os.path.join(copy_, name))
            except (rec.Refusal, OSError) as e:
                with run.unit(f'{label}.{STAGE_GROUP}.I', tier='deep', stage=STAGE_GROUP) as u:
                    u.refuse(f'the copy of the grouping state: {e}')
                return None
            tables = _group(run, st, out, label, ins, copy_)
            if tables is None:
                return None
            try:
                commit_grouping(F, st['grouping_state'], copy_, before, lst, night, out, st['tie'])
            except (rec.Refusal, GS.StageRefusal, OSError) as e:
                with run.unit(f'{label}.{STAGE_GROUP}.commit', tier='deep', stage=STAGE_GROUP) as u:
                    u.refuse(f'the grouping commit: {e}')
                return None
        else:
            tables = group_tables(out, label)
            for S in ('I', 'V'):
                r = rec.load_record(out, 'catalog', f'{label}.{STAGE_GROUP}.{S}') or {}
                if r.get('status') != 'done' or not tables[S][0] or not os.path.isfile(tables[S][0]):
                    with run.unit(f'{label}.{STAGE_GROUP}.{S}', tier='deep', stage=STAGE_GROUP) as u:
                        u.refuse(f'--resume: the registry holds the night from {out} but its group record {S} is not done')
                    return None
        # the registry up to and including this night (a rerun of an earlier night never takes a later one)
        before, nights = registry_through(nights_registered(F, st['tie']), lst, night)
        p = os.path.join(out, DELTA)
        inputs = delta_inputs(st, tables, nights, before)
        why = delta_valid(p, inputs) if st['grouped'] else 'a new night'
        if not why:                              # the done record of the record unit stays as written (record.Run)
            u = run.unit(f'{label}.{STAGE_RECORD}', tier='deep', lst=lst, night=night, stage=STAGE_RECORD)
            u.status, u.reason = 'skipped-valid', (f'{p}: the same nights, frozen records, grouping tables and earlier '
                                                   f'deltas, and every key\'s delta record (sha1) unchanged')
            print(f'catalog --tier deep --incremental {lst}_{night}: skipped ({u.reason})', file=sys.stderr)
            return None
        left_out = {n: st['left_out'][n] for n in nights if n in st['left_out']}
        was = left_out_at(out, label) if st['grouped'] else left_out
        if was != left_out:                      # not grouped again: the state of the nights after it stands on its own
            with run.unit(f'{label}.{STAGE_GROUP}.before', tier='deep', stage=STAGE_GROUP) as u:
                u.refuse(f'D-I8 the night {night} of {lst} was grouped with other cell-nights of earlier nights left out '
                         f'({sorted(sum(was.values(), []))[:3]}) than are excluded now (data_decisions.csv: '
                         f'{sorted(sum(left_out.values(), []))[:3]}): no catalog is built from that grouping. The next night\'s '
                         f'item groups every night as the decisions are then, this one included')
            return None
        if st['grouped'] and left_out:
            got = _without_excluded(run, st, out, label)
            if got is None:
                return None
            standin = got[1]
        d.chain.reload()                         # the night pass's records as written (size_rule, env read them)
        keys, refused = {}, {}
        for K in cfg.catalog.DEEP_ASSOC_KEYS:
            x, cat, counts = _delta(run, d, st, out, label, K, *tables[K[0]], [standin.get(n, n) for n in nights], before)
            if x.status == 'no-input':
                continue
            if x.status == 'refused' and (x.reason or '').startswith('D-I7 '):
                refused[K] = x.reason            # the key refuses, the other keys go on (D-I7)
                continue
            if x.status != 'done':
                return None
            keys[K] = dict(catalog=cat, delta_record=os.path.join(cat, 'builder_delta.json'),
                           delta_record_sha1=_sha1(os.path.join(cat, 'builder_delta.json')), counts=counts)
        with run.unit(f'{label}.{STAGE_RECORD}', tier='deep', lst=lst, night=night, stage=STAGE_RECORD) as u:
            rec.atomic_write_json(p, dict(version=DELTA_VERSION, lst=lst, night=night, label=label, frozen_from=F,
                                          nights=nights, grouping={S: dict(path=t, sha1=s_) for S, (t, s_) in tables.items()},
                                          keys=keys, keys_refused=refused, inputs=inputs, view=view, left_out=left_out),
                                  place=True)
            u.add_output(p, 'deep_delta_record', test=False)
    return None


def registry_through(regd, lst, night):
    """(the registry rows before the night, the night directories up to and including it): a night's deltas hold the nights
    registered before it and itself, never one registered after it (a rerun of an earlier night). REFUSES a night the
    registry does not hold."""
    for i, (L, n_, _d) in enumerate(regd):
        if (L, n_) == (lst, night):
            return regd[:i], [d_ for _L, _n, d_ in regd[:i + 1]]
    raise _rec().Refusal(f'D-I9 the night {night} of {lst} is not in the registry')


def delta_inputs(st, tables, nights, before):
    """What a night's deltas stand on: the nights, each key's frozen record (sha1), the grouping tables (sha1) and the earlier
    nights' delta records (sha1 of each deep_delta.json; their removals are held, ruling (1))."""
    return dict(nights=list(nights), frozen_records={K: _sha1(p) for K, p in sorted(st['frozen_records'].items())},
                grouping={S: s_ for S, (_t, s_) in sorted(tables.items())},
                earlier_deltas={d: (_sha1(os.path.join(d, DELTA)) if os.path.exists(os.path.join(d, DELTA)) else None)
                                for _L, _n, d in before})


def delta_valid(p, inputs, refused_ok=False):
    """'' when the night's deep_delta.json ``p`` was made from ``inputs``, refused no key (``refused_ok``: a reader that
    decides about the refused keys itself), and each key's delta record is the file it names (sha1); else why not."""
    try:
        with open(p) as f:
            r = json.load(f)
    except (OSError, ValueError) as e:
        return f'no record ({type(e).__name__})'
    if r.get('version') != DELTA_VERSION or r.get('inputs') != inputs:
        return 'made from other inputs'
    if r.get('keys_refused') and not refused_ok:
        return f'keys refused before: {sorted(r["keys_refused"])}'
    for K, k in sorted((r.get('keys') or {}).items()):
        q = k.get('delta_record') or ''
        if not os.path.isfile(q) or _sha1(q) != k.get('delta_record_sha1'):
            return f'{K}: {q} is not the delta record named (sha1)'
    return ''


# ---------------------------------------------------------------------------------------------------------------------
# what the later steps of the chain stand on: the newest night's deltas (forced, pages and serve of the deep tier)
# ---------------------------------------------------------------------------------------------------------------------

def standing(F, label, ready=None, wait_s=0):
    """What the per-hour catalog items have added to the all-nights pass F, for the steps after them: a dict of
      tables   the all-nights grouping tables ({S: {path, sha1}}), tie: grouping_tie of them;
      nights   the registry's nights in order, [(lst, night, dir)];
      newest   (lst, night, dir) of the LAST registered night whose delta record stands and is ``ready``, doc: that record
               (its deltas are cumulative: they hold every night registered up to it), path and sha1 of the file; None
               without one. ``ready``(dir, doc): '' or, in words, what the reader's own step still owes the night;
      owed     the nights registered after it, [(lst, night, dir, why)]: what each still lacks.
    Refusal in words when the all-nights pass has not finished (FIRST_RUN), its tables moved (D-I3), a grouping commit is
    not finished (no_commit: ``wait_s``, for a caller that does not hold the writer lock, is how long a live one is waited for),
    the registry is of two passes (D-I9), or a night's delta record was made from other inputs than the present ones. Read only."""
    rec = _rec()
    if not os.path.isdir(F):
        raise rec.Refusal(f'D-I2 no all-nights deep pass at {F}. {FIRST_RUN}')
    bad = [f'{label}.group.{S}' for S in ('I', 'V') if _load(F, f'{label}.group.{S}').get('status') != 'done']
    if bad:
        raise rec.Refusal(f'D-I2 the all-nights deep pass {F} has not finished under design B ({", ".join(bad)} not done): '
                          f'there is no frozen state a night could be added to. {FIRST_RUN}')
    tables = frozen_tables(F, label)
    tie = grouping_tie(tables)
    no_commit(F, label, wait_s)
    regd = nights_registered(F, tie)
    got = dict(tables=tables, tie=tie, nights=regd, newest=None, doc=None, path=None, sha1=None, owed=[])
    for i in range(len(regd) - 1, -1, -1):
        lst, night, d = regd[i]
        p = os.path.join(d, DELTA)
        if not os.path.exists(p):
            got['owed'].insert(0, (lst, night, d, f'its delta builds have not ended - run '
                                                  f'{_rerun(label, dict(lst=lst, night=night))}'))
            continue
        why = record_stands(p, F, regd, i)
        if why:
            raise rec.Refusal(f'{p}: the delta record of {lst}_{night} does not stand ({why}) - run '
                              f'{_rerun(label, dict(lst=lst, night=night))}')
        with open(p) as f:
            doc = json.load(f)
        why = ready(d, doc) if ready else ''
        if why:
            got['owed'].insert(0, (lst, night, d, why))
            continue
        got.update(newest=regd[i], doc=doc, path=p, sha1=_sha1(p))
        break
    return got


def _rerun(label, x):
    return (f'`exopipe3 catalog --tier deep --incremental --inc-parents pass --run {label} --resume --epochs '
            f'{x.get("lst")}_{x.get("night")}`')


def record_stands(p, F, regd, i):
    """'' when the delta record ``p`` of the registry's night ``i`` was made from the present inputs (delta_inputs of the
    frozen records of its own keys, its own grouping tables and the nights registered before it) and names the delta
    records on disk; else why not. A record with keys refused (D-I7) stands: the reader decides about its keys."""
    try:
        with open(p) as f:
            doc = json.load(f)
        tables = {S: (g['path'], g['sha1']) for S, g in doc['grouping'].items()}
        keys = sorted(doc['inputs']['frozen_records'])
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        return f'unreadable ({type(e).__name__}: {e})'
    if _real(doc.get('frozen_from') or '') != _real(F):
        return f'it stands on another all-nights pass, {doc.get("frozen_from")}'
    if (doc.get('lst'), doc.get('night')) != regd[i][:2]:
        return f'it is of {doc.get("lst")}_{doc.get("night")}'
    gone = [t for t, _s in tables.values() if not os.path.isfile(t)]
    if gone:
        return f'its grouping table {gone[0]} is gone'
    from exopipe.phase3.lib.catalog import delta_build as DB
    st = dict(frozen_records={K: os.path.join(F, f'source_catalogs_{K}', DB.FROZEN_RECORD) for K in keys})
    lost = [q for q in st['frozen_records'].values() if not os.path.isfile(q)]
    if lost:
        return f'the all-nights build record {lost[0]} is gone'
    now = {S: (t, _sha1(t)) for S, (t, _s) in tables.items()}
    return delta_valid(p, delta_inputs(st, now, [d for _L, _n, d in regd[:i + 1]], regd[:i]), refused_ok=True)


def standing_item(got, lst, night):
    """The item's place in ``got`` (standing): returns its night directory when the newest deltas hold it. NoInput in words
    when the registry does not hold the night (the catalog item ended before the grouping: nothing of it is to be shown);
    Refusal when it holds the night and no finished deltas hold it (got['owed'])."""
    rec = _rec()
    names = [(L, n) for L, n, _d in got['nights']]
    if (lst, night) not in names:
        raise rec.NoInput(f'the night {night} of {lst} is not among the {len(names)} night(s) added to the all-nights deep pass '
                          f'(the per-hour catalog step ended without a detection of it, or has not run)')
    for L, n, d, why in got['owed']:
        if (L, n) == (lst, night):
            raise rec.Refusal(f'the night {night} of {lst} is added to the all-nights deep pass and no finished catalog holds '
                              f'its detections: {why}')
    return got['nights'][names.index((lst, night))][2]


def night_tables(d, label):
    """The files of a night directory with the rows it added: what D-I8 tests, and its image table."""
    from exopipe.phase3.lib.catalog import delta_build as DB
    from exopipe.phase3.lib.catalog import multiples_tables as MT
    cp = (_load(d, f'{label}.conform').get('meta') or {}).get('copies') or {}
    return [p for p in [stage_catalog(d, label), cp.get(MT.POOL), os.path.join(d, 'master_catalog.csv'), os.path.join(d, DB.IMAGES)]
            + [os.path.join(d, DB.SELECTED.format(key=K)) for K in _cfg().catalog.DEEP_ASSOC_KEYS] if p]


def excluded_rows(paths, cadence='deep'):
    """{(lst, band, night)} of the rows of the CSV files ``paths`` (absent: none) that data_decisions.csv excludes NOW."""
    from exopipe.phase3.core import exclusions
    EX = exclusions.for_tier(cadence, fresh=True)
    cells = {(r.get('lst') or '', r.get('band') or r.get('scope') or '', (r.get('date') or '')[:10])
             for p in dict.fromkeys(paths) if p for r in _rows(p)}
    return {c for c in cells if EX.is_excluded(*c)}


if __name__ == '__main__':          # not a script: the catalog step runs it (exopipe3 catalog --tier deep --incremental)
    sys.exit('run: exopipe3 catalog --tier deep --incremental --run <label> --epochs <LST>_<YYYY-MM-DD>')
