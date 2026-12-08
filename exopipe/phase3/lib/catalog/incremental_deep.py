"""`exopipe3 catalog --tier deep --incremental --epochs <LST>_<YYYY-MM-DD>`: the deep tier of ONE night of one LST hour in the
per-hour chain (runner.CHAINS['epoch']), judged and built on the frozen state of the all-nights deep pass under design B.

Design: plan/designs/ROW64_DEEP_PER_HOUR_CATALOG_DESIGN_20261126.md, option A ("a night pass on a frozen state", the 10-minute
tier's design applied to the deep tier), approved by Gregg 2026-11-27 ("All recommendations approved."). Rulings (fix ledger
R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS): (1) a new night may change an earlier source's identity and never an earlier
verdict ("no for earlier verdicts (a detection removed by a gate stays removed until the periodic audit pass)"); (2) frozen
statistics from earlier nights judge a new night, so the result does not depend on the order in which nights arrive.

The frozen state is the all-nights deep pass's run directory F (default paths.TRANSIENTS_ROOT/Run_<label>, the run --run
names; --deep-frozen-from another, e.g. a scratch pass): its grouping state F/<catalog_grouping.STATE_SUBDIR>, its grouping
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
              done (associate: or no-input);
        D-I3  its grouping tables are unchanged (the sha1 its group records recorded) and its grouping state exists;
        D-I4  a frozen record of every key with selected rows, built on that grouping table (sha1), tier deep, at the
              runner's record version (FROZEN_VERSION 5: the record holds the sigma-stack removals the delta builds keep
              out, ruling (1));
        D-I5  the module versions are pinned: each record's builder is one catalog_grouping.FROZEN_BUILDER_SHA1 lists;
        D-I6  the pulsar evidence is readable at the current rules version (conform_check.read_evidence);
        D-I7  the Masters each record's footprint was computed from are unchanged (size, modification time) - DISCREPANCY
              with the design, which asks for a per-cell refusal: the builder's footprint check refuses the whole key when
              any Master of a band it holds changed (wraps/builder_grouping.Frozen._footprint_check), so the item refuses;
        D-I8  exclusions tested live: no detection of the all-nights pass's fitted catalog, or of a night appended since,
              is in a cell-night excluded now (core/exclusions, data_decisions.csv) - an exclusion added since needs a new
              all-nights pass;
        D-I9  the night is not appended twice: the nights registry F/_per_hour/nights.csv lists it from no other directory.
        It ends no-input (exit 3; the chain goes on) when F's image table already holds the night of this hour: its rows are
        the all-nights pass's, never appended a second time.
  <label>.night.view   the hour's published attempts by the shared resolver (deep_chain.DeepRun.published_by_resolver),
        each cut to the night (night_view.build_deep, under <night directory>/_side/night_view) and the view's content test
        (night_view.verify_deep). D-I10: every attempt of the hour reads its rules record 'once-in-search' at the current
        rules version (conform_check.rules_findings) - else REFUSES (the re-search, step 2 of FIRST_RUN). D-I11: a cell of
        the hour without a parent catalog in the all-nights pass's parent snapshot is a CELL refusal (left out of the view;
        the hour goes on for the other cells). A view without a row of the night ends the item no-input.
  <label>.preflight .. <label>.select   THE NIGHT PASS (deep_chain.DeepRun night mode: --deep-night, --deep-frozen-from,
        --deep-view): the full chain's stages on the night's rows only, read through the view, with the all-nights pass's
        parent snapshot; the pulsar stage adds the frozen evidence (no verdict for it). A merge with no row ends no-input.
  <label>.night.group.I, .group.V   the INCREMENTAL grouping (grouping_stage.run_group, mode incremental) into the
        all-nights pass's state, of every detection: the all-nights pass's fitted catalog, every night appended before
        (the registry, in its order) and this night's, I first (THE NAMING RULE). The tables go to the night directory
        (grouping_<S>/), never F's (D-I3 stays true); the night is then registered in nights.csv.
  <label>.night.delta.<K>   the DELTA build of each key with a frozen record (wraps/builder_grouping.py mode `delta`): a
        build directory <night>/_side/delta_<K> holding F's selected_<K>.csv followed by the selected rows of every appended
        night and this one (delta_build.merge: F's bytes kept, appended rows sorted by cand_id) and F's image table byte for
        byte (the wrap refuses another); output <night>/source_catalogs_<K>; delta_build.content_test. A delta is CUMULATIVE
        since the all-nights build: the newest supersedes the earlier ones. The night's size rule must be F's.
  <label>.night.record   <night directory>/deep_delta.json (DELTA): the night, the frozen pass, the nights the deltas hold,
        the grouping tables, per key the catalog directory, its builder_delta.json (sha1) and its content-test counts - what
        the pages read.
The grouping, the delta builds and the record of one item hold F/_per_hour/<NIGHT_LOCK> (an item of another hour waits up to
catalog_incremental.DEEP_NIGHT_LOCK_WAIT_S, then refuses).
AN ITEM RUN AGAIN: without --resume the gate REFUSES a night directory holding done units of an earlier attempt and a night
the registry already holds from this directory. With --resume (the chain line passes it): a night the registry holds from this
directory runs its delta builds and record again (the grouping is never run again for no new night); otherwise the view is
reused when its content test passes and the night pass resumes by its own records (DeepRun.skip_if_valid).

Not here: the first all-nights pass (FIRST_RUN), the weekly audit pass that re-freezes the state, the catalog views of the
pages (delta_build.view_catalog for the deep layout) and the identity, localization and list stages of the night.
"""
import contextlib
import copy
import csv
import json
import os
import shutil
import sys

STAGE_GATE = 'night.frozen-state'
STAGE_VIEW = 'night.view'
STAGE_GROUP = 'night.group'
STAGE_DELTA = 'night.delta'
STAGE_RECORD = 'night.record'
NIGHT_STAGES = ('preflight', 'harvest', 'merge', 'pulsars', 'conform', 'fitpos', 'select')   # the night pass (DeepRun)
GATE_RECORD = 'frozen_state.json'        # in the night directory: the frozen state the night stood on
VIEW_DIR = os.path.join('_side', 'night_view')
PER_HOUR = '_per_hour'                   # in the frozen pass's directory: the nights registry and the items' lock
NIGHTS = 'nights.csv'                    # lst,night,dir: the nights appended to the frozen state, in order
NIGHTS_COLS = ['lst', 'night', 'dir']
NIGHT_LOCK = '.deep_night_items.lock'
DELTA = 'deep_delta.json'                # in the night directory: what the night's delta builds hold (the pages read it)
DELTA_VERSION = 1
# what writes the frozen state (named in every refusal of the gate)
FIRST_RUN = ('The frozen state is written by the first all-nights deep pass under design B and catalog_conform.MODE \'check\' '
             '(cutover row 64, design ROW64_DEEP_PER_HOUR_CATALOG_DESIGN_20261126 section 6), in this order: step 2, the v2 '
             're-search of the deep attempts under the in-search rules (912 attempts: 456 cells x 2 Stokes; 0 of 912 read '
             'their rules record today) - it waits on Gregg\'s search:deep / archive:search_deep allowance and is complete '
             'when every merged attempt reads search_rules.json \'once-in-search\' at the current rules version; then step 3, '
             '`exopipe3 catalog --tier deep --run <label> --group-new-state` (preflight..fork), `exopipe3 forced --tier deep '
             '--run <label>`, `exopipe3 catalog --tier deep --run <label> --from union`, which writes the grouping state, '
             'source_catalogs_<K>/builder_frozen.json of every key and pulsar_evidence.csv')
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


def frozen_dir(args, cfg=None):
    """The all-nights pass's run directory F: --deep-frozen-from, else paths.TRANSIENTS_ROOT/Run_<label>."""
    cfg = cfg or _cfg()
    given = getattr(args, 'deep_frozen_from', None)
    if given:
        return os.path.abspath(given)
    return f'{cfg.paths.TRANSIENTS_ROOT}/Run_{getattr(args, "run_label", None) or cfg.catalog.DEEP_RUN_LABEL}'


def night_dir(F, lst, night, cfg=None):
    return (cfg or _cfg()).catalog_incremental.DEEP_NIGHT_DIR.format(frozen=F, lst=lst, night=night)


def default_out(args):
    """The night directory of the ONE --epochs item; with none or several, the nights' root (run refuses)."""
    from exopipe.phase3.core import cells
    cfg = _cfg()
    F = frozen_dir(args, cfg)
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


def nights_registered(F):
    """[(lst, night, dir)] of F/_per_hour/nights.csv, in order (none: empty)."""
    return [(r['lst'], r['night'], r['dir']) for r in _rows(os.path.join(F, PER_HOUR, NIGHTS))]


def register_night(F, lst, night, out):
    p = os.path.join(F, PER_HOUR, NIGHTS)
    rows = nights_registered(F)
    if any(L == lst and n == night for L, n, _d in rows):
        raise _rec().Refusal(f'D-I9 the night {night} of {lst} is in {p} already')
    rows.append((lst, night, _real(out)))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    from exopipe.phase3.core import placement
    with placement.atomic(p) as tmp, open(tmp, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(NIGHTS_COLS)
        w.writerows(rows)


def selection_catalog(F, label):
    """The all-nights pass's fitted catalog (the grouping's input: the fitpos record's copy, deep_chain._group_one)."""
    src = ((_load(F, f'{label}.fitpos').get('meta') or {}).get('copies') or {}).get('master_catalog.csv')
    if not src:
        raise _rec().Refusal(f'D-I2 the fitpos record of {F} names no fitted catalog copy. {FIRST_RUN}')
    return src


def frozen_state(lst, night, label, F, out, cfg=None):
    """THE GATE (D-I1 .. D-I9 of the module text): the state the night stands on; raises record.Refusal when a part of it
    is absent or moved, record.NoInput when the all-nights pass already holds the night of this hour."""
    cfg = cfg or _cfg()
    rec = _rec()
    from exopipe.phase3.lib.catalog import conform_check as CC
    from exopipe.phase3.lib.catalog import delta_build as DB
    from exopipe.phase3.lib.catalog import grouping_stage as GS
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
    want = ([f'{label}.{s}' for s in NIGHT_STAGES] + [f'{label}.group.{S}' for S in ('I', 'V')]
            + [f'{label}.associate.{K}' for K in keys])
    bad = []
    for name in want:
        st = _load(F, name).get('status')
        ok = st == 'done' or (st == 'no-input' and name.startswith(f'{label}.associate.'))
        if not ok:
            bad.append(f'{name} {st or "unrecorded"}')
    if bad:
        raise rec.Refusal(f'D-I2 the all-nights deep pass {F} has not finished under design B and the check ({len(bad)} '
                          f'unit(s): {", ".join(bad[:6])}{" ..." if len(bad) > 6 else ""}). {FIRST_RUN}')
    images = os.path.join(F, DB.IMAGES)
    n = sum(1 for r in _rows(images) if r.get('lst') == lst and (r.get('date') or '')[:10] == night)
    if n:
        raise rec.NoInput(f'the night {night} of {lst} is in the all-nights pass {F} ({n} rows of its image table '
                          f'{DB.IMAGES}): its deep rows are that pass\'s, never appended a second time')
    tables = {}
    for S in ('I', 'V'):
        meta = _load(F, f'{label}.group.{S}').get('meta') or {}
        table, sha = meta.get('grouping_table'), meta.get('grouping_table_sha1')
        if not table or not os.path.isfile(table) or not sha or GS.table_digest(table) != sha:
            raise rec.Refusal(f'D-I3 the all-nights grouping table of Stokes {S} ({table}) is missing or is not the one its '
                              f'group record recorded (sha1 {str(sha)[:12]}): the frozen state moved - a new all-nights pass '
                              f'is owed. {FIRST_RUN}')
        tables[S] = dict(path=table, sha1=sha)
    state = os.path.join(F, cfg.catalog_grouping.STATE_SUBDIR)
    if not os.path.isdir(state):
        raise rec.Refusal(f'D-I3 the all-nights pass {F} holds no grouping state {state}. {FIRST_RUN}')
    pinned = [x for x in cfg.catalog_grouping.FROZEN_BUILDER_SHA1 if x]
    frozen, missing = {}, []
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
        moved = []                               # D-I7: the Masters the footprint stands on
        for band, lst_rows in sorted(((r.get('footprint_inputs') or {}).get('masters') or {}).items()):
            if band not in (r.get('area') or {}):
                continue
            for L, path, size, mtime in lst_rows:
                try:
                    st = os.stat(path)
                    now = [st.st_size, st.st_mtime_ns]
                except OSError:
                    now = None
                if now != [size, mtime]:
                    moved.append(f'{L} {band} {path}')
        if moved:
            raise rec.Refusal(f'D-I7 {len(moved)} Master image(s) the all-nights build {K} computed its footprint from changed '
                              f'since (e.g. {moved[:3]}): the builder refuses the whole key (wraps/builder_grouping.Frozen.'
                              f'_footprint_check) - a new all-nights pass is owed')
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
    regd = nights_registered(F)
    cats = [src] + [((_load(d, f'{label}.fitpos').get('meta') or {}).get('copies') or {}).get('master_catalog.csv')
                    for _L, _n, d in regd if d != _real(out)]          # and every night appended before (their rows are in
    excl = sorted({(r['lst'], r['band'], (r['date'] or '')[:10]) for p in cats if p for r in _rows(p)   # the deltas)
                   if EX.is_excluded(r['lst'], r['band'], (r['date'] or '')[:10])})
    if excl:
        raise rec.Refusal(f'D-I8 {len(excl)} cell-night(s) of the all-nights pass\'s fitted catalog or of a night appended '
                          f'since are excluded now (data_decisions.csv), e.g. {excl[:3]}: an exclusion added since the frozen '
                          f'pass - a new all-nights pass is owed (exclusion is absolute; the frozen statistics and the '
                          f'cumulative deltas hold their rows)')
    for L, n_, d in regd:
        if L == lst and n_ == night and d != _real(out):
            raise rec.Refusal(f'D-I9 the night {night} of {lst} was appended from {d}, not from {out}: one night of an hour '
                              f'has one directory')
    par = (_load(F, f'{label}.preflight').get('meta') or {}).get('parent_dir')
    if not par or not os.path.isdir(par):
        raise rec.Refusal(f'D-I2 the preflight record of {F} names no parent snapshot ({par}). {FIRST_RUN}')
    return dict(version=1, lst=lst, night=night, label=label, frozen_from=_real(F), night_dir=_real(out),
                grouping=tables, grouping_state=state, frozen_records=frozen, evidence=dict(path=ev, rows=n_ev),
                selection=src, parent_dir=par, size_rule=(_load(F, f'{label}.merge').get('meta') or {}).get('size_rule'),
                nights_before=[list(x) for x in regd], grouped=any(L == lst and n_ == night for L, n_, _d in regd))


# ---------------------------------------------------------------------------------------------------------------------
# the view
# ---------------------------------------------------------------------------------------------------------------------

def hour_attempts(label, lst, cfg=None):
    """[{cell, stokes, node, att, dir}] of the hour's published attempts by the shared resolver (DeepRun.
    published_by_resolver); raises record.Refusal on an attempt it does not settle."""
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
    return [dict(cell=cell, stokes=st, node=v[0], att=v[1], dir=v[2]) for st, m in sorted(pub.items())
            for cell, v in sorted(m.items())]


def view_rows(view, night):
    """(detections, image rows) of the night in the view (its manifest's kept rows)."""
    from exopipe.phase3.lib.catalog import night_view as NV
    with open(os.path.join(view, NV.MANIFEST)) as f:
        r = json.load(f)
    return r['rows']['master_catalog.csv'][1], r['rows']['v_deep_images.csv'][1]


def _view(run, u, st, out, cfg):
    """The view unit's body: the hour's attempts, the rules and parent gates, the view and its content test. Returns the view
    root, or None when the night has no row (the unit then ends no-input)."""
    rec = _rec()
    from exopipe.phase3.lib.catalog import conform_check as CC
    from exopipe.phase3.lib.catalog import deep_ported
    from exopipe.phase3.lib.catalog import night_view as NV
    lst, night, label = st['lst'], st['night'], st['label']
    view = os.path.join(out, VIEW_DIR)
    if os.path.lexists(view):
        ok, n, detail = NV.verify_deep(view)
        if not (run.resume and ok):
            u.refuse(f'the night view {view} exists' + (f' and its content test fails ({detail})' if not ok else '')
                     + ': a view is built once (run the item with --resume to reuse a view that passes its content test, '
                       'or give it an empty night directory)')
        u.note(f'--resume: the view {view} reused (content test PASS: {detail})')
    else:
        atts = hour_attempts(label, lst, cfg)
        if not atts:
            raise rec.NoInput(f'no published deep attempt of {lst}')
        rd = [dict(a, rd=os.path.join(a['dir'], 'transients', f'Run_{label}')) for a in atts]
        rules = CC.rules_findings(rd)
        if rules:
            u.refuse(f'D-I10 {len(rules)} of the {len(atts)} published attempts of {lst} were not searched under the in-search '
                     f'rules at the current version (e.g. {rules[:2]}): the check refuses them. {FIRST_RUN}')
        why = {}
        _cells, miss = deep_ported.parents_missing(st['parent_dir'], cfg.paths.COADD_SB_ROOT, why)
        gone = sorted({a['cell'] for a in atts} & set(miss))
        for cell in gone:                        # a cell refusal: the hour goes on for the other cells
            u.refuse_item(os.path.join(cfg.paths.COADD_SB_ROOT, cell), f'D-I11 {cell}: no parent catalog in the all-nights '
                          f'pass\'s parent snapshot {st["parent_dir"]} ({why.get(cell, "missing")})', gate='D-I11')
        atts = [a for a in atts if a['cell'] not in gone]
        if not atts:
            u.refuse(f'D-I11 no cell of {lst} has a parent catalog in {st["parent_dir"]}')
        try:
            NV.build_deep(atts, view, label, night)
        except NV.ViewRefusal as e:
            u.refuse(f'night view: {e}')
        ok, n, detail = NV.verify_deep(view)
        u.check('night-view.content', ok, value=n, detail=detail, path=view)
        if not ok:
            u.refuse(f'the night view fails its content test: {detail}')
        u.meta['cells_refused'] = gone
    u.add_output(os.path.join(view, NV.MANIFEST), 'night_view_manifest', test=False)
    dets, imgs = view_rows(view, night)
    u.meta['night_rows'] = dict(detections=dets, images=imgs)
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
    """The DeepRun of the night pass (night mode), its stages NIGHT_STAGES."""
    from exopipe.phase3.lib.catalog import deep_chain as DC
    return DC.DeepRun(_night_args(args, st, view), run, NIGHT_STAGES)


def _status(run, name):
    for x in reversed(run.units):
        if x.name == name:
            return x.status, x.reason
    return None, None


def nights_lock(F, wait_s, what):
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    os.makedirs(os.path.join(F, PER_HOUR), exist_ok=True)
    return GS._Lock(os.path.join(F, PER_HOUR, NIGHT_LOCK), f'per-hour deep item {what}', wait_s=wait_s)


def night_inputs(st, out, label):
    """[(dir, fitted catalog, beams)] of the frozen pass, every night appended before and this night, in that order."""
    F = st['frozen_from']
    out_ = [(F, st['selection'], os.path.join(F, 'frame_beam_bmaj.csv'))]
    for _L, _n, d in st['nights_before']:
        if d == _real(out):
            continue
        r = _rec().load_record(d, 'catalog', f'{label}.fitpos') or {}
        src = ((r.get('meta') or {}).get('copies') or {}).get('master_catalog.csv')
        if r.get('status') not in ('done', 'no-input') or not src:
            raise _rec().Refusal(f'the night appended before from {d} holds no done fitpos record with its catalog copy')
        out_.append((d, src, os.path.join(d, 'frame_beam_bmaj.csv')))
    src = ((_rec().load_record(out, 'catalog', f'{label}.fitpos') or {}).get('meta') or {}).get('copies', {}).get(
        'master_catalog.csv')
    if not src:
        raise _rec().Refusal(f'the night pass in {out} recorded no fitted catalog copy (fitpos)')
    out_.append((_real(out), src, os.path.join(out, 'frame_beam_bmaj.csv')))
    return out_


def _group(run, st, out, label, ins):
    """The two group units (I, then V): the incremental grouping of every detection into the frozen state. Returns {S:
    (table, sha1)} or None (a unit did not end done)."""
    from exopipe.phase3.lib.catalog import delta_build as DB
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    from exopipe.phase3.lib.catalog import tests_grouping as TG
    side = os.path.join(out, '_side', 'group_input')
    os.makedirs(side, exist_ok=True)
    det_csv, beam_csv = os.path.join(side, 'master_catalog.csv'), os.path.join(side, 'frame_beam_bmaj.csv')
    try:
        DB.merge(ins[0][1], [x[1] for x in ins[1:]], det_csv, 'grouping input')
        DB.merge_keyed(ins[0][2], [x[2] for x in ins[1:] if os.path.isfile(x[2])], beam_csv,
                       ['stokes', 'lst', 'band', 'date'], 'grouping beams')
    except DB.DeltaRefusal as e:
        with run.unit(f'{label}.{STAGE_GROUP}.I', tier='deep', stage=STAGE_GROUP) as u:
            u.refuse(str(e))
        return None
    order, reserved = GS.naming_order(['V', 'I'])
    tables = {}
    for S in order:
        with run.unit(f'{label}.{STAGE_GROUP}.{S}', tier='deep', stage=STAGE_GROUP, stokes=S, night=st['night'],
                      lst=st['lst']) as u:
            for x in ins:
                u.add_input(x[1])
            try:
                det = GS.load_det('deep', S, det_csv, beam_csv)
                paths, summ, _res = GS.run_group(
                    det, 'deep', S, out, st['grouping_state'], u.name, dict(master_catalog=det_csv, frame_beam=beam_csv),
                    group_mode='incremental', new_state=False,
                    check=lambda pp, S=S: TG.failures(pp, tier='deep', stokes=S, input=det_csv),
                    reserved_names=reserved.get(S))
            except GS.StageRefusal as e:
                u.refuse(f'incremental grouping {S}: {e}')
            u.meta['counts'] = summ['counts']
            u.meta['grouping_table'] = paths['detections']
            u.meta['grouping_table_sha1'] = paths['detections_sha1']
            u.add_output(paths['detections'], 'grouping_table', tier='deep', stokes=S, input=det_csv)
            tables[S] = (paths['detections'], paths['detections_sha1'])
        if u.status != 'done':
            return None
    return tables


def _delta(run, d, st, out, label, K, table, sha, nights):
    """One key's delta build (unit <label>.night.delta.<K>). ``d``: the night pass's DeepRun (its environment and call)."""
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
        szr = d.size_rule()
        if st.get('size_rule') and (szr or {}).get('rule') != st['size_rule'].get('rule'):
            u.refuse(f'{K}: the night was searched under the size rule {(szr or {}).get("rule")!r}, the all-nights pass under '
                     f'{st["size_rule"].get("rule")!r}')
        cat = os.path.join(out, f'source_catalogs_{K}')
        if os.path.lexists(cat):
            shutil.rmtree(cat)
        u.add_input(rec_p)
        u.add_input(table)
        env = d.env(dict(SZ.catalog_env(szr), **GS.builder_env(table, 'deep', d.grouping_mode, sha1=sha, frozen='delta',
                                                               frozen_record=rec_p, removed_dirs=[F] + list(nights))))
        rc, tail, hits = d.call(u, GS.builder_runner(), [d.script('build_source_catalogs_v3.py'), sel, cat, DB.IMAGES], env,
                                os.path.join(out, f'catalogs_delta_{K}.log'), mode='w', cwd=B, keep=('GROUPING-BUILDER',))
        u.meta['grouping_builder'] = hits[-2:]
        if rc != 0 or not any(h.startswith('GROUPING-BUILDER done') for h in hits):
            u.refuse(f'{K}: the delta build failed (exit {rc}): {(hits or tail or [""])[-1]}')
        ok, detail, counts = DB.content_test(cat, m['appended'])
        u.check(f'delta.content.{K}', ok, value=counts.get('sources'), detail=detail, path=cat)
        if not ok:
            u.refuse(f'{K}: the delta content test failed: {detail}')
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
           f'{len(st["nights_before"])} night(s) appended before + this night (tables under {out})')
    yield f'delta builds: {", ".join(sorted(st["frozen_records"]))} (cumulative since the all-nights build) under {out}'


def run(args, run, epochs):
    """The per-hour deep item (module text). Returns an exit code or None (the units decide)."""
    cfg = _cfg()
    rec = _rec()
    from exopipe.phase3.core import cells
    if not epochs or len(epochs) != 1:
        raise rec.Refusal(f'catalog --tier deep --incremental takes ONE item <LST>_<YYYY-MM-DD> per invocation (got '
                          f'{len(epochs or [])}; the per-hour chain passes one): --out is the night\'s own directory')
    lst, night = cells.parse_epoch(epochs[0])
    named = [flag for dest, flag in OWN_ARGS if getattr(args, dest, None) not in (None, '', [], False)]
    if named:
        raise rec.Refusal(f'catalog --tier deep --incremental runs its own stages and grouping: do not give {", ".join(named)}')
    label = getattr(args, 'run_label', None) or cfg.catalog.DEEP_RUN_LABEL
    args.run_label = label
    F = frozen_dir(args, cfg)
    out = os.path.abspath(run.out_root)
    inside = _real(out) == _real(F) or _real(out).startswith(_real(F) + os.sep)
    if inside and not _real(out).startswith(os.path.join(_real(F), '_nights') + os.sep):
        raise rec.Refusal(f'--out {out}: the night directory is never the all-nights pass {F} itself nor a directory of it '
                          f'other than its _nights/')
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
        rec.atomic_write_json(p, st)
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
        if any(_status(run, f'{label}.{x}')[0] not in ('done', 'no-input', 'skipped-valid') for x in NIGHT_STAGES):
            return None
    # 4. THE GROUPING and 5. THE DELTA BUILDS, one item at a time
    with contextlib.ExitStack() as held:
        try:
            held.enter_context(nights_lock(F, cfg.catalog_incremental.DEEP_NIGHT_LOCK_WAIT_S, f'{lst}_{night}'))
        except Exception as e:              # GS.StageRefusal: the holder named
            with run.unit(f'{label}.{STAGE_GROUP}.I', tier='deep', stage=STAGE_GROUP) as u:
                u.refuse(str(e))
            return None
        grouped = st['grouped']
        try:                                     # read again under the lock: another hour's item may have appended a night
            st = frozen_state(lst, night, label, F, out, cfg)
            ins = None if st['grouped'] else night_inputs(st, out, label)
        except (rec.Refusal, rec.NoInput) as e:
            with run.unit(f'{label}.{STAGE_GROUP}.I', tier='deep', stage=STAGE_GROUP) as u:
                u.refuse(f'the frozen state read again under the items\' lock: {e}')
            return None
        if st['grouped'] != grouped:
            with run.unit(f'{label}.{STAGE_GROUP}.I', tier='deep', stage=STAGE_GROUP) as u:
                u.refuse(f'D-I9 the registry took the night {night} of {lst} from this directory while the item ran')
            return None
        if not st['grouped']:
            tables = _group(run, st, out, label, ins)
            if tables is None:
                return None
            register_night(F, lst, night, out)
        else:
            tables = {}
            for S in ('I', 'V'):
                r = rec.load_record(out, 'catalog', f'{label}.{STAGE_GROUP}.{S}') or {}
                tables[S] = ((r.get('meta') or {}).get('grouping_table'), (r.get('meta') or {}).get('grouping_table_sha1'))
                if r.get('status') != 'done' or not tables[S][0] or not os.path.isfile(tables[S][0]):
                    with run.unit(f'{label}.{STAGE_GROUP}.{S}', tier='deep', stage=STAGE_GROUP) as u:
                        u.refuse(f'--resume: the registry holds the night from {out} but its group record {S} is not done')
                    return None
        nights = [d_ for _L, _n, d_ in nights_registered(F)]       # every night appended so far, this one included
        d.chain.reload()                         # the night pass's records as written (size_rule, env read them)
        keys = {}
        for K in cfg.catalog.DEEP_ASSOC_KEYS:
            x, cat, counts = _delta(run, d, st, out, label, K, *tables[K[0]], nights)
            if x.status == 'no-input':
                continue
            if x.status != 'done':
                return None
            keys[K] = dict(catalog=cat, delta_record=os.path.join(cat, 'builder_delta.json'),
                           delta_record_sha1=_sha1(os.path.join(cat, 'builder_delta.json')), counts=counts)
        with run.unit(f'{label}.{STAGE_RECORD}', tier='deep', lst=lst, night=night, stage=STAGE_RECORD) as u:
            p = os.path.join(out, DELTA)
            rec.atomic_write_json(p, dict(version=DELTA_VERSION, lst=lst, night=night, label=label, frozen_from=F,
                                          nights=nights, grouping={S: dict(path=t, sha1=s_) for S, (t, s_) in tables.items()},
                                          keys=keys, view=view))
            u.add_output(p, 'deep_delta_record', test=False)
    return None


if __name__ == '__main__':          # not a script: the catalog step runs it (exopipe3 catalog --tier deep --incremental)
    sys.exit('run: exopipe3 catalog --tier deep --incremental --run <label> --epochs <LST>_<YYYY-MM-DD>')
