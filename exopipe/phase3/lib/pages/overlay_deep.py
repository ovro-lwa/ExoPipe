"""`exopipe3 pages --tier deep --run <label> --deep-parent-dir pass --epochs <LST>_<YYYY-MM-DD>`: the pages of the nights that
the per-hour chain added to the all-nights deep pass (runner.CHAINS['epoch']), as an OVERLAY beside the frozen state.

The all-nights pass's run directory F (the work directory of the versioned run) is never rewritten: its tables, verdicts and
pages stay as the pass left them. What the added nights change is written to O = F/_per_hour/pages/Run_<label>, in the layout of
a run directory, and `serve` places it into the version it publishes (place, below). O is made from
  - the newest night whose delta catalogs stand and are measured (incremental_deep.standing; the deltas are cumulative, so
    it holds every night registered up to it);
  - F's tables and pages, compared by content (sha1): an overlay made on other tables is not served.
`--epochs newest` makes it for whatever stands now, without naming an item (after an exclusion, or a rebuild of F's pages).

RULINGS. R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS: a new night may change an earlier source's identity (the source seen
again becomes a repeat, and its page shows each detection with its night) and never an earlier verdict: the catalogs are the
delta builds' (delta_build.view_catalog: every row of an untouched source is the all-nights row).
Exclusion is absolute: an added night excluded since in data_decisions.csv leaves at the next run of this step. The nights are
then grouped and built again without its rows (replay: the same incremental grouping and delta builds, from the state before the
first night that changes; the catalog item of the next night starts from such a state too, regrouped), and its detections are
listed in O's conform_judged_again.csv under the rule `excluded`, the cause that the served-removals gate reads. Excluded
rows of the all-nights pass itself REFUSE (a new all-nights pass is owed, D-I8).

Units, in order (the first that does not end done stops the step):
  <label>:added-nights   what stands, and the gates: F converted and its pages built and merged; the item registered (else
          no-input) and its deltas built and measured (else refused, naming the command); no key refused (D-I7); exclusions.
          The digest of everything the overlay depends on: the same digest as the finished overlay's ends skipped-valid.
  <label>:replay         only when an added night is excluded (with the units <label>.night.group.<S>, .night.delta.<K>)
  <label>:overlay-tables the catalogs of the four page sets (view_catalog and its content test), their union, identities,
          cross-Stokes link, localizations (of the touched names and their link partners; the others carried), the merged
          detection, selection, image and frame tables, the transient list
  <label>:tess, :input:<K>   as in the all-nights pages (tier_deep)
  <label>:overlay-select the pages that differ from F's (page_signatures), and for them the links to the searched frames: the
          published attempts by the shared resolver (lib/forced/tier_deep.frame_dirs)
  <label>:build:<K>      tier_deep's build on those pages only; a page rendered by an earlier overlay and unchanged is kept
  <label>:overlay-index  the page index and queue of the whole set (build_i14 itself, one shard of very many)
  <label>:merge          tier_deep's review_dir merge
  <label>:overlay        O/overlay.json (RECORD), written last and removed first: an overlay without it is not served

LOCK. The step holds the run's writer lock EXCLUSIVE (versions.writer_lock) from the first gate to the record: one overlay
writer at a time, no writer step under it, no snapshot of a half-written overlay. Before it takes the lock it waits for another
hour's grouping commit to end (incremental_deep.no_commit); under the lock it waits for nothing (incremental_deep LOCKS), and a
commit file found there is a dead item's, for a live one holds the writer lock shared.
"""
import collections
import contextlib
import copy
import csv
import glob
import hashlib
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor

from exopipe.phase3.lib.pages import common, mirror, pages_input as PI, panels, tier_deep as TD

ROOT = os.path.join('_per_hour', 'pages')      # in the all-nights pass's directory: this step's --out
RECORD = 'overlay.json'                        # in O: the overlay is complete and what it stands on
HELD = 'removed_before.json'                   # in O and in a version: the detections an earlier verdict keeps out of a source seen again
RENDERED = 'rendered.json'                     # in O: {page id: signature} of the pages rendered there
VERSION = 1
NEWEST = 'newest'                              # --epochs newest
WORK_ONLY = ('_nights',)                       # of the work directory: the added nights' own directories, in no version
STANDING = 'added_nights.json'                 # beside O: the nights the last run of the step found, and their digest
SIDE, CACHE = '_side', '_cache'                # beside O: this run's intermediates (removed at its end); kept tables
WRITEBACK = ('identity_tiers', 'identity_n')   # columns the identity stage adds to a tier table (GS.identity_writeback)
# the tables with one row per frame, by their key (the image table's: delta_build.IMAGE_KEY)
FRAME_TABLES = ('frame_times.csv', 'frame_beam_bmaj.csv', 'frame_beam_ratio.csv')
FRAME_KEY = ('stokes', 'lst', 'band', 'date')
LOC_TAG = 'deep'
LEDGER = 'v_deep_ledger.csv'                   # read by the page builder for its counts per frame: O holds the rows it counts, only
LEDGER_COLS = ('stokes', 'lst', 'scope', 'date', 'final')      # while it renders
NOISE, NOISE_CELLS = 'page_noise_cache.json', 'page_noise_cache_cells.json'
FRAME_LINKS = ('vresid', 'iresid', 'v110_products')
RENDER_ONLY = FRAME_LINKS + ('parent_catalogs', LEDGER, NOISE, NOISE_CELLS)      # in O while it renders, never in the overlay
JUDGED = 'conform_judged_again.csv'            # conform_check.JUDGE_AGAIN_REPORT
SECTIONS = ('pages', 'pages_deep', 'catalog', 'catalog_identity', 'catalog_localize', 'photometry_frames', 'forced_catflux')
NARROWING = (('stages', '--stages'), ('sets', '--sets'), ('cells', '--cells'), ('only_pages', '--only-pages'),
             ('from_run', '--from-run'), ('full', '--full'), ('stokes', '--stokes'), ('from_stage', '--from'),
             ('until_stage', '--until'), ('fresh', '--fresh'))
INDEX_SHARDS = 10 ** 9                         # one shard of so many renders the first frame's pages only (dropped again)


def _ID():
    from exopipe.phase3.lib.catalog import incremental_deep
    return incremental_deep


def _FD():
    from exopipe.phase3.lib.forced import tier_deep
    return tier_deep


def _DB():
    from exopipe.phase3.lib.catalog import delta_build
    return delta_build


def _record():
    from exopipe.phase3.core import record
    return record


def _sha1(p):
    return _ID()._sha1(p)


def overlay_root(F):
    return os.path.join(F, ROOT)


def overlay_dir(F, label):
    return os.path.join(overlay_root(F), common.CFG().pages.RUN_DIR['deep'].format(label=label))


def sets():
    """The page sets of an added night: the four primary (Stokes, tier) catalogs (the fork sets left the served versions)."""
    return list(common.CFG().catalog_identity.UNION_TIERS)


def rerun(label, item=NEWEST):
    return f'`exopipe3 pages --tier deep --run {label} --deep-parent-dir pass --epochs {item}`'


def _args(args):
    a = copy.copy(args)
    lab = getattr(args, 'run_label', None) or ''
    a.run_label = lab[4:] if lab.startswith('Run_') else lab
    if not a.run_label:
        raise common.Refusal('P1: --run <label> is required for the deep tier (no default label; ledger 966, E-6)')
    return a


def item_of(args):
    """(LST, night) of --epochs, or None for `newest`; ONE item per invocation."""
    if (args.epochs or '').strip() == NEWEST:
        return None
    from exopipe.phase3.core import cells
    items = cells.expand_epochs(args.epochs)
    if len(items) != 1:
        raise common.Refusal(f'pages --tier deep --epochs takes ONE item <LST>_<YYYY-MM-DD>, or `{NEWEST}` (got {len(items)}): '
                             f'the overlay holds every added night at once')
    return cells.parse_epoch(items[0])


def default_out(args):
    """<the all-nights pass's directory>/_per_hour/pages (steps/pages.default_out, --tier deep with --epochs)."""
    try:
        return overlay_root(_ID().frozen_dir(_args(args)))
    except _record().Refusal as e:         # cli reports a ValueError of the default --out
        raise ValueError(f'the pages of an added night: {e}') from None


def run(args, run_):
    ID = _ID()
    from exopipe.phase3.lib.serve import versions
    from exopipe.phase3.lib.serve.deep import CONVERT_FIRST
    a = _args(args)
    label, item = a.run_label, item_of(args)
    named = [flag for dest, flag in NARROWING if getattr(args, dest, None) not in (None, '', [], False)]
    if named:
        raise common.Refusal(f'pages --tier deep --epochs builds what the added nights changed, whole: do not give '
                             f'{", ".join(named)}')
    F = ID.frozen_dir(a)
    U = os.path.join(common.CFG().paths.TRANSIENTS_ROOT, common.CFG().pages.RUN_DIR['deep'].format(label=label))
    if not versions.is_pointer(U) or ID._real(versions.work_path(U)) != ID._real(F):
        raise common.Refusal(f'{U} is not a versioned run with the work directory {F}: nights are added to the all-nights pass '
                             f'in its work directory only - ' + CONVERT_FIRST.format(label=label) + f'. {ID.FIRST_RUN}')
    if ID._real(run_.out_root) != ID._real(overlay_root(F)):
        raise common.Refusal(f'--out {run_.out_root}: the pages of the added nights are written to {overlay_root(F)}')
    if args.dry_run:
        return dry_run(args, label, item, F)
    ID.no_commit(F, label, common.CFG().catalog_incremental.DEEP_NIGHT_LOCK_WAIT_S)
    O = overlay_dir(F, label)
    with versions.writer_lock(U, f'the pages of the nights added to {U}'):
        ID.standing(F, label)              # before the all-nights pass has finished: refused in words, nothing written
        with common.Lease(run_.out_root, O, common.CFG().pages.LEASE_WAIT_S, children=True):
            build(args, a, run_, label, item, F, O)
    return None


def dry_run(args, label, item, F):
    rec = _record()
    try:
        st = state(label, item, F, args)
    except rec.Refusal as e:
        print(f'exopipe3 pages --tier deep --epochs: DRY RUN\n  WOULD REFUSE: {e}')
        return rec.EXIT_REFUSED
    except rec.NoInput as e:
        print(f'exopipe3 pages --tier deep --epochs: DRY RUN\n  no input: {e}')
        return rec.EXIT_NO_INPUT
    done = finished(overlay_dir(F, label))
    print(f'exopipe3 pages --tier deep --epochs: DRY RUN (nothing written)\n  {describe_state(st)}\n  overlay '
          f'{overlay_dir(F, label)}: ' + ('current (would be skipped)' if done and done['digest'] == st['digest'] else
                                          'would be made again' if done else 'would be made'))
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# the state it stands on
# ---------------------------------------------------------------------------------------------------------------------

def frozen_files(F):
    """{relative path: sha1} of the all-nights tables that the overlay is made from and compared with."""
    pats = ['master_catalog.csv', 'selected_*.csv', _DB().IMAGES, 'tess_coverage.csv', JUDGED, 'source_catalogs/*.csv',
            'stokes_link/*.csv', 'judgements/queue_p3s3_*.txt'] + list(FRAME_TABLES)
    pats += [f'source_catalogs_{K}/{x}' for K in sets() for x in ('*.csv', '*.json')]
    ps = sorted({p for x in pats for p in glob.glob(os.path.join(glob.escape(F), x)) if os.path.isfile(p)})
    return {os.path.relpath(p, F): _sha1(p) for p in ps}


def night_cells(paths):
    return sorted({(r.get('lst') or '', r.get('band') or r.get('scope') or '', (r.get('date') or '')[:10])
                   for p in dict.fromkeys(paths) for r in _ID()._rows(p)})


def state(label, item, F, args):
    """The gates of the unit <label>:added-nights (module text) and what the overlay stands on. Read only."""
    ID, rec = _ID(), _record()
    from exopipe.phase3.lib.catalog import deep_records
    from exopipe.phase3.lib.serve import views
    got = ID.standing(F, label, ready=_FD().night_owes(label))
    if item:
        ID.standing_item(got, *item)
    if not got['newest']:
        why = f' ({got["owed"][-1][3]})' if got['owed'] else ''
        raise rec.NoInput(f'no added night has finished catalogs: {len(got["nights"])} registered{why}')
    doc = got['doc']
    if doc.get('keys_refused'):
        raise rec.Refusal(f'{got["path"]}: {len(doc["keys_refused"])} catalog key(s) refused ({"; ".join(sorted(doc["keys_refused"].values()))[:400]}): '
                          f'the added nights are shown whole or not at all')
    ok, detail = views.deep_merge_current(F)
    missing = [K for K in sets() if K in doc['keys'] and not
               os.path.isfile(os.path.join(F, 'source_catalogs', f'pages_input_{K}.csv'))]
    if not ok or missing:
        raise rec.Refusal(f'the all-nights pages of {F} are not built and merged ({detail if not ok else "no pages input of " + ", ".join(missing)}): '
                          f'they come first - `exopipe3 pages --tier deep --run {label} --deep-parent-dir pass`')
    bad = sorted(ID.excluded_rows([ID.selection_catalog(F, label), os.path.join(F, _DB().IMAGES)]))
    if bad:
        raise rec.Refusal(f'D-I8 {len(bad)} cell-night(s) of the all-nights pass are excluded now (data_decisions.csv), e.g. '
                          f'{bad[:3]}: a new all-nights pass is owed (exclusion is absolute)')
    i = got['nights'].index(got['newest'])
    nights = [dict(lst=L, night=n, dir=d) for L, n, d in got['nights'][:i + 1]]
    for x in nights:
        files = ID.night_tables(x['dir'], label)
        x.update(cells=[list(k) for k in night_cells(files)], excluded=[list(k) for k in sorted(ID.excluded_rows(files))])
    par, how, why = deep_records.resolve_parent_arg(getattr(args, 'deep_parent_dir', None) or common.CFG().pages_deep.PARENT_DIR,
                                                    F, label)
    if why or not par:
        raise rec.Refusal(why or 'P3_PARENT_DIR unknown: pass --deep-parent-dir pass')
    surv = {K: {os.path.basename(p): _sha1(p) for p in sorted(glob.glob(os.path.join(k['catalog'], '*.csv')))}
            for K, k in sorted(doc['keys'].items())}
    st = dict(version=VERSION, label=label, tie=got['tie'], nights=nights, delta=dict(path=got['path'], sha1=got['sha1']),
              tables=surv, frozen=frozen_files(F), parent=par, config=common.CFG().hash(SECTIONS), code=common.page_code(common.legacy_roots(
                  getattr(args, 'legacy_root', None))))
    st['digest'] = hashlib.sha1(json.dumps(st, sort_keys=True).encode()).hexdigest()
    st.update(doc=doc, owed=got['owed'], parent_how=how)
    return st


def describe_state(st):
    ex = sum(len(x['excluded']) for x in st['nights'])
    return (f'{len(st["nights"])} added night(s), the newest {st["nights"][-1]["lst"]}_{st["nights"][-1]["night"]}'
            + (f'; {ex} of their cell-nights excluded since: grouped and built again without them' if ex else '')
            + (f'; {len(st["owed"])} later night(s) not finished ({", ".join(f"{x[0]}_{x[1]}" for x in st["owed"][:4])})'
               if st['owed'] else ''))


def finished(O):
    """O's record when the overlay is complete: every table is the recorded one (sha1) and every page folder and figure is
    there; else None."""
    try:
        with open(os.path.join(O, RECORD)) as f:
            r = json.load(f)
        if r.get('version') != VERSION:
            return None
        for rel, sha in r['files'].items():
            if _sha1(os.path.join(O, rel)) != sha:
                return None
        for pid, names in r['pages'].items():
            if set(names) - set(os.listdir(os.path.join(O, 'candidates', 'I', pid))):
                return None
        if any(not os.path.isfile(os.path.join(O, 'localization_figs', x)) for x in r['figures']):
            return None
    except (OSError, ValueError, KeyError, AttributeError):
        return None
    return r


# ---------------------------------------------------------------------------------------------------------------------
# the build
# ---------------------------------------------------------------------------------------------------------------------

def _stopped(run_):
    return any(u.status in ('refused', 'error') for u in run_.units)


def build(args, a, run_, label, item, F, O):
    name = f'{label}:added-nights'
    with run_.unit(name, tier='deep', stage='added-nights', epochs=args.epochs) as u:
        st = state(label, item, F, args)
        u.note(describe_state(st))
        for x in st['nights']:
            u.add_input(os.path.join(x['dir'], _ID().DELTA))
        u.meta.update(digest=st['digest'], nights=[f'{x["lst"]}_{x["night"]}' for x in st['nights']])
        p = os.path.join(os.path.dirname(O), STANDING)
        _dump(p, dict(digest=st['digest'], nights=st['nights'], owed=[list(x) for x in st['owed']]))
        u.add_output(p, 'deep_nights_standing', test=False)
    if u.status != 'done':
        if u.status == 'no-input':                   # the run's summary counts it; the reason is said here
            print(f'pages: {name}: no input: {u.reason}', flush=True)
        return
    have = finished(O)
    if have and have['digest'] == st['digest']:
        common.mark_skipped(run_, f'{label}:overlay', f'{O}: made from the same nights, tables and page code (digest '
                                                      f'{st["digest"][:12]}), complete')
        return
    side = os.path.join(os.path.dirname(O), SIDE)
    if os.path.lexists(side):
        shutil.rmtree(side)
    os.makedirs(side)
    os.makedirs(O, exist_ok=True)
    if os.path.lexists(os.path.join(O, RECORD)):
        os.remove(os.path.join(O, RECORD))           # first: from here to its last step the overlay is not complete
    c = context(args, run_, st, O)
    c.page_roots = (O, F)                             # an unchanged page stays in the all-nights pages
    done = {}
    cur = current(run_, st, F, side, c)
    if _stopped(run_):
        return
    if cur is None:
        raise common.Refusal('the added nights could not be grouped and built again without their excluded rows: a unit of the '
                             'replay ended without a product')
    steps = [lambda: stage_tables(c, run_, st, cur, F, O, side), lambda: TD.stage_tess(c, run_, done)]
    steps += [lambda K=K: TD.stage_input(c, run_, done, K) for K in c.sets]
    steps += [lambda: stage_select(c, run_, st, cur, F, O)]
    steps += [lambda K=K: TD.stage_build(c, run_, done, K) for K in c.sets]
    steps += [lambda: stage_index(c, run_, done), lambda: TD.stage_merge(c, run_, done),
              lambda: stage_record(c, run_, st, cur, F, O, side)]
    for step in steps:
        step()
        if _stopped(run_):
            return
    if not finished(O):
        raise common.Refusal(f'{O}: every unit ended and the overlay is not complete ({RECORD}) - nothing of it is served')


def context(args, run_, st, O):
    """tier_deep.context for the overlay: its run directory is O (never the run's pointer), its parents the all-nights
    pass's, its sets the four of sets(), nothing kept by --resume (each run writes every table)."""
    b = copy.copy(args)
    b.run_label, b.epochs, b.deep_parent_dir = st['label'], None, st['parent']
    c = TD.context(b, run_)
    if os.path.realpath(c.U) != os.path.realpath(O):
        raise common.Refusal(f'the pages context names {c.U}, the overlay is {O}')
    c.U, c.sets, c.parent, c.parent_how, c.parent_why = O, sets(), st['parent'], st['parent_how'], None
    c.full, c.cells, c.only = False, None, set()
    run_.resume = False
    return c


def kit(run_, label, U, log, parent, size_rule=None):
    """The deep chain's environment and child call (deep_chain.DeepRun.env / .call / .script) for a directory that is no
    pass of its own: the localization, the transient list and, in a replay, the delta builds."""
    from exopipe.phase3.lib.catalog import deep_chain as DC
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    d = DC.DeepRun.__new__(DC.DeepRun)
    d.cfg, d.run, d.label, d.low, d.U, d.log, d.dry = common.CFG(), run_, label, label.lower(), U, log, False
    d.night = d.view_root = d.frozen_from = None
    d.grouping_mode = GS.mode(d.cfg)
    d.design_b = d.grouping_mode.design_b
    d.env = lambda extra=None, **k: DC.DeepRun.env(d, extra, parent_dir=parent, **k)
    if size_rule is not None:
        d.size_rule = lambda: size_rule
    return d


Current = collections.namedtuple('Current', 'tables keys nights dropped')
# tables {S: (grouping table, sha1)}, keys {K: delta catalog directory}, nights [directory with each added night's tables],
# dropped [rows of excluded cell-nights: {cand_id, stokes, lst, band, date}]


def current(run_, st, F, side, c):
    """What the overlay is made of: the newest deltas as they stand when they were made without exactly the rows excluded now, or
    the replay of the added nights. None when a unit did not end done."""
    doc, nights, R = st['doc'], st['nights'], os.path.join(side, 'replay')
    now = {x['dir']: x['excluded'] for x in nights if x['excluded']}
    if now != (doc.get('left_out') or {}):
        return replay(run_, st, F, R, c)
    dirs, rows = [x['dir'] for x in nights], []
    if now:                                # the night directories still hold the rows: their stand-ins
        got = regrouped(run_, st['label'], F, nights, None, R, None, f'{st["label"]}:replay', None)
        if got is None:
            return None
        dirs, rows = [d for d, cat in got.src if _ID()._has_rows(cat)], _left_out(got)
    return Current({S: (g['path'], g['sha1']) for S, g in doc['grouping'].items()},
                   {K: k['catalog'] for K, k in doc['keys'].items()}, dirs, rows)


def _filtered(src, dst, gone):
    """``src`` (a CSV with lst, band or scope, date) at ``dst`` without the rows of the cell-nights ``gone``; returns the rows
    left out. The other lines keep their bytes."""
    with open(src, newline='') as f:
        text = f.read()
    term = '\r\n' if '\r\n' in text else '\n'
    lines = [x for x in text.split(term) if x]
    recs = list(csv.reader(lines))
    if len(recs) != len(lines):
        raise common.Refusal(f'{src}: a field spans lines - its excluded rows cannot be left out')
    head = recs[0]
    b = head.index('band') if 'band' in head else head.index('scope')
    il, it = head.index('lst'), head.index('date')
    keep, out = [lines[0]], []
    for ln, r in zip(lines[1:], recs[1:]):
        if (r[il], r[b], r[it][:10]) in gone:
            out.append(dict(zip(head, r)))
        else:
            keep.append(ln)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, 'w', newline='') as f:
        f.write(term.join(keep) + term)
    return out


def _filterable(path):
    if not path.endswith('.csv') or not os.path.isfile(path):
        return False
    with open(path, newline='') as f:
        head = next(csv.reader(f), [])
    return {'lst', 'date'} <= set(head) and bool({'band', 'scope'} & set(head))


def without_excluded(x, dst, label):
    """A night directory's stand-in without its excluded rows: every entry linked, every table with (lst, band, date) rows a
    filtered copy. Returns (its catalog for the grouping, the rows left out by cand_id)."""
    gone, dropped = {tuple(k) for k in x['excluded']}, {}
    os.makedirs(dst)
    for n in sorted(os.listdir(x['dir'])):
        p = os.path.join(x['dir'], n)
        if n in ('_side',) or n.startswith('source_catalogs'):
            continue
        if not _filterable(p):
            os.symlink(p, os.path.join(dst, n))
            continue
        for r in _filtered(p, os.path.join(dst, n), gone):
            if r.get('cand_id'):
                dropped.setdefault(r['cand_id'], r)
    cat = os.path.join(dst, '_side', 'stage_catalog.csv')
    for r in _filtered(_ID().stage_catalog(x['dir'], label), cat, gone):
        dropped.setdefault(r['cand_id'], r)
    return cat, dropped


def _same_numbers(start, newest, dropped):
    """The state file ``start`` of a replay told the IDs of the newest night's grouping (grouping.GroupingState.again), but for the
    detections ``dropped``: an identity that is what it was keeps its ID, so that it is also judged as it was (builder_grouping
    held()), and no ID of the served tables comes to name another source."""
    if not os.path.isfile(newest):
        return
    with open(newest) as f:
        n = json.load(f)
    with open(start) as f:
        s = json.load(f)
    s.update(again={c: v[:2] for c, v in n['assign'].items() if c not in dropped}, next_seq=n['next_seq'])
    _dump(start, s)


# The added nights without their excluded rows. src [(directory, catalog)] of every night, a night with excluded rows by its stand-in;
# ins: the all-nights pass and those of src that hold rows, [(directory, catalog, beams)]; tables {S: (grouping table, sha1)} and state
# (directory) of the grouping after the last night, both None when none was grouped again; dropped {cand_id: row} of the rows left out
Regrouped = collections.namedtuple('Regrouped', 'src ins tables state dropped')


def regrouped(run_, label, F, nights, first, R, newest, name, stage):
    """The added ``nights`` [{lst, night, dir, excluded}] without their excluded rows, under ``R``, those from the index ``first`` on
    grouped again (incremental_deep.regroup_from; None: none of them): Regrouped, or None when a unit did not end done. The
    grouping starts from the state before that night (its predecessor's own copy of the state, else the state the all-nights
    pass saved beside its tables), takes the nights one by one in the registry's order, as the per-hour items did, and keeps the
    IDs of the present state, in the directory ``newest``. Units ``name`` and <label>.<stage>.<S>. An earlier night's selection
    (its multiples' verdicts) stands as it was made: no earlier verdict is changed before the next all-nights pass."""
    ID = _ID()
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    dropped, src = {}, []
    with run_.unit(name, tier='deep', stage='replay') as u:
        os.makedirs(R)
        for x in nights:
            if not x['excluded']:
                src.append((x['dir'], ID.stage_catalog(x['dir'], label)))
                continue
            d = os.path.join(R, 'nights', f'{x["lst"]}_{x["night"]}')
            cat, gone = without_excluded(x, d, label)
            dropped.update(gone)
            src.append((d, cat))
        state_ = os.path.join(R, 'state') if first is not None else None
        if state_:
            os.makedirs(state_)
        for S in ('I', 'V') if state_ else ():
            for fn in (GS.state_path, GS.history_path):
                n = os.path.basename(fn('', 'deep', S))
                p = (os.path.join(nights[first - 1]['dir'], ID.STATE_COPY, n) if first else
                     os.path.join(os.path.dirname(ID.frozen_tables(F, label)[S]['path']), 'state_next', n))
                if os.path.isfile(p):
                    shutil.copyfile(p, os.path.join(state_, n))
                elif fn is GS.state_path:
                    u.refuse(f'the grouping state before {nights[first]["lst"]}_{nights[first]["night"]} is gone ({p}): the nights '
                             f'cannot be grouped again without the excluded rows - a new all-nights pass is owed')
            _same_numbers(GS.state_path(state_, 'deep', S), GS.state_path(newest, 'deep', S), dropped)
        u.meta.update(excluded=[k for x in nights for k in x['excluded']], detections_left_out=len(dropped), from_night=first)
        u.note(f'{len(dropped)} detection(s) of {sum(len(x["excluded"]) for x in nights)} excluded cell-night(s) left out; '
               + (f'the nights from {nights[first]["lst"]}_{nights[first]["night"]} on grouped again' if state_ else
                  'nothing is grouped again'))
        _dump(os.path.join(R, 'left_out.json'), sorted(dropped))
        u.add_output(os.path.join(R, 'left_out.json'), 'deep_nights_left_out', test=False)
    if u.status != 'done':
        return None
    ins = [(F, ID.selection_catalog(F, label), os.path.join(F, 'frame_beam_bmaj.csv'))]
    if not state_:
        return Regrouped(src, ins + [(d, cat, os.path.join(d, 'frame_beam_bmaj.csv')) for d, cat in src if ID._has_rows(cat)],
                         None, None, dropped)
    if first:
        tables = ID.group_tables(nights[first - 1]['dir'], label)
    else:
        tables = {S: (g['path'], g['sha1']) for S, g in ID.frozen_tables(F, label).items()}
    for j, (d, cat) in enumerate(src):
        if not ID._has_rows(cat):
            continue                                    # nothing of the night is left: the state stays the one before it
        ins.append((d, cat, os.path.join(d, 'frame_beam_bmaj.csv')))
        if j < first:
            continue
        tables = ID._group(run_, dict(lst=nights[j]['lst'], night=nights[j]['night']), os.path.join(R, 'group', str(j)), label,
                           ins, state_, stage)
        if tables is None:
            return None
    return Regrouped(src, ins, tables, state_, dropped)


def _left_out(got):
    return [dict(cand_id=k, stokes=r.get('stokes') or k[:1], lst=r['lst'], band=r.get('band') or r.get('scope'), date=r['date'])
            for k, r in sorted(got.dropped.items())]


def replay(run_, st, F, R, c):
    """The added nights grouped and built again as data_decisions.csv has them now (regrouped); then the delta builds of all of
    them, with the removals of the earlier nights held (ruling (1)), and their forced flux."""
    ID, DB, FD = _ID(), _DB(), _FD()
    label, nights = st['label'], st['nights']
    got = regrouped(run_, label, F, nights, ID.regroup_from(nights[:-1], label), R,
                    os.path.join(nights[-1]['dir'], ID.STATE_COPY), f'{label}:replay', ID.STAGE_GROUP)
    if got is None:
        return None
    tables, rows = got.tables, _left_out(got)
    dirs = [d for d, cat in got.src if ID._has_rows(cat)]
    if not dirs:
        return Current(tables, {}, [], rows)
    merge_meta = (ID._load(nights[-1]['dir'], f'{label}.merge').get('meta') or {})
    out = os.path.join(R, 'build')
    os.makedirs(out)
    d = kit(run_, label, out, os.path.join(out, 'replay.log'), st['parent'], size_rule=merge_meta.get('size_rule'))
    d.view_root = os.path.join(nights[-1]['dir'], ID.VIEW_DIR)      # it says when the newest night's Stokes V waits (_delta)
    frozen = (ID._load(F, f'{label}.merge').get('meta') or {}).get('size_rule')
    s = dict(lst=nights[-1]['lst'], night=nights[-1]['night'], frozen_from=F, size_rule=frozen, masters_changed={},
             frozen_records={K: os.path.join(F, f'source_catalogs_{K}', DB.FROZEN_RECORD) for K in st['doc']['inputs']['frozen_records']})
    before = [(x['lst'], x['night'], x['dir']) for x in nights]      # every night's removals are held, the newest's too
    keys = {}
    for K in common.CFG().catalog.DEEP_ASSOC_KEYS:
        x, cat, _counts = ID._delta(run_, d, s, out, label, K, *tables[K[0]], dirs, before)
        if x.status == 'no-input':
            continue
        if x.status != 'done':
            return None
        keys[K] = cat
    own = {(x['lst'], x['night']) for x in nights}
    if not any(FD._survivors(k) for k in keys.values()):
        return Current(tables, keys, dirs, rows)
    with run_.unit(f'{label}:replay-forced', tier='deep', stage='replay') as u:
        fd, notes = FD.frame_dirs(label, F, FD.wanted_cells(keys), {L for L, _n in own})
        for t in notes:
            u.note(t)
        FD.measure(u, os.path.join(R, 'forced_run'), keys, fd, own, os.path.join(R, 'forced.log'))
    return Current(tables, keys, dirs, rows) if u.status == 'done' else None


# ---------------------------------------------------------------------------------------------------------------------
# the tables
# ---------------------------------------------------------------------------------------------------------------------

def side_catalogs(F, K, delta, side):
    """The all-nights and the delta catalog directory of key K as view_catalog merges them: copies under ``side``, the all-
    nights tables without the columns that the identity stage added after the build (they are written again on the merged
    tables), and an empty table under the header of the other side's (the steps after the build add their columns to a table
    with rows only)."""
    DB = _DB()
    out = [os.path.join(side, w, f'source_catalogs_{K}') for w in ('all', 'delta')]
    src = [os.path.join(F, f'source_catalogs_{K}'), delta]
    for s, d in zip(src, out):
        os.makedirs(d)
        for n in sorted(os.listdir(s)):
            if os.path.isfile(os.path.join(s, n)) and not n.endswith(('.csv', '.log')):
                shutil.copyfile(os.path.join(s, n), os.path.join(d, n))
    for n in sorted({os.path.basename(p) for s in src for p in glob.glob(os.path.join(glob.escape(s), '*.csv'))}):
        t = [list(DB._read(os.path.join(s, n))) if os.path.isfile(os.path.join(s, n)) else None for s in src]
        if t[0]:
            cut = [i for i, h in enumerate(t[0][0]) if h in WRITEBACK]
            t[0][0] = [h for i, h in enumerate(t[0][0]) if i not in cut]
            t[0][1] = [[v for i, v in enumerate(r) if i not in cut] for r in t[0][1]]
        if t[0] and t[1]:
            if not t[0][1]:
                t[0][0] = t[1][0]
            elif not t[1][1]:
                t[1][0] = t[0][0]
        for x, d in zip(t, out):
            if x:
                DB._put(os.path.join(d, n), DB._text(*x))
    return out


def merge_frames(base, nights, out):
    """A table with one row per frame: ``base`` followed by the rows of ``nights`` for the frames it does not hold, in the order of
    FRAME_KEY, so that the nights' order of arrival leaves no trace. A frame's times and beam are its file's, whoever read them:
    REFUSES a frame given twice with other values, and another header. Returns rows added."""
    DB = _DB()
    head, rows, term = DB._read(base)
    ix = [head.index(x) for x in FRAME_KEY]
    seen, new = collections.defaultdict(list), {}
    for r in rows:
        seen[tuple(r[i] for i in ix)].append(r)
    for p in nights:
        h, rr, _t = DB._read(p)
        if h != head:
            raise common.Refusal(f'{p}: its header differs from {base}\'s ({h} / {head}): tables of another code version are not merged')
        for r in rr:
            k = tuple(r[i] for i in ix)
            if k not in seen:
                seen[k].append(r)
                new[k] = r
            elif r not in seen[k]:
                raise common.Refusal(f'{p}: the frame {" ".join(k)} is there with other values than before ({r} / {seen[k][0]})')
    DB._put(out, DB._text(head, rows + [new[k] for k in sorted(new)], term))
    return len(new)


def link_partners(old, new, touched):
    """delta_build.loc_side's ``partners`` for the touched names: every name each was or is linked with, and every name whose
    partners changed (a linked identity is localized on both Stokes' detections; a new member makes a component
    ambiguous, whose members are then localized alone)."""
    moved = {n for n in set(old) | set(new) if sorted(old.get(n, ())) != sorted(new.get(n, ()))}
    return {n: sorted(set(old.get(n, ())) | set(new.get(n, ())) | moved) for n in touched}


def stage_tables(c, run_, st, cur, F, O, side):
    """O's tables (module text)."""
    ID, DB = _ID(), _DB()
    from exopipe.phase3.lib.catalog import deep_ported
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    from exopipe.phase3.lib.catalog import stokes_link as SL
    cfg, label = common.CFG(), st['label']
    with run_.unit(f'{label}:overlay-tables', tier='deep', stage='overlay-tables') as u:
        for n in sorted(os.listdir(O)):                      # the tables of an earlier overlay; its rendered pages stay
            p = os.path.join(O, n)
            if n in ('candidates', 'localization_figs', RENDERED):
                continue
            shutil.rmtree(p) if os.path.isdir(p) and not os.path.islink(p) else os.remove(p)
        os.makedirs(os.path.join(O, 'judgements'))
        # 1. the catalogs
        touched, held = set(), {}
        for K in sets():
            all_cat = os.path.join(F, f'source_catalogs_{K}')
            dst = os.path.join(O, f'source_catalogs_{K}')
            if K not in cur.keys:
                if os.path.isdir(all_cat):                   # a replay that leaves no night, or a key with no build at all
                    shutil.copytree(all_cat, dst)
                continue
            path = cur.tables[K[0]][0]
            g = DB.read_grouping(path)
            sa, sd = side_catalogs(F, K, cur.keys[K], side)
            tmp = os.path.join(side, 'view', f'source_catalogs_{K}')
            try:
                rec = DB.view_catalog(tmp, sa, sd, g, path)
            except DB.DeltaRefusal as e:
                u.refuse(f'the catalog view of {K}: {e}')
            ok, detail, counts = DB.view_test(tmp, sa, sd, g)
            u.check(f'overlay.view.{K}', ok, value=counts['survivors'], detail=detail, path=dst)
            if not ok:
                u.refuse(f'the catalog view of {K} fails its content test: {detail}')
            u.meta.setdefault('views', {})[K] = {k: rec[k] for k in ('touched_identities', 'sources_replaced', 'rows_delta')}
            with open(os.path.join(sd, DB.DELTA_RECORD)) as f:
                delta = json.load(f)
            for t in delta['touched']:
                touched.add(t['identity_name'])
                touched.update(x for _b, x in t['replaces'])
            held.update({c: [K] + list(v[:4]) for c, v in delta['held'].items()})
            shutil.move(tmp, dst)
        _dump(os.path.join(O, HELD), dict(version=VERSION, columns=['set', 'band', 'date', 'why', 'removed by'], held=held))
        u.meta['held'] = len(held)
        # 2. grouping, union, identities, the cross-Stokes link
        for S, (path, _sha) in sorted(cur.tables.items()):
            shutil.copytree(os.path.dirname(path), GS.group_dir(O, S), symlinks=True)
        files = {K: sorted(os.path.abspath(p) for p in glob.glob(os.path.join(O, f'source_catalogs_{K}', '*.csv'))) for K in sets()}
        deep_ported.union_tiers(O, files, cfg.catalog_identity.UNION_TIERS, cfg.catalog_identity.UNION_KINDS,
                                os.path.join(O, 'source_catalogs'))
        tier, union = deep_ported.identity_reads(O, cfg.catalog_identity.IDENTITY_SKIP_DIRS)
        try:
            u.meta['identity'] = GS.identity_writeback(tier, union, {S: os.path.join(GS.group_dir(O, S), GS.DETECTIONS)
                                                                    for S in cur.tables})
            _paths, u.meta['stokes_link'] = SL.run_link(SL.dets_of_tables(O, 'deep'), O, 'deep')
            links = SL.current_links(O)
        except (GS.StageRefusal, SL.LinkRefused) as e:
            u.refuse(f'identities and their cross-Stokes link: {e}')
        # 3. localizations
        d = kit(run_, label, O, os.path.join(O, 'overlay_tables.log'), st['parent'])
        env = {SL.LOC_ENV: links}
        cats = cfg.catalog_localize.CATS['deep']
        old = os.path.join(F, 'stokes_link', SL.LINKS)
        partners = link_partners(SL.partner_names(old) if os.path.exists(old) else {}, SL.partner_names(links), touched)
        _view_records(O, side)
        try:
            ls, names, n = DB.loc_side(O, LOC_TAG, cats, partners)
            if n:
                rc, tail, _h = d.call(u, 'build_localizations.py', [ls], d.env(extra=dict(
                    env, P3_LOC_CATS=cats, P3_LOC_OUT=os.path.join(ls, 'out'))), d.log, cwd=ls)
                if rc != 0 or not os.path.exists(os.path.join(ls, 'out', DB.LOC_TABLES[0])):
                    u.refuse(f'D-G21 localizations of {len(names)} name(s): exit {rc}: {tail[-1] if tail else ""}')
            u.meta['localizations'] = DB.loc_merge(O, LOC_TAG, names, os.path.join(F, 'source_catalogs'), os.path.join(ls, 'out'), cats)
        except DB.DeltaRefusal as e:
            u.refuse(f'the localizations: {e}')
        for t in DB.LOC_TABLES:
            os.replace(os.path.join(O, DB.LOC_DIR.format(tag=LOC_TAG), t), os.path.join(O, 'source_catalogs', t))
        os.rmdir(os.path.join(O, DB.LOC_DIR.format(tag=LOC_TAG)))
        shutil.rmtree(os.path.join(O, '_loc'))
        name_sources(O, F, cur)
        # 4. detections, selections, images, frames
        added = {}
        try:
            for p in sorted(glob.glob(os.path.join(F, 'selected_*.csv')) + [os.path.join(F, 'master_catalog.csv')]):
                n = os.path.basename(p)
                out, added[n] = os.path.join(O, n), 0
                mine = [q for q in (os.path.join(x, n) for x in cur.nights) if ID._has_rows(q)]
                if not mine:
                    shutil.copyfile(p, out)
                    continue
                if not ID._has_rows(p):                 # its header may hold the column its writer added alone: the nights'
                    with open(mine[0]) as f:
                        DB._put(out, f.readline())
                    p = out
                added[n] = len(DB.merge(p, mine, out, n)['appended'])
            n = DB.IMAGES
            added[n] = DB.merge_keyed(os.path.join(F, n), [q for q in (os.path.join(x, n) for x in cur.nights) if ID._has_rows(q)],
                                      os.path.join(O, n), DB.IMAGE_KEY, n)['appended']
        except DB.DeltaRefusal as e:
            u.refuse(f'the tables of the added nights: {e}')
        for n in FRAME_TABLES:
            if os.path.isfile(os.path.join(F, n)):
                added[n] = merge_frames(os.path.join(F, n), [q for q in (os.path.join(x, n) for x in cur.nights) if ID._has_rows(q)],
                                        os.path.join(O, n))
        u.meta['rows_added'] = added
        if os.path.isfile(os.path.join(F, 'tess_coverage.csv')):      # the tess stage writes it anew where it can run
            shutil.copyfile(os.path.join(F, 'tess_coverage.csv'), os.path.join(O, 'tess_coverage.csv'))
        if cur.dropped:
            judged_again(os.path.join(F, JUDGED), cur.dropped, os.path.join(O, JUDGED))
        # 5. the transient list
        name = cfg.catalog_localize.LIST_NAME.format(label=label, utc=_utc())
        rc, tail, _h = d.call(u, 'p3s2_transient_list.py', [O, os.path.join(O, name)], d.env(), d.log)
        if rc != 0:
            u.refuse(f'D-G21 transient list exit {rc}: {tail[-1] if tail else ""}')
        try:
            SL.add_link_columns(os.path.join(O, name), O, links)
        except SL.LinkRefused as e:
            u.refuse(f'D-G21 transient list: {e}')
        os.symlink(name, os.path.join(O, cfg.catalog_localize.LIST_NAME.format(label=label, utc='latest')))
        for p in sorted(glob.glob(os.path.join(O, 'source_catalogs', '*_sources_survivors.csv'))):
            u.add_output(p, 'identity_table', grouping='design-b', tables={S: os.path.join(GS.group_dir(O, S), GS.DETECTIONS)
                                                                          for S in cur.tables})


def _view_records(O, side):
    """loc_side reads which names a view touched from each catalog directory's view record: a catalog carried whole (a replay that
    leaves no night) has none, so it is given one that touches nothing."""
    DB = _DB()
    for K in sets():
        d = os.path.join(O, f'source_catalogs_{K}')
        if os.path.isdir(d) and not os.path.exists(os.path.join(d, DB.VIEW_RECORD)):
            DB._put(os.path.join(d, DB.VIEW_RECORD), json.dumps(dict(version=1, kind='all-nights', delta=None)) + '\n')


def name_sources(O, F, cur):
    """The view records name the two directories each catalog was made of: the all-nights and the delta one, not the copies."""
    DB = _DB()
    for K in sets():
        d = os.path.join(O, f'source_catalogs_{K}')
        for n, at in ((DB.VIEW_RECORD, None), (DB.PROVENANCE, 'view')):
            p = os.path.join(d, n)
            if K not in cur.keys or not os.path.exists(p):
                continue
            with open(p) as f:
                doc = json.load(f)
            x = doc if at is None else doc[at]
            x['all_nights'] = os.path.join(F, f'source_catalogs_{K}')
            if 'delta' in x:
                x['delta'] = os.path.abspath(cur.keys[K])
            _dump(p, doc)


def _utc():
    import time
    return time.strftime('%Y%m%dT%H%M', time.gmtime())


def judged_again(base, dropped, out):
    """The judge-again report of the all-nights pass and, under the rule `excluded`, the added detections that left with their
    excluded night: the cause that the served-removals gate reads (served_removals.removal_reasons)."""
    DB = _DB()
    head, rows, term = DB._read(base)
    for x in dropped:
        rows.append([dict(x, rule='excluded', scope=x['band']).get(h, '') for h in head])
    DB._put(out, DB._text(head, rows, term))


# ---------------------------------------------------------------------------------------------------------------------
# the pages
# ---------------------------------------------------------------------------------------------------------------------

def page_signatures(run_dir, code):
    """{page id: sha1} of everything of the added nights' reach that a page shows: its rows (without its place in the order),
    the member detections it draws a panel for, and the localization rows of its identity, over the four page sets."""
    C = common.CFG().pages
    loc = collections.defaultdict(list)
    for t in _DB().LOC_TABLES:
        for r in _ID()._rows(os.path.join(run_dir, 'source_catalogs', t)):
            loc[r['identity_id']].append(r)
    parts = collections.defaultdict(list)
    for K in sets():
        mem = panels.members(run_dir, K)
        p = os.path.join(run_dir, 'source_catalogs', f'pages_input_{K}.csv')
        for r in panels.ordered_rows(p, C.PAGE_SORT_KEY) if os.path.exists(p) else []:
            sid = r.get('_sid') or ''
            ident = (r.get('identity_id') or '').strip() or sid.split('_')[0]
            row = {k: v for k, v in r.items() if k not in ('_rank', 'rank', 'review_dir')}
            parts[r['_pid']].append([K, row, mem.get((sid.rsplit('_', 3)[0] if sid.count('_') >= 3 else sid, r['band']), []),
                                     loc.get(ident, [])])
    return {k: hashlib.sha1(json.dumps([code, v], sort_keys=True).encode()).hexdigest() for k, v in parts.items()}


def stage_select(c, run_, st, cur, F, O):
    """Which pages differ from the all-nights pages; of those, which are to be rendered now; the frames for them."""
    label = st['label']
    with run_.unit(f'{label}:overlay-select', tier='deep', stage='overlay-select') as u:
        was, now = page_signatures(F, st['code']), page_signatures(O, st['code'])
        c.changed = {k for k, v in now.items() if was.get(k) != v}
        c.gone, c.signatures = sorted(set(was) - set(now)), now
        try:
            with open(os.path.join(O, RENDERED)) as f:
                have = json.load(f)
        except (OSError, ValueError):
            have = {}
        root = os.path.join(O, 'candidates', 'I')
        for n in os.listdir(root) if os.path.isdir(root) else []:
            if n not in c.changed or have.get(n) != now[n]:
                if n not in c.changed:
                    shutil.rmtree(os.path.join(root, n))
                have.pop(n, None)
        c.kept = {k for k in c.changed if have.get(k) == now[k] and os.path.isdir(os.path.join(root, k))}
        c.only = c.changed - c.kept
        _dump(os.path.join(O, RENDERED), {k: now[k] for k in c.kept})
        os.makedirs(root, exist_ok=True)
        u.meta.update(pages=len(now), changed=len(c.changed), kept=len(c.kept), to_render=len(c.only), gone=len(c.gone))
        u.note(f'{len(now)} pages; {len(c.changed)} differ from the all-nights pages ({len(c.kept)} of them rendered before), '
               f'{len(c.gone)} all-nights pages leave')
        frames(c, u, st, F, O)
        u.add_output(os.path.join(O, RENDERED), 'deep_overlay_pages', test=False)


def _dump(p, obj):
    _DB()._put(p, json.dumps(obj, indent=1, sort_keys=True) + '\n')


def frames(c, u, st, F, O):
    """The links and tables the page builder reads beside the catalogs (RENDER_ONLY): the searched frames of every cell - those the
    pages to render show from the published attempts, the others as the all-nights pass linked them (their noise is in the
    percentiles the pages quote) -, the predicted cutouts of the cells shown, the parents, the counts per frame."""
    FD, sub = _FD(), common.CFG().photometry_frames.FRAME_SUBDIR
    own = {x['lst'] for x in st['nights']}
    need, other = set(), set()
    for K in sets():
        for lst, band in panels.Plan(O, K, common.CFG().pages.PAGE_SORT_KEY, c.layout, only=c.only).cells():
            need.add((f'{lst}_{band}', K[0]))
            other.add((f'{lst}_{band}', 'I' if K[0] == 'V' else 'V'))
    dirs, notes = FD.frame_dirs(st['label'], F, need, own)
    more, notes2 = FD.frame_dirs(st['label'], F, other - need, set())
    dirs.update(more)
    for x in (notes + notes2)[:20]:
        u.note(x)
    for S in ('V', 'I'):
        os.makedirs(os.path.join(O, sub[S]))
        src = os.path.join(F, sub[S])
        want = {}
        for n in os.listdir(src) if os.path.isdir(src) else []:
            p = os.path.join(src, n)
            want[n] = os.readlink(p) if os.path.islink(p) else os.path.abspath(p)
        for (cell, s), d in dirs.items():
            if s == S and not (cell in want and os.path.realpath(os.path.join(src, cell)) == os.path.realpath(d)):
                want[cell] = d
        for n, d in want.items():
            os.symlink(d, os.path.join(O, sub[S], n))
    os.makedirs(os.path.join(O, 'v110_products'))
    for cell in sorted({k[0] for k in need | other}):
        # an attempt is <collect root>/attempts/<attempt>/Run_<label>/vresid/<cell>, its verdicts <collect root>/v110_products/<cell>
        d = dirs.get((cell, 'V'), '')
        top = d.split('/attempts/')[0] if '/attempts/' in d else ''
        for p in ([os.path.join(top, 'v110_products', cell)] if top else []) + [os.path.join(F, 'v110_products', cell)]:
            if os.path.isdir(p):
                os.symlink(os.path.realpath(p), os.path.join(O, 'v110_products', cell))
                break
    if os.path.isdir(os.path.join(F, 'parent_catalogs')):
        os.symlink(os.path.realpath(os.path.join(F, 'parent_catalogs')), os.path.join(O, 'parent_catalogs'))
    noise_caches(F, O)
    n = ledger(F, [x['dir'] for x in st['nights']], O)
    u.meta['frames'] = dict(cells_shown=len(need), attempts={'%s|%s' % k: v for k, v in sorted(dirs.items())}, ledger_rows=n)


def cache_dir(O):
    return os.path.join(os.path.dirname(O), CACHE)


def noise_caches(F, O):
    """The builder's two caches of the frames' noise and beam: the all-nights pass's, then what the overlays read since; the
    cells' record is keyed by the path of the link, so its keys are rewritten to O's."""
    got = [{}, {}]
    for d in (F, cache_dir(O)):
        for i, n in enumerate((NOISE, NOISE_CELLS)):
            try:
                with open(os.path.join(d, n)) as f:
                    got[i].update(json.load(f))
            except (OSError, ValueError):
                pass
    cells = {}
    for k, v in got[1].items():
        S, _, p = k.partition('|')
        cells[f'{S}|{os.path.join(O, *p.split("/")[-2:])}'] = v
    for n, x in ((NOISE, got[0]), (NOISE_CELLS, cells)):
        with open(os.path.join(O, n), 'w') as f:
            json.dump(x, f)


def keep_caches(O):
    """What the builder read this time, kept for the next overlay (the all-nights pass's own files stay as they are)."""
    d = cache_dir(O)
    os.makedirs(d, exist_ok=True)
    for n in (NOISE, NOISE_CELLS):
        old = {}
        with contextlib.suppress(OSError, ValueError):
            with open(os.path.join(d, n)) as f:
                old = json.load(f)
        with contextlib.suppress(OSError, ValueError):
            with open(os.path.join(O, n)) as f:
                old.update(json.load(f))
        _record().atomic_write_json(os.path.join(d, n), old, place=False)


def ledger(F, nights, O):
    """O's v_deep_ledger.csv while it renders: the final rows (the ones the builder counts) of the all-nights pass and the
    nights, in the columns it reads. The all-nights part, a read of more than a gigabyte, is kept in the cache under the
    size and modification time of its source."""
    def final(p, w):
        n = 0
        with open(p, newline='') as f:
            rd = csv.reader(f)
            head = next(rd, [])
            ix = [head.index(x) for x in LEDGER_COLS]
            for r in rd:
                if r[ix[-1]] == '1':
                    w.writerow([r[i] for i in ix])
                    n += 1
        return n
    src = os.path.join(F, LEDGER)
    if not os.path.isfile(src):
        return 0
    s = os.stat(src)
    d = cache_dir(O)
    os.makedirs(d, exist_ok=True)
    kept = os.path.join(d, f'ledger_final_{s.st_size}_{s.st_mtime_ns}.csv')
    if not os.path.isfile(kept):
        for p in glob.glob(os.path.join(glob.escape(d), 'ledger_final_*')):
            os.remove(p)
        with open(kept + '.part', 'w', newline='') as f:
            final(src, csv.writer(f))
        os.replace(kept + '.part', kept)
    dst, n = os.path.join(O, LEDGER), 0
    with open(dst, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(LEDGER_COLS)
        with open(kept, newline='') as g:
            shutil.copyfileobj(g, f)
        for x in nights:
            if os.path.isfile(os.path.join(x, LEDGER)):
                n += final(os.path.join(x, LEDGER), w)
    return n


def stage_index(c, run_, done):
    """The page indexes and queues of the four sets, whole: the page builder writes them in its first shard of a full build,
    so it runs as one shard of INDEX_SHARDS (it renders the first frame's pages only; a folder that is no page of the overlay
    goes again in stage_record)."""
    C = common.CFG().pages
    with run_.unit(f'{c.label}:overlay-index', tier='deep', stage='overlay-index') as u:
        mirror.gate(u, c.roots, 'deep', 'build')
        script = common.build_i14_path(c.roots)
        todo = [K for K in c.sets if TD.would_render(c, K)]

        def one(K):
            env = dict(TD.build_env(c, K), P3S3_QUEUE_NAME=C.QUEUE_NAMES['singles'].format(K=K))
            return common.lrun(u, script, [f'source_catalogs/pages_input_{K}.csv', c.U, 0, INDEX_SHARDS], 'default', env, c.U,
                               os.path.join(c.U, f'pages_index_{K}.log'))
        with ThreadPoolExecutor(max_workers=min(len(todo) or 1, c.shards)) as ex:
            res = dict(zip(todo, ex.map(one, todo)))
        bad = [K for K in todo if not res[K].ok]
        if bad:
            raise common.Refusal(f'P7: the page index of {", ".join(bad)} failed (D10): {res[bad[0]].reason}')
        for K in todo:
            plan = panels.Plan(c.U, K, C.PAGE_SORT_KEY, c.layout)
            for b, p in plan.index.items():
                u.add_output(p, 'page_index', expected_ids=[r['_pid'] for r in plan.rows if r['band'] == b], subdir=plan.subdir,
                             roots=c.roots, page_roots=c.page_roots)
            u.add_output(os.path.join(c.U, 'judgements', C.QUEUE_NAMES['singles'].format(K=K)), 'review_queue',
                         expected_ids=plan.queue_ids)


def stage_record(c, run_, st, cur, F, O, side):
    """The content test of the whole overlay, its intermediates removed, then its record."""
    from exopipe.phase3.lib.serve import views
    label, root = st['label'], os.path.join(O, 'candidates', 'I')
    with run_.unit(f'{label}:overlay', tier='deep', stage='overlay') as u:
        want, figs = collections.defaultdict(set), set()
        nd = TD.loc_ndet(c)
        for K in sets():
            plan = panels.Plan(O, K, common.CFG().pages.PAGE_SORT_KEY, c.layout, only=c.changed)
            for _p, (pid, lst, date, band, _c) in plan.panels.items():
                want[pid].add((lst, date, band))
            for r in plan.rows:
                ident = (r.get('identity_id') or '').strip() or (r.get('_sid') or '').split('_')[0]
                if r['_pid'] in c.changed and nd.get(ident, 1) >= common.CFG().pages_deep.FIGURE_MIN_DETECTIONS:
                    figs.add(f'{ident}.png')
        for n in os.listdir(root):
            if n not in c.changed:
                shutil.rmtree(os.path.join(root, n))
        pages, bad = {}, []
        for pid, need in sorted(want.items()):
            d = os.path.join(root, pid)
            names = sorted(os.listdir(d)) if os.path.isdir(d) else []
            keep = {}
            for lst, date, band in need:
                mine = [n for n in names if n.startswith('rank') and n.endswith(f'_{lst}_{date}_{band}.png')]
                if len(mine) != 1 or not os.path.getsize(os.path.join(d, mine[0])):
                    bad.append(f'{pid}: {len(mine)} panel(s) of {lst} {date} {band}')
                    continue
                keep[mine[0]] = keep[mine[0][:-4] + '.page.json'] = 1
            for n in names:
                if n not in keep and n != 'astrometry.png':
                    os.remove(os.path.join(d, n))              # a detection that left the source: no panel of it stays
            pages[pid] = sorted(n for n in names if n in keep or n == 'astrometry.png')
        lost = sorted(c.changed - set(pages))
        u.check('overlay.pages', not bad and not lost, value=len(pages),
                detail=f'{len(pages)} changed pages with every planned panel' + (f'; {len(bad)} wrong, e.g. {bad[:3]}' if bad else '')
                       + (f'; {len(lost)} without a folder, e.g. {lost[:3]}' if lost else ''), path=root)
        if bad or lost:
            u.refuse(f'the changed pages are not complete: {(bad + lost)[:3]}')
        new = {(x['lst'], x['night']) for x in st['nights']}
        shown = {(lst, date, band) for need in want.values() for lst, date, band in need if (lst, date[:10]) in new}
        u.meta['added_nights_shown'] = dict(panels=sum(1 for need in want.values() for k in need if (k[0], k[1][:10]) in new),
                                            cell_nights=len(shown))
        gone = {tuple(k) for x in st['nights'] for k in x['excluded']}
        left = sorted(k for k in shown if (k[0], k[2], k[1][:10]) in gone)
        if left:
            u.refuse(f'{len(left)} excluded cell-night(s) still on a page, e.g. {left[:3]}')
        ok, detail = views.deep_merge_current(O)
        if not ok:
            u.refuse(f'the review_dir merge of the overlay: {detail}')
        keep_caches(O)
        for n in RENDER_ONLY:
            p = os.path.join(O, n)
            if os.path.lexists(p):
                shutil.rmtree(p) if os.path.isdir(p) and not os.path.islink(p) else os.remove(p)
        for p in glob.glob(os.path.join(glob.escape(O), '*.log')):
            shutil.move(p, os.path.join(run_.out_root, '_records', 'pages', os.path.basename(p)))
        have_figs = os.path.join(O, 'localization_figs')
        for n in os.listdir(have_figs) if os.path.isdir(have_figs) else []:
            if n not in figs:
                os.remove(os.path.join(have_figs, n))
        figs = sorted(n for n in figs if os.path.isfile(os.path.join(have_figs, n)))
        _dump(os.path.join(O, RENDERED), {k: c.signatures[k] for k in c.changed})
        shutil.rmtree(side)
        files, links = {}, {}
        for d, ds, ns in os.walk(O):
            if d == O:
                ds[:] = [x for x in ds if x not in ('candidates', 'localization_figs')]
            for n in ns + [x for x in ds if os.path.islink(os.path.join(d, x))]:
                p = os.path.join(d, n)
                rel = os.path.relpath(p, O)
                if os.path.islink(p):
                    links[rel] = os.readlink(p)
                elif rel not in (RENDERED, RECORD):
                    files[rel] = _sha1(p)
        rec = {k: v for k, v in st.items() if k not in ('doc', 'owed', 'parent_how')}
        rec.update(files=files, links=links, pages=pages, gone=c.gone, figures=figs, pages_total=len(c.signatures),
                   dropped=len(cur.dropped), run_id=run_.run_id)
        _record().atomic_write_json(os.path.join(O, RECORD), rec, durable=True, place=False)
        u.meta.update(digest=st['digest'], changed=len(pages), gone=len(c.gone), files=len(files))
        u.add_output(os.path.join(O, RECORD), 'deep_overlay_record', test=False)


# ---------------------------------------------------------------------------------------------------------------------
# the overlay in a version (serve --tier deep)
# ---------------------------------------------------------------------------------------------------------------------

APPLIED = 'ADDED_NIGHTS.json'      # in a served run: the added nights it shows and the overlay's digest


def owed_text(label, item=NEWEST):
    return f'run {rerun(label, item)}, then the serve again'


def standing_on(run_dir, label):
    """The all-nights pass that the run (a version, the work directory) holds, as the registry of nights names it (grouping_tie
    of its group records)."""
    return _ID().frozen_tie(run_dir, label) if run_dir else None


def registered(F, label, item):
    """True when the (LST, night) ``item`` was added to this all-nights pass (incremental_deep.nights_registered)."""
    ID = _ID()
    return tuple(item) in [(L, n) for L, n, _d in ID.nights_registered(F, ID.frozen_tie(F, label))]


def words(r):
    return (f'{len(r["nights"])} added night(s), the newest {r["nights"][-1]["lst"]}_{r["nights"][-1]["night"]}: {len(r["pages"])} '
            f'page folder(s), {len(r["gone"])} removed, {len(r["files"])} table(s)'
            + (f'; added since and on no page yet: {", ".join(r["later"])}' if r.get('later') else ''))


def describe_publish(W, label):
    """The dry form of the added nights in a publish (lib/serve/deep.describe)."""
    if not os.path.isdir(W):
        return []
    try:
        O, r = check(W, label)
    except _record().Refusal as e:
        return [f'  added nights: WOULD REFUSE - {e}']
    return [f'  added nights: {words(r) if O else r}']


def check(run_dir, label):
    """The overlay of ``run_dir`` (the work directory, or a version's clone of it) as the next publish would place it:
    (O, its record), or (None, why nothing is placed) when no night was added to this all-nights pass. Refusal in words when nights
    were added and the overlay is missing, unfinished, made on other tables than run_dir's, or holds a cell-night that is
    excluded now. The record names the nights registered after it was made (``later``). Read only."""
    ID, rec = _ID(), _record()
    from exopipe.phase3.core import exclusions
    p = os.path.join(run_dir, ID.PER_HOUR, ID.NIGHTS)
    if not os.path.isfile(p):
        return None, 'no night was added to the all-nights pass'
    tie = ID.frozen_tie(run_dir, label)
    ties = [r.get('frozen_grouping') for r in ID._rows(p)]
    if ties and tie not in ties:
        return None, (f'the {len(ties)} night(s) of {ID.NIGHTS} were added to an earlier all-nights pass: this one has its own '
                      f'rows of them or not, and nothing is added to it')
    regd = ID.nights_registered(run_dir, tie)
    if not regd:
        return None, 'no night was added to the all-nights pass'
    O = overlay_dir(run_dir, label)
    r = finished(O)
    if r is None:
        raise rec.Refusal(f'{len(regd)} night(s) were added to the all-nights pass and their pages are missing, not finished or '
                          f'changed since ({O}): {owed_text(label)}')
    if r['tie'] != tie or [(x['lst'], x['night'], x['dir']) for x in r['nights']] != [tuple(x) for x in regd[:len(r['nights'])]]:
        raise rec.Refusal(f'the pages of the added nights ({O}) stand on another registry of nights: {owed_text(label)}')
    now = frozen_files(run_dir)
    if now != r['frozen']:
        d = sorted(k for k in set(now) | set(r['frozen']) if now.get(k) != r['frozen'].get(k))
        raise rec.Refusal(f'the all-nights tables changed since the pages of the added nights were made ({len(d)} files, e.g. '
                          f'{d[:3]}): {owed_text(label)}')
    EX = exclusions.for_tier('deep', fresh=True)
    bad = sorted({tuple(k) for x in r['nights'] for k in x['cells'] if EX.is_excluded(*k)}
                 - {tuple(k) for x in r['nights'] for k in x['excluded']})
    if bad:
        raise rec.Refusal(f'{len(bad)} cell-night(s) of the added nights are excluded now (data_decisions.csv), e.g. {bad[:3]}: '
                          f'{owed_text(label)}')
    return O, dict(r, later=[f'{L}_{n}' for L, n, _d in regd[len(r['nights']):]])


def applied(run_dir):
    """The served run's APPLIED record ({} without one)."""
    try:
        with open(os.path.join(run_dir, APPLIED)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def place(dst, O, r, put):
    """Every file, link, page folder and figure of the overlay (record ``r``) at its place in the run ``dst``, by ``put``(source,
    destination); what it replaces, and the all-nights pages that left, removed first."""
    label = r['label']

    def drop(p):
        if os.path.islink(p) or os.path.isfile(p):
            os.remove(p)
        elif os.path.isdir(p):
            shutil.rmtree(p)
    whole = sorted({rel.split('/')[0] for rel in list(r['files']) + list(r['links']) if '/' in rel}
                   - {'source_catalogs', 'judgements'})
    for n in whole:                                  # source_catalogs_<K>, grouping_<S>, stokes_link.versions: replaced whole
        drop(os.path.join(dst, n))
    cfg = common.CFG()
    pats = [f'source_catalogs/*_{k}.csv' for k in cfg.catalog_identity.UNION_KINDS] + ['source_catalogs/*_pages_index*.csv']
    pats += [cfg.catalog_localize.LIST_NAME.format(label=label, utc='*')]
    for x in pats:
        for p in glob.glob(os.path.join(glob.escape(dst), x)):
            drop(p)
    for n in whole:
        put(os.path.join(O, n), os.path.join(dst, n))
    for rel in sorted(list(r['files']) + list(r['links'])):
        if rel.split('/')[0] in whole:
            continue
        p = os.path.join(dst, rel)
        drop(p)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        put(os.path.join(O, rel), p)
    for pid in r['gone']:
        drop(os.path.join(dst, 'candidates', 'I', pid))
    for pid in r['pages']:
        p = os.path.join(dst, 'candidates', 'I', pid)
        drop(p)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        put(os.path.join(O, 'candidates', 'I', pid), p)
    for n in r['figures']:
        p = os.path.join(dst, 'localization_figs', n)
        drop(p)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        put(os.path.join(O, 'localization_figs', n), p)


def summary(r):
    return dict(version=VERSION, digest=r['digest'], tie=r['tie'], pages_changed=len(r['pages']), pages_gone=len(r['gone']),
                nights=[dict(lst=x['lst'], night=x['night'], excluded=len(x['excluded'])) for x in r['nights']])


def held(run_dir):
    """{cand_id: [set, band, date, why, removed by]} of the version ``run_dir``: the detections of a source seen again on an
    added night that the all-nights pass or an earlier added night removed. That verdict stands until the next all-nights pass, so
    the grouping counts them and no page shows them. {} for a run without added nights; Refusal when its record cannot be read."""
    if not applied(run_dir):
        return {}
    try:
        with open(os.path.join(run_dir, HELD)) as f:
            d = json.load(f)
        if d['version'] != VERSION or not all(isinstance(v, list) and len(v) == 5 for v in d['held'].values()):
            raise ValueError(f'not version {VERSION} with held {{cand_id: 5 values}}')
        return d['held']
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        raise common.Refusal(f'{HELD} of a run with added nights is not readable ({type(e).__name__}: {e})')


def held_words(run_dir):
    """A line for each detection of held(): the source it belongs to, the detection, and the gate that keeps it off the source's page
    (Gregg's per-hour ruling (1): a source seen again becomes a repeat, and the text says when it was seen before)."""
    h = held(run_dir)
    name = {r['cand_id']: r['identity_name'] for S in ('I', 'V') if h for r in _ID()._rows(
        os.path.join(run_dir, f'grouping_{S}', 'detections.csv'))}
    return [f'{name.get(c, "?")} (Stokes {K[0]}, {band}): its detection of {date} ({c}) is on no page: removed by the {by}: {why}'
            for c, (K, band, date, why, by) in sorted(h.items(), key=lambda x: (name.get(x[0], '?'), x[0]))]


def apply(run_dir, r):
    """In the version's clone ``run_dir`` of the work directory: the overlay that check() passed (``r`` its record; or its words, a
    str: nothing to place) moved to its place (names only: bytes and times stay) and its record APPLIED written; the clone's
    copy of this step's directory is removed. Returns (summary or None, words)."""
    done = None
    if not isinstance(r, str):
        O = overlay_dir(run_dir, r['label'])
        with open(os.path.join(O, RECORD)) as f:
            if json.load(f)['digest'] != r['digest']:
                raise common.Refusal(f'{O} is not the overlay that was judged ({r["digest"][:12]})')
        place(run_dir, O, r, os.rename)
        done = summary(r)
        _record().atomic_write_json(os.path.join(run_dir, APPLIED), done, place=False)
    if os.path.isdir(overlay_root(run_dir)):
        shutil.rmtree(overlay_root(run_dir))
    return done, (r if done is None else words(r))


@contextlib.contextmanager
def composed(W, label):
    """A read-only stand-in of what a publish of the work directory ``W`` would serve, for the dry forms: W itself when no night was
    added, else a temporary directory of links to W's entries with the overlay's in their places."""
    import tempfile
    O, r = check(W, label)
    if not O:
        yield W
        return
    with tempfile.TemporaryDirectory(prefix='exopipe3_added_nights_') as t:
        deep = ('source_catalogs', 'judgements', 'localization_figs')
        for n in os.listdir(W):
            if n in deep and os.path.isdir(os.path.join(W, n)):
                os.mkdir(os.path.join(t, n))
                for m in os.listdir(os.path.join(W, n)):
                    os.symlink(os.path.join(W, n, m), os.path.join(t, n, m))
            elif n != 'candidates':
                p = os.path.join(W, n)
                os.symlink(os.path.realpath(p) if os.path.islink(p) else p, os.path.join(t, n))
        place(t, O, dict(r, gone=[], pages={}), os.symlink)
        os.symlink(os.path.join(W, 'candidates'), os.path.join(t, 'candidates'))
        yield t
