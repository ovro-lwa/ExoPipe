"""Deep tier of `exopipe3 search` (called by steps/search.py: add_arguments, default_out, run; the --help text lives there).

One unit per (deep cell, Stokes): <cell>_<S> in bulk, <cell>_<S>_<date>[+n] in per-hour / incremental mode, and
<cell>_<S>_replay_<attempt> for a read-only replay of an existing attempt. Stages (config search.STAGES):

  preflight   inputs present and current, gates P1-P9 / G2-G4 of the spec (masters and COADDOP, membership, gate records,
              search-tier table, pinned-input md5s, engine literals = config, flow-cache currency, disk); --dry-run = this only
  quarantine  the archived search frames this unit is about to replace: archive's job (decision 6, group 10). A run that writes
              the production archive (gate G3: the flag, or its own allowance key) moves them with lib/archive/quarantine.
              quarantine_for_search (the port of exopipe_ops/p3s5_quarantine_frames.py's move loop) into the round
              Run_SEARCH_QUARANTINE_<launch date> (_r2, _r3, ... where that one holds a frame of the name already), its
              manifest of record under archive.RECORDS_ROOT (never paths.OPS_ROOT): every frame of the (cell, Stokes) before a
              fresh attempt, the frames of its own nights - an earlier try that did not publish - before an append. detect
              refuses while such a frame is in place. A scratch run writes the plan <out>/quarantine_plan/<unit>.csv
  detect      lib/search/deep_search.run_deep_cell IN PLACE in a fresh child (core.legacy.run, module mode: inherited P3_*
              cleared, the engine environment built from config, parity guard, child code fingerprint), cwd = the staged
              attempt, log = <attempt>/<cell>.log (incremental: <cell>.inc.log appended to the base log). The child maps the
              outcome to an exit code: 0 done, 2 refused (RuntimeError carrying search.REFUSAL_MARKERS), 1 error
  fit         core.fitting.detection_position on the SEARCHED frame of every catalogue row (memory-mapped float32 frame, LST at
              MJD-MID; value and rms from core.fitting.forced_value_rms) -> <attempt>/fit_positions.csv + summary with the
              peak-fallback fraction per frame (deep_fit_positions.py computed in search; master_catalog.csv is NOT rewritten,
              search_fit.APPLY_AT = 'catalog-fitpos' in the window)
  verify      content tests of every output on the staged attempt + the stage verifier (completion from the child's result,
              parent catalogue present, refusal ledgers present when the log reports refusals, unaccounted epochs); a failure
              refuses the unit BEFORE anything is published
  publish     copy the attempt to <out>/attempts/<cell>_<S>_<UTC>/, the parent catalogue to <out>/parent_catalogs/, this
              attempt's v110 verdicts to <out>/v110_products/<cell>/, and append "cell,host,attempt" to <out>/published_<S>.csv
              (the layout today's merge reads, p3s3_sources.py); archive copies were written by detect (window:
              <out>/archive_mirror)

Ported launcher logic (p3s5_search_fleet.sh, p3s4_incremental_fleet.sh, p3s5_launch.sh): readiness (the inputs are present and
current - the install record check is the install step's chain), V before I per cell, disk gate (a node condition: error, never
a refusal), flow-cache currency / drop / partial rules by host capability (site GPU_HOSTS), adoption replaced by --resume (record
fingerprints and the admitted night set), quarantine before every write of the archive, outcome from the child's exit code (no log
grep), mandatory parent catalogue before publish, publish layout and register row, hygiene once both Stokes are published.
Dropped by design: input shipping and flow-holder fetches (a chain stays on the node that holds the cell, DESIGN 11.3).
"""
import contextlib
import csv
import fcntl
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import time

from exopipe.phase3.core import placement
from exopipe.phase3.lib.search import attempt_files as AF
from exopipe.phase3.lib.search import attempts as _ATTS

TIER = 'deep'
_ATT_RE = _ATTS.NAME          # <cell>_<S>_<UTC>, and production's drop patches <cell>_<S>_<UTC>stdrop (lib/search/attempts.py)
_CHILD_MODULE = 'exopipe.phase3.lib.search.deep_step'
_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
# WAVE2 B-30: the values of search_detect / search_sublst.EPHEMERIS_TIME (deep_search._eph_time reads them in the engine)
EPHEMERIS_TIMES = ('frame-mid', 'date-obs')


# The engine child's TMPDIR: PyBDSF's multiprocessing Manager listens on an AF_UNIX socket at
# <TMPDIR>/pymp-XXXXXXXX/listener-XXXXXXXX, and Linux caps a socket path at 107 bytes - a TMPDIR under a deep work root failed
# with 'AF_UNIX path too long' -> EOFError in the engine (P4 parity run, 2026-10-14). Production sets no TMPDIR (/tmp).
_AF_UNIX_MAX = 107
_MP_SOCKET_TAIL = len('/pymp-XXXXXXXX/listener-XXXXXXXX')


def engine_tmpdir(root, tag):
    """A short per-unit TMPDIR for an engine child under ``root`` (search_run / search_sublst.ENGINE_TMP_ROOT, default /tmp
    as production); refuses a root that leaves no room for multiprocessing's sockets. The caller removes it after the child."""
    import tempfile
    from exopipe.phase3.core.record import Refusal
    os.makedirs(root, exist_ok=True)
    d = tempfile.mkdtemp(prefix=f'e3_{tag}_', dir=root)
    if len(d) + _MP_SOCKET_TAIL > _AF_UNIX_MAX:
        shutil.rmtree(d, ignore_errors=True)
        raise Refusal(f'engine TMPDIR {d} under {root} leaves no room for multiprocessing\'s AF_UNIX sockets (a path is at '
                      f'most {_AF_UNIX_MAX} bytes): set a shorter ENGINE_TMP_ROOT')
    return d


def ephemeris_time(value, key):
    """EXOPIPE3_EPHEMERIS_TIME for an engine child: ``value`` of config key ``key``; an unknown value refuses here, before
    any child starts (the engine refuses it too)."""
    if value not in EPHEMERIS_TIMES:
        from exopipe.phase3.core.record import Refusal
        raise Refusal(f'{key} = {value!r} is not one of {EPHEMERIS_TIMES} - REFUSING')
    return value


def _cfg():
    from exopipe.phase3.config import CFG
    return CFG


def _host():
    from exopipe.phase3.core import env as E
    return E.host()


def _utc_tag(t=None):
    return time.strftime('%Y%m%dT%H%M%S', time.gmtime(t))


# =====================================================================================================================
# flags and default root
# =====================================================================================================================

def add_arguments(p):
    g = p.add_argument_group('search --tier deep')
    g.add_argument('--deep-flow-from', metavar='DIR',
                   help="seed a cell's flow cache from DIR/<cell>/ (READ ONLY: ep_*_flow.npy, flow_generation.json, "
                        "master_up2.fits) when this run's flow root holds none; its currency is checked with "
                        "p3s3_cache_current.py and a stale seed refuses. For parity on a node without a GPU")
    g.add_argument('--deep-keep-work', action='store_true',
                   help='keep the staged attempts and flow work dirs (search_run.HYGIENE otherwise removes them once both '
                        'Stokes of a cell are published in this run)')
    g.add_argument('--gate-backfill-write', action='store_true',
                   help='with --stages gate-backfill (tier deep or sublst): write each accepted row into its attempt '
                        '(default: report only). An attempt under a production tree refuses while paths.PRODUCTION_WRITES '
                        'is False')
    g.add_argument('--adopt-write', action='store_true',
                   help='with --stages adopt (tier deep): write each accepted adoption overlay at search_run.ADOPT_ROOT/<archived '
                        'attempt name> (default: report only under --out). Refused unless this run carries the allowance key '
                        'search:deep:adopt and paths.PRODUCTION_WRITES_ALLOWED opens ADOPT_ROOT to it (entered by option B '
                        'step 3 after its check); an existing overlay refuses (written once)')
    g.add_argument('--rebase-adopted', action='store_true',
                   help='with --cells (or --lsts) and --stokes: re-append, in the chain\'s original order and grouping, every '
                        'night the current published attempt of each cell and Stokes holds beyond its adopted archived base, '
                        'onto that base (its overlay laid again), under this code; publish the result once, as the new '
                        'current attempt (rebase_chain, run_rebase). The chain is read from the register of this host\'s '
                        'collect root (search_run.COLLECT_ROOT), whatever --out is; the archive is never written (the frames '
                        'of the re-appended nights must equal the archived ones pixel for pixel); a register whose current '
                        'attempt changed after planning refuses the publish. Allowance key search:deep:rebase')


def default_out(args):
    """Production product root of the deep search (today's collect root). Refused for writes while paths.PRODUCTION_WRITES is
    False (gate G3): pass --out."""
    return _cfg().search_run.COLLECT_ROOT.format(host=_host())


# =====================================================================================================================
# items
# =====================================================================================================================

class Item:
    """One unit: a deep cell and a Stokes, in mode 'bulk' (whole cell), 'incremental' (gates on the whole cell, only `dates`
    built and searched, appended to a copy of the base attempt), 'replay' (fit/verify of an existing attempt, read only) or
    'rebase' (--rebase-adopted: the chain of appends of the current attempt re-run onto its adopted base, run_rebase). A step
    of a rebase is an 'incremental' item whose ``rebase`` is the chain's plan (rebase_chain) and ``step`` its index."""

    def __init__(self, cell, stokes, mode, dates=None, base=None):
        self.cell, self.stokes, self.mode = cell, stokes, mode
        self.lst, self.scope = cell.split('_', 1)
        self.dates = list(dates) if dates else None
        self.base = base
        self.rebase, self.step = None, None
        if mode == 'bulk':
            self.name = f'{cell}_{stokes}'
        elif mode == 'incremental':
            self.name = f'{cell}_{stokes}_{self.dates[0]}' + (f'+{len(self.dates) - 1}' if len(self.dates) > 1 else '')
        elif mode == 'rebase':            # never a per-hour unit's name: its record (perhour_done, redo_refusal) is not touched
            self.name = f'{cell}_{stokes}_rebase'
        else:
            att = _ATT_RE.match(os.path.basename(base.rstrip('/'))) if base and base != 'published' else None
            self.name = f'{cell}_{stokes}_replay_{att["att"] if att else "published"}'

    def __repr__(self):
        return f'Item({self.name}, {self.mode})'


def roots_table():
    """{cell: root} from the fleet's roots.csv (search_inputs.ROOTS_CSV under paths.OPS_ROOT)."""
    c = _cfg()
    p = os.path.join(c.paths.OPS_ROOT, c.search_inputs.ROOTS_CSV)
    out = {}
    with open(p, newline='') as f:
        for row in csv.reader(f):
            if len(row) >= 3 and row[0].strip():
                out[row[0].strip()] = row[2].strip()
    return out


def plan_items(args, stages):
    """The units of this run, in run order (per cell: search.STOKES_ORDER). ValueError on a bad selection (exit 1)."""
    from exopipe.phase3.core import cells as C
    c = _cfg()
    want = [s.strip() for s in (args.stokes or ','.join(c.search.STOKES_ORDER)).split(',') if s.strip()]
    bad = [s for s in want if s not in ('I', 'V')]
    if bad:
        raise ValueError(f'--stokes {args.stokes!r}: I and/or V')
    stokes = [s for s in c.search.STOKES_ORDER if s in want]
    epochs = C.expand_epochs(args.epochs) if getattr(args, 'epochs', None) else []
    nights = [C.parse_date(d) for d in C.expand(args.nights, kind='night')] if getattr(args, 'nights', None) else []
    if epochs and nights:
        raise ValueError('--epochs (per hour) and --nights (incremental on whole cells) are exclusive')
    cellset = C.expand_cells(args.cells) if args.cells else None
    scopes = set(C.expand(args.scopes, universe=C.scopes(), kind='scope')) if getattr(args, 'scopes', None) else None
    excl = set(C.expand_cells(args.exclude_cells)) if getattr(args, 'exclude_cells', None) else set()
    replay = bool(args.replay_attempt) and 'detect' not in stages and not (epochs or nights)
    rebase = bool(getattr(args, 'rebase_adopted', False))
    if rebase and (epochs or nights or args.replay_attempt):
        raise ValueError('--rebase-adopted re-runs each chain from its adopted base: not with --epochs, --nights or '
                         '--replay-attempt')

    def keep(cell):
        return cell not in excl and (scopes is None or cell.split('_', 1)[1] in scopes)

    items = []
    if replay and args.replay_attempt != 'published':
        m = _ATT_RE.match(os.path.basename(args.replay_attempt.rstrip('/')))
        if not m:
            raise ValueError(f'--replay-attempt {args.replay_attempt}: the directory name must be <cell>_<S>_<YYYYmmddTHHMMSS> '
                             f'(or production\'s drop patch <cell>_<S>_<YYYYmmddTHHMMSS>stdrop)')
        if cellset and cellset != [m['cell']]:
            raise ValueError(f'--replay-attempt is an attempt of {m["cell"]}; --cells {args.cells} names other cells')
        return [Item(m['cell'], m['s'], 'replay', base=os.path.abspath(args.replay_attempt))]
    if epochs:                                     # a cell's nights together: its alignments with the co-add are made once
        dates_of = {}                              # (_batch_flows, kept until the cell's last unit) and its units stay one group
        for ep in epochs:
            lst, date = C.parse_epoch(ep)
            if date not in dates_of.setdefault(lst, []):
                dates_of[lst].append(date)
        for lst, dates in dates_of.items():
            cands = [x for x in C.all_cells() if x.startswith(lst + '_')]
            if cellset is not None:
                cands = [x for x in cands if x in cellset]
            for cell in cands:
                if keep(cell):
                    items += [Item(cell, s, 'incremental', dates=[date], base=args.replay_attempt or 'published')
                              for date in dates for s in stokes]
        return items
    cl = list(cellset or [])
    if getattr(args, 'lsts', None):
        for lst in C.expand(args.lsts, universe=C.LSTS, kind='LST'):
            cl += [x for x in C.all_cells() if x.startswith(C.parse_lst(lst) + '_') and x not in cl]
    if not cl:
        raise ValueError('search --tier deep: give --cells, --lsts or --epochs')
    if args.replay_attempt and not (replay or nights):
        raise ValueError('--replay-attempt with the detect stage needs --epochs or --nights (the attempt an incremental search '
                         'is appended to); for a read-only replay give --stages fit,verify')
    for cell in cl:
        if not keep(cell):
            continue
        for s in stokes:
            if rebase:
                items.append(Item(cell, s, 'rebase'))
            elif nights:
                items.append(Item(cell, s, 'incremental', dates=nights, base=args.replay_attempt or 'published'))
            elif replay:
                items.append(Item(cell, s, 'replay', base='published'))
            else:
                items.append(Item(cell, s, 'bulk'))
    return items


PERHOUR_KEY = 'search:deep:epoch'       # cli._perhour_key of the per-hour chain's deep search


def perhour_redo(args):
    """True when this run holds the per-hour key through a unit selection (cli.PERHOUR_NARROWING_ARGS: --cells, --scopes,
    --exclude-cells, --stokes on `search --tier deep --epochs <item>`): a redo of some of the hour's units. When it writes the
    production roots (gate G3 'production'), preflight admits a unit only through redo_refusal; a narrowed run into a scratch
    --out (a check, a parity run) is not gated. The chain's own command has no selection, so a chain run is never a redo."""
    if getattr(_cfg(), 'allow_key', None) != PERHOUR_KEY:
        return False
    from exopipe.phase3 import cli as _cli
    return any(getattr(args, a, None) for a in _cli.PERHOUR_NARROWING_ARGS.get('search:deep', ()))


def redo_refusal(item, out):
    """None when a narrowed per-hour run (perhour_redo) may redo ``item``: its last record under this --out
    (<out>/_records/search/<unit>.json) is the per-hour deep search's own refusal or error - written by a run holding the
    per-hour key, and not a refusal handed down from an earlier step of the hour's chain (record.UPSTREAM_CODE: the chain
    skipped that cell, and a standalone run does not see the chain's refusals). Else the reason it may not: no record, a done
    or no-input unit, another run's record, or an upstream refusal (review of PR #247, 2026-12-15)."""
    from exopipe.phase3.core import record as R
    rec = R.load_record(out, 'search', item.name)
    if rec is None:
        return (f'no record of the hour\'s deep search for {item.name} under {out}: a narrowed per-hour run redoes only a unit '
                f'that the hour\'s own search refused or failed')
    rid, st, why = rec.get('run_id'), rec.get('status'), str(rec.get('reason') or '')
    if rec.get('allow_key') != PERHOUR_KEY:
        return f'its last record ({rid}) is not a per-hour deep search\'s (key {rec.get("allow_key")!r})'
    if st not in ('refused', 'error'):
        return f'its last record ({rid}) is {st}: nothing to redo'
    if why.startswith(R.UPSTREAM_CODE):
        return f'its last record ({rid}) is a refusal from an earlier step of the hour\'s chain ({why[:200]})'
    return None


def perhour_done(item, out, label):
    """In a rerun of the per-hour chain's own deep search step (`run retry` of an hour whose step stopped on an error - one
    unit's engine error ends the step, so the units after it never ran: 11h 2026-12-12, a GPU out-of-memory in 11h Blue V),
    the reason ``item`` stands as skipped-valid, else None (it runs as in a first run). It stands when BOTH hold:
      - its last record under this --out is the per-hour deep search's own 'done' (a run holding the per-hour key);
      - the current published attempt of (cell, Stokes) (resolve_published) holds image rows of every night of the unit - the
        night is in the attempt by content, not by the record alone.
    Without this a rerun would run every finished unit again and preflight would refuse each one ("already searched"; the done
    record stays, but the step ends refused). A unit the hour refused or failed, or never reached, has no done record and
    runs; a done record whose nights are not in the published attempt runs too (and is judged by preflight as any unit). A
    narrowed redo (perhour_redo) applies it as well: a finished unit of a redone cell stands instead of reaching the redo gate,
    whose refusal would write over its done record (#249 review). It does not judge exclusions again: a night excluded after
    the hour's search is already in the published attempt (data_decisions.csv is honored by the readers of that attempt). It
    fails closed: a unit published without a done record (a crash between the publish and the record) is refused by
    preflight ("already searched"), as before."""
    from exopipe.phase3.core import record as R
    if item.mode != 'incremental' or not item.dates:
        return None
    rec = R.load_record(out, 'search', item.name)
    if rec is None or rec.get('allow_key') != PERHOUR_KEY or rec.get('status') != 'done':
        return None
    cur = resolve_published(item.cell, item.stokes, out)
    if not cur:
        return None
    have = {r.get('date') for r in _image_rows(cur, label, item.stokes)}
    if not set(item.dates) <= have:
        return None
    own = (rec.get('meta') or {}).get('attempt')
    which = ('the one that run published' if own and os.path.realpath(own) == os.path.realpath(cur) else
             'a later one' if own else 'its record names no attempt')
    return (f'done by the hour\'s own deep search {rec.get("run_id")}; the published attempt {os.path.basename(cur)} '
            f'({which}) holds image rows of {", ".join(item.dates)} - a rerun of the hour\'s chain step does not append them '
            f'again')


def pruned_stands(item, out, label):
    """--resume of an append whose attempt has lost its image files since (attempts.pruned: PRUNED.json, or the one-off removal of
    2026-12-22 without it): the reason it stands as skipped-valid, else None. Its recorded outputs are gone by rule, so
    resume_check would find it invalid and run it again; preflight would refuse the run ("already searched") and write a refused
    record over the done one. It stands when its last record is 'done' and the current published attempt holds image rows of
    every night of the unit (as perhour_done). None for any other unit: resume_check judges it."""
    from exopipe.phase3.core import record as R
    if item.mode != 'incremental' or not item.dates:
        return None
    rec = R.load_record(out, 'search', item.name)
    own = ((rec or {}).get('meta') or {}).get('attempt')
    if not own or rec.get('status') != 'done' or not os.path.isdir(own) or not _ATTS.pruned(own):
        return None
    cur = resolve_published(item.cell, item.stokes, out)
    if not cur or _ATTS.pruned(cur) or not set(item.dates) <= {r.get('date') for r in _image_rows(cur, label, item.stokes)}:
        return None
    return (f'{_ATTS.pruned_words(own)}; done by {rec.get("run_id")}, and the published attempt {os.path.basename(cur)} holds '
            f'image rows of {", ".join(item.dates)}')


def stand(run, item, why, ctx):
    """Record ``item`` skipped-valid WITHOUT opening it: no record is written (its done record stays as it is) and the space
    gate (Run.unit) is not consulted - nothing is written for it, and a space refusal there would stop the step
    for a unit that needs no room (#249 review). ``ctx['published']`` gets its Stokes, so the end-of-cell hygiene sees the cell's published pair."""
    from exopipe.phase3.core.record import UnitRecord
    u = UnitRecord(run, item.name, dict(tier=TIER, cell=item.cell, stokes=item.stokes, mode=item.mode))
    u.status, u.reason = 'skipped-valid', why
    run.units.append(u)
    ctx.setdefault('published', {}).setdefault(item.cell, set()).add(item.stokes)
    return u


def _last_register_row(path, cell):
    rows = _ATTS.register_rows(path, cell)        # the last row is current: production's rule (lib/search/attempts.py)
    return rows[-1] if rows else None


def resolve_published(cell, stokes, out):
    """The newest published attempt of (cell, Stokes): this --out's own register first (<out>/published_<S>.csv ->
    <out>/attempts/...), else the production register (paths.OPS_ROOT / search_run.REGISTER) resolved over
    search_run.COLLECT_ROOTS as p3s3_sources.attempt_dir does. ``out`` None: the production register only (a keyed
    --adopt-write - a scratch register's attempt never gets a written-once production overlay; PR 242 review). None when
    there is none."""
    c = _cfg()
    sr = c.search_run
    row = _last_register_row(os.path.join(out, f'published_{stokes}.csv'), cell) if out else None
    if row:
        d = os.path.join(out, 'attempts', f'{cell}_{stokes}_{row[1]}')
        if os.path.isdir(d):
            return d
    row = _last_register_row(os.path.join(c.paths.OPS_ROOT, sr.REGISTER.format(stokes=stokes)), cell)
    if row:
        node, att = row
        for root in sr.COLLECT_ROOTS:
            d = os.path.join(root, f'{sr.COLLECT_LABEL}_collect_{node}', 'attempts', f'{cell}_{stokes}_{att}')
            if os.path.isdir(d):
                return d
    return None


def production_attempt(att):
    """True when ``att`` (its real path) lies under one of search_run.COLLECT_ROOTS (their real paths), where the production
    register's attempts are (resolve_published)."""
    rp = os.path.realpath(att)
    return any(rp.startswith(os.path.realpath(r).rstrip('/') + '/') for r in _cfg().search_run.COLLECT_ROOTS)


def superseded_by(att, cell, stokes, out):
    """The current attempt of (cell, Stokes) when the attempt ``att`` is a published one a later register row superseded, else None.
    Production's rule (lib/search/attempts.py): the last register row is current - a drop patch <UTC>stdrop is registered after the
    attempt it patched, a re-search after the patch - so a register listing ``att`` with the current attempt another one means
    ``att`` is superseded. An attempt no register lists (never published: a test's, a scratch one) is not judged."""
    m = _ATT_RE.match(os.path.basename(att.rstrip('/')))
    cur = resolve_published(cell, stokes, out)
    mc = _ATT_RE.match(os.path.basename(cur.rstrip('/'))) if cur else None
    if not m or not cur or os.path.realpath(cur) == os.path.realpath(att) or (mc and mc['att'] == m['att']):
        return None                                   # (the current attempt itself, or a copy of it: the same tag)
    c = _cfg()
    regs = (os.path.join(out, f'published_{stokes}.csv'),
            os.path.join(c.paths.OPS_ROOT, c.search_run.REGISTER.format(stokes=stokes)))
    return cur if any(t == m['att'] for p in regs for _h, t in _ATTS.register_rows(p, cell)) else None


# =====================================================================================================================
# --rebase-adopted: a chain of appends re-run onto its adopted base (route C)
# =====================================================================================================================

REBASE_KEY = 'search:deep:rebase'       # cli.PERHOUR_BACKFILLS: `search --tier deep --rebase-adopted`


def _nights(attempt, label, stokes):
    return {r['date'] for r in _image_rows(attempt, label, stokes)}


def rebase_chain(cell, stokes, reg_out, label):
    """The plan of a rebase of (cell, Stokes): the chain of appends its current attempt was built by, read from the register
    under ``reg_out`` (<reg_out>/published_<S>.csv -> <reg_out>/attempts/<cell>_<S>_<tag>; the last row is current, production's
    rule). The current attempt must be adopted (removal_rules.attempt_rules 'adopted'); its adoption.json names the archived
    base, whose overlay must be valid (adopt_overlay) and byte-identical in its adoption.json to the one the chain carries; the
    base's image-row nights must all be adopted nights of the Stokes and no appended night an adopted one. The chain's steps are the register's attempts
    that carry the same adoption.json and whose night sets lie strictly between the base's and the current one's (both
    included at the top): in register order each must strictly contain the one before (a step that published the same
    nights again - a redo, e.g. a rebase published into this register - takes the earlier one's place); attempts of other
    lines are skipped when their nights are not all in the current attempt; inside it, a step with fewer nights than the one
    registered before it (rolled back and re-run) or two steps neither of which contains the other refuse (which attempt
    each step extended cannot be told). Returns {register, register_out, current, current_tag, base, overlay, adoption_sha1, groups:
    [[nights of each step, in order]], chain: [the step attempts]}. Refuses (record.Refusal) when it cannot be read as one
    line; record.NoInput when the current attempt is the base's adoption with nothing appended, or the cell has no row in
    the chain register. Also records the production register's (paths.OPS_ROOT / search_run.REGISTER) last row of the cell
    (ops_register, ops_row), which rebase_head_moved re-checks. Read only."""
    from exopipe.phase3.core.record import NoInput, Refusal
    from exopipe.phase3.lib.search import removal_rules as RR
    reg = os.path.join(reg_out, f'published_{stokes}.csv')
    rows = _ATTS.register_rows(reg, cell)
    if not rows:                                  # PR #289 review: a cell without a chain is not a refusal
        raise NoInput(f'{cell} {stokes}: no row in the chain register {reg} - nothing to rebase')
    atts = []
    for _h, tag in rows:
        d = os.path.join(reg_out, 'attempts', f'{cell}_{stokes}_{tag}')
        if not os.path.isdir(d):
            raise Refusal(f'{cell} {stokes}: the register {reg} lists {tag}, which is not at {d} - the chain cannot be read '
                          f'(a missing step would merge two appends into one)')
        atts.append(d)
    cur = atts[-1]                                # the chain's attempts are read for their nights and records only, which stay in
    try:                                          # an attempt whose image files were removed (attempt_files.prune)
        rules = RR.attempt_rules(cur)
        if rules['rules'] != 'adopted':
            raise Refusal(f'{cur}: searched under {rules["rules"]!r}, not an append chain on an adopted base - nothing a '
                          f'rebase re-runs (an attempt of the cell\'s own search is re-searched with --fresh)')
        ad = RR.read_adoption(cur)
    except RuntimeError as e:
        raise Refusal(f'{cell} {stokes}: {e}')
    base, sha = ad['archived_attempt'], RR.file_sha1(os.path.join(cur, RR.ADOPTION_RECORD))
    ov, why = adopt_overlay(base)
    if why or not ov:
        raise Refusal(f'{cell} {stokes}: the adopted base {base} of {os.path.basename(cur)}: '
                      + (why or f'no adoption overlay at {os.path.join(_cfg().search_run.ADOPT_ROOT, os.path.basename(base))}'))
    if os.path.realpath(ov) != os.path.realpath(ad['overlay']) or RR.file_sha1(os.path.join(ov, RR.ADOPTION_RECORD)) != sha:
        raise Refusal(f'{cell} {stokes}: {os.path.basename(cur)} carries an adoption.json that is not its overlay\'s ({ov}) '
                      f'byte for byte - REFUSING (the chain was not laid from this overlay)')
    if _ATTS.pruned(base):                        # the first step appends onto it
        raise Refusal(f'{cell} {stokes}: the adopted base: {_ATTS.pruned_words(base)} - REFUSING')
    have = _nights(base, label, stokes)
    adopted = set((ad.get('adopted_nights') or {}).get(stokes) or ())
    if not have <= adopted:                      # (an adopted night may have no image row: 08h 50MHz I 2024-12-27, 2026-12-19)
        raise Refusal(f'{cell} {stokes}: the archived base {base} has image rows of night(s) its adoption does not record as '
                      f'adopted ({sorted(have - adopted)[:4]}) - REFUSING')
    top = _nights(cur, label, stokes)
    if (top - have) & adopted:
        raise Refusal(f'{cell} {stokes}: {os.path.basename(cur)} holds appended rows of adopted night(s) '
                      f'{sorted((top - have) & adopted)[:4]} - REFUSING (an adopted night is never appended)')
    if top == have:
        raise NoInput(f'{cell} {stokes}: the current attempt {os.path.basename(cur)} holds the adopted nights only - nothing '
                      f'appended, nothing to rebase')
    if not have < top:
        raise Refusal(f'{cell} {stokes}: the current attempt {os.path.basename(cur)} does not hold every adopted night of its '
                      f'base ({sorted(have - top)[:4]} missing) - REFUSING')
    line = []                                     # [(nights, attempt)], strictly increasing
    for a in atts:
        if not os.path.isfile(os.path.join(a, RR.ADOPTION_RECORD)) or \
                RR.file_sha1(os.path.join(a, RR.ADOPTION_RECORD)) != sha:
            continue                              # another base's attempt (an earlier search of the cell)
        n = _nights(a, label, stokes)
        if not (have < n <= top):
            continue                              # the adopted base itself, or a step of a line the current one left
        if line and n == line[-1][0]:
            line[-1] = (n, a)
            continue
        if line and n < line[-1][0]:
            raise Refusal(f'{cell} {stokes}: {os.path.basename(a)} holds fewer nights than {os.path.basename(line[-1][1])} '
                          f'registered before it (without {sorted(line[-1][0] - n)[:3]}: a step rolled back and re-run) - '
                          f'which attempt each later one extended cannot be told; REFUSING')
        if line and not line[-1][0] < n:
            raise Refusal(f'{cell} {stokes}: {os.path.basename(line[-1][1])} and {os.path.basename(a)} both hold nights of the '
                          f'current attempt and neither contains the other ({sorted(line[-1][0] - n)[:3]} / '
                          f'{sorted(n - line[-1][0])[:3]}) - the order of the appends cannot be told; REFUSING')
        line.append((n, a))
    groups, prev = [], have
    for n, _a in line:
        groups.append(sorted(n - prev))
        prev = n
    ops = os.path.join(_cfg().paths.OPS_ROOT, _cfg().search_run.REGISTER.format(stokes=stokes))
    ops_row = _last_register_row(ops, cell)       # the production register's current row: re-checked before the publish
    return dict(register=reg, register_out=reg_out, current=cur, current_tag=rows[-1][1], base=base, overlay=ov,
                adoption_sha1=sha, groups=groups, chain=[a for _n, a in line], ops_register=ops,
                ops_row=list(ops_row) if ops_row else None)


def rebase_base_refusal(b, item, ctx):
    """The first step of a rebase appends onto the archived base the register supersedes - the one exemption from preflight's
    superseded check, granted only on an exact match: ``b`` is the plan's base by path and name; the register of the chain
    (and this --out's, when it judges it) names the plan's current attempt as what supersedes it, and nothing else; the
    overlay is valid now (adopt_overlay) and is the plan's, its adoption.json byte-identical to the one the chain carries.
    None, else the refusal's words."""
    from exopipe.phase3.lib.search import removal_rules as RR
    rb = item.rebase
    if os.path.realpath(b) != os.path.realpath(rb['base']) or os.path.basename(b.rstrip('/')) != \
            os.path.basename(rb['base'].rstrip('/')):
        return f'{b} is not the planned adopted base {rb["base"]}'
    sup = superseded_by(b, item.cell, item.stokes, rb['register_out'])
    if not sup or os.path.realpath(sup) != os.path.realpath(rb['current']):
        return (f'the chain register {rb["register"]} has {sup or "nothing"} superseding {os.path.basename(b)}, not the planned '
                f'current attempt {rb["current"]}')
    other = superseded_by(b, item.cell, item.stokes, ctx['out'])
    if other and os.path.realpath(other) != os.path.realpath(rb['current']):
        return f'{other} (the register of --out {ctx["out"]}) supersedes {os.path.basename(b)}, not {rb["current"]}'
    ov, why = adopt_overlay(b)
    if why or not ov or os.path.realpath(ov) != os.path.realpath(rb['overlay']):
        return f'its overlay is not the planned {rb["overlay"]} as adopted: {why or ov}'
    if RR.file_sha1(os.path.join(ov, RR.ADOPTION_RECORD)) != rb['adoption_sha1']:
        return f'{ov}/{RR.ADOPTION_RECORD} is not the adoption.json the chain carries (sha1 {rb["adoption_sha1"]})'
    return None


def base_superseded_refusal(b, item, ctx, f):
    """preflight's superseded check of an append's base ``b``: the refusal's words when the register of --out names another
    attempt as current (the last register row, production's rule), else None. The one exemption: the first step of a rebase
    (item.rebase, item.step 0), whose base the chain register supersedes by construction, takes rebase_base_refusal in its
    place - an exact match only, recorded as a gate in f['gates']."""
    if item.rebase is not None and item.step == 0:
        why = rebase_base_refusal(b, item, ctx)
        f['gates'].append(('REBASE the adopted base the chain register supersedes', why is None,
                           why or f'{os.path.basename(b)}, superseded by the planned {item.rebase["current"]}'))
        return f'{item.cell} {item.stokes}: --rebase-adopted: {why} - REFUSING' if why else None
    sup = superseded_by(b, item.cell, item.stokes, ctx['out']) if item.base != 'published' else None
    if sup:                                   # the register's current attempt is another one: an append to this one
        return (f'{b} is superseded: the current published attempt of {item.cell} {item.stokes} is {sup} (the last register '
                f'row, production\'s rule - a drop patch <UTC>stdrop is registered after the attempt it patched) - extending it '
                f'would bring back what the later attempt removed; extend the current one')
    return None


def rebase_nights_refusal(item, dates_i, ex, base):
    """preflight's check of a rebase step (item.rebase): every night of the step (item.dates, the chain's) has its epoch
    product (``dates_i``, the cell's subtracted I nights under ``base``) and is admitted by the exclusions ``ex``
    (data_decisions.csv) now. A night excluded after its original append, or without its product, refuses by name - fail
    closed (PR #289 review): it would otherwise end the rebase as no-input or publish the chain without it. None for any
    other item, else the refusal's words."""
    if item.rebase is None:
        return None
    gone = [d for d in item.dates if d in dates_i and ex.is_excluded(item.lst, item.scope, d)]
    nop = sorted(set(item.dates) - set(dates_i))
    if not gone and not nop:
        return None
    src = getattr(ex, 'path', None) or 'data_decisions.csv'
    return (f'{item.cell} {item.stokes}: --rebase-adopted step {item.step + 1}: '
            + '; '.join(([f'night(s) {gone} of the chain excluded by {src} for {item.lst} {item.scope} '
                          f'now, or refused by Phase 2, after their original append'] if gone else [])
                        + ([f'night(s) {nop} of the chain without an epoch product in {base}/subtracted'] if nop else []))
            + ' - REFUSING (a rebase re-appends every night of the chain or publishes nothing)')


def rebase_head_moved(item):
    """A rebase publishes only onto the current attempt it planned from: None while the chain register's last row is still
    that attempt and the production register's last row of the cell (rebase_chain's ops_row) is unchanged, else the refusal's
    words (the per-hour search appended meanwhile, another run published, or the production register moved)."""
    rb = item.rebase
    row = _last_register_row(rb['register'], item.cell)
    if not row or row[1] != rb['current_tag']:
        return (f'{item.cell} {item.stokes}: the chain register {rb["register"]} names {row[1] if row else "nothing"} as '
                f'current, not {rb["current_tag"]} the rebase planned from - REFUSING the publish (rebase again from the new '
                f'current attempt)')
    if 'ops_register' in rb:                      # PR #289 review: the production register's row of the cell, as planned
        o = _last_register_row(rb['ops_register'], item.cell)
        if (list(o) if o else None) != rb['ops_row']:
            return (f'{item.cell} {item.stokes}: the production register {rb["ops_register"]} names '
                    f'{",".join(o) if o else "nothing"} as the cell\'s current row, not '
                    f'{",".join(rb["ops_row"] or []) or "nothing"} as when the rebase planned - REFUSING the publish (rebase again)')
    return None


def rebase_frames(attempt, cell, stokes, nights, label):
    """The archive check of a rebase (whose engine never writes the archive, P3_ARCHIVE_WRITE=0): every residual frame of the
    re-appended ``nights`` in the rebased ``attempt`` against the archive's copy (paths.PHASE3_ARCHIVE_ROOT/<LST>/<night>/
    paths.ARCHIVE_RUN/<scope>/<S>/deep/<PRODNAME>, where the chain's own appends wrote it), pixel for pixel: same HDUs, shapes,
    data types and values of every data array (a NaN equals a NaN). Read with ordinary reads (memmap=False). [(night, frame, archived frame,
    equal, detail)]; a night without a frame, a frame without a PRODNAME or an archive copy, counts as unequal."""
    import numpy as np
    from astropy.io import fits
    from exopipe.phase3.core.record import fits_primary_cards
    c = _cfg()
    lst, scope = cell.split('_', 1)
    sub = 'iresid' if stokes == 'I' else 'vresid'
    out = []
    for d in nights:
        frames = sorted(glob.glob(os.path.join(attempt, f'Run_{label}', sub, cell, f'{d}_{stokes}_redo_resid_*.fits')))
        if not frames:
            out.append((d, None, None, False, 'no frame of the night in the rebased attempt'))
        for p in frames:
            name = str(fits_primary_cards(p, continued=True).get('PRODNAME', '') or '')
            if not name:
                out.append((d, p, None, False, 'no PRODNAME'))
                continue
            dst = os.path.join(c.paths.PHASE3_ARCHIVE_ROOT, lst, d, c.paths.ARCHIVE_RUN, scope, stokes, 'deep',
                               name if name.endswith('.fits') else name + '.fits')
            if not os.path.isfile(dst):
                out.append((d, p, dst, False, 'no archived frame'))
                continue
            with fits.open(p, memmap=False) as ha, fits.open(dst, memmap=False) as hb:
                if len(ha) != len(hb):
                    out.append((d, p, dst, False, f'{len(ha)} HDUs, the archive {len(hb)}'))
                    continue
                why = ''
                for i, (x, y) in enumerate(zip(ha, hb)):
                    a, b = x.data, y.data
                    if a is None or b is None:
                        if (a is None) != (b is None):
                            why = f'HDU {i}: data in one only'
                            break
                        continue
                    if a.shape != b.shape or a.dtype != b.dtype:
                        why = f'HDU {i}: {a.shape} {a.dtype}, the archive {b.shape} {b.dtype}'
                        break
                    if a.tobytes() != b.tobytes():         # a NaN equals a NaN whatever its payload bits (PR #289 review)
                        ne = ~((a == b) | (np.isnan(a) & np.isnan(b))) if a.dtype.kind in 'fc' else a != b
                        if not np.count_nonzero(ne):
                            continue
                        dif = np.abs(a.astype(float) - b.astype(float))[ne]
                        why = (f'HDU {i}: {int(np.count_nonzero(ne))} of {a.size} pixel(s) differ (max |diff| '
                               f'{float(np.nanmax(dif)) if dif.size else 0.0:.3g})')
                        break
                out.append((d, p, dst, not why, why or f'{len(ha)} HDU(s) equal'))
    return out


REBASE_STAGES = ('detect', 'fit', 'verify', 'publish')    # the stages a rebase requires (run_rebase; preflight always runs)


def run_rebase(u, item, stages, ctx):
    """--rebase-adopted, one (cell, Stokes): plan the chain (rebase_chain, from the register of ctx['rebase_out']), then re-run
    its appends in order, each an 'incremental' step through preflight and stage_detect as the per-hour search runs it: the
    first onto the archived base (its overlay laid again; preflight's rebase_base_refusal in place of the superseded check),
    each later one onto the step before as published into a private root under the work tmp (stage_publish: the attempt as
    the register would have carried it; never registered, never under --out), each verified (stage_verify). The last step:
    the archive check (rebase_frames, every re-appended night: a frame not equal to its archived copy refuses - the archive
    is never written), then after_detect (fit, verify, publish once into --out, the register row; rebase_head_moved refuses
    the publish when the chain register's current attempt changed after planning). The caller holds the cell lock for the
    whole unit (the per-hour search takes the same one). The private steps go when the unit ends, published or
    refused (unless --deep-keep-work), a refused last step's staged attempt too. A stage list without every one of
    REBASE_STAGES, or search_fit.ON False, refuses before any step (PR #289 review: a publish never lacks its fitted positions
    or its content tests; cli.KEYED_GATE_KEYS refuses the same overrides under an allowance key). A step finding nothing to
    search, or a night of the chain excluded in data_decisions.csv since its append, refuses by name (never no-input)."""
    from exopipe.phase3.core.record import Refusal
    plan = rebase_chain(item.cell, item.stokes, ctx['rebase_out'], ctx['label'])
    n = len(plan['groups'])
    u.meta['rebase'] = rec = dict(register=plan['register'], current=plan['current'], base=plan['base'], overlay=plan['overlay'],
                                  groups=plan['groups'], chain=plan['chain'], steps=[])
    print(f'== {item.name}: {os.path.basename(plan["current"])} = {os.path.basename(plan["base"])} (adopted) + {n} append(s) '
          f'{" | ".join(",".join(g) for g in plan["groups"])} (register {plan["register"]})', flush=True)
    plan_only = ctx['dry_run'] or stages == ['preflight']
    lack = [s for s in REBASE_STAGES if s not in stages]
    if not plan_only and lack:                   # PR #289 review: never a publish without the fit and the content tests
        raise Refusal(f'--rebase-adopted runs every step through detect, fits and verifies the last one and publishes once: '
                      f'--stages {",".join(stages)} lacks {",".join(lack)}')
    if not plan_only and not _cfg().search_fit.ON:
        raise Refusal('--rebase-adopted fits the published attempt: search_fit.ON is False')
    inter = os.path.join(ctx['tmp'], 'rebase', f'{item.name}_{_utc_tag()}')    # the private steps (never registered)
    try:
        return _rebase_steps(u, item, stages, ctx, plan, rec, inter, plan_only)
    finally:                                      # the private steps go on every path, a refusal's too (--deep-keep-work keeps)
        if not plan_only and not ctx.get('keep_work'):
            shutil.rmtree(inter, ignore_errors=True)
            keep = rec['steps'][-1]['staged'] if rec.get('published') else None    # a published one's: hygiene's
            for p in dict.fromkeys([x['staged'] for x in rec['steps']] + [u.meta.get('attempt_staged')]):
                if p and p != keep:                   # every step's staged attempt, a failed last one's too (PR #289 review)
                    shutil.rmtree(p, ignore_errors=True)


def _rebase_steps(u, item, stages, ctx, plan, rec, inter, plan_only):
    """run_rebase's steps, in order (see there). A step's NoInput (preflight or stage_detect finding nothing to search) is a
    Refusal naming the step's nights: a rebase never ends as no-input midway, never publishes a chain without a night."""
    from exopipe.phase3.core.record import NoInput, Refusal
    n = len(plan['groups'])
    prev, f = plan['base'], None
    for k, nights in enumerate(plan['groups']):
        it = Item(item.cell, item.stokes, 'incremental', dates=nights, base=prev)
        it.rebase, it.step = plan, k
        if plan_only:
            if k == 0:
                f = preflight(it, ctx, u=u, fix=False)
                print_plan(it, f, stages, ctx)
            else:
                print(f'   step {k + 1}/{n}: nights {",".join(nights)} onto step {k}\'s attempt (preflight when it exists)',
                      flush=True)
            continue
        try:                                      # a step that finds nothing to search refuses the rebase (PR #289 review):
            f = preflight(it, ctx, u=u, fix=True)     # every night of the chain is appended again, or nothing is published
            for x in f['notes']:
                u.note(f'step {k + 1}: {x}')
            add_inputs(u, it, f)
            stage_detect(u, it, ctx, f)
        except NoInput as e:
            raise Refusal(f'{item.cell} {item.stokes}: --rebase-adopted step {k + 1} of {n} (night(s) {",".join(nights)}): '
                          f'{e} - REFUSING (a rebase never drops a night of the chain)') from None
        step = dict(nights=nights, base=prev, staged=f['attempt'], new_image_rows=f.get('new_image_rows'),
                    gates=[list(g) for g in f['gates']], engine_result=u.meta.get('engine_result'))
        rec['steps'].append(step)
        if k < n - 1:
            stage_verify(u, it, ctx, f, outputs_of(it, ctx, f), side_outputs(it, ctx, f))
            prev = step['published_privately'] = stage_publish(u, it, dict(ctx, out=inter), f)
            continue
        frames = rebase_frames(f['attempt'], item.cell, item.stokes, [d for g in plan['groups'] for d in g], ctx['label'])
        rec['archive_frames'] = [list(x) for x in frames]
        bad = [x for x in frames if not x[3]]
        u.check('search.rebase_frames_equal_archive', not bad, len(frames) - len(bad),
                f'{len(frames) - len(bad)} of {len(frames)} frame(s) of the re-appended nights equal their archived copy'
                + (f'; not: {[(x[0], os.path.basename(x[1] or ""), x[4]) for x in bad[:3]]}' if bad else ''))
        if bad:
            raise Refusal(f'{item.cell} {item.stokes}: {len(bad)} of {len(frames)} frame(s) of the re-appended nights are not '
                          f'their archived copy pixel for pixel ({bad[0][0]} {os.path.basename(bad[0][1] or "")}: '
                          f'{bad[0][4]}) - REFUSING (a rebase never writes the archive)')
        after_detect(u, it, ctx, f, stages)
        rec['published'] = u.meta.get('attempt')
    return f


# =====================================================================================================================
# config truth: engine literals, environment, comparison keys, production trees, pinned inputs
# =====================================================================================================================

def _norm(v):
    if isinstance(v, dict):
        return {str(k): _norm(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
    if isinstance(v, (list, tuple)):
        return [_norm(x) for x in v]
    if isinstance(v, (set, frozenset)):
        return sorted(_norm(x) for x in v)
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    return repr(v)


def engine_literals():
    """[(config key, config value, engine value, where)] for every config key whose value is hard-coded in the in-place engine
    (the draft's PROTECTED_KEYS engine literals). Imports the engine modules (lib/search/*), which also puts them into this
    process's code fingerprint, so --resume notices an engine edit."""
    from exopipe.phase3.lib.search import (deep_search as DS, search_i as SI, search_v as SV, veto as VT,
                                           identification as ID, candidates as CA, parent_curve_table as PCT, c50 as C50)
    from exopipe.phase3.core import legacy
    c = _cfg()
    sd, st, sf = c.search_detect, c.search_tables, c.search_fpgate
    try:
        v110_py = legacy.interpreter(sf.PYTHON)
    except Exception as e:
        v110_py = f'<{e}>'
    return [
        ('search_detect.I_MASK_FLOOR_DEG', sd.I_MASK_FLOOR_DEG, sd.ELEVATION_FLOOR_DEG,
         'deep_search.py:927 sets the I mask floor = the V floor (P3_DEEP_MIN_ELEVATION)'),
        ('search_detect.DETECTION_FLOOR_SIGMA[I]', sd.DETECTION_FLOOR_SIGMA['I'], SI.CONFIG['SIGMA_THRESHOLD'],
         'search_i.CONFIG[SIGMA_THRESHOLD]'),
        ('search_detect.V_BDSF_THRESH_PIX', sd.V_BDSF_THRESH_PIX, SV.CONFIG['CANDIDATE_SIGMA'], 'search_v.CONFIG[CANDIDATE_SIGMA]'),
        ('search_detect.I_BDSF_THRESH_PIX', sd.I_BDSF_THRESH_PIX, SI.CONFIG['BDSF_THRESH_PIX'], 'search_i.CONFIG[BDSF_THRESH_PIX]'),
        ('search_detect.I_BDSF_THRESH_ISL', sd.I_BDSF_THRESH_ISL, SI.CONFIG['BDSF_THRESH_ISL'], 'search_i.CONFIG[BDSF_THRESH_ISL]'),
        ('search_detect.LOCAL_SNR_ANNULUS_BEAMS', sd.LOCAL_SNR_ANNULUS_BEAMS,
         (SI.CONFIG['LOCAL_SNR_INNER_BEAMS'], SI.CONFIG['LOCAL_SNR_OUTER_BEAMS']), 'search_i.CONFIG[LOCAL_SNR_*_BEAMS]'),
        ('search_detect.LOCAL_SNR_MIN_PIX', sd.LOCAL_SNR_MIN_PIX, SI.CONFIG['LOCAL_SNR_MIN_PIX'], 'search_i.CONFIG[LOCAL_SNR_MIN_PIX]'),
        ('search_detect.MSTRUCT_K', sd.MSTRUCT_K, DS.SIGMA_MSTRUCT, 'deep_search.SIGMA_MSTRUCT'),
        ('search_detect.STRIATION_WINDOW_BEAMS', sd.STRIATION_WINDOW_BEAMS, DS.STRIATION_WINDOW_BEAMS,
         'deep_search.STRIATION_WINDOW_BEAMS'),
        ('search_detect.SIGMA_STACK_BUILD_MIN', sd.SIGMA_STACK_BUILD_MIN, ID.MIN_EPOCHS_SIGMA, 'identification.MIN_EPOCHS_SIGMA'),
        ('search_detect.VETO_SNR_GATE', sd.VETO_SNR_GATE, VT.SNR_GATE, 'veto.SNR_GATE'),
        ('search_detect.VETO_MASK_JY', sd.VETO_MASK_JY, VT.MASK_JY, 'veto.MASK_JY'),
        ('search_detect.VETO_ONSRC_JY', sd.VETO_ONSRC_JY, VT.ONSRC_JY, 'veto.ONSRC_JY'),
        ('search_detect.VETO_MASK_COEF_DEG', sd.VETO_MASK_COEF_DEG, VT.MASK_COEF_DEG, 'veto.MASK_COEF_DEG'),
        ('search_detect.VETO_ATEAM_JY', sd.VETO_ATEAM_JY, VT.ATEAM_JY, 'veto.ATEAM_JY'),
        ('search_detect.VETO_ATEAM_RADIUS_DEG', sd.VETO_ATEAM_RADIUS_DEG, VT.ATEAM_RADIUS_DEG, 'veto.ATEAM_RADIUS_DEG'),
        ('search_detect.VETO_BILOBE', sd.VETO_BILOBE,
         dict(SEP_HI=VT.SEP_HI, LESSER_SIG=VT.LESSER_SIG, LESSER_RATIO=VT.LESSER_RATIO, NEG_SIG=VT.NEG_SIG,
              PA_RAD_BEAM=VT.PA_RAD_BEAM, PA_TOL=VT.PA_TOL), 'veto.SEP_HI ... PA_TOL'),
        ('search_detect.SIZE_FLAG_BEAMS', sd.SIZE_FLAG_BEAMS, DS.SIZE_FLAG_BEAMS, 'deep_search.SIZE_FLAG_BEAMS'),
        ('search_detect.AXIS_FLAG', sd.AXIS_FLAG, DS.AXIS_FLAG, 'deep_search.AXIS_FLAG'),
        ('search_detect.SIZE_SNR_GATE', sd.SIZE_SNR_GATE, DS.SIZE_SNR_GATE, 'deep_search.SIZE_SNR_GATE'),
        ('search_detect.JUPITER_VETO_DEG', sd.JUPITER_VETO_DEG, DS.JUPITER_VETO_DEG, 'deep_search.JUPITER_VETO_DEG'),
        ('search_detect.MOON_VETO_DEG', sd.MOON_VETO_DEG, DS.MOON_VETO_DEG, 'deep_search.MOON_VETO_DEG'),
        ('search_detect.ATEAM_VETO_DEG', sd.ATEAM_VETO_DEG, {'V': DS.ATEAM_VETO_DEG_V, 'I': DS.ATEAM_VETO_DEG_I},
         'deep_search.ATEAM_VETO_DEG_V / _I'),
        ('search_detect.ROWLINE_MIN', sd.ROWLINE_MIN, DS.ROWLINE_MIN, 'deep_search.ROWLINE_MIN'),
        ('search_detect.MAX_V_PER_EPOCH', sd.MAX_V_PER_EPOCH, DS.MAX_V_PER_EPOCH, 'deep_search.MAX_V_PER_EPOCH'),
        ('search_detect.REPEAT_MATCH_ARCMIN', sd.REPEAT_MATCH_ARCMIN, CA.REPEAT_MATCH_ARCMIN, 'candidates.REPEAT_MATCH_ARCMIN'),
        ('search_detect.C50_TABLE', sd.C50_TABLE, C50.MEASURED_FILE, 'c50.MEASURED_FILE'),
        ('search_tables.DEEP_V_FAINT_S', st.DEEP_V_FAINT_S, PCT.DEEP_V_FAINT_S, 'parent_curve_table.DEEP_V_FAINT_S'),
        ('search_tables.XM_EXEMPT_SAMPLES', tuple(st.XM_EXEMPT_SAMPLES), tuple(sorted(PCT.XM_EXEMPT_SAMPLES)),
         'parent_curve_table.XM_EXEMPT_SAMPLES'),
        ('search_tables.XM_EXEMPT_MAX_S', st.XM_EXEMPT_MAX_S, PCT.XM_EXEMPT_MAX_S, 'parent_curve_table.XM_EXEMPT_MAX_S'),
        ('search_tables.XM_SAMPLES_DIR', st.XM_SAMPLES_DIR, PCT._XM_DIR, 'parent_curve_table._XM_DIR'),
        ('search_fpgate.WRAPPER', sf.WRAPPER, DS._V110_WRAP, 'deep_search._V110_WRAP'),
        ('search_fpgate.PYTHON', v110_py, DS._V110_PY, 'deep_search._V110_PY (site PYTHON[search_fpgate.PYTHON])'),
    ] + [(k, a, _src_value(DS, pat, cast), f'deep_search.py source /{pat}/') for k, a, pat, cast in (
        ('search_detect.MSTRUCT_WINDOW_BEAMS', sd.MSTRUCT_WINDOW_BEAMS, r'def _master_structure_map\(vm, bpix, win_beams=([0-9.]+)', float),
        ('search_detect.GARBAGE_PIXEL_JY', sd.GARBAGE_PIXEL_JY, r'a\[np\.abs\(a\) > ([0-9.eE+-]+)\] = 0\.0', float),
        ('search_detect.EMPIRICAL_BEAM_FALLBACK_PX', sd.EMPIRICAL_BEAM_FALLBACK_PX, r'em = ([0-9.]+); en = [0-9.]+', float),
        ('search_detect.DURATION_FALLBACK_S', sd.DURATION_FALLBACK_S, r"600\.0 if cadence == '10min' else ([0-9.]+)\)\)", float),
        ('search_detect.CENTRAL_RMS_HALF_PX', sd.CENTRAL_RMS_HALF_PX, r'_halfI = min\(([0-9]+), _hI // 4', int),
        ('search_detect.PB_FLOOR', sd.PB_FLOOR, r'np\.where\(_pb > ([0-9.]+), _pb, np\.nan\)', float),
        ('search_detect.DETECTION_FLOOR_SIGMA[V]', sd.DETECTION_FLOOR_SIGMA['V'],
         r'run_identification_v\(rV, master_I, hdr, beam, None, sigma_thresh=([0-9.]+)', float),
        ('search_detect.EXTRACTION_FAILURE', sd.EXTRACTION_FAILURE, r"_xrefuse = cadence in \('deep', '(10min)'\)",
         lambda x: 'refuse' if x == '10min' else x),
        ('search_tables.MID_HOUR_LAT_DEG', st.MID_HOUR_LAT_DEG, r'lat = np\.radians\(([0-9.]+)\)', float),
        ('search_tables.MID_HOUR_OFFSET_H', st.MID_HOUR_OFFSET_H, r'int\(lst\[:-1\]\) \+ ([0-9.]+)\)', float))]


def _src_value(mod, pattern, cast):
    """The value an inline literal of `mod`'s source has: the first match of `pattern` (one group), cast; '<absent>' when the
    pattern no longer matches (the engine changed: the config must be re-checked)."""
    import inspect
    m = re.search(pattern, inspect.getsource(mod))
    return cast(m.group(1)) if m else '<absent>'


def literal_mismatches():
    return [(k, a, b, w) for k, a, b, w in engine_literals() if _norm(a) != _norm(b)]


_COMPARISON = (('search_inputs.ALLOW_OLD_MASTERS', False), ('search_detect.BEAM_GATE_ON', True),
               ('search_detect.STRIATION_OFF_BATTERY', False), ('search_detect.SIGMA_STACK_REMOVES', False),
               ('search_detect.GATE_LEDGER_ONLY', False), ('search_detect.STREAMING', True), ('search_fpgate.ON', True),
               ('search_fpgate.REMOVES', ('FP',)), ('search_detect.REFINE_X2', True))


def comparison_deviations():
    c = _cfg()
    return [(k, c.get(k)) for k, prod in _COMPARISON if _norm(c.get(k)) != _norm(prod)]


def flow_gpu_env(cfg=None):
    """{'CUDA_VISIBLE_DEVICES': <the first GPU of this host in the site file's GPU_IDS>}: the one card of the engine child's x2 flow
    batch (align_images.py). JAX opens a context on every card it sees and computes on the first: without a name a batch on card 0
    held 160 MiB of card 1 for as long as it ran, a card that another job may have (lwacalim07, 2026-12-26). {} on a host for which
    the site names no GPU (the batch is refused there before the engine starts), and for a caller that names the card itself."""
    ids = (getattr((cfg or _cfg()).site, 'GPU_IDS', None) or {}).get(_host())
    return {'CUDA_VISIBLE_DEVICES': str(ids[0])} if ids and not os.environ.get('CUDA_VISIBLE_DEVICES') else {}


def engine_env(cell_root_parent, attempt, flow_root, label, archive_root, tmpdir, pred_roots=None, archive_record=None,
               archive_write=None, stokes='IV', base_run=None):
    """The engine child's environment (spec 7.3), built from config. core.legacy.run clears every inherited P3_* first; COMPARISON
    keys at their production values set nothing (their variables stay unset, as in the fleet). ``pred_roots``: where the
    engine finds the frame each archive copy supersedes (P3_ARCHIVE_PREDECESSOR_ROOTS; archive_predecessor_roots);
    ``archive_record``: where it records each archive frame with the frame it superseded, as used (P3_ARCHIVE_RECORD);
    ``archive_write``: the run's archive_write(ctx) (None: search_inputs.ARCHIVE_WRITE) - False sets P3_ARCHIVE_WRITE=0;
    ``stokes``: the child's, which names the size rule's product (size_rule.product); ``base_run``: the run directory an append
    extends (size_rule.append_product)."""
    from exopipe.phase3.core import legacy
    from exopipe.phase3.core.record import Refusal
    c = _cfg()
    sd, si, st, sf = c.search_detect, c.search_inputs, c.search_tables, c.search_fpgate
    env = {'P3_COADD_ROOT': cell_root_parent, 'P3_FLOW_ROOT': flow_root, 'P3_STAGING_ROOT': attempt,
           'P3_IRESID_ROOT': f'{attempt}/Run_{label}/iresid', 'P3_VRESID_ROOT': f'{attempt}/Run_{label}/vresid',
           'P3_MASTER_GEN': si.MASTER_GEN, 'P3_ARCHIVE_RUN': c.paths.ARCHIVE_RUN, 'P3_ARCHIVE_ROOT': archive_root,
           'P3_TABLE_ELEV': '1' if st.TABLE_ELEV else '0',
           'P3_TABLE_ELEV_BANDS': ','.join(f'{float(lo):g}-{float(hi):g}' for lo, hi in st.ELEV_BANDS_DEG),
           'P3_TABLE_XM_EXEMPT': '1' if st.XM_EXEMPT_ON else '0',
           'P3_DEEP_MIN_ELEVATION': repr(float(sd.ELEVATION_FLOOR_DEG)), 'P3_DEEP_MIN_EPOCHS': str(int(sd.MIN_EPOCHS)),
           'P3_MIN_EPOCHS': str(int(sd.SIGMA_STACK_MIN_EPOCHS)), 'P3_SIZE_FLOOR_BEAMS': repr(float(sd.SIZE_FLOOR_BEAMS)),
           'P3_AXIS_REMOVE': repr(float(sd.AXIS_REMOVE)), 'P3_SANITY_I_X': repr(float(sd.SANITY_X)),
           'P3_SEARCH_TIER_RATIO': repr(float(sd.SEARCH_TIER_RATIO)), 'P3_WIDEBAND_MEMBER_ADMISSION': '1' if sd.WIDEBAND_MEMBER_ADMISSION else '0',
           'P3_BEAM_GATE_RATIO': repr(float(sd.BEAM_GATE_RATIO)),
           'P3_SANITY_MIN_NIGHTS': str(int(sd.SANITY_MIN_NIGHTS)), 'P3_SEARCH_TIER_MIN': str(int(sd.SEARCH_TIER_MIN)),
           'P3_BEAM_GATE_MIN_NIGHTS': str(int(sd.BEAM_GATE_MIN_NIGHTS)),
           'P3_V110_TIMEOUT': str(int(sf.TIMEOUT_S)), 'DEEP_NPROC_RESID': str(int(sd.NPROC_RESID)),
           'DEEP_SEARCH_THREADS': str(int(sd.SEARCH_THREADS)), 'DEEP_IDENT_PROCS': str(int(sd.IDENT_PROCS)),   # speed only
           'DEEP_XLA_MEMFRAC': repr(float(sd.FLOW_XLA_MEM_FRACTION)), 'P3_FLOW_PYTHON': legacy.interpreter(sd.FLOW_PYTHON),
           'P3_FLOW_LOCK': sd.FLOW_LOCK, 'TMPDIR': tmpdir, 'PYTHONUNBUFFERED': '1',
           'PYTHONPATH': _PKG_ROOT + (os.pathsep + os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else '')}
    env.update(flow_gpu_env(c))                                                    # one card for the x2 flow batch
    env['EXOPIPE3_EPHEMERIS_TIME'] = ephemeris_time(sd.EPHEMERIS_TIME, 'search_detect.EPHEMERIS_TIME')   # WAVE2 B-30
    from exopipe.phase3.lib.masters import admit as _AD
    from exopipe.phase3.lib.search import admitted as _ADS
    env[_ADS.POLICY_ENV] = _AD.admitted_policy(c.masters_admit.ADMITTED_NIGHTS)    # D-ADMIT: how the engine reads admitted nights
    try:                                                                           # the 18 MHz carve-out of the engine's membership
        env[_ADS.MASTER_18_ENV] = _ADS.step_held_18(sd.MASTER_HELD_18MHZ)        # gate: the step's config value, as its preflight's
    except RuntimeError as e:                                                      # (an inherited variable that differs refuses)
        raise Refusal(str(e))
    from exopipe.phase3.lib.search import removal_rules as _RR
    try:                                                                           # B-02: the search's removal rules (step 3a)
        env[_RR.RULES_ENV] = _RR.search_rules(sd.REMOVAL_RULES)
    except RuntimeError as e:
        from exopipe.phase3.core.record import Refusal
        raise Refusal(str(e))
    env[_RR.AUDIT_ENV] = c.search_tables.SOLAR_AUDIT                               # B-02: the daytime gate's solar audit (G2 pin)
    env.update(size_rule_env(stokes, base_run))                                    # the size / axis rule, checked (R-GREGG-20261022-...)
    env[_RR.ELEV_EPOCH_ENV] = c.catalog_conform.DEEP_ELEV_EPOCH                    # B-02 step 3b: the floor's time, as the check's
    if env[_RR.ELEV_EPOCH_ENV] not in _RR.ELEV_EPOCHS:                             # refused here, not after the child's residuals
        raise Refusal(f'catalog_conform.DEEP_ELEV_EPOCH {env[_RR.ELEV_EPOCH_ENV]!r} is not one of {_RR.ELEV_EPOCHS} - REFUSING')
    env[_RR.ELEV_FUNCTION_ENV] = c.catalog_conform.DEEP_ELEV_FUNCTION              # the floor's function: exact AltAz or the
    if env[_RR.ELEV_FUNCTION_ENV] not in _RR.ELEV_FUNCTIONS:                       # formula (R-GREGG-20261219-ELEVATION-EXACT-...)
        raise Refusal(f'catalog_conform.DEEP_ELEV_FUNCTION {env[_RR.ELEV_FUNCTION_ENV]!r} is not one of {_RR.ELEV_FUNCTIONS} - '
                      f'REFUSING')
    if env[_RR.RULES_ENV] == 'once-in-search' and float(sd.ELEVATION_FLOOR_DEG) != float(c.catalog_conform.DEEP_ELEV_FLOOR_DEG):
        raise Refusal(f'search_detect.ELEVATION_FLOOR_DEG {sd.ELEVATION_FLOOR_DEG} (the detection masks) != catalog_conform.'   # B-02:
                      f'DEEP_ELEV_FLOOR_DEG {c.catalog_conform.DEEP_ELEV_FLOOR_DEG} (the search\'s floor per detection and the '   # one
                      f'check\'s): under the B-02 rules they are one floor - REFUSING')                                          # floor
    if not (si.ARCHIVE_WRITE if archive_write is None else archive_write):
        env['P3_ARCHIVE_WRITE'] = '0'
    else:                                              # WAVE2 ARCHIVE-HEADER (decisions (3b), (7), 2026-11-27)
        if pred_roots:
            env['P3_ARCHIVE_PREDECESSOR_ROOTS'] = os.pathsep.join(pred_roots)
        if archive_record:
            env['P3_ARCHIVE_RECORD'] = archive_record
    if not sd.REFINE_X2:
        env['P3_REFINE_OFF'] = '1'
    if st.EXTRA_TABLES:
        env['P3_TABLE_EXTRA'] = st.EXTRA_TABLES
    if si.ALLOW_OLD_MASTERS:
        env['P3_ALLOW_OLD_MASTERS'] = '1'
    if not sd.BEAM_GATE_ON:
        env['P3_BEAM_GATE_OFF'] = '1'
    if sd.STRIATION_OFF_BATTERY:
        env['P3_STRIATION_OFF'] = '1'
    if sd.SIGMA_STACK_REMOVES:
        env['P3_SSTACK_REMOVES'] = '1'
    if sd.GATE_LEDGER_ONLY:
        env['P3_GATE_LEDGER_ONLY'] = '1'
    if not sd.STREAMING:
        env['P3_STREAM_RESID'] = '0'
    if not sf.ON:
        env['P3_V110_OFF'] = '1'
    rem = set(sf.REMOVES)
    if rem == {'FP', 'marginal'}:
        env['P3_V110_READING'] = 'marginal'
    elif rem != {'FP'}:
        raise Refusal(f"search_fpgate.REMOVES = {sf.REMOVES!r}: the engine can remove ('FP',) (production) or ('FP', 'marginal') "
                      f"(P3_V110_READING=marginal) only")
    return env


def production_tree(path):
    """The production root or tree holding `path` (paths.PRODUCTION_ROOTS + search_run.PRODUCTION_TREES), or None."""
    c = _cfg()
    real = os.path.realpath(path)
    for r in tuple(c.paths.PRODUCTION_ROOTS) + tuple(c.search_run.PRODUCTION_TREES):
        rr = os.path.realpath(r)
        if real == rr or real.startswith(rr.rstrip('/') + '/'):
            return r
    return None


def gate_g3(out, archive=True):
    """Gate G3, the write roots of a run into ``out``: 'production' (the production work, attempt and archive roots:
    search_run.PRODUCTION_WORK_ROOT, PRODUCTION_ATTEMPT_ROOT, paths.PHASE3_ARCHIVE_ROOT) or 'scratch' (the run's own work
    root and <out>/archive_mirror). While paths.PRODUCTION_WRITES is False a --out under a production tree is refused - unless
    the run's own allowance key opens it (CFG.run_writes_allowed: a per-hour chain step's key in
    paths.PRODUCTION_WRITES_ALLOWED; R-GREGG-20261214-PERHOUR-SIZE-RULE-EXTENSION-AND-PUBLISH-ALLOWANCE-APPROVED), and then
    every production root of the search must be open to it too (never a production --out with scratch attempts, never a
    silent fallback). No key: the flag alone, as before. The archive comes with the records directory of its frame
    quarantine: a run that may replace an archived frame must be able to quarantine it first. ``archive`` False (a run whose
    engine never writes the archive: archive_write, --rebase-adopted): neither is one of the roots its key must open."""
    from exopipe.phase3.core.record import Refusal
    from exopipe.phase3.lib.archive import quarantine as Q
    c = _cfg()
    if c.paths.PRODUCTION_WRITES:
        return 'production'
    hit = production_tree(out)
    if not hit:
        return 'scratch'
    if not c.run_writes_allowed(out):
        raise Refusal(f'--out {out} is under the production tree {hit}, paths.PRODUCTION_WRITES is False and '
                      f'paths.PRODUCTION_WRITES_ALLOWED does not open it to {c.allow_key!r} (gate G3); pass --out to your '
                      f'own root')
    real = os.path.realpath(out)
    for r in (c.paths.PHASE3_ARCHIVE_ROOT, Q.records_root()):          # open to the key for the frames and their quarantine only
        if (real + '/').startswith(os.path.realpath(r).rstrip('/') + '/'):
            raise Refusal(f'gate G3: --out {out} is under {r}, which holds archived frames or the records of their quarantine, '
                          f'never the output root of a run')
    roots = (c.search_run.PRODUCTION_WORK_ROOT, c.search_run.PRODUCTION_ATTEMPT_ROOT) + (
        (c.paths.PHASE3_ARCHIVE_ROOT, Q.records_root()) if archive else ())
    shut = [r for r in roots if not c.run_writes_allowed(r)]
    if shut:
        raise Refusal(f'gate G3: --out {out} is open to the allowance key {c.allow_key!r} but the production root(s) '
                      f'{", ".join(shut)} of the search are not (paths.PRODUCTION_WRITES_ALLOWED)')
    return 'production'


def md5_file(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


ADOPT_STAGE = 'exopipe3 search --tier deep --stages adopt'     # option B: the stage that writes an archived attempt's overlay


def base_rules_refusal(base_attempt, rules, overlay=None):
    """B-02: one attempt, one set of removal rules, of one version - None when an append under ``rules`` may extend
    ``base_attempt``, else the refusal's words (an attempt without the step's record counts as 'production', an unreadable
    record refuses: removal_rules.attempt_rules). Option B (R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED): a base whose
    record is {'adopted', RULES_VERSION} - or an archived production attempt with its adoption ``overlay`` (adopt_overlay), which
    then counts as adopted - takes an append under {'once-in-search', RULES_VERSION} only; any other pair refuses. A production
    base without an overlay refuses naming both routes: adopt it (the adopt stage, option B step 2), or re-search the cell
    (--fresh) when its adoption refuses; an adopted base at another rules version refuses - a rules-version bump needs a new
    adoption design or a whole-cell re-search (an overlay is keyed by its archived attempt and written once)."""
    from exopipe.phase3.lib.search import removal_rules as RR
    name = os.path.basename(base_attempt.rstrip('/'))
    try:
        have = RR.attempt_rules(base_attempt)
        if overlay is not None:
            if have != {'rules': 'production', 'version': None}:
                return (f'{name} has its own rules record ({have["rules"]!r}, version {have["version"]}) and an adoption overlay '
                        f'{overlay}: an overlay adopts an archived production attempt only - REFUSING')
            have = RR.attempt_rules(overlay)
            if have['rules'] != 'adopted':
                return f'the adoption overlay {overlay} of {name} records {have["rules"]!r}, not \'adopted\' - REFUSING'
    except RuntimeError as e:
        return str(e)
    want = RR.rules_record(rules)
    if have == want:
        return None
    if have['rules'] == 'adopted':
        if want['rules'] != 'once-in-search':
            return (f'{name} is adopted (its nights judged by the catalog under the rules {have["version"]}); an append under '
                    f'{want["rules"]!r} would mix the rules in one attempt - the nights appended to an adopted attempt are '
                    f'searched under search_detect.REMOVAL_RULES once-in-search only')
        if have['version'] == want['version']:
            return None                                   # the one pair option B adds
        return (f'{name} was adopted at the rules version {have["version"]}; an append under {want["rules"]!r} (version '
                f'{want["version"]}) would judge one attempt by two versions - a rules-version bump needs a new adoption design '
                f'(an overlay is keyed by its archived attempt and written once: it is never re-adopted in place) or a '
                f'whole-cell re-search (--fresh)')
    if have['rules'] == 'production' and want['rules'] == 'once-in-search':
        c = _cfg()
        return (f'{name} was searched under production\'s rules and has no adoption overlay '
                f'({os.path.join(c.search_run.ADOPT_ROOT, name)}); an append under {want["rules"]!r} (version '
                f'{want["version"]}) would mix the rules in one attempt - adopt it ({ADOPT_STAGE}, option B step 2: a '
                f'published attempt is adopted, not re-searched), or, when its adoption refuses, re-search the cell (--fresh)')
    # the --set advice only when it can succeed: this code, under the base's rules, writes exactly the base's record
    fits = have['rules'] != want['rules'] and have == RR.rules_record(have['rules'])
    return (f'{name} was searched under search_detect.REMOVAL_RULES {have["rules"]!r} '
            f'(version {have["version"]}); an append under {want["rules"]!r} (version {want["version"]}) would mix the rules in '
            f'one attempt - ' + (f'run it with --set search_detect.REMOVAL_RULES={have["rules"]}, or ' if fits else '')
            + 're-search the cell (--fresh)')


def adopt_overlay(base_attempt):
    """Option B: the adoption overlay of an archived attempt - (overlay directory, None); (None, None) when there is none at
    search_run.ADOPT_ROOT/<attempt name>; (None, the refusal's words) when one is there and is not this attempt's as adopted:
    the overlay is a directory (not a link), its adoption.json (removal_rules.read_adoption) names exactly this archived
    attempt and this overlay, every overlay file is as adopted (removal_rules.overlay_mismatches: written once, never
    rewritten), and the archived attempt's record files are as adopted (removal_rules.adoption_mismatches - the archive is
    never written; checked again before the copy, stage_detect). Read only."""
    from exopipe.phase3.lib.search import removal_rules as RR
    name = os.path.basename(base_attempt.rstrip('/'))
    ov = os.path.join(_cfg().search_run.ADOPT_ROOT, name)
    if not os.path.lexists(ov):
        return None, None
    if os.path.islink(ov) or not os.path.isdir(ov):
        return None, f'the adoption overlay {ov} of {name} is a symbolic link or not a directory - REFUSING'
    try:
        ad = RR.read_adoption(ov)
    except RuntimeError as e:
        return None, str(e)
    if os.path.realpath(ad['archived_attempt']) != os.path.realpath(base_attempt):
        return None, (f'the adoption overlay {ov} names the archived attempt {ad["archived_attempt"]}, not {base_attempt} - '
                      f'REFUSING (an overlay adopts exactly one attempt)')
    if os.path.realpath(ad['overlay']) != os.path.realpath(ov):
        return None, f'the adoption overlay {ov} records its overlay as {ad["overlay"]} - REFUSING'
    bad = RR.overlay_mismatches(ad, ov)
    if bad:
        return None, (f'the adoption overlay {ov} differs from its {RR.ADOPTION_RECORD} on {len(bad)} file(s): '
                      + '; '.join(bad[:3]) + ' - REFUSING (an overlay is written once, never rewritten)')
    bad = RR.adoption_mismatches(ad, base_attempt)
    if bad:
        return None, (f'the archived attempt {base_attempt} differs from its adoption ({ov}/{RR.ADOPTION_RECORD}) on '
                      f'{len(bad)} record file(s): ' + '; '.join(bad[:3]) + ' - REFUSING (an archived attempt is never '
                      'written: find what changed it; its overlay is written once and is never re-adopted in place - the '
                      'way on is a whole-cell re-search, --fresh)')
    return ov, None


def overlay_allowed(label, cell):
    """The paths (relative) an adoption overlay may hold - the design's list (OPTION_B_DEEP_ADOPT_DESIGN_DRAFT_20261214 (b)):
    RULES_RECORD, ADOPTION_RECORD and REPRODUCTION_RECORD at its top; FRAME_NOISE, gate_population.FILE and TABLE_PULSAR in
    transients/Run_<label>/; refusals/<cell>_datadecisions_excluded.csv there. Every one is carried by stage_publish."""
    from exopipe.phase3.lib.search import gate_population as GP, removal_rules as RR
    rd = os.path.join('transients', f'Run_{label}')
    return ({RR.RULES_RECORD, RR.ADOPTION_RECORD, RR.REPRODUCTION_RECORD}
            | {os.path.join(rd, n) for n in (RR.FRAME_NOISE, GP.FILE, RR.TABLE_PULSAR)}
            | {os.path.join(rd, 'refusals', f'{cell}_datadecisions_excluded.csv')})


def lay_overlay(overlay, attempt, label, cell, archived):
    """Option B, the first append onto the adopted archived attempt ``archived``: lay the overlay's files into its staged copy
    ``attempt`` at their own paths (overlay_allowed). adoption.json is read again here and must name exactly ``archived`` and
    ``overlay``; the overlay must be as adopted (removal_rules.overlay_mismatches), hold only overlay_allowed's paths, none of
    them already in the copy (an overlay never replaces a record of the archived attempt) and none under a linked directory;
    the copy's archived records are compared with adoption.json's sha1s before laying (laying never replaces one of them, so
    the comparison holds after it). Each laid file is then compared with the sha1 adoption.json recorded for it - never with
    the overlay's current bytes, which could have changed since the checks - and the laid adoption.json must be the record
    read here. Every row of a laid refusal file must carry exactly the archived attempt's newest search tag, computed the
    engine's way over the copy's refusal files before laying (gate_population.newest_search_tag; deep_search reads it as an
    append's base tag): a newer tag would hide the archive's own refusal rows from the carry (gate_population.carried_refusals),
    an older one is not the attempt's current refusals. With no refusal row in the archived attempt (no newest tag), the rows
    carry exactly the archived directory's own tag (<cell>_<S>_<tag>: adopt.refusal_row_tag, the refactor chat's step 2
    contract (1), 2026-12-14). Refuses (record.Refusal) on any of these. Returns the laid paths (relative). The overlay and
    the archived attempt are only read."""
    import csv as _csv
    from exopipe.phase3.core.record import Refusal
    from exopipe.phase3.lib.search import gate_population as GP, removal_rules as RR
    ad = RR.read_adoption(overlay)                # read again: the record laid is the record checked here, not preflight's
    if (os.path.realpath(ad['archived_attempt']) != os.path.realpath(archived)
            or os.path.realpath(ad['overlay']) != os.path.realpath(overlay)):
        raise Refusal(f'the adoption overlay {overlay} names the archived attempt {ad["archived_attempt"]} and the overlay '
                      f'{ad["overlay"]}, not {archived} and {overlay} - REFUSING (an overlay adopts exactly one attempt)')
    bad = RR.overlay_mismatches(ad, overlay)
    if bad:
        raise Refusal(f'the adoption overlay {overlay} differs from its {RR.ADOPTION_RECORD}: ' + '; '.join(bad[:3])
                      + ' - REFUSING (an overlay is written once, never rewritten)')
    rels = RR.overlay_files(overlay)
    allowed = overlay_allowed(label, cell)
    out = sorted(set(rels) - allowed)
    if out:
        raise Refusal(f'the adoption overlay {overlay} holds {out[:3]}, not among the files an overlay may hold '
                      f'({sorted(allowed)}) - REFUSING')
    have = [r for r in rels if os.path.lexists(os.path.join(attempt, r))]
    if have:
        raise Refusal(f'the archived attempt copied into {attempt} already holds {have[:3]} of its adoption overlay {overlay} - '
                      f'REFUSING (an overlay never replaces a record of the archived attempt)')
    linked = sorted({os.path.join(attempt, *r.split(os.sep)[:i]) for r in rels for i in range(1, r.count(os.sep) + 1)
                     if os.path.islink(os.path.join(attempt, *r.split(os.sep)[:i]))})
    if linked:                                  # a laid file would be written through the link, into what it points to
        raise Refusal(f'{len(linked)} director(ies) of the staged copy {attempt} are symbolic links: {linked[:3]} - REFUSING '
                      f'(the overlay would be laid through them, into the archived attempt)')
    bad = RR.adoption_mismatches(ad, attempt)
    if bad:
        raise Refusal(f'the copy {attempt} of the archived attempt {ad["archived_attempt"]} differs from its adoption on '
                      f'{len(bad)} record file(s): ' + '; '.join(bad[:3]) + ' - REFUSING')
    refdir = os.path.join(attempt, 'transients', f'Run_{label}', 'refusals')
    want_tag = GP.newest_search_tag(refdir, cell)   # the archived attempt's current refusals (the copy, as adopted)
    no_rows = want_tag is None                      # none: the archived directory's own tag (adopt.refusal_row_tag)
    if no_rows:
        _m = re.search(r'_(\d{8}T\d{6})$', os.path.basename(archived.rstrip('/')))
        want_tag = _m.group(1) if _m else None
    for r in rels:
        dst = os.path.join(attempt, r)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(os.path.join(overlay, r), dst)
    diff = []
    for r in rels:
        p = os.path.join(attempt, r)
        if os.path.islink(p):
            diff.append(f'{r}: a symbolic link')
        elif r == RR.ADOPTION_RECORD:
            try:
                same = RR.read_adoption(attempt) == ad
            except RuntimeError:
                same = False
            if not same:
                diff.append(f'{r}: not the adoption record read at the lay')
        elif RR.file_sha1(p) != ad['overlay_sha1'][r]:
            diff.append(f'{r}: sha1 {RR.file_sha1(p)} != {ad["overlay_sha1"][r]} recorded in {RR.ADOPTION_RECORD}')
    if diff:
        raise Refusal(f'{len(diff)} file(s) laid from the adoption overlay {overlay} into {attempt} are not as adopted: '
                      + '; '.join(diff[:3]) + ' - REFUSING')
    for r in rels:
        if os.path.dirname(r) != os.path.relpath(refdir, attempt):
            continue
        gate = os.path.basename(r)[len(cell) + 1:-len('_excluded.csv')]
        with open(os.path.join(attempt, r), newline='') as fh:
            rows = [x for x in _csv.reader(fh) if x]
        wrong = set()
        for x in rows:
            if len(x) < 2 or x[0] + '_' + x[1] != cell:
                wrong.add(f'a row of another cell ({",".join(x[:2])})')
            elif want_tag is None or GP.refusal_tag(gate, x) != want_tag:
                wrong.add(GP.refusal_tag(gate, x))
        wrong = sorted(wrong)
        if wrong:
            raise Refusal(f'{r} of the adoption overlay {overlay}: row tag(s) {wrong[:3]}, the archived attempt\'s '
                          f'newest search tag is {want_tag} (gate_population.newest_search_tag over its refusal files) - '
                          f'REFUSING (an overlay refusal row carries exactly that tag: a newer one would hide the archive\'s '
                          f'own refusal rows from the append\'s carry, an older one is not its current refusals'
                          + ('; the archived attempt has no refusal row and its directory name no tag, so no tag is right'
                             if want_tag is None else '; the archived attempt has no refusal row: its directory\'s own tag'
                             if no_rows else '') + ')')
    return rels


APPEND_RECORDS = ('master_catalog.csv', 'v_deep_ledger.csv', 'v_deep_images.csv', 'search_table_record.csv', 'frame_noise.csv',
                  'table_pulsar_decisions.csv', 'gate_population.csv')   # in transients/Run_<label>/: what the engine appends to


def append_links(attempt, label, item):
    """The paths of a staged append ``attempt`` that are symbolic links where the engine or this step write - a link there
    would write through into the attempt it was copied from (option B: into the archive). Checked: every component of the
    paths of the records the engine appends to (APPEND_RECORDS, each refusals/ and sigstack/ file), of the directories it
    writes new files in (refusals, sigstack, candidates, the residual frames' Run_<label>/<iresid|vresid>/<cell>/), and of
    the attempt's own files this step and the engine write (the rules and adoption records, the cell log, its base copy
    (shutil.copy2) and the append's log (core/legacy.run appends to it), the archive record, the PB-missing record). [] =
    none."""
    from exopipe.phase3.lib.search import removal_rules as RR
    rd = os.path.join('transients', f'Run_{label}')
    rels = [os.path.join(rd, n) for n in APPEND_RECORDS + ('refusals', 'sigstack', 'candidates')]
    rels += [os.path.join(f'Run_{label}', s, item.cell) for s in ('iresid', 'vresid')]
    rels += [RR.RULES_RECORD, RR.ADOPTION_RECORD, RR.REPRODUCTION_RECORD, f'{item.cell}.log', f'{item.cell}.base.log',
             f'{item.cell}.inc.log', ARCHIVE_RECORD, f'pbcorr_missing_{item.lst}_{item.scope}.csv']
    for sub in ('refusals', 'sigstack'):
        rels += [os.path.relpath(p, attempt) for p in sorted(glob.glob(os.path.join(attempt, rd, sub, '*')))]
    hit = set()
    for r in rels:
        parts = r.split(os.sep)
        for i in range(1, len(parts) + 1):
            p = os.path.join(attempt, *parts[:i])
            if os.path.islink(p):
                hit.add(p)
    return sorted(hit)


def size_rule_frames():
    """This deep search's imaging configuration, in the keys of search_detect.SIZE_ENVELOPE_FRAMES (size_rule.check_frames)."""
    c = _cfg()
    return {'MASTER_GEN': c.search_inputs.MASTER_GEN, 'REFINE_X2': bool(c.search_detect.REFINE_X2)}


def size_rule_env(stokes='IV', base_run=None):
    """The engine child's environment for the size / axis rule (R-GREGG-20261022-ALL-APPROVED-SIZE-GATE-READMISSION-SUBAGENTS):
    search_detect.SIZE_RULE with, under 'envelope', the product of ``stokes`` checked (pinned md5, every band class), the floors
    (SIZE_FLOOR_BEAMS, AXIS_REMOVE: the rule's 1.5 / 1.5) and the imaging configuration the product was calibrated on
    (SIZE_ENVELOPE_FRAMES) - a Refusal otherwise (the preflight's gate and engine_env call it). ``base_run``: the run directory
    an append extends, whose product it applies when the catalog judges that one again (size_rule.append_product)."""
    from exopipe.phase3.core.record import Refusal
    from exopipe.phase3.lib.search import size_rule as SZ
    try:
        return SZ.step_env_for('deep', size_rule_frames(), stokes=stokes, base_run=base_run)
    except RuntimeError as e:
        raise Refusal(str(e))


def base_size_refusal(base_attempt, label, cadence='deep', lst=None, stokes='IV'):
    """The size / axis rule (R-GREGG-20261022-ALL-APPROVED-SIZE-GATE-READMISSION-SUBAGENTS): one attempt, one rule - None when an
    append of ``stokes`` under the configured rule may extend ``base_attempt``, else the refusal's words (an attempt without the
    engine's record, transients/Run_<label>/size_rule.json, was searched under 'production'; an unreadable record refuses). A
    deep Stokes V base of a superseded product the catalog judges again is extended under that product (size_rule.append_product).
    10min: the configured rule is the LST's, search_sublst.SIZE_RULE_BY_LST[lst] (size_rule.lst_rule) - an append at an LST of the
    envelope rule to an attempt searched under production's (or the reverse) refuses."""
    from exopipe.phase3.lib.search import size_rule as SZ
    try:
        have = SZ.as_judged(cadence, stokes, SZ.read_run_record(os.path.join(base_attempt, 'transients', f'Run_{label}')))
        want = SZ.configured_record(cadence, lst, stokes)
    except RuntimeError as e:
        return str(e)
    if SZ.same_rule(have, want):
        return None
    if cadence == 'deep':
        how = 'run it with --set search_detect.SIZE_RULE=production, or ' if have['rule'] == 'production' else ''
    else:                 # the 10-minute rule is ruled per LST: the remedy is the cell searched under its LST's rule
        how = f'{SZ.lst_key(lst)} is {want["rule"]!r}: '
    return (f'{os.path.basename(base_attempt.rstrip("/"))} was searched under the size rule {SZ._words(have)}; an append under '
            f'{SZ._words(want)} would mix two rules in one attempt - ' + how + 're-search the cell (--fresh)')


def pinned_inputs(stokes, base_run=None):
    """Gate G2 (spec 5.4): [(name, path, ok, detail, refuse)] for the md5-pinned inputs the engine reads (``base_run``: the run
    directory an append extends, size_rule.append_product)."""
    from exopipe.phase3.lib.search import parent_curve_table as PCT
    c = _cfg()
    st, sf = c.search_tables, c.search_fpgate
    out = []

    def pin(name, path, md5, missing_refuses):
        if not os.path.exists(path):
            out.append((name, path, not missing_refuses, 'missing', missing_refuses))
            return
        got = md5_file(path)
        out.append((name, path, got == md5, f'md5 {got}' + ('' if got == md5 else f' != pinned {md5}'), got != md5))
    pin('parent tables (the engine copy)', PCT.PATH, st.PARENT_TABLES_MD5, True)
    pin('pulsar list', st.PULSAR_CSV, st.PULSAR_CSV_MD5, False)
    if c.search_detect.REMOVAL_RULES == 'once-in-search':                       # B-02: the daytime gate's quarantine bands
        pin('solar audit (the daytime gate, B-02)', st.SOLAR_AUDIT, st.SOLAR_AUDIT_MD5, True)
    if stokes == 'V':
        pin('v110 null trials', sf.NULL_TRIALS, sf.NULL_TRIALS_MD5, True)
        pin('v110 PA null profile', sf.PA_NULL, sf.PA_NULL_MD5, bool(sf.PA_NULL_REQUIRED))
    if c.search_detect.SIZE_RULE == 'envelope':                                   # the size / axis rule's calibration product
        from exopipe.phase3.lib.search import size_rule as SZ
        env_path, env_md5 = SZ.append_product('deep', stokes, base_run)
        pin('size envelope (the size / axis rule)', SZ.resolve(env_path), env_md5, True)
    return out


# =====================================================================================================================
# flow cache (p3s5_search_fleet.sh ship_inputs, flow part)
# =====================================================================================================================

def flow_cache_state(cell_work, master_i, n_epochs, log=None):
    """('none' | 'current' | 'unverified' | 'stale' | 'partial' | 'error', n_flows) of a cell's flow cache, with the fleet's
    currency script run in place (exit 0 current, 1 stale, 2 no sidecar)."""
    from exopipe.phase3.core import env as E, legacy
    c = _cfg()
    flows = glob.glob(os.path.join(cell_work, 'ep_*_flow.npy'))
    if not flows:
        return 'none', 0
    side = os.path.exists(os.path.join(cell_work, 'flow_generation.json'))
    script = os.path.join(E.legacy_root('exopipe_ops'), c.search_run.CACHE_CURRENT_SCRIPT)
    res = legacy.run(script, [master_i, cell_work], python='default', refusal_codes=(), refusal_text=(), log=log)
    state = {0: 'current', 1: 'stale', 2: 'unverified'}.get(res.rc, 'error')
    if state in ('current', 'unverified') and not side and len(flows) < n_epochs - c.search_run.FLOW_PARTIAL_SLACK:
        state = 'partial'
    return state, len(flows)


def drop_flow_cache(cell_work):
    """The fleet's drop of a stale cache (p3s5_search_fleet.sh:98,119): flows, sidecar and the up-sampled master."""
    for p in glob.glob(os.path.join(cell_work, 'ep_*_flow.npy')) + [os.path.join(cell_work, 'flow_generation.json'),
                                                                    os.path.join(cell_work, 'master_up2.fits')]:
        if os.path.exists(p):
            os.remove(p)


def seed_flow_cache(src_cell, cell_work):
    """Copy a flow cache read-only from src_cell into cell_work (ep_*_flow.npy, flow_generation.json, master_up2.fits)."""
    os.makedirs(cell_work, exist_ok=True)
    n = 0
    for p in glob.glob(os.path.join(src_cell, 'ep_*_flow.npy')) + [os.path.join(src_cell, 'flow_generation.json'),
                                                                   os.path.join(src_cell, 'master_up2.fits')]:
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(cell_work, os.path.basename(p)))
            n += 1
    return n


# =====================================================================================================================
# preflight
# =====================================================================================================================

def _gpu_host():
    return _host() in set(_cfg().site.GPU_HOSTS or ())


def generation_nights(base, m_i):
    """The nights of the master's generation record as the engine's input-provenance gate reads them (deep_search.py:1264-
    1275): every date of coadd_final/weights.csv (omitted epochs included) and every 'COADD constituent <date>' HISTORY line of
    the I master."""
    from astropy.io import fits
    out = set()
    w = os.path.join(base, 'coadd_final', 'weights.csv')
    if os.path.exists(w):
        with open(w, newline='') as fh:
            out |= {r['date'] for r in csv.DictReader(fh) if r.get('date')}
    hist = fits.getheader(m_i).get('HISTORY', [])
    out |= {str(x).split()[-1] for x in hist if str(x).startswith('COADD constituent')}
    return out


def subtracted_dates(base, scope, stokes):
    out = []
    for p in sorted(glob.glob(os.path.join(base, 'subtracted', f'*_{stokes}_sub_{scope}.fits'))):
        m = re.search(r'(\d{4}-\d\d-\d\d(?:T\d\d)?)_' + stokes + r'_sub_', os.path.basename(p))
        if m:
            out.append(m.group(1))
    return out


def preflight(item, ctx, u=None, fix=False, resume_probe=False):
    """The facts of one unit; raises record.Refusal (a gate) or record.NoInput. With fix=True (a real run, not --dry-run) it may
    act on the run's OWN flow root: drop a stale cache on a GPU host, seed from --deep-flow-from. Read-only otherwise.
    resume_probe=True (the --resume identity check): an incremental unit's base attempt is not re-resolved (after a publish
    the newest register row is the unit's own attempt) - its record's own base inputs are re-fingerprinted instead."""
    from exopipe.phase3.core import exclusions
    from exopipe.phase3.core.record import NoInput, RefusedUntouched, Refusal
    c = _cfg()
    si = c.search_inputs
    f = {'notes': [], 'gates': []}
    root = ctx['roots'].get(item.cell)
    if root is None:
        raise Refusal(f'{item.cell} is not in {c.search_inputs.ROOTS_CSV} (the cell -> root table)')
    if os.path.realpath(root) != os.path.realpath(c.paths.COADD_SB_ROOT):
        f['notes'].append(f'roots.csv root {root} != paths.COADD_SB_ROOT {c.paths.COADD_SB_ROOT} (roots.csv used, as the fleet)')
    base = os.path.join(root, item.cell)
    f.update(root=root, base=base)
    if ctx.get('redo_only'):                    # a narrowed per-hour run: only the hour's own search refusals (redo_refusal)
        why = redo_refusal(item, ctx['out'])
        if why:
            raise Refusal(f'{item.name}: {why} (gate PERHOUR-REDO)')
        f['gates'].append(('PERHOUR-REDO the hour\'s own search refused or failed this unit', True,
                           f'_records/search/{item.name}.json'))
    if item.mode == 'replay':
        att = item.base if item.base != 'published' else resolve_published(item.cell, item.stokes, ctx['out'])
        if not att or not os.path.isdir(att):
            raise Refusal(f'{item.name}: no attempt to replay ({item.base}; register rows resolve to nothing)')
        m = _ATT_RE.match(os.path.basename(att.rstrip('/')))
        if not m or (m['cell'], m['s']) != (item.cell, item.stokes):
            raise Refusal(f'{att} is not an attempt of {item.cell} Stokes {item.stokes}')
        if _ATTS.pruned(att):                         # the fit reads the frame of every catalogue row
            raise Refusal(f'{item.name}: {_ATTS.pruned_words(att)} - a replay fits and verifies on those files: REFUSING')
        runs = sorted(glob.glob(os.path.join(att, 'transients', 'Run_*')))
        if not runs:
            raise Refusal(f'{att}: no transients/Run_<label>/ (not a search attempt)')
        f.update(attempt=att, label=os.path.basename(runs[0])[4:], att_tag=m['att'])
        f['gates'].append(('attempt', True, att))
        return f
    from exopipe.phase3.core import env as E
    if not E.readable_here(base):
        raise Refusal(f'{item.cell}: the cell inputs {base} are node-local to {E.node_local_holder(base)} (site NODE_LOCAL_ROOTS), '
                      f'not readable on {_host()}; run there')
    if not os.path.isdir(base):
        raise Refusal(f'{item.cell}: no cell inputs at {base} on {_host()} (the deep inputs are node-local; run where they are)')
    cf = os.path.join(base, 'coadd_final')
    m_i = os.path.join(cf, f'I_deep_Taper_R075_{item.scope}.fits')
    m_v = os.path.join(cf, f'V_deep_Taper_R0_{item.scope}.fits')
    if not os.path.exists(m_i):
        raise Refusal(f'{item.cell}: no deep I master at {m_i} - inputs missing (gate E1)')
    from exopipe.phase3.core.record import fits_primary_cards
    op_i = fits_primary_cards(m_i).get('COADDOP')
    f['gates'].append(('E2 I master COADDOP', op_i == si.MASTER_GEN, op_i))
    if op_i != si.MASTER_GEN and not si.ALLOW_OLD_MASTERS:
        raise Refusal(f'{item.cell}: I master COADDOP={op_i!r}, required {si.MASTER_GEN!r} - superseded master (gate E2)')
    op_v = fits_primary_cards(m_v).get('COADDOP') if os.path.exists(m_v) else None
    if os.path.exists(m_v) and op_v != si.MASTER_GEN and not si.ALLOW_OLD_MASTERS:
        raise Refusal(f'{item.cell}: V master COADDOP={op_v!r}, required {si.MASTER_GEN!r} - superseded master (gate E2)')
    if item.stokes == 'V' and not os.path.exists(m_v):
        raise Refusal(f'{item.cell}: no V master {m_v} - the V search cannot run (the engine would refuse at E33)')
    for gate, name in (('E14', 'residuals_provisional.csv'), ('E10', 'coadd_final/night_image_gate.csv'),
                       ('E11', 'coadd_final/epoch_gate.csv')):
        p = os.path.join(base, name)
        f['gates'].append((f'{gate} {name}', os.path.exists(p), p))
        if not os.path.exists(p):
            raise Refusal(f'{item.cell}: {name} missing - gate {gate} cannot run; refused (never skipped)')
    if not si.ALLOW_OLD_MASTERS:
        from exopipe.phase3.lib.masters import membership as MB
        from exopipe.phase3.lib.search import admitted as ADS
        try:                                           # the step's own config value (engine_env hands the child the same; an
            h18 = ADS.step_held_18(c.search_detect.MASTER_HELD_18MHZ)   # inherited variable that differs refuses)
        except RuntimeError as e:
            raise Refusal(f'{item.cell}: {e}')
        viol, rep = ADS.verify_master(base, held_18=h18)   # D-ADMIT: an admitted night is 'admitted, rebuild pending', not absent; a
        #                                                night holding its excluded 18 MHz is kept until the next rebuild under the
        #                                                ruled search_detect.MASTER_HELD_18MHZ 'keep' - the engine's own gate calls the same
        viol = viol + MB.verify_products(base)
        f['gates'].append(('E3 membership rulings', not viol, f'{len(viol)} violation(s)'
                           + (f'; {len(rep)} admitted night(s), rebuild pending' if rep else '')))
        f['notes'] += rep
        if viol:
            raise Refusal(f'{item.cell}: the master violates the membership rulings (gate E3): ' + ' | '.join(viol[:3]))
    dates_i = subtracted_dates(base, item.scope, 'I')
    dates_v = subtracted_dates(base, item.scope, 'V')
    if not dates_i:
        raise Refusal(f'{item.cell}: ZERO epochs (subtracted/*_I_sub_{item.scope}.fits) - gate E5')
    ex = exclusions.admission()
    admitted = ex.admitted(item.lst, item.scope, dates_i)
    f.update(m_i=m_i, m_v=m_v if os.path.exists(m_v) else None, coaddop=op_i, dates_i=dates_i, dates_v=dates_v,
             admitted=admitted, excluded_now=ex.listed.excluded_constituents(item.lst, item.scope, dates_i),
             exclusions=ex.fingerprint())
    p2 = {d: why for d in dates_i for why in [ex.refusal(item.lst, item.scope, d)] if why}
    if p2:
        f['notes'].append(f'nights Phase 2 refused, not searched: {p2}')
    if item.mode == 'incremental':
        present = [d for d in item.dates if d in dates_i]
        live = [d for d in present if d in admitted]
        f['included'] = item.dates
        why = rebase_nights_refusal(item, dates_i, ex, base)
        if why:                                   # PR #289 review: a rebase never drops a night of the chain
            raise Refusal(why)
        if not present:
            raise NoInput(f'{item.cell}: no epoch product for {", ".join(item.dates)} in {base}/subtracted (frames makes it)')
        if not live:
            gone = [d for d in present if d not in p2]
            raise NoInput(f'{item.cell}: ' + '; '.join(
                ([f'{", ".join(gone)} excluded by data_decisions.csv for {item.scope}'] if gone else [])
                + [f'{d} {p2[d]}' for d in present if d in p2]))
        if len(present) < len(item.dates):
            f['notes'].append(f'listed nights without an epoch product: {sorted(set(item.dates) - set(present))}')
        b = item.base if item.base != 'published' else resolve_published(item.cell, item.stokes, ctx['out'])
        if resume_probe:
            b = None
        elif not b or not os.path.isdir(b):
            raise Refusal(f'{item.cell} {item.stokes}: no published attempt to extend (p3s4_incremental_fleet.sh refuses the '
                          f'same; run the bulk search of the cell first)')
        mb = _ATT_RE.match(os.path.basename(b.rstrip('/'))) if b else None
        if b and (not mb or (mb['cell'], mb['s']) != (item.cell, item.stokes)):
            raise Refusal(f'{b} is not an attempt of {item.cell} Stokes {item.stokes}')
        if b:
            if not glob.glob(os.path.join(b, 'transients', f'Run_{ctx["label"]}')):
                raise Refusal(f'{b}: no transients/Run_{ctx["label"]}/ to append to (label mismatch: --run {ctx["label"]})')
            if _ATTS.pruned(b):                       # an append publishes every image file of its base again
                raise Refusal(f'{item.cell} {item.stokes}: {_ATTS.pruned_words(b)} - an append to it would publish an attempt '
                              f'without them: REFUSING')
            why = base_superseded_refusal(b, item, ctx, f)
            if why:
                raise Refusal(why)
            f['base_attempt'] = b
            # A night already searched in the base attempt would be appended twice; a night of the master's generation record
            # (weights.csv / HISTORY constituent: the nights the engine's input-provenance gate E15 admits) that the base did not
            # search is a RE-ADMITTED epoch, which Gregg ruled is searched by a FULL re-search of the cell, never appended
            # (R-SIGMA-STACK-INCLUDES-THE-RE-ADMITTED-EPOCH-BACKFILL-BY-RE-SEARCH, 2026-09-13; spec search.md section 8)
            searched = {r['date'] for r in _image_rows(b, ctx['label'], item.stokes)}
            dup = sorted(set(live) & searched)
            readm = sorted((set(live) & generation_nights(base, m_i)) - searched)
            if dup or readm:
                # every night the unit names is searched and admitted: a done record of it is still true, and stays
                kind = RefusedUntouched if set(dup) == set(item.dates) else Refusal
                raise kind(f'{item.cell} {item.stokes}: ' + '; '.join(
                    ([f'{", ".join(dup)} already searched in {os.path.basename(b)} (an append would duplicate its rows)']
                     if dup else [])
                    + ([f'{", ".join(readm)} in the master\'s generation record: a re-admitted epoch is searched by a full '
                        f're-search of the cell (search --tier deep --cells {item.cell} --fresh), never appended '
                        f'(R-SIGMA-STACK-INCLUDES-THE-RE-ADMITTED-EPOCH-BACKFILL-BY-RE-SEARCH)'] if readm else [])))
            # B-02: one attempt, one set of removal rules - an append runs under the rules its base was searched under (an
            # attempt without the step's record: 'production'). Option B (R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED,
            # chosen over the 2026-10-14 interim "per-hour updates on Run_P3S5 under REMOVAL_RULES=production until the full
            # re-search"): an archived production attempt with its adoption overlay (search_run.ADOPT_ROOT/<attempt name>,
            # adopt_overlay) counts as adopted, and an adopted base takes an append under 'once-in-search' at its rules
            # version; stage_detect lays the overlay into the staged copy (the archived attempt is never written)
            from exopipe.phase3.lib.search import removal_rules as RR
            try:
                rules = RR.search_rules(c.search_detect.REMOVAL_RULES)
            except RuntimeError as e:
                raise Refusal(str(e))
            ov, why = adopt_overlay(b)
            if why is None:
                why = base_rules_refusal(b, rules, overlay=ov)
            f['gates'].append(('B-02 removal rules of the base attempt', why is None, why or (
                f'{rules} onto the base adopted by its overlay {ov}' if ov
                else f'{rules} onto the base\'s {RR.attempt_rules(b)["rules"]}')))
            if why:
                raise Refusal(f'{item.cell} {item.stokes}: {why}')
            f['adopt_overlay'] = ov
            f['base_run'] = os.path.join(b, 'transients', f'Run_{ctx["label"]}')
            why = base_size_refusal(b, ctx['label'], stokes=item.stokes)         # the size / axis rule of the base attempt
            f['gates'].append(('size rule of the base attempt', why is None, why or f'{c.search_detect.SIZE_RULE}, as the base'))
            if why:
                raise Refusal(f'{item.cell} {item.stokes}: {why}')
            # the engine appends each record under its own header and refuses another one at the END of the unit
            # (deep_search._append_locked): refused here, before the work, unless the header is one stage_detect upgrades in
            # the staged copy (tier_sublst.upgradable_headers: every published deep gate ledger, GLED_COLS_V1 + the size
            # rule's columns, lacks the 10 table columns the engine writes between them since 2026-10-17)
            from exopipe.phase3.lib.search import tier_sublst as _TS
            try:
                why = _TS.append_header_refusal(os.path.join(b, 'transients', f'Run_{ctx["label"]}'))
            except RuntimeError as e:
                why = str(e)
            f['gates'].append(('record headers of the base attempt', why is None,
                               why or 'each as the engine writes it, or upgraded in the staged copy'))
            if why:
                raise Refusal(f'{item.cell} {item.stokes}: {why}')
    for name, path, ok, detail, refuse in pinned_inputs(item.stokes, f.get('base_run')):
        f['gates'].append((f'G2 {name}', ok, detail))
        if not ok and refuse:
            raise Refusal(f'{name} {path}: {detail} - pinned input (gate G2)')
        if not ok:
            f['notes'].append(f'{name} {path} {detail}: the engine proceeds as production does (recorded)')
    if c.search_detect.SIZE_RULE == 'envelope':                                   # the size / axis rule: its floors and the imaging
        from exopipe.phase3.lib.search import size_rule as SZ
        size_rule_env(item.stokes, f.get('base_run'))                              # configuration of its product (a Refusal here,
        f['gates'].append(('size rule: product, floors, imaging configuration', True,   # before the flows)
                           f'{SZ.append_product("deep", item.stokes, f.get("base_run"))[0]} {size_rule_frames()}'))
    if not os.path.exists(c.search_detect.C50_TABLE):
        f['notes'].append(f'C50 table {c.search_detect.C50_TABLE} not on this node: c50_mjy written blank (B-44, as production)')
    # disk (a node condition, not a cell's fault: error, retried by the runner)
    try:
        free = shutil.disk_usage(ctx['work_fs']).free / 1e9
    except OSError:
        free = None
    need = c.search_run.FAST_MIN_FREE_GB
    f['gates'].append(('disk', free is None or free >= need, f'{free:.0f} GB free, need {need}' if free is not None else '?'))
    if free is not None and free < need and fix:
        raise RuntimeError(f'{ctx["work_fs"]}: {free:.0f} GB free < {need} GB (search_run.FAST_MIN_FREE_GB) - node condition, '
                           f'not an attempt; retry when space is free')
    if resume_probe:                # a done unit's identity does not depend on the flow work dir (hygiene removes it)
        return f
    # flow cache of the cell
    cw = os.path.join(ctx['flow_root'], item.cell)
    state, nf = flow_cache_state(cw, m_i, len(dates_i))
    seed_pending = False
    if state == 'none' and ctx.get('flow_from'):
        src = os.path.join(ctx['flow_from'], item.cell)
        if not glob.glob(os.path.join(src, 'ep_*_flow.npy')):
            f['notes'].append(f'--deep-flow-from: no flows under {src}')
        elif fix:
            seed_flow_cache(src, cw)
            state, nf = flow_cache_state(cw, m_i, len(dates_i))
            f['notes'].append(f'flow cache seeded from {src}: {nf} flows, {state}')
        else:
            seed_pending = True
            f['notes'].append(f'flow cache would be seeded from {src} (currency checked after the copy)')
    gpu = _gpu_host()
    f.update(flow_state=state, n_flows=nf, gpu=gpu, cell_work=cw)
    if state == 'stale' and not gpu:
        raise Refusal(f'{item.cell}: the flow cache in {cw} is of another master generation and {_host()} has no GPU to '
                      f'recompute it (search-only node: not ready)')
    if gpu and state in ('stale', 'unverified', 'partial'):
        # GPU host: a cache the currency script does not call current (stale = exit 1; no sidecar = exit 2, which 'partial'
        # always is) is DROPPED and the search computes every flow (p3s5_search_fleet.sh:96-98: `! p3s3_cache_current.py`
        # drops on any non-zero exit)
        if fix:
            drop_flow_cache(cw)
            f['notes'].append(f'flow cache {state} ({nf} flows) dropped (p3s5_search_fleet.sh:96-98); the GPU computes the '
                              f'flows in the search')
            state, nf = 'none', 0
            f.update(flow_state=state, n_flows=nf)
        else:
            f['notes'].append(f'flow cache {state} ({nf} flows) would be dropped (p3s5_search_fleet.sh:96-98)')
    elif state in ('none', 'partial') and not gpu and not seed_pending:
        raise Refusal(f'{item.cell}: flow cache {state} ({nf} flows for {len(dates_i)} epochs) in {cw} and {_host()} has no GPU '
                      f'(site GPU_HOSTS) - not ready (search-only node); run on a GPU host or seed with --deep-flow-from')
    elif state in ('none', 'partial'):
        f['notes'].append(f'flow cache {state}: the engine computes the missing x2 flows on this GPU host (the documented GPU '
                          f'exception of decision 9)')
    elif state == 'error':
        raise RuntimeError(f'{item.cell}: flow-cache currency check failed ({c.search_run.CACHE_CURRENT_SCRIPT})')
    f['gates'].append(('flow cache', True, f'{state}, {nf} flows, GPU {"yes" if gpu else "no"}'))
    return f


def input_paths(item, f):
    """(small, per-epoch) input paths of a unit: small files fingerprinted by sha1 / FITS identity, per-epoch products and LOO
    masters by size/mtime/cards. The same set is the unit's input identity under --resume (a new epoch product, LOO or V master
    makes a unit not resumable - the fleet's adoption test, p3s5_search_fleet.sh:174-190 incl. D6)."""
    from exopipe.phase3.lib.search import parent_curve_table as PCT
    c = _cfg()
    base = f['base']
    cf = os.path.join(base, 'coadd_final')
    small = [f['m_i'], f.get('m_v'), os.path.join(base, 'residuals_provisional.csv'), os.path.join(cf, 'weights.csv'),
             os.path.join(cf, 'night_image_gate.csv'), os.path.join(cf, 'epoch_gate.csv'),
             os.path.join(cf, 'admissions.csv'),                  # D-ADMIT: which nights the engine accepts as admitted
             PCT.PATH,
             c.search_tables.PULSAR_CSV, os.path.join(c.paths.OPS_ROOT, c.search_inputs.ROOTS_CSV)]
    if c.search_detect.REMOVAL_RULES == 'once-in-search':                       # B-02: the daytime gate reads it
        small.append(c.search_tables.SOLAR_AUDIT)
    if c.search_detect.SIZE_RULE == 'envelope':                                   # the size / axis rule's calibration product
        from exopipe.phase3.lib.search import size_rule as SZ
        small.append(SZ.resolve(SZ.append_product('deep', item.stokes, f.get('base_run'))[0]))
    small += sorted(p for k in ('deep', 'peak') for p in glob.glob(os.path.join(cf, f'PB_{k}*_{item.scope}.fits')))
    small = [p for p in small if p and os.path.exists(p)]
    if f.get('base_attempt'):
        small += sorted(glob.glob(os.path.join(f['base_attempt'], 'transients', 'Run_*', '*.csv')))
    if f.get('adopt_overlay'):                  # option B: the overlay the append lays into its copy (every file of it)
        from exopipe.phase3.lib.search import removal_rules as RR
        small += [os.path.join(f['adopt_overlay'], r) for r in RR.overlay_files(f['adopt_overlay'])]
    big = (sorted(glob.glob(os.path.join(base, 'subtracted', f'*_sub_{item.scope}.fits')))
           + sorted(glob.glob(os.path.join(cf, 'loo', f'*_loo_*_{item.scope}.fits'))))
    return small, big


def add_inputs(u, item, f):
    """Fingerprint the unit's inputs (record v2: FITS by DATASUM + processing cards; per-epoch products by size/mtime/cards,
    not by a full sha1 of every epoch frame)."""
    from exopipe.phase3.core import record
    small, big = input_paths(item, f)
    for p in small:
        u.add_input(p)
    for p in big:
        u.inputs[os.path.abspath(p)] = record.fingerprint(p, hash_limit_bytes=0)
    u.set_admitted(f['admitted'])


def print_plan(item, f, stages, ctx):
    lines = [f'== {item.name} ({item.mode}; stages {",".join(stages)})']
    if item.mode == 'replay':
        lines.append(f'   attempt (read only): {f["attempt"]}  label {f["label"]}')
        lines.append(f'   outputs: {os.path.join(ctx["out"], "replay", os.path.basename(f["attempt"]))}/'
                     f'{{fit_positions.csv, fit_positions_summary.json, verify_report.csv}}')
    else:
        lines.append(f'   cell {f["base"]}: I master COADDOP {f["coaddop"]}, V master {"yes" if f.get("m_v") else "no"}; '
                     f'{len(f["dates_i"])} epochs (I), {len(f["dates_v"])} (V); admitted {len(f["admitted"])}; '
                     f'excluded now {f["excluded_now"] or "none"}')
        if f.get('included'):
            lines.append(f'   incremental: nights {",".join(f["included"])} appended to {f["base_attempt"]}'
                         + (f' (adopted: its overlay {f["adopt_overlay"]} laid into the copy)' if f.get('adopt_overlay') else ''))
        lines.append(f'   flow cache: {f["flow_state"]} ({f["n_flows"]} flows) in {f["cell_work"]}; GPU here: {f["gpu"]}')
        lines.append(f'   attempt staged under {ctx["attempts"]}/{item.cell}_{item.stokes}_<UTC>/, published to '
                     f'{ctx["out"]}/attempts/; ' + (f'archive copies -> {ctx["archive_root"]}' if archive_write(ctx) else
                                                       'the archive is not written (P3_ARCHIVE_WRITE=0)'))
    for g, ok, d in f['gates']:
        lines.append(f'   gate {g}: {"ok" if ok else "NOT OK"} ({d})')
    for n in f['notes']:
        lines.append(f'   note: {n}')
    print('\n'.join(lines), flush=True)


# =====================================================================================================================
# stages
# =====================================================================================================================

def _image_rows(attempt, label, stokes):
    p = os.path.join(attempt, 'transients', f'Run_{label}', 'v_deep_images.csv')
    if not os.path.exists(p):
        return []
    with open(p, newline='') as fh:
        return [r for r in csv.DictReader(fh) if r.get('stokes') == stokes]


def quarantine_launch_round(ctx):
    """(launch epoch, round) of the pre-search quarantine: search_run.QUARANTINE_EPOCH 'launch-file' =
    archive_quarantine.LAUNCH_EPOCH_FILE (the v2 fleet's launch, written by `archive quarantine --begin-launch`; unset
    refuses), 'job-created' = this run's start - for a window or scratch run only: refused whenever the run's archive root or
    output root is a production path (production_tree, gate G3's test), whatever any allowance says, since two runs on one UTC
    date would share the round 'launch-date' names (the refactor chat's decision (4) of 2026-11-27 and fix round 2); the round
    search_run.QUARANTINE_ROUND ('launch-date': Run_SEARCH_QUARANTINE_<launch date>, a NEW round - 2026-11-27). Read through
    run_launch, once per run."""
    from exopipe.phase3.core.record import Refusal
    from exopipe.phase3.lib.archive import quarantine as Q
    sr = _cfg().search_run
    if sr.QUARANTINE_EPOCH == 'launch-file':
        launch = Q.launch_epoch()
    elif sr.QUARANTINE_EPOCH == 'job-created':
        hit = [f'{w} {p} (under {production_tree(p)})' for w, p in (('the archive root', ctx.get('archive_root')),
                                                                    ('--out', ctx.get('out'))) if p and production_tree(p)]
        if hit:
            raise Refusal(f"search_run.QUARANTINE_EPOCH 'job-created' is for a window or scratch run only: this run writes "
                          f"production ({'; '.join(hit)}), where a second run on one UTC date would share the launch-date "
                          f"round - use 'launch-file' (archive quarantine --begin-launch); REFUSED")
        launch = ctx['t0']
    else:
        raise Refusal(f'search_run.QUARANTINE_EPOCH {sr.QUARANTINE_EPOCH!r}: launch-file or job-created')
    return launch, Q.round_for(launch, sr.QUARANTINE_ROUND)


def run_launch(ctx):
    """(launch epoch, round) of this run, read ONCE (the refactor chat's fix round 2 of 2026-11-27): the first call reads
    quarantine_launch_round and fixes the pair in ctx['launch'], the run's state (deep_step.run calls it at its start, before
    any unit, when a stage needs it); every unit's quarantine stage and predecessor roots take that pair. A launch file retired
    or rewritten while the run goes on never switches its round; a separate run (--stages detect after --stages quarantine)
    reads the same launch file and so names the same round."""
    if ctx.get('launch') is None:
        ctx['launch'] = tuple(quarantine_launch_round(ctx))
    return ctx['launch']


def archive_predecessor_roots(ctx):
    """WAVE2 ARCHIVE-HEADER (the refactor chat's decisions (3b) and (6a), 2026-11-27): where the engine finds the frame each
    archive copy supersedes, in order - the run's archive root (the frame in place: in a scratch run's mirror only, detect
    refuses one in the production archive), then this launch's own quarantine rounds, the newest first (run_launch: the run's
    fixed launch, never a stage's state - where the pre-search quarantine moved the frames, in this run or an earlier run of
    the launch) and, when the run's archive
    root is the window's mirror, the production archive's frame in place (read only: the frame production's launch would move
    into its round, never moved in the window). Never an older round (Run_SEARCH_QUARANTINE_20261004 .. 20261113): a frame with
    no predecessor validates on its own."""
    from exopipe.phase3.lib.archive import quarantine as Q
    arch, prod = ctx['archive_root'], _cfg().paths.PHASE3_ARCHIVE_ROOT
    roots = [arch] + [Q.quarantine_root(arch, r) for r in reversed(Q.launch_rounds(arch, run_launch(ctx)[1]))]
    if os.path.realpath(arch) != os.path.realpath(prod):
        roots.append(prod)
    return roots


ARCHIVE_RECORD = 'archive_record.csv'      # in the attempt: the engine's record of each archive frame and the frame it superseded


def archive_write(ctx):
    """Whether this run's engine writes the archive: search_inputs.ARCHIVE_WRITE, and never in a --rebase-adopted run
    (ctx['rebase']: the frames of its re-appended nights are already archived by the chain's own appends; rebase_frames)."""
    return bool(_cfg().search_inputs.ARCHIVE_WRITE) and not ctx.get('rebase')


def writes_production_archive(ctx):
    """Whether the frames of this run go to the production archive (gate G3 'production': the flag, or the run's own key)."""
    return os.path.realpath(ctx['archive_root']) == os.path.realpath(_cfg().paths.PHASE3_ARCHIVE_ROOT)


def supersedes(item, f):
    """The archived search frames a unit is about to replace (quarantine.select_frames): every one of the (cell, Stokes) for
    a fresh attempt, those of the nights it writes for an append (left by an earlier try that did not publish: preflight
    refuses a night its base attempt holds). An append writes the listed nights that are admitted (f['admitted'], preflight): the
    frames of a listed night that is excluded or has no epoch product are not replaced, and stay."""
    return [d for d in item.dates if d in f['admitted']] if item.mode == 'incremental' else 'cell'


def stage_quarantine(u, item, ctx, f):
    """Archive's frame quarantine before the engine writes the archive (decision 6, group 10): the frames the unit is about to
    replace (supersedes). A scratch run plans only."""
    from exopipe.phase3.lib.archive import quarantine as Q
    c = _cfg()
    if not archive_write(ctx):
        u.note('quarantine skipped: this run does not write the archive (search_inputs.ARCHIVE_WRITE False), it replaces nothing')
        return
    launch, rnd = run_launch(ctx)                   # the run's fixed launch: Run_SEARCH_QUARANTINE_<launch date>, a NEW round
    u.meta.update(launch_epoch=launch, quarantine_round=rnd)
    if writes_production_archive(ctx):
        # the archive step's quarantine (lib/archive/quarantine.py): the port of production's move loop, recorded in this unit
        # with its gates (G2: the flag or this run's key, G7 precheck, the round gate) and the round's manifest of record under
        # archive.RECORDS_ROOT (never paths.OPS_ROOT); the writer claim (G12) is the search's own cell lock
        Q.quarantine_for_search(u, item.cell, item.stokes, launch, rnd, apply=True, check_writer=False, supersedes=supersedes(item, f),
                                log=os.path.join(ctx['out'], '_records', 'search', 'logs', f'{item.name}.quarantine.log'))
        return
    # a scratch run: the frames a production run would move, nothing moved; the round gate read only
    arch = c.paths.PHASE3_ARCHIVE_ROOT
    old = Q.select_frames(arch, c.paths.ARCHIVE_RUN, item.cell, item.stokes, launch, supersedes(item, f))
    if not old and item.mode == 'incremental':
        u.note(f'quarantine (plan only): no archived search frame of {", ".join(supersedes(item, f))} in place')
        return
    rnd = Q.free_round(arch, rnd, old)
    Q.round_gate(arch, rnd, launch, Q.round_records_dir(arch, rnd), create=False)
    qroot = Q.quarantine_root(arch, rnd)
    plan = os.path.join(ctx['out'], 'quarantine_plan', f'{item.name}.csv')
    os.makedirs(os.path.dirname(plan), exist_ok=True)
    with open(plan + '.part', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['path', 'dest', 'bytes', 'mtime_utc', 'cell', 'stokes', 'launch_epoch'])
        for p in old:
            w.writerow([p, os.path.join(qroot, os.path.relpath(p, arch)), os.path.getsize(p),
                        time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(os.path.getmtime(p))), item.cell, item.stokes, launch])
    os.replace(plan + '.part', plan)
    u.add_output(plan, 'csv_table', required_columns=('path', 'dest', 'bytes'))
    u.note(f'quarantine (plan only): {len(old)} archive frame(s) this unit replaces would be moved to '
           f'{qroot} (a production run moves them with lib.archive.quarantine.quarantine_for_search; manifest of record '
           f'{os.path.join(Q.round_records_dir(arch, rnd), item.cell + "_" + item.stokes + ".csv")})')


def refuse_frames_in_place(item, ctx, f):
    """No frame of the production archive is replaced in place: a unit whose engine writes there refuses while a frame it would
    replace (supersedes) is still there - the quarantine stage did not run (--stages), or could not act."""
    from exopipe.phase3.core.record import Refusal
    from exopipe.phase3.lib.archive import quarantine as Q
    if not (archive_write(ctx) and writes_production_archive(ctx)):
        return
    inplace = Q.select_frames(ctx['archive_root'], _cfg().paths.ARCHIVE_RUN, item.cell, item.stokes, run_launch(ctx)[0],
                              supersedes(item, f))
    if inplace:
        raise Refusal(f'{item.cell} {item.stokes}: {len(inplace)} archived search frame(s) this unit would replace are in place, '
                      f'e.g. {inplace[0]} - the quarantine stage moves them first (--stages quarantine,...); REFUSED before the '
                      f'first frame is written')


def stage_detect(u, item, ctx, f):
    """run_deep_cell in place, one child process (core.legacy.run, module mode)."""
    from exopipe.phase3.core import legacy
    from exopipe.phase3.core.record import NoInput, Refusal
    c = _cfg()
    refuse_frames_in_place(item, ctx, f)          # before anything is copied or searched
    label = ctx['label']
    tag = _utc_tag()
    attempt = os.path.join(ctx['attempts'], f'{item.cell}_{item.stokes}_{tag}')
    if os.path.exists(attempt):
        raise RuntimeError(f'{attempt} exists (two units in one second?)')
    if item.mode == 'incremental':
        ov = f.get('adopt_overlay')               # option B: the archived attempt's adoption overlay (preflight: adopt_overlay)
        if ov:                                    # the archive as adopted, checked again right before the copy
            from exopipe.phase3.lib.search import removal_rules as _RRa
            bad = _RRa.adoption_mismatches(_RRa.read_adoption(ov), f['base_attempt'])
            if bad:
                raise Refusal(f'{item.cell} {item.stokes}: the archived attempt {f["base_attempt"]} differs from its adoption '
                              f'({ov}) on {len(bad)} record file(s): ' + '; '.join(bad[:3]) + ' - REFUSING')
        # the publish links the image files carried over from the base instead of copying them back (attempt_files): only from
        # an attempt beside the one to be published, never from an archived one (the first append on an adoption), never in a
        # rebase. Then two files per candidate need not be on the node at all, when this run publishes (f['publish'], run_unit)
        beside = item.rebase is None and not ov and os.path.realpath(os.path.dirname(f['base_attempt'].rstrip('/'))) == \
            os.path.realpath(os.path.join(ctx['out'], 'attempts'))
        skip = shutil.ignore_patterns('fit_positions*', 'verify_report*', '*.lock', AF.LINKS_RECORD)
        less, left = AF.not_staged(f['base_attempt'], label, item.stokes) if beside and f.get('publish') else (None, None)
        t_copy = time.time()
        shutil.copytree(f['base_attempt'], attempt, symlinks=True,
                        ignore=(lambda d, names: set(skip(d, names)) | less(d, names)) if less else skip)
        if beside:
            f['carried'] = AF.carried(f['base_attempt'].rstrip('/'), attempt, label, item.stokes, left=left)
        u.meta['staged_s'] = round(time.time() - t_copy, 1)       # the copy of the base to the node
        links = append_links(attempt, label, item)
        if links:                                 # a write there would go through the link, into the base (the archive)
            raise Refusal(f'{item.cell} {item.stokes}: {len(links)} path(s) of the staged copy {attempt} that the search writes '
                          f'are symbolic links: {links[:3]} - REFUSING (the append would write through them into '
                          f'{f["base_attempt"]})')
        if ov:                                    # the first append: the overlay's records laid into the copy, compared
            u.meta['adoption'] = dict(overlay=ov, archived_attempt=f['base_attempt'],
                                      laid=lay_overlay(ov, attempt, label, item.cell, f['base_attempt']))
        # AFTER the overlay is laid (lay_overlay compares the copy's records with adoption.json's sha1s): an older record
        # header (preflight's gate 'record headers of the base attempt') is upgraded in the staged copy only, each old row's
        # values under their own column names, the added columns empty (tier_sublst.upgrade_seeded_headers)
        from exopipe.phase3.lib.search import tier_sublst as _TSu
        rd = os.path.join(attempt, 'transients', f'Run_{label}')
        u.meta['header_upgrade'] = _TSu.upgrade_seeded_headers(rd)
        # what an earlier search wrote down as refused for the nights searched now, in the staged copy only: of the listed nights
        # those admitted (preflight); a night without a product, or one that Phase 2 refused, keeps its refusal
        adm = set(f.get('admitted', ()))
        taken = _TSu.drop_own_refusals(rd, item.cell, [d for d in item.dates if d in adm], set(f.get('dates_i', ())) - adm)
        if taken:
            u.meta['own_refusals_dropped'] = taken
            u.note('refusals an earlier search recorded for the nights searched now, taken out of the attempt: '
                   + ', '.join(f'{k} {n}' for k, n in sorted(taken.items())))
        main_log = os.path.join(attempt, f'{item.cell}.log')
        if os.path.exists(main_log):
            shutil.copy2(main_log, os.path.join(attempt, f'{item.cell}.base.log'))
        log = os.path.join(attempt, f'{item.cell}.inc.log')
    else:
        os.makedirs(attempt)
        log = os.path.join(attempt, f'{item.cell}.log')
    before = len(_image_rows(attempt, label, item.stokes))
    from exopipe.phase3.lib.search import removal_rules as _RR
    fn = os.path.join(attempt, 'transients', f'Run_{label}', _RR.FRAME_NOISE)      # B-02 step 3b: an append's base has its rows
    fn_before = sum(1 for _ in open(fn)) if os.path.exists(fn) else 0
    tmpd = os.path.join(ctx['tmp'], item.name + '_' + tag)
    os.makedirs(tmpd, exist_ok=True)
    etmp = engine_tmpdir(c.search_run.ENGINE_TMP_ROOT, f'{item.cell}_{item.stokes}')     # short: AF_UNIX socket paths
    aw = archive_write(ctx)
    f['archive_pred_roots'] = archive_predecessor_roots(ctx) if aw else None
    if aw:
        u.meta.update(launch_epoch=run_launch(ctx)[0], quarantine_round=run_launch(ctx)[1])
    f['archive_record'] = os.path.join(attempt, ARCHIVE_RECORD) if aw else None
    env = engine_env(os.path.dirname(f['base']), attempt, ctx['flow_root'], label, ctx['archive_root'], etmp,
                     pred_roots=f['archive_pred_roots'], archive_record=f['archive_record'],
                     stokes=item.stokes, archive_write=aw, base_run=f.get('base_run'))
    if ctx.get('rebase') and env.get('P3_ARCHIVE_WRITE') != '0':      # --rebase-adopted never writes the archive
        raise Refusal(f'{item.cell} {item.stokes}: a rebase step\'s engine environment has P3_ARCHIVE_WRITE '
                      f'{env.get("P3_ARCHIVE_WRITE")!r}, not \'0\' - REFUSING (the archive is never written by a rebase)')
    spec = dict(lst=item.lst, scope=item.scope, cell=item.cell, label=label, stokes=item.stokes, cadence=c.search.CADENCE,
                included_dates=item.dates if item.mode == 'incremental' else None, markers=list(c.search.REFUSAL_MARKERS),
                result=os.path.join(tmpd, 'result.json'))
    spec_path = os.path.join(tmpd, 'spec.json')
    with open(spec_path, 'w') as fh:
        json.dump(spec, fh, indent=1)
    t_detect = time.time()
    u.meta.update(attempt_staged=attempt, engine_env={k: v for k, v in env.items() if k.startswith(('P3_', 'DEEP_', 'CUDA_'))})
    from exopipe.phase3.lib.search import removal_rules as _RR                    # B-02: the rules this attempt ran (step 3a),
    try:                                                                           # option B: an append onto an adopted base keeps
        carried = _RR.attempt_rules(attempt) if item.mode == 'incremental' else None   # the BASE's record ('adopted': carried
    except RuntimeError as e:                                                      # from it or laid from its overlay), never the
        raise Refusal(f'{item.cell} {item.stokes}: {e}')                           # engine's value - that would relabel its
    if carried and carried['rules'] == 'adopted':                                  # production nights as searched in-search
        if env[_RR.RULES_ENV] != 'once-in-search' or carried['version'] != _RR.RULES_VERSION:
            raise Refusal(f'{item.cell} {item.stokes}: an append onto the adopted {os.path.basename(f["base_attempt"])} (rules '
                          f'version {carried["version"]}) under {env[_RR.RULES_ENV]!r} at {_RR.RULES_VERSION} - REFUSING '
                          f'(base_rules_refusal)')
        u.meta['removal_rules'] = carried
    else:
        u.meta['removal_rules'] = _RR.write_attempt_rules(attempt, env[_RR.RULES_ENV])  # in the attempt and the unit record (an
                                                                                   # append reads its base's: preflight)
    try:
        res = legacy.run(_CHILD_MODULE, ['--child', spec_path], python=c.search.ENGINE_PYTHON, module=True, env=env, cwd=attempt,
                         log=log, refusal_codes=(2,), refusal_text=(), unit=u)
    finally:
        shutil.rmtree(etmp, ignore_errors=True)
    try:
        result = json.load(open(spec['result']))
    except (OSError, ValueError):
        result = {'status': 'error', 'reason': f'no result from the engine child (rc {res.rc}): {res.tail[-400:]}'}
    f.update(attempt=attempt, att_tag=tag, label=label, engine=result, t_detect=t_detect, log=log, engine_rc=res.rc)
    u.meta['engine_result'] = result
    if item.mode == 'incremental' and res.rc == 0:
        with open(os.path.join(attempt, f'{item.cell}.log'), 'a') as out_log, open(log) as inc:
            shutil.copyfileobj(inc, out_log)
    if res.rc == 2 or result.get('status') == 'refused':
        raise Refusal(f'engine refused: {result.get("reason", res.reason)[:600]}')
    if res.rc != 0 or result.get('status') != 'done':
        raise RuntimeError(f'engine error rc {res.rc}: {str(result.get("reason") or res.tail[-600:])[:800]}')
    n_thr = open(log, errors='replace').read().count('Thread raised exception')
    if n_thr:          # PyBDSF island-fit exceptions inside its worker pool: published, recorded (p3s5_search_fleet.sh:214-215)
        u.note(f'{n_thr} PyBDSF island-fit exception(s) in the log (published; recorded)')
    after = len(_image_rows(attempt, label, item.stokes))
    f['new_image_rows'] = after - before
    if after == before:
        why = ''
        for line in reversed(open(log, errors='replace').read().splitlines()):
            if 'P3-POLICY-SKIP' in line or 'INCREMENTAL - nothing admitted' in line:
                why = line.strip()
                break
        raise NoInput(f'{item.cell} {item.stokes}: the engine searched nothing ({why or "no image row written"})')
    if u.meta['removal_rules']['rules'] in ('once-in-search', 'adopted'):   # B-02 step 3b: the noise each frame was judged with
        fn_after = sum(1 for _ in open(fn)) if os.path.exists(fn) else 0
        if fn_after <= fn_before:
            raise Refusal(f'{item.cell} {item.stokes}: searched under the B-02 rules ({u.meta["removal_rules"]["version"]}) and the '
                          f'engine recorded no frame in {_RR.FRAME_NOISE} ({fn_before} lines before, {fn_after} after) - REFUSING '
                          f'(the frames\' table noise would be unrecorded)')
        u.meta['frame_noise'] = _RR.frame_noise_summary(fn, item.stokes)
        u.meta['b02_conventions'] = {k: env.get(_RR.ELEV_EPOCH_ENV) if k == 'DEEP_ELEV_EPOCH' else c.catalog_conform.DEEP_ELEV_FLOOR_DEG
                                     for k in ('DEEP_ELEV_EPOCH', 'DEEP_ELEV_FLOOR_DEG')}
        u.meta['b02_conventions']['DEEP_ELEV_FUNCTION'] = env.get(_RR.ELEV_FUNCTION_ENV)   # provenance: the function the engine
        # judged with (always set: engine_env refuses without it); a unit recorded before 2026-12-19 has none = 'formula'
        u.meta['b02_conventions']['DEEP_TABLE_CLAMP_MIN_DEG'] = c.catalog_conform.DEEP_TABLE_CLAMP_MIN_DEG   # provenance: a row
        # the exact floor keeps below every band was judged by the 25-35 deg table (removal_rules.deep_table_key), down to this
        # formula elevation; a unit without it judged such a row by the all-elevation table


def _fit_frame(job):
    """One searched frame (memory-mapped): LST at MJD-MID, every detection fitted (deep_fit_positions.fit_frame with the core
    fitter)."""
    import math
    import warnings
    warnings.simplefilter('ignore')
    import numpy as np
    import astropy.units as au
    from astropy.io import fits
    from astropy.time import Time
    from astropy.wcs import WCS
    from exopipe.phase3.core import fitting as F
    path, rows, tier, lon = job
    out = []
    with fits.open(path, memmap=False) as hd:
        h = hd[0].header
        d = np.squeeze(hd[0].data)
        w = WCS(h).celestial
        lstd = Time(h['MJD-MID'], format='mjd').sidereal_time('apparent', longitude=lon * au.deg).deg
        for r in rows:
            ra, dec, snr = float(r['ra']), float(r['dec']), float(r['snr'])
            v, s = F.forced_value_rms(d, w, ra, dec)
            o = F.detection_position(d, w, h, ra, dec, v, s, snr, r['band'], r['stokes'], lstd, tier=tier)
            fpx = ''
            if o['pos_kind'] in ('gaussian', 'template'):
                px, py = [float(t) for t in w.all_world2pix(float(o['pos_ra']), float(o['pos_dec']), 0)]
                fpx = f'{math.hypot(px - round(px), py - round(py)):.4f}'
            out.append((r['cand_id'], o, fpx))
    h1 = hashlib.sha1()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''):
            h1.update(b)
    return path, h1.hexdigest(), out


def fit_attempt(attempt, label, out_csv, tier='deep', nproc=None, lon=None):
    """The fitted position of every catalogue row of `attempt` on its searched frame -> out_csv (cand_id + DET_COLS + frame,
    frame_sha1, fit_frac_px) and <out_csv dir>/fit_positions_summary.json. Refuses (record.Refusal) a catalogue that already
    carries pos_kind or a row without its searched frame (deep_fit_positions.py gates). Returns the summary dict."""
    from multiprocessing import Pool
    from exopipe.phase3.core.fitting import DET_COLS
    from exopipe.phase3.core.record import Refusal
    from exopipe.phase3.lib.search.tests import frame_path
    c = _cfg()
    nproc = nproc or c.search_fit.NPROC
    lon = c.search_fit.LST_LON_DEG if lon is None else lon
    t0 = time.time()
    cat = os.path.join(attempt, 'transients', f'Run_{label}', 'master_catalog.csv')
    rows, cols = [], []
    if os.path.exists(cat):
        with open(cat, newline='') as fh:
            rd = csv.DictReader(fh)
            cols, rows = list(rd.fieldnames or []), list(rd)
    if 'pos_kind' in cols:
        raise Refusal(f'{cat} already carries pos_kind - the fit stage fits the search record (peak positions) only')
    byf, miss = {}, []
    for r in rows:
        p = frame_path(attempt, label, r['lst'], r['band'], r['date'], r['stokes'])
        if not os.path.exists(p):
            miss.append((r['cand_id'], p))
            continue
        byf.setdefault(p, []).append(r)
    if miss:
        raise Refusal(f'{len(miss)} detection(s) without their searched frame, e.g. {miss[0][0]} {miss[0][1]}')
    jobs = sorted(((p, rs, tier, lon) for p, rs in byf.items()), key=lambda j: -len(j[1]))
    res, shas = {}, {}
    if jobs:
        with Pool(max(1, min(nproc, len(jobs)))) as pool:
            for path, sha, out in pool.imap_unordered(_fit_frame, jobs, chunksize=1):
                shas[path] = sha
                for cid, o, fpx in out:
                    res[cid] = (o, fpx, path)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    # the existing file's group, mode and ACL, or the directory's rule for a new file (core/placement.atomic)
    with placement.atomic(out_csv) as tmp, open(tmp, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['cand_id'] + list(DET_COLS) + ['frame', 'frame_sha1', 'fit_frac_px'])
        for r in rows:
            o, fpx, p = res[r['cand_id']]
            w.writerow([r['cand_id']] + [o.get(k, '') for k in DET_COLS] + [os.path.relpath(p, attempt), shas[p], fpx])
    per_frame = []
    for p, rs in sorted(byf.items()):
        npk = sum(1 for r in rs if res[r['cand_id']][0]['pos_kind'] == 'peak')
        per_frame.append({'frame': os.path.relpath(p, attempt), 'rows': len(rs), 'peak': npk,
                          'peak_frac': round(npk / len(rs), 4)})
    kinds = {}
    for r in rows:
        k = f"{r['stokes']}:{res[r['cand_id']][0]['pos_kind']}"
        kinds[k] = kinds.get(k, 0) + 1
    fp = [float(v[1]) for v in res.values() if v[1] not in ('', None)]
    on_ctr = sum(1 for x in fp if x < c.search_fit.ON_CENTRE_PX)
    offs = sorted(float(v[0]['pos_offset_arcmin']) for v in res.values() if v[0].get('pos_offset_arcmin') not in ('', None))
    npk = sum(x['peak'] for x in per_frame)
    summ = dict(attempt=attempt, out=out_csv, rows=len(rows), frames=len(byf), kinds=kinds, fitted_rows=len(fp),
                fitted_on_pixel_centre=on_ctr, peak_fallback=npk, peak_fallback_frac=round(npk / len(rows), 4) if rows else 0.0,
                median_offset_arcmin=offs[len(offs) // 2] if offs else None, per_frame=per_frame,
                fitter='core.fitting.detection_position', tier=tier, lst_lon_deg=lon,
                template_orientation=c.fitting.TEMPLATE_BEAM_ORIENTATION, seconds=round(time.time() - t0, 1))
    with open(os.path.join(os.path.dirname(out_csv), 'fit_positions_summary.json'), 'w') as fh:
        json.dump(summ, fh, indent=1)
    return summ


def stage_fit(u, item, ctx, f, out_csv):
    c = _cfg()
    if not c.search_fit.ON:
        u.note('fit stage off (search_fit.ON False)')
        return None
    summ = fit_attempt(f['attempt'], f['label'], out_csv, tier=TIER)
    u.check('search.fit_peak_fallback', True, summ['peak_fallback_frac'],
            f"{summ['peak_fallback']} of {summ['rows']} detections kept at the peak pixel; worst frame "
            + (max(summ['per_frame'], key=lambda x: x['peak_frac'])['frame'] if summ['per_frame'] else '-'),
            cls='detection_positions', path=out_csv)
    u.meta['fit_summary'] = {k: summ[k] for k in ('rows', 'frames', 'kinds', 'peak_fallback', 'peak_fallback_frac',
                                                   'fitted_on_pixel_centre', 'fitted_rows', 'seconds')}
    return summ


def unaccounted_epochs(item, f):
    """Admitted epochs with neither an image row nor a refusal row of this Stokes (search.UNACCOUNTED_EPOCHS)."""
    from exopipe.phase3.lib.search.tests import refused_dates
    run_dir = os.path.join(f['attempt'], 'transients', f'Run_{f["label"]}')
    have = set(f['dates_v'] if item.stokes == 'V' else f['dates_i'])
    cand = set(f['admitted']) & have
    if item.mode == 'incremental':
        cand &= set(item.dates)
    img = {r['date'] for r in _image_rows(f['attempt'], f['label'], item.stokes)}
    mine, extraction, _both = refused_dates(run_dir, item.stokes)
    return sorted(cand - img - mine - extraction)


IMAGE_NOT_FOUND = 'wideband {stokes} image not found'   # lib/search/wideband_admission.image_findings' reason, as written


def append_images_missing(item, f):
    """The nights of an append (an incremental step's own nights, item.dates) that the engine's wideband member admission refused
    from this Stokes' search because the night's own wideband image of that Stokes was not found (refusals/
    <cell>_wbmember_excluded.csv, reason IMAGE_NOT_FOUND). The engine still writes such a night's image row (no detections) and
    its frame, so a published append holds the night as searched and no later run appends it again (perhour_done; preflight
    refuses "already searched"): 23h Red I 2026-12-12, refused at its append 2026-12-15T22:44Z and published with 0 candidates,
    never searched until a rebase. stage_verify refuses such an append instead; the hour then ends cells-refused, and the unit
    runs again only on `run retry` (nothing retries it automatically; PR #289 review). A
    member subband failing the admission is a verdict on the night and stays a refusal row; a missing image is not. [] for any
    other mode."""
    if item.mode != 'incremental' or not item.dates:
        return []
    p = os.path.join(f['attempt'], 'transients', f'Run_{f["label"]}', 'refusals', f'{item.cell}_wbmember_excluded.csv')
    if not os.path.exists(p):
        return []
    want, nights = IMAGE_NOT_FOUND.format(stokes=item.stokes), set(item.dates)
    with open(p, newline='') as fh:
        return sorted({r[2] for r in csv.reader(fh) if len(r) >= 6 and r[2] in nights and r[5] == want})   # want names the Stokes


def outputs_of(item, ctx, f, fit_csv=None):
    """[(path, product class, test context)] of a staged / replayed attempt."""
    att, label, cell, S = f['attempt'], f['label'], item.cell, item.stokes
    rd = os.path.join(att, 'transients', f'Run_{label}')
    base_ctx = dict(stokes=S, cell=cell, tier=TIER)
    out = []
    for name, cls in (('master_catalog.csv', 'detections'), ('v_deep_ledger.csv', 'gate_ledger'),
                      ('v_deep_images.csv', 'image_ledger')):
        p = os.path.join(rd, name)
        if os.path.exists(p):
            out.append((p, cls, base_ctx))
    from exopipe.phase3.lib.search import removal_rules as RR
    for name, cls in ((RR.FRAME_NOISE, 'frame_noise'), (RR.TABLE_PULSAR, 'table_pulsar_decisions')):   # B-02 step 3b
        p = os.path.join(rd, name)
        if os.path.exists(p):
            out.append((p, cls, {}))
    from exopipe.phase3.lib.search import gate_population as GP
    p = os.path.join(rd, GP.FILE)                         # the beam gate's frozen population (per hour: an append's judge)
    if os.path.exists(p):
        out.append((p, 'gate_population', dict(cell=cell)))
    p = os.path.join(rd, 'search_table_record.csv')       # every verdict of the search's table (production exopipe 55b0263)
    if os.path.exists(p):
        out.append((p, 'search_table_record', dict(tier=TIER)))
    for p in sorted(glob.glob(os.path.join(rd, 'refusals', f'{cell}_*_excluded.csv'))):
        out.append((p, 'refusal_record', {}))
    if os.path.isdir(os.path.join(rd, 'candidates')):
        left = (f.get('carried') or {}).get('not_staged')
        out.append((os.path.join(rd, 'candidates'), 'candidate_stamps',
                    {'not_staged': {os.path.basename(p) for p in left}} if left else {}))
    ss = os.path.join(rd, 'sigstack', f'{cell}_{S}_sigstack.fits')
    if os.path.exists(ss):
        out.append((ss, 'noise_map', {}))
    for p in sorted(glob.glob(os.path.join(rd, 'sigstack', f'{cell}_{S}_sigstack_*.fits'))):   # D-ADMIT: an admitted night's
        out.append((p, 'noise_map', {}))                                                    # own stack (eighth review)
    sub = 'iresid' if S == 'I' else 'vresid'
    for p in sorted(glob.glob(os.path.join(att, f'Run_{label}', sub, cell, f'*_{S}_redo_resid_*.fits'))):
        out.append((p, 'search_frame', {'stokes': S, 'cell': cell, 'tier': TIER}))     # plain frames and pbcorr siblings: one
                                                                                      # class, owned by frames (lib/frames/tests.py)
    for p in sorted(glob.glob(os.path.join(att, f'pbcorr_missing_{item.lst}_{item.scope}.csv'))):
        out.append((p, 'frame_refusals', {}))
    if fit_csv and os.path.exists(fit_csv):
        out.append((fit_csv, 'detection_positions', dict(tier=TIER, attempt=att)))
    return out


def side_outputs(item, ctx, f):
    """Products outside the attempt: the cell's parent catalogue and this attempt's v110 verdicts (flow work dir), and the archive
    copies detect wrote (window: the mirror). [(path, class, ctx, publish-as)]"""
    out = []
    cw = f.get('cell_work') or os.path.join(ctx['flow_root'], item.cell)
    g = os.path.join(cw, 'catdir', f'master_R075_{item.cell}.gaul.csv')
    # an incremental attempt publishes its run tree and logs only (p3s4_incremental_fleet.sh:47): never the parent catalogue or
    # the v110 verdicts - the incremental v110 file holds only the appended epochs' survivors and would replace the cell's
    incremental = item.mode == 'incremental'
    if os.path.exists(g) and not incremental:
        out.append((g, 'master_catalog', {}, os.path.join(ctx['out'], 'parent_catalogs', os.path.basename(g))))
    v = os.path.join(cw, 'v110_out', 'V_top100_fp_gate_p3.csv')
    if item.stokes == 'V' and not incremental and os.path.exists(v) and os.path.getmtime(v) >= f.get('t_detect', 0):
        cat = os.path.join(f['attempt'], 'transients', f'Run_{f["label"]}', 'master_catalog.csv')
        out.append((v, 'fp_gate_verdicts', {'catalog': cat}, os.path.join(ctx['out'], 'v110_products', item.cell, os.path.basename(v))))
    # archive copies written by this detect (PRODNAME of each attempt frame; mtime >= detect start)
    if f.get('t_detect'):
        from exopipe.phase3.core.record import fits_primary_cards
        c = _cfg()
        rec = f.get('archive_record')                  # the engine's record: the frame each archive frame superseded, as used
        sub = 'iresid' if item.stokes == 'I' else 'vresid'
        for p in sorted(glob.glob(os.path.join(f['attempt'], f'Run_{f["label"]}', sub, item.cell, '*_redo_resid_*.fits'))):
            name = str(fits_primary_cards(p, continued=True).get('PRODNAME', '') or '')   # a deep PRODNAME spans CONTINUE cards
            d = os.path.basename(p)[:10]
            if not name:
                continue
            dst = os.path.join(ctx['archive_root'], item.lst, d, c.paths.ARCHIVE_RUN, item.scope, item.stokes, 'deep',
                               name if name.endswith('.fits') else name + '.fits')
            if os.path.exists(dst) and os.path.getmtime(dst) >= f['t_detect']:
                # the content test reads the frame it superseded from the engine's record (decision (7), 2026-11-27: the
                # predecessor the engine merged, never a second search of the roots; one replaced in place is gone, its
                # cards are on the record)
                out.append((dst, 'search_frame', {'stokes': item.stokes, 'copy_of': p, 'archive_record': rec}, dst))
    return out


def _tests_registered(cls):
    from exopipe.phase3.core import validate
    try:
        validate.tests_for(cls)
        return True
    except KeyError:
        return False


def stage_verify(u, item, ctx, f, outs, sides, raise_on_fail=True):
    """Content tests of every output on the staged attempt + the stage verifier. Returns {path: [results]}; refuses before
    publish when anything fails (a --waive'd test does not block); the failing results are recorded first. With
    raise_on_fail=False returns (results, failures) and records nothing of the content tests (the replay records them)."""
    from exopipe.phase3.core import validate
    from exopipe.phase3.core.record import Refusal
    c = _cfg()
    results = {}
    for p, cls, tctx in [(a, b, d) for a, b, d in outs] + [(a, b, d) for a, b, d, _ in sides]:
        if not _tests_registered(cls):
            results[p] = None
            continue
        results[p] = validate.run(cls, p, **tctx)
    failed = []
    for p, rs in results.items():
        for r in rs or ():
            if not r['passed'] and not u.run.waived(r['name']):
                failed.append(f"{r['name']} {os.path.basename(p)}: {str(r['detail'])[:160]}")
    # stage verifier (verify_p3s3_stage.py conditions 1, 4, 5)
    sv = []
    if f.get('engine') is not None:
        ok = f['engine'].get('status') == 'done'
        sv.append(('search.engine_completed', ok, f['engine'].get('n_written'), str(f['engine'].get('reason', ''))[:200]))
    if item.mode != 'replay':
        g = os.path.join(f.get('cell_work') or '', 'catdir', f'master_R075_{item.cell}.gaul.csv')
        sv.append(('search.parent_catalogue_present', os.path.exists(g), None, g))
        lg = f.get('log')
        rdir = os.path.join(f['attempt'], 'transients', f'Run_{f["label"]}', 'refusals')
        if lg and os.path.exists(lg):
            said = 'REFUSED from search' in open(lg, errors='replace').read()
            from exopipe.phase3.lib.search.tests import RECORD_ONLY_KINDS   # B-02 step 3c: a record, not a refusal ledger
            have = any(not os.path.basename(p_).endswith(tuple(f'_{k}_excluded.csv' for k in RECORD_ONLY_KINDS))
                       for p_ in glob.glob(os.path.join(rdir, f'{item.cell}_*excluded.csv')))
            sv.append(('search.refusal_ledgers_present', (not said) or have, int(said), 'log reports refusals' if said else ''))
        un = unaccounted_epochs(item, f)
        mode = c.search.UNACCOUNTED_EPOCHS
        sv.append(('search.unaccounted_epochs', mode == 'record' or not un, len(un),
                   (f'{len(un)} admitted epoch(s) with no image row and no refusal row: {un[:6]}' if un else 'none')
                   + (' (recorded, search.UNACCOUNTED_EPOCHS=record)' if un and mode == 'record' else '')))
        miss = append_images_missing(item, f)
        sv.append(('search.append_night_image_found', not miss, len(miss),
                   (f'{len(miss)} appended night(s) whose own wideband {item.stokes} image the member admission did not find: '
                    f'{miss[:6]} - REFUSING (published, the night would hold an image row and no search, and no later run '
                    f'would append it; refused, the hour ends cells-refused and `run retry` runs it again)') if miss else 'none'))
    for name, ok, val, det in sv:
        u.check(name, ok, val, det)
        if not ok and not u.run.waived(name):
            failed.append(f'{name}: {det}')
    if not raise_on_fail:
        return results, failed
    if failed:
        types = {p: cls for p, cls, _t in outs}
        types.update({p: cls for p, cls, _t, _f in sides})
        for p, rs in results.items():
            for r in rs or ():
                u.check(r['name'], r['passed'], r['value'], str(r['detail'])[:300], cls=types.get(p), path=p)
        raise Refusal('verify: ' + '; '.join(failed[:6]) + (f' (+{len(failed) - 6} more)' if len(failed) > 6 else ''))
    return results


def _copy_into(src, dst, place_link=None):
    """A directory: core/placement.copy_tree into a new ``dst`` - every file copied and checked against its source (size,
    md5) before it is placed, every new directory by its parent's rule (never copytree's copy2 mode and ACL); a failure
    removes the partial tree and refuses. A file: core/placement.copy - copied to a temporary file beside ``dst``, checked,
    then placed with the replaced file's group, mode and ACL or the directory's rule for a new one (never src's). Both keep
    src's file times as copy2 gave them; a copy that differs (CopyNotVerified) or a placement refusal (PlacementRefusal)
    leaves no temporary file. ``place_link``: copy_tree's (a directory only)."""
    if os.path.isdir(src):
        placement.copy_tree(src, dst, times=True, place_link=place_link)
    else:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        placement.sweep([dst])              # a killed earlier copy's temporary file (not modified for an hour)
        placement.copy(src, dst, times=True)


def stage_publish(u, item, ctx, f, sides=()):
    """Copy the attempt into <out>/attempts/<attempt>.part in today's collect layout, then place its side products
    (``sides``: [(path, final)] - outside the attempt), then publish the attempt by one directory rename. Every file goes
    through core/placement (checked against its source before it is placed); a refusal anywhere before the rename removes
    the .part tree and publishes nothing (side products placed before it stay, named in the refusal). An attempt already
    published refuses: with its register row (once only), or - an earlier run stopped between the publish and the register
    append - without one, named with how to recover. The register row is appended by the caller (after_detect)."""
    from exopipe.phase3.core.record import Refusal
    att, label = f['attempt'], f['label']
    dest = os.path.join(ctx['out'], 'attempts', os.path.basename(att))
    if os.path.exists(dest):
        reg = os.path.join(ctx['out'], f'published_{item.stokes}.csv')
        if any(t == f.get('att_tag') for _h, t in _ATTS.register_rows(reg, item.cell)):
            raise Refusal(f'{dest} exists and {reg} registers it - an attempt is published once')
        raise Refusal(f'{dest} is published but {reg} has no row for it (cell {item.cell}, attempt {f.get("att_tag")}): an '
                      f'earlier run stopped between the publish and the register append. To recover, move {dest} out of '
                      f'{os.path.dirname(dest)} (e.g. to {dest}.unregistered) and run the unit again - it is published anew')
    if os.path.lexists(dest + '.part'):         # a killed earlier run's partial copy (never published; the unit holds the
        shutil.rmtree(dest + '.part')           # cell lock): this unit's own scratch
        u.note(f'publish: a killed earlier run\'s unpublished {dest}.part removed before the copy')
    os.makedirs(dest + '.part')
    links = AF.Links(att, dest + '.part', f['carried']) if f.get('carried') else None
    from exopipe.phase3.lib.search import removal_rules as RR
    names = [f'Run_{label}', 'transients', f'{item.cell}.log', f'{item.cell}.base.log', f'{item.cell}.inc.log',
             'fit_positions.csv', 'fit_positions_summary.json', f'pbcorr_missing_{item.lst}_{item.scope}.csv',
             RR.RULES_RECORD,                    # B-02: the rules the attempt was searched under (an append reads its base's)
             RR.ADOPTION_RECORD, RR.REPRODUCTION_RECORD]   # option B: an adopted attempt's adoption, carried into every append
    done = []
    try:
        for n in names:
            if os.path.exists(os.path.join(att, n)):
                _copy_into(os.path.join(att, n), os.path.join(dest + '.part', n), place_link=links and links.place)
                done.append(n)
        if links is not None:                   # the files not staged, the record of the links, its content test before the publish
            links.place_not_staged()
            ok, _n, why = AF.links_test(links.write(os.path.basename(dest)), base=f['carried']['base'], publishing=True)
    except (placement.PlacementRefusal, OSError) as e:    # nothing published: the partial copy (this call's own directory) goes
        shutil.rmtree(dest + '.part', ignore_errors=True)
        raise placement.PlacementRefusal(f'{e} - the attempt is not published: {dest}.part (with {done or "nothing"} copied '
                                         f'before it) removed') from e
    if links is not None:
        f['links'] = links.summary()
        if not ok:
            shutil.rmtree(dest + '.part', ignore_errors=True)
            raise Refusal(f'{AF.LINKS_RECORD}: {why} - the attempt is not published: {dest}.part removed')
    placed = []
    try:                                        # the side products, before the attempt is published
        for p, final in sides:
            _copy_into(p, final)
            placed.append(final)
    except placement.PlacementRefusal as e:
        shutil.rmtree(dest + '.part', ignore_errors=True)
        raise placement.PlacementRefusal(f'{e} - the attempt is not published ({dest}.part removed); the side products '
                                         f'placed before this one stay: {placed or "none"}') from e
    os.replace(dest + '.part', dest)        # a directory rename: its files were placed into it one by one (above)
    return dest


def register_row(out, item, att_tag, dest=None):
    """Append the row of the published attempt ``att_tag`` to <out>/published_<S>.csv under its lock. A rebase step
    (item.rebase) whose chain register is this one is checked again under the lock (rebase_head_moved): a register that moved
    between the check before the publish and here refuses, the published ``dest`` named with how to recover."""
    from exopipe.phase3.core.record import Refusal
    p = os.path.join(out, f'published_{item.stokes}.csv')
    with open(p + '.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            if item.rebase is not None and os.path.realpath(item.rebase['register']) == os.path.realpath(p):
                why = rebase_head_moved(item)
                if why:
                    raise Refusal(f'{why}; {dest} was published before the register moved and has no row: move it out of '
                                  f'{os.path.dirname(dest or p)} (e.g. to {dest}.unregistered)')
            with open(p, 'a') as fh:
                fh.write(f'{item.cell},{_host()},{att_tag}\n')
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)
    return p


def record_outputs(u, pairs, verified):
    """pairs = [(staged path, final path, class, ctx)]. A file verified on the staged attempt is recorded at its final path with
    those results (the copy is byte-identical); anything else is tested now."""
    for staged, final, cls, tctx in pairs:
        if not _tests_registered(cls):
            u.add_output(final, cls, test=False)
            u.note(f'{cls}: no content test registered yet ({os.path.basename(final)} recorded untested)')
            continue
        if staged in verified and verified[staged] is not None:
            u.add_output(final, cls, test=False)
            for r in verified[staged]:
                u.check(r['name'], r['passed'], r['value'], r['detail'], cls=cls, path=final)
        else:
            u.add_output(final, cls, **tctx)


def _legacy_code_changed(rec):
    out = []
    for path, h in ((rec or {}).get('meta') or {}).get('legacy_code', {}).items():
        try:
            if hashlib.sha1(open(path, 'rb').read()).hexdigest()[:12] != h:
                out.append(path)
        except OSError:
            out.append(path)
    return out


# =====================================================================================================================
# the unit
# =====================================================================================================================

def run_unit(u, item, stages, ctx):
    from exopipe.phase3.core.record import Refusal
    c = _cfg()
    if item.mode == 'rebase':
        u.meta['mode'] = item.mode
        return run_rebase(u, item, stages, ctx)
    f = preflight(item, ctx, u=u, fix=not ctx['dry_run'])
    u.meta.update(mode=item.mode, notes_preflight=f['notes'], gates=[list(g) for g in f['gates']])
    for n in f['notes']:
        u.note(n)
    if f.get('base_attempt'):
        u.meta['base_attempt'] = f['base_attempt']
    if ctx['dry_run'] or stages == ['preflight']:
        print_plan(item, f, stages, ctx)
        return f
    if item.mode == 'replay':
        bad = [s for s in stages if s not in ('preflight', 'fit', 'verify')]
        if bad:
            raise Refusal(f'replay runs fit and verify only (not {bad})')
        rdir = os.path.join(ctx['out'], 'replay', os.path.basename(f['attempt'].rstrip('/')))
        fit_csv = os.path.join(rdir, 'fit_positions.csv')
        if 'fit' in stages and stage_fit(u, item, ctx, f, fit_csv) is not None:
            u.add_output(fit_csv, 'detection_positions', tier=TIER, attempt=f['attempt'])
        if 'verify' in stages:
            outs = [o for o in outputs_of(item, ctx, f) if o[1] != 'detection_positions']
            g = os.path.join(os.path.dirname(os.path.dirname(f['attempt'].rstrip('/'))), 'parent_catalogs',
                             f'master_R075_{item.cell}.gaul.csv')
            sides = [(g, 'master_catalog', {}, g)] if os.path.exists(g) else []
            res, failed = stage_verify(u, item, ctx, f, outs, sides, raise_on_fail=False)
            rep = os.path.join(rdir, 'verify_report.csv')
            os.makedirs(rdir, exist_ok=True)
            with open(rep + '.part', 'w', newline='') as fh:
                w = csv.writer(fh)
                w.writerow(['test', 'class', 'path', 'passed', 'value', 'detail'])
                for p, cls, _t in outs + [(a, b, d) for a, b, d, _x in sides]:
                    for r in res.get(p) or [{'name': f'{cls}.(no test registered)', 'passed': True, 'value': '', 'detail': ''}]:
                        w.writerow([r['name'], cls, p, int(bool(r['passed'])), r['value'], str(r['detail'])[:300]])
                        if res.get(p):
                            u.check(r['name'], r['passed'], r['value'], str(r['detail'])[:300], cls=cls, path=p)
            os.replace(rep + '.part', rep)
            u.add_output(rep, 'csv_table', required_columns=('test', 'class', 'path', 'passed'))
            if not sides:
                u.note(f'parent catalogue not found beside the attempt ({g}); not tested')
            if failed:
                raise Refusal('replay verify: ' + '; '.join(failed[:6]) + (f' (+{len(failed) - 6} more)' if len(failed) > 6 else ''))
        return f
    add_inputs(u, item, f)
    if 'quarantine' in stages:
        stage_quarantine(u, item, ctx, f)
    if 'detect' not in stages and 'quarantine' in stages and set(stages) <= {'preflight', 'quarantine'}:
        return f                      # --stages quarantine alone: the launch's quarantine; a later run of it detects
    if 'detect' not in stages:
        raise Refusal('stages without detect operate on an existing attempt: give --replay-attempt DIR|published '
                      '(read-only replay of fit/verify)')
    f['publish'] = 'publish' in stages
    stage_detect(u, item, ctx, f)
    after_detect(u, item, ctx, f, stages)
    return f


def after_detect(u, item, ctx, f, stages):
    """fit, verify, publish and the output records of a unit whose detect stage produced the staged attempt f['attempt']."""
    published_name = None
    if 'publish' in stages:
        published_name = os.path.join(ctx['out'], 'attempts', os.path.basename(f['attempt']))
        u.plan(os.path.join(published_name, 'transients', f'Run_{f["label"]}', 'v_deep_images.csv'), 'image_ledger')
    fit_csv = os.path.join(f['attempt'], 'fit_positions.csv')
    if 'fit' in stages:
        if stage_fit(u, item, ctx, f, fit_csv) is not None and published_name:      # None: search_fit.ON False (recorded)
            u.plan(os.path.join(published_name, 'fit_positions.csv'), 'detection_positions')
    outs = outputs_of(item, ctx, f, fit_csv=fit_csv if 'fit' in stages else None)
    sides = side_outputs(item, ctx, f)
    verified = stage_verify(u, item, ctx, f, outs, sides) if 'verify' in stages else {}
    if 'publish' in stages:
        dest = os.path.join(ctx['out'], 'attempts', os.path.basename(f['attempt']))
        copies, side_pairs = [], []             # the side products' copies, placed BEFORE the attempt is published
        for p, cls, tctx, final in sides:
            if final != p:
                copies.append((p, final))
                if p.endswith('.gaul.csv') and os.path.exists(p + '.gen.json'):
                    copies.append((p + '.gen.json', final + '.gen.json'))
                if cls == 'fp_gate_verdicts':   # the whole v110_out directory, as the fleet (p3s5_search_fleet.sh:235-236)
                    copies += [(q, os.path.join(os.path.dirname(final), os.path.basename(q)))
                               for q in sorted(glob.glob(os.path.join(os.path.dirname(p), '*')))
                               if os.path.isfile(q) and q != p]
                    tctx = dict(tctx, catalog=os.path.join(dest, 'transients', f'Run_{f["label"]}', 'master_catalog.csv'))
            side_pairs.append((p, final, cls, tctx))
        if item.rebase is not None:             # --rebase-adopted: onto the current attempt it planned from only
            why = rebase_head_moved(item)
            if why:
                from exopipe.phase3.core.record import Refusal
                raise Refusal(why)
        from exopipe.phase3.core import outside_code
        outside_code.refuse_changed(f'nothing is published; attempt kept: {f["attempt"]}', u._loaded_code())
        t_pub = time.time()
        dest = stage_publish(u, item, ctx, f, sides=copies)
        u.meta['published_s'] = round(time.time() - t_pub, 1)
        pairs = [(p, os.path.join(dest, os.path.relpath(p, f['attempt'])), cls, dict(tctx, attempt=dest)
                  if cls == 'detection_positions' else {} if cls == 'candidate_stamps' else tctx)     # published: every file is there
                 for p, cls, tctx in outs] + side_pairs
        record_outputs(u, pairs, verified)
        if f.get('links'):                      # the published attempt's own record, tested where it is now
            u.meta['links'] = f['links']
            u.add_output(os.path.join(dest, AF.LINKS_RECORD), 'attempt_links', base=f['carried']['base'])
        reg = register_row(ctx['out'], item, f['att_tag'], dest=dest)
        u.meta.update(attempt=dest, register=reg)
        ctx.setdefault('published', {}).setdefault(item.cell, set()).add(item.stokes)
    else:
        record_outputs(u, [(p, p, cls, tctx) for p, cls, tctx in outs] + [(p, p, cls, tctx) for p, cls, tctx, _ in sides],
                       verified)
        u.meta['attempt'] = f['attempt']
        u.note('not published (publish not among the stages): outputs recorded in node-local scratch')
    return f


def prune_superseded(u, item, ctx):
    """After an append: every attempt of the chain older than the rollback loses its image files (attempt_files.prune;
    search_run.PRUNE_SUPERSEDED, PRUNE_HOLD_FILE). ``u``: the append's unit, ENDED - its record is on disk before the first file
    goes, so a run stopped during the removal leaves a done append, which its rerun lets stand, and the next append finishes
    the removal. Only after an append that is done with every content test passed, never in a rebase or a full search. Under
    the cell lock, taken anew: while another search of the cell holds it nothing is removed. What it did, or why not, is printed
    and added to the unit's record (meta.pruned); it never fails the append."""
    c = _cfg()
    dest, reg = u.meta.get('attempt'), u.meta.get('register')
    if not reg or item.mode != 'incremental' or item.rebase is not None or not c.search_run.PRUNE_SUPERSEDED:
        return
    label = ctx['label']
    try:
        if u.status != 'done' or u.failed_tests():
            done = [dict(attempt=None, pruned=False, why=f'this append ended {u.status}'
                         + (', a content test failed' if u.failed_tests() else '') + ': nothing removed')]
        else:
            with cell_lock(ctx, item, wait=False) as held:
                done = AF.prune(ctx['out'], reg, label, item.cell, item.stokes, os.path.basename(dest), item.lst,
                                os.path.join(c.paths.OPS_ROOT, c.search_run.PRUNE_HOLD_FILE),
                                lambda a: _nights(a, label, item.stokes), by=u.run.run_id) if held else \
                    [dict(attempt=None, pruned=False, why='another search of the cell runs: left to the next append')]
        u.meta['pruned'] = done
        for r in done:
            print(f'{item.name}: ' + (f'PRUNED {r["attempt"]}: {r["files"]} image files in {r["folders"]} directories '
                                      f'removed in {r["seconds"]} s'
                                      + (f', {r["kept_images"]} kept for the night directory of {", ".join(r["kept_for"])}'
                                         if r.get('kept_for') else '') if r['pruned'] else
                                      f'NOT PRUNED {r["attempt"] or ""}: {r["why"]}'), flush=True)
        if done:
            _add_to_record(u, pruned=done)
    except Exception as e:          # noqa: BLE001 - the append is published, registered and recorded: it stands
        print(f'{item.name}: the removal of superseded image files, or its entry in the record, failed '
              f'({type(e).__name__}: {e}); the append stands', flush=True)


def _add_to_record(u, **meta):
    """Add ``meta`` to the record on disk of the ended unit ``u``, which this run wrote: every other field as it is. Raises, the
    record as it was, when the record there is not this run's or cannot be written."""
    from exopipe.phase3.core import record
    p = record.record_path(u.run.out_root, u.run.step, u.name)
    rec = record.load_record(u.run.out_root, u.run.step, u.name)
    if (rec or {}).get('run_id') != u.run.run_id:
        raise RuntimeError(f'{p} is not the record this run wrote')
    record.atomic_write_json(p, dict(rec, meta=dict(rec['meta'], **meta)), durable=True, place=False)


def hygiene(ctx, cell):
    c = _cfg()
    if ctx.get('keep_work') or c.search_run.HYGIENE != 'both-stokes-done':
        return
    if ctx.get('published', {}).get(cell, set()) >= {'I', 'V'}:
        shutil.rmtree(os.path.join(ctx['flow_root'], cell), ignore_errors=True)
        for d in glob.glob(os.path.join(ctx['attempts'], f'{cell}_[IV]_*')):
            shutil.rmtree(d, ignore_errors=True)


def run(args, run):
    """Deep tier entry (steps/search.run dispatches here)."""
    from exopipe.phase3.core import fitsio
    from exopipe.phase3.core.record import NoInput, Refusal
    from exopipe.phase3.steps.search import resolve_stages
    c = _cfg()
    t0 = time.time()
    if getattr(args, 'inject', None):
        raise Refusal('search --tier deep --inject: no production injection-through-search path exists for the deep tier '
                      '(spec Q9; the deep K calibrations inject offline) - refused (gate G4)')
    from exopipe.phase3.lib.search import adopt as AD, gate_population as GP
    listed = [s.strip() for s in (args.stages or '').split(',') if s.strip()]
    backfill = GP.BACKFILL_STAGE in listed
    if backfill and listed != [GP.BACKFILL_STAGE]:
        raise Refusal(f'--stages {GP.BACKFILL_STAGE} runs alone; also listed: {[s for s in listed if s != GP.BACKFILL_STAGE]}')
    if getattr(args, 'gate_backfill_write', False) and not backfill:
        raise Refusal(f'--gate-backfill-write is a switch of --stages {GP.BACKFILL_STAGE} only; this run lists {listed or "all stages"}')
    adopt = AD.STAGE in listed                 # option B step 2: on request, alone
    if adopt and listed != [AD.STAGE]:
        raise Refusal(f'--stages {AD.STAGE} runs alone; also listed: {[s for s in listed if s != AD.STAGE]}')
    if getattr(args, 'adopt_write', False) and not adopt:
        raise Refusal(f'--adopt-write is a switch of --stages {AD.STAGE} only; this run lists {listed or "all stages"}')
    stages = [GP.BACKFILL_STAGE] if backfill else [AD.STAGE] if adopt else resolve_stages(args, c.search.STAGES)
    out = os.path.abspath(run.out_root)
    rebase = bool(getattr(args, 'rebase_adopted', False))
    if rebase and (backfill or adopt):
        raise Refusal(f'--rebase-adopted runs the search\'s own stages, not --stages {",".join(listed)}')
    if rebase and run.resume:
        raise Refusal('--rebase-adopted with --resume: a rebase is one unit per cell and Stokes, planned anew from the chain '
                      'register each time (a refused or failed one publishes nothing)')
    try:
        roots_mode = gate_g3(out, archive=not rebase)   # gate G3: the flag, or the run's allowance key (a rebase: no archive)
    except Refusal:
        run.no_records = True                  # nothing at all under a production tree (not even the run summary)
        raise
    dev = comparison_deviations()
    if dev and production_tree(out):
        raise Refusal(f'COMPARISON key(s) off their production value {dev} refused into the production root {out}')
    if backfill:                               # on request, alone: the beam-gate population of published attempts
        if dev and getattr(args, 'gate_backfill_write', False):
            raise Refusal(f'--gate-backfill-write with COMPARISON key(s) off their production value {dev}: the row would '
                          f'freeze another rule into a published attempt - REFUSED')
        return gate_backfill(args, run, out)
    if adopt:                                  # on request, alone: the adoption overlays of published attempts (option B)
        if dev and getattr(args, 'adopt_write', False):
            raise Refusal(f'--adopt-write with COMPARISON key(s) off their production value {dev}: the overlay would freeze '
                          f'another rule into the adoption - REFUSED')
        return adopt_stage(args, run, out)
    if roots_mode == 'production':
        work = c.search_run.PRODUCTION_WORK_ROOT
        attempts, flow_root, tmp = c.search_run.PRODUCTION_ATTEMPT_ROOT, work, os.path.join(work, '_tmp')
        archive_root = c.paths.PHASE3_ARCHIVE_ROOT
    else:
        wroot = fitsio.scratch_root(args.work)
        work = os.path.join(wroot, c.search_run.WORK_SUBDIR)
        hit = production_tree(work)
        if hit:
            raise Refusal(f'work root {work} is under the production tree {hit} (gate G3)')
        attempts, flow_root, tmp = (os.path.join(work, 'attempts'), os.path.join(work, 'flowroot'), os.path.join(work, 'tmp'))
        archive_root = os.path.join(out, c.search_inputs.ARCHIVE_MIRROR_SUBDIR)
    items = plan_items(args, stages)
    if not items:
        raise NoInput('no deep unit selected')
    mism = literal_mismatches()
    if mism:
        raise Refusal('config is untrue about the in-place engine (engine literals): ' + '; '.join(
            f'{k} = {a!r} but {w} = {b!r}' for k, a, b, w in mism[:5]))
    work_fs = os.path.abspath(work)
    while not os.path.exists(work_fs):              # the filesystem the work root will live on (nearest existing ancestor)
        work_fs = os.path.dirname(work_fs)
    ctx = dict(out=out, work_fs=work_fs,
               attempts=attempts, flow_root=flow_root, tmp=tmp, archive_root=archive_root, dry_run=run.dry_run,
               flow_from=getattr(args, 'deep_flow_from', None), keep_work=getattr(args, 'deep_keep_work', False),
               label=args.run_label or c.search.RUN_LABEL, roots=roots_table(), t0=t0,
               redo_only=roots_mode == 'production' and perhour_redo(args),      # a scratch --out writes nothing of production's
               rebase=rebase, rebase_out=default_out(args) if rebase else None)  # a rebase reads this host's chain register
    if not run.dry_run and stages != ['preflight'] and (('quarantine' in stages and not rebase) or
                                                      ('detect' in stages and archive_write(ctx))):   # a rebase: neither
        launch, rnd = run_launch(ctx)              # ONCE, before any unit: every unit takes this launch and round
        print(f'search deep: launch epoch {launch} ({time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(launch))}), quarantine '
              f'round {rnd} - fixed for this run', flush=True)
    if not run.dry_run:
        for d in (attempts, flow_root, tmp):
            os.makedirs(d, exist_ok=True)
    groups = cell_groups(items)
    workers = unit_workers(args, run, stages, groups)
    print(f'search deep: {len(items)} unit(s); stages {",".join(stages)}; out {out}; work {work}; label {ctx["label"]}; '
          f'engine literals {len(engine_literals())} = config', flush=True)
    refused = 0
    if workers > 1:                                # cells in parallel, each cell's units in turn (run_cells_parallel)
        run_cells_parallel(run, ctx, groups, stages, roots_mode, workers)
    else:
        for g in groups:
            refused += run_cell(run, ctx, g, stages, roots_mode)
    if run.dry_run or stages == ['preflight']:      # plans: 'planned' counts as done; errors and refusals keep their exit
        st = [u.status for u in run.units]
        if 'error' in st:
            return 1
        if refused:
            return 2
        return 3 if st and all(s == 'no-input' for s in st) else 0
    return None


# =====================================================================================================================
# the units of one cell, and cells in parallel (search_run.UNIT_WORKERS)
# =====================================================================================================================

def cell_groups(items):
    """The run's units as [[the units of one cell, in run order]], cells in run order: each run of consecutive units of
    one cell is a group (plan_items lists a cell's units together, Stokes in search.STOKES_ORDER: V before I)."""
    import itertools
    return [list(g) for _cell, g in itertools.groupby(items, key=lambda it: it.cell)]


UNIT_WORKERS_MAX = 6        # a ceiling for --workers: at most 6 Lustre-heavy workers per node (site policy)


def mem_available_gib(path='/proc/meminfo'):
    """This node's MemAvailable (``path``: /proc/meminfo, in kB) in GiB, or None when it cannot be read."""
    try:
        with open(path) as fh:
            for ln in fh:
                if ln.startswith('MemAvailable:'):
                    return int(ln.split()[1]) / 2 ** 20
    except (OSError, ValueError, IndexError):
        pass
    return None


def unit_workers(args, run, stages, groups):
    """How many cells run at once: --workers, else search_run.UNIT_WORKERS, never more than the cells. One (the serial loop)
    for a plan (--dry-run, --stages preflight: their units' statuses are set after the unit) and when a cell would be in
    two groups (never from plan_items: its two groups would race for the cell lock and its V-before-I order)."""
    from exopipe.phase3.core.record import Refusal
    n = getattr(args, 'workers', None)
    n = _cfg().search_run.UNIT_WORKERS if n is None else n          # --workers 0 is refused, never the default
    try:
        n = int(n)
    except (TypeError, ValueError):
        raise Refusal(f'search --tier deep: workers {n!r} is not a whole number - REFUSED') from None
    if not 1 <= n <= UNIT_WORKERS_MAX:
        raise Refusal(f'search --tier deep: {n} workers; 1 to {UNIT_WORKERS_MAX} (each runs one cell\'s units; at most '
                      f'{UNIT_WORKERS_MAX} Lustre-heavy workers per node) - REFUSED')
    if run.dry_run or stages == ['preflight'] or len(groups) < 2:
        return 1
    cells = [g[0].cell for g in groups]
    if len(set(cells)) != len(cells):
        print(f'search deep: a cell in two unit groups ({sorted(c for c in set(cells) if cells.count(c) > 1)[:3]}): '
              f'the units run in turn', flush=True)
        return 1
    return min(n, len(groups))


def _unit_meta(it):
    """The meta of item ``it``'s unit record (run_cell; _killed_unit)."""
    return dict(tier=TIER, cell=it.cell, stokes=it.stokes, mode=it.mode)


def stokes_v_waits(it, ctx):
    """Why the per-hour Stokes V unit ``it`` waits (its nights' admissions.csv rows: core/v_state.py), or None."""
    from exopipe.phase3.lib.search import admitted as ADS
    root = (ctx.get('roots') or {}).get(it.cell)                 # none: the unit's preflight says so
    if it.mode != 'incremental' or it.stokes != 'V' or root is None:
        return None
    return ADS.waiting_v(os.path.join(root, it.cell), it.dates)


def run_cell(run, ctx, cell_items, stages, roots_mode, report=None):
    """The units of one cell in run order (V before I), each under the cell lock, then the cell's hygiene: the serial
    loop's body. ``report`` (a cell worker's, _cell_worker): report() before each unit, report(u) as unit ``u`` opens, stands
    or is skipped by --resume. Returns the number of units refused."""
    from exopipe.phase3.core.record import Waiting
    c = _cfg()
    out = ctx['out']
    refused = 0

    def _cell_end(it):                             # the cell's last unit: its flow work goes (hygiene) on every path
        if not run.dry_run and it is cell_items[-1]:
            hygiene(ctx, it.cell)
    report = report or (lambda u=None: None)
    for it in cell_items:
        report()
        if run.upstream_refused(it.name, tier=TIER, cell=it.cell, stokes=it.stokes):   # refused upstream (core/record.py)
            continue
        # the per-hour deep search into the production roots (the per-hour key: the chain's own step, rerun by `run retry`, or a
        # narrowed redo): a unit the hour's search finished stands (perhour_done, stand); --fresh runs every unit
        _done = (perhour_done(it, out, ctx['label']) if roots_mode == 'production' and not run.fresh
                 and getattr(c, 'allow_key', None) == PERHOUR_KEY else None)
        if _done:
            print(f'per-hour rerun {it.name}: stands ({_done})', flush=True)
            report(stand(run, it, _done, ctx))
            _cell_end(it)
            continue
        _gone = pruned_stands(it, out, ctx['label']) if run.resume and not run.fresh else None
        if _gone:
            print(f'resume {it.name}: skipped ({_gone})', flush=True)
            report(stand(run, it, _gone, ctx))
            _cell_end(it)
            continue
        if run.resume and not run.fresh and it.mode not in ('replay', 'rebase'):
            try:
                pf = preflight(it, ctx, fix=False, resume_probe=True)
                small, big = input_paths(it, pf)
                # bulk: the input SET must be the recorded one (a new epoch product, LOO or V master breaks it: D6); an
                # incremental unit's record also lists its base attempt's tables, re-fingerprinted by resume_check itself
                ok, why = run.resume_check(it.name, inputs=None if it.mode == 'incremental' else small + big,
                                           admitted=pf['admitted'])
                if ok:
                    from exopipe.phase3.core import record
                    ch = _legacy_code_changed(record.load_record(run.out_root, run.step, it.name))
                    if ch:
                        ok, why = False, f'in-place code changed: {ch[:3]}'
            except Exception as e:      # any gate or error: the unit runs and records it
                ok, why = False, f'preflight: {e}'
            print(f'resume {it.name}: {"skipped" if ok else "not skipped"} ({why})', flush=True)
            if ok:
                u = run.unit(it.name, tier=TIER, cell=it.cell, stokes=it.stokes)
                u.status, u.reason = 'skipped-valid', why
                ctx.setdefault('published', {}).setdefault(it.cell, set()).add(it.stokes)
                report(u)
                _cell_end(it)
                continue
        with run.unit(it.name, **_unit_meta(it)) as u:
            report(u)
            _wait = stokes_v_waits(it, ctx)
            if _wait:
                print(f'WAITING {it.name}: {_wait}', flush=True)
                raise Waiting(_wait)
            with cell_lock(ctx, it):
                run_unit(u, it, stages, ctx)
        if (run.dry_run or stages == ['preflight']) and u.status == 'no-input' and u.reason.startswith('no output written'):
            u.status, u.reason = 'planned', 'preflight passed (plan only)'    # records are not written for a plan
            continue
        if u.status == 'refused':
            refused += 1
            print(f'REFUSED {it.name}: {u.reason}', flush=True)
        elif u.status in ('error', 'no-input'):
            print(f'{u.status.upper()} {it.name}: {u.reason[:300]}', flush=True)
        if u.meta.get('register'):                 # published: the removal, after the unit's record is on disk
            prune_superseded(u, it, ctx)
        _cell_end(it)
    return refused


_UNIT_META = ('tier', 'cell', 'stokes', 'mode', 'subband')    # a unit's identity in the step's run (step outcome, summary)


def _unit_summary(u):
    """What the step's own process keeps of a unit a cell worker ran (the worker wrote its record): the fields the run
    summary (record.Run.write_summary), the exit code and the runner's step outcome (runner.step_outcome) read."""
    return dict(name=u.name, meta={k: u.meta[k] for k in _UNIT_META if k in u.meta}, status=u.status, reason=u.reason,
                planned=dict(u.planned), refused_items=list(u.refused_items), upstream=getattr(u, 'upstream', None))


def _unit_of(run, d):
    from exopipe.phase3.core.record import UnitRecord
    u = UnitRecord(run, d['name'], d['meta'])
    u.status, u.reason = d['status'], d['reason']
    u.planned, u.refused_items, u.upstream = d['planned'], d['refused_items'], d['upstream']
    return u


def _exc_payload(e):
    """A worker's exception, as the step's process raises it again (_raise_worker)."""
    import traceback
    from exopipe.phase3.core import record as R
    kind = ('refused' if isinstance(e, R.Refusal) else 'no-input' if isinstance(e, R.NoInput)
            else 'interrupted' if isinstance(e, KeyboardInterrupt) else 'error')
    return dict(kind=kind, cls=type(e).__name__, text=str(e),
                tb=''.join(traceback.format_exception(type(e), e, e.__traceback__))[-4000:])


def _raise_worker(cell, pid, exc):
    """Raises, in the step's process, what a cell worker's run of its units raised (exc: _exc_payload): a refusal or no-input
    as such (a space refusal stops the step: SpaceRefused), anything else as an error of the step naming the worker."""
    from exopipe.phase3.core import record as R
    if exc['kind'] == 'refused':
        cls = {'SpaceRefused': R.SpaceRefused, 'UpstreamRefused': R.UpstreamRefused}.get(exc['cls'], R.Refusal)
        raise cls(exc['text'])
    if exc['kind'] == 'no-input':
        raise R.NoInput(exc['text'])
    raise RuntimeError(f'the cell worker of {cell} (pid {pid}) ended its units on {exc["kind"]} {exc["cls"]}: {exc["text"]} '
                       f'(its traceback is in the log above; its unit records name the unit)')


def _cell_worker(conn, notes, run, ctx, cell_items, stages, roots_mode):
    """A forked process that runs one cell's units (run_cell) for the step, as the serial loop would: the step's run, ctx and
    config as they were at the fork; each unit writes its own record. It owns its fallback events (core.fallback.own_events)
    and runs under the CLI's SIGTERM handling (cli._sigterm_interrupts: a SIGTERM ends its descendants, then interrupts its
    unit, which is recorded 'interrupted' and rolled back as in the step's own process; the step's handler leaves the worker
    and its tree to it: cli.own_tree). It sends the step each finished unit ('unit': _unit_summary) and, at its end, its
    fallback events outside its units and its exception ('end': _exc_payload). Outside that channel, in ``notes`` (a file of
    the step's without a name; one JSON line each), it notes its map refusal file and each unit as it opens, stands or is
    skipped by --resume: what the step reads (_read_notes) should the worker end without its end message."""
    import traceback
    from exopipe.phase3 import cli
    from exopipe.phase3.core import fallback
    cli.own_tree_end()              # the step's other cell workers are not this worker's to leave alone
    sent = [len(run.units)]
    exc, mark = None, None

    def note(d):
        notes.write((json.dumps(d) + '\n').encode())
        notes.flush()

    def report(u=None):
        if u is not None:
            note(dict(_unit_summary(u), t0=u.t0))
            return
        # run_cell calls this between units only: every unit in run.units has ended (its record written)
        while sent[0] < len(run.units):
            conn.send(('unit', _unit_summary(run.units[sent[0]])))
            sent[0] += 1
    try:
        fallback.own_events()
        note(dict(map=fallback.own_map_path()))
        mark = fallback.mark()
        with cli._sigterm_interrupts(run.step, second_ends=False):
            run_cell(run, ctx, cell_items, stages, roots_mode, report=report)
    except BaseException as e:      # noqa: B902 - every outcome goes to the step's process, which raises it again
        exc = _exc_payload(e)
        if exc['kind'] in ('error', 'interrupted'):
            traceback.print_exc()
    try:
        report()
        refs, counts = fallback.outside(mark) if mark is not None else ([], {})
        conn.send(('end', dict(exc=exc, refusals=refs, counts=counts)))
    finally:
        fallback.end_own_events()
        conn.close()
        sys.stdout.flush()
        sys.stderr.flush()


_ADMIT_S = 30.0         # run_cells_parallel: seconds from one cell's start to the next look at the memory (one start per look)
_POLL_S = 5.0           # run_cells_parallel: a worker's exit is looked for this often too (a descendant may hold its pipe open)
_STOP_S = 25.0          # run_cells_parallel: the whole stop after the step's interruption ends within this many seconds of it,
                        # counted from the SIGTERM's arrival (cli.Terminated.at) - what the step's handler takes to end the
                        # step's other descendants (up to cli._CHILD_TERM_S + _CHILD_KILL_S), then SIGTERM to the workers,
                        # their handlers' grace for their descendants and their rollbacks, a broken channel's grace, SIGKILL
                        # to the workers left and the end of what they left: inside Slurm's KillWait (30 s,
                        # core/driver._Term), so the step records its units before Slurm's SIGKILL
_KILL_S = 2.0           # run_cells_parallel: the last seconds of _STOP_S: SIGKILL to the workers left, then to what they left
_BROKE_GRACE_S = 15.0   # run_cells_parallel: a cell worker whose channel broke gets SIGTERM, then this long (its handler's
                        # grace for its descendants, then its rollback) before SIGKILL; within _STOP_S once the step is stopping
_SIGINT_WAIT_S = 30.0   # run_cells_parallel: after Ctrl-C, seconds the cell workers have to end on their own before SIGTERM


def _term_caught(pid):
    """True while process ``pid`` catches SIGTERM (/proc/<pid>/status SigCgt): a cell worker does while its units run
    (_sigterm_interrupts; from its first SIGTERM on, a further one does nothing). Before and after, SIGTERM would end it at
    once, its fallback events and end message unsent."""
    import signal
    try:
        with open(f'/proc/{pid}/status') as fh:
            for ln in fh:
                if ln.startswith('SigCgt:'):
                    return bool(int(ln.split()[1], 16) >> (signal.SIGTERM - 1) & 1)
    except (OSError, ValueError, IndexError):
        pass
    return False


def _read_notes(fh):
    """What a cell worker that has ended noted (_cell_worker): (its map refusal file or None, {unit name: the unit as noted,
    status 'running' (it opened) or 'skipped-valid' (it stands, or --resume skipped it)})."""
    fh.seek(0)
    d = [json.loads(ln) for ln in fh.read().decode().split('\n')[:-1]]     # a last line cut short is not a note
    return next((x['map'] for x in d if 'map' in x), None), {x['name']: x for x in d if 'name' in x}


def _killed_unit(run, it, d, pid, code):
    """Item ``it``'s unit, of a cell worker that ended without its end message (SIGKILL at the end of the stop, from outside
    such as the OOM killer, or after its channel broke), when the step did not receive its outcome. ``d``: the worker's note
    of it (_read_notes), or None. A unit that stands or was skipped: as noted, its record of an earlier run untouched. Else as
    in the record this run's worker wrote of it, when there is one. Else, noted open: 'error' / 'interrupted', recorded here
    as a unit interrupted in the step's own process is - but a record that cannot be read may be a valid one: it is left as it
    is. Else (it never opened) None: nothing recorded, as after an error."""
    from exopipe.phase3.core import record
    if d is not None and d['status'] == 'skipped-valid':
        return _unit_of(run, d)
    p, unread = record.record_path(run.out_root, run.step, it.name), ''
    try:
        with open(p) as fh:
            rec = json.load(fh)
        if rec.get('run_id') != run.run_id or rec.get('status') in (None, 'running'):
            rec = None              # an earlier run's, or not final
    except FileNotFoundError:
        rec = None
    except Exception as e:          # noqa: BLE001 - never in the way of the accounting
        rec, unread = None, f'its record cannot be read and is left as it is ({p}: {e!r})'
        print(f'search deep: {it.name}: {unread}', flush=True)
    if rec is None and d is None:
        return None
    u = record.UnitRecord(run, it.name, _unit_meta(it))
    u.upstream = None
    if rec is not None:
        u.status, u.reason = rec['status'], rec.get('reason', '')
        u.planned = {x['path']: x['class'] for x in rec.get('planned') or []}
        u.refused_items = list(rec.get('refused_items') or [])
        return u
    u.t0 = d['t0']
    u._fallback_taken = ([], {})    # its fallback events died with the worker
    u.status, u.reason = 'error', 'interrupted'
    if unread:
        u.reason += f'; {unread}'
        return u
    u.notes.append(f'the cell worker (pid {pid}) ended with exit code {code} before it recorded this unit: recorded by the '
                   f'step\'s process (deep_step.run_cells_parallel)')
    try:
        u._write_outcome()
    except Exception as e:          # noqa: BLE001 - _write_outcome left the unit 'error' (RECORD-WRITE) and no record
        print(f'search deep: {it.name}: {e!r}', flush=True)
    return u


def run_cells_parallel(run, ctx, groups, stages, roots_mode, workers):
    """The groups (cell_groups) on ``workers`` cell workers at once: each a process forked from this one (_cell_worker) - the
    fit stage forks a process pool, which a unit THREAD may not do while another thread holds a lock (the sub-LST search's
    hang of 2026-12-14), so cells run in processes, each forking its own pool from its own single thread. A cell's units
    run in turn in its worker (V before I, each under the cell lock); different cells share nothing but locked appends
    (published_<S>.csv under its lock) and the node-global flow lock. The run keeps every unit in run order (group order,
    then the worker's order), whatever order the cells finish in.

    Memory: the first cell starts at once; a further one only while MemAvailable >= search_run.UNIT_WORKERS_MIN_AVAIL_GIB +
    search_run.UNIT_PEAK_GIB x the cells running, at most one per look, a look _ADMIT_S after the last start.

    A worker that ends on an exception (an error, a refusal) stops the dispatch: no further cell starts and the running ones
    finish. Then, as Run.exit_code ranks them (DESIGN 11.5), the first error in run order is raised (a worker that ended
    without its end message included), else the first refusal (SpaceRefused, UpstreamRefused, Refusal), else the first
    no-input.

    Interrupted (SIGTERM: cli.Terminated; Ctrl-C): the step's handler leaves the workers and their trees alone
    (cli.own_tree). Each worker still running gets one SIGTERM, once it catches it (_term_caught; it does nothing in a worker
    that had one before, sent to the whole process group); its handler ends its descendants (cli._CHILD_TERM_S, then SIGKILL)
    and its unit is rolled back and recorded 'interrupted'. The whole stop ends within _STOP_S of the interruption (one deadline, counted from the SIGTERM's
    arrival, before the step's handler ended its other descendants: cli.Terminated.at): the workers not ended _KILL_S before
    it get SIGKILL, and what they leave is ended in those last seconds. After Ctrl-C (which reaches the workers too from a
    terminal) they first have _SIGINT_WAIT_S to end on their own; a SIGTERM meanwhile starts the stop at once, and a further
    Ctrl-C during the stop does not cut it short (a second SIGTERM ends the step at once, as before).

    A worker whose channel broke (a message that cannot be read) is ended: SIGTERM (unless the step had sent it one), so its
    handler ends its descendants and rolls back its unit, then SIGKILL after _BROKE_GRACE_S. Should the step be interrupted
    meanwhile, the other workers get their SIGTERM then and this one keeps the rest of its grace, both within _STOP_S. A
    worker that ended without its end message (killed: here, or by the OOM killer) leaves its descendants (an engine child,
    a fit pool) to the step, a child subreaper while this runs: they are ended at once (cli._end_descendants, tagged
    ORPHANS; within _STOP_S during a stop), leaving the running workers' trees and the step's pool workers alone, so none
    writes on into the cell's flow directory or holds memory or a lock while the cell is retried. (A process orphaned inside
    a running worker's tree goes to that worker, itself a subreaper under its SIGTERM handling, not to the step.) Each of
    its units whose outcome the step did not receive is kept as the worker's notes (a file of the step's, outside the
    channel: _read_notes) and its record say (_killed_unit): skipped, as this run's record has it, or, for the unit it had
    open, recorded 'error' / 'interrupted' here. A unit that did not open keeps the record it has. Its map refusal file is
    removed."""
    import multiprocessing as mp
    import tempfile
    from multiprocessing.connection import wait
    from exopipe.phase3 import cli
    from exopipe.phase3.core import fallback
    mpc = mp.get_context('fork')
    queue = list(range(len(groups)))
    live = {}                       # read end -> (group index, process)
    procs = {}                      # group index -> its worker
    units = {i: [] for i in range(len(groups))}
    notes = {}                      # group index -> its worker's notes (a file without a name: nothing to remove)
    ends = {}                       # group index -> the worker's end message, or None when it ended without one
    sr = _cfg().search_run
    floor, peak = sr.UNIT_WORKERS_MIN_AVAIL_GIB, sr.UNIT_PEAK_GIB
    held = [False]
    stop_at = [None]                # the monotonic time by which the whole stop has ended (_STOP_S after the interruption)
    termed = set()                  # the workers sent SIGTERM by the step
    print(f'search deep: {len(groups)} cell(s) on {workers} cell workers (search_run.UNIT_WORKERS / --workers); each cell\'s '
          f'units in turn', flush=True)

    def stopping(e):
        """Sets the deadline of the whole stop, once: _STOP_S after interruption ``e`` (a SIGTERM's arrival; Ctrl-C: now)."""
        if stop_at[0] is None:
            stop_at[0] = (getattr(e, 'at', None) or time.monotonic()) + _STOP_S

    def term_all():
        """SIGTERM to each running worker once, while it catches it (_term_caught)."""
        for _r, (i, p) in list(live.items()):
            if p.pid not in termed and p.exitcode is None and _term_caught(p.pid):
                p.terminate()       # SIGTERM to the worker (not reaped: its pid is still its own)
                termed.add(p.pid)
                print(f'search deep: SIGTERM to the cell worker of {groups[i][0].cell} (pid {p.pid})', flush=True)

    def gone(r, broke=None):
        """The worker of read end ``r`` has ended (its pipe at end of file, or its exit seen): it is joined. One whose
        channel broke is ended first (docstring). One that ended without its end message: its descendants are ended."""
        i, p = live.pop(r)
        r.close()
        cell = groups[i][0].cell
        caught = None
        try:
            if broke is not None:   # its messages can no longer be read: it ends here, its unit rolled back by its handler
                sent = p.pid in termed      # by the stop: not a second one, its unit is rolling back
                term = not sent and p.exitcode is None and _term_caught(p.pid)
                print(f'search deep: the cell worker of {cell} (pid {p.pid}): its channel broke ({broke!r}); '
                      + (f'SIGTERM{" sent before" if sent else ""}, SIGKILL after {_BROKE_GRACE_S:.0f} s' if sent or term
                         else 'SIGKILL'), flush=True)
                if term:
                    p.terminate()
                    termed.add(p.pid)
                if sent or term:
                    end = time.monotonic() + _BROKE_GRACE_S
                    while p.exitcode is None:
                        if stop_at[0] is not None:
                            end = min(end, stop_at[0] - _KILL_S)
                        left = end - time.monotonic()
                        if left <= 0:
                            break
                        try:
                            p.join(left)
                        except KeyboardInterrupt as e:  # interrupted meanwhile: the rest of its grace, within the stop's
                            caught = caught or e        # deadline; on SIGTERM the other workers get theirs now
                            if isinstance(e, cli.Terminated):
                                stopping(e)
                                term_all()
        finally:
            if broke is not None and p.exitcode is None:
                p.kill()
            p.join(None if stop_at[0] is None else max(0.5, stop_at[0] - time.monotonic()))
        cli.own_tree_end(p.pid)
        ends.setdefault(i, None)
        if ends[i] is None:
            print(f'search deep: the cell worker of {cell} (pid {p.pid}) ended with exit code {p.exitcode} before its end '
                  f'message: the processes it left are ended', flush=True)
            kw = {}
            if stop_at[0] is not None:   # within the stop's deadline: SIGTERM while its last _KILL_S are not reached, SIGKILL
                left = stop_at[0] - time.monotonic()
                kw = dict(term_s=max(0.0, min(cli._CHILD_TERM_S, left - _KILL_S)))
                kw['kill_s'] = max(0.5, min(cli._CHILD_KILL_S, left - kw['term_s']))
            try:
                cli._end_descendants(run.step, f'left by the cell worker of {cell} (pid {p.pid}), ended without its end '
                                               f'message', tag='ORPHANS', **kw)
            except Exception as e:  # noqa: BLE001 - never in the way of the run's records
                print(f'search deep: ending the processes the cell worker of {cell} left failed: {e!r}', flush=True)
        if caught is not None:
            raise caught            # the step's own interruption (main loop: stop; during the stop, stop() goes on)

    def receive(r):
        i, _p = live[r]
        try:
            msg = r.recv()
        except Exception as e:      # noqa: BLE001 - end of file: the worker ended; anything else: the channel broke
            gone(r, None if isinstance(e, (EOFError, OSError)) else e)
            return
        if msg[0] == 'unit':
            units[i].append(msg[1])
        else:
            ends[i] = msg[1]

    def exited():
        """Workers that exited while their pipe is still open (a descendant holds its write end): what they sent is read."""
        for r, (_i, p) in list(live.items()):
            if p.exitcode is None:
                continue
            while r in live and r.poll(0):
                receive(r)
            if r in live:
                gone(r)

    def listen(timeout):
        for r in wait(list(live), timeout=min(timeout, _POLL_S)):
            receive(r)
        exited()

    def room():
        """Whether a further cell may start (the docstring's memory rule; an unreadable MemAvailable: no)."""
        if not live:
            return True
        a = mem_available_gib()
        need = floor + peak * len(live)
        ok = a is not None and a >= need
        if not ok and not held[0]:
            print(f'search deep: MemAvailable {"unreadable" if a is None else f"{a:.0f} GiB"} < {need} GiB '
                  f'(search_run.UNIT_WORKERS_MIN_AVAIL_GIB {floor} + UNIT_PEAK_GIB {peak} x {len(live)} cell(s) running): '
                  f'no further cell starts until it is back', flush=True)
        held[0] = not ok
        return ok

    def start():
        i = queue.pop(0)
        r, w = mpc.Pipe(duplex=False)
        notes[i] = tempfile.TemporaryFile()
        p = mpc.Process(target=_cell_worker, args=(w, notes[i], run, ctx, groups[i], stages, roots_mode),
                        name=f'deep-search-cell-{groups[i][0].cell}')
        p.start()
        cli.own_tree(p.pid)         # the step's SIGTERM handler leaves it and its tree to the worker's own (stop)
        w.close()
        live[r] = (i, p)
        procs[i] = p
        print(f'search deep: cell {groups[i][0].cell} ({len(groups[i])} unit(s)) on cell worker pid {p.pid}', flush=True)

    def failed():
        return any(e is None or e['exc'] is not None for e in ends.values())

    def drain(deadline):
        while live:
            left = _POLL_S if deadline is None else deadline - time.monotonic()
            if left <= 0:
                return
            listen(left)

    def stop():
        end = stop_at[0]
        while live:
            term_all()
            left = end - _KILL_S - time.monotonic()
            try:                        # one look at least: what the workers sent meanwhile is read
                listen(max(0.0, min(0.2, left)))
            except KeyboardInterrupt:   # Ctrl-C again: the stop goes on (a second SIGTERM ends the step at once)
                pass
            if left <= 0:
                break
        for _r, (i, p) in list(live.items()):
            if p.exitcode is not None:
                continue
            print(f'search deep: the cell worker of {groups[i][0].cell} (pid {p.pid}) not ended '
                  f'{_STOP_S - _KILL_S:.0f} s after the interruption: SIGKILL', flush=True)
            p.kill()
        end = max(end, time.monotonic() + 1.0)      # the workers just SIGKILLed are joined (gone)
        while live and time.monotonic() < end:
            try:
                drain(end)
            except KeyboardInterrupt:
                pass
    next_look = 0.0
    try:                            # a killed worker's descendants come to this process, which ends them (gone)
        reaper = cli._child_subreaper(True)
    except OSError as e:
        reaper = None
        print(f'search deep: {e}: the descendants of a killed cell worker go to init and are not ended', flush=True)
    try:
        while queue or live:
            can = bool(queue) and len(live) < workers and not failed()
            if can and (not live or time.monotonic() >= next_look):
                if room():
                    start()
                next_look = time.monotonic() + _ADMIT_S
                continue
            if not live:
                break
            listen(max(0.0, next_look - time.monotonic()) if can else _POLL_S)
    except KeyboardInterrupt as e:
        if not isinstance(e, cli.Terminated) and stop_at[0] is None:   # Ctrl-C: from a terminal it reached the workers too
            try:
                drain(time.monotonic() + _SIGINT_WAIT_S)
            except KeyboardInterrupt as e2:     # SIGTERM (or Ctrl-C again) meanwhile: the stop starts at once
                stopping(e2)
        stopping(e)
        stop()
        raise
    except BaseException:
        drain(None)                 # this loop failed, not a unit: the running cells finish and are kept
        raise
    finally:
        try:
            running = {i for i, _p in live.values()}
            for i in range(len(groups)):
                for d in units[i]:
                    run.units.append(_unit_of(run, d))
                e = ends.get(i)
                if e:
                    fallback.absorb(e['counts'], e['refusals'])
                elif i in procs and i not in running:  # ended without its end message (killed, or its channel broke)
                    m, noted = _read_notes(notes[i])
                    if m and os.path.exists(m):
                        try:
                            with open(m, errors='replace') as fh:
                                n = sum(1 for ln in fh if ln.strip())
                            os.remove(m)
                            print(f'search deep: the cell worker of {groups[i][0].cell}: its map refusal file removed '
                                  f'({n} line(s))', flush=True)
                        except OSError as x:
                            print(f'search deep: the cell worker of {groups[i][0].cell}: its map refusal file {m}: {x!r}',
                                  flush=True)
                    got = {x['name'] for x in units[i]}
                    for it in groups[i]:
                        u = (None if it.name in got else
                             _killed_unit(run, it, noted.get(it.name), procs[i].pid, procs[i].exitcode))
                        if u is not None:
                            run.units.append(u)
            for _r, (i, p) in list(live.items()):
                print(f'search deep: the cell worker of {groups[i][0].cell} (pid {p.pid}) still running at the step\'s end',
                      flush=True)
        finally:
            for fh in notes.values():
                fh.close()
            for p in procs.values():
                cli.own_tree_end(p.pid)
            if reaper == 0:
                try:
                    cli._child_subreaper(False)
                except OSError:
                    pass
    first = {}                      # 'error' / 'refused' / 'no-input' -> (group index, its exception)
    for i in sorted(ends):
        x = ends[i]
        if x is None:
            first.setdefault('error', (i, None))
        elif x['exc'] is not None:
            first.setdefault('error' if x['exc']['kind'] in ('error', 'interrupted') else x['exc']['kind'], (i, x['exc']))
    for k in ('error', 'refused', 'no-input'):
        if k in first:
            i, x = first[k]
            cell, pid = groups[i][0].cell, procs[i].pid
            if x is None:
                raise RuntimeError(f'the cell worker of {cell} (pid {pid}) ended with exit code {procs[i].exitcode} without '
                                   f'its end message (killed?); the unit it had open is kept as its record says, else recorded '
                                   f'interrupted')
            _raise_worker(cell, pid, x)
    return None


def gate_backfill(args, run, out):
    """`search --tier deep --stages gate-backfill` (on request, alone): for each selected cell and Stokes, the beam-gate population
    of its published attempt (resolve_published: this --out's register, else production's), reconstructed and checked by
    lib/search/gate_population.backfill_attempt - an attempt published before the search recorded it, so an append can be judged
    by it (R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS (2)). Report only unless --gate-backfill-write: then each accepted row is
    appended to <attempt>/transients/Run_<label>/gate_population.csv - an attempt that already holds the cell's row is left as it
    is ('present': the same content; refused: another), and one under a production tree refuses while paths.PRODUCTION_WRITES is
    False (gate G3). Report only: the row is written under --out (gate_backfill/<attempt>/gate_population.csv, content-tested), the
    attempt untouched. One unit per (cell, Stokes): done (accepted; meta = the row and the reconstruction's counts), refused (the
    reconstruction's reason), no-input (no published attempt). --dry-run: the reconstruction only, nothing written."""
    from exopipe.phase3.core import exclusions
    from exopipe.phase3.core.record import NoInput, Refusal
    from exopipe.phase3.lib.search import admitted as ADS, gate_population as GP, wideband_admission as WBA
    c = _cfg()
    write = bool(getattr(args, 'gate_backfill_write', False)) and not run.dry_run
    items = plan_items(args, ['preflight'])
    if not items:
        raise NoInput('no deep unit selected')
    roots = roots_table()
    factor, mn = float(c.search_detect.BEAM_GATE_RATIO), int(c.search_detect.BEAM_GATE_MIN_NIGHTS)   # the engine's (engine_env)
    ov = [o[0] for o in getattr(c, 'overrides', []) if o[0].split('[')[0] in ('search_detect.BEAM_GATE_RATIO',
                                                                              'search_detect.BEAM_GATE_MIN_NIGHTS')]
    if write and ov:                           # a published attempt's row freezes the ruled factor and minimum only
        raise Refusal(f'--gate-backfill-write with {ov} overridden in this run: the row would freeze another beam-gate rule '
                      f'into the published attempt (its factor is tested only on refused nights) - REFUSED')
    excl = exclusions.load()
    counts = {}
    for it in items:
        if run.upstream_refused(f'gate-backfill_{it.cell}_{it.stokes}', tier=TIER, cell=it.cell, stokes=it.stokes):
            continue   # refused by an earlier step of the chain item: recorded, never opened
        with run.unit(f'gate-backfill_{it.cell}_{it.stokes}', tier=TIER, cell=it.cell, stokes=it.stokes,
                      stage=GP.BACKFILL_STAGE) as u:
            att = resolve_published(it.cell, it.stokes, out)
            if not att:
                raise NoInput(f'{it.cell} {it.stokes}: no published attempt')
            cd = os.path.join(roots.get(it.cell, c.paths.COADD_SB_ROOT), it.cell)
            adm = ADS.nights(cd, it.scope, 'deep')[0]        # {night: its admissions.csv row}
            r, rep = GP.backfill_attempt(att, it.cell, it.stokes, cd, factor, mn,
                                         lambda d, _cd=cd, _it=it: WBA.beam_area(_cd, _it.scope, _it.lst, d), adm,
                                         lambda d, _it=it: excl.is_excluded(_it.lst, _it.scope, d))
            u.meta['gate_backfill'] = dict(rep, row=r)
            u.add_input(att)
            if r is None:
                counts['refused'] = counts.get('refused', 0) + 1
                u.refuse(f'{it.cell} {it.stokes}: {att}: {rep["refused"]}')
            key = r[7] + (' (holds a night excluded now)' if rep.get('excluded_now_in_population') else '')
            counts[key] = counts.get(key, 0) + 1
            rd = sorted(glob.glob(os.path.join(att, 'transients', 'Run_*')))[0]
            have = GP.read(rd, it.lst, it.scope, 'beam')
            if have is not None:
                same = (have['n'], have['median'], have['factor'], have['min_nights'], have['outcome'], have['nights']) == (
                    r[3], float(r[4]) if r[4] else None, float(r[5]), r[6], r[7], r[8].split(';') if r[8] else [])
                if not same:
                    u.refuse(f'{it.cell} {it.stokes}: {rd}/{GP.FILE} holds another beam-gate row ({have["outcome"]}, n '
                             f'{have["n"]}) than the reconstruction ({r[7]}, n {r[3]})')
                u.note(f'{rd}/{GP.FILE}: the row is present (the same content)')
                u.add_output(os.path.join(rd, GP.FILE), 'gate_population', cell=it.cell)
                continue
            if run.dry_run:                    # nothing written
                u.note(f'dry run: {r[7]} n {r[3]} median {r[4] or "-"} (nothing written)')
                continue
            if not write:                      # the report: the row under --out (content-tested), the attempt untouched
                rp = os.path.join(out, 'gate_backfill', os.path.basename(att.rstrip('/')))
                if os.path.exists(os.path.join(rp, GP.FILE)):
                    os.remove(os.path.join(rp, GP.FILE))
                os.makedirs(rp, exist_ok=True)
                GP.append(rp, [r])
                u.add_output(os.path.join(rp, GP.FILE), 'gate_population', cell=it.cell)
                u.note(f'report only: {r[7]} n {r[3]} median {r[4] or "-"} (--gate-backfill-write appends it to {rd})')
                continue
            if not c.paths.PRODUCTION_WRITES and production_tree(rd):
                u.refuse(f'{rd} is under the production tree {production_tree(rd)} and paths.PRODUCTION_WRITES is False (gate G3)')
            GP.append(rd, [r])
            u.add_output(os.path.join(rd, GP.FILE), 'gate_population', cell=it.cell)
    print('gate-backfill: ' + '; '.join(f'{k} {v}' for k, v in sorted(counts.items())) + ('' if write else ' (report only)'),
          flush=True)
    return 2 if any(u.status in ('refused', 'error') for u in run.units) else 0


def adopt_stage(args, run, out):
    """`search --tier deep --stages adopt` (option B step 2, R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED; on request,
    alone): for each selected cell and Stokes, the adoption overlay of its published attempt (resolve_published: this --out's
    register, else production's), rebuilt and checked by lib/search/adopt.reconstruct (the reproduction gate of design (a)).
    REPORT ONLY by default: the overlay is written under <out>/adopt/<archived attempt name>/, laid out exactly as the overlay
    (the same bytes: its adoption.json names ADOPT_ROOT/<name>), and content-tested; a report of an earlier run is replaced.
    --adopt-write: written at search_run.ADOPT_ROOT/<name>/ - only when this run carries the allowance key adopt.ALLOW_KEY
    (cli.PERHOUR_BACKFILLS, an exact command form) and config.run_writes_allowed opens the overlay's path to it
    (paths.PRODUCTION_WRITES_ALLOWED: option B step 3 enters the key after its check), from a clean code tree, with no override of the rules the overlay freezes; WRITTEN
    ONCE: an existing overlay refuses (a changed reconstruction is a new adoption of a new archived attempt). Either way the
    overlay is written to a temporary sibling, content-tested there (adoption on the overlay; frame_noise, gate_population,
    table_pulsar_decisions and refusal_record on its files) and renamed into place only when every test passes. One unit per (cell, Stokes),
    named adopt_<cell>_<S>: done (accepted; meta = the reproduction summary), refused (adopt.Refused's kind and words, or a
    failed content test), no-input (no published attempt). --dry-run: the reconstruction only, nothing written. The archived
    attempt is only read."""
    from exopipe.phase3.core import exclusions, placement, validate
    from exopipe.phase3.core.record import NoInput, Refusal
    from exopipe.phase3.lib.search import adopt as AD, admitted as ADS, gate_population as GP, removal_rules as RR
    from exopipe.phase3.lib.search import tests as _st      # noqa: F401 (registers the content tests)
    from exopipe.phase3.lib.search import wideband_admission as WBA
    c = _cfg()
    write = bool(getattr(args, 'adopt_write', False)) and not run.dry_run
    items = plan_items(args, ['preflight'])
    if not items:
        raise NoInput('no deep unit selected')
    if any(it.mode != 'bulk' for it in items):
        raise Refusal(f'--stages {AD.STAGE} adopts the published attempt of a whole cell: select cells (--cells / --lsts), not '
                      f'--epochs, --nights or --replay-attempt')
    root = os.path.abspath(c.search_run.ADOPT_ROOT)
    if write:
        ov = [o[0] for o in getattr(c, 'overrides', []) if o[0].split('.')[0] in ('search_detect', 'catalog_conform', 'catalog')]
        if ov:
            raise Refusal(f'--adopt-write with {ov} overridden in this run: the overlay would freeze another rule into the '
                          f'adoption - REFUSED')
        if c.allow_key != AD.ALLOW_KEY or not c.run_writes_allowed(os.path.join(root, '_')):
            raise Refusal(f'--adopt-write: the overlays at {root} need the allowance key {AD.ALLOW_KEY!r} (this run: '
                          f'{c.allow_key!r}) entered in paths.PRODUCTION_WRITES_ALLOWED for that root (option B step 3 enters '
                          f'it after its check) - REFUSED (report only without --adopt-write)')
        if str(run.commit).endswith('-dirty') or run.commit in ('', 'unknown', None):
            raise Refusal(f'--adopt-write from the code tree at commit {run.commit!r}: an overlay is written once and names its '
                          f'code\'s commit - a dirty or unknown tree refuses')
    roots = roots_table()
    factor, mn = float(c.search_detect.BEAM_GATE_RATIO), int(c.search_detect.BEAM_GATE_MIN_NIGHTS)   # the engine's (engine_env)
    sx, smin = float(c.search_detect.SANITY_X), int(c.search_detect.SANITY_MIN_NIGHTS)
    epoch = c.catalog_conform.DEEP_ELEV_EPOCH
    excl = exclusions.load()
    G, PCT = AD.table_inputs()
    counts = {}

    def count(k):
        counts[k] = counts.get(k, 0) + 1

    for it in items:
        uname = f'adopt_{it.cell}_{it.stokes}'
        if run.upstream_refused(uname, tier=TIER, cell=it.cell, stokes=it.stokes):
            continue   # refused by an earlier step of the chain item: recorded, never opened
        with run.unit(uname, tier=TIER, cell=it.cell, stokes=it.stokes, stage=AD.STAGE) as u:
            att = resolve_published(it.cell, it.stokes, None if write else out)   # a write: the production register only
            if not att:
                count('no-input')
                raise NoInput(f'{it.cell} {it.stokes}: no published attempt')
            u.add_input(att)
            name = os.path.basename(att.rstrip('/'))
            dst = os.path.join(root, name) if write else os.path.join(out, 'adopt', name)
            if write and not production_attempt(att):
                count('refused: allowance')
                u.refuse(f'{it.cell} {it.stokes}: {att} is not under search_run.COLLECT_ROOTS - an adoption overlay is written '
                         f'only for an attempt of the production register - REFUSED [allowance]')
            if write and os.path.lexists(dst):
                count('refused: written-once')
                u.refuse(f'{it.cell} {it.stokes}: the adoption overlay {dst} exists - REFUSED (an overlay is written once; a '
                         f'changed reconstruction is a new adoption of a new archived attempt) [written-once]')
            if not write and os.path.lexists(os.path.join(root, name)):
                u.note(f'an adoption overlay exists at {os.path.join(root, name)} (report only: not compared)')
            cd = os.path.join(roots.get(it.cell, c.paths.COADD_SB_ROOT), it.cell)
            adm = ADS.nights(cd, it.scope, 'deep')[0]        # {night: its admissions.csv row}
            try:
                files, rep = AD.reconstruct(att, it.cell, it.stokes, cd, adm,
                                            lambda d, _it=it: excl.is_excluded(_it.lst, _it.scope, d),
                                            lambda d, _cd=cd, _it=it: WBA.beam_area(_cd, _it.scope, _it.lst, d), root,
                                            run.commit, factor, mn, sx, smin, epoch, G=G, PCT=PCT,
                                            elev_function=c.catalog_conform.DEEP_ELEV_FUNCTION)
            except AD.Refused as e:
                u.meta['adopt'] = dict(kind=e.kind, refused=str(e), report=json.loads(json.dumps(e.report, default=str)))
                count(f'refused: {e.kind}')
                u.refuse(f'{e} [{e.kind}]')
            u.meta['adopt'] = dict(kind='accepted', summary=json.loads(files[RR.ADOPTION_RECORD])['reproduction'])
            if run.dry_run:
                count('accepted (dry run)')
                u.note('dry run: the reconstruction accepted, nothing written')
                continue
            placement.make_dirs(os.path.dirname(dst))        # ADOPT_ROOT (write) or <out>/adopt (report only)
            tmp = os.path.join(os.path.dirname(dst), f'.{name}.tmp-{os.getpid()}')
            shutil.rmtree(tmp, ignore_errors=True)
            res = []
            try:
                AD.write_files(tmp, files)
                rdr = os.path.join('transients', f'Run_{rep["label"]}')
                plan = [('adoption', '', dict(cell_dir=cd)), ('frame_noise', os.path.join(rdr, RR.FRAME_NOISE), {}),
                        ('gate_population', os.path.join(rdr, GP.FILE), dict(cell=it.cell))]
                plan += [('table_pulsar_decisions', r, {}) for r in files if r == os.path.join(rdr, RR.TABLE_PULSAR)]
                plan += [('refusal_record', r, {}) for r in sorted(files) if os.path.dirname(r) == os.path.join(rdr, 'refusals')]
                for cls, rel, ctx in plan:
                    res += [(cls, rel, ctx, x) for x in validate.run(cls, os.path.join(tmp, rel).rstrip('/'), **ctx)]
                bad = [(cls, x) for cls, _r, _c, x in res if not x['passed']]
                if bad:
                    count('refused: content-test')
                    u.refuse(f'{it.cell} {it.stokes}: the overlay of {name} fails its content test(s): '
                             + '; '.join(f'{x["name"]} ({x["detail"]})' for _c, x in bad[:3]) + ' [content-test]')
                if write:
                    if os.path.lexists(dst):
                        count('refused: written-once')
                        u.refuse(f'{it.cell} {it.stokes}: the adoption overlay {dst} appeared during the run - REFUSED '
                                 f'(written once) [written-once]')
                    if c.allow_key != AD.ALLOW_KEY or not c.run_writes_allowed(dst):
                        count('refused: allowance')
                        u.refuse(f'{it.cell} {it.stokes}: {dst} is not open to the allowance key {AD.ALLOW_KEY!r} [allowance]')
                elif os.path.lexists(dst):
                    shutil.rmtree(dst)         # the report of an earlier run (report only: never the overlay itself)
                os.rename(tmp, dst)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            for cls, rel, ctx, x in res:      # tested on the temporary sibling, before the rename: the same bytes
                p = os.path.join(dst, rel).rstrip('/')
                if not any(o['path'] == os.path.abspath(p) for o in u.outputs):
                    u.add_output(p, cls, test=False, **ctx)
                u.check(x['name'], x['passed'], x.get('value'), x.get('detail', ''), cls=cls, path=p)
            count('accepted')
            u.note(f'{"written" if write else "report only"}: {dst} ({len(files)} files)')
    print(f'search --stages {AD.STAGE}: ' + '; '.join(f'{k} {v}' for k, v in sorted(counts.items()))
          + ('' if write else ' (report only)'), flush=True)
    return 2 if any(u.status in ('refused', 'error') for u in run.units) else 0


@contextlib.contextmanager
def cell_lock(ctx, item, wait=True):
    """One search of a cell at a time on this work root: the flow cache of a cell is never dropped, counted or written while
    another search of the cell runs (p3s5_search_fleet.sh:94,169 wait for any run_deep_cell of the cell; p3s4_incremental_
    fleet.sh:58; dc7910b). An exclusive flock on <flow root>/.<cell>.search.lock, held for the whole unit; a second unit waits.
    Plans (--dry-run) and read-only replays take no lock. Yields True; with ``wait`` False, False (no lock held) when another
    search holds it."""
    if ctx['dry_run'] or item.mode == 'replay':
        yield True
        return
    p = os.path.join(ctx['flow_root'], f'.{item.cell}.search.lock')
    with open(p, 'a') as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if not wait:
                yield False
                return
            print(f'{item.name}: another search of {item.cell} holds {p} - waiting for it to finish', flush=True)
            fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield True
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


# =====================================================================================================================
# the engine child: python -m exopipe.phase3.lib.search.deep_step --child <spec.json>   (started by core.legacy.run)
# =====================================================================================================================

def _child(spec_path):
    import traceback
    spec = json.load(open(spec_path))
    sys.argv = ['search']                      # production: sys.argv=['p3s3'] before the import (lab imports reset argv)
    out, rc = {'status': 'error', 'reason': 'not started'}, 1
    from exopipe.phase3.core.record import Refusal
    try:
        from exopipe.phase3.core import env as E
        E.apply()
        E.legacy()                             # legacy roots on sys.path + the old-name finder (MOVE_LOG decision 1)
        from exopipe.phase3.lib.search.deep_search import run_deep_cell
        kw = dict(label=spec['label'], stokes=spec['stokes'], cadence=spec['cadence'])
        if spec.get('included_dates'):
            kw['included_dates'] = spec['included_dates']
        n = run_deep_cell(spec['lst'], spec['scope'], **kw)
        print(f"P3S3-CELL-DONE {spec['cell']}", flush=True)     # the sentinel today's readers look for (verify_p3s3_stage.py)
        out, rc = {'status': 'done', 'n_written': int(n or 0)}, 0
    except Refusal as e:                       # a named gate of the engine (B-30 fallback sites included): refused, exit 2
        traceback.print_exc()
        out, rc = {'status': 'refused', 'reason': str(e)}, 2
    except RuntimeError as e:
        msg = str(e)
        traceback.print_exc()
        if any(m in msg for m in spec.get('markers', ())):
            out, rc = {'status': 'refused', 'reason': msg}, 2
        else:
            out, rc = {'status': 'error', 'reason': msg}, 1
    except BaseException as e:                 # noqa: B902 - every other outcome is an error, recorded with its text
        traceback.print_exc()
        out, rc = {'status': 'error', 'reason': f'{type(e).__name__}: {e}'}, 1
    finally:
        tmp = spec['result'] + '.part'
        with open(tmp, 'w') as fh:
            json.dump(out, fh)
        os.replace(tmp, spec['result'])
        sys.stdout.flush()
    return rc


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--child':
        sys.exit(_child(sys.argv[2]))
    sys.exit('usage: python -m exopipe.phase3.lib.search.deep_step --child <spec.json> (started by exopipe3 search)')
