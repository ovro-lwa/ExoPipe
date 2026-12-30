"""THE PERIODIC AUDIT PASS OF THE 10-MINUTE CATALOG (R-GREGG-20261222-ELEVEN-ANSWERS-..., answer 7; rulings 1 and 4 of
R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS: "a detection removed by a gate stays removed until the periodic audit pass").

    exopipe3 catalog --tier sublst --audit <id> --audit-ruling <ledger ID> --audit-reason TEXT
             (--audit-nights 07h_2026-12-09 ... | --lsts 07h,08h | --audit-differing) [--audit-accept-missing-searches]
             [--dry-run | --until compare | --stages verify]

WORDS. A *night* is one LST hour of one date, judged by the per-hour item (lib/catalog/incremental_sublst.py). *Arrival order*
is the order in which nights joined the 10-minute grouping (its record's list of night directories). The *served grouping* is
catalog_grouping.SUBLST_DIR. A *verdict* is "kept" (the detection is in the grouping) or "removed" by a named rule.

WHAT IT DOES. Every selected night, and every later night of the same LST (a later night was judged with the earlier ones in its
position-fit pool and rates: *added* nights, named in the plan), is judged again on the current code from an EMPTY directory;
the grouping is made again in arrival order; the builds and views of every hour follow. Units, each with a record:
  audit.plan      the refusals below, then <out>/plan.json, never changed afterwards (the same command continues the audit)
  audit.replay.*  a private grouping R (<out>/replay/grouping) starts from the grouping state as it was before the first audited
                  night and takes every later night in order: an audited night through incremental_sublst.run(until='group')
                  into <out>/<LST>_<arm>/<night>; a night of another LST is CARRIED: same directory, same deep-omission verdicts
                  (deep_omission.carry_night), grouped after the audited ones
  audit.regroup   a private grouping N (<out>/staged/<digest>/grouping): R's partition carried onto the identities already
                  served (grouping mode 'audit': an identity keeps its number with the group that holds most of it)
  audit.views     build, buildv and view of every hour whose detections or groups changed, at N
  audit.compare   every verdict before and after, and every source served under another name -> verdict_changes.csv; THE
                  SERVED-REMOVALS GATE: a served detection or source that disappears, and a detection still kept that its source
                  loses, must be explained by the one rule the named ruling changed (catalog_sublst.AUDIT_RULINGS), with the
                  detection's exact elevation computed again below the floor, or be named in
                  catalog_sublst.AUDIT_APPROVED_REMOVALS; anything else is listed and REFUSES. `--until compare` ends here: a
                  rehearsal, nothing served is touched
  audit.commit    under the exclusive locks of the audited LSTs and the items' lock: nights appended meanwhile are replayed
                  first; data_decisions.csv read again; a sha256 manifest of the old night directories; a checked copy of the
                  served grouping, then the same regrouping there (its table must equal N's byte for byte): THE SWITCH; the
                  changes added to <served grouping>/verdict_changes.csv (the pages' "verdict changed at audit <date>",
                  lib/serve/audit_note.py); its view; the old directories renamed to
                  sublst_nights/_superseded/<LST>_<arm>/<night>.<id> and links to the audited ones at their paths. A switch that
                  fails is undone from the copy at once; one that is cut off leaves a marker (grouping_stage.AUDIT_SWITCH) that
                  refuses every item's grouping, and the same command (also with --until compare) first puts the copy back. After
                  the switch each step looks at its own result first, so an interrupted commit rolls forward
  audit.verify    the completion test, `--stages verify` for anyone: verify() below.
What viewers see changes at the existing switches only: run `pages` and `serve --tier sublst` for the night the commit names.

BEFORE IT IS RUN: STOP THE FEEDER, and let the items of the hours it audits end. The locks above hold only against items of code
that has them (incremental_sublst.lst_lock): an item that started from an older commit runs unseen by them.

REFUSALS OF THE PLAN: no night selected; a night the served grouping does not hold; an appended night, audited or not, that
data_decisions.csv excludes as a whole now, or a grouped detection on a band it excludes now, unless its night is audited (read
fresh, and again at every later step up to the switch); an hour of the grouping, audited or not, whose searches ran under
another size rule than the configured one (the view step refuses it); an hour whose all-nights catalog was made again since the
first audited night was grouped (no grouping state of its detections before that night exists); a missing search (a window stack
exists, the search's records name no such window) unless --audit-accept-missing-searches; an LST whose item is running, by its
lock or by the runner's item records, or without a lock file (no item of this code ran for it yet) unless --audit-feeder-stopped;
no earlier grouping state to start from; no current views.
<out> is sublst_nights/_audit/<id>; the audited nights and R stay there for good (the served grouping reads them).
"""
import collections
import contextlib
import copy
import csv
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile

AUDIT_DIR, SUPERSEDED = '_audit', '_superseded'       # under the root of the night directories
PLAN, REPLAY, INTENT, COMMIT, VERIFY = 'plan.json', 'replay.json', 'commit_intent.json', 'commit.json', 'verify.json'
CHANGES, COMPARE, MANIFEST = 'verdict_changes.csv', 'compare.json', 'superseded_manifest.csv'
AUDITS = '_audits'                                    # in the served grouping: one record per committed audit
STAGES = ('plan', 'replay', 'regroup', 'views', 'compare', 'commit', 'verify')
ALLOW_KEY = 'catalog:sublst:audit'                    # its key in paths.PRODUCTION_WRITES_ALLOWED (cli._audit_key)
STOKES = ('I', 'V')
TIER = '10min'
ID_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]*')
SEARCH_UNFIXED = 'the search\'s records do not name the window'
SERVED_CHANGES = ('verdict', 'source name')           # the changes of verdict_changes.csv the served table and the pages show
NIGHT_RECORD = 'audited_night.json'                   # in an audited night: its audit, and the searches it was judged without
GROUPING_BEFORE = 'grouping_before_'                  # in the staged directory: a copy of the served grouping, and its list <copy>.csv
LIST_COLS = ('file', 'kind', 'size', 'mtime_ns', 'sha256', 'link_target')
STACK_WINDOW, NIGHT_WINDOW = re.compile(r'sublst_.*_w(\d+)\.fits'), re.compile(r'(\d{4}-\d\d-\d\d)T(\d+)')
# A night directory's tables of removed detections: (file, the rule, the column that says why)
REMOVED = (('master_catalog_elevation_floor.csv', 'elevation', 'window_elevation_deg'),
           ('master_catalog_elevation_floor_fitted.csv', 'elevation', 'window_elevation_deg'),
           ('master_catalog_refused.csv', 'tier_rule', 'refusal_reason'),
           ('master_catalog_deepsearch_refused.csv', 'deep_search_gate', 'deep_search_gate'),
           ('master_catalog_fluxscale_refused.csv', 'flux_scale', 'flux_scale_rule'),
           ('master_catalog_ghost_removed.csv', 'ghost', 'reason'),
           ('master_catalog_removed.csv', 'conformance', 'removal_reason'),
           ('selected_all_removed.csv', 'selection', 'removal_reason'))
CHANGE_COLS = ('cand_id', 'lst', 'night', 'band', 'stokes', 'ra', 'dec', 'snr', 'change', 'before', 'before_rule', 'before_reason',
               'after', 'after_rule', 'after_reason', 'exact_elevation_deg', 'identity_before', 'identity_after', 'audit',
               'audit_date', 'ruling', 'reason')
MANIFEST_COLS = ('lst', 'night', 'directory_before', 'directory_after', 'file', 'kind', 'size', 'mtime_ns', 'sha256', 'link_target',
                 'link_target_after')
ELEV_TOL_DEG = 0.001    # the two elevation calculations may differ by this much (the separate one leaves out polar motion and
#                         UT1-UTC, up to 3.7e-4 deg: core/astrometry.elevation_exact_deg); a row this near the floor is counted


def _cfg():
    from exopipe.phase3.config import CFG
    return CFG


def _mods():
    from exopipe.phase3.core import record as rec
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    from exopipe.phase3.lib.catalog import incremental_sublst as IS
    return IS, GS, rec


def _real(p):
    return os.path.realpath(p)


def _json(p):
    with open(p) as f:
        return json.load(f)


def _rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 22), b''):
            h.update(blk)
    return h.hexdigest()


def _write_csv(path, cols, rows):
    from exopipe.phase3.core import placement
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with placement.atomic(path) as tmp, open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(cols), extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def _names(items, n=12):
    items = [str(x) for x in items]
    return ', '.join(items[:n]) + (f' ... ({len(items)} in all)' if len(items) > n else '')


# ---- THE COMMAND LINE --------------------------------------------------------------------------------------------------------
def add_arguments(g):
    g.add_argument('--audit', metavar='ID', help='judge grouped nights of the 10-minute catalog again on the current code, group '
                   'again in arrival order and replace the views (--tier sublst); the name of this audit')
    g.add_argument('--audit-nights', nargs='+', metavar='LST_DATE', help='the nights, e.g. 07h_2026-12-09 (or --lsts: every '
                   'grouped night of those hours)')
    g.add_argument('--audit-differing', action='store_true', help='every grouped night whose recorded elevation rule or size rule '
                   'is missing or is not the current one, or a search of which ran after it was judged')
    g.add_argument('--audit-ruling', metavar='LEDGER_ID', help='the ruling the audit applies (catalog_sublst.AUDIT_RULINGS)')
    g.add_argument('--audit-reason', metavar='TEXT', help='why, for the record and the pages')
    g.add_argument('--audit-accept-missing-searches', action='store_true', help='audit nights although searches of theirs never '
                   'ran (the plan names them; the audit cannot make them)')
    g.add_argument('--audit-feeder-stopped', action='store_true', help='the operator\'s statement that the feeder is stopped and '
                   'no item of the audited hours runs: needed for an hour without a lock file, which no item of this code made yet '
                   '(an item of an older commit holds no such lock)')


OPTIONS = ('audit_nights', 'audit_differing', 'audit_ruling', 'audit_reason', 'audit_accept_missing_searches',
           'audit_feeder_stopped')


def wants(args):
    """Whether this is an audit; an audit option without --audit is refused, never ignored."""
    if getattr(args, 'audit', None):
        return True
    named = ['--' + o.replace('_', '-') for o in OPTIONS if getattr(args, o, None)]
    if named:
        from exopipe.phase3.config import ConfigRefusal               # the command line prints this one as a refusal
        raise ConfigRefusal(f'{", ".join(named)} without --audit <id>')
    return False


def other_arguments(args):
    """The catalog arguments given that are not the audit's: it judges every night as the per-hour item does, so an argument
    of another pass has no place in it."""
    import argparse
    from exopipe.phase3.steps import catalog
    p = argparse.ArgumentParser(prog='catalog')
    catalog.add_arguments(p)
    d = {**vars(p.parse_args([])), **{k: None for k in catalog.SELECTORS}, 'tier': 'sublst', 'fresh': False}
    own = ('audit', 'lsts', 'until_stage', 'stages', 'sublst_grouping') + OPTIONS
    return sorted(k for k, v in d.items() if k not in own and (getattr(args, k, v) or None) != (v or None))


def default_out(args):
    """sublst_nights/_audit/<id>, beside the night directories (config catalog_sublst.NIGHT_DIR)."""
    from exopipe.phase3.config import ConfigRefusal                   # the command line prints this one as a refusal
    IS, _GS, _rec = _mods()
    if not ID_RE.fullmatch(args.audit):
        raise ConfigRefusal(f'--audit {args.audit!r}: letters, digits, ".", "_" and "-" only (it names directories)')
    root = os.path.dirname(os.path.dirname(IS.night_dir('00h', '2000-01-01', getattr(args, 'sublst_arm', None))))
    return os.path.join(root, AUDIT_DIR, args.audit)


# ---- WHAT A NIGHT'S DIRECTORY SAYS --------------------------------------------------------------------------------------------
def night_of(d):
    """The night (date) of a night directory: its name, which its gate record must confirm."""
    IS, _GS, rec = _mods()
    try:
        n = _json(os.path.join(d, IS.GATE_RECORD))['night']
    except (OSError, ValueError, KeyError) as e:
        raise rec.Refusal(f'{d}: no gate record {IS.GATE_RECORD} of a per-hour night ({type(e).__name__}: {e})')
    if n != os.path.basename(_real(d)):
        raise rec.Refusal(f'{d}: its gate record says night {n}')
    return n


def rules_differ(d, lst, arm):
    """Why the rules a night was judged with, as its directory recorded them, are not the current ones ([]: they are): the
    elevation the 25-degree floor used (stage.json beside the stage copies of tier_sublst.FLOOR_STAGES; none before the exact
    elevation) and the size rule of its searches (the merge unit's record, against the LST's configured one)."""
    from exopipe.phase3.lib.catalog import tier_sublst as TS
    from exopipe.phase3.lib.search import size_rule
    _IS, _GS, rec = _mods()
    out, want = [], (TS.FLOOR_ELEV_EPOCH, TS.FLOOR_ELEV_FUNCTION)
    for s in TS.FLOOR_STAGES:
        try:
            r = _json(os.path.join(d, '_records', 'catalog', f'{lst}_{arm}', f'stage_{s}', 'stage.json'))
            got = (r.get('elev_epoch'), r.get('elev_function'))
        except (OSError, ValueError):
            got = None
        if got != want:
            out.append(f'elevation floor ({s}): {"no recorded elevation" if got is None else "/".join(map(str, got))}, current '
                       f'{"/".join(want)}')
    keys = ('rule', 'md5', 'version')
    r = ((rec.load_record(d, 'catalog', f'{lst}_{arm}.merge') or {}).get('meta') or {}).get('size_rule') or {}
    for st in STOKES:                                                 # Stokes V may be judged by a limits file of its own
        was, now = ([x.get(k) or '' for k in keys] for x in (size_rule.record_of(r, st), size_rule.configured_record(TIER, lst, st)))
        if was != now:
            out.append(f'size rule, Stokes {st}: recorded {" ".join(was)}, configured {" ".join(now)}')
    return out


def search_run(lst, band, S, arm, cfg=None, night_dir=None):
    """The run directory of a 10-minute search, <job>/transients/Run_<label>: the published one, or its part of one night a
    night directory was judged with (<night directory>/_side/night_view)."""
    cfg = cfg or _cfg()
    c = cfg.catalog_sublst
    top = os.path.join(night_dir, '_side', 'night_view') if night_dir else c.SEARCH_DIR.format(root=cfg.paths.SUBLST_ROOT, arm=arm)
    return os.path.join(top, f'{lst}_{band}_{S}', 'transients', 'Run_' + c.LABEL.format(hh=lst[:2], arm=arm))


def searched_since(d, lst, arm, cfg=None):
    """['Green I', ...]: the searches whose image ledger (v_deep_images.csv, one row per searched window) has other rows of the
    night now than the part the night directory ``d`` was judged with: they ran, or ran again, after it was judged."""
    from exopipe.phase3.core import cells
    night, out = night_of(d), []
    for b in [x for x in cells.scopes() if x != 'Full']:          # no Full band at 10 minutes
        for S in STOKES:
            then, now = ([tuple(r.items()) for r in _rows(os.path.join(p, 'v_deep_images.csv')) if r['date'][:10] == night]
                         for p in (search_run(lst, b, S, arm, cfg, d), search_run(lst, b, S, arm, cfg)))
            if then != now:
                out.append(f'{b} {S}')
    return out


def missing_searches(lst, nights, arm, cfg=None, night_dir=None):
    """{night: ['Green I', 'Red V (2 of 6 windows never searched)', ...]}: the band and Stokes whose 10-minute search never ran
    on windows of a night although their stacks exist: neither the search's image ledger (v_deep_images.csv, one row per
    searched window) nor its table of refused images (refusals/*_excluded.csv) names them. ``night_dir``: the searches as that
    night directory was judged with them (search_run), instead of the published ones."""
    from exopipe.phase3.core import cells
    cfg = cfg or _cfg()
    from exopipe.phase3.core import v_state
    c, root = cfg.catalog_sublst, cfg.paths.SUBLST_ROOT
    waits = v_state.noted_nights(root, lst)                       # their Stokes V search waits for a co-add: not missing
    out = {n: [] for n in nights}
    for b in [x for x in cells.scopes() if x != 'Full']:          # no Full band at 10 minutes
        for S in STOKES:
            p = search_run(lst, b, S, arm, cfg, night_dir)
            named = [r['date'] for r in _rows(os.path.join(p, 'v_deep_images.csv'))]
            for q in glob.glob(os.path.join(p, 'refusals', '*_excluded.csv')):        # these tables have no header
                with open(q, newline='') as f:
                    named += [x for r in csv.reader(f) for x in r]
            have = {(m.group(1), int(m.group(2))) for m in map(NIGHT_WINDOW.fullmatch, named) if m}
            for n in nights:
                if S == 'V' and n in waits:
                    continue
                d = os.path.join(c.STACK_ROOT.format(root=root, lst=lst), f'{lst}_{n}', b, S)
                want = {int(m.group(1)) for m in map(STACK_WINDOW.fullmatch, os.listdir(d) if os.path.isdir(d) else ()) if m}
                left = {w for w in want if (n, w) not in have}
                if left:
                    out[n].append(f'{b} {S}' + (f' ({len(left)} of {len(want)} windows never searched)' if left != want else ''))
    return {n: v for n, v in out.items() if v}


def record_dirs(gdir):
    """{night directory: where its grouping and deep-omission records of the served grouping lie}, for nights a committed audit
    replayed (<gdir>/_audits/<id>.json, newest last); any other night: its own directory."""
    out = {}
    for a in sorted((_json(p) for p in glob.glob(os.path.join(gdir, AUDITS, '*.json'))), key=lambda a: a['committed']):
        for x in _json(a['replay'])['nights']:
            out[_real(x['dir'])] = x['records']
    return out


def grouping_folder(doc, S):
    """The table folder grouping_<S> the grouping run of a night's record ``doc`` (GROUP_RECORD) made: a later run renamed it
    grouping_<S>.superseded_<UTC of that run>, so it is the first one superseded at or after the end of the night's run, or the
    present one. Its table must have the sha1 the record names."""
    _IS, GS, rec = _mods()
    try:
        fin = re.sub('[-:]', '', _json(doc['run_summary'])['finished'])
    except (OSError, ValueError, KeyError) as e:
        raise rec.Refusal(f'the grouping run of {doc["lst"]} {doc["night"]} left no readable summary {doc.get("run_summary")} ({e})')
    now = GS.group_dir(doc['grouping_dir'], S)
    old = sorted(p for p in glob.glob(now + '.superseded_*') if p.rsplit('_', 1)[1] >= fin)
    want = doc['tables'][S]['sha1']
    for p in (old + [now])[:2]:                                   # two runs within one second: the second folder is this one's
        t = os.path.join(p, GS.DETECTIONS)
        if os.path.isfile(t) and GS.table_digest(t) == want:
            return p
    raise rec.Refusal(f'the Stokes {S} grouping {doc["lst"]} {doc["night"]} was appended by (table sha1 {want[:12]}, finished {fin}) '
                      f'is no longer in {doc["grouping_dir"]}: the audit starts from the state before it. Its superseded folder must '
                      f'be put back (grouping_{S}.superseded_<UTC> folders are kept until every night after them was audited)')


def search_position(r):
    """(RA, Dec) in degrees where the search found a row, as text: peak_ra, peak_dec once the position fit wrote them."""
    return (r['peak_ra'], r['peak_dec']) if r.get('peak_ra') and r.get('peak_dec') else (r.get('ra') or r.get('ra_deg'),
                                                                                         r.get('dec') or r.get('dec_deg'))


def window_of(r):
    """(LST, <night>T<window index>, band, Stokes) of a row of any table of a night: the ghost table has no lst or date column,
    every cand_id carries them (<search>_<LST>_<night>T<k>_<band>_<number>)."""
    m = re.search(r'_(\d\dh)_(\d{4}-\d\d-\d\dT\d\d)_', r['cand_id'])
    return (r.get('lst') or (m and m.group(1)) or '', r.get('date') or (m and m.group(2)) or '', r.get('band') or r.get('subband'),
            r['stokes'])


def night_verdicts(d, lst, grouped, omission):
    """{cand_id: dict(verdict 'kept' | 'removed', rule, reason, row)} of every detection a night directory names. ``grouped``:
    the grouping's rows of the night {cand_id: row}; ``omission``: the decision table it was grouped under. The grouping
    takes master_catalog.csv; a detection the selection dropped after it (selected_all_removed.csv) is removed all the same."""
    out = {}
    for name, rule, col in REMOVED:
        for r in _rows(os.path.join(d, name)):
            why = f'elevation {r.get(col)} deg' if rule == 'elevation' else (r.get(col) or name)
            by = 'excluded' if rule == 'conformance' and why.startswith('excluded epoch') else rule    # catalog/excluded_since.py
            out.setdefault(r['cand_id'], dict(verdict='removed', rule=by, reason=why, row=r))
    for r in _rows(os.path.join(d, 'master_catalog.csv')):
        c = r['cand_id']
        if c in grouped:
            both = out.get(c, {}).get('rule', '')
            if both != 'selection':
                out[c] = dict(verdict='kept', rule='', reason='', row=r, both=both)
        elif omission.omitted(c, r['stokes'], lst):
            BG = _mods()[1]._bg()
            how, low = omission.outcome(c, r['stokes']), omission.floor.get(c)
            out[c] = dict(verdict='removed', row=r, **(
                dict(rule='elevation', reason=f'elevation {low["elevation_deg"]} deg, at its peak {low["elevation_peak_deg"]} deg '
                                              f'(below-floor list)') if how == BG.FLOOR_OUTCOME else
                dict(rule='conformance', reason=low['sun']) if how == BG.SUN_OUTCOME else
                dict(rule='deep_omission', reason='its cell is omitted (deep-omission table)')))
        elif c not in out:
            out[c] = dict(verdict='removed', rule='unexplained', reason='in master_catalog.csv, not in the grouping', row=r)
    for c in set(grouped) - set(out):
        out[c] = dict(verdict='kept', rule='', reason='', row=grouped[c], both='not in the night\'s own tables')
    return out


def exact_elevations(rows):
    """Exact elevation (deg) at the mid-time of each row's own window (tier_sublst.window_exact_elevations): the floor's own
    calculation, from the row's RA and Dec - the position the row was judged at."""
    from exopipe.phase3.lib.catalog import tier_sublst as TS
    el, _miss = TS.window_exact_elevations(TS.legacy_root('exopipe_ops'),
                                           [(*window_of(r), r.get('ra') or r.get('ra_deg'), r.get('dec') or r.get('dec_deg')) for r in rows])
    return [float(x) for x in el]


def elevation_separate_deg(ra_deg, dec_deg, unix):
    """The elevation (deg) calculated another way than the floor's (astropy's AltAz frame): the position precessed to the date
    (CIRS), the hour angle from the Earth rotation angle, and sin(el) = sin(lat) sin(dec) + cos(lat) cos(dec) cos(ha). UT1 is
    taken as UTC and polar motion left out (ELEV_TOL_DEG). ``unix``: one instant."""
    import erfa
    import numpy as np
    import astropy.units as u
    from astropy.coordinates import CIRS, SkyCoord
    from astropy.time import Time
    from exopipe.phase3.core import astrometry as A
    t, loc = Time(float(unix), format='unix', scale='utc'), A._ovro_loc()
    c = SkyCoord(np.asarray(ra_deg, float) * u.deg, np.asarray(dec_deg, float) * u.deg).transform_to(CIRS(obstime=t))
    ha = erfa.era00(t.jd1, t.jd2) + loc.lon.rad - c.ra.rad
    s = np.sin(loc.lat.rad) * np.sin(c.dec.rad) + np.cos(loc.lat.rad) * np.cos(c.dec.rad) * np.cos(ha)
    return np.degrees(np.arcsin(s))


def excluded_now():
    """What data_decisions.csv excludes of the 10-minute tier as it is now: never an earlier reading of the file."""
    from exopipe.phase3.core import exclusions
    return exclusions.for_tier('sublst', fresh=True)


def detections(tables):
    """{cand_id: row} of both Stokes of a grouping's ``tables``."""
    _IS, GS, _rec = _mods()
    return {k: r for S in STOKES for k, r in GS.read_detections(tables[S]['path']).items()}


def excluded_cells(P, det):
    """{(LST, night, band): the number of grouped detections} on the cells of the grouping's rows ``det`` that ``P`` excludes."""
    n = collections.Counter((r['lst'], r['night'], r['band']) for r in det.values())
    return {(L, d, b): k for (L, d, b), k in sorted(n.items()) if P.is_excluded(L, b, d) or P.is_whole_night_excluded(L, d)}


def same_before(was, now, later, first):
    """Refuses unless the detections of the hours and nights grouped before the night ``first`` (LST, night) are the same in the
    grouping rows ``was`` (the one the audit starts from) and ``now`` (the served ones), with their positions and S/N; ``later``:
    that night and every one after it. A new all-nights search of an hour lies at the path of the old one: only this shows it."""
    a, b = ({c: (r['lst'], r['stokes'], r['ra'], r['dec'], r['snr']) for c, r in det.items() if (r['lst'], r['night']) not in later}
            for det in (was, now))
    n = collections.Counter((a.get(c) or b[c])[:2] for c in set(a) | set(b) if a.get(c) != b.get(c))
    if n:
        raise _mods()[2].Refusal(f'{sum(n.values())} detection(s) of the grouping before {first[0]} {first[1]} and of the served one '
                                 f'differ (LST, Stokes, detections: {_names([f"{L} {S} ({k})" for (L, S), k in sorted(n.items())])}): '
                                 f'a catalog grouped before that night, such as an hour\'s all-nights catalog, was made again since. '
                                 f'The grouping state the night was appended to is not one of the present detections, so the night '
                                 f'cannot be audited')


# ---- THE VIEWS' SOURCES, AS lib/serve/served_removals.compare READS A SERVED STATE ------------------------------------------------
def view_sources(roots, build, name=lambda c: c):
    """{(catalog '<LST> <build>_<key>', band, source_id): dict(identity, members, review_dirs)} of the view roots {LST: root};
    ``name``: a detection's name for the comparison (its served cand_id)."""
    from exopipe.phase3.lib.catalog import delta_build as DB
    from exopipe.phase3.lib.catalog import tier_sublst as TS
    out = {}
    for L in sorted(roots):
        for K in TS.SPLIT_KEYS:
            d = os.path.join(roots[L], DB.CAT.format(tag=build, key=K))
            for p in sorted(glob.glob(os.path.join(d, '*_sources_survivors.csv'))):
                band = os.path.basename(p)[:-len('_sources_survivors.csv')]
                mem = collections.defaultdict(set)
                for r in _rows(os.path.join(d, band + DB.MEMBERS)):
                    mem[r['source_id']].add(name(r['cand_id']))
                for r in _rows(p):
                    out[(f'{L} {build}_{K}', band, r['source_id'])] = dict(
                        identity=r.get('group_identity_id') or r.get('identity_id') or '', members=frozenset(mem[r['source_id']]),
                        review_dirs=[])
    return out


def view_digest(L, root, build):
    """dict(root, sources, members, sha256 of every source with its identity and members) of one hour's view."""
    s = sorted([*k, v['identity'], sorted(v['members'])] for k, v in view_sources({L: root}, build).items())
    return dict(root=_real(root), sources=len(s), members=sum(len(x[-1]) for x in s),
                sha256=hashlib.sha256(json.dumps(s).encode()).hexdigest())


def view_faults(root, build):
    """What one hour's view lacks by itself: one of a band's three tables, a surviving source that is not in the master list, a
    source without a member detection, a member row whose source no table names. The member table holds the detections of every
    source: those of the master list, which the survivors are a part of, and those the 7-8 sigma test removed."""
    from exopipe.phase3.lib.catalog import delta_build as DB
    from exopipe.phase3.lib.catalog import tier_sublst as TS
    out = []
    for K in TS.SPLIT_KEYS:
        d = os.path.join(root, DB.CAT.format(tag=build, key=K))
        need = (DB.SURVIVORS, DB.MASTER, DB.MEMBERS)
        for band in sorted({os.path.basename(p)[:-len(x)] for x in need for p in glob.glob(os.path.join(d, '*' + x))}):
            out += [f'{K}/{band}: no {band}{x}' for x in need if not os.path.exists(os.path.join(d, band + x))]
            alive, listed, removed, mem = ({r['source_id'] for r in _rows(os.path.join(d, band + x))} for x in (
                DB.SURVIVORS, DB.MASTER, '_sources_removed_gate78.csv', DB.MEMBERS))
            out += [f'{K}/{band}: {s} survives and is not in the master list' for s in sorted(alive - listed)]
            out += [f'{K}/{band}: {s} has no member' for s in sorted((listed | removed) - mem)]
            out += [f'{K}/{band}: member rows of {s}, no such source' for s in sorted(mem - listed - removed)]
    return out


class _Audit:
    def __init__(self, args, run):
        IS, GS, rec = _mods()
        self.args, self.run, self.cfg = args, run, run.cfg
        c = self.cfg.catalog_sublst
        self.id, self.arm, self.wait = args.audit, getattr(args, 'sublst_arm', None) or c.ARM, c.NIGHT_LOCK_WAIT_S
        self.out = os.path.abspath(run.out_root)
        if not ID_RE.fullmatch(self.id) or os.path.basename(self.out) != self.id \
                or os.path.basename(os.path.dirname(self.out)) != AUDIT_DIR:
            raise rec.Refusal(f'the audit {self.id!r} writes in <night directories>/{AUDIT_DIR}/{self.id}, not {self.out}')
        self.nights_root = os.path.dirname(os.path.dirname(self.out))
        self.gdir = os.path.abspath(getattr(args, 'sublst_grouping', None) or GS.sublst_dir(self.cfg))
        self.R = os.path.join(self.out, 'replay', 'grouping')
        self.plan = None

    # ---- the served grouping ----
    def lock(self, held, what):
        IS, _GS, _rec = _mods()
        return contextlib.nullcontext() if held else IS.night_lock_read(self.gdir, self.wait, f'audit {self.id} ({what})')

    def read(self, gdir):
        """What the latest grouping runs of ``gdir`` recorded, both Stokes assembled from the same directories."""
        _IS, GS, rec = _mods()
        got = {}
        m = self.marker() if gdir == self.gdir else None
        if m and m['audit'] != self.id:
            raise rec.Refusal(f'the audit {m["audit"]} was cut off while it replaced the served grouping {gdir} ({m["written"]}): '
                              f'give its command again first (with --until compare it only puts the grouping back)')
        try:
            for S in STOKES:
                runs, nights, (table, sha) = GS.recorded_inputs(gdir, S, with_table=True)
                got[S] = (dict(hours={L: _real(D) for L, D in runs.items() if D}, nights=[[L, _real(D)] for L, D in nights],
                               omission=GS.recorded_omission_ref(gdir, S)), dict(path=table, sha1=sha))
        except GS.StageRefusal as e:
            raise rec.Refusal(f'the 10-minute grouping {gdir}: {e}')
        if got['I'][0] != got['V'][0]:
            raise rec.Refusal(f'the Stokes I and V groupings in {gdir} were assembled from different directories or decision tables')
        return dict(got['I'][0], tables={S: got[S][1] for S in STOKES})

    def marker(self):
        """The marker an unfinished switch left in the served grouping (switch), or None."""
        p = os.path.join(self.gdir, _mods()[1].AUDIT_SWITCH)
        return _json(p) if os.path.exists(p) else None

    def new_dir(self, L, n):
        return os.path.join(self.out, f'{L}_{self.arm}', n)

    def night_path(self, L, n):
        return os.path.join(self.nights_root, f'{L}_{self.arm}', n)

    def target(self, nights):
        """[dict(lst, night, dir (in the grouping now), new (in the audited grouping), audited)] of the grouping's nights in
        arrival order, which must begin with the plan's (each audited one from its old or its audited directory)."""
        rec = _mods()[2]
        out, on, was = [], set(), self.plan['sequence']
        for i, (L, D) in enumerate(nights):
            n = night_of(D)
            if self.plan['first'].get(L) == n:
                on.add(L)
            new = self.new_dir(L, n) if L in on else D
            if i < len(was) and ((L, n) != tuple(was[i][:2]) or D not in (was[i][2], _real(new))):
                raise rec.Refusal(f'the served grouping holds {L} {n} from {D} as night {i + 1}; the plan holds {was[i]}: the '
                                  f'grouping was made again since the plan. Start another audit')
            out.append(dict(lst=L, night=n, dir=D, new=_real(new), audited=L in on))
        if len(nights) < len(was):
            raise rec.Refusal(f'the served grouping holds {len(nights)} nights, the plan {len(was)}: start another audit')
        return out

    @staticmethod
    def switched(tgt):
        """Whether the served grouping already holds the audited directories (a commit switched it)."""
        return all(x['dir'] == x['new'] for x in tgt if x['audited'])

    def current_index(self, g):
        """(night directory, its index) of the newest views made under the tables of the grouping ``g``, or None. Every hour's
        view lies in a night directory of ``g`` or is its all-nights one: a view in a directory an audit replaced has no root."""
        from exopipe.phase3.lib.catalog import delta_build as DB
        for d, ix in DB.read_indexes([D for _L, D in g['nights']], inside=True):
            t, roots = ix.get('tables') or {}, [e.get('root') for e in (ix.get('hours') or {}).values()]
            if roots and all(roots) and all((t.get(S) or {}).get('sha1') == g['tables'][S]['sha1']
                   and os.path.abspath(str((t.get(S) or {}).get('path'))) == os.path.abspath(g['tables'][S]['path']) for S in STOKES):
                return d, ix
        return None

    # ---- 1. the plan ----
    def selection(self):
        a, rec = self.args, _mods()[2]
        given = {k: v for k, v in (('nights', getattr(a, 'audit_nights', None)), ('lsts', getattr(a, 'lsts', None)),
                                   ('differing', getattr(a, 'audit_differing', None))) if v}
        if len(given) != 1:
            raise rec.Refusal('name the nights to audit in ONE way: --audit-nights 07h_2026-12-09 ..., --lsts 07h,08h, or '
                              '--audit-differing')
        return given

    def refused_nights(self, nights):
        """Refuses nights data_decisions.csv excludes as a whole now, by name; returns {night: [bands excluded]} of the others."""
        from exopipe.phase3.core import cells
        rec, P = _mods()[2], excluded_now()
        whole = [f'{L}_{n}' for L, n in nights if P.is_whole_night_excluded(L, n)]
        if whole:
            raise rec.Refusal(f'{len(whole)} appended night(s) are excluded by data_decisions.csv since they were grouped: '
                              f'{_names(whole)}. Exclusion is absolute and total: they are neither judged again nor carried into the '
                              f'audited grouping. They must leave the grouping first')
        return {f'{L}_{n}': b for L, n in nights for b in [[b for b in cells.scopes() if P.is_excluded(L, b, n)]] if b}

    @staticmethod
    def excluded_rows(det, what, but=()):
        """Refuses when a grouping's rows ``det`` hold a detection on a cell data_decisions.csv excludes now, by name; ``but``: the
        nights [(LST, night)] this audit will judge again, which drops the cell."""
        bad = [f'{L} {n} {b} ({k})' for (L, n, b), k in excluded_cells(excluded_now(), det).items() if (L, n) not in but]
        if bad:
            raise _mods()[2].Refusal(f'{what} holds detections on {len(bad)} cell(s) data_decisions.csv excludes now (LST, night, '
                                     f'band, detections): {_names(bad)}. Exclusion is absolute and total. An appended night loses an '
                                     f'excluded band when it is judged again: start an audit that names it (each served detection '
                                     f'that goes so is approved by name, catalog_sublst.AUDIT_APPROVED_REMOVALS); an all-nights '
                                     f'pass must be freed of it first')

    def searches(self, nights, accept):
        """The searches that never ran on ``nights`` [(LST, night)]; refuses unless accepted."""
        rec, by, miss = _mods()[2], collections.defaultdict(list), {}
        for L, n in nights:
            by[L].append(n)
        for L in sorted(by):
            miss.update({f'{L}_{n}': v for n, v in missing_searches(L, by[L], self.arm, self.cfg).items()})
        if miss and not accept:
            raise rec.Refusal(f'{sum(map(len, miss.values()))} search(es) of {len(miss)} night(s) never ran although a window stack '
                              f'exists ({SEARCH_UNFIXED}): ' + '; '.join(f'{k}: {", ".join(v)}' for k, v in sorted(miss.items()))
                              + '. The audit judges detections, it cannot make a search: run them first, or give '
                                '--audit-accept-missing-searches')
        return miss

    def accepted(self, x, missing):
        """Refuses searches ``missing`` of the audited night ``x`` that neither this command nor the plan accepted (a night
        appended after the plan was made, or a stack made since)."""
        k = f'{x["lst"]}_{x["night"]}'
        new = [m for m in missing if m not in self.plan['missing_searches'].get(k, [])]
        if new and not getattr(self.args, 'audit_accept_missing_searches', False):
            raise _mods()[2].Refusal(f'{k}: {len(new)} search(es) never ran although a window stack exists, and the plan does not '
                                     f'name them: {", ".join(new)}. Run them first, or give --audit-accept-missing-searches')

    def searched_rules(self, audited, hours):
        """Refuses while the searches of one of the grouping's ``hours`` ran under another size rule than the configured one: the
        night pass refuses such a night (S-G7) after the nights before it were replayed, and the view step refuses the view of
        such an hour, which the new grouping, or a delta catalog made since by an item of another hour, can make it make again."""
        from exopipe.phase3.lib.search import size_rule
        c, bad = self.cfg.catalog_sublst, []
        for L in sorted(set(audited) | set(hours)):
            runs = [(S, d) for S in STOKES for d in sorted(glob.glob(os.path.dirname(search_run(L, '*', S, self.arm, self.cfg))
                                                                     + '/Run_' + c.LABEL.format(hh=L[:2], arm=self.arm)))
                    if os.path.isfile(os.path.join(d, 'v_deep_ledger.csv'))]
            try:
                size_rule.one_rule_of(TIER, runs, lst=L, what=f'the {L} 10-minute searches')
            except RuntimeError as e:
                bad.append(f'{L} cannot be judged again yet: {e}' if L in audited else
                           f'the view of {L} cannot be made again if the audit changes it: {e}')
        if bad:
            raise _mods()[2].Refusal(f'{len(bad)} hour(s) of the grouping were searched under another size rule than the configured '
                                     f'one. Search them again first (an audit of other hours waits for them too). {"; ".join(bad)}')

    def make_plan(self):
        """The plan (module text), read under the items' lock on a read-only descriptor; writes nothing."""
        IS, GS, rec = _mods()
        from exopipe.phase3.core import cells
        from exopipe.phase3.lib.catalog import deep_omission as DO
        a, c = self.args, self.cfg.catalog_sublst
        sel, ruling, reason = self.selection(), getattr(a, 'audit_ruling', None), (getattr(a, 'audit_reason', None) or '').strip()
        if ruling not in c.AUDIT_RULINGS:
            raise rec.Refusal(f'--audit-ruling {ruling}: not in catalog_sublst.AUDIT_RULINGS (ruling -> the one rule whose removals '
                              f'it approves, "" for none; known: {", ".join(sorted(c.AUDIT_RULINGS))})')
        rule = c.AUDIT_RULINGS[ruling]
        if rule not in ('', 'elevation'):
            raise rec.Refusal(f'catalog_sublst.AUDIT_RULINGS: the rule {rule!r} has no separate calculation in audit_sublst.verify')
        if not reason:
            raise rec.Refusal('--audit-reason: say why the nights are judged again (it goes into the record and on the pages)')
        try:
            with self.lock(False, 'plan'):
                g = self.read(self.gdir)
                cur = self.current_index(g)
                recs = record_dirs(self.gdir)
                seq = [[L, night_of(D), D] for L, D in g['nights']]
                partial = self.refused_nights([(L, n) for L, n, _D in seq])
                was = detections(g['tables'])
        except GS.StageRefusal as e:
            raise rec.Refusal(str(e))
        have = {(L, n): i for i, (L, n, _D) in enumerate(seq)}
        why = {}
        if 'nights' in sel:
            try:
                want = [cells.parse_epoch(x) for x in sel['nights']]
            except ValueError as e:
                raise rec.Refusal(f'--audit-nights: {e}')
        elif 'lsts' in sel:
            lsts = [x.strip() for x in sel['lsts'].split(',') if x.strip()]
            want = [(L, n) for L, n, _D in seq if L in lsts]
            none = sorted(set(lsts) - {L for L, _n in want})
            if none:
                raise rec.Refusal(f'--lsts: the served grouping holds no per-hour night of {", ".join(none)}')
        else:
            for L, n, D in seq:
                w, late = rules_differ(D, L, self.arm), searched_since(D, L, self.arm, self.cfg)
                w += [f'searches that ran after the night was judged: {", ".join(late)}'] if late else []
                if w:
                    why[(L, n)] = w
            want = list(why)
        gone = [f'{L}_{n}' for L, n in want if (L, n) not in have]
        if gone:
            raise rec.Refusal(f'the served grouping {self.gdir} does not hold {_names(gone)}: the audit judges grouped nights again; '
                              f'a night never grouped is its own item\'s (catalog --tier sublst --incremental)')
        if not want:
            raise rec.Refusal('no grouped night is selected (every grouped night recorded the current rules and searches): nothing '
                              'to audit')
        first = {}
        for L, n in sorted(want, key=have.get):
            first.setdefault(L, n)
        k = min(have[x] for x in want)
        nights = [dict(lst=L, night=n, dir=D, added=(L, n) not in want, differs=why.get((L, n), []))
                  for i, (L, n, D) in enumerate(seq) if L in first and i >= have[(L, first[L])]]
        names = [(x['lst'], x['night']) for x in nights]
        self.excluded_rows(was, 'the served grouping', but=names)
        self.searched_rules(first, g['hours'])
        miss = self.searches(names, getattr(a, 'audit_accept_missing_searches', False))
        for x in nights:
            if _real(self.night_path(x['lst'], x['night'])) != x['dir']:
                raise rec.Refusal(f'the served grouping reads {x["lst"]} {x["night"]} from {x["dir"]}, not from '
                                  f'{self.night_path(x["lst"], x["night"])}')
        self.busy(sorted(first))
        if cur is None:
            raise rec.Refusal(f'no night directory holds views made under the served tables (sha1 '
                              f'{g["tables"]["I"]["sha1"][:12]}, {g["tables"]["V"]["sha1"][:12]}): the last grouped item, '
                              f'{seq[-1][0]}_{seq[-1][1]}, has not finished its views; run it first (--resume)')
        L, n, D = seq[k]                                              # the state the first audited night was appended to
        doc = _json(os.path.join(recs.get(D, D), IS.GROUP_RECORD))
        if [[x, _real(y)] for x, y in doc['nights']][:-1] != [[x[0], x[2]] for x in seq[:k]]:
            raise rec.Refusal(f'the grouping run of {L} {n} did not append it to the {k} night(s) before it in the served grouping')
        if {x: _real(y) for x, y in doc['hours'].items()} != g['hours']:
            raise rec.Refusal(f'the all-nights directories changed since {L} {n} was grouped: a new all-nights pass has its own state')
        parent = _json(os.path.join(recs.get(D, D), DO.APPEND_DIR, DO.APPEND_RECORD))['parent']
        states, then = {}, {}
        for S in STOKES:
            d = grouping_folder(doc, S)
            p, then[S] = GS.state_path(os.path.join(d, 'state_previous'), TIER, S), dict(path=os.path.join(d, GS.DETECTIONS))
            if not os.path.isfile(p):
                raise rec.Refusal(f'{p}: the grouping state before {L} {n} is missing')
            states[S] = dict(path=p, sha256=_sha256(p))
        same_before(detections(then), was, {(x[0], x[1]) for x in seq[k:]}, (L, n))
        from exopipe.phase3.core.record import utcnow
        return dict(version=1, audit=self.id, date=utcnow()[:10], written=utcnow(), ruling=ruling, rule=rule, reason=reason,
                    selection=sel, arm=self.arm, grouping_dir=self.gdir, first=first, nights=nights, sequence=seq,
                    hours=g['hours'], served_tables=g['tables'], views=cur[0],
                    base=dict(nights=k, states=states, omission=parent),
                    missing_searches=miss, missing_searches_accepted=bool(miss), excluded_bands=partial,
                    feeder_stopped=bool(getattr(a, 'audit_feeder_stopped', False)), argv=list(self.run.argv))

    def busy(self, lsts):
        """Refuses while an item of one of the hours runs: it holds the hour's lock shared, or the runner's records say so
        (running_items); and where no lock can show one (no_lock_file). Looks only, writes nothing."""
        import fcntl
        IS, _GS, rec = _mods()
        self.running_items(lsts)
        for L in lsts:
            p = os.path.join(self.gdir, IS.LST_LOCK.format(lst=L))
            if not os.path.exists(p):
                continue
            fd = os.open(p, os.O_RDONLY)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except (BlockingIOError, PermissionError):
                raise rec.Refusal(f'an item of {L} is running ({os.pread(fd, 400, 0).decode("utf-8", "replace").strip()} holds {p}): '
                                  f'audit the hour when it has ended') from None
            finally:
                os.close(fd)
        self.no_lock_file(lsts)

    def no_lock_file(self, lsts):
        """Refuses an hour without a lock file unless this command says that the feeder is stopped: no item of this code ran for
        it yet, and one of an older commit would run unseen. Asked at the plan and again before the commit makes the files."""
        IS, _GS, rec = _mods()
        none = [L for L in lsts if not os.path.exists(os.path.join(self.gdir, IS.LST_LOCK.format(lst=L)))]
        if none and not getattr(self.args, 'audit_feeder_stopped', False):
            raise rec.Refusal(f'no lock file {IS.LST_LOCK.format(lst="<LST>")} in {self.gdir} for {", ".join(none)}: no item of this '
                              f'code ran for the hour(s) yet, and an item of an older commit would run unseen. Stop the feeder, let '
                              f'the items of the audited hours end, then give --audit-feeder-stopped')

    def running_items(self, lsts):
        """Refuses while the runner's item records (<runner.JOBS_ROOT>/<job>/items/<item>.json) say that an item of one of the
        hours runs in a job of the 10-minute tier: the items of code older than the hours' locks show there only."""
        from exopipe.phase3.core import runner
        rec, root, on = _mods()[2], runner.jobs_root(), []
        mine = re.compile(rf'({"|".join(lsts)})(_.*)?\.json')
        try:
            jobs = sorted(j for j in os.listdir(root) if not j.startswith('_') and os.path.isdir(os.path.join(root, j, 'items')))
            for j in jobs:
                for f in sorted(filter(mine.fullmatch, os.listdir(os.path.join(root, j, 'items')))):
                    r = _json(os.path.join(root, j, 'items', f))
                    if r.get('status') == 'running' and self.tenmin_job(os.path.join(root, j)):
                        on.append(f'job {j}, item {f[:-5]}: {r.get("host")} pid {r.get("pid")}, started {r.get("started")}')
        except (OSError, ValueError) as e:
            raise rec.Refusal(f'the runner\'s item records under {root} cannot be read ({type(e).__name__}: {e}): whether an item of '
                              f'the audited hours runs is unknown')
        if on:
            raise rec.Refusal(f'{len(on)} item(s) of the audited hours run by the runner\'s records: {"; ".join(on)}. Stop the '
                              f'feeder and let them end (a dead worker\'s item stays "running" until `exopipe3 run retry <job> --which '
                              f'running` queues it again)')

    @staticmethod
    def tenmin_job(d):
        """Whether a job of the runner has a step of the 10-minute tier (or cannot be told)."""
        try:
            j = _json(os.path.join(d, 'job.json'))
        except (OSError, ValueError):
            return True
        return 'sublst' in json.dumps([j.get(k) for k in ('chain', 'chain_steps', 'step_argv')])

    def load_plan(self):
        """The plan already written, which this command must name again."""
        rec = _mods()[2]
        p = _json(os.path.join(self.out, PLAN))
        now = dict(selection=self.selection(), ruling=self.args.audit_ruling, reason=(self.args.audit_reason or '').strip(),
                   grouping_dir=self.gdir, arm=self.arm)
        bad = [f'{k}: {v!r}, the plan {p.get(k)!r}' for k, v in now.items() if p.get(k) != v]
        if bad:
            raise rec.Refusal(f'the audit {self.id} is planned already ({os.path.join(self.out, PLAN)}) with other arguments - '
                              f'{"; ".join(bad)}. Give them again to continue it, or another --audit name')
        return p

    def plan_lines(self, p):
        yield f'audit {p["audit"]} ({p["ruling"]}; approves removals by: {p["rule"] or "no rule"}): {p["reason"]}'
        for x in p['nights']:
            k = f'{x["lst"]}_{x["night"]}'
            yield (f'  {k}{" (added: a later night of the LST)" if x["added"] else ""}'
                   + ''.join(f'; {w}' for w in x['differs'])
                   + (f'; searches that never ran: {", ".join(p["missing_searches"][k])}' if k in p['missing_searches'] else '')
                   + (f'; excluded bands: {", ".join(p["excluded_bands"][k])}' if k in p['excluded_bands'] else ''))
        mine = {f'{x["lst"]}_{x["night"]}' for x in p['nights']}
        yield from (f'  {k} (not judged again); excluded bands, of which no detection is grouped: {", ".join(b)}'
                    for k, b in sorted(p['excluded_bands'].items()) if k not in mine)
        if p['feeder_stopped']:
            yield '  the operator says the feeder is stopped (--audit-feeder-stopped)'
        later = p['sequence'][p['base']['nights']:]
        yield (f'  {len(p["nights"])} night(s) judged again, {len(later) - len(p["nights"])} later night(s) of other LSTs carried; '
               f'the grouping starts from the state after {p["base"]["nights"]} night(s)')

    def plan_unit(self):
        rec = _mods()[2]
        path = os.path.join(self.out, PLAN)
        with self.run.unit('audit.plan', stage='plan', tier='sublst', audit=self.id) as u:
            if os.path.exists(path):
                self.plan = self.load_plan()
                u.note('the audit is planned already: continued')
            else:
                self.plan = self.make_plan()
                rec.atomic_write_json(path, self.plan)
            for ln in self.plan_lines(self.plan):
                u.note(ln)
                print(ln, file=sys.stderr)
            u.add_output(path, 'audit_plan')
        return u.status == 'done'

    # ---- 2. the replay ----
    def nested(self, out):
        """A run of the catalog step in a directory of the audit, its records there."""
        rec = _mods()[2]
        r = rec.Run('catalog', list(self.run.argv), out, self.cfg, dry_run=False, resume=True,
                    config_sections=self.run.config_sections)
        r.cores = getattr(self.run, 'cores', None)
        return r

    def item_args(self):
        a = copy.copy(self.args)
        for dest, _flag in _mods()[0].OWN_ARGS:
            setattr(a, dest, None)
        for k in ('audit', 'lsts', 'sublst_builds', 'sublst_view_hours') + OPTIONS:
            setattr(a, k, None)
        a.incremental = True
        return a

    def replay_base(self, u, hours, before):
        """R as it was before the first audited night: the state of then, and one grouping run over the nights of then, which
        must leave every detection in the group the state gives it."""
        IS, GS, rec = _mods()
        from exopipe.phase3.core import placement
        from exopipe.phase3.lib.catalog import grouping as G
        seed = {}
        for S in STOKES:
            b = self.plan['base']['states'][S]
            if _sha256(b['path']) != b['sha256']:
                u.refuse(f'{b["path"]} changed since the plan')
            os.makedirs(self.R, exist_ok=True)
            placement.copy(b['path'], GS.state_path(self.R, TIER, S))
            seed[S] = dict(G.GroupingState.load(self.R, TIER, S).assign)
        IS.grouping_run(self.run, u, self.R, hours, before, self.plan['base']['omission'], what='before the first audited night')
        for S in STOKES:
            now = G.GroupingState.load(self.R, TIER, S).assign
            same = {c: tuple(v[:2]) for c, v in now.items()} == {c: tuple(v[:2]) for c, v in seed[S].items()}
            u.check(f'replay.base.{S}', same, value=len(now), path=GS.recorded_table(self.R, S)[0],
                    detail=f'{len(now)} detection(s), {"each in the group" if same else "NOT each in the group"} of the state '
                           f'{self.plan["base"]["states"][S]["path"]}')
            u.add_output(GS.recorded_table(self.R, S)[0], 'grouping_table', tier=TIER, stokes=S)

    def judge_again(self, u, x):
        """One audited night: the per-hour item, from an empty directory, up to its grouping in R."""
        IS, GS, rec = _mods()
        self.refused_nights([(x['lst'], x['night'])])
        self.accepted(x, missing_searches(x['lst'], [x['night']], self.arm, self.cfg).get(x['night'], []))
        a = self.item_args()
        a.sublst_grouping = self.R
        nrun = self.nested(x['new'])
        try:
            code = IS.run(a, nrun, [f'{x["lst"]}_{x["night"]}'], until=IS.STAGE_GROUP)
        except GS.StageRefusal as e:
            raise rec.Refusal(str(e))
        finally:
            u.meta['night_run'] = nrun.write_summary()
        bad = [f'{y.name} {y.status}: {(y.reason or "")[:400]}' for y in nrun.units if y.status not in ('done', 'skipped-valid')]
        if code or bad:
            u.refuse(f'{x["lst"]} {x["night"]} judged again: ' + ('; '.join(bad) or f'the item ended with exit code {code}'))

    def night_record(self, x):
        """<audited night>/audited_night.json: its audit, and the searches that had not run when it was judged."""
        p = os.path.join(x['new'], NIGHT_RECORD)
        if not os.path.exists(p):
            miss = missing_searches(x['lst'], [x['night']], self.arm, self.cfg, night_dir=x['new']).get(x['night'], [])
            self.accepted(x, miss)
            _mods()[2].atomic_write_json(p, dict(version=1, audit=self.id, lst=x['lst'], night=x['night'], date=self.plan['date'],
                                                 ruling=self.plan['ruling'], reason=self.plan['reason'], missing_searches=miss))
        return p

    def carry(self, u, x, g):
        """One later night of another LST: the same directory, the same verdicts, grouped after the audited ones."""
        IS, GS, rec = _mods()
        from exopipe.phase3.lib.catalog import deep_omission as DO
        rd = self.records(x)
        was = record_dirs(self.gdir).get(x['dir'], x['dir'])
        om = DO.carry_night(g['omission'], x['lst'], x['night'], os.path.join(was, DO.APPEND_DIR, DO.APPEND_RECORD),
                            os.path.join(rd, DO.APPEND_DIR))
        u.meta['omission'] = om
        st = dict(lst=x['lst'], night=x['night'], grouping_dir=self.R, hours=g['hours'], nights_before=g['nights'],
                  frozen_from=g['hours'].get(x['lst']), builds=())
        IS._group(self.run, u, st, x['dir'], g['omission'], om['table'], record_dir=rd)

    def records(self, x):
        return x['new'] if x['audited'] else os.path.join(self.out, 'carried', f'{x["lst"]}_{self.arm}', x['night'])

    def replay(self, tgt):
        """R up to the last of the nights ``tgt``; returns the record replay.json, or None (a unit refused)."""
        IS, GS, rec = _mods()
        k = self.plan['base']['nights']
        want = [[x['lst'], x['new']] for x in tgt]
        try:
            GS._latest_group_record(self.R, 'I')
        except GS.StageRefusal:                                       # no grouping run in R yet
            with self.run.unit('audit.replay.base', stage='replay', audit=self.id) as u:
                self.replay_base(u, self.plan['hours'], [(L, D) for L, D in want[:k]])
            if u.status != 'done':
                return None
        for i, x in enumerate(tgt[k:], k):
            g, item = self.read(self.R), f'{x["lst"]}_{x["night"]}'
            if g['nights'][:i] != want[:i] or (len(g['nights']) > i and g['nights'][i] != want[i]):
                raise rec.Refusal(f'{self.R} holds other nights than the replay\'s first {i + 1}: move it aside and run the audit '
                                  f'again (the night passes stand, the groupings are made again)')
            with self.run.unit(f'audit.replay.{item}', stage='replay', audit=self.id, lst=x['lst'], night=x['night'],
                               how='judged again' if x['audited'] else 'carried') as u:
                p = os.path.join(self.records(x), IS.GROUP_RECORD)
                if len(g['nights']) > i:
                    if not os.path.isfile(p):
                        u.refuse(f'{self.R} holds {item} but {p} is missing (an attempt ended in between): move {self.R} aside and '
                                 f'run the audit again (the night passes stand, the groupings are made again)')
                    u.note('the replayed grouping holds the night already')
                elif x['audited']:
                    self.judge_again(u, x)
                else:
                    self.carry(u, x, g)
                if x['audited']:
                    self.night_record(x)
                self.current_rules(u, x)
                u.add_output(p, 'night_grouping_record', night_dir=x['new'])
                now = self.read(self.R)['nights']
                u.check('replay.night-held', now[:i + 1] == want[:i + 1], value=len(now), path=p,       # more: a continued audit
                        detail=f'R holds {len(now)} night(s), number {i + 1} is {(now[i:i + 1] or ["missing"])[0]}')
            if u.status != 'done':
                return None
        g = self.read(self.R)
        doc = dict(version=1, audit=self.id, grouping_dir=self.R, tables=g['tables'], omission=g['omission'], hours=g['hours'],
                   nights=[dict(lst=x['lst'], night=x['night'], dir=x['new'], records=self.records(x), audited=x['audited'],
                                before=x['dir']) for x in tgt[k:]], grouped=g['nights'])
        with self.run.unit('audit.replay', stage='replay', audit=self.id) as u:
            p = os.path.join(self.out, REPLAY)
            if any(x['audited'] and x['dir'] == x['new'] for x in tgt):
                u.refuse('the served grouping holds audited nights already')      # never reached before a commit
            rec.atomic_write_json(p, doc)
            u.add_output(p, 'audit_replay')
        return doc if u.status == 'done' else None

    def current_rules(self, u, x):
        why = rules_differ(x['new'], x['lst'], self.arm) if x['audited'] else []
        if why:
            u.refuse(f'{x["new"]} was judged under other rules than the current ones ({"; ".join(why)}): the rules changed during '
                     f'the audit. Start another audit')

    # ---- 3. to 5. what the commit would serve, made and compared aside ----
    def prepare(self, held=False):
        """The replay of every night the served grouping holds, then the regrouping, the views and the comparison; returns what
        the commit needs, or None (a unit refused)."""
        before = None
        while True:
            with self.lock(held, 'the served grouping'):
                g = self.read(self.gdir)
                tgt = self.target(g['nights'])
                if before is not None and g['nights'] == before:      # nothing was appended during the replay
                    st = self.stage(g, tgt, rep)
                    break
            before = g['nights']
            rep = self.replay(tgt)
            if rep is None:
                return None
        return st if self.regroup(st) and self.views(st) and self.compare(st) else None

    def stage(self, g, tgt, rep):
        """The staged directory of (this served grouping, this replay), with copies of the served tables and states."""
        _IS, GS, _rec = _mods()
        from exopipe.phase3.core import placement
        later = [(x['lst'], x['night']) for x in tgt[self.plan['base']['nights']:]]
        same_before(detections(rep['tables']), detections(g['tables']), set(later), later[0])
        key = [g['tables'], [[x['lst'], x['new']] for x in tgt], rep['tables'], rep['omission'],
               {S: _sha256(GS.state_path(self.gdir, TIER, S)) for S in STOKES}]
        d = os.path.join(self.out, 'staged', hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12])
        for S in STOKES:
            for src in (g['tables'][S]['path'], GS.state_path(self.gdir, TIER, S)):
                dst = os.path.join(d, 'served', S, os.path.basename(src))
                if not os.path.exists(dst) or _sha256(dst) != _sha256(src):
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    placement.copy(src, dst)
        carrier = [x for x in tgt if x['audited']][-1]
        return dict(dir=d, grouping=os.path.join(d, 'grouping'), served=g, target=tgt, nights=[[x['lst'], x['new']] for x in tgt],
                    omission=rep['omission'], partition=rep['grouping_dir'], hours=g['hours'], carrier=carrier)

    def regroup(self, st):
        IS, GS, rec = _mods()
        from exopipe.phase3.core import placement
        N = st['grouping']
        with self.run.unit('audit.regroup', stage='regroup', audit=self.id) as u:
            try:
                g = self.read(N)
                stands = g['nights'] == st['nights'] and g['omission'] == st['omission']
            except rec.Refusal:
                stands = False
            if not stands:
                if os.path.isdir(N):                                  # an attempt that ended in between; its directory is ours
                    shutil.rmtree(N)
                for S in STOKES:
                    dst = GS.state_path(N, TIER, S)
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    placement.copy(os.path.join(st['dir'], 'served', S, os.path.basename(dst)), dst)
                IS.grouping_run(self.run, u, N, st['hours'], st['nights'], st['omission'], mode='audit', partition=st['partition'],
                                what='with the audited nights')
                g = self.read(N)
            st['tables'] = g['tables']
            for S in STOKES:
                u.add_output(g['tables'][S]['path'], 'grouping_table', tier=TIER, stokes=S)
        return u.status == 'done'

    def make_views(self, u, st, gdir, tables, stages):
        """The views of every hour under the grouping ``gdir``, made in the last audited night's directory (its index
        hour_views.json is the one the pages place from)."""
        IS, _GS, rec = _mods()
        from exopipe.phase3.lib.catalog import delta_build as DB
        x = st['carrier']
        p = os.path.join(x['new'], DB.INDEX)

        def names():
            t = (_json(p).get('tables') or {}) if os.path.exists(p) else {}
            return all((t.get(S) or {}).get('sha1') == tables[S]['sha1'] and os.path.abspath(str((t.get(S) or {}).get('path')))
                       == os.path.abspath(tables[S]['path']) for S in STOKES)
        if names():
            u.note(f'{p} names these tables already')
        else:
            nrun = self.nested(x['new'])
            try:
                got = IS._night_pass(nrun, IS._night_args(self.item_args(), x['lst'], x['night'], st['hours'][x['lst']], gdir, stages),
                                     f'{x["lst"]}_{self.arm}', stages)
            finally:
                u.meta['view_run'] = nrun.write_summary()
            bad = [f'{s} {got[s].status}: {got[s].reason[:500]}' if s in got else f'{s} did not run' for s in stages.split(',')
                   if s not in got or got[s].status not in (('done',) if s == 'view' else ('done', 'no-input'))]
            if bad:
                u.refuse(f'the views under {gdir}: ' + '; '.join(bad))
        u.check('views.tables', names(), value=len(_json(p).get('hours') or {}), path=p, detail=f'{p} names the tables of {gdir}')
        u.add_output(p, 'hour_views_index')

    def views(self, st):
        IS = _mods()[0]
        with self.run.unit('audit.views', stage='views', audit=self.id) as u:
            self.make_views(u, st, st['grouping'], st['tables'], IS.BUILD_STAGES)
        return u.status == 'done'

    # ---- the comparison ----
    def renames(self, st, was, now):
        """What the regrouping's own events say about names: ({new cand_id: the served cand_id of the same detection}, {cand_ids
        that name another detection now}): a search run again since may have given a detection another number."""
        _IS, GS, _rec = _mods()
        same, other = {}, set()
        for S in STOKES:
            with open(os.path.join(GS.group_dir(st['grouping'], S), 'events.jsonl')) as f:
                for e in map(json.loads, f):
                    if e.get('event') == 'remeasured':
                        same[e['cand_id']] = e['cand_id_old']
                    elif e.get('event') == 'reused':
                        other.add(e['cand_id'])
        return same, {c for c in other if c in was and c in now}

    def verdict_changes(self, st):
        """(rows of verdict_changes.csv, problems): every detection of an audited night whose verdict, rule or measurement
        changed; ``problems``: detections outside the audited nights that changed, and two verdicts of one detection."""
        _IS, GS, _rec = _mods()
        BG = GS._bg()
        was, now = {}, {}
        for S in STOKES:
            was.update(GS.read_detections(os.path.join(st['dir'], 'served', S, GS.DETECTIONS)))
            now.update(GS.read_detections(st['tables'][S]['path']))
        same, other = self.renames(st, was, now)
        served_name = lambda c: same[c] if c in same else (f'new:{c}' if c in other else c)     # noqa: E731
        now = {served_name(c): dict(r, new_name=c) for c, r in now.items()}
        O0, O1 = (BG.Omission(o['path'], o['sha256'], o['cells_sha256']) for o in (st['served']['omission'], st['omission']))
        rows, problems, mine, P = [], [], set(), excluded_now()
        for x in [x for x in st['target'] if x['audited']]:
            key = (x['lst'], x['night'])
            g0, g1 = ({c: r for c, r in t.items() if (r['lst'], r['night']) == key} for t in (was, now))
            mine |= set(g0) | set(g1)
            v0 = night_verdicts(x['dir'], x['lst'], g0, O0)
            v1 = {served_name(c): v for c, v in night_verdicts(x['new'], x['lst'], {r['new_name']: r for r in g1.values()}, O1).items()}
            problems += [f'{c} ({x["lst"]} {x["night"]}): kept by the audit and also {v["both"]}' for c, v in v1.items() if v.get('both')]
            for c in sorted(set(v0) | set(v1)):
                none = dict(verdict='absent', rule='not_redetected', reason='in no table of the night', row={})
                if c not in v1 and P.is_excluded(x['lst'], window_of(v0[c]['row'])[2], x['night']):
                    none.update(rule='excluded', reason='data_decisions.csv excludes its band of the night')
                a, b = v0.get(c, none), v1.get(c, none)
                moved = c in v0 and c in v1 and (search_position(a['row']) != search_position(b['row']) or g1.get(c, {}).get(
                    'new_name', c) != c)
                if (a['verdict'] == 'kept') != (b['verdict'] == 'kept'):
                    change = 'verdict'
                elif (a['verdict'], a['rule']) != (b['verdict'], b['rule']):
                    change = 'rule'
                elif moved:
                    change = 'measurement'
                else:
                    continue
                r = b['row'] or a['row']
                pos = search_position(r)
                rows.append(dict(cand_id=c, lst=x['lst'], night=x['night'], band=r.get('band') or r.get('subband'), stokes=r['stokes'],
                                 ra=pos[0], dec=pos[1], snr=r.get('snr'), change=change, before=a['verdict'], before_rule=a['rule'],
                                 before_reason=a['reason'], after=b['verdict'], after_rule=b['rule'], after_reason=b['reason'],
                                 identity_before=g0.get(c, {}).get('identity_id', ''), identity_after=g1.get(c, {}).get('identity_id', ''),
                                 audit=self.id, audit_date=self.plan['date'], ruling=self.plan['ruling'], reason=self.plan['reason'],
                                 judged=r))
        for r, el in zip(rows, exact_elevations([r['judged'] for r in rows])):
            r['exact_elevation_deg'] = '' if el != el else f'{el:.4f}'
        out = sorted(c for c in set(was) ^ set(now) if c not in mine)
        problems += [f'{c}: {"gone from" if c in was else "new in"} the grouping although its night was not judged again' for c in out]
        return rows, problems, (set(was), set(now), served_name)

    def approvals(self, lost, el_floor):
        """{lost cand_id: ''} or the reason it is refused. ``lost``: {cand_id: its verdict_changes row}."""
        c, rule = self.cfg.catalog_sublst, self.plan['rule']
        named = {k for a, k, _ruling in c.AUDIT_APPROVED_REMOVALS if a == self.id}
        out = {}
        for k, r in lost.items():
            if k in named:
                out[k] = ''
            elif not rule or r['after_rule'] != rule:
                out[k] = f'removed by {r["after_rule"]} ({r["after_reason"][:160]}); the ruling approves {rule or "no rule"}'
            elif not (r['exact_elevation_deg'] and float(r['exact_elevation_deg']) < el_floor):
                out[k] = f'removed by the elevation floor, but its exact elevation is {r["exact_elevation_deg"] or "unknown"} deg'
            else:
                out[k] = ''
        return out, named

    def compare(self, st):
        _IS, GS, rec = _mods()
        from exopipe.phase3.lib.catalog import delta_build as DB
        from exopipe.phase3.lib.serve import served_removals as SR
        c, p = self.cfg.catalog_sublst, os.path.join(st['dir'], COMPARE)
        with self.run.unit('audit.compare', stage='compare', audit=self.id) as u:
            self.refused_nights([(x['lst'], x['night']) for x in st['target']])
            self.excluded_rows(detections(st['tables']), 'the audited grouping')
            rows, problems, (was, now, name) = self.verdict_changes(st)
            lost = {r['cand_id']: r for r in rows if r['before'] == 'kept' and r['after'] != 'kept'}
            verdict, named = self.approvals(lost, c.ELEV_FLOOR_DEG)
            refused = list(problems) + [f'{k}: {why}' for k, why in sorted(verdict.items()) if why]
            # the sources: every hour's served build, before (the current views) and after (the views at N)
            cur = self.current_index(st['served'])
            if cur is None:
                u.refuse(f'no views under the served tables of {self.gdir} any more: the last grouped item must finish its views')
            r0 = {L: e.get('root') for L, e in cur[1]['hours'].items()}
            r1 = {L: e.get('root') for L, e in _json(os.path.join(st['carrier']['new'], DB.INDEX))['hours'].items()}
            for side, r in (('served', r0), ('audited', r1)):
                bad = sorted(L for L in st['hours'] if not r.get(L) or not os.path.isdir(r[L]))
                if bad:
                    u.refuse(f'the {side} views hold no view of {_names(bad)}')
            hours = sorted(L for L in r0 if _real(r0[L]) != _real(r1[L]))
            state = lambda ids, src: dict(run='SLSTB', rows={'master_catalog.csv': ids, 'selected_all.csv': set()}, sources=src,   # noqa: E731
                                          queues={}, absent=[])
            old, new = view_sources({L: r0[L] for L in hours}, c.SERVED_BUILD), view_sources({L: r1[L] for L in hours}, c.SERVED_BUILD, name)
            for side, src, ids in (('served', old, was), ('audited', new, now)):
                bad = sorted({m for s in src.values() for m in s['members']} - ids)
                if bad:
                    u.refuse(f'the {side} views show {len(bad)} detection(s) that their grouping does not hold: {_names(bad)}')
            cmp_ = SR.compare(state(was, old), state(now, new))    # each served source followed by its detections
            holds, into, gone, away, renamed = collections.defaultdict(set), collections.defaultdict(list), [], set(), 0
            for (cat, band, sid), s in new.items():
                for m in s['members']:
                    holds[(cat, band, m)].add(sid)
            for s in cmp_['sources']:                             # no source holds its detections now, or not every kept one
                why = [f'{m} is kept but in no source of this catalog and band' for m in s['unshown'] if m not in named]
                why += [f'{m}: {verdict[m]}' for m in s['members'] if verdict.get(m)]
                away |= {s['key'], *s['unshown']}
                if s['key'] not in named and (why or not s['members']):
                    refused.append(f'source {s["key"]} ({s["identity"]}): ' + ('; '.join(why) or 'no members recorded'))
                elif not any(holds.get((s['catalog'], s['band'], m)) for m in s['members']):
                    gone.append(s)
            for (cat, band, sid), s in sorted(old.items()):       # where its kept detections are now
                key, at = SR.source_key(cat, band, sid), {m: holds.get((cat, band, m), set()) for m in s['members']}
                n = collections.Counter(x for to in at.values() for x in to)
                if not n:
                    continue
                for x in n:
                    into[(cat, band, x)].append(sid)
                main = sid if sid in n else max(sorted(n), key=n.get)
                out = sorted(m for m, to in at.items() if to and main not in to)
                away |= {key, *out} if out else set()
                refused += [f'source {key} ({s["identity"]}) loses {m}: kept, but in source {", ".join(sorted(at[m]))} now'
                            for m in out if not {m, key} & named]
                if main != sid:
                    renamed += 1
                    rows.append(dict(cand_id=key, lst=cat.split()[0], band=band, stokes=cat.split(f' {c.SERVED_BUILD}_')[1][0],
                                     change='source name', before=sid, after=main, identity_before=s['identity'],
                                     identity_after=new[(cat, band, main)]['identity'], audit=self.id, audit_date=self.plan['date'],
                                     ruling=self.plan['ruling'], reason=self.plan['reason']))
            _write_csv(os.path.join(st['dir'], CHANGES), CHANGE_COLS, rows)
            stale = sorted(named - set(lost) - away)
            refused += [f'catalog_sublst.AUDIT_APPROVED_REMOVALS names {k}, which this audit does not remove' for k in stale]
            n = collections.Counter((r['change'], r['before'], r['after'], r['before_rule'] or r['after_rule']) for r in rows
                                    if r['change'] != 'source name')
            doc = dict(version=1, audit=self.id, digest=os.path.basename(st['dir']), served_tables=st['served']['tables'],
                       tables=st['tables'], detections=dict(served=len(was), audited=len(now), removed=len(was - now),
                                                            added=len(now - was)),
                       changes=[dict(change=k[0], before=k[1], after=k[2], rule=k[3], n=v) for k, v in sorted(n.items())],
                       changes_csv=dict(path=os.path.join(st['dir'], CHANGES), sha256=_sha256(os.path.join(st['dir'], CHANGES)),
                                        rows=len(rows)),
                       hours_compared=hours, sources_served=cmp_['n_sources'], sources_kept=cmp_['kept'], sources_renamed=renamed,
                       sources_added=cmp_['added_sources'], sources_removed=gone,
                       # the sources that hold the detections of several served ones
                       sources_merged=[dict(key=SR.source_key(*k), identity=new[k]['identity'], served=v)
                                       for k, v in sorted(into.items()) if len(v) > 1],
                       # by name: every source served under another name now (a name follows the mean position, and becomes the
                       # short one when the only other source of that short name goes: also a source of a night not audited), and
                       # every source that lost a detection
                       notes=cmp_['notes'], named_removals=sorted(named), refused=refused,
                       views={L: view_digest(L, r1[L], c.SERVED_BUILD) for L in sorted(st['hours'])})
            rec.atomic_write_json(p, doc)
            u.meta['compare'] = {k: (len(v) if isinstance(v, list) and k.startswith(('sources', 'notes')) else v) for k, v in doc.items()
                                 if k not in ('refused', 'views')}
            if refused:
                u.refuse(f'THE SERVED-REMOVALS GATE: {len(refused)} change(s) the ruling {self.plan["ruling"]} (rule: '
                         f'{self.plan["rule"] or "none"}) does not explain, listed in {p}: {"; ".join(refused[:6])}'
                         + (' ...' if len(refused) > 6 else ''))
            u.add_output(p, 'audit_compare')
        return u.status == 'done'

    # ---- 6. the commit ----
    def manifest(self, audited):
        """superseded_manifest.csv: every file of every old night directory, its size and sha256, before anything is moved. Made
        before the locks are taken (a night holds some 19,000 files) and again under them, where only a file whose size or
        modification time changed since is read again. A night directory holds links to its own absolute path (its _side folder):
        nothing in it is rewritten, so after the move they lead to the AUDITED night; ``link_target_after`` says where the file
        such a link was made to lies then."""
        path = os.path.join(self.out, MANIFEST)
        rows, have = [], collections.defaultdict(dict)
        moved = [(self.night_path(x['lst'], x['night']), self.superseded(x)) for x in audited]
        moved = [(a + '/', b + '/') for a, b in moved if not os.path.islink(a)]
        after = lambda t: next((b + t[len(a):] for a, b in moved if t.startswith(a)), '')   # noqa: E731
        for r in _rows(path):
            have[r['lst'], r['night']][r['file']] = r
        for x in audited:
            src, dst = self.night_path(x['lst'], x['night']), self.superseded(x)
            link = os.path.islink(src)                                # an earlier audit's: its directory stays, the link moves
            base = dict(lst=x['lst'], night=x['night'], directory_before=src, directory_after=_real(src) if link else dst)
            if link:
                rows.append(dict(base, file='', kind='link', size=0, sha256='', link_target=os.readlink(src)))
            rows += [dict(base, **f, link_target_after=after(f['link_target'])) for f in tree_files(_real(src), have[x['lst'], x['night']])]
        _write_csv(path, MANIFEST_COLS, rows)
        return path

    def superseded(self, x):
        return os.path.join(self.nights_root, SUPERSEDED, f'{x["lst"]}_{self.arm}', f'{x["night"]}.{self.id}')

    def replace_directories(self, audited):
        """Each old night directory aside, a link to the audited one at its path."""
        rec = _mods()[2]
        for x in audited:
            path, dst = self.night_path(x['lst'], x['night']), self.superseded(x)
            if os.path.islink(path) and _real(path) == x['new']:
                continue
            if os.path.lexists(path):
                if os.path.lexists(dst):
                    raise rec.Refusal(f'{dst} exists and {path} is not the audited night: nothing is overwritten')
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                os.rename(path, dst)
            elif not os.path.lexists(dst):
                raise rec.Refusal(f'neither {path} nor {dst} exists: the old night directory is gone')
            os.symlink(x['new'], path)

    @staticmethod
    def not_copied(name):
        """The entries of the grouping no grouping run changes: locks and markers, the tables of earlier runs."""
        return name.startswith('.') or '.superseded_' in name

    def keep_grouping(self, st):
        """The served grouping's present tables, states and records copied to a new <staged>/grouping_before_* (some 0.2 GB; the
        tables of earlier runs, which no run changes, stay where they are and are only named), each file read back and compared
        by its sha256 with the list <copy>.csv; returns what the marker of the switch must say."""
        rec = _mods()[2]
        files = tree_files(self.gdir, skip=self.not_copied)
        need = 2 * sum(f['size'] for f in files)                      # this copy, and the same again to put it back
        for d in (self.gdir, st['dir']):
            free = shutil.disk_usage(d).free
            if free < need:
                raise rec.Refusal(f'{free / 1e9:.2f} GB are free at {d}; the copy of the served grouping made before it is replaced '
                                  f'needs {need / 1e9:.2f} GB')
        dst = new_dir(st['dir'], GROUPING_BEFORE)
        lst = dst + '.csv'
        copy_entries(self.gdir, dst, [n for n in os.listdir(self.gdir) if not self.not_copied(n)])
        bad = files_differ(files, tree_files(dst))
        if bad:
            raise rec.Refusal(f'the copy {dst} is not the served grouping: {_names(bad, 6)}')
        _write_csv(lst, LIST_COLS, files)
        return dict(copy=dst, list=lst, list_sha256=_sha256(lst), others=sorted(n for n in os.listdir(self.gdir) if '.superseded_' in n))

    def restore_grouping(self, m):
        """The served grouping as it was before the switch that left the marker ``m``, from the copy it names: copied beside it
        and checked first, then what the switch left is moved aside (.audit_broken_<id>_*, kept) and the copy moved in, its
        records last. May be repeated from any point; the marker goes last."""
        _IS, GS, rec = _mods()
        files = _rows(m['list'])
        names = sorted({f['file'].split(os.sep)[0] for f in files}, key=lambda n: (n == '_records', n))
        bad = [] if files and _sha256(m['list']) == m['list_sha256'] else [f'{m["list"]} changed']
        bad += files_differ(files, tree_files(m['copy']))
        if not bad:
            tmp = new_dir(self.gdir, f'.audit_restored_{self.id}_')
            copy_entries(m['copy'], tmp, names)
            bad = files_differ(files, tree_files(tmp))
        if bad:
            raise rec.Refusal(f'the served grouping {self.gdir} cannot be put back from {m["copy"]}: {_names(bad, 6)}')
        aside = new_dir(self.gdir, f'.audit_broken_{self.id}_')
        for n in sorted(os.listdir(self.gdir), key=lambda n: (n != '_records', n)):
            if not n.startswith('.') and n not in m['others']:
                os.rename(os.path.join(self.gdir, n), os.path.join(aside, n))
        for n in names:
            os.rename(os.path.join(tmp, n), os.path.join(self.gdir, n))
        bad = files_differ(files, tree_files(self.gdir, skip=self.not_copied))
        if bad:                                                       # the marker stays
            raise rec.Refusal(f'the served grouping {self.gdir} put back from {m["copy"]} differs from it: {_names(bad, 6)}')
        os.rmdir(tmp)
        os.remove(os.path.join(self.gdir, GS.AUDIT_SWITCH))
        return aside

    def switch(self, u, st):
        """THE SWITCH: the grouping run that makes the served grouping the compared one. It replaces two Stokes, their states
        and records one after the other, so a copy is made before and a marker stands meanwhile (grouping_stage.AUDIT_SWITCH):
        a run that fails, or makes another table than the compared one, is undone here; one that is cut off, by the next
        command (execute). Returns the served grouping."""
        IS, GS, rec = _mods()
        m = dict(audit=self.id, written=rec.utcnow(), **self.keep_grouping(st))
        rec.atomic_write_json(os.path.join(self.out, INTENT), st)
        rec.atomic_write_json(os.path.join(self.gdir, GS.AUDIT_SWITCH), m)
        try:
            IS.grouping_run(self.run, u, self.gdir, st['hours'], st['nights'], st['omission'], mode='audit',
                            partition=st['partition'], what='with the audited nights')
            g = self.read(self.gdir)
            bad = [f'Stokes {S}' for S in STOKES if g['tables'][S]['sha1'] != st['tables'][S]['sha1']]
            if bad or g['nights'] != st['nights']:
                u.refuse(f'the served {" and ".join(bad) or "list of nights"} would not be the one compared: the grouping run is not '
                         f'reproducible here')
        except Exception as e:
            try:
                u.note(f'the served grouping was put back as it was before ({type(e).__name__}); what the switch had made is in '
                       f'{self.restore_grouping(m)}')
            except Exception as e2:                                   # the marker stays: items refuse, the next command restores
                u.note(f'the served grouping was NOT put back ({type(e2).__name__}: {e2}): give the same command again')
            raise e
        os.remove(os.path.join(self.gdir, GS.AUDIT_SWITCH))
        return g

    @contextlib.contextmanager
    def locked(self):
        """The audited hours' locks, exclusive and in order, then the items' lock."""
        IS = _mods()[0]
        with contextlib.ExitStack() as held:
            for L in sorted(self.plan['first']):
                held.enter_context(IS.lst_lock(self.gdir, L, self.wait, f'audit {self.id}', shared=False))
            held.enter_context(IS.night_lock(self.gdir, self.wait, f'audit {self.id}'))
            yield

    def commit(self, st):
        """The served grouping, views and night directories become the audited ones (module text), under the locks."""
        IS, _GS, rec = _mods()
        audited = [x for x in st['target'] if x['audited']]
        with self.run.unit('audit.commit', stage='commit', audit=self.id) as u:
            g = self.read(self.gdir)
            if not self.switched(self.target(g['nights'])):
                self.manifest(audited)
                self.running_items(sorted(self.plan['first']))
                self.refused_nights([(x['lst'], x['night']) for x in st['target']])
                self.excluded_rows(detections(st['tables']), 'the audited grouping')
                g = self.switch(u, st)
            m = os.path.join(self.out, MANIFEST)
            u.add_output(m, 'audit_manifest')
            if g['nights'][:len(st['nights'])] != st['nights']:
                u.refuse(f'the served grouping {self.gdir} does not begin with the audited nights after the switch')
            appended = len(g['nights']) > len(st['nights'])           # nights appended after an interrupted commit
            for S in STOKES:
                same = g['tables'][S]['sha1'] == st['tables'][S]['sha1']
                u.check(f'commit.table.{S}', same or appended, value=g['tables'][S]['sha1'], path=g['tables'][S]['path'],
                        detail=f'the served Stokes {S} table {"is" if same else "is NOT"} the one compared (sha1 '
                               f'{st["tables"][S]["sha1"][:12]})' + (', nights were appended to it since' if appended else ''))
                if not (same or appended):
                    u.refuse(f'the served Stokes {S} table is not the one compared, although no night was appended since')
            cum = os.path.join(self.gdir, CHANGES)                    # before the views: pages are built from current views only
            mine = [r for r in _rows(os.path.join(st['dir'], CHANGES)) if r['change'] in SERVED_CHANGES]
            _write_csv(cum, CHANGE_COLS, [r for r in _rows(cum) if r['audit'] != self.id] + mine)
            u.add_output(cum, 'verdict_changes')
            if not (appended and self.current_index(g)):              # an item grouped since, with the views of its own
                self.make_views(u, st, self.gdir, g['tables'], IS.BUILD_STAGES if appended else 'view')
            self.replace_directories(audited)
            cur = self.current_index(g)
            if cur is None:
                u.refuse('no current views after the commit\'s view run')
            digests = {L: view_digest(L, e['root'], self.cfg.catalog_sublst.SERVED_BUILD) for L, e in sorted(cur[1]['hours'].items())}
            want = _json(os.path.join(st['dir'], COMPARE))['views']
            bad = [L for L in want if (digests.get(L) or {}).get('sha256') != want[L]['sha256']]
            if bad and not appended:
                u.refuse(f'the served views of {_names(bad)} do not hold the sources compared')
            item = f'{st["carrier"]["lst"]}_{st["carrier"]["night"]}'
            names = sum(r['change'] == 'source name' for r in mine)
            doc = dict(version=1, audit=self.id, committed=rec.utcnow(), out=self.out, replay=os.path.join(self.out, REPLAY),
                       tables=g['tables'], staged=st['dir'], manifest=dict(path=m, sha256=_sha256(m)), views=cur[0],
                       view_digests=digests, changes=dict(path=cum, rows=len(mine)), pages_item=item,
                       feeder_stopped=self.plan['feeder_stopped'] or bool(getattr(self.args, 'audit_feeder_stopped', False)),
                       nights=[dict(lst=x['lst'], night=x['night'], dir=x['new'], superseded=self.superseded(x),
                                    missing_searches=_json(self.night_record(x))['missing_searches']) for x in audited])
            p = os.path.join(self.out, COMMIT)
            rec.atomic_write_json(p, doc)
            os.makedirs(os.path.join(self.gdir, AUDITS), exist_ok=True)
            rec.atomic_write_json(os.path.join(self.gdir, AUDITS, f'{self.id}.json'), doc)
            u.add_output(p, 'audit_commit')
            msg = (f'committed: {len(audited)} night(s) replaced, {len(mine) - names} verdict(s) changed, {names} source(s) served '
                   f'under another name. The pages follow with `pages --tier '
                   f'sublst --epochs {item}` and `serve --tier sublst --epochs {item}`')
            u.note(msg)
            print(msg, file=sys.stderr)
        return u.status == 'done'

    def committed(self):
        """Whether the served grouping holds this audit (its record there), whatever was appended since."""
        return os.path.exists(os.path.join(self.gdir, AUDITS, f'{self.id}.json')) and os.path.exists(os.path.join(self.out, COMMIT))

    def execute(self, stages):
        IS, GS, rec = _mods()
        if 'commit' in stages or self.marker():
            for p in (self.gdir, self.nights_root):
                why = IS.grouping_write_refusal(p, self.cfg)
                if why:
                    raise rec.Refusal(f'the audit\'s commit replaces {p}: {why} `--until compare` rehearses it without writing there'
                                      if 'commit' in stages else f'a commit was cut off, and this command has to put {p} back first: {why}')
        if not self.plan_unit() or stages[-1] == 'plan':
            return None
        if self.committed():
            print(f'audit {self.id}: committed already', file=sys.stderr)
            return self.verify_unit() if 'verify' in stages else None
        if self.marker():                                             # an earlier command was cut off in the switch
            with self.locked(), self.run.unit('audit.restore', stage='commit', audit=self.id) as u:
                m = self.marker()
                if m['audit'] != self.id:
                    self.read(self.gdir)                              # refuses, naming the other audit
                self.running_items(sorted(self.plan['first']))
                u.note(f'the switch begun {m["written"]} was cut off: the served grouping is put back from {m["copy"]}; what it had '
                       f'made is in {self.restore_grouping(m)}')
                for S, t in self.read(self.gdir)['tables'].items():
                    u.add_output(t['path'], 'grouping_table', tier='10min', stokes=S)
            if u.status != 'done':
                return None
        intent = os.path.join(self.out, INTENT)
        with self.lock(False, 'the served grouping'):
            tgt = self.target(self.read(self.gdir)['nights'])
        st = _json(intent) if self.switched(tgt) and os.path.exists(intent) else self.prepare()       # else: an interrupted commit
        if st is None or 'commit' not in stages:
            return None
        if not self.switched(tgt):
            self.no_lock_file(sorted(self.plan['first']))
            self.manifest([x for x in st['target'] if x['audited']])
        with self.locked():
            g = self.read(self.gdir)
            if not self.switched(self.target(g['nights'])) and g['tables'] != st['served']['tables']:
                st = self.prepare(held=True)                          # nights were appended since: replayed, compared again
            if st is None or not self.commit(st):
                return None
        return self.verify_unit() if 'verify' in stages else None

    # ---- 7. the completion test ----
    def verify_unit(self):
        rec = _mods()[2]
        with self.run.unit('audit.verify', stage='verify', audit=self.id) as u:
            if not self.committed():
                u.refuse(f'the audit {self.id} is not committed ({os.path.join(self.gdir, AUDITS, self.id + ".json")})')
            self.plan = self.plan or _json(os.path.join(self.out, PLAN))
            tests = []
            for name, ok, value, detail in self.verify():
                u.check(f'verify.{name}', ok, value=value, detail=detail)
                tests.append(dict(name=name, passed=bool(ok), value=value, detail=detail))
                print(f'verify {name}: {"pass" if ok else "FAIL"}: {detail}', file=sys.stderr)
            p = os.path.join(self.out, VERIFY)
            miss = {f'{x["lst"]}_{x["night"]}': x['missing_searches'] for x in _json(os.path.join(self.out, COMMIT))['nights']}
            rec.atomic_write_json(p, dict(version=1, audit=self.id, verified=rec.utcnow(), missing_searches=miss, tests=tests))
            u.add_output(p, 'audit_verify')
        return None

    def verify(self):
        """The completion test, from the files alone; yields (name, passed, value, detail). The audited nights are the replay's.
        elevation  every detection of the night's searches (their catalogs in its _side/night_view) is in its merged table, and
                   judged, once; a kept one is at or above the floor and a floor-removed one below it by the separate
                   calculation (elevation_separate_deg)
        commit     the commit's record and its copy in the grouping name every audited night; its path is a link to its audited
                   directory, its old directory stands aside, the searches it was judged without are the recorded ones
        manifest   every file of every old night directory is where the manifest says, with its sha256, and none beside it
        changes    the served verdict_changes.csv holds exactly this audit's changed verdicts and source names, as compared
        exclusions no night and no detection of the served grouping is excluded by data_decisions.csv now
        grouping   the served grouping holds every night it held at the plan and, for each, exactly the kept detections of its
                   directory
        views      every hour's view, under the served tables, names only detections of the grouping; the views of the commit
                   hold the sources and members compared, a later one no source without a member and no member without a source"""
        _IS, GS, rec = _mods()
        from exopipe.phase3.lib.catalog import tier_sublst as TS
        BG, c, com = GS._bg(), self.cfg.catalog_sublst, _json(os.path.join(self.out, COMMIT))
        nights = [x for x in _json(os.path.join(self.out, REPLAY))['nights'] if x['audited']]
        compared, P = _json(os.path.join(com['staged'], COMPARE)), excluded_now()
        g = self.read(self.gdir)
        O = BG.Omission(g['omission']['path'], g['omission']['sha256'], g['omission']['cells_sha256'])
        det, by = detections(g['tables']), collections.defaultdict(dict)
        for k, r in det.items():
            by[(r['lst'], r['night'])][k] = r
        ops, wt = TS.legacy_root('exopipe_ops'), {}
        for x in nights:
            key, bad, near, n, worst = (x['lst'], x['night']), [], 0, collections.Counter(), 0.0
            v = night_verdicts(x['dir'], x['lst'], by[key], O)
            merged = os.path.join(x['dir'], '_records', 'catalog', f'{x["lst"]}_{self.arm}', 'stage_merge', 'master_catalog.csv')
            given = {r['cand_id'] for r in _rows(merged)}             # none: a night whose searches found nothing
            bad += [] if os.path.isfile(merged) else [f'{merged} is missing']
            seen = glob.glob(search_run(x['lst'], '*', '[IV]', self.arm, self.cfg, x['dir']))
            bad += [] if seen else [f'{x["dir"]} holds no search of the night']
            own = {r['cand_id'] for d in seen for r in _rows(os.path.join(d, 'master_catalog.csv'))
                   if window_of(r)[1][:10] == x['night'] and not P.is_excluded(x['lst'], window_of(r)[2], x['night'])}
            bad += [f'{k} of the searches is not in the merged table' for k in sorted(own - given)]
            bad += [f'{k} has no verdict' for k in sorted(given - set(v))] + [f'{k} has two verdicts' for k, y in v.items() if y.get('both')]
            groups = collections.defaultdict(list)
            for k, y in v.items():
                if y['verdict'] == 'kept' or y['rule'] == 'elevation':
                    r = y['row']
                    groups[r['date'], r['band'], r['stokes']].append((k, y))
            for (date, band, S), ys in groups.items():
                w = wt.setdefault((x['lst'], date, band, S), TS.window_times(ops, x['lst'], date[:10], band, S, int(date[11:])))
                if w is None:
                    bad += [f'{k}: no window image' for k, _y in ys]
                    continue
                t = _mid_unix(w)
                rr = [y['row'] for _k, y in ys]
                at = [elevation_separate_deg([float(p[0]) for p in pos], [float(p[1]) for p in pos], t)
                      for pos in ([(r['ra'], r['dec']) for r in rr], [search_position(r) for r in rr])]
                for j, (k, y) in enumerate(ys):
                    # a kept row passed the floor where the search found it and where the fit placed it; a removed one failed at
                    # the position its table holds
                    e = min(at[0][j], at[1][j]) if y['verdict'] == 'kept' else at[0][j]
                    n[y['verdict']] += 1
                    near += abs(e - c.ELEV_FLOOR_DEG) <= ELEV_TOL_DEG
                    if y['verdict'] == 'removed' and y['row'].get('window_elevation_deg'):
                        worst = max(worst, abs(float(y['row']['window_elevation_deg']) - e))
                    if (e < c.ELEV_FLOOR_DEG - ELEV_TOL_DEG) if y['verdict'] == 'kept' else (e >= c.ELEV_FLOOR_DEG + ELEV_TOL_DEG):
                        bad.append(f'{k} {y["verdict"]} at {e:.4f} deg')
            yield (f'elevation.{x["lst"]}_{x["night"]}', not bad, len(v),
                   f'{len(given)} detection(s) of the searches, {n["kept"]} kept and {n["removed"]} removed by the {c.ELEV_FLOOR_DEG:g}-deg '
                   f'floor, by a separate calculation ({near} within {ELEV_TOL_DEG} deg of it; largest difference to the elevation '
                   f'written {worst:.3f} deg)' + (f'; {len(bad)} WRONG: {_names(bad, 6)}' if bad else ''))
        served, by_night = os.path.join(self.gdir, AUDITS, f'{self.id}.json'), {(x['lst'], x['night']): x for x in com['nights']}
        bad = [] if _json(served) == com else [f'{served} is not {os.path.join(self.out, COMMIT)}']
        if sorted(by_night) != sorted((x['lst'], x['night']) for x in nights) or len(by_night) != len(com['nights']):
            bad.append(f'the commit names {len(com["nights"])} night(s), {len(nights)} were judged again')
        miss = {}
        for x in nights:
            k, p, y = f'{x["lst"]}_{x["night"]}', self.night_path(x['lst'], x['night']), by_night.get((x['lst'], x['night']))
            if not os.path.islink(p) or _real(p) != _real(x['dir']):
                bad.append(f'{p} is not a link to {x["dir"]}')
            if y is None:
                continue
            if y['dir'] != x['dir'] or not os.path.isdir(y['superseded']):
                bad.append(f'{k}: the commit names {y["dir"]}, its old directory {y["superseded"]}')
            miss[k] = missing_searches(x['lst'], [x['night']], self.arm, self.cfg, night_dir=x['dir']).get(x['night'], [])
            p = os.path.join(x['dir'], NIGHT_RECORD)
            if not (os.path.exists(p) and _json(p)['audit'] == self.id and _json(p)['missing_searches'] == y['missing_searches'] == miss[k]):
                bad.append(f'{k}: judged without {_names(miss[k]) or "no search"}; {p} or the commit says otherwise')
        yield 'commit', not bad, len(nights), (
            f'{len(nights)} night(s) served from their audited directories, the old ones kept; judged without a search: '
            + ('; '.join(f'{k}: {", ".join(v)}' for k, v in sorted(miss.items()) if v) or 'none')
            + (f'; WRONG: {_names(bad, 6)}' if bad else ''))
        rows = _rows(com['manifest']['path'])
        bad = [] if _sha256(com['manifest']['path']) == com['manifest']['sha256'] else ['the manifest changed since the commit']
        roots = collections.defaultdict(dict)
        for r in rows:
            if r['file']:
                roots[r['directory_after']][r['file']] = (r['kind'], r['size'], r['sha256'], r['link_target'])
        for d, files in roots.items():
            now = {f['file']: (f['kind'], str(f['size']), f['sha256'], f['link_target']) for f in tree_files(d)}
            bad += [f'{d}/{f}: {"missing" if f not in now else "changed" if f in files else "not in the manifest"}'
                    for f in sorted(set(files) | set(now)) if files.get(f) != now.get(f)]
        want = {(x['lst'], x['night']) for x in nights}
        bad += [f'{L} {n}: not in the manifest' for L, n in sorted(want - {(r['lst'], r['night']) for r in rows})]
        yield 'manifest', not bad, len(rows), (f'{len(rows)} file(s) of {len(roots)} old night directories, each with its sha256'
                                               + (f'; WRONG: {_names(bad, 6)}' if bad else ''))
        p, q = os.path.join(com['staged'], CHANGES), os.path.join(self.gdir, CHANGES)
        as_text = lambda rows: sorted(json.dumps(r, sort_keys=True) for r in rows)      # noqa: E731
        want = [r for r in _rows(p) if r['change'] in SERVED_CHANGES]
        have = [r for r in _rows(q) if r['audit'] == self.id]
        bad = [] if os.path.isfile(p) and _sha256(p) == compared['changes_csv']['sha256'] else [f'{p} is not the table compared']
        bad += [] if os.path.isfile(q) else [f'{q} is missing']
        bad += [] if as_text(want) == as_text(have) else [f'{q} holds {len(have)} row(s) of the audit, not the {len(want)} compared']
        yield 'changes', not bad, len(have), (f'{len(have)} changed verdict(s) and source name(s) served'
                                              + (f'; WRONG: {_names(bad, 6)}' if bad else ''))
        held = {(L, night_of(D)): D for L, D in g['nights']}
        bad = [f'{L} {n} (the whole night)' for L, n in sorted(held) if P.is_whole_night_excluded(L, n)]
        bad += [f'{L} {n} {b}: {k} detection(s)' for (L, n, b), k in excluded_cells(P, det).items()]
        yield 'exclusions', not bad, len(det), (f'{len(det)} detection(s) of {len({(r["lst"], r["night"], r["band"]) for r in det.values()})} '
                                                f'cells (LST, night, band), none excluded by data_decisions.csv'
                                                + (f'; WRONG, excluded now: {_names(bad, 6)}' if bad else ''))
        bad = [f'{x["lst"]} {x["night"]} is grouped from {held.get((x["lst"], x["night"]))}' for x in nights
                if held.get((x['lst'], x['night'])) != _real(x['dir'])]
        bad += [f'{L} {n}, grouped at the plan, is not grouped' for L, n, _D in self.plan['sequence'] if (L, n) not in held]
        for (L, n), D in held.items():
            m = {r['cand_id'] for r in _rows(os.path.join(D, 'master_catalog.csv')) if not O.omitted(r['cand_id'], r['stokes'], L)}
            if m != set(by[(L, n)]):
                bad.append(f'{L} {n}: {len(m)} kept in the night, {len(by[(L, n)])} in the grouping')
        yield 'grouping', not bad, len(det), (f'{len(det)} detection(s) of {len(held)} appended night(s) and the all-nights state'
                                              + (f'; WRONG: {_names(bad, 6)}' if bad else ''))
        cur, bad, m, same = self.current_index(g), [], 0, 0
        if sorted(com.get('view_digests') or {}) != sorted(compared['views']):
            bad.append('the commit does not name the view of every hour compared')
        if cur is None:
            bad.append('no views under the served tables')
        else:
            for L in sorted(g['hours']):
                root = (cur[1]['hours'].get(L) or {}).get('root')
                if not root or not os.path.isdir(root):
                    bad.append(f'{L}: no view')
                    continue
                ids = {x for s in view_sources({L: root}, c.SERVED_BUILD).values() for x in s['members']}
                m += len(ids)
                bad += [f'{L}: {k} is not in the grouping' for k in sorted(ids - set(det))]
                bad += [f'{L}: {x}' for x in view_faults(root, c.SERVED_BUILD)]
                d = (com.get('view_digests') or {}).get(L) or {}
                same += d.get('root') == _real(root)
                if d.get('root') == _real(root) and view_digest(L, root, c.SERVED_BUILD) != d:
                    bad.append(f'{L}: the view {root} no longer holds the {d["sources"]} sources and {d["members"]} members of the commit')
        yield 'views', not bad, m, (f'{m} member detection(s) in the views of {len(g["hours"])} hours, each in the served grouping; '
                                    f'{same} view(s) are the commit\'s, with the sources and members compared'
                                    + (f'; WRONG: {_names(bad, 6)}' if bad else ''))


def _mid_unix(w):
    from exopipe.phase3.core import astrometry as A
    return A.frame_mid_utc(w[0], w[1]).unix


def new_dir(parent, prefix):
    """A new, empty directory of a name of its own in ``parent``: nothing an earlier, cut off copy left is in it."""
    d = tempfile.mkdtemp(prefix=prefix, dir=parent)
    os.chmod(d, 0o775)
    return d


def copy_entries(src, dst, names):
    """The entries ``names`` of the directory ``src`` copied into ``dst`` (core/placement: each file read back; a link, as
    stokes_link is, by its target)."""
    from exopipe.phase3.core import placement
    placement.make_dirs(dst)
    for n in names:
        a, b = os.path.join(src, n), os.path.join(dst, n)
        if os.path.islink(a):
            os.symlink(os.readlink(a), b)
        elif os.path.isdir(a):
            placement.copy_tree(a, b, times=True)
        else:
            placement.copy(a, b, times=True)


def files_differ(files, now):
    """[text] for every file of the list ``files`` that ``now`` (both: tree_files) lacks or has with another content, and for
    every one it has besides."""
    what = lambda f: (f['kind'], str(f['size']), f['sha256'], f['link_target'])     # noqa: E731
    was, now = ({f['file']: what(f) for f in x} for x in (files, now))
    return [f'{n} is {"missing" if n not in now else "not of it" if n not in was else "different"}'
            for n in sorted(set(was) | set(now)) if was.get(n) != now.get(n)]


def tree_files(d, known=None, skip=None):
    """[dict(file, kind, size, mtime_ns, sha256, link_target)] of a directory tree, links by their target, in name order.
    ``known``: {file: its row of before}: a file of the same size and modification time keeps the sha256 read then. ``skip``:
    a function of a name in ``d`` itself: such an entry is left out."""
    out = []
    for r, dirs, files in os.walk(d):
        dirs.sort()
        if skip and r == d:
            dirs[:], files = ([n for n in x if not skip(n)] for x in (dirs, files))
        for n in sorted(files + [x for x in dirs if os.path.islink(os.path.join(r, x))]):
            p = os.path.join(r, n)
            f = dict(file=os.path.relpath(p, d), kind='file', size=0, mtime_ns=0, sha256='', link_target='')
            if os.path.islink(p):
                out.append(dict(f, kind='link', link_target=os.readlink(p)))
                continue
            s, k = os.stat(p), (known or {}).get(f['file'], {})
            same = (k.get('kind'), k.get('size'), k.get('mtime_ns')) == ('file', str(s.st_size), str(s.st_mtime_ns))
            out.append(dict(f, size=s.st_size, mtime_ns=s.st_mtime_ns, sha256=k['sha256'] if same else _sha256(p)))
    return out


def run(args, run):
    """The audit (module text); returns an exit code, or None (the units decide)."""
    from exopipe.phase3.steps.catalog import select_stages
    _IS, GS, rec = _mods()
    other = other_arguments(args)
    if other:
        raise rec.Refusal(f'--audit is a pass of the 10-minute catalog (--tier sublst) that judges its nights as the per-hour item '
                          f'does; not its arguments: {", ".join(other)}')
    try:
        stages = select_stages(STAGES, args)
    except ValueError as e:
        raise rec.Refusal(str(e))
    if getattr(args, 'stages', None) and stages != ['verify']:
        raise rec.Refusal('--audit runs its stages in order and continues where it stopped: give --until <stage>, or --stages verify '
                          '(the completion test alone), or nothing')
    A = _Audit(args, run)
    try:
        if run.dry_run:
            p = os.path.join(A.out, PLAN)
            for ln in A.plan_lines(A.load_plan() if os.path.exists(p) else A.make_plan()):
                print(ln)
            return 0
        if stages == ['verify']:
            return A.verify_unit()
        with GS._Lock(os.path.join(A.out, '.audit.lock'), f'audit {A.id}'):
            return A.execute(stages)
    except GS.StageRefusal as e:                                      # a lock, or a grouping record
        raise rec.Refusal(str(e))
