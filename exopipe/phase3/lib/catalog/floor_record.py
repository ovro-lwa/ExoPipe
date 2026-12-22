"""THE FLOOR RECORD OF A SERVED 10-MINUTE RUN (FINDING-20261222-TENMIN-CHAIN-DOES-NOT-RECORD-FLOOR-ELEVATION-FUNCTION; option
(a) of the refactor chat, 2026-12-22: "each product that is served carries its own floor record, written by the step that
writes it. A served file must state its own provenance; the email should not trace back through the merges").

The 10-minute catalog chain records the elevation its floor applied in the stages that apply it (tier_sublst.FLOOR_STAGES:
stage.json beside each stage copy of master_catalog.csv, <catalog dir>/_records/catalog/<label>/stage_<name>/). The served
runs are not that directory: the page placement copies a catalog directory or a night pass's catalog view into
Run_SLST<hh>B, and the cumulative build merges those runs into Run_SLSTB. Each of the two writes <run>/_records/floor.json
(FLOOR_JSON) into the run it builds, before that run is placed:

  per LST (pages --tier sublst, the place stage; placed_record)
      lst, elev_function, elev_epoch, reason; master_catalog_sha256 (the run's master_catalog.csv); source and source_kind
      (the catalog directory, or the night pass's view root, the placed file was made from); derived_from [{path, sha256}]
      (the floor stage records it was derived from, the stage copies that tie them to the placed file, the view root's
      record). Derived only when
        catalog directory  its tier-rules and fitpos stage records exist and agree, and its fitpos stage copy has the
                           placed file's content (byte for byte: the fitpos stage is the last to rewrite it);
        night view         the placed file is the view's merge (delta_build.merge) of the all-nights catalog directory and
                           the nights its hour_view.json names - recomputed here, byte for byte - and each of those
                           directories derives as a catalog directory (each night pass runs the same stages, and so the same
                           writer, Stage.keep_stage_copy), all alike.
  cumulative (serve --tier sublst, the build stage; cumulative_record)
      master_catalog_sha256 (Run_SLSTB's master_catalog.csv); lsts {LST: elev_function, elev_epoch, reason, run, version,
      version_run, floor_json, floor_json_sha256}, from the floor.json of each LST run's version the merge read (pinned,
      G31), when that record names the LST and the sha256 of that version's master_catalog.csv.

Anything else - inputs without records, records that disagree, a file that is not the record's - is written as
UNRECORDED in both fields, with the reason: a method is written only when it is derived. The cumulative build is never
refused for it (LST runs placed before the records exist).

The hour email reads the served run's own record (read_served; lib/notify/sources.py floored_as): its sha256 must be that of
the served master_catalog.csv, else the run has no record.
"""
import hashlib
import json
import os
import time

FLOOR_JSON = os.path.join('_records', 'floor.json')
UNRECORDED = 'unrecorded'
VERSION = 1
CATALOG = 'master_catalog.csv'
ABSENT = 'absent'                          # read_served: the run holds no floor.json (the reader's write-time inference)


def _utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def sha256_file(path):
    """The sha256 of ``path``, read in full by ordinary reads (never a memory map: Lustre)."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def same_bytes(a, b):
    """Whether files ``a`` and ``b`` hold the same bytes, read in full by ordinary reads; False when either cannot be read.
    Not filecmp.cmp: even with shallow=False it caches its answer by each file's size and modification time, so a copy
    rewritten with other bytes of the same size and time (shutil.copy2 keeps the source's time) would be answered from the
    cache."""
    try:
        if os.path.getsize(a) != os.path.getsize(b):
            return False
        with open(a, 'rb') as fa, open(b, 'rb') as fb:
            while True:
                x, y = fa.read(1 << 20), fb.read(1 << 20)
                if x != y:
                    return False
                if not x:
                    return True
    except OSError:
        return False


def _load(path):
    """A JSON object from ``path``; ValueError when the file holds anything else."""
    with open(path) as f:
        r = json.load(f)
    if not isinstance(r, dict):
        raise ValueError(f'{path} holds no JSON object')
    return r


def _entry(path):
    return dict(path=os.path.abspath(path), sha256=sha256_file(path))


def _stage_dirs():
    from exopipe.phase3.lib.catalog import tier_sublst as TS
    return [f'stage_{s}' for s in TS.FLOOR_STAGES]


def catalog_floor(d, placed):
    """The floor the catalog directory ``d``'s chain recorded for the file ``placed``: (epoch, function, derived_from, None)
    or (None, None, derived_from, why). The label (d/_records/catalog/<label>) whose fitpos stage copy (the last of
    tier_sublst.FLOOR_STAGES) has ``placed``'s content is the one that made it; each of its floor stage records must exist,
    name an elev_epoch and an elev_function, and agree."""
    stages = _stage_dirs()
    base = os.path.join(d, '_records', 'catalog')
    if not os.path.isdir(base):
        return None, None, [], f'{d} holds no catalog-chain records ({base})'
    labels = [lb for lb in sorted(os.listdir(base))
              if same_bytes(os.path.join(base, lb, stages[-1], CATALOG), placed)]
    if not labels:
        return None, None, [], (f'no {stages[-1]} stage copy under {base} has the content of {placed} (the catalog was '
                                f'rewritten after its chain ran, or by another chain)')
    recs, used = {}, []
    for lb in labels:
        used.append(_entry(os.path.join(base, lb, stages[-1], CATALOG)))
        for s in stages:
            sj = os.path.join(base, lb, s, 'stage.json')
            if not os.path.isfile(sj):
                return None, None, used, (f'{sj}, the floor stage record of the label whose {stages[-1]} copy is the file, '
                                          f'is missing (that stage\'s floor is not recorded)')
            try:
                with open(sj) as f:
                    st = json.load(f)
                used.append(_entry(sj))
            except (OSError, ValueError) as e:
                return None, None, used, f'{sj} cannot be read ({type(e).__name__})'
            ep, fn = st.get('elev_epoch'), st.get('elev_function')
            if not (isinstance(ep, str) and ep and isinstance(fn, str) and fn) or UNRECORDED in (ep, fn):
                return None, None, used, f'{sj} names no elev_epoch / elev_function'
            recs[sj] = (ep, fn)
    if len(set(recs.values())) > 1:
        return None, None, used, ('the floor stage records disagree: '
                                  + '; '.join(f'{k} records {v[0]!r}, {v[1]!r}' for k, v in sorted(recs.items())))
    ep, fn = next(iter(recs.values()))
    return ep, fn, used, None


def view_floor(root, placed):
    """The floor of the night view root ``root`` for the file ``placed`` (catalog_floor's tuple): the view's record
    (delta_build.ROOT_RECORD) complete, ``placed`` = the merge of the all-nights directory's master_catalog.csv and the
    nights' (delta_build._merged, recomputed now), and every one of those directories' own floor (catalog_floor of its
    master_catalog.csv) recorded and alike."""
    from exopipe.phase3.lib.catalog import delta_build as DB
    rp = os.path.join(root, DB.ROOT_RECORD)
    if not os.path.isfile(rp):
        return None, None, [], f'{root} holds no {DB.ROOT_RECORD} (not a view root of a night pass)'
    try:
        with open(rp) as f:
            rec = json.load(f)
        used = [_entry(rp)]
    except (OSError, ValueError) as e:
        return None, None, [], f'{rp} cannot be read ({type(e).__name__})'
    a, nights = rec.get('all_nights'), rec.get('nights')
    if rec.get('complete') is not True or not a or not isinstance(nights, list) or not nights:
        return None, None, used, f'{rp} is not complete or names no all-nights directory and nights'
    ins = [a] + list(nights)
    try:
        text, _res = DB._merged(os.path.join(a, CATALOG), [os.path.join(n, CATALOG) for n in nights], 'detection table')
        with open(placed, newline='') as f:
            same = f.read() == text
    except (OSError, ValueError, DB.DeltaRefusal) as e:
        return None, None, used, f'the merge of the view\'s inputs ({ins}) cannot be recomputed ({type(e).__name__}: {e})'
    if not same:
        return None, None, used, (f'{placed} is not the merge (delta_build.merge) of the master_catalog.csv of {a} and of the '
                                  f'nights {nights} that {rp} names (an input changed since the view was made)')
    got = {}
    for d in ins:
        ep, fn, du, why = catalog_floor(d, os.path.join(d, CATALOG))
        used += du
        if why:
            return None, None, used, f'the view\'s input {d}: {why}'
        got[d] = (ep, fn)
    if len(set(got.values())) > 1:
        return None, None, used, ('the floor records of the view\'s inputs disagree: '
                                  + '; '.join(f'{k} records {v[0]!r}, {v[1]!r}' for k, v in sorted(got.items())))
    ep, fn = got[a]
    return ep, fn, used, None


def placed_record(run, lst, source, source_kind):
    """The floor record of the per-LST page run ``run`` (its master_catalog.csv placed from ``source``: source_kind
    'catalog-directory' or 'night-view', the view root). Nothing is written."""
    placed = os.path.join(run, CATALOG)
    rec = dict(version=VERSION, kind='per-lst', lst=lst, source=os.path.abspath(source) if source else None,
               source_kind=source_kind, written=_utc())
    if not os.path.isfile(placed):
        return dict(rec, elev_function=UNRECORDED, elev_epoch=UNRECORDED, master_catalog_sha256=None, derived_from=[],
                    reason=f'the run holds no {CATALOG}')
    rec['master_catalog_sha256'] = sha256_file(placed)
    try:
        if not source:
            ep, fn, used, why = None, None, [], 'the catalog it was placed from is not named'
        elif source_kind == 'night-view':
            ep, fn, used, why = view_floor(source, placed)
        elif source_kind == 'catalog-directory':
            ep, fn, used, why = catalog_floor(source, placed)
        else:
            ep, fn, used, why = None, None, [], f'source kind {source_kind!r} is neither a catalog directory nor a night view'
    except Exception as e:                          # noqa: BLE001 - written as the reason, never guessed past
        ep, fn, used, why = None, None, [], f'the derivation failed ({type(e).__name__}: {e})'
    if why:
        return dict(rec, elev_function=UNRECORDED, elev_epoch=UNRECORDED, derived_from=used, reason=why)
    return dict(rec, elev_function=fn, elev_epoch=ep, derived_from=used, reason=None)


def write(run, rec):
    """Write ``rec`` as <run>/_records/floor.json (a run record inside the run: placed with it). Returns its path."""
    from exopipe.phase3.core import record
    p = os.path.join(run, FLOOR_JSON)
    record.atomic_write_json(p, rec, place=False)
    return p


def _lst_entry(lst, U, d):
    """The cumulative's entry of LST ``lst``: from the floor record of ``d``, the version of the LST run ``U`` the merge
    read."""
    # versions.hold: a version's run <U>.versions/<vid>/<name> for a pointer U, U itself for a legacy run (no version)
    vid = os.path.basename(os.path.dirname(d)) if os.path.abspath(d) != os.path.abspath(U) else None
    e = dict(run=os.path.abspath(U), version=vid, version_run=os.path.abspath(d), floor_json=os.path.join(d, FLOOR_JSON),
             floor_json_sha256=None)
    fj = e['floor_json']

    def none(why):
        return dict(e, elev_function=UNRECORDED, elev_epoch=UNRECORDED, reason=why)
    if not os.path.isfile(fj):
        return none(f'the LST run {U} ({"version " + vid if vid else "not a version"}) holds no floor record ({fj}): '
                    f'placed before the 10-minute runs carried one')
    try:
        e['floor_json_sha256'] = sha256_file(fj)
        r = _load(fj)
    except (OSError, ValueError) as ex:
        return none(f'{fj} cannot be read ({type(ex).__name__})')
    if r.get('lst') != lst:
        return none(f'{fj} is the record of LST {r.get("lst")!r}, not of {lst}')
    mc = os.path.join(d, CATALOG)
    try:
        sha = sha256_file(mc)
    except OSError as ex:
        return none(f'{mc} cannot be read ({type(ex).__name__})')
    if r.get('master_catalog_sha256') != sha:
        return none(f'{fj} is not the record of {mc}: it names sha256 {str(r.get("master_catalog_sha256"))[:16]}, the file\'s '
                    f'is {sha[:16]}')
    ep, fn = r.get('elev_epoch'), r.get('elev_function')
    if fn == UNRECORDED or ep == UNRECORDED or not (ep and fn):
        return none(f'the LST run\'s own record has none: {r.get("reason") or "it names no elev_epoch / elev_function"}')
    return dict(e, elev_function=fn, elev_epoch=ep, reason=None)


def cumulative_record(run, lst_runs):
    """The floor record of the cumulative run ``run`` merged from ``lst_runs`` {LST: (the LST run U, the version run the
    merge read)}. Nothing is written."""
    p = os.path.join(run, CATALOG)
    return dict(version=VERSION, kind='cumulative', written=_utc(),
                master_catalog_sha256=sha256_file(p) if os.path.isfile(p) else None,
                lsts={lst: _lst_entry(lst, U, d) for lst, (U, d) in sorted(lst_runs.items())})


def read_served(run, lst=None):
    """(elev_epoch, elev_function, words) of the served run ``run``'s own floor record for the hour's LST ``lst``:
    words name the record; or (None, None, ABSENT) when the run holds no floor.json; or (None, None, why) when it holds no
    usable record: unreadable, not the record of the served master_catalog.csv (sha256), without an entry of the LST, or
    UNRECORDED (its reason)."""
    fj = os.path.join(run, FLOOR_JSON)
    if not os.path.lexists(fj):
        return None, None, ABSENT
    try:
        r = _load(fj)
    except (OSError, ValueError) as e:
        return None, None, f'{fj} cannot be read ({type(e).__name__})'
    mc = os.path.join(run, CATALOG)
    try:
        sha = sha256_file(mc)
    except OSError as e:
        return None, None, f'{mc} cannot be read ({type(e).__name__})'
    if r.get('master_catalog_sha256') != sha:
        return None, None, (f'{fj} is not the record of its master_catalog.csv: it names sha256 '
                            f'{str(r.get("master_catalog_sha256"))[:16]}, the served file\'s is {sha[:16]}')
    if r.get('kind') == 'cumulative':
        e = (r.get('lsts') or {}).get(lst)
        if not isinstance(e, dict):
            return None, None, f'{fj} has no entry for LST {lst}'
        where = f'{fj} (its entry for LST {lst})'
    elif r.get('kind') == 'per-lst':
        if lst is not None and r.get('lst') != lst:
            return None, None, f'{fj} is the record of LST {r.get("lst")!r}, not of {lst}'
        e, where = r, fj
    else:
        return None, None, f'{fj} is of no known kind ({r.get("kind")!r})'
    ep, fn = e.get('elev_epoch'), e.get('elev_function')
    if fn == UNRECORDED or ep == UNRECORDED or not (ep and fn):
        return None, None, f'{where}: {e.get("reason") or "it names no elev_epoch / elev_function"}'
    return ep, fn, where
