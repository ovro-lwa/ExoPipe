#!/usr/bin/env python3
"""STANDING TEST - the verify of a per-hour 10-minute search append (`exopipe3 search --tier sublst --epochs <LST>_<date>`):
lib/search/tier_sublst.append_window (before the publish) and verify_append (after it).

Before this change the verify of an append ran the content tests of EVERY product of the published cell (cumulative
records, every night's frames and every stamp) after every append, and the publish then ran them all a second time
through add_output: 75% of the step's time (profile 2026-12-21). Now the content tests run once, on what the append wrote
(every cumulative record, the night's frames and stamps, the stamps of changed rows); every other file is proven unchanged
since a content test of the cell passed on it. The gate refuses what it refused before:

  window     a file the publish did not write changed in place (same size, new bytes), deleted, or added during the
             publish, a stray directory added, a directory that cannot be listed (during the publish, or before and
             after it), a written file gone after the publish: refused, the publish rolled back, the cell's listing
             (files AND directories) as before. A swept stale temporary file of a written file and the directories the
             publish made are its own. A file replaced by rename within one second of its last change (the same times
             on Lustre's whole seconds) is a change by its inode; an empty file is kept by inode only when it is a *.lock
             file
  between    an older stamp rewritten in place or an older frame deleted between two appends: the cell is no longer the
             state the last record verified, so every product is tested (as before) and the failed test refuses; a stray
             file added between appends makes the append test every product (it passes, as before)
  tested     a corrupted cumulative CSV, a failing stamp of the night and a failing frame of the night refuse in the
             scoped verify; an older frame the append rewrites has its pbcorr sibling and its stamps read, an older stamp
             (any of its files) the append rewrites is read (each refuses when it no longer matches)
  errors     a night's catalogue with a NUL byte or an invalid UTF-8 byte: no scoped proof, every product tested, the
             content test refuses and the publish is rolled back; an exception or a KeyboardInterrupt inside the verify,
             or an OSError or a KeyboardInterrupt in the middle of the publish's copies, rolls the publish back (the
             file being placed too), is noted and propagates (status error); a rollback that itself fails is said, with
             where the replaced files are: the failed verify refuses with it, an error inside the verify keeps its own
             error, and a KeyboardInterrupt during a rollback is noted and propagates
  reread     each append re-reads a rotating share (1/VERIFY_REREAD_EVERY) of the older frames and stamps, so every
             older file is read within that many appends, a frame, its pbcorr partner and its stamps together: a
             corruption below the file system (bytes changed, inode and times kept) is refused within them; a frame's
             share follows its night and 10-minute window (T00-T05 of the hour), so consecutive nights fill the
             shares evenly; VERIFY_REREAD_EVERY must be a whole number >= 1
  scope      the scoped verify reads the night's frames and stamps and every cumulative record, not the older frames and
             stamps; a changed catalogue row has its stamp read; the content tests run once (outputs recorded with the
             verify's results, their context without the verify's scope); a changed catalogue header has every stamp
             read; a changed verify_context (PB maps, numpy and astropy versions among it), a changed product list, a
             record of another published dir, a record that is not done, code changed since the verifying record or any
             older link of the chain (verified_cell.code, record.code_current), a verified state without a code map, a
             catalogue changed before the window and VERIFY_SCOPE = 'full' each test
             every product; code edited on disk during the run, or a module of the link's code map edited before this
             run first imported it, records no verified state; a file changed while the
             tests run is caught at the next append (the verified manifest is the one taken before the tests); a newer
             done record that verified nothing is passed over; an empty lock file opened between appends is no change; a
             refused append records no verified state
  first      a first publish (no --epochs) keeps its verify of the attempt and the tests of the published products
  excluded   a night of the published cell excluded since (data_decisions) does not stop the append of another night: the
             verify passes, the record counts and names it, and the next append still reads only what it wrote; the
             appended night excluded during its search refuses and is rolled back; so does an earlier night under
             catalog_sublst.NIGHT_EXCLUDED_AFTER_SEARCH = 'refuse-the-attempt'
  stamps     candidate_stamps' match_frame with ``only`` reads those rows' stamps alone and still matches the stamp
             directories against every catalogue row

The content tests are stand-ins (a file holding 'BAD' fails; the stamp stand-in keeps match_frame's rules), run as
core/validate.run runs a test (one that raises is a failed test); run_unit, the publish, the manifests and the records are
the real ones. The re-read share is set so large that no synthetic file falls in it, except in the tests of the share.
Synthetic files only, each test in its own temporary directory.
Run standalone:
    python tests/test_search_sublst_verify_append.py [test_name ...]
"""
import contextlib
import csv
import json
import os
import shutil
import sys
import tempfile
import time
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from exopipe.phase3.core import placement                     # noqa: E402
from exopipe.phase3.core import record                        # noqa: E402
from exopipe.phase3.core import validate                      # noqa: E402
from exopipe.phase3.lib.search import tests as ST             # noqa: E402
from exopipe.phase3.lib.search import tier_sublst as TS       # noqa: E402

LABEL, CELL, LST, BAND, S, ARM = 'SLST00B', '00h_18MHz', '00h', '18MHz', 'I', 'B'
COLS = ['cand_id', 'lst', 'date', 'band', 'stokes', 'ra', 'dec']
NIGHTS = ('2026-12-01', '2026-12-02', '2026-12-03', '2026-12-04', '2026-12-05')
STAMPS_PER_NIGHT = 3
REREAD = [1 << 40]              # search_sublst.VERIFY_REREAD_EVERY in _append: no synthetic file is in a re-read share
                                # (the shares of the synthetic paths and cand_ids are all far above the few appends)


# ---- the synthetic cell ----------------------------------------------------------------------------------------------------
def _put(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(text.encode() if isinstance(text, str) else text)


def _blob(tag):
    return (tag + ' ' * 64)[:64].encode()                     # every file 64 bytes: a corruption keeps its size


def _rr(root):
    return os.path.join(root, 'transients', f'Run_{LABEL}')


def _frames_dir(root):
    return os.path.join(root, f'Run_{LABEL}', 'iresid', CELL)


def _frame(root, night, pb=False):
    return os.path.join(_frames_dir(root), f'{night}T02_{S}_redo_resid_{"pbcorr_" if pb else ""}{BAND}.fits')


def _cid(night, k):
    return f'I1_{LST}_{night}T02_{BAND}_{k:04d}'


def _stamp(root, cid, kind='resid'):
    name = {'resid': f'{cid}_resid.fits', 'master': f'{cid}_master.fits', 'png': f'{cid}.png'}[kind]
    return os.path.join(_rr(root), 'candidates', cid, name)


def _rows(root, name):
    p = os.path.join(_rr(root), name)
    if not os.path.exists(p):
        return []
    with open(p, newline='') as f:
        return list(csv.reader(f))[1:]


def _write_csv(root, name, head, rows):
    p = os.path.join(_rr(root), name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)


def _night(root, night, bad_stamp=False, bad_frame=False):
    """The files one night's search writes into an attempt (or a first published cell): its two frames, its stamps, its
    catalogue and image-ledger rows (appended to the cumulative files already there)."""
    _put(_frame(root, night), _blob(f'FRAME {night}' + (' BAD' if bad_frame else '')))
    _put(_frame(root, night, pb=True), _blob(f'FRAME pbcorr {night}'))
    cat = _rows(root, 'master_catalog.csv')
    for k in range(STAMPS_PER_NIGHT):
        c = _cid(night, k)
        _put(_stamp(root, c), _blob('BAD' if bad_stamp and k == 1 else f'STAMP {c}'))
        _put(_stamp(root, c, 'master'), _blob(f'MASTER {c}'))
        _put(_stamp(root, c, 'png'), _blob(f'PNG {c}'))
        cat.append([c, LST, f'{night}T02', BAND, S, f'{10 + k}.5', '37.2'])
    _write_csv(root, 'master_catalog.csv', COLS, cat)
    _write_csv(root, 'v_deep_images.csv', ['date', 'stokes'], _rows(root, 'v_deep_images.csv') + [[f'{night}T02', S]])
    _put(os.path.join(_rr(root), 'v_deep_images.csv.lock'), b'')


def _first_cell(pub, nights=NIGHTS[:2]):
    for n in nights:
        _night(pub, n)
    _put(os.path.join(pub, f'{CELL}.log'), f'searched {CELL}\n')


# ---- stand-in content tests: 'BAD' in a file fails; the image ledger names every frame; the stamps follow match_frame ----
READS = []


def _result(cls, ok, detail=''):
    return [{'name': f'{cls}.standin', 'passed': bool(ok), 'value': None, 'detail': detail}]


def _standin(cls, path, **ctx):
    READS.append((cls, path, ctx.get('only')))
    since = ''
    if cls in ('detections', 'image_ledger'):                 # the real tests' exclusion rule, on this file's row dates
        rows = _rows(os.path.dirname(os.path.dirname(os.path.dirname(path))), os.path.basename(path))
        bad, since = ST._excluded_since(LST, BAND, [r[2 if cls == 'detections' else 0] for r in rows], ctx.get('tier'),
                                        ctx.get('appended'))
        if bad:
            return _result(cls, False, f'STALE: {bad}')
    if cls == 'candidate_stamps':
        rows = [dict(zip(COLS, r)) for r in _rows(os.path.dirname(os.path.dirname(os.path.dirname(path))),
                                                    'master_catalog.csv')]
        if sorted(r['cand_id'] for r in rows) != sorted(os.listdir(path)):
            return _result(cls, False, 'stamp directories != catalogue rows')
        only = ctx.get('only')
        for r in rows:
            c = r['cand_id']
            if only is not None and c not in only:
                continue
            READS.append(('stamp', c, None))
            root = ST.attempt_of(path)
            files = [_stamp(root, c, k) for k in ('resid', 'master', 'png')]
            if not all(os.path.exists(f) for f in files) or any(b'BAD' in open(f, 'rb').read() for f in files):
                return _result(cls, False, f'{c}: stamp missing or bad')
            fr = ST.frame_path(root, LABEL, r['lst'], r['band'], r['date'], r['stokes'])
            if not os.path.exists(fr) or open(fr, 'rb').read() != _blob(f'FRAME {r["date"][:10]}'):
                return _result(cls, False, f'{c}: not the searched frame it was cut from')    # match_frame's pixel test
        return _result(cls, True)
    if cls == 'search_frame' and '_pbcorr_' in os.path.basename(path):              # pbcorr_matches_plain reads both
        plain = path.replace('_redo_resid_pbcorr_', '_redo_resid_')
        tag = open(path, 'rb').read().split()[2:]
        return _result(cls, os.path.exists(plain) and open(plain, 'rb').read().split()[1:] == tag and b'BAD' not in
                       open(path, 'rb').read(), 'sibling != plain')
    if cls == 'image_ledger':
        root = ST.attempt_of(path)
        want = sorted(f for r in _rows(root, 'v_deep_images.csv') for f in (os.path.basename(_frame(root, r[0][:10])),
                                                                          os.path.basename(_frame(root, r[0][:10], True))))
        have = sorted(os.listdir(_frames_dir(root))) if os.path.isdir(_frames_dir(root)) else []
        return _result(cls, want == have, f'frames {have} != image rows {want}' if want != have else since)
    return _result(cls, b'BAD' not in open(path, 'rb').read(), since)


def _run_standin(cls, path, **ctx):
    """core/validate.run around the stand-in: a test that raises is a failed test, recorded."""
    try:
        return _standin(cls, path, **ctx)
    except Exception as e:                              # noqa: BLE001 - as validate.run
        return _result(cls, False, f'test raised {type(e).__name__}: {e}')


# ---- one per-hour append through run_unit (the plan, the engine, the seed check and the leases stand in) ---------------
def _plan(root, night):
    return dict(cell=CELL, stokes=S, band=BAND, arm=ARM, label=LABEL, publish=os.path.join(root, 'out', f'search_{ARM}',
                                                                                          f'{CELL}_{S}'),
                date=night, refuse='', noinput='', gates=[], tree='t', coadd=os.path.join(root, 'coadd'), windows=[],
                excluded_nights=[], phase2_refused={}, included_dates=[night], admitted=[night], inputs=[])


def _append(root, night, bad_stamp=False, bad_frame=False, attempt_hook=None, publish_hook=None,
            stages=('detect', 'verify', 'publish'), first=False):
    """run_unit of the night's append. The detect stand-in seeds the attempt with the published cumulative files (as
    seed_attempt) and appends the night (as the engine); attempt_hook(attempt) then alters it; publish_hook(pub) runs
    right after the real publish. first=True: a first publish (no night). Returns the unit's record."""
    from exopipe.phase3.config import CFG
    plan = _plan(root, None if first else night)
    pub = plan['publish']

    def preflight(args, run, cell, lst, band, stokes, date):
        return dict(plan)

    def detect(run, u, p, attempt):
        for name in ('master_catalog.csv', 'v_deep_images.csv'):
            src = os.path.join(_rr(pub), name)
            if os.path.exists(src) and not first:
                os.makedirs(_rr(attempt), exist_ok=True)
                shutil.copy2(src, os.path.join(_rr(attempt), name))
        for n in ((night,) if not first else NIGHTS[:2]):
            _night(attempt, n, bad_stamp=bad_stamp, bad_frame=bad_frame)
        _put(os.path.join(attempt, f'{CELL}.log'), f'searched {night}\n')
        p['seed_state'] = {}
        if attempt_hook:
            attempt_hook(attempt)
        return dict(summary='stand-in', rc=0, image_rows=1)

    real_publish = TS.publish

    def publish(u, run, p, attempt):
        out = real_publish(u, run, p, attempt)
        if publish_hook:
            publish_hook(out[0])
        return out

    names = dict(preflight=preflight, detect=detect, publish=publish, seed_changed=lambda run_dir, state: None,
                 lease_root=lambda out_root: os.path.join(out_root, '_leases'), make_lease=lambda *a, **k: None,
                 wait_free=lambda *a, **k: None)
    saved = {k: getattr(TS, k) for k in names}
    saved_run = validate.run
    saved_every = CFG.search_sublst.VERIFY_REREAD_EVERY
    CFG.search_sublst.VERIFY_REREAD_EVERY = REREAD[0]   # as read (CFG.set would coerce 2.5 or True to the key's type)
    run = record.Run('search', ['test'], os.path.join(root, 'out'), CFG, config_sections=None)
    unit = TS._unit_name(ARM, CELL, S, None if first else night)
    for k, v in names.items():
        setattr(TS, k, v)
    validate.run = _run_standin
    del READS[:]
    try:
        args = types.SimpleNamespace(sublst_arm=ARM, replay_attempt=None, sublst_keep_attempt=False)
        with contextlib.suppress(record.Refusal):
            TS.run_unit(args, run, CELL, LST, BAND, S, None if first else night, list(stages), os.path.join(root, 'work'))
    finally:
        for k, v in saved.items():
            setattr(TS, k, v)
        validate.run = saved_run
        CFG.search_sublst.VERIFY_REREAD_EVERY = saved_every
    rec = record.load_record(os.path.join(root, 'out'), 'search', unit)
    assert rec is not None, unit
    return rec


def _cell(root):
    return _plan(root, None)['publish']


def _setup(root, appended=1):
    """A published cell of nights 1-2 (no record: as published before this change) and ``appended`` done appends."""
    _first_cell(_cell(root))
    for n in NIGHTS[2:2 + appended]:
        rec = _append(root, n)
        assert rec['status'] == 'done', (n, rec['status'], rec.get('reason'))
    time.sleep(0.05)            # a file's ctime ticks at the kernel's coarse clock: a later change gets another ctime


def _scope(rec):
    return (rec.get('meta') or {}).get('verify_scope') or {}


def _read(cls):
    return sorted(os.path.basename(p) if cls != 'stamp' else p for c, p, _o in READS if c == cls)


def _state(pub):
    """{relative path: bytes} of every file of the published cell, and {relative path + '/': b'<dir>'} of every
    directory under it: the listing as well as the bytes."""
    out = {}
    for d, ds, fs in os.walk(pub):
        for x in ds:
            out[os.path.relpath(os.path.join(d, x), pub) + '/'] = b'<dir>'
        for f in fs:
            p = os.path.join(d, f)
            out[os.path.relpath(p, pub)] = (b'<link>' + os.readlink(p).encode()) if os.path.islink(p) else \
                open(p, 'rb').read()
    return out


def _refused_and_rolled_back(rec, before, pub, check):
    assert rec['status'] == 'refused', (rec['status'], rec.get('reason'))
    assert check in rec.get('reason', ''), rec.get('reason')
    assert 'verified_cell' not in rec['meta'], rec['meta']          # a refused append vouches for no state
    after = _state(pub)
    # the rollback restores every replaced file and removes every created one (the night's frames, stamps and log) and
    # the directories made for them (the night's stamp directories)
    assert after == before, sorted(k for k in set(after) | set(before) if after.get(k) != before.get(k))[:5]


def _tmp():
    return tempfile.mkdtemp(prefix='sublst_verify_append_')


# ---- the scoped verify ---------------------------------------------------------------------------------------------------
def test_append_tests_what_it_wrote_and_runs_the_tests_once():
    root = _tmp()
    try:
        _first_cell(_cell(root))
        rec = _append(root, NIGHTS[2])                 # the first append after the change: no record verified the cell
        assert rec['status'] == 'done', rec.get('reason')
        assert _scope(rec)['mode'] == 'full' and 'no done record' in _scope(rec)['why'], _scope(rec)
        assert len(_read('search_frame')) == 6 and len(_read('stamp')) == 9, (_read('search_frame'), _read('stamp'))
        assert rec['meta']['verified_cell']['manifest'], rec['meta']
        time.sleep(0.05)
        rec = _append(root, NIGHTS[3])                 # the next append: the cell is the state the record verified
        assert rec['status'] == 'done', rec.get('reason')
        sc = _scope(rec)
        assert sc['mode'] == 'append' and sc['verified_by'] == TS._unit_name(ARM, CELL, S, NIGHTS[2]), sc
        assert _read('search_frame') == sorted(os.path.basename(_frame('', NIGHTS[3], pb)) for pb in (False, True)), \
            _read('search_frame')
        assert _read('stamp') == sorted(_cid(NIGHTS[3], k) for k in range(STAMPS_PER_NIGHT)), _read('stamp')
        for cls in ('detections', 'image_ledger', 'sublst_search_log'):        # every cumulative record and log is tested
            assert _read(cls), cls
        assert len(_read('sublst_search_log')) == 3, _read('sublst_search_log')   # the pass's log and both nights' logs
        assert (sc['frames_unchanged'], sc['frames_tested'], sc['stamps_tested'], sc['rows']) == (6, 2, 3, 12), sc
        # the tests ran once: each product's results are the verify's, recorded on it; no second run through add_output
        names = [t['name'] for t in rec['tests']]
        assert not [n for n in names if n.endswith('.standin') and not n.startswith('verify:')], names
        n_tested = len([c for c, _p, _o in READS if c != 'stamp'])
        assert len([n for n in names if n.endswith('.standin')]) == n_tested, (names, n_tested)
        assert len(READS) == n_tested + 3
        outs = {o['path']: o for o in rec['outputs']}
        assert len([o for o in outs.values() if o['class'] == 'search_frame']) == 8                 # every product recorded
        assert all('only' not in (o.get('ctx') or {}) for o in outs.values())   # a resume re-tests them in full
        assert {'verify:older_files_unchanged', 'verify:unchanged_since_verified'} <= set(names), names
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_a_changed_catalogue_row_has_its_stamp_read():
    root = _tmp()
    try:
        _setup(root)
        old = _cid(NIGHTS[0], 2)

        def move(attempt):                              # the append rewrites an older row (its position)
            rows = _rows(attempt, 'master_catalog.csv')
            for r in rows:
                if r[0] == old:
                    r[5] = '99.0'
            _write_csv(attempt, 'master_catalog.csv', COLS, rows)
        rec = _append(root, NIGHTS[3], attempt_hook=move)
        assert rec['status'] == 'done' and _scope(rec)['mode'] == 'append', (rec.get('reason'), _scope(rec))
        assert _read('stamp') == sorted([old] + [_cid(NIGHTS[3], k) for k in range(STAMPS_PER_NIGHT)]), _read('stamp')
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---- corruption inside the publish window: refused, rolled back ----------------------------------------------------------
def _window_case(change):
    """An append during whose publish ``change`` alters the published cell: refused by the window check, the publish
    rolled back (the alteration itself is not the publish's: it stays). Returns the record."""
    root = _tmp()
    try:
        _setup(root)
        pub = _cell(root)
        before = _state(pub)
        rec = _append(root, NIGHTS[3], publish_hook=change)
        change(os.path.join(root, 'expected'))          # the same alteration on a copy of the state before
        expect = dict(before)
        for rel in (os.path.relpath(_stamp('', _cid(NIGHTS[0], 1))), os.path.relpath(_frame('', NIGHTS[0])),
                    os.path.relpath(os.path.join(_frames_dir(''), 'stray.fits'))):
            q = os.path.join(root, 'expected', rel)
            if change is _delete_frame and rel == os.path.relpath(_frame('', NIGHTS[0])):
                expect.pop(rel)
            elif os.path.exists(q):
                expect[rel] = open(q, 'rb').read()
        _refused_and_rolled_back(rec, expect, pub, 'verify:older_files_unchanged')
        return rec
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _rewrite_stamp(pub):
    p = _stamp(pub, _cid(NIGHTS[0], 1))
    if not os.path.exists(p):
        return _put(p, _blob('BAD'))
    st = os.stat(p)
    with open(p, 'r+b') as f:                           # in place: same inode, same size, new bytes
        f.write(_blob('BAD'))
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))    # and the old mtime put back


def _delete_frame(pub):
    if os.path.exists(_frame(pub, NIGHTS[0])):
        os.remove(_frame(pub, NIGHTS[0]))


def _stray(pub):
    _put(os.path.join(_frames_dir(pub), 'stray.fits'), _blob('STRAY'))


def test_window_older_stamp_rewritten_same_size_refuses():
    rec = _window_case(_rewrite_stamp)
    assert 'changed' in rec['reason'], rec['reason']


def test_window_older_frame_deleted_refuses():
    rec = _window_case(_delete_frame)
    assert 'missing' in rec['reason'], rec['reason']


def test_window_stray_file_added_refuses():
    rec = _window_case(_stray)
    assert 'stray.fits: added' in rec['reason'], rec['reason']


def test_window_stray_directory_added_refuses():
    root = _tmp()
    try:
        _setup(root)
        rec = _append(root, NIGHTS[3], publish_hook=lambda pub: os.makedirs(os.path.join(_frames_dir(pub), 'strays')))
        assert rec['status'] == 'refused' and 'strays: added' in rec['reason'], rec.get('reason')
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_window_unlistable_directory_refuses_and_is_named():
    if os.geteuid() == 0:                               # root lists any directory
        return
    root = _tmp()
    d = None
    try:
        _setup(root)
        d = os.path.dirname(_stamp(_cell(root), _cid(NIGHTS[0], 0)))
        rec = _append(root, NIGHTS[3], publish_hook=lambda pub: os.chmod(d, 0))
        assert rec['status'] == 'refused' and "'unreadable', 'PermissionError'" in rec['reason'], rec.get('reason')
    finally:
        if d:
            os.chmod(d, 0o755)
        shutil.rmtree(root, ignore_errors=True)


def test_window_swept_temporary_file_of_a_written_file_is_the_publishs_own():
    """A killed earlier publish's temporary file of a file this publish writes is swept by it (placement.sweep): no
    refusal. The same name of a file the publish does not write vanishing is refused."""
    root = _tmp()
    saved = placement._changed
    try:
        _setup(root)
        pub = _cell(root)
        cat = os.path.join(_rr(pub), 'master_catalog.csv')
        _put(cat + '.4242.0123abcd.tmp', b'partial')
        placement._changed = lambda st: 0.0             # the leftover is older than placement.STALE_TEMP_S
        rec = _append(root, NIGHTS[3])
        assert rec['status'] == 'done' and not os.path.exists(cat + '.4242.0123abcd.tmp'), rec.get('reason')
        assert _scope(rec)['mode'] == 'full', _scope(rec)          # the leftover was not in the verified state
        frame = _frame(pub, NIGHTS[0])
        _put(frame + '.4242.0123abcd.tmp', b'partial')
        time.sleep(0.05)
        rec = _append(root, NIGHTS[4], publish_hook=lambda p: os.remove(frame + '.4242.0123abcd.tmp'))
        assert rec['status'] == 'refused' and '.0123abcd.tmp: missing' in rec['reason'], rec.get('reason')
    finally:
        placement._changed = saved
        shutil.rmtree(root, ignore_errors=True)


# ---- corruption between appends: the whole cell is tested, as before -----------------------------------------------------
def test_between_appends_older_stamp_rewritten_refuses():
    root = _tmp()
    try:
        _setup(root)
        pub = _cell(root)
        _rewrite_stamp(pub)
        before = _state(pub)
        rec = _append(root, NIGHTS[3])
        assert _scope(rec)['mode'] == 'full' and 'not in the state' in _scope(rec)['why'], _scope(rec)
        _refused_and_rolled_back(rec, before, pub, 'candidate_stamps.standin')
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_between_appends_older_frame_deleted_refuses():
    root = _tmp()
    try:
        _setup(root)
        pub = _cell(root)
        _delete_frame(pub)
        before = _state(pub)
        rec = _append(root, NIGHTS[3])
        assert _scope(rec)['mode'] == 'full', _scope(rec)
        _refused_and_rolled_back(rec, before, pub, 'image_ledger.standin')
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_between_appends_stray_file_tests_every_product():
    root = _tmp()
    try:
        _setup(root)
        _put(os.path.join(_cell(root), 'notes.txt'), 'a stray file\n')
        rec = _append(root, NIGHTS[3])
        assert rec['status'] == 'done' and _scope(rec)['mode'] == 'full', (rec.get('reason'), _scope(rec))
        assert len(_read('search_frame')) == 8 and len(_read('stamp')) == 12, (_read('search_frame'), _read('stamp'))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_between_appends_lock_file_opened_is_no_change():
    root = _tmp()
    try:
        _setup(root)
        lk = os.path.join(_rr(_cell(root)), 'v_deep_images.csv.lock')
        with open(lk, 'w'):                             # a writer's lock: times change, bytes stay none
            pass
        rec = _append(root, NIGHTS[3])
        assert rec['status'] == 'done' and _scope(rec)['mode'] == 'append', (rec.get('reason'), _scope(rec))
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---- what the append writes is tested --------------------------------------------------------------------------------------
def test_corrupted_cumulative_csv_refuses():
    root = _tmp()
    try:
        _setup(root)
        pub = _cell(root)
        before = _state(pub)

        def corrupt(attempt):
            rows = _rows(attempt, 'master_catalog.csv')
            rows[0][6] = 'BAD'
            _write_csv(attempt, 'master_catalog.csv', COLS, rows)
        rec = _append(root, NIGHTS[3], attempt_hook=corrupt)
        assert _scope(rec)['mode'] == 'append', _scope(rec)
        _refused_and_rolled_back(rec, before, pub, 'detections.standin')
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_failing_frame_of_the_night_refuses():
    root = _tmp()
    try:
        _setup(root)
        pub = _cell(root)
        before = _state(pub)
        rec = _append(root, NIGHTS[3], bad_frame=True)
        assert _scope(rec)['mode'] == 'append', _scope(rec)
        _refused_and_rolled_back(rec, before, pub, 'search_frame.standin')
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _older_night_rewritten(root, plain_only):
    """An append whose attempt also holds an older night's frame(s), redone (the publish writes them): the frames' own
    tests pass; a stamp cut from the old frame, or a pbcorr sibling of the old plain frame, no longer matches."""
    pub = _cell(root)
    before = _state(pub)

    def redo(attempt):
        _put(_frame(attempt, NIGHTS[0]), _blob('FRAME redone'))
        if not plain_only:
            _put(_frame(attempt, NIGHTS[0], pb=True), _blob('FRAME pbcorr redone'))
    return _append(root, NIGHTS[3], attempt_hook=redo), before, pub


def test_an_older_frame_the_append_rewrites_has_its_sibling_read():
    root = _tmp()
    try:
        _setup(root)
        rec, before, pub = _older_night_rewritten(root, plain_only=True)
        assert _scope(rec)['mode'] == 'append', _scope(rec)
        _refused_and_rolled_back(rec, before, pub, 'search_frame.standin')
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_an_older_frame_the_append_rewrites_has_its_stamps_read():
    root = _tmp()
    try:
        _setup(root)
        rec, before, pub = _older_night_rewritten(root, plain_only=False)
        assert _scope(rec)['mode'] == 'append', _scope(rec)
        _refused_and_rolled_back(rec, before, pub, 'candidate_stamps.standin')
        assert 'search_frame.standin' not in rec['reason'], rec['reason']     # the frames themselves pass
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_an_older_stamp_the_append_rewrites_is_read():
    root = _tmp()
    try:
        _setup(root)
        pub = _cell(root)
        before = _state(pub)
        old = _cid(NIGHTS[0], 0)
        rec = _append(root, NIGHTS[3], attempt_hook=lambda a: _put(_stamp(a, old), _blob('BAD')))
        assert _scope(rec)['mode'] == 'append', _scope(rec)
        _refused_and_rolled_back(rec, before, pub, 'candidate_stamps.standin')
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_window_written_file_gone_after_the_publish_refuses():
    root = _tmp()
    try:
        _setup(root)
        lk = os.path.join(_rr(_cell(root)), 'v_deep_images.csv.lock')
        rec = _append(root, NIGHTS[3], publish_hook=lambda pub: os.remove(lk))
        assert rec['status'] == 'refused' and 'not a file after it' in rec['reason'], rec.get('reason')
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_changed_product_list_or_published_dir_tests_every_product():
    root = _tmp()
    saved = TS.products
    try:
        _setup(root)
        TS.products = lambda r, plan: [(p, c, dict(x, extra=1)) for p, c, x in saved(r, plan)]   # products() changed
        rec = _append(root, NIGHTS[3])
        assert rec['status'] == 'done' and _scope(rec)['mode'] == 'full', _scope(rec)
        assert 'product list' in _scope(rec)['why'], _scope(rec)
        TS.products = saved
        time.sleep(0.05)
        p = record.record_path(os.path.join(root, 'out'), 'search', TS._unit_name(ARM, CELL, S, NIGHTS[3]))
        rec = json.load(open(p))
        rec['meta']['verified_cell']['dir'] = '/elsewhere'
        json.dump(rec, open(p, 'w'))
        rec = _append(root, NIGHTS[4])
        assert rec['status'] == 'done' and _scope(rec)['mode'] == 'full', _scope(rec)
        assert 'another published dir' in _scope(rec)['why'], _scope(rec)
    finally:
        TS.products = saved
        shutil.rmtree(root, ignore_errors=True)


def test_failing_stamp_of_the_night_refuses():
    root = _tmp()
    try:
        _setup(root)
        pub = _cell(root)
        before = _state(pub)
        rec = _append(root, NIGHTS[3], bad_stamp=True)
        assert _scope(rec)['mode'] == 'append', _scope(rec)
        _refused_and_rolled_back(rec, before, pub, 'candidate_stamps.standin')
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---- when the whole cell is tested ------------------------------------------------------------------------------------------
def test_changed_tests_or_settings_test_every_product():
    root = _tmp()
    saved = TS.verify_context
    try:
        _setup(root)
        TS.verify_context = lambda plan: ('another', {})
        rec = _append(root, NIGHTS[3])
        assert rec['status'] == 'done' and _scope(rec)['mode'] == 'full', _scope(rec)
        assert 'verify_context' in _scope(rec)['why'], _scope(rec)
        assert len(_read('search_frame')) == 8, _read('search_frame')
    finally:
        TS.verify_context = saved
        shutil.rmtree(root, ignore_errors=True)


def test_verify_context_names_the_tests_and_values():
    d, parts = TS.verify_context(_plan('/nonexistent', None))
    assert len(d) == 64 and TS.verify_context(_plan('/nonexistent', None))[0] == d
    assert 'match_frame' in parts['tests']['candidate_stamps'] and 'pbcorr_matches_plain' in parts['tests']['search_frame']
    assert set(parts['engine_values']) == {TS.TIER, 'deep'}
    assert 'sources' not in parts                       # the code is the verifying record's own (record.code_current)


def test_verify_context_holds_the_pb_maps():
    from exopipe.phase3.lib.frames import deep_cells
    root = _tmp()
    saved = deep_cells.roots_table
    try:
        pb = os.path.join(root, CELL, 'coadd_final', f'PB_deep_{BAND}.fits')
        _put(pb, _blob('PB'))
        deep_cells.roots_table = lambda *a, **k: {CELL: root}
        d1, parts = TS.verify_context(_plan(root, None))
        assert parts['pb_root'] == root and list(parts['pb_maps']) == [os.path.basename(pb)], parts
        time.sleep(0.05)
        with open(pb, 'r+b') as f:                      # the map rewritten in place
            f.write(_blob('PB2'))
        assert TS.verify_context(_plan(root, None))[0] != d1
    finally:
        deep_cells.roots_table = saved
        shutil.rmtree(root, ignore_errors=True)


def test_verify_context_holds_the_numpy_and_astropy_versions():
    import astropy
    import numpy
    d = TS.verify_context(_plan('/nonexistent', None))[0]
    for mod in (numpy, astropy):
        v = mod.__version__
        try:
            mod.__version__ = v + '.other'
            assert TS.verify_context(_plan('/nonexistent', None))[0] != d, mod.__name__
        finally:
            mod.__version__ = v


def test_a_record_not_done_is_no_proof():
    root = _tmp()
    try:
        _setup(root)
        p = record.record_path(os.path.join(root, 'out'), 'search', TS._unit_name(ARM, CELL, S, NIGHTS[2]))
        rec = json.load(open(p))
        rec['status'] = 'error'
        json.dump(rec, open(p, 'w'))
        rec = _append(root, NIGHTS[3])
        assert rec['status'] == 'done' and _scope(rec)['mode'] == 'full', _scope(rec)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_a_newer_record_that_verified_nothing_is_skipped():
    """A done record of the cell with no verified state (a run without the verify stage that published nothing, say) is
    passed over: the record that verified the cell still decides."""
    root = _tmp()
    try:
        _setup(root)
        time.sleep(0.05)
        p = record.record_path(os.path.join(root, 'out'), 'search', TS._unit_name(ARM, CELL, S, '2026-12-30'))
        json.dump({'status': 'done', 'meta': {}}, open(p, 'w'))
        rec = _append(root, NIGHTS[3])
        assert rec['status'] == 'done' and _scope(rec)['mode'] == 'append', _scope(rec)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_verify_scope_full_tests_every_product():
    from exopipe.phase3.config import CFG
    root = _tmp()
    saved = CFG.search_sublst.VERIFY_SCOPE
    try:
        _setup(root)
        CFG.set('search_sublst.VERIFY_SCOPE', 'full')
        rec = _append(root, NIGHTS[3])
        assert rec['status'] == 'done' and _scope(rec)['mode'] == 'full', _scope(rec)
        assert len(_read('stamp')) == 12, _read('stamp')
    finally:
        CFG.set('search_sublst.VERIFY_SCOPE', saved)
        shutil.rmtree(root, ignore_errors=True)


@contextlib.contextmanager
def _excluded(nights, policy=None):
    """data_decisions excluding ``nights`` (a list, read at each question) in every scope, and the 10-minute decision."""
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import exclusions
    was, had = exclusions.for_tier, CFG.catalog_sublst.NIGHT_EXCLUDED_AFTER_SEARCH
    exclusions.for_tier = lambda tier=None, **k: types.SimpleNamespace(
        excluded_constituents=lambda lst, scope, dates: sorted(d for d in dates if d in nights))
    CFG.set('catalog_sublst.NIGHT_EXCLUDED_AFTER_SEARCH', policy or had, 'test')
    try:
        yield
    finally:
        exclusions.for_tier = was
        CFG.set('catalog_sublst.NIGHT_EXCLUDED_AFTER_SEARCH', had, 'test')


def _details(rec, cls):
    return [c.get('detail') or '' for c in rec['tests'] if c['name'].endswith(f'{cls}.standin')]


def test_an_earlier_night_excluded_since_does_not_stop_the_append():
    root = _tmp()
    try:
        _setup(root)
        with _excluded([NIGHTS[0]]):
            for n in NIGHTS[3:5]:                             # the second: the list of the products is told as the same one
                rec = _append(root, n)
                assert rec['status'] == 'done', rec.get('reason')
                assert _scope(rec)['mode'] == 'append', _scope(rec)
                for cls in ('detections', 'image_ledger'):
                    n_rows = STAMPS_PER_NIGHT if cls == 'detections' else 1
                    det = _details(rec, cls)
                    assert det and all(f'{n_rows} row(s) on 1 earlier night(s) excluded now' in d
                                       and d.endswith(f'{NIGHTS[0]} ({n_rows})') for d in det), (cls, det)
            pub = _cell(root)
            assert any(r[2].startswith(NIGHTS[0]) for r in _rows(pub, 'master_catalog.csv')), 'the append drops no row'
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_the_appended_night_excluded_during_its_search_refuses_and_rolls_back():
    root = _tmp()
    try:
        _setup(root)
        pub = _cell(root)
        before, now = _state(pub), [NIGHTS[0]]
        with _excluded(now):
            rec = _append(root, NIGHTS[3], attempt_hook=lambda att: now.append(NIGHTS[3]))
        _refused_and_rolled_back(rec, before, pub, 'standin')
        assert NIGHTS[3] in rec['reason'] and NIGHTS[0] not in rec['reason'], rec['reason']
        with _excluded([NIGHTS[0]]):                          # the cell is as before: the next append passes
            assert _append(root, NIGHTS[4])['status'] == 'done'
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_an_earlier_night_excluded_since_refuses_under_the_other_decision():
    root = _tmp()
    try:
        _setup(root)
        pub = _cell(root)
        before = _state(pub)
        with _excluded([NIGHTS[0]], policy='refuse-the-attempt'):
            rec = _append(root, NIGHTS[3])
        _refused_and_rolled_back(rec, before, pub, 'standin')
        assert NIGHTS[0] in rec['reason'], rec['reason']
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_the_tests_are_told_the_appended_night_and_the_digest_is_not():
    root = _tmp()
    try:
        _setup(root)
        pub = _cell(root)
        got = [TS.products(pub, _plan(root, n)) for n in (NIGHTS[3], NIGHTS[4], None)]
        for prods, n in zip(got, (NIGHTS[3], NIGHTS[4], None)):
            told = {cls: ctx.get('appended') for _p, cls, ctx in prods}
            assert {c for c, v in told.items() if v} == ({'detections', 'image_ledger'} if n else set()), told
            assert not n or told['detections'] == told['image_ledger'] == n, told
        assert len({TS.products_digest(p, pub) for p in got}) == 1
        other = [(p, cls, dict(ctx, cell='01h_18MHz')) for p, cls, ctx in got[0]]
        assert TS.products_digest(other, pub) != TS.products_digest(got[0], pub)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_first_publish_keeps_the_full_verify():
    """A first publish (no night) verifies the attempt before it and tests every published product (unchanged)."""
    root = _tmp()
    try:
        rec = _append(root, None, first=True)
        assert rec['status'] == 'done', rec.get('reason')
        assert not _scope(rec) and 'verified_cell' not in rec['meta'], rec['meta']
        frames = [p for c, p, _o in READS if c == 'search_frame']
        assert len(frames) == 8 and len({os.path.basename(p) for p in frames}) == 4, frames   # attempt, then published
        names = [t['name'] for t in rec['tests']]
        assert 'search_frame.standin' in names and 'verify:search_frame.standin' in names, names
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---- errors inside the verify: refused or rolled back, never left published -------------------------------------------------
def _bad_catalogue(payload):
    """An append whose night's catalogue (published by it) cannot be read as UTF-8 CSV: no scoped proof, every product
    tested, the stamp test (run as validate.run runs it) refuses, the publish is rolled back."""
    root = _tmp()
    try:
        _setup(root)
        pub = _cell(root)
        before = _state(pub)

        def corrupt(attempt):
            with open(os.path.join(_rr(attempt), 'master_catalog.csv'), 'ab') as f:
                f.write(payload)
        rec = _append(root, NIGHTS[3], attempt_hook=corrupt)
        sc = _scope(rec)
        if payload.find(b'\x00') < 0 or sys.version_info < (3, 11):     # csv reads a NUL byte from Python 3.11 on
            assert sc['mode'] == 'full' and 'cannot be read as CSV' in sc['why'] and sc['verified_by'], sc
        _refused_and_rolled_back(rec, before, pub, 'candidate_stamps.standin')
        return rec
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_catalogue_with_a_nul_byte_refuses_and_rolls_back():
    _bad_catalogue(b'I1_x,00h\x00,d,18MHz,I,1,2\n')


def test_catalogue_with_an_invalid_utf8_byte_refuses_and_rolls_back():
    _bad_catalogue(b'\xff\xfe,00h\n')


def test_catalogue_unreadable_before_the_publish_tests_every_product():
    """The published catalogue cannot be read before the publish while the file system's record of it is unchanged (its
    state pinned): no proof of which rows changed, so every product is tested (the publish rewrites the catalogue, the
    cell passes)."""
    root = _tmp()
    saved = TS._entry_state
    try:
        _setup(root)
        pub = _cell(root)
        cat = os.path.join(_rr(pub), 'master_catalog.csv')
        pinned = saved(cat)

        def corrupt(attempt):                           # after the seed: the published catalogue's bytes go bad
            with open(cat, 'ab') as f:
                f.write(b'\xff\xfe,00h\n')
            TS._entry_state = lambda p: pinned if p == cat else saved(p)
        rec = _append(root, NIGHTS[3], attempt_hook=corrupt)
        sc = _scope(rec)
        assert rec['status'] == 'done' and sc['mode'] == 'full' and 'before the publish' in sc['why'], (rec['status'], sc)
    finally:
        TS._entry_state = saved
        shutil.rmtree(root, ignore_errors=True)


def test_an_error_in_the_verify_rolls_the_publish_back_and_propagates():
    """An error inside the verify - an exception, or a KeyboardInterrupt (a kill), which 'except Exception' would miss -
    rolls the publish back and propagates: the cell is byte for byte and entry for entry as before."""
    saved = TS._unchanged_since_verified
    for kind in (RuntimeError, KeyboardInterrupt):
        root = _tmp()
        try:
            _setup(root)
            pub = _cell(root)
            before = _state(pub)

            def boom(*a, **k):
                raise kind('boom inside the verify')
            TS._unchanged_since_verified = boom
            try:
                _append(root, NIGHTS[3])
                raise AssertionError(f'the {kind.__name__} inside the verify did not propagate')
            except BaseException as e:          # noqa: B902 - KeyboardInterrupt is the point
                assert type(e) is kind and 'boom' in str(e), (kind, repr(e))
            rec = record.load_record(os.path.join(root, 'out'), 'search', TS._unit_name(ARM, CELL, S, NIGHTS[3]))
            assert rec and rec['status'] == 'error' and 'verified_cell' not in rec['meta'], (kind, rec and rec['status'])
            assert any('publish rolled back' in n for n in rec['notes']), (kind, rec['notes'])
            after = _state(pub)
            assert after == before, (kind, sorted(k for k in set(after) | set(before) if after.get(k) != before.get(k))[:5])
        finally:
            TS._unchanged_since_verified = saved
            shutil.rmtree(root, ignore_errors=True)


def _failing_rollback(exc=OSError):
    """(restore, flag): copy_tree raises ``exc`` from the moment verify_append starts - the rollback's restore of the
    replaced files fails (OSError) or is killed (KeyboardInterrupt: a second Ctrl-C)."""
    real_ct, real_va = TS.copy_tree, TS.verify_append
    flag = [False]

    def ct(src, dst):
        if flag[0]:
            raise exc('stand-in: the restore cannot be written')
        return real_ct(src, dst)

    def va(*a, **k):
        flag[0] = True
        return real_va(*a, **k)
    TS.copy_tree, TS.verify_append = ct, va

    def restore():
        TS.copy_tree, TS.verify_append = real_ct, real_va
    return restore, flag


def test_a_rollback_that_fails_after_a_failed_verify_refuses_and_says_where_the_files_are():
    root = _tmp()
    restore = None
    try:
        _setup(root)
        restore, _flag = _failing_rollback()
        rec = _append(root, NIGHTS[3], bad_stamp=True)
        restore()
        backup = (rec['meta'].get('published') or {}).get('backup')
        assert rec['status'] == 'refused' and backup, (rec['status'], rec['meta'].get('published'))
        why = rec.get('reason') or ''
        assert 'rollback of the publish FAILED' in why and backup in why and 'candidate_stamps' in why, why
        assert 'verified_cell' not in rec['meta'], rec['meta']
    finally:
        if restore:
            restore()
        shutil.rmtree(root, ignore_errors=True)


def test_a_rollback_that_fails_after_an_error_in_the_verify_keeps_the_error():
    root = _tmp()
    restore, saved = None, TS._unchanged_since_verified
    try:
        _setup(root)
        restore, _flag = _failing_rollback()

        def boom(*a, **k):
            raise RuntimeError('boom inside the verify')
        TS._unchanged_since_verified = boom
        try:
            _append(root, NIGHTS[3])
            raise AssertionError('the error inside the verify did not propagate')
        except RuntimeError as e:
            assert 'boom' in str(e), e                  # the verify's own error, not the rollback's
        rec = record.load_record(os.path.join(root, 'out'), 'search', TS._unit_name(ARM, CELL, S, NIGHTS[3]))
        backup = (rec['meta'].get('published') or {}).get('backup')
        assert rec['status'] == 'error' and backup, (rec['status'], rec['meta'].get('published'))
        assert any('rollback of the publish FAILED' in n and backup in n for n in rec['notes']), rec['notes']
    finally:
        if restore:
            restore()
        TS._unchanged_since_verified = saved
        shutil.rmtree(root, ignore_errors=True)


def test_a_rollback_killed_after_a_failed_verify_is_noted_and_raised():
    """A KeyboardInterrupt (a second Ctrl-C) during the rollback of a failed verify: the record says the rollback
    FAILED, where the replaced files are, and the KeyboardInterrupt propagates (status error)."""
    root = _tmp()
    restore = None
    try:
        _setup(root)
        restore, _flag = _failing_rollback(KeyboardInterrupt)
        try:
            _append(root, NIGHTS[3], bad_stamp=True)
            raise AssertionError('the KeyboardInterrupt in the rollback did not propagate')
        except KeyboardInterrupt:
            pass
        restore()
        rec = record.load_record(os.path.join(root, 'out'), 'search', TS._unit_name(ARM, CELL, S, NIGHTS[3]))
        backup = (rec['meta'].get('published') or {}).get('backup')
        assert rec['status'] == 'error' and backup and 'verified_cell' not in rec['meta'], (rec['status'], rec['meta'])
        assert any('rollback of the publish FAILED (KeyboardInterrupt' in n and backup in n and 'partial publish' in n
                   for n in rec['notes']), rec['notes']
    finally:
        if restore:
            restore()
        shutil.rmtree(root, ignore_errors=True)


def _broken_copy(pub, kind, when):
    """(restore, counts): copy_tree into the published cell raises ``kind`` once, at the copy ``when`` names: 'third'
    (the reviewer's probe: before the third copy), 'both' (before the first copy after a replaced and a new file were
    placed), 'placed' (right after the first new file was placed, before copy_tree returns: a kill after the rename) or
    'replaced' (likewise after the first replaced file). Later calls (the rollback's restores) run as usual."""
    real = TS.copy_tree
    n = dict(calls=0, replaced=0, created=0, raised=0)

    def ct(src, dst):
        if not dst.startswith(pub + os.sep) or n['raised']:
            return real(src, dst)
        n['calls'] += 1
        existed = os.path.exists(dst)
        if (when == 'third' and n['calls'] == 3) or (when == 'both' and n['replaced'] and n['created']):
            n['raised'] += 1
            raise kind(f'stand-in: copy {n["calls"]} of the publish broken')
        out = real(src, dst)
        n['replaced' if existed else 'created'] += 1
        if (when == 'placed' and not existed) or (when == 'replaced' and existed):
            n['raised'] += 1
            raise kind(f'stand-in: killed after copy {n["calls"]} of the publish was placed')
        return out
    TS.copy_tree = ct

    def restore():
        TS.copy_tree = real
    return restore, n


def test_an_error_in_the_publish_copies_rolls_it_back_and_propagates():
    """An OSError or a KeyboardInterrupt in the middle of the publish's copies (not a PlacementRefusal): the files
    placed so far - the one being placed too - are restored or removed, the record says so, and the error propagates
    (status error); the cell is byte for byte and entry for entry as before."""
    for kind in (OSError, KeyboardInterrupt):
        for when in ('third', 'both', 'placed', 'replaced'):
            root = _tmp()
            restore = None
            try:
                _setup(root)
                pub = _cell(root)
                before = _state(pub)
                restore, n = _broken_copy(pub, kind, when)
                try:
                    _append(root, NIGHTS[3])
                    raise AssertionError(f'the {kind.__name__} in the publish did not propagate ({when})')
                except BaseException as e:      # noqa: B902 - KeyboardInterrupt is the point
                    assert type(e) is kind and 'stand-in' in str(e), (kind, when, repr(e))
                restore()
                assert n['raised'] == 1 and (when != 'both' or n['replaced'] and n['created']), (kind, when, n)
                rec = record.load_record(os.path.join(root, 'out'), 'search', TS._unit_name(ARM, CELL, S, NIGHTS[3]))
                assert rec and rec['status'] == 'error' and 'verified_cell' not in rec['meta'], (kind, when, rec)
                assert any(f'publish raised ({kind.__name__}' in x and 'rolled back' in x for x in rec['notes']), \
                    (kind, when, rec['notes'])
                after = _state(pub)
                assert after == before, (kind, when,
                                         sorted(k for k in set(after) | set(before) if after.get(k) != before.get(k))[:5])
            finally:
                if restore:
                    restore()
                shutil.rmtree(root, ignore_errors=True)


def test_a_rollback_that_fails_in_the_publish_copies_is_noted():
    """An OSError in the publish's copies, then a rollback that fails: the record says the rollback FAILED and where the
    replaced files are. A rollback that raises an OSError keeps the copy's own error; a KeyboardInterrupt in the
    rollback (a second Ctrl-C) is noted and propagates."""
    for rb_kind in (OSError, KeyboardInterrupt):
        root = _tmp()
        real = TS.copy_tree
        try:
            _setup(root)
            pub = _cell(root)
            n = dict(replaced=0, created=0, raised=0)

            def ct(src, dst):
                if n['raised']:                 # the rollback's restore of a replaced file
                    raise rb_kind('stand-in: the rollback broken')
                if dst.startswith(pub + os.sep) and n['replaced'] and n['created']:
                    n['raised'] += 1
                    raise OSError('stand-in: a copy of the publish broken')
                existed = os.path.exists(dst)
                out = real(src, dst)
                n['replaced' if existed else 'created'] += 1
                return out
            TS.copy_tree = ct
            try:
                _append(root, NIGHTS[3])
                raise AssertionError('the error did not propagate')
            except BaseException as e:          # noqa: B902 - KeyboardInterrupt is the point
                want = 'a copy of the publish broken' if rb_kind is OSError else 'the rollback broken'
                assert type(e) is rb_kind and want in str(e), (rb_kind, repr(e))
            TS.copy_tree = real
            rec = record.load_record(os.path.join(root, 'out'), 'search', TS._unit_name(ARM, CELL, S, NIGHTS[3]))
            assert rec['status'] == 'error' and 'verified_cell' not in rec['meta'], rec['status']
            assert any(f'FAILED ({rb_kind.__name__}' in x and pub in x and 'the replaced files are in ' in x and
                       '_superseded' in x for x in rec['notes']), rec['notes']
            assert not any('rolled back (' in x for x in rec['notes']), rec['notes']
        finally:
            TS.copy_tree = real
            shutil.rmtree(root, ignore_errors=True)


def test_a_dangling_link_at_a_destination_is_not_taken_for_a_new_file():
    """A dangling symbolic link where the publish writes (the night's log): the publish does not take it for a new
    file (os.path.lexists), so it is not replaced and then removed by a rollback; its backup copy fails, the publish
    rolls back what it placed, the error is noted and propagates, and the cell, the link with its target among it, is
    as before."""
    root = _tmp()
    try:
        _setup(root)
        pub = _cell(root)
        link = os.path.join(pub, f'{CELL}_{NIGHTS[3]}.log')
        os.symlink(os.path.join(root, 'nowhere', 'gone.log'), link)
        before = _state(pub)
        assert before[os.path.basename(link)].startswith(b'<link>'), sorted(before)[:3]
        try:
            _append(root, NIGHTS[3])
            raise AssertionError('a publish onto a dangling link did not stop')
        except OSError as e:
            assert link in str(e) or 'gone.log' in str(e), repr(e)
        rec = record.load_record(os.path.join(root, 'out'), 'search', TS._unit_name(ARM, CELL, S, NIGHTS[3]))
        assert rec['status'] == 'error' and 'verified_cell' not in rec['meta'], rec['status']
        assert any('publish raised (' in x and 'rolled back' in x for x in rec['notes']), rec['notes']
        assert os.path.islink(link) and os.readlink(link) == os.path.join(root, 'nowhere', 'gone.log')
        after = _state(pub)
        assert after == before, sorted(k for k in set(after) | set(before) if after.get(k) != before.get(k))[:5]
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_a_refused_publish_leaves_the_listing_as_before():
    """The rollback removes the directories the publish made (the night's stamp directories), deepest first, each only
    when empty: the cell's listing, files and directories, is the one before the append."""
    root = _tmp()
    try:
        _setup(root)
        pub = _cell(root)

        def listing():
            return sorted(os.path.relpath(os.path.join(d, x), pub) for d, ds, fs in os.walk(pub) for x in ds + fs)
        before = listing()
        nested = os.path.join('extra', 'deeper', 'note.txt')      # two directory levels the publish makes

        def extra(attempt):
            _put(os.path.join(_rr(attempt), nested), 'extra\n')
        rec = _append(root, NIGHTS[3], bad_stamp=True, attempt_hook=extra)
        assert rec['status'] == 'refused', rec.get('reason')
        after = listing()
        assert after == before, sorted(set(after) ^ set(before))[:5]
        assert not os.path.exists(os.path.dirname(_stamp(pub, _cid(NIGHTS[3], 0))))
        assert not os.path.exists(os.path.join(_rr(pub), 'extra'))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_a_directory_the_publish_made_is_kept_when_not_empty():
    """A file added during the publish into a directory the publish made refuses; the rollback removes the publish's own
    files and leaves that directory, which is not empty, with the stray file in it."""
    root = _tmp()
    try:
        _setup(root)
        pub = _cell(root)
        stray = os.path.join(os.path.dirname(_stamp(pub, _cid(NIGHTS[3], 0))), 'stray.txt')
        rec = _append(root, NIGHTS[3], publish_hook=lambda p: _put(stray, 'stray\n'))
        assert rec['status'] == 'refused' and 'stray.txt: added' in rec['reason'], rec.get('reason')
        assert sorted(os.listdir(os.path.dirname(stray))) == ['stray.txt'], os.listdir(os.path.dirname(stray))
        assert not os.path.exists(os.path.dirname(_stamp(pub, _cid(NIGHTS[3], 1))))
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---- the code that verified the cell ------------------------------------------------------------------------------------------
def test_code_changed_since_the_verifying_record_tests_every_product():
    root = _tmp()
    try:
        _setup(root)
        p = record.record_path(os.path.join(root, 'out'), 'search', TS._unit_name(ARM, CELL, S, NIGHTS[2]))
        rec = json.load(open(p))
        code = rec['meta']['verified_cell']['code']
        assert 'exopipe.phase3.lib.search.tests' in code, sorted(code)[:5]
        code['exopipe.phase3.lib.search.tests'] = '0' * 12               # the test module that ran was another
        json.dump(rec, open(p, 'w'))
        rec = _append(root, NIGHTS[3])
        assert rec['status'] == 'done' and _scope(rec)['mode'] == 'full', _scope(rec)
        assert 'code changed: exopipe.phase3.lib.search.tests' in _scope(rec)['why'], _scope(rec)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_a_verified_state_without_a_code_map_tests_every_product():
    root = _tmp()
    try:
        _setup(root)
        p = record.record_path(os.path.join(root, 'out'), 'search', TS._unit_name(ARM, CELL, S, NIGHTS[2]))
        rec = json.load(open(p))
        del rec['meta']['verified_cell']['code']
        json.dump(rec, open(p, 'w'))
        rec = _append(root, NIGHTS[3])
        assert rec['status'] == 'done' and _scope(rec)['mode'] == 'full', _scope(rec)
        assert 'names no code map' in _scope(rec)['why'], _scope(rec)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_code_changed_in_an_older_link_tests_every_product():
    """A module the full verify ran but the scoped append after it did not load (unloaded between them) stays in the
    verified state's code map, which carries every link back to the last full verify: when that module changes on disk,
    the next append tests every product."""
    import importlib
    root = _tmp()
    mod = 'exopipe_verify_probe_mod'
    d = os.path.join(root, 'probe_code')
    src = os.path.join(d, mod + '.py')
    _put(src, 'X = 1\n')
    sys.path.insert(0, d)
    try:
        importlib.invalidate_caches()
        importlib.import_module(mod)
        _setup(root)                                    # night 3: the full verify ran with the probe module loaded
        p = record.record_path(os.path.join(root, 'out'), 'search', TS._unit_name(ARM, CELL, S, NIGHTS[2]))
        assert mod in json.load(open(p))['meta']['verified_cell']['code']
        del sys.modules[mod]                            # the next append does not load it
        rec = _append(root, NIGHTS[3])
        assert rec['status'] == 'done' and _scope(rec)['mode'] == 'append', (rec.get('reason'), _scope(rec))
        assert mod not in rec['code'] and mod in rec['meta']['verified_cell']['code'], sorted(rec['code'])[:3]
        _put(src, 'X = 2\n')                            # changed on disk, listed only in the older link
        time.sleep(0.05)
        rec = _append(root, NIGHTS[4])
        sc = _scope(rec)
        assert rec['status'] == 'done' and sc['mode'] == 'full' and f'code changed: {mod}' in sc['why'], sc
    finally:
        sys.modules.pop(mod, None)
        if d in sys.path:
            sys.path.remove(d)
        shutil.rmtree(root, ignore_errors=True)


def test_code_of_the_link_edited_before_its_first_import_records_no_verified_state():
    """A module in the link's code map that this run had not loaded when verified_link checked the map, edited on disk
    before its first import during the verify: its hash in this run differs from the map's, so the append records no
    verified state (it would otherwise overwrite the chain's hash) and the next append tests every product."""
    import importlib
    root = _tmp()
    mod = 'exopipe_verify_probe_race'
    d = os.path.join(root, 'probe_code')
    src = os.path.join(d, mod + '.py')
    _put(src, 'X = 1\n')
    sys.path.insert(0, d)
    real_va = TS.verify_append
    try:
        importlib.invalidate_caches()
        importlib.import_module(mod)
        _setup(root)                                    # night 3: the full verify ran with the probe module loaded
        del sys.modules[mod]                            # this run has not loaded it when verified_link checks the map,
        record._CODE_RAN.pop(os.path.abspath(src), None)    # nor ever executed it (each append is a new process)
        record._CODE_SEEN.pop(mod, None)

        def va(*a, **k):                                # after the check, before the verify's first import of it
            _put(src, 'X = 2  # edited between the check and the import\n')
            importlib.invalidate_caches()
            importlib.import_module(mod)
            return real_va(*a, **k)
        TS.verify_append = va
        rec = _append(root, NIGHTS[3])
        TS.verify_append = real_va
        assert rec['status'] == 'done' and _scope(rec)['mode'] == 'append', (rec.get('reason'), _scope(rec))
        assert 'verified_cell' not in rec['meta'], sorted(rec['meta'])
        assert any('not the code its link verified with' in x and mod in x for x in rec['notes']), rec['notes']
        time.sleep(0.05)
        rec = _append(root, NIGHTS[4])
        assert rec['status'] == 'done' and _scope(rec)['mode'] == 'full', _scope(rec)
    finally:
        TS.verify_append = real_va
        sys.modules.pop(mod, None)
        if d in sys.path:
            sys.path.remove(d)
        shutil.rmtree(root, ignore_errors=True)


def _edited_on_disk(flag):
    """record.code_fingerprint as if a module this process loaded were edited on disk while flag[0] is set."""
    real = record.code_fingerprint

    def fp(changed=None, files=None):
        out = real(changed, files)
        if flag[0] and changed is not None:
            changed['exopipe.phase3.lib.search.tests'] = 'edited'
        return out
    return real, fp


def test_code_edited_on_disk_before_the_window_tests_every_product():
    root = _tmp()
    flag = [True]
    real, fp = _edited_on_disk(flag)
    try:
        _setup(root)
        record.code_fingerprint = fp
        rec = _append(root, NIGHTS[3], publish_hook=lambda pub: flag.__setitem__(0, False))
        sc = _scope(rec)
        assert rec['status'] == 'done' and sc['mode'] == 'full' and 'edited on disk' in sc['why'], sc
    finally:
        record.code_fingerprint = real
        shutil.rmtree(root, ignore_errors=True)


def test_code_edited_on_disk_during_the_run_records_no_verified_state():
    root = _tmp()
    flag = [False]
    real, fp = _edited_on_disk(flag)
    try:
        _setup(root)
        record.code_fingerprint = fp
        rec = _append(root, NIGHTS[3], publish_hook=lambda pub: flag.__setitem__(0, True))
        assert rec['status'] == 'done' and _scope(rec)['mode'] == 'append', (rec.get('reason'), _scope(rec))
        assert 'verified_cell' not in rec['meta'], rec['meta']
        assert any('no verified state recorded' in n for n in rec['notes']), rec['notes']
        record.code_fingerprint = real
        time.sleep(0.05)
        rec = _append(root, NIGHTS[4])
        assert rec['status'] == 'done' and _scope(rec)['mode'] == 'full', _scope(rec)
    finally:
        record.code_fingerprint = real
        shutil.rmtree(root, ignore_errors=True)


# ---- the rotating re-read: a check below the file system ----------------------------------------------------------------------
def test_older_files_are_reread_in_turn():
    root = _tmp()
    try:
        REREAD[0] = 2
        _setup(root)                                    # the append of night 3 tests every product: next share 0
        older_frames = {os.path.basename(_frame('', n, pb)) for n in NIGHTS[:3] for pb in (False, True)}
        older_stamps = {_cid(n, k) for n in NIGHTS[:3] for k in range(STAMPS_PER_NIGHT)}
        seen_f, seen_s, shares = set(), set(), []
        for n in NIGHTS[3:5]:
            rec = _append(root, n)
            sc = _scope(rec)
            assert rec['status'] == 'done' and sc['mode'] == 'append', (rec.get('reason'), sc)
            shares.append((sc['reread']['share'], sc['reread']['every']))
            assert sc['frames_unchanged'] + sc['reread']['frames'] >= 6, sc
            assert sc['reread']['frames'] + sc['reread']['stamps'] > 0, sc         # each append re-reads a share,
            assert sc['frames_unchanged'] > 0, sc                                    # not every older file
            fr_read, st_read = set(_read('search_frame')), set(_read('stamp'))
            for o in NIGHTS[:3]:                        # a frame, its pbcorr partner and its stamps: re-read together
                plain, pbc = os.path.basename(_frame('', o)), os.path.basename(_frame('', o, True))
                stamps = {_cid(o, k) for k in range(STAMPS_PER_NIGHT)}
                assert (plain in fr_read) == (pbc in fr_read) == (stamps <= st_read), (n, o, sorted(fr_read))
                assert stamps <= st_read or not stamps & st_read, (n, o, sorted(stamps & st_read))
            seen_f |= fr_read
            seen_s |= st_read
            time.sleep(0.05)
        assert shares == [(0, 2), (1, 2)], shares
        assert older_frames <= seen_f and older_stamps <= seen_s, (older_frames - seen_f, older_stamps - seen_s)
    finally:
        REREAD[0] = 1 << 40
        shutil.rmtree(root, ignore_errors=True)


def test_reread_shares_follow_the_night_and_window():
    """The re-read share of a frame is (its night's day number + its 10-minute window, the T00-T05 of its name) mod
    VERIFY_REREAD_EVERY: the window frames of consecutive nights fill the shares evenly (a hash spread them unevenly);
    a frame's pbcorr partner and the stamps compared with it (keyed by the frame tests.frame_path names for their row)
    have its share; a frame name without a date falls back to a hash, fixed per name; every share lies in
    0 .. every-1, so each frame is re-read within ``every`` appends of the rotating share."""
    import datetime
    for every in (8, 5, 3):
        counts = [0] * every
        for i in range(2 * every):                      # 2 x every consecutive nights of six window frames each
            night = (datetime.date(2025, 1, 1) + datetime.timedelta(days=i)).isoformat()
            ks = set()
            for h in range(6):
                frame = os.path.relpath(ST.frame_path('/c', 'L', '06h', 'Red', f'{night}T{h:02d}', 'I'), '/c')
                k = TS._reread_share(TS._plain_frame(frame), every)
                assert 0 <= k < every, (frame, k)
                counts[k] += 1
                ks.add(k)
                pbc = frame.replace('_redo_resid_', '_redo_resid_pbcorr_')
                assert pbc != frame and TS._reread_share(TS._plain_frame(pbc), every) == k, pbc
            assert len(ks) == min(6, every), (every, night, ks)    # a night's window frames: consecutive shares
        assert counts == [12] * every, (every, counts)  # 2 x every nights x 6 windows / every shares
    d0 = os.path.relpath(ST.frame_path('/c', 'L', '06h', 'Red', '2025-01-01', 'I'), '/c')
    d1 = os.path.relpath(ST.frame_path('/c', 'L', '06h', 'Red', '2025-01-02', 'I'), '/c')
    assert (TS._reread_share(d1, 8) - TS._reread_share(d0, 8)) % 8 == 1     # a name without a window: window 0
    odd = [f'Run_x/iresid/06h_Red/frame{i}_I_redo_resid_Red.fits' for i in range(200)]
    odd += ['Run_x/iresid/06h_Red/2025-02-30_I_redo_resid_Red.fits']                # not a calendar date
    ks = [TS._reread_share(x, 8) for x in odd]
    assert ks == [TS._reread_share(x, 8) for x in odd] and set(ks) == set(range(8)), sorted(set(ks))


def test_corruption_below_the_file_system_is_refused_within_the_reread_appends():
    """An older stamp's bytes change while the file system's record of it (inode, size, times) does not - a lost or
    silently corrupted storage object: no manifest sees it; the rotating re-read refuses it within VERIFY_REREAD_EVERY
    appends."""
    root = _tmp()
    saved = TS._entry_state
    try:
        REREAD[0] = 2
        _setup(root)
        pub = _cell(root)
        target = _stamp(pub, _cid(NIGHTS[0], 1))
        pinned = saved(target)
        with open(target, 'r+b') as f:
            f.write(_blob('BAD'))
        TS._entry_state = lambda p: pinned if p == target else saved(p)
        outcomes = []
        for n in NIGHTS[3:5]:
            rec = _append(root, n)
            outcomes.append((rec['status'], _scope(rec).get('mode'), rec.get('reason', '')))
            if rec['status'] != 'done':
                break
            time.sleep(0.05)
        assert outcomes[-1][0] == 'refused' and _cid(NIGHTS[0], 1) in outcomes[-1][2], outcomes
        assert outcomes[0][1] == 'append', outcomes     # the first append was scoped: its manifest saw no change
    finally:
        TS._entry_state = saved
        REREAD[0] = 1 << 40
        shutil.rmtree(root, ignore_errors=True)


def test_reread_every_and_verify_scope_must_be_valid():
    from exopipe.phase3.config import CFG
    root = _tmp()
    saved = CFG.search_sublst.VERIFY_SCOPE
    try:
        _setup(root)
        pub = _cell(root)
        before = _state(pub)
        for bad in (0, 2.5, True):
            REREAD[0] = bad
            rec = _append(root, NIGHTS[3])
            assert rec['status'] == 'refused' and 'VERIFY_REREAD_EVERY' in rec['reason'], (bad, rec.get('reason'))
            assert _state(pub) == before                # refused before the publish
        REREAD[0] = 1 << 40
        CFG.set('search_sublst.VERIFY_SCOPE', 'some')
        rec = _append(root, NIGHTS[3])
        assert rec['status'] == 'refused' and 'VERIFY_SCOPE' in rec['reason'], rec.get('reason')
        assert _state(pub) == before
    finally:
        REREAD[0] = 1 << 40
        CFG.set('search_sublst.VERIFY_SCOPE', saved)
        shutil.rmtree(root, ignore_errors=True)


# ---- what makes a state 'unchanged' -------------------------------------------------------------------------------------------
def test_a_changed_catalogue_header_has_every_stamp_read():
    root = _tmp()
    try:
        _setup(root)

        def rename(attempt):                            # the header changes; every row's bytes stay
            _write_csv(attempt, 'master_catalog.csv', [c if c != 'ra' else 'ra_deg' for c in COLS],
                       _rows(attempt, 'master_catalog.csv'))
        rec = _append(root, NIGHTS[3], attempt_hook=rename)
        sc = _scope(rec)
        assert rec['status'] == 'done' and sc['mode'] == 'append', (rec.get('reason'), sc)
        assert sc['stamps_tested'] == sc['rows'] == 12, sc
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_a_change_while_the_tests_run_is_caught_at_the_next_append():
    """The verified manifest is the one taken BEFORE the tests: an older stamp rewritten in place while they run (not
    read by them) leaves the cell in another state, so the next append tests every product and refuses."""
    root = _tmp()
    g = globals()
    real = g['_standin']
    try:
        _setup(root)
        pub = _cell(root)
        fired = []

        def hooked(cls, path, **ctx):
            if not fired:
                fired.append(cls)
                time.sleep(0.05)
                _rewrite_stamp(pub)
            return real(cls, path, **ctx)
        g['_standin'] = hooked
        rec = _append(root, NIGHTS[3])
        g['_standin'] = real
        assert fired and rec['status'] == 'done' and _scope(rec)['mode'] == 'append', (rec.get('reason'), _scope(rec))
        time.sleep(0.05)
        rec = _append(root, NIGHTS[4])
        assert _scope(rec)['mode'] == 'full' and 'not in the state' in _scope(rec)['why'], _scope(rec)
        assert rec['status'] == 'refused' and 'candidate_stamps.standin' in rec['reason'], rec.get('reason')
    finally:
        g['_standin'] = real
        shutil.rmtree(root, ignore_errors=True)


def _coarse_manifest(root):
    """cell_manifest as on a file system whose change times fall in one whole second (Lustre keeps whole seconds)."""
    real = os.lstat

    def coarse(path, *a, **k):
        st = real(path, *a, **k)
        extra = {k: getattr(st, k) for k in ('st_atime', 'st_mtime', 'st_atime_ns', 'st_mtime_ns', 'st_blksize',
                                             'st_blocks', 'st_rdev')}
        return os.stat_result(tuple(st[:9]) + (0,), dict(extra, st_ctime=0.0, st_ctime_ns=0))
    os.lstat = coarse
    try:
        return TS.cell_manifest(root)
    finally:
        os.lstat = real


def test_a_file_replaced_within_its_second_is_a_change_by_its_inode():
    root = _tmp()
    try:
        f = os.path.join(root, 'a.fits')
        _put(f, _blob('A'))
        st = os.stat(f)
        pre = _coarse_manifest(root)
        _put(f + '.new', _blob('B'))                    # replaced by rename: same size, the old mtime put back
        os.utime(f + '.new', ns=(st.st_atime_ns, st.st_mtime_ns))
        os.replace(f + '.new', f)
        post = _coarse_manifest(root)
        assert pre['a.fits'][:3] == post['a.fits'][:3] and pre['a.fits'][4:] == post['a.fits'][4:], (pre, post)
        bad = TS.window_changes(pre, post, set())
        assert len(bad) == 1 and bad[0].startswith('a.fits: changed'), bad
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_only_lock_files_are_kept_by_inode():
    root = _tmp()
    try:
        lk, em = os.path.join(root, 'x.csv.lock'), os.path.join(root, 'empty.csv')
        _put(lk, b'')
        _put(em, b'')
        pre = TS.cell_manifest(root)
        assert pre['x.csv.lock'][0] == 'lock' and pre['empty.csv'][0] == 'f', pre
        t = os.stat(em).st_mtime_ns + 5 * 10 ** 9
        for p in (lk, em):                              # a writer's open() of the lock; the empty file rewritten
            os.utime(p, ns=(t, t))
        bad = TS.window_changes(pre, TS.cell_manifest(root), set())
        assert len(bad) == 1 and bad[0].startswith('empty.csv: changed'), bad
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_only_the_files_the_publish_removes_may_be_gone():
    """A refusal record without a row left is removed by the publish (tier_sublst.emptied_refusals): its absence is explained,
    its presence afterwards is not, and no other file may be missing."""
    root = _tmp()
    try:
        a, b = os.path.join(root, 'a.csv'), os.path.join(root, 'b.csv')
        _put(a, _blob('A'))
        _put(b, _blob('B'))
        pre = TS.cell_manifest(root)
        assert TS.window_changes(pre, pre, set(), {'a.csv'}) == ['a.csv: to be removed by the publish but there after it']
        os.remove(a)
        post = TS.cell_manifest(root)
        assert TS.window_changes(pre, post, set(), {'a.csv'}) == [], TS.window_changes(pre, post, set(), {'a.csv'})
        assert TS.window_changes(pre, post, set()) == ['a.csv: missing']
        os.remove(b)
        assert TS.window_changes(pre, TS.cell_manifest(root), set(), {'a.csv'}) == ['b.csv: missing']
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_an_older_stamp_file_other_than_the_residual_the_append_rewrites_is_read():
    root = _tmp()
    try:
        _setup(root)
        pub = _cell(root)
        before = _state(pub)
        old = _cid(NIGHTS[0], 0)
        rec = _append(root, NIGHTS[3], attempt_hook=lambda a: _put(_stamp(a, old, 'master'), _blob('BAD')))
        assert _scope(rec)['mode'] == 'append', _scope(rec)
        _refused_and_rolled_back(rec, before, pub, 'candidate_stamps.standin')
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_an_entry_unreadable_before_and_after_the_publish_refuses():
    if os.geteuid() == 0:                               # root lists any directory
        return
    root = _tmp()
    d = None
    try:
        _setup(root)
        d = os.path.dirname(_stamp(_cell(root), _cid(NIGHTS[0], 0)))
        os.chmod(d, 0)                                  # unlistable before the append and after it
        rec = _append(root, NIGHTS[3])
        assert rec['status'] == 'refused' and 'verify:older_files_unchanged' in rec['reason'] \
            and "unreadable ['unreadable', 'PermissionError'] -> ['unreadable', 'PermissionError']" in rec['reason'], \
            rec.get('reason')
        assert 'verified_cell' not in rec['meta'], rec['meta']
    finally:
        if d:
            os.chmod(d, 0o755)
        shutil.rmtree(root, ignore_errors=True)


def test_a_catalogue_changed_before_the_window_is_in_the_manifest():
    """append_window reads the catalogue rows BEFORE it takes the manifest: a catalogue changed before the rows are read
    is in the manifest, so the append tests every product (rows read after the manifest could be another catalogue than
    the one the manifest vouches for)."""
    root = _tmp()
    saved = TS._catalog_rows
    try:
        _setup(root)
        calls = []

        def rows_then(pub, label):
            if not calls:                               # the first read: append_window's, before the publish
                calls.append(pub)
                rows = _rows(pub, 'master_catalog.csv')
                rows[0][5] = '99.0'
                time.sleep(0.05)
                _write_csv(pub, 'master_catalog.csv', COLS, rows)
            return saved(pub, label)
        TS._catalog_rows = rows_then
        rec = _append(root, NIGHTS[3])
        sc = _scope(rec)
        assert calls and sc['mode'] == 'full' and 'not in the state' in sc['why'], sc
    finally:
        TS._catalog_rows = saved
        shutil.rmtree(root, ignore_errors=True)


# ---- the stamp test's scope -------------------------------------------------------------------------------------------------
def test_match_frame_only_reads_the_named_rows():
    root = _tmp()
    try:
        _night(root, NIGHTS[0])
        cand = os.path.join(_rr(root), 'candidates')
        for k in range(STAMPS_PER_NIGHT):               # every stamp unreadable as FITS: a row read fails
            _put(_stamp(root, _cid(NIGHTS[0], k)), b'not FITS')
        ok, value, detail = ST.match_frame(cand, only=frozenset())
        assert ok and value == 3 and '3 unchanged since verified, not read' in detail, (ok, value, detail)
        ok, value, detail = ST.match_frame(cand, only=frozenset({_cid(NIGHTS[0], 1)}))
        assert not ok and _cid(NIGHTS[0], 1) in detail and _cid(NIGHTS[0], 0) not in detail, detail
        ok, _v, detail = ST.match_frame(cand)                 # no scope: every row read
        assert not ok and all(_cid(NIGHTS[0], k) in detail for k in range(3)), detail
        os.makedirs(os.path.join(cand, 'I1_extra'))
        ok, _v, detail = ST.match_frame(cand, only=frozenset())   # the directories still match every row
        assert not ok and 'stamp directories' in detail, detail
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_run_unit_takes_the_window_before_the_publish_and_verifies_after():
    import ast
    tree = ast.parse(open(TS.__file__).read())
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run_unit'][0]

    def lines(name):
        return [n.lineno for n in ast.walk(fn) if isinstance(n, ast.Call) and getattr(n.func, 'id', '') == name]
    assert len(lines('append_window')) == 1 and len(lines('verify_append')) == 1 and len(lines('publish')) == 1
    assert lines('seed_changed')[0] < lines('append_window')[0] < lines('publish')[0] < lines('verify_append')[0]
    # the verify_append call sits in a try whose 'except BaseException' rolls the publish back and re-raises
    tries = [n for n in ast.walk(fn) if isinstance(n, ast.Try)
             and any(isinstance(c, ast.Call) and getattr(c.func, 'id', '') == 'verify_append'
                     for b in n.body for c in ast.walk(b))]
    assert len(tries) == 1, tries
    h = tries[0].handlers
    assert len(h) == 1 and getattr(h[0].type, 'id', '') == 'BaseException', ast.dump(tries[0])
    calls = [c for b in h[0].body for c in ast.walk(b) if isinstance(c, ast.Call)
             and getattr(c.func, 'id', '') == '_undo_publish']
    assert len(calls) == 1 and any(getattr(a, 'id', '') == 'rollback' for a in calls[0].args), ast.dump(h[0])
    assert isinstance(h[0].body[-1], ast.Raise) and h[0].body[-1].exc is None, ast.dump(h[0])


def _all_tests():
    return sorted((n, f) for n, f in globals().items() if n.startswith('test_') and callable(f))


def main(argv):
    names = argv or [n for n, _ in _all_tests()]
    unknown = sorted(set(names) - {n for n, _ in _all_tests()})
    if unknown:
        print(f'no such test: {", ".join(unknown)}')
        return 2
    fails = 0
    for n, f in _all_tests():
        if n not in names:
            continue
        try:
            with _excluded([]):                    # the stand-ins ask the exclusion list: never the real one, whose rows change
                f()                                # and which a runner without /lustre does not have
            print(f'PASS  {n}')
        except Exception as e:                     # noqa: BLE001 - report every failure
            fails += 1
            import traceback
            traceback.print_exc()
            print(f'FAIL  {n}: {e}')
    total = len([n for n, _ in _all_tests() if n in names])
    print(f'{total - fails}/{total} passed')
    return 1 if fails else 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
