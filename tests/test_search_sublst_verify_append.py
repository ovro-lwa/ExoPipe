#!/usr/bin/env python3
"""STANDING TEST - the verify of a per-hour 10-minute search append (`exopipe3 search --tier sublst --epochs <LST>_<date>`):
lib/search/tier_sublst.append_window (before the publish) and verify_append (after it).

Before this change the verify of an append ran the content tests of EVERY product of the published cell (cumulative
records, every night's frames and every stamp) after every append, and the publish then ran them all a second time
through add_output: 75% of the step's time (profile 2026-12-21). Now the content tests run once, on what the append wrote
(every cumulative record, the night's frames and stamps, the stamps of changed rows); every other file is proven unchanged
since a content test of the cell passed on it. The gate refuses what it refused before:

  window     a file the publish did not write changed in place (same size, new bytes), deleted, or added during the
             publish, a stray directory added, a directory that cannot be listed, a written file gone after the publish:
             refused, the publish rolled back. A swept stale temporary file of a written file and the directories the
             publish made are its own
  between    an older stamp rewritten in place or an older frame deleted between two appends: the cell is no longer the
             state the last record verified, so every product is tested (as before) and the failed test refuses; a stray
             file added between appends makes the append test every product (it passes, as before)
  tested     a corrupted cumulative CSV, a failing stamp of the night and a failing frame of the night refuse in the
             scoped verify; an older frame the append rewrites has its pbcorr sibling and its stamps read, an older stamp
             the append rewrites is read (each refuses when it no longer matches)
  scope      the scoped verify reads the night's frames and stamps and every cumulative record, not the older frames and
             stamps; a changed catalogue row has its stamp read; the content tests run once (outputs recorded with the
             verify's results, their context without the verify's scope); a changed verify_context, a changed product
             list, a record of another published dir, a record that is not done and VERIFY_SCOPE = 'full' each test every
             product; a newer done record that verified nothing is passed over; an empty lock file opened between appends
             is no change; a refused append records no verified state
  first      a first publish (no --epochs) keeps its verify of the attempt and the tests of the published products
  stamps     candidate_stamps' match_frame with ``only`` reads those rows' stamps alone and still matches the stamp
             directories against every catalogue row

The content tests are stand-ins (a file holding 'BAD' fails; the stamp stand-in keeps match_frame's rules); run_unit, the
publish, the manifests and the records are the real ones. Synthetic files only, each test in its own temporary directory.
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
            if not all(os.path.exists(f) for f in files) or b'BAD' in open(files[0], 'rb').read():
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
        return _result(cls, want == have, f'frames {have} != image rows {want}' if want != have else '')
    return _result(cls, b'BAD' not in open(path, 'rb').read())


# ---- one per-hour append through run_unit (the plan, the engine, the seed check and the leases stand in) ---------------
def _plan(root, night):
    return dict(cell=CELL, stokes=S, band=BAND, arm=ARM, label=LABEL, publish=os.path.join(root, 'out', f'search_{ARM}',
                                                                                          f'{CELL}_{S}'),
                date=night, refuse='', noinput='', gates=[], tree='t', coadd=os.path.join(root, 'coadd'), windows=[],
                excluded_nights=[], included_dates=[night], admitted=[night], inputs=[])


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
    run = record.Run('search', ['test'], os.path.join(root, 'out'), CFG, config_sections=None)
    unit = TS._unit_name(ARM, CELL, S, None if first else night)
    for k, v in names.items():
        setattr(TS, k, v)
    validate.run = _standin
    del READS[:]
    try:
        args = types.SimpleNamespace(sublst_arm=ARM, replay_attempt=None, sublst_keep_attempt=False)
        with contextlib.suppress(record.Refusal):
            TS.run_unit(args, run, CELL, LST, BAND, S, None if first else night, list(stages), os.path.join(root, 'work'))
    finally:
        for k, v in saved.items():
            setattr(TS, k, v)
        validate.run = saved_run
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
    """{relative path: bytes} of every file of the published cell."""
    out = {}
    for d, _ds, fs in os.walk(pub):
        for f in fs:
            p = os.path.join(d, f)
            out[os.path.relpath(p, pub)] = open(p, 'rb').read()
    return out


def _refused_and_rolled_back(rec, before, pub, check):
    assert rec['status'] == 'refused', (rec['status'], rec.get('reason'))
    assert check in rec.get('reason', ''), rec.get('reason')
    assert 'verified_cell' not in rec['meta'], rec['meta']          # a refused append vouches for no state
    after = _state(pub)
    # the rollback restores every replaced file and removes every created one (the night's frames, stamps and log)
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
        TS.verify_context = lambda plan: ('another', {'sources': {}})
        rec = _append(root, NIGHTS[3])
        assert rec['status'] == 'done' and _scope(rec)['mode'] == 'full', _scope(rec)
        assert 'verify_context' in _scope(rec)['why'], _scope(rec)
        assert len(_read('search_frame')) == 8, _read('search_frame')
    finally:
        TS.verify_context = saved
        shutil.rmtree(root, ignore_errors=True)


def test_verify_context_names_the_test_modules_and_values():
    d, parts = TS.verify_context(_plan('/nonexistent', None))
    assert len(d) == 64 and TS.verify_context(_plan('/nonexistent', None))[0] == d
    assert {'exopipe.phase3.lib.frames.tests', 'exopipe.phase3.lib.search.tests'} <= set(parts['sources']), parts['sources']
    assert set(TS.VERIFY_HELPERS) <= set(parts['sources'])
    assert 'match_frame' in parts['tests']['candidate_stamps'] and 'pbcorr_matches_plain' in parts['tests']['search_frame']
    assert set(parts['engine_values']) == {TS.TIER, 'deep'}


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
            f()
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
