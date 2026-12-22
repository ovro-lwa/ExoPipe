#!/usr/bin/env python3
"""Data-free tests of the floor record of the served 10-minute runs (lib/catalog/floor_record.py;
FINDING-20261222-TENMIN-CHAIN-DOES-NOT-RECORD-FLOOR-ELEVATION-FUNCTION, option (a) of the refactor chat 2026-12-22).

  the chain's stage records  tier_sublst.Stage.keep_stage_copy of the floor stages (tier-rules, fitpos) writes stage.json
      beside its copy, in the deep chain's vocabulary, with the copy's sha256, only when it made the copy; no other stage
      writes one; a failed write fails the stage;
  per LST, from a catalog directory  the tier-rules and fitpos records exist, agree, each is the record of its own stage
      copy (its sha256), and the fitpos copy has the placed file's content (byte for byte: a copy of the same size and
      time with other bytes is not it) - else 'unrecorded' with the reason (missing, disagreeing, no elev fields, no
      sha256, another catalog, no records, no master_catalog.csv);
  a copy rewritten by an older tree  the record stays, the copy is another (v2 603a6dcb's keep_stage_copy: copies only;
      also its tier-rules with this fitpos): 'unrecorded', the record is not its copy's;
  the byte helpers  same_bytes and sha256_file read past the first 1 MiB chunk;
  per LST, from a night view  the placed file is the merge of the all-nights catalog and the nights its hour_view.json
      names, and every one of those directories' records derives alike - a night whose records disagree with the
      all-nights directory's, a night without records, an input changed since the view, an incomplete view: 'unrecorded';
  cumulative  per LST the floor record of the version the merge read, 'unrecorded' with the reason for an LST run without
      one, of another LST, of another master_catalog.csv or itself unrecorded; the cumulative's own sha256;
  the reader (read_served)  the served run's own record: absent, the sha256 of the served file, the hour's LST entry, the
      reader's kinds (a deep record is not a 10-minute run's, nor the reverse);
  deep, copied (pages --tier deep --from-run)  the stage-in writes <run>/_records/floor.json from the source run's records
      of the copied master_catalog.csv: its own floor.json (sha256, the same bytes), else the deep chain's conform stage
      record (deep_chain.DeepRun.write_stage_json) of the label whose stage_conform or stage_fitpos copy has its content,
      every such record alike - else 'unrecorded' with the reason; an earlier stage-in's record never stands: the
      stage-in writes an 'unrecorded' record before its copies, so one that fails part-way leaves that record.
Scratch: tempfile under $TMPDIR, removed at the end.
"""
import json
import os
import shutil
import sys
import tempfile
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from exopipe.phase3.lib.catalog import delta_build as DB          # noqa: E402
from exopipe.phase3.lib.catalog import floor_record as FR         # noqa: E402
from exopipe.phase3.lib.catalog import tier_sublst as TSL         # noqa: E402

EXACT = ('frame-mid', 'exact-altaz')
HEAD = 'cand_id,lst,band,stokes,snr\n'


def put(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        f.write(text)


def chain(d, unit, stages=('merge', 'tier-rules', 'conform', 'fitpos'), run_id='test-run'):
    """The 10-minute chain's own writer over the catalog directory ``d``: each stage's copy of d/master_catalog.csv and,
    for the floor stages, its record."""
    ctx = types.SimpleNamespace(U=d, unit=unit, recdir=os.path.join(d, '_records', 'catalog', unit),
                                run=types.SimpleNamespace(run_id=run_id))
    for name in stages:
        TSL.Stage(ctx, name, TSL.DryUnit()).keep_stage_copy()
    return os.path.join(d, '_records', 'catalog', unit)


def stage_json(rec, stage, **kw):
    p = os.path.join(rec, f'stage_{stage}', 'stage.json')
    st = json.load(open(p))
    st.update(kw)
    json.dump(st, open(p, 'w'))
    return p


def catalog_dir(d, rows, unit='04h_B'):
    put(os.path.join(d, 'master_catalog.csv'), HEAD + ''.join(rows))
    return chain(d, unit)


def placed_copy(P, src):
    put(os.path.join(P, 'master_catalog.csv'), open(src, newline='').read())
    return os.path.join(P, 'master_catalog.csv')


def twin(p):
    """``p`` rewritten with its size and modification time kept, other bytes."""
    t = os.stat(p)
    b = bytearray(open(p, 'rb').read())
    b[-2] = ord('X') if b[-2] != ord('X') else ord('Y')
    open(p, 'wb').write(bytes(b))
    os.utime(p, ns=(t.st_atime_ns, t.st_mtime_ns))


def test_the_chain_writes_its_floor_stage_records():
    from exopipe.phase3.lib.search import removal_rules as RR
    d = tempfile.mkdtemp(prefix='test_floor_record_')
    try:
        C = os.path.join(d, 'cat')
        rec = catalog_dir(C, ['c001,04h,Red,V,7.5\n'])
        txt = open(os.path.join(C, 'master_catalog.csv')).read()
        for x in ('tier-rules', 'fitpos'):           # both stages that apply the floor (not read from FLOOR_STAGES)
            st = json.load(open(os.path.join(rec, f'stage_{x}', 'stage.json')))
            assert (st['elev_epoch'], st['elev_function'], st['stage'], st['label'], st['run_id'], st['run_dir']) == \
                (*EXACT, x, '04h_B', 'test-run', C) and st['elev_epoch'] in RR.ELEV_EPOCHS \
                and st['elev_function'] in RR.ELEV_FUNCTIONS, st
            assert st['master_catalog_sha256'] == FR.sha256_file(os.path.join(rec, f'stage_{x}', 'master_catalog.csv')), st
            assert open(os.path.join(rec, f'stage_{x}', 'master_catalog.csv')).read() == txt
        assert not any(os.path.exists(os.path.join(rec, f'stage_{x}', 'stage.json')) for x in ('merge', 'conform')), \
            'a stage that applies no floor wrote a floor record'
        # a record that cannot be written fails the stage: no record stands beside the new copy
        put(os.path.join(C, 'master_catalog.csv'), HEAD + 'c009,04h,Red,V,9.0\n')

        class _Fail:
            @staticmethod
            def atomic_write_json(*a, **k):
                raise OSError('disk full')
        real = TSL._record
        TSL._record = lambda: _Fail
        try:
            TSL.Stage(types.SimpleNamespace(U=C, unit='04h_B', recdir=rec, run=None), 'fitpos', TSL.DryUnit()) \
                .keep_stage_copy()
            raise AssertionError('the stage went on without its record')
        except OSError as e:
            assert 'disk full' in str(e), e
        finally:
            TSL._record = real
        assert not os.path.exists(os.path.join(rec, 'stage_fitpos', 'stage.json'))
        assert 'c009' in open(os.path.join(rec, 'stage_fitpos', 'master_catalog.csv')).read()
        assert TSL.FLOOR_STAGES == ('tier-rules', 'fitpos')
        # a floor stage that made no copy (no master_catalog.csv in the run) writes no record: the earlier one is removed,
        # none is written beside the earlier copy
        chain(C, '04h_B')
        os.unlink(os.path.join(C, 'master_catalog.csv'))
        TSL.Stage(types.SimpleNamespace(U=C, unit='04h_B', recdir=rec, run=None), 'tier-rules', TSL.DryUnit()) \
            .keep_stage_copy()
        assert not os.path.lexists(os.path.join(rec, 'stage_tier-rules', 'stage.json')), \
            'a floor stage that made no copy wrote a floor record'
        assert os.path.isfile(os.path.join(rec, 'stage_tier-rules', 'master_catalog.csv'))
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_placed_from_a_catalog_directory():
    d = tempfile.mkdtemp(prefix='test_floor_record_')
    try:
        C, P = os.path.join(d, 'cat'), os.path.join(d, 'Run_SLST04B')
        rec = catalog_dir(C, ['c001,04h,Red,V,7.5\n', 'c002,04h,Blue,I,8.0\n'])
        mc = placed_copy(P, os.path.join(C, 'master_catalog.csv'))
        r = FR.placed_record(P, '04h', C, 'catalog-directory')
        sjt, sjf = (os.path.join(rec, f'stage_{x}', 'stage.json') for x in ('tier-rules', 'fitpos'))
        cpt, cp = (os.path.join(rec, f'stage_{x}', 'master_catalog.csv') for x in ('tier-rules', 'fitpos'))
        assert (r['elev_epoch'], r['elev_function'], r['reason'], r['lst'], r['kind'], r['source'], r['source_kind']) == \
            (*EXACT, None, '04h', 'per-lst', C, 'catalog-directory'), r
        assert r['master_catalog_sha256'] == FR.sha256_file(mc)
        assert {e['path']: e['sha256'] for e in r['derived_from']} == \
            {p: FR.sha256_file(p) for p in (sjt, sjf, cpt, cp)}, r
        p = FR.write(P, r)
        assert p == os.path.join(P, '_records', 'floor.json') and json.load(open(p)) == r
        assert FR.read_served(P, '04h') == (*EXACT, p)
        assert FR.read_served(P) == (*EXACT, p)            # no LST asked: the per-LST record stands for itself

        def unrec(why):
            r_ = FR.placed_record(P, '04h', C, 'catalog-directory')
            assert (r_['elev_epoch'], r_['elev_function']) == (FR.UNRECORDED,) * 2 and why in r_['reason'], (why, r_)
            FR.write(P, r_)
            e, f, w = FR.read_served(P, '04h')
            assert (e, f) == (None, None) and w == p + ': ' + r_['reason'], w
            return r_
        stage_json(rec, 'tier-rules', elev_function='formula')                 # the inputs disagree
        r2 = unrec('the floor stage records disagree: ' + sjf + " records 'frame-mid', 'exact-altaz'; " + sjt
                   + " records 'frame-mid', 'formula'")
        assert len(r2['derived_from']) == 4
        stage_json(rec, 'fitpos', elev_function='formula')                     # alike, both formula: derived as such
        r3 = FR.placed_record(P, '04h', C, 'catalog-directory')
        assert (r3['elev_epoch'], r3['elev_function'], r3['reason']) == ('frame-mid', 'formula', None), r3
        chain(C, '04h_B')
        os.unlink(sjt)
        unrec(sjt + ', the floor stage record of the label whose stage_fitpos copy is the file, is missing')
        chain(C, '04h_B')
        stage_json(rec, 'fitpos', elev_epoch='')
        unrec(sjf + ' names no elev_epoch / elev_function')
        chain(C, '04h_B')
        stage_json(rec, 'tier-rules', elev_function=FR.UNRECORDED)
        unrec(sjt + ' names no elev_epoch / elev_function')
        chain(C, '04h_B')
        stage_json(rec, 'fitpos', master_catalog_sha256=None)                  # a record tied to no copy
        unrec(sjf + ' names no master_catalog_sha256: it is tied to no stage copy')
        chain(C, '04h_B')
        stage_json(rec, 'tier-rules', master_catalog_sha256='0' * 64)          # the record of another copy
        unrec(sjt + ' is not the record of its stage copy ' + cpt + ': it names sha256 0000000000000000, the copy\'s is '
              + FR.sha256_file(cpt)[:16])
        chain(C, '04h_B')
        os.unlink(cpt)                                                          # the record's copy is gone
        unrec(cpt + ' cannot be read (FileNotFoundError)')
        chain(C, '04h_B')
        put(sjt, '[]')                                                          # JSON that is not an object
        unrec(sjt + ' cannot be read (ValueError)')
        chain(C, '04h_B')
        twin(cp)                                                                 # same size and time, other bytes
        unrec('no stage_fitpos stage copy under ' + os.path.join(C, '_records', 'catalog') + ' has the content of ' + mc)
        chain(C, '04h_B')
        put(mc, open(mc).read() + 'c003,04h,Red,V,9.9\n')                      # the placed file is another catalog
        unrec('no stage_fitpos stage copy under ')
        placed_copy(P, os.path.join(C, 'master_catalog.csv'))
        chain(C, '04h_B', stages=('merge', 'conform'))
        shutil.rmtree(os.path.join(rec, 'stage_fitpos'))
        shutil.rmtree(os.path.join(rec, 'stage_tier-rules'))
        unrec('no stage_fitpos stage copy under ')                             # a chain before the records: no copy
        shutil.rmtree(os.path.join(C, '_records'))
        unrec(C + ' holds no catalog-chain records')
        os.unlink(mc)
        r4 = FR.placed_record(P, '04h', C, 'catalog-directory')
        assert r4['elev_function'] == FR.UNRECORDED and r4['master_catalog_sha256'] is None and \
            r4['reason'] == 'the run holds no master_catalog.csv', r4
        placed_copy(P, os.path.join(C, 'master_catalog.csv'))
        r5 = FR.placed_record(P, '04h', C, 'somewhere')
        assert r5['elev_function'] == FR.UNRECORDED and 'is neither a catalog directory nor a night view' in r5['reason']
        r6 = FR.placed_record(P, '04h', None, 'catalog-directory')
        assert (r6['elev_function'], r6['source'], r6['reason']) == \
            (FR.UNRECORDED, None, 'the catalog it was placed from is not named'), r6
    finally:
        shutil.rmtree(d, ignore_errors=True)


class _StageV2(TSL.Stage):
    """tier_sublst.Stage as of v2 603a6dcb, the tree before the floor record (and every older one: `run submit --code` and
    retries keep their commit): its keep_stage_copy, verbatim - copies only, no record written or removed."""

    def keep_stage_copy(self):
        d = os.path.join(self.ctx.recdir, f'stage_{self.name}')
        for name in self.in_place:
            p = os.path.join(self.ctx.U, name)
            if os.path.exists(p):
                os.makedirs(d, exist_ok=True)
                shutil.copy2(p, os.path.join(d, name))


def test_a_copy_rewritten_by_an_older_tree():
    """The review's case: this writer records a label (exact), then a tree without it re-runs the floor stages over the
    label after the catalog changed (a formula floor removed a row): the copies are new, the records stay. The placed
    file is the new fitpos copy's bytes, yet no record describes it: 'unrecorded', naming the record and its copy."""
    d = tempfile.mkdtemp(prefix='test_floor_record_')
    try:
        C, P = os.path.join(d, 'cat'), os.path.join(d, 'Run_SLST04B')
        rec = catalog_dir(C, ['c001,04h,Red,V,7.5\n', 'c002,04h,Blue,I,8.0\n'])
        sjt, sjf = (os.path.join(rec, f'stage_{x}', 'stage.json') for x in ('tier-rules', 'fitpos'))
        cpt, cp = (os.path.join(rec, f'stage_{x}', 'master_catalog.csv') for x in ('tier-rules', 'fitpos'))
        ctx = types.SimpleNamespace(U=C, unit='04h_B', recdir=rec, run=None)
        put(os.path.join(C, 'master_catalog.csv'), HEAD + 'c001,04h,Red,V,7.5\n')
        for x in ('merge', 'tier-rules', 'conform', 'fitpos'):                   # the older tree's whole chain
            _StageV2(ctx, x, TSL.DryUnit()).keep_stage_copy()
        assert os.path.isfile(sjt) and os.path.isfile(sjf) and 'c002' not in open(cp).read()
        mc = placed_copy(P, os.path.join(C, 'master_catalog.csv'))
        r = FR.placed_record(P, '04h', C, 'catalog-directory')
        assert (r['elev_epoch'], r['elev_function']) == (FR.UNRECORDED,) * 2 and r['master_catalog_sha256'] == \
            FR.sha256_file(mc) and r['reason'] == (
                sjt + ' is not the record of its stage copy ' + cpt + ': it names sha256 '
                + json.load(open(sjt))['master_catalog_sha256'][:16] + ', the copy\'s is ' + FR.sha256_file(cpt)[:16]
                + ' (the copy was rewritten after the record, as by a tree without the floor record, which leaves the '
                'record in place)'), r
        FR.write(P, r)
        assert FR.read_served(P, '04h') == (None, None, os.path.join(P, FR.FLOOR_JSON) + ': ' + r['reason'])
        # the older tree's tier-rules, then this tree's fitpos (its own record, tied to its own copy): the tier-rules
        # record is still not its copy's
        catalog_dir(C, ['c001,04h,Red,V,7.5\n', 'c002,04h,Blue,I,8.0\n'])
        put(os.path.join(C, 'master_catalog.csv'), HEAD + 'c001,04h,Red,V,7.5\n')
        _StageV2(ctx, 'tier-rules', TSL.DryUnit()).keep_stage_copy()
        put(os.path.join(C, 'master_catalog.csv'), HEAD + 'c001,04h,Red,V,7.5\nc003,04h,Red,V,6.0\n')
        TSL.Stage(ctx, 'fitpos', TSL.DryUnit()).keep_stage_copy()
        mc = placed_copy(P, os.path.join(C, 'master_catalog.csv'))
        assert json.load(open(sjf))['master_catalog_sha256'] == FR.sha256_file(cp) == FR.sha256_file(mc)
        r = FR.placed_record(P, '04h', C, 'catalog-directory')
        assert (r['elev_epoch'], r['elev_function']) == (FR.UNRECORDED,) * 2 and \
            r['reason'].startswith(sjt + ' is not the record of its stage copy ' + cpt + ': it names sha256 '), r
        # this tree over the same label again, fitpos rewriting the catalog after tier-rules (each record tied to its own
        # stage's copy): recorded
        put(os.path.join(C, 'master_catalog.csv'), HEAD + 'c001,04h,Red,V,7.5\nc003,04h,Red,V,6.0\nc004,04h,Red,V,6.4\n')
        TSL.Stage(ctx, 'tier-rules', TSL.DryUnit()).keep_stage_copy()
        put(os.path.join(C, 'master_catalog.csv'), HEAD + 'c001,04h,Red,V,7.5\nc003,04h,Red,V,6.0\n')
        TSL.Stage(ctx, 'fitpos', TSL.DryUnit()).keep_stage_copy()
        assert FR.sha256_file(cpt) != FR.sha256_file(cp) == FR.sha256_file(mc)
        r = FR.placed_record(P, '04h', C, 'catalog-directory')
        assert (r['elev_epoch'], r['elev_function'], r['reason']) == (*EXACT, None), r
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_the_byte_helpers_read_past_the_first_mib():
    """same_bytes and sha256_file over files of several 1 MiB chunks that differ only after the first chunk (and only in
    the last, partial one), with the same size and modification time."""
    import hashlib
    d = tempfile.mkdtemp(prefix='test_floor_record_')
    try:
        n = 3 * (1 << 20) + 4099
        base = bytes(range(256)) * (n // 256) + bytes(n % 256)
        paths = {}
        for k, at in (('a', None), ('same', None), ('second', (1 << 20) + 17), ('last', n - 3)):
            b = bytearray(base)
            if at is not None:
                b[at] ^= 0xFF
            paths[k] = os.path.join(d, k)
            with open(paths[k], 'wb') as f:
                f.write(bytes(b))
            os.utime(paths[k], ns=(1795588474 * 10 ** 9,) * 2)
        a = paths['a']
        assert FR.same_bytes(a, paths['same']) is True
        assert FR.sha256_file(a) == FR.sha256_file(paths['same']) == hashlib.sha256(base).hexdigest()
        for k in ('second', 'last'):
            p = paths[k]
            assert os.path.getsize(p) == os.path.getsize(a) and os.stat(p).st_mtime_ns == os.stat(a).st_mtime_ns
            assert FR.same_bytes(a, p) is False, k
            assert FR.sha256_file(p) == hashlib.sha256(open(p, 'rb').read()).hexdigest() != FR.sha256_file(a), k
    finally:
        shutil.rmtree(d, ignore_errors=True)


def view_world(d, night_rows=(('2026-12-10', ['c101,06h,Red,V,6.6\n', 'c100,06h,Blue,I,7.7\n']),)):
    """An all-nights catalog directory A (chain records), the night directories of ``night_rows`` (each with its own chain
    records) and the view root V of their merge (delta_build.merge, hour_view.json complete), as a night pass writes them;
    a page run P with V's master_catalog.csv placed."""
    A = os.path.join(d, 'catalog_06h_B')
    catalog_dir(A, ['c001,06h,Red,V,7.5\n', 'c002,06h,Blue,I,8.0\n'], unit='06h_B')
    nights = []
    for night, rows in night_rows:
        N = os.path.join(d, 'sublst_nights', '06h_B', night)
        catalog_dir(N, rows, unit='06h_B')
        nights.append(N)
    V = os.path.join(nights[-1], 'views', '06h')
    DB.merge(os.path.join(A, 'master_catalog.csv'), [os.path.join(n, 'master_catalog.csv') for n in nights],
             os.path.join(V, 'master_catalog.csv'), 'detection table')
    put(os.path.join(V, DB.ROOT_RECORD), json.dumps(dict(version=1, complete=True, lst='06h', all_nights=A, nights=nights)))
    P = os.path.join(d, 'Run_SLST06B')
    placed_copy(P, os.path.join(V, 'master_catalog.csv'))
    return A, nights, V, P


def test_placed_from_a_night_view():
    d = tempfile.mkdtemp(prefix='test_floor_record_')
    try:
        A, (N,), V, P = view_world(d)
        r = FR.placed_record(P, '06h', V, 'night-view')
        assert (r['elev_epoch'], r['elev_function'], r['reason'], r['source'], r['source_kind']) == \
            (*EXACT, None, V, 'night-view'), r
        want = [os.path.join(V, DB.ROOT_RECORD)] + [os.path.join(x, '_records', 'catalog', '06h_B', s, f)
                                                     for x in (A, N) for s in ('stage_tier-rules', 'stage_fitpos')
                                                     for f in ('master_catalog.csv', 'stage.json')]
        assert [e['path'] for e in r['derived_from']] == want, r['derived_from']
        assert all(e['sha256'] == FR.sha256_file(e['path']) for e in r['derived_from'])
        p = FR.write(P, r)
        assert FR.read_served(P, '06h') == (*EXACT, p)

        def unrec(why, root=V):
            r_ = FR.placed_record(P, '06h', root, 'night-view')
            assert (r_['elev_epoch'], r_['elev_function']) == (FR.UNRECORDED,) * 2 and why in r_['reason'], (why, r_)
            return r_
        # the night's records disagree with the all-nights directory's (each alike within itself)
        recn = os.path.join(N, '_records', 'catalog', '06h_B')
        for s in ('tier-rules', 'fitpos'):
            stage_json(recn, s, elev_function='formula')
        unrec("the floor records of the view's inputs disagree: " + A + " records 'frame-mid', 'exact-altaz'; " + N
              + " records 'frame-mid', 'formula'")
        reca = os.path.join(A, '_records', 'catalog', '06h_B')
        for s in ('tier-rules', 'fitpos'):
            stage_json(reca, s, elev_function='formula')
        r2 = FR.placed_record(P, '06h', V, 'night-view')                       # every input formula: derived as such
        assert (r2['elev_epoch'], r2['elev_function'], r2['reason']) == ('frame-mid', 'formula', None), r2
        chain(A, '06h_B')
        chain(N, '06h_B')
        stage_json(recn, 'tier-rules', elev_function='formula')                 # disagree within the night
        unrec("the view's input " + N + ': the floor stage records disagree: ')
        shutil.rmtree(os.path.join(N, '_records'))                              # a night without records
        unrec("the view's input " + N + ': ' + N + ' holds no catalog-chain records')
        chain(N, '06h_B')
        assert FR.placed_record(P, '06h', V, 'night-view')['reason'] is None
        mcn = os.path.join(N, 'master_catalog.csv')                             # a night rewritten since the view
        put(mcn, open(mcn).read() + 'c102,06h,Red,V,5.5\n')
        unrec(' is not the merge (delta_build.merge) of the master_catalog.csv of ' + A + ' and of the nights ')
        chain(N, '06h_B')                                                       # its chain ran again: still not the view
        unrec(' is not the merge (delta_build.merge) of the master_catalog.csv of ')
        put(mcn, HEAD + 'c101,06h,Red,V,6.6\nc100,06h,Blue,I,7.7\n')
        chain(N, '06h_B')
        assert FR.placed_record(P, '06h', V, 'night-view')['reason'] is None
        twin(os.path.join(P, 'master_catalog.csv'))                             # the placed file, size and time kept
        unrec(' is not the merge (delta_build.merge) ')
        placed_copy(P, os.path.join(V, 'master_catalog.csv'))
        hv = os.path.join(V, DB.ROOT_RECORD)
        h = json.load(open(hv))
        json.dump(dict(h, complete=False), open(hv, 'w'))
        unrec(' is not complete or names no all-nights directory and nights')
        json.dump(dict(h, nights=[]), open(hv, 'w'))
        unrec(' is not complete or names no all-nights directory and nights')
        os.unlink(hv)
        unrec(V + ' holds no hour_view.json (not a view root of a night pass)')
        json.dump(h, open(hv, 'w'))
        os.unlink(mcn)
        unrec('the merge of the view\'s inputs ([')
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_placed_from_a_view_of_two_nights():
    d = tempfile.mkdtemp(prefix='test_floor_record_')
    try:
        A, nights, V, P = view_world(d, (('2026-12-09', ['c200,06h,Red,V,6.1\n']),
                                         ('2026-12-10', ['c101,06h,Red,V,6.6\n', 'c100,06h,Blue,I,7.7\n'])))
        r = FR.placed_record(P, '06h', V, 'night-view')
        assert (r['elev_epoch'], r['elev_function'], r['reason']) == (*EXACT, None), r
        assert len(r['derived_from']) == 1 + 3 * 4
        shutil.rmtree(os.path.join(nights[0], '_records'))
        r = FR.placed_record(P, '06h', V, 'night-view')
        assert r['elev_function'] == FR.UNRECORDED and r['reason'].startswith("the view's input " + nights[0]), r
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_cumulative_with_an_unrecorded_lst():
    d = tempfile.mkdtemp(prefix='test_floor_record_')
    try:
        runs, want = {}, {}

        def lst_run(L, rows, record=True, as_version=True, lst=None):
            U = os.path.join(d, 'runs', f'Run_SLST{L[:2]}B')
            R = os.path.join(U + '.versions', f'v{L[:2]}a', f'Run_SLST{L[:2]}B') if as_version else U
            C = os.path.join(d, 'cats', L)
            catalog_dir(C, rows, unit=f'{L}_B')
            placed_copy(R, os.path.join(C, 'master_catalog.csv'))
            if record:
                FR.write(R, FR.placed_record(R, lst or L, C, 'catalog-directory'))
            runs[L] = (U, R)
            return R
        R04 = lst_run('04h', ['c001,04h,Red,V,7.5\n'])
        lst_run('05h', ['c010,05h,Red,V,7.0\n'], record=False, as_version=False)       # placed before the records
        lst_run('06h', ['c020,06h,Red,V,7.0\n'], lst='16h')                             # the record of another LST
        R07 = lst_run('07h', ['c030,07h,Red,V,7.0\n'])
        put(os.path.join(R07, 'master_catalog.csv'), HEAD + 'c031,07h,Red,V,7.1\n')     # rewritten after its record
        R08 = lst_run('08h', ['c040,08h,Red,V,7.0\n'])
        shutil.rmtree(os.path.join(d, 'cats', '08h', '_records'))
        FR.write(R08, FR.placed_record(R08, '08h', os.path.join(d, 'cats', '08h'), 'catalog-directory'))   # unrecorded
        R09 = lst_run('09h', ['c050,09h,Red,V,7.0\n'])
        put(os.path.join(R09, FR.FLOOR_JSON), '{"lst": "09h", ')                         # unreadable
        B = os.path.join(d, 'runs', 'Run_SLSTB.build')
        put(os.path.join(B, 'master_catalog.csv'), HEAD + 'c001,04h,Red,V,7.5\nc010,05h,Red,V,7.0\n')
        r = FR.cumulative_record(B, runs)
        assert r['kind'] == 'cumulative' and r['master_catalog_sha256'] == FR.sha256_file(os.path.join(B, 'master_catalog.csv'))
        e = r['lsts']['04h']
        fj4 = os.path.join(R04, FR.FLOOR_JSON)
        assert (e['elev_epoch'], e['elev_function'], e['reason'], e['run'], e['version'], e['version_run'], e['floor_json'],
                e['floor_json_sha256']) == (*EXACT, None, runs['04h'][0], 'v04a', R04, fj4, FR.sha256_file(fj4)), e
        for L, why in (('05h', 'the LST run ' + runs['05h'][0] + ' (not a version) holds no floor record ('),
                       ('06h', "is the record of LST '16h', not of 06h"),
                       ('07h', ' is not the record of ' + os.path.join(R07, 'master_catalog.csv') + ': it names sha256 '),
                       ('08h', "the LST run's own record has none: " + os.path.join(d, 'cats', '08h')
                        + ' holds no catalog-chain records'),
                       ('09h', ' cannot be read (JSONDecodeError)')):
            e = r['lsts'][L]
            assert (e['elev_epoch'], e['elev_function']) == (FR.UNRECORDED,) * 2 and why in e['reason'], (L, why, e)
        assert r['lsts']['05h']['version'] is None and r['lsts']['05h']['floor_json_sha256'] is None
        assert r['lsts']['07h']['floor_json_sha256'] == FR.sha256_file(os.path.join(R07, FR.FLOOR_JSON))
        p = FR.write(B, r)
        assert FR.read_served(B, '04h') == (*EXACT, p + ' (its entry for LST 04h)')
        e, f, w = FR.read_served(B, '05h')
        assert (e, f) == (None, None) and w == p + ' (its entry for LST 05h): ' + r['lsts']['05h']['reason'], w
        assert FR.read_served(B, '10h') == (None, None, p + ' has no entry for LST 10h')
        # the reader: the cumulative's own sha256 (a file of the same size and time with other bytes is not it)
        twin(os.path.join(B, 'master_catalog.csv'))
        e, f, w = FR.read_served(B, '04h')
        assert (e, f) == (None, None) and w.startswith(p + ' is not the record of its master_catalog.csv: it names sha256 '
                                                       + r['master_catalog_sha256'][:16]), w
        os.unlink(p)
        assert FR.read_served(B, '04h') == (None, None, FR.ABSENT)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_reader_kinds():
    d = tempfile.mkdtemp(prefix='test_floor_record_')
    try:
        R = os.path.join(d, 'run')
        put(os.path.join(R, 'master_catalog.csv'), HEAD + 'c001,04h,Red,V,7.5\n')
        sha, fj = FR.sha256_file(os.path.join(R, 'master_catalog.csv')), os.path.join(R, FR.FLOOR_JSON)
        assert FR.read_served(R, '04h') == (None, None, FR.ABSENT)
        for rec, want in ((dict(kind='per-lst', lst='04h', master_catalog_sha256=sha, elev_epoch='mid-hour',
                                elev_function='formula'), ('mid-hour', 'formula', fj)),
                          (dict(kind='per-lst', lst='05h', master_catalog_sha256=sha, elev_epoch='frame-mid',
                                elev_function='exact-altaz'), (None, None, fj + " is the record of LST '05h', not of 04h")),
                          (dict(kind='other', master_catalog_sha256=sha), (None, None, fj + " is of no known kind ('other')")),
                          (dict(kind='cumulative', master_catalog_sha256=sha, lsts={'04h': 'x'}),
                           (None, None, fj + ' has no entry for LST 04h'))):
            put(fj, json.dumps(rec))
            assert FR.read_served(R, '04h') == want, (rec, FR.read_served(R, '04h'))
        put(fj, '["per-lst"]')                      # JSON, but no object: unreadable as a record, never a crash
        assert FR.read_served(R, '04h') == (None, None, fj + ' cannot be read (ValueError)'), FR.read_served(R, '04h')
        put(fj, json.dumps(dict(kind='per-lst', lst='04h', master_catalog_sha256=sha, elev_epoch='frame-mid',
                                elev_function='exact-altaz')))
        os.unlink(os.path.join(R, 'master_catalog.csv'))
        e, f, w = FR.read_served(R, '04h')
        assert (e, f) == (None, None) and w.startswith(os.path.join(R, 'master_catalog.csv') + ' cannot be read'), w
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_the_cumulative_build_writes_its_record():
    """serve --tier sublst's build stage (lib/serve/sublst_build.build_stage) writes <B>/_records/floor.json after the merge,
    from the version of each LST run the merge read (pinned, G31): 05h, a version whose own record is exact; 06h, a legacy
    LST run without a record - 'unrecorded' with the reason, the build not refused for it. The merge and the steps after
    it are stand-ins (the record is the subject); the unit's content tests then refuse the stand-in tables, after the
    record is written, for reasons other than the record."""
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core.record import Run
    from exopipe.phase3.lib.catalog import deep_omission, grouping_stage
    from exopipe.phase3.lib.serve import flow, scripts, sublst_build, versions
    d = tempfile.mkdtemp(prefix='test_floor_record_')
    try:
        tr = os.path.join(d, 'transients')
        U5, U6 = (os.path.join(tr, f'Run_SLST{h}B') for h in ('05', '06'))
        C5 = os.path.join(d, 'cat05')
        catalog_dir(C5, ['c001,05h,Red,V,7.5\n'], unit='05h_B')
        v5 = versions.begin(U5, note='test')
        placed_copy(v5.run, os.path.join(C5, 'master_catalog.csv'))
        put(os.path.join(v5.run, 'pertie_detections.csv'), 'cand_id\nc001\n')
        FR.write(v5.run, FR.placed_record(v5.run, '05h', C5, 'catalog-directory'))
        versions.publish(U5, v5)
        put(os.path.join(U6, 'master_catalog.csv'), HEAD + 'c002,06h,Red,V,7.0\n')
        put(os.path.join(U6, 'pertie_detections.csv'), 'cand_id\nc002\n')
        plan = types.SimpleNamespace(run_name='Run_SLSTB', lsts=['05h', '06h'], parity=True,
                                     U=os.path.join(d, 'out', 'sublst', 'Run_SLSTB'),
                                     U_src=os.path.join(d, 'out', 'sublst', 'Run_SLSTB'), out=os.path.join(d, 'out'),
                                     tier='sublst')
        B = sublst_build.build_dir(plan)

        def fake_run(name, args=(), env=None, **kw):
            if name == 'sublst_cumulative':
                put(os.path.join(B, 'master_catalog.csv'), HEAD + 'c001,05h,Red,V,7.5\nc002,06h,Red,V,7.0\n')
                for f in ('deep_omission.csv', 'deep_omission_dropped.csv'):
                    put(os.path.join(B, f), 'cand_id\n')
                put(os.path.join(B, 'deep_omission_summary.txt'), 'nothing dropped (stand-in)\n')
            return types.SimpleNamespace(ok=True, rc=0, tail='', reason='', refused=False)
        stubs = [(flow, 'excl_note', lambda u, tier=None: None), (sublst_build, 'generation_mix', lambda l: []),
                 (sublst_build, 'lst_run', lambda l: os.path.join(tr, f'Run_SLST{l[:2]}B')),
                 (sublst_build, 'omission_table', lambda p, u: os.path.join(d, 'table.csv')),
                 (grouping_stage, 'mode', lambda: types.SimpleNamespace(design_b=False)),
                 (deep_omission, 'tenmin_rule_check', lambda l: None),
                 (deep_omission, 'tenmin_size_gate', lambda lst=None: ('1.7', {}, 'production')),
                 (sublst_build, 'master_identity', lambda plan, B, u: None),
                 (sublst_build, 'stokes_link_stage', lambda B, u: {}),
                 (sublst_build, 'figures', lambda *a, **k: (0, 0, 0, [])), (scripts, 'run', fake_run)]
        saved = [(o, a, getattr(o, a)) for o, a, _v in stubs]
        try:
            for o, a, v in stubs:
                setattr(o, a, v)
            u = sublst_build.build_stage(Run('serve', ['test'], os.path.join(d, 'rec'), CFG, config_sections=None), plan)
        finally:
            for o, a, v in reversed(saved):
                setattr(o, a, v)
        fj = os.path.join(B, FR.FLOOR_JSON)
        assert os.path.isfile(fj), (u.status, u.reason)
        r = json.load(open(fj))
        assert r['kind'] == 'cumulative' and r['master_catalog_sha256'] == FR.sha256_file(os.path.join(B, 'master_catalog.csv'))
        e5, e6 = r['lsts']['05h'], r['lsts']['06h']
        assert (e5['elev_epoch'], e5['elev_function'], e5['reason'], e5['run'], e5['version'], e5['version_run']) == \
            (*EXACT, None, U5, v5.vid, v5.run), e5
        assert e5['floor_json_sha256'] == FR.sha256_file(os.path.join(v5.run, FR.FLOOR_JSON))
        assert (e6['elev_function'], e6['version']) == (FR.UNRECORDED, None) and e6['reason'] == (
            'the LST run ' + U6 + ' (not a version) holds no floor record (' + os.path.join(U6, FR.FLOOR_JSON)
            + '): placed before the 10-minute runs carried one'), e6
        assert u.meta['floor_record']['lsts'] == {'05h': ('exact-altaz', 'frame-mid', None),
                                                  '06h': (FR.UNRECORDED, FR.UNRECORDED, e6['reason'])}, u.meta['floor_record']
        assert FR.read_served(B, '05h') == (*EXACT, fj + ' (its entry for LST 05h)')
        assert FR.read_served(B, '06h') == (None, None, fj + ' (its entry for LST 06h): ' + e6['reason'])
        assert not (u.status == 'refused' and 'floor' in (u.reason or '')), u.reason
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---- deep: the run pages --tier deep --from-run builds ----------------------------------------------------------------

def deep_chain(d, label, ep_fn=EXACT, mode='check', conform_copy=True, fitpos_copy=False):
    """The deep chain's own writer (deep_chain.DeepRun.write_stage_json) over the run directory ``d``: label's conform
    stage record beside its copy of d/master_catalog.csv (``conform_copy`` False: a copy of another catalog), and with
    ``fitpos_copy`` the fit-positions stage's copy and record. ``ep_fn`` (elev_epoch, elev_function); None leaves a field
    out (a record written before 2026-12-19 names no elev_function)."""
    from exopipe.phase3.lib.catalog import deep_chain as DC
    me = types.SimpleNamespace(U=d, label=label, run=types.SimpleNamespace(run_id='test-run'))
    base = os.path.join(d, '_records', 'catalog', label)
    txt = open(os.path.join(d, 'master_catalog.csv'), newline='').read()
    sd = os.path.join(base, 'stage_conform')
    put(os.path.join(sd, 'master_catalog.csv'), txt if conform_copy else txt + 'c999,05h,Red,V,5.0\n')
    kw = {k: v for k, v in zip(('elev_epoch', 'elev_function'), ep_fn or ()) if v is not None}
    DC.DeepRun.write_stage_json(me, sd, merge_copy='/m', parent_dir='/p', mode=mode, **kw)
    if fitpos_copy:
        fd = os.path.join(base, 'stage_fitpos')
        put(os.path.join(fd, 'master_catalog.csv'), txt)
        DC.DeepRun.write_stage_json(me, fd, input=os.path.join(sd, 'master_catalog.csv'))
    return os.path.join(sd, 'stage.json')


def deep_world(d, rows=('c001,04h,Red,V,7.5\n', 'c002,05h,Blue,I,6.1\n')):
    """A source run SRC (its master_catalog.csv) and the run U its catalog was copied into (shutil.copy2, as the stage-in
    copies)."""
    S, U = os.path.join(d, 'Run_SRC'), os.path.join(d, 'Run_U')
    put(os.path.join(S, 'master_catalog.csv'), HEAD + ''.join(rows))
    os.makedirs(U, exist_ok=True)
    shutil.copy2(os.path.join(S, 'master_catalog.csv'), os.path.join(U, 'master_catalog.csv'))
    return S, U


def test_deep_copied_from_a_source_run():
    d = tempfile.mkdtemp(prefix='test_floor_record_')
    try:
        S, U = deep_world(d)
        rec = os.path.join(S, '_records', 'catalog')
        sjA = os.path.join(rec, 'A', 'stage_conform', 'stage.json')

        def case(setup, want_floor, *why):
            shutil.rmtree(os.path.join(S, '_records'), ignore_errors=True)
            setup()
            r = FR.deep_placed_record(U, S)
            assert r['kind'] == 'deep' and r['source'] == S and r['source_kind'] == 'deep-run', r
            assert r['master_catalog_sha256'] == FR.sha256_file(os.path.join(U, 'master_catalog.csv')), r
            if want_floor:
                assert (r['elev_epoch'], r['elev_function']) == want_floor and r['reason'] is None, (want_floor, r)
                assert r['derived_from'] and all(e['sha256'] == FR.sha256_file(e['path']) for e in r['derived_from']), r
            else:
                assert r['elev_epoch'] == r['elev_function'] == FR.UNRECORDED and r['reason'], (why, r)
                for w in why:
                    assert w in r['reason'], (w, r['reason'])
            return r
        r = case(lambda: deep_chain(S, 'A'), EXACT)
        assert [e['path'] for e in r['derived_from']] == [os.path.join(rec, 'A', 'stage_conform', 'master_catalog.csv'),
                                                         sjA], r['derived_from']
        case(lambda: deep_chain(S, 'A', ('mid-hour', 'formula'), mode='remove'), ('mid-hour', 'formula'))
        # the fitted copy is the catalog (the conform copy is of the catalog before the fit): the conform record is its
        r = case(lambda: deep_chain(S, 'A', conform_copy=False, fitpos_copy=True), EXACT)
        assert r['derived_from'][0]['path'] == os.path.join(rec, 'A', 'stage_fitpos', 'master_catalog.csv'), r
        case(lambda: (deep_chain(S, 'A'), deep_chain(S, 'B')), EXACT)
        case(lambda: (deep_chain(S, 'A'), deep_chain(S, 'B', ('mid-hour', 'formula'))), None,
             'deep-chain conform stage records that belong to its master_catalog.csv disagree: ', sjA)
        case(lambda: (deep_chain(S, 'A'), deep_chain(S, 'B', conform_copy=False)), EXACT)    # B: another catalog's
        case(lambda: deep_chain(S, 'A', ('frame-mid', None)), None, sjA + ', the deep-chain conform stage record that '
             'belongs to it, names no elev_epoch / elev_function')
        case(lambda: deep_chain(S, 'A', conform_copy=False), None, 'none of the 1 deep-chain conform stage records under '
             + rec + ' belongs to its master_catalog.csv: no stage copy has its content')
        # a stage copy read once, then rewritten with its size and time kept, other bytes: compared byte for byte again
        # (filecmp would answer from its cache)
        case(lambda: (deep_chain(S, 'A'), FR.deep_placed_record(U, S),
                      twin(os.path.join(rec, 'A', 'stage_conform', 'master_catalog.csv'))), None,
             'none of the 1 deep-chain conform stage records')
        case(lambda: (deep_chain(S, 'A'), put(sjA, '{not json')), None, sjA + ' cannot be read (')
        case(lambda: (deep_chain(S, 'A'), put(sjA, '["x"]')), None, sjA + ' cannot be read (ValueError)')
        case(lambda: os.makedirs(rec), None, rec + ' holds no deep-chain conform stage record')
        case(lambda: None, None, 'the source run ' + S + ' holds neither a floor record (' + os.path.join(S, FR.FLOOR_JSON)
             + ') nor deep-chain records (' + rec + ')')
        # the source is itself a copy: its own floor record of the same bytes is the record (a copy of a copy)
        sfj = os.path.join(S, FR.FLOOR_JSON)
        src_rec = dict(version=1, kind='deep', source='/a', source_kind='deep-run', elev_epoch='frame-mid',
                       elev_function='exact-altaz', reason=None, derived_from=[],
                       master_catalog_sha256=FR.sha256_file(os.path.join(S, 'master_catalog.csv')))
        r = case(lambda: put(sfj, json.dumps(src_rec)), EXACT)
        assert r['derived_from'][0]['path'] == sfj, r
        case(lambda: put(sfj, json.dumps(dict(src_rec, master_catalog_sha256='0' * 64))), None,
             sfj + ' is not the record of its master_catalog.csv', S + ' holds no deep-chain records (' + rec + ')')
        case(lambda: put(sfj, json.dumps(dict(src_rec, elev_epoch=FR.UNRECORDED, elev_function=FR.UNRECORDED,
                                               reason='why not'))), None, sfj + ': why not')
        case(lambda: put(sfj, json.dumps(dict(src_rec, kind='per-lst', lst='04h'))), None,
             sfj + ' is the record of a per-lst run, not of a deep run')
        # ... a usable source floor record that is not the record of the copied bytes, then the chain's record that is
        case(lambda: (put(sfj, json.dumps(src_rec)), deep_chain(S, 'A', ('mid-hour', 'formula'), mode='remove'),
                      twin(os.path.join(U, 'master_catalog.csv'))), None,
             sfj + ' is the record of ' + os.path.join(S, 'master_catalog.csv') + ', which is not '
             + os.path.join(U, 'master_catalog.csv'), 'none of the 1 deep-chain conform stage records')
        shutil.copy2(os.path.join(S, 'master_catalog.csv'), os.path.join(U, 'master_catalog.csv'))
        # nothing to derive from
        assert FR.deep_placed_record(U, None)['reason'] == 'the run it was copied from is not named'
        real = FR.deep_floor
        FR.deep_floor = lambda *a: 1 / 0
        try:
            r = FR.deep_placed_record(U, S)
        finally:
            FR.deep_floor = real
        assert r['reason'].startswith('the derivation failed (ZeroDivisionError') and r['master_catalog_sha256'], r
        os.unlink(os.path.join(U, 'master_catalog.csv'))
        r = FR.deep_placed_record(U, S)
        assert r['reason'] == 'the run holds no master_catalog.csv' and r['master_catalog_sha256'] is None, r
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_deep_reader_order():
    """A served deep run's floor (deep_floor, as the hour email reads it): its floor.json (a deep record, its sha256 the
    served file's), else the chain's record that belongs to the served file, else PREDATES (neither)."""
    d = tempfile.mkdtemp(prefix='test_floor_record_')
    try:
        S, U = deep_world(d)
        mc, fj = os.path.join(U, 'master_catalog.csv'), os.path.join(U, FR.FLOOR_JSON)
        rec = os.path.join(U, '_records', 'catalog')
        assert FR.deep_floor(U, mc) == (None, None, [], FR.PREDATES, None)
        deep_chain(S, 'A')
        FR.write(U, FR.deep_placed_record(U, S))
        assert FR.read_served(U, kinds=FR.DEEP_KINDS) == (*EXACT, fj)
        e, f, used, why, words = FR.deep_floor(U, mc)
        assert (e, f, why, words) == (*EXACT, None, fj) and [x['path'] for x in used] == [fj, mc], (e, f, why, words, used)
        # a deep record is not a 10-minute run's
        assert FR.read_served(U, '04h') == (None, None, fj + ' is the record of a deep run, not of a per-lst or cumulative '
                                            'run'), FR.read_served(U, '04h')
        # the floor record comes before the run's own chain records
        deep_chain(U, 'L', ('mid-hour', 'formula'), mode='remove')
        assert FR.deep_floor(U, mc)[:2] == EXACT
        # the served file rewritten (its size and time kept): the floor record is not its record; the chain record whose
        # copy has its content is
        shutil.rmtree(rec)
        twin(mc)
        deep_chain(U, 'L', ('mid-hour', 'formula'), mode='remove')
        e, f, used, why, words = FR.deep_floor(U, mc)
        assert (e, f, why) == ('mid-hour', 'formula', None) and words == os.path.join(rec, 'L', 'stage_conform',
                                                                                      'stage.json'), (e, f, why, words)
        # neither usable: both reasons, never PREDATES
        shutil.rmtree(rec)
        e, f, used, why, words = FR.deep_floor(U, mc)
        assert e is None and why.startswith(fj + ' is not the record of its master_catalog.csv') and why.endswith(
            '; ' + U + ' holds no deep-chain records (' + rec + ')'), why
        os.unlink(fj)
        assert FR.deep_floor(U, mc)[3] == FR.PREDATES
    finally:
        shutil.rmtree(d, ignore_errors=True)


class _DU:
    def __init__(self, name, **kw):
        self.name, self.meta, self.notes, self.outputs, self.inputs = name, dict(kw), [], [], []
        self.status, self.reason = None, ''

    def note(self, t):
        self.notes.append(t)

    def add_input(self, p, *a, **k):
        self.inputs.append(p)

    def add_output(self, path, cls, test=True, **ctx):
        self.outputs.append((path, cls))


class _DRun:
    def __init__(self, out, fresh=False):
        self.out_root, self.fresh, self.units = out, fresh, []

    def unit(self, name, **kw):
        import contextlib
        from exopipe.phase3.core.record import Refusal

        @contextlib.contextmanager
        def cm():
            u = _DU(name, **kw)
            self.units.append(u)
            try:
                yield u
            except Refusal as e:
                u.status, u.reason = 'refused', str(e)
                return
            u.status = 'done'
        return cm()


def test_the_deep_stagein_writes_its_floor_record():
    """lib/pages/tier_deep.stage_stagein (pages --tier deep --from-run) on a source run: the run's floor.json, read by the
    hour email (lib/notify/sources.floored_as)."""
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.notify import sources
    from exopipe.phase3.lib.pages import tier_deep as TD
    d = tempfile.mkdtemp(prefix='test_floor_record_')
    try:
        S = os.path.join(d, 'Run_SRC')
        put(os.path.join(S, 'master_catalog.csv'), HEAD + 'c001,04h,Red,V,7.5\n')
        put(os.path.join(S, 'frame_times.csv'), 'x\n')
        os.utime(os.path.join(S, 'master_catalog.csv'), (1795588474, 1795588474))    # 2026-11-25: before the exact floor
        U = os.path.join(d, 'out', 'Run_T')
        c = types.SimpleNamespace(label='T', U=U, from_run=S)
        fj = os.path.join(U, FR.FLOOR_JSON)

        def stagein(fresh=False):
            run, done = _DRun(os.path.join(d, 'out'), fresh), {}
            TD.stage_stagein(c, run, done)
            u = run.units[-1]
            assert u.status == 'done' and done == {'T:stagein': 'done'}, (u.status, u.reason)
            return u
        # the source has neither a floor record nor deep-chain records: 'unrecorded' - and the email says no record,
        # never the write-time inference of a run without a record (the copy keeps the source's time: 2026-11-25)
        u = stagein()
        r = json.load(open(fj))
        assert r['kind'] == 'deep' and r['elev_function'] == FR.UNRECORDED and 'holds neither a floor record' in \
            r['reason'] and u.meta['floor_record']['path'] == fj and u.meta['floor_record']['reason'] == r['reason'], r
        assert any(n.startswith('floor record: unrecorded at unrecorded (the source run ') for n in u.notes), u.notes
        w = sources.floored_as('deep', U, CFG)
        assert w.startswith('has no record of the elevation its floor applied (' + fj + ': the source run ') and \
            'production\'s code' not in w, w
        # the source run itself: no record of either kind, its catalog written before 2026-12-19 -> production's formula
        assert sources.floored_as('deep', S, CFG).startswith('was floored on the formula at the middle of the LST hour')
        # with the deep chain's record: the exact floor; the email has nothing to say (it shows what the floor applied)
        deep_chain(S, 'A')
        u = stagein(fresh=True)
        r = json.load(open(fj))
        assert (r['elev_epoch'], r['elev_function']) == EXACT and r['reason'] is None and r['source'] == S, r
        assert r['master_catalog_sha256'] == FR.sha256_file(os.path.join(U, 'master_catalog.csv')), r
        assert u.meta['floor_record'] == dict(path=fj, source=S, source_kind='deep-run', elev_function='exact-altaz',
                                              elev_epoch='frame-mid', reason=None), u.meta['floor_record']
        assert sources.floored_as('deep', U, CFG) is None
        # the production conformance mode's record: the email says so, naming the run's own record
        shutil.rmtree(os.path.join(S, '_records'))
        deep_chain(S, 'A', ('mid-hour', 'formula'), mode='remove')
        stagein(fresh=True)
        assert sources.floored_as('deep', U, CFG).startswith('was floored on the formula at the middle of the LST hour '
                                                             '(as its ' + fj + ' records), not on the exact')
        # an earlier stage-in's record never stands: the copy fails part-way (master_catalog.csv is copied - its time
        # 2026-11-25, before the exact floor - then frame_times.csv cannot be) -> the record written before the copies,
        # 'unrecorded' with the reason, never the write-time inference of a run without a record
        import exopipe.phase3.lib.pages.tier_deep as TDm
        real = TDm.shutil.copy2

        def boom(s_, d_, *a, **k):
            if os.path.basename(s_) == 'frame_times.csv':
                raise OSError('disk full')
            return real(s_, d_, *a, **k)
        TDm.shutil.copy2 = boom
        try:
            run = _DRun(os.path.join(d, 'out'), True)
            try:
                TD.stage_stagein(c, run, {})
            except OSError:
                pass
        finally:
            TDm.shutil.copy2 = real
        assert open(os.path.join(U, 'master_catalog.csv')).read() == open(os.path.join(S, 'master_catalog.csv')).read()
        r = json.load(open(fj))
        assert (r['kind'], r['elev_epoch'], r['elev_function'], r['master_catalog_sha256'], r['source']) == \
            ('deep', FR.UNRECORDED, FR.UNRECORDED, None, S) and r['reason'] == \
            'the stage-in from ' + S + ' did not finish: its copies were not all made', \
            ('an earlier stage-in\'s floor record stood while its catalog was replaced', r)
        w = sources.floored_as('deep', U, CFG)
        assert w.startswith('has no record of the elevation its floor applied (' + fj + ' is the record of no '
                            'master_catalog.csv: the stage-in from ' + S + ' did not finish') and \
            'production\'s code' not in w, w
        # no master_catalog.csv in the source: 'unrecorded' (nothing copied, the run holds none)
        shutil.rmtree(U)
        os.unlink(os.path.join(S, 'master_catalog.csv'))
        u = stagein()
        assert json.load(open(fj))['reason'] == 'the run holds no master_catalog.csv' and \
            'master_catalog.csv: absent in the source run' in u.notes, u.notes
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _all_tests():
    return [(n, f) for n, f in globals().items() if n.startswith('test_') and callable(f)]


def main(argv):
    names = argv or [n for n, _ in _all_tests()]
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
    run = [n for n, _ in _all_tests() if n in names]
    print(f'{len(run) - fails}/{len(run)} passed')
    return 1 if fails else 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
