#!/usr/bin/env python3
"""STANDING TEST - the two files per candidate that a per-hour deep append does not copy to the node (lib/search/attempt_files.py,
FILES NOT STAGED; data-free).

The master cutout <cand_id>_master.fits and the picture <cand_id>.png of each candidate of the base attempt stay out of the staged
copy and are linked from the base at the publish. The chain, the fakes and the production path are test_deep_attempt_files's (its
main is this file's too); only the candidate's directory is written here as the engine names it: a residual cutout, a master
cutout, a picture.
Checks:
  1. an append onto a published attempt stages every file of the base but those two per candidate; the published attempt has the
     base's file list plus the new night's files, each carried image file one inode with the base's, with equal bytes; links.json gives the
     inode alone for the files that were not staged and its content test passes; the record of candidate_stamps on the
     published attempt carries no list of absent files; the next append and its removal work on that attempt;
  2. everything is staged: the first append on an adoption (an archived base), a run without the publish stage, a rebase;
     without the verify stage the published attempt is tested, and with no list of absent files;
  3. the base's file replaced, or gone, between the staging and the publish: refused, nothing published, <attempt>.part removed;
  4. a file the system does not link, or of another mode, is copied from the base with equal bytes and counted; a failed copy
     publishes nothing;
  5. a file the append itself wrote under such a name is the one published;
  6. the content test candidate_stamps accepts the absence of a master cutout or picture only when its name is given, and never that of a
     residual cutout; a published attempt that lacks one fails;
  7. links_test fails when such a file is another inode than recorded, when the base's is another, when it is missing, and when a
     record gives no size for any other file; a link of those names in the base, and a file of such a name that is not the
     candidate's own, are staged as before;
  8. core/placement.identity equals os.lstat, also without statx, and raises for a missing file.
NOT covered here: that the real engine reads neither file (PR text: two real cells run by both forms, compared file by file), and
Lustre.
Run:  python tests/test_deep_attempt_not_staged.py [test_name ...]
"""
import errno
import json
import os
import shutil
import sys

os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_deep_attempt_files as TF                        # noqa: E402  (the chain, the fakes, the layout, main)
from exopipe.phase3.config import CFG                     # noqa: E402
from exopipe.phase3.core import placement as PL, record, validate     # noqa: E402
from exopipe.phase3.lib.search import attempt_files as AF, deep_step as DS, removal_rules as RR, tests as T   # noqa: E402

S, D, RUN, LABEL, CELL = TF.S, TF.D, TF.RUN, TF.LABEL, TF.CELL


def cid(night):
    return f'ID_{TF.LST}_{night}_{TF.SCOPE}_0000'


def cand(night, name):
    return f'{RUN}/candidates/{cid(night)}/{cid(night)}{name}'


def images_of_night(att, night):
    """The night's sigma-stack file and its candidate's directory, as the engine names them."""
    TF.put(os.path.join(att, RUN, 'sigstack', f'{CELL}_I_sigstack_{night}.fits'), f'sigstack {night}'.encode() * 40)
    for n, k in (('_resid.fits', 30), ('_master.fits', 31), ('.png', 32)):
        TF.put(os.path.join(att, cand(night, n)), f'{n} {night}'.encode() * k)


TF.images_of_night = images_of_night
BASE = [TF.TA.D1, TF.TA.D2, D[0]]                           # the nights of a chain's first step
UNREAD = {cand(n, x) for n in BASE for x in ('_master.fits', '.png')}


def below(top):
    return AF.files_below(top)[0]


def sha(top, rel):
    return RR.file_sha1(os.path.join(top, rel))


def published(w):
    return sorted(os.listdir(os.path.join(w['out'], 'attempts')))


# ---- the append ---------------------------------------------------------------------------------------------------------------
def test_two_files_per_candidate_are_not_staged_and_are_linked():
    w = TF.chain('unstaged', 1)
    s1 = w['steps'][0]
    TF.put(os.path.join(s1, RUN, 'master_catalog.csv.lock'), b'')    # never staged, before this rule and with it
    b1, a = TF.files(s1), below(s1)
    assert UNREAD <= set(a), sorted(a)
    seen, real = {}, DS.stage_verify

    def verify(u, item, ctx, f, outs, sides, raise_on_fail=True):
        seen.update(outs=outs, files=set(below(f['attempt'])))
        return real(u, item, ctx, f, outs, sides, raise_on_fail)
    DS.stage_verify = verify
    try:
        u, s2 = TF.append(w, D[1])
    finally:
        DS.stage_verify = real
    assert u.status == 'done', u.reason
    staged = u.meta['attempt_staged']
    left_out = {r for r in a if r not in below(staged)}
    locks = {r for r in a if r.endswith('.lock')}
    assert locks and locks | UNREAD == left_out and not seen['files'] & UNREAD, left_out ^ UNREAD
    ctx, = [c for _p, cls, c in seen['outs'] if cls == 'candidate_stamps']
    assert ctx == {'not_staged': {os.path.basename(r) for r in UNREAD}}, ctx
    b, st = below(s2), below(staged)
    new = {r for r in b if r not in a and r != AF.LINKS_RECORD}
    assert {r for r in new if TF.is_image(r)} == {f'{RUN}/sigstack/{CELL}_I_sigstack_{D[1]}.fits'} | \
        {cand(D[1], x) for x in ('_resid.fits', '_master.fits', '.png')} | {r for r in new if '/iresid/' in r}, new
    img = {r for r in a if TF.is_image(r)}
    assert img <= set(b) and all(b[r].st_ino == a[r].st_ino for r in img) and all(b[r].st_nlink == 1 for r in new)
    now = TF.files(s2)
    assert all(now[r] == b1[r] for r in img), 'a carried image file has other bytes, size or time than the base\'s'
    assert all(sha(staged, r) == now[r][2] for r in b if r in st), 'a published file is not the staged one'
    assert TF.files(s1) == b1
    rec = json.load(open(os.path.join(s2, AF.LINKS_RECORD)))
    assert set(rec['linked']) == img and {r for r, v in rec['linked'].items() if v[1:] == [None, None]} == UNREAD
    assert all(rec['linked'][r] == [a[r].st_ino, None, None] for r in UNREAD) and rec['copied'] == {'new in this attempt': 5}, rec['copied']
    ok, n, why = AF.links_test(os.path.join(s2, AF.LINKS_RECORD), base=s1)
    assert ok and n == len(img) == u.meta['links']['linked'], why
    o, = [o for o in u.outputs if o['class'] == 'candidate_stamps']
    assert o['path'] == os.path.join(s2, RUN, 'candidates') and 'not_staged' not in json.dumps(o), o
    assert u.meta['staged_s'] >= 0 and u.meta['published_s'] >= 0
    u3, s3 = TF.append(w, D[2])                              # onto an attempt whose own links.json has such entries
    assert u3.status == 'done' and [x['pruned'] for x in u3.meta['pruned']] == [True], (u3.reason, u3.meta.get('pruned'))
    more = UNREAD | {cand(D[1], x) for x in ('_master.fits', '.png')}
    assert not more & set(below(u3.meta['attempt_staged'])) and more <= set(below(s3))
    assert all(TF.files(s3)[r] == b1[r] for r in img), 'the current attempt lost or changed a carried file'
    assert AF.links_test(os.path.join(s3, AF.LINKS_RECORD), base=s2)[0] and AF.links_test(os.path.join(s2, AF.LINKS_RECORD))[0]
    print(f'      {len(UNREAD)} of {len(a)} files of the base not staged; {len(img)} linked', flush=True)


def test_everything_is_staged_where_the_publish_links_nothing():
    w = TF.world('full')
    u, s1 = TF.append(w, D[0])                               # the first append on an adoption: the base is archived
    names = set(below(w['arch']))
    assert u.status == 'done' and names - set(below(u.meta['attempt_staged'])) <= {r for r in names if r.endswith('.lock')}
    assert not os.path.exists(os.path.join(s1, AF.LINKS_RECORD))
    ctx = dict(S['ctx'], out=w['out'], dry_run=False, keep_work=True, published={})
    a = {r for r in below(s1) if not r.endswith('.lock')}

    def staged(name, item, **more):
        TF.time.sleep(1.1)
        u = S['run'].unit(name)
        f = dict(base=os.path.join(S['W'], 'coadd', CELL), base_attempt=s1, adopt_overlay=None, **more)
        try:
            DS.stage_detect(u, item, ctx, f)
        except Exception as e:                               # noqa: BLE001 (the copy is what is looked at)
            print(f'      {name}: {type(e).__name__}: {str(e)[:100]}', flush=True)
        return set(below(f.get('attempt') or u.meta['attempt_staged'])), f
    got, f = staged('no_publish', DS.Item(CELL, 'I', 'incremental', dates=[D[1]]))
    assert a <= got and f['carried']['not_staged'] == {}, a - got
    got, f = staged('publish', DS.Item(CELL, 'I', 'incremental', dates=[D[1]]), publish=True)
    assert a - got == UNREAD and set(f['carried']['not_staged']) == UNREAD, a - got
    it = DS.Item(CELL, 'I', 'incremental', dates=[D[1]])
    it.rebase = dict(head='x')
    got, f = staged('rebase', it, publish=True)
    assert a <= got and 'carried' not in f, a - got
    TF.time.sleep(1.1)
    run = record.Run('search', ['test'], w['out'], TF.CFG)   # and through run_cell: detect without publish leaves nothing out
    DS.run_cell(run, ctx, [DS.Item(CELL, 'I', 'incremental', dates=[D[2]])], ['preflight', 'detect', 'fit', 'verify'], 'scratch')
    u = run.units[-1]
    assert a <= set(below(u.meta['attempt_staged'])) and len(published(w)) == 1, (u.status, u.reason)


def test_without_the_verify_stage_the_published_attempt_is_tested_whole():
    w = TF.chain('noverify', 1)
    seen, stages, run, dd = [], TF.STAGES, validate.run, CFG.paths.DATA_DECISIONS

    def spy(cls, path, **ctx):
        if cls == 'candidate_stamps':
            seen.append((path, ctx))
        return run(cls, path, **ctx)
    validate.run, TF.STAGES = spy, [s for s in stages if s != 'verify']
    CFG.paths.DATA_DECISIONS = TF.put(os.path.join(w['root'], 'data_decisions.csv'), b'lst,subband,date,verdict,reason\r\n')   # no row
    try:
        u, s2 = TF.append(w, D[1])
    finally:
        validate.run, TF.STAGES, CFG.paths.DATA_DECISIONS = run, stages, dd
    assert u.status == 'refused' and 'ra/dec not finite' in u.reason and 'exclusion list' not in u.reason, (u.status, u.reason)
    top = os.path.join(s2, RUN, 'candidates')                # (the unit is refused: this file's tables are not an engine's)
    assert seen == [(top, {})] and UNREAD <= set(below(s2)), seen
    o, = [o for o in u.outputs if o['class'] == 'candidate_stamps']
    assert o == {'path': top, 'class': 'candidate_stamps'}, o


def _refused(w, night, needle):
    s1 = w['steps'][0]
    reg = open(os.path.join(w['out'], 'published_I.csv')).read()
    u, att = TF.append(w, night)
    assert u.status in ('refused', 'failed') and needle in u.reason, (needle, u.status, u.reason)
    assert att is None and published(w) == [os.path.basename(s1)] and open(os.path.join(w['out'], 'published_I.csv')).read() == reg
    return u


def during(fn):
    """The next append's engine calls fn(staged attempt) as its last act."""
    class C:
        def __enter__(self):
            S['during'] = fn

        def __exit__(self, *a):
            S['during'] = None
    return C()


def test_a_base_file_replaced_or_gone_before_the_publish_refuses():
    w = TF.chain('replaced', 1)
    s1 = w['steps'][0]
    p = os.path.join(s1, cand(BASE[0], '_master.fits'))
    with TF.changed(p, open(p, 'rb').read()):                # the same bytes under another inode, made before the staging
        kept = p + '.kept_by_the_test'

        def swap(_att):
            q = p + '.new'
            shutil.copy2(p, q)
            os.replace(q, p)
        assert os.path.exists(kept)
        with during(swap):
            _refused(w, D[1], 'is not the file the base')
        real = AF.Links.place_not_staged                     # replaced just before its link: the record's test finds it

        def late(self):
            with TF.changed(p):
                shutil.copy2(kept, p)
                true_identity = PL.identity
                def as_staged(q):                            # the first look at it still gives the staged inode
                    t = true_identity(q)
                    return (t[0], S['ino'], t[2], t[3]) if q == p and S.pop('once', None) else t
                PL.identity = as_staged
                S.update(ino=self.c['not_staged'][cand(BASE[0], '_master.fits')], once=True)
                try:
                    real(self)
                finally:
                    PL.identity = true_identity
        AF.Links.place_not_staged = late
        try:
            u = _refused(w, D[1], f'{cand(BASE[0], "_master.fits")}: inode')
        finally:
            AF.Links.place_not_staged = real
        assert AF.LINKS_RECORD in u.reason, u.reason
        with during(lambda _a: os.remove(p)):
            _refused(w, D[1], 'not staged, cannot be placed from the base')
        TF.put(p, b'back')
        with during(lambda _a: (os.remove(p), os.symlink(kept, p))):      # a link in its place: not linked, not followed
            _refused(w, D[1], 'is not the file the base')
        os.remove(p)
        TF.put(p, b'back')
        for other in (lambda: os.symlink(kept, p), lambda: os.mkdir(p)):      # nor when that has the staged file's inode number

            def reused(self):                                # (a file system gives the number of a removed file to a new entry)
                with TF.changed(p, gone=True):
                    other()
                    self.c['not_staged'][cand(BASE[0], '_master.fits')] = os.lstat(p).st_ino
                    real(self)
            AF.Links.place_not_staged = reused
            try:
                _refused(w, D[1], 'is not the file the base')
            finally:
                AF.Links.place_not_staged = real
        link = os.link                                       # nor is another file copied when the system does not link

        def refuse(src, dst, **kw):
            raise OSError(errno.EMLINK, 'Too many links')
        os.link = refuse
        try:
            with during(swap):
                _refused(w, D[1], 'is not the file the base')
        finally:
            os.link = link
    u, att = TF.append(w, D[1])
    assert u.status == 'done' and att, u.reason


def test_what_is_not_linked_is_copied_from_the_base():
    w = TF.chain('nolink', 1)
    s1, real = w['steps'][0], os.link
    os.chmod(os.path.join(s1, cand(BASE[1], '.png')), 0o600)

    def refuse(src, dst, **kw):
        if src.endswith('_master.fits'):
            raise OSError(errno.EMLINK, 'Too many links')
        return real(src, dst, **kw)
    os.link = refuse
    try:
        u, s2 = TF.append(w, D[1])
    finally:
        os.link = real
    assert u.status == 'done', u.reason
    rec = json.load(open(os.path.join(s2, AF.LINKS_RECORD)))
    masters = {r for r in UNREAD if r.endswith('_master.fits')}
    assert rec['copied']['link refused: EMLINK'] == len(masters) == 3 and not masters & set(rec['linked']), rec['copied']
    assert [v for k, v in rec['copied'].items() if 'mode 600' in k] == [1], rec['copied']
    a, b = below(s1), below(s2)
    for r in masters | {cand(BASE[1], '.png')}:
        assert b[r].st_nlink == 1 and b[r].st_ino != a[r].st_ino and sha(s1, r) == sha(s2, r), r
        mode = 0o640 | os.stat(os.path.dirname(os.path.join(s2, r))).st_mode & 0o024      # a new file's, by its folder (core/placement)
        assert (b[r].st_size, b[r].st_mtime_ns, b[r].st_mode & 0o777) == (a[r].st_size, a[r].st_mtime_ns, mode), r
    copy = PL.copy
    w['steps'] = [s2]
    os.link = refuse

    def short(src, dst, times=False):
        if src.endswith('_master.fits') and src.startswith(s2):
            raise OSError(errno.EIO, 'Input/output error')
        return copy(src, dst, times=times)
    PL.copy = short
    n = published(w)
    try:
        u, att = TF.append(w, D[2])
    finally:
        os.link, PL.copy = real, copy
    assert u.status != 'done' and att is None and 'cannot be placed from the base' in u.reason and published(w) == n, (u.status, u.reason)


def test_a_file_the_append_wrote_is_the_one_published():
    w = TF.chain('own', 1)
    s1, r = w['steps'][0], cand(BASE[0], '.png')
    with during(lambda att: TF.put(os.path.join(att, r), b'written by this append')):
        u, s2 = TF.append(w, D[1])
    rec = json.load(open(os.path.join(s2, AF.LINKS_RECORD)))
    assert u.status == 'done' and open(os.path.join(s2, r), 'rb').read() == b'written by this append' and r not in rec['linked']
    assert os.stat(os.path.join(s2, r)).st_nlink == 1 and rec['copied'] == {'new in this attempt': 6}, rec['copied']
    assert open(os.path.join(s1, r), 'rb').read() != b'written by this append'


# ---- the content tests ----------------------------------------------------------------------------------------------------------
def test_candidate_stamps_accepts_an_absent_file_only_by_name():
    d = os.path.join(S['W'], 'stamps', 'attempts', f'{CELL}_I_20261101T000000', RUN)
    night, c = TF.TA.D1, None
    TF.TA._csv(os.path.join(d, 'master_catalog.csv'), T.CAT_FIELDS, [TF.TA._cat(night, 0)])
    c = T._rows(os.path.join(d, 'master_catalog.csv'))[1][0]['cand_id']
    top = os.path.join(d, 'candidates')
    three = [f'{c}_resid.fits', f'{c}_master.fits', f'{c}.png']

    def says(have, names=None):
        shutil.rmtree(top, ignore_errors=True)
        os.makedirs(os.path.join(top, c))
        for n in have:
            TF.put(os.path.join(top, c, n), b'no image')
        ok, rs = TF.TA.content('candidate_stamps', top, **({} if names is None else {'not_staged': names}))
        return ok, rs
    for have, names, missing in ((three[:1], None, three[1:]), (three[:1], set(), three[1:]), (three[:1], {three[1]}, three[2:]),
                                 (three[:1], {'other_master.fits', 'other.png'}, three[1:]), (three[1:], set(three), three[:1]),
                                 ([], set(three), three[:1])):
        ok, why = says(have, names)
        assert not ok and f'missing {missing}' in why, (have, names, why)
    for have, names in ((three, None), (three[:1], set(three[1:])), (three[:2], {three[2]})):
        ok, why = says(have, names)                          # past the names: its residual cutout is read (and is none)
        assert not ok and 'missing' not in why and 'OSError' in why, (have, names, why)


def test_links_test_of_a_file_without_size_and_time():
    w = TF.chain('nosize', 1)
    s1 = w['steps'][0]
    _u, s2 = TF.append(w, D[1])
    p, r = os.path.join(s2, AF.LINKS_RECORD), cand(BASE[0], '_master.fits')
    rec = json.load(open(p))

    def no(needle):
        ok, _n, why = AF.links_test(p, base=s1)
        assert not ok and needle in why, (needle, ok, why)
    f, b = os.path.join(s2, r), os.path.join(s1, r)
    data = open(f, 'rb').read()
    with TF.changed(f, data):
        no(f'{r}: inode')
    with TF.changed(f, gone=True):
        no(f'{r}: inode None')
    with TF.changed(f, gone=True):
        os.symlink(b, f)
        no(f'{r}: inode None')
    with TF.changed(b, data):
        no(f'{r}: not the file {os.path.basename(s1)} holds')
    with TF.changed(b, gone=True):
        no(f'{r}: not the file {os.path.basename(s1)} holds')
    # two files of such a name, but not of the candidate whose directory they lie in, or not among the candidates
    odd = [f'{RUN}/candidates/{cid(BASE[0])}/{cid(BASE[1])}.png', f'{RUN}/sigstack/{cid(BASE[0])}/{cid(BASE[0])}.png']
    for x in odd:
        TF.put(os.path.join(s2, x), b'odd')
    for other in [cand(BASE[0], '_resid.fits'), f'{RUN}/sigstack/{CELL}_I_sigstack_{BASE[0]}.fits'] + odd:
        ino = os.lstat(os.path.join(s2, other)).st_ino
        with TF.changed(p, json.dumps(dict(rec, linked=dict(rec['linked'], **{other: [ino, None, None]}))).encode()):
            no(f'{other}: recorded without size and time')
    with TF.changed(s1, gone=True):
        ok, _n, why = AF.links_test(p, base=s1)
        assert ok and 'are gone' in why, why
        with TF.changed(f, data):
            no(f'{r}: inode')
    assert AF.links_test(p, base=s1, publishing=True)[0]
    # a link of such a name in the base: not a file the publish can link, so it is staged (as the link it is)
    ln = os.path.join(s2, cand(BASE[1], '.png'))
    with TF.changed(ln, gone=True):
        os.symlink(ln + '.kept_by_the_test', ln)
        ignore, left = AF.not_staged(s2, LABEL, 'I')
        shutil.copytree(s2, os.path.join(w['root'], 'copy'), symlinks=True, ignore=ignore)
    assert cand(BASE[1], '.png') not in left and os.path.islink(os.path.join(w['root'], 'copy', cand(BASE[1], '.png')))
    assert all(os.path.exists(os.path.join(w['root'], 'copy', x)) for x in odd), 'a file the publish does not link was not staged'
    assert len(left) == 7 and all(os.lstat(os.path.join(s2, x)).st_ino == i for x, i in left.items()), left


# ---- core/placement -------------------------------------------------------------------------------------------------------------
def test_identity_is_what_lstat_says():
    d = os.path.join(S['W'], 'identity')
    a = TF.put(os.path.join(d, 'a'), b'abc')
    os.chmod(a, 0o640)
    os.symlink(a, os.path.join(d, 's'))
    os.symlink('nowhere', os.path.join(d, 'dangling'))

    def want(p):
        st = os.lstat(p)
        return st.st_dev, st.st_ino, st.st_mode, st.st_gid
    paths = [a, d, os.path.join(d, 's'), os.path.join(d, 'dangling'), '/dev/null', '/proc/self/exe']
    real, asked = PL._LIBC, []

    class Libc:                                              # a C library whose statx answers as given
        def __init__(self, err=None, mask=None):
            self.err, self.mask = err, mask

        def statx(self, *args):
            asked.append(self.err)
            if self.err:
                PL.ctypes.set_errno(self.err)
                return -1
            args[-1]._obj.mask = self.mask
            return 0

    class Old:                                               # one that has none
        pass
    try:
        for lib in (real, Old(), Libc(errno.ENOSYS), Libc(errno.EINVAL), Libc(errno.EPERM), Libc(mask=0x3)):
            PL._LIBC = lib
            for p in paths:
                assert PL.identity(p) == want(p), (type(lib).__name__, p)
            try:
                PL.identity(os.path.join(d, 'none'))
            except FileNotFoundError as e:
                assert e.errno == errno.ENOENT
            else:
                raise AssertionError('a missing file has an identity')
        PL._LIBC = Libc(errno.EACCES)
        try:
            PL.identity(a)
        except PermissionError as e:
            assert e.filename == a
        else:
            raise AssertionError('a refused statx was answered')
    finally:
        PL._LIBC = real
    assert len(asked) >= 4 * len(paths)


TF.TESTS = [test_two_files_per_candidate_are_not_staged_and_are_linked, test_everything_is_staged_where_the_publish_links_nothing,
            test_without_the_verify_stage_the_published_attempt_is_tested_whole,
            test_a_base_file_replaced_or_gone_before_the_publish_refuses, test_what_is_not_linked_is_copied_from_the_base,
            test_a_file_the_append_wrote_is_the_one_published, test_candidate_stamps_accepts_an_absent_file_only_by_name,
            test_links_test_of_a_file_without_size_and_time, test_identity_is_what_lstat_says]


if __name__ == '__main__':
    sys.exit(TF.main())
