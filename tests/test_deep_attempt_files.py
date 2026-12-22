#!/usr/bin/env python3
"""STANDING TEST - the files of a deep attempt that an append carries over (lib/search/attempt_files.py; data-free).

A per-hour append publishes a new attempt: the one that was current plus one night. The image files it carries over unchanged
are published as hard links to the base attempt's files; everything else is a copy. When it is published and registered, the
attempt before the rollback (the third newest of the cell and Stokes) loses its image files, and says so in PRUNED.json.

The chain of these tests is made by the production path itself - deep_step.run_cell, with its lock, records, register and
publish - over an adopted archived attempt; faked are preflight (it needs a deep cell's co-adds), the engine child (it appends
one night's rows and writes the night's frame, a sigma-stack file and a candidate's cutout, as the engine does), the fit stage and
stage_verify (its content tests need real frames; the tests of the records themselves are test_deep_adopted's).
Checks:
  1. the first append on an adoption copies every file (no inode shared with the archive) and writes no links.json;
  2. the second append: every image file of the base is one inode with the base's; each file outside the three image subtrees
     and each file of the new night has one name; the bytes of the published attempt are the staged attempt's, file by file;
     links.json names exactly the linked files and its content test passes on the published attempt;
  3. what is copied instead of linked: a staged file changed after the base was copied (also with its size and modification time
     put back), a base file changed or replaced since, a file the file system does not link, a base's file of another mode;
  4. stage_detect refuses a staged copy that is short of the base's file;
  5. a file outside the image subtrees that links.place is asked for is never linked (gate_population.csv, which gate-backfill
     appends to in a published attempt, among them);
  6. links_test fails on: a file that is not the inode the record names, one of another size, a missing one, a name outside the image
     subtrees or with '..', another base, the record of another attempt, and - before the publish - a second name of a file outside the
     image subtrees; stage_publish then publishes nothing and removes <attempt>.part;
  7. the third append prunes the first step only: its three subtrees go, every other file stays (size and modification time),
     PRUNED.json says what went and what superseded it; the current attempt and the rollback are byte-identical before and after;
     the record of the append names what was pruned;
  8. each condition of attempt_files._why_kept keeps the attempt whole, alone, with its reason recorded, and the append stands: named
     in the hold file; no hold file, or one with a line that is no attempt's name; the archived attempt; an overlay of its name; the
     production register's current; a lacking or empty adoption.json or image table; no done append record of its own; a record of
     another attempt that names it as its base; nights the rollback lacks; an image file the rollback lacks;
     a link or a night view of the served run; the served run not on this host; registered twice; a patched attempt's
     name; a symbolic link;
  9. a removal that began and stopped is finished by the next append; a removal that fails is recorded and the append stands; a
     failed content test of the append, search_run.PRUNE_SUPERSEDED False, a rebase or a whole search remove nothing;
 10. every reader that needs the image files refuses a pruned attempt, with and without PRUNED.json, naming what is missing: a
     replay, an append onto it, a rebase onto it as the adopted base, the attempts of a per-hour catalog's night view, the frames
     step's --deep-adopt; rebase_chain reads a chain whose earlier steps are pruned;
 11. --resume of the pruned attempt's unit stands (its done record is not written over); `status --stale` does not report its image files as
     missing when PRUNED.json names them, and does without it;
 12. core/placement.link and copy_tree's place_link, alone.
NOT covered here: Lustre (the hard links and their inode numbers there: PR text, a run on a Lustre directory) and the real engine.
Run:  python tests/test_deep_attempt_files.py [test_name ...]
"""
import contextlib
import csv
import glob
import json
import os
import shutil
import sys
import tempfile
import time
import types

os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_deep_adopted as TA                              # noqa: E402  (its fixtures: the archived attempt, the overlay)
from exopipe.phase3.config import CFG                       # noqa: E402
from exopipe.phase3.core import legacy, placement as PL, record   # noqa: E402
from exopipe.phase3.core.record import Refusal              # noqa: E402
from exopipe.phase3.lib.catalog import deep_chain as DC     # noqa: E402
from exopipe.phase3.lib.catalog import incremental_deep as INC     # noqa: E402
from exopipe.phase3.lib.frames import deep_step as FD       # noqa: E402
from exopipe.phase3.lib.search import attempt_files as AF, attempts as ATT, deep_step as DS, gate_population as GP   # noqa: E402
from exopipe.phase3.lib.search import removal_rules as RR, tests as T   # noqa: E402
from exopipe.phase3.lib.status import steps_stale as SS     # noqa: E402

S = TA.S                                                    # one state for both modules' fixtures
CELL, LST, SCOPE, LABEL = TA.CELL, TA.LST, TA.SCOPE, TA.LABEL
D = ['2025-02-10', '2025-02-11', '2025-02-12', '2025-02-13', '2025-02-14']      # the nights appended, in order
TA.RMS.update({d: 0.0121 + 0.0001 * i for i, d in enumerate(D)})
STAGES = ['preflight', 'detect', 'fit', 'verify', 'publish']
SUBS = (f'transients/Run_{LABEL}/candidates', f'transients/Run_{LABEL}/sigstack', f'Run_{LABEL}/iresid')     # written out: the allow-list
RUN = f'transients/Run_{LABEL}'


# ---- fixtures ----------------------------------------------------------------------------------------------------------------
def put(path, data=b'x', mtime=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as fh:
        fh.write(data)
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def images_of_night(att, night):
    """The night's sigma-stack file and candidate cutout, as the engine writes them (the frame: fake_engine)."""
    put(os.path.join(att, RUN, 'sigstack', f'{CELL}_I_sigstack_{night}.fits'), f'sigstack {night}'.encode() * 40)
    put(os.path.join(att, RUN, 'candidates', f'ID_{LST}_{night}_{SCOPE}_0000', 'cutout.png'), f'cutout {night}'.encode() * 30)


def engine(target, args=(), **kw):
    spec = json.load(open(args[1]))
    r = TA.fake_engine(target, args, **kw)
    images_of_night(kw['cwd'], spec['included_dates'][0])
    if S.get('during'):
        S['during'](kw['cwd'])
    return r


def preflight(item, ctx, u=None, fix=False, resume_probe=False):
    """preflight, faked: the base as the real one resolves it (the current published attempt), its overlay."""
    b = DS.resolve_published(item.cell, item.stokes, ctx['out'])
    ov, why = DS.adopt_overlay(b)
    assert why is None, why
    if set(item.dates) & {r['date'] for r in DS._image_rows(b, ctx['label'], item.stokes)}:
        raise Refusal(f'{item.dates} already searched in {b}')
    return dict(notes=[], gates=[], label=ctx['label'], base=os.path.join(S['W'], 'coadd', CELL), base_attempt=b,
                adopt_overlay=ov, admitted=[])


def verify(u, item, ctx, f, outs, sides, raise_on_fail=True):
    if S.get('fail_test'):
        u.check('search.made_to_fail', False, None, 'the test')
    return {p: [] for p in [o[0] for o in outs] + [s[0] for s in sides]}


def world(name):
    """A production layout: the append register's --out, the archived base with its overlay and production register row, the
    served deep run, an empty hold file."""
    w = os.path.join(S['W'], 'worlds', name)
    d = dict(root=w, out=os.path.join(w, 'collect', 'p3s5_collect_chainnode'), ops=os.path.join(w, 'ops'),
             served=os.path.join(w, 'transients', f'Run_{LABEL}'))
    basenode = os.path.join(w, 'collect', f'{CFG.search_run.COLLECT_LABEL}_collect_basenode', 'attempts')
    for p in (os.path.join(d['out'], 'attempts'), basenode, d['ops'], d['served']):
        os.makedirs(p)
    CFG.search_run.COLLECT_ROOTS = (os.path.join(w, 'collect'),)
    CFG.search_run.REGISTER = os.path.join(d['ops'], 'published_{stokes}.csv')
    CFG.paths.OPS_ROOT, CFG.paths.TRANSIENTS_ROOT = d['ops'], os.path.dirname(d['served'])
    d['hold'] = os.path.join(d['ops'], CFG.search_run.PRUNE_HOLD_FILE)
    put(d['hold'], b'# attempts kept whole\n')
    S['tag'] = S.get('tag', 0) + 1
    tag = f'20261101T{S["tag"]:06d}'
    a = TA.archived(f'{CELL}_I_{tag}')
    for n in (TA.D1, TA.D2):
        images_of_night(a, n)
    d['arch'] = os.path.join(basenode, os.path.basename(a))
    shutil.move(a, d['arch'])
    d['ov'] = TA.overlay(d['arch'])
    put(os.path.join(d['ops'], 'published_I.csv'), f'{CELL},basenode,{tag}\n'.encode())
    d['steps'] = []
    S['world'] = d
    return d


def append(w, night, **run_kw):
    """One per-hour append through deep_step.run_cell: (its unit, the published attempt or None)."""
    time.sleep(1.1)                                          # attempt directories are named by the second
    ctx = dict(S['ctx'], out=w['out'], dry_run=False, keep_work=True, published={})
    run = record.Run('search', ['test'], w['out'], CFG, **run_kw)
    DS.run_cell(run, ctx, [DS.Item(CELL, 'I', 'incremental', dates=[night])], STAGES, 'scratch')
    u = run.units[-1]
    return u, u.meta.get('attempt')


def chain(name, n):
    """A world and its first ``n`` appends."""
    w = world(name)
    for i in range(n):
        u, att = append(w, D[i])
        assert u.status == 'done' and att, (name, i, u.status, u.reason)
        w['steps'].append(att)
    return w


def files(top):
    """{relative path: (size, mtime_ns, sha1)} of every file."""
    return {r: (st.st_size, st.st_mtime_ns, RR.file_sha1(os.path.join(top, r))) for r, st in AF.files_below(top)[0].items()}


def is_image(rel):
    return rel.startswith(tuple(s + '/' for s in SUBS))


def refusal(kinds, fn, *a, **kw):
    try:
        r = fn(*a, **kw)
    except kinds as e:
        return str(e)
    raise AssertionError(f'{getattr(fn, "__name__", fn)} did not refuse: {r!r}')


@contextlib.contextmanager
def changed(path, data=None, gone=False):
    """The file (or, gone, the file or directory moved away) as given inside the block, and as it was after it."""
    side = path + '.kept_by_the_test'
    if os.path.lexists(path):
        os.rename(path, side)
    if data is not None:
        put(path, data)
    try:
        yield
    finally:
        if os.path.lexists(path):
            shutil.rmtree(path) if os.path.isdir(path) and not os.path.islink(path) else os.remove(path)
        if os.path.lexists(side):
            os.rename(side, path)


# ---- links ------------------------------------------------------------------------------------------------------------------
def test_the_first_append_on_an_adoption_copies_everything():
    w = chain('first', 1)
    s1 = w['steps'][0]
    assert not TA.inodes(s1) & TA.inodes(w['arch']), 'an append on an archived attempt linked its files'
    assert not os.path.exists(os.path.join(s1, AF.LINKS_RECORD))
    assert all(st.st_nlink == 1 for st in AF.files_below(s1)[0].values())


def test_the_second_append_links_what_it_carried_over_and_nothing_else():
    w = chain('second', 1)
    s1 = w['steps'][0]
    before = files(s1)
    u, s2 = append(w, D[1])
    assert u.status == 'done', u.reason
    assert files(s1) == before, 'the base changed'
    staged = u.meta['attempt_staged']
    a, b, st = AF.files_below(s1)[0], AF.files_below(s2)[0], AF.files_below(staged)[0]
    rec = json.load(open(os.path.join(s2, AF.LINKS_RECORD)))
    images1 = {r for r in a if is_image(r)}
    assert len(images1) >= 9 and all(any(r.startswith(s) for r in images1) for s in SUBS), images1
    assert {r for r in b if r in a and b[r].st_ino == a[r].st_ino} == images1 == set(rec['linked']), rec
    new = {r for r in b if is_image(r)} - images1
    assert len(new) == 3 and all(b[r].st_nlink == 1 for r in new) and rec['copied'] == {'new in this attempt': 3}, (new, rec)
    out = {r for r in b if not is_image(r)}
    assert all(b[r].st_nlink == 1 for r in out), 'a file outside the image subtrees has a second name'
    # byte for byte the staged attempt (what the content tests read); links.json is the publish's own
    named = {r for r in b if r != AF.LINKS_RECORD}
    pub = files(s2)
    assert named == {r for r in st if not r.endswith('.lock') and r in b} and named, (named ^ set(st))
    assert all(pub[r][0] == st[r].st_size and pub[r][2] == RR.file_sha1(os.path.join(staged, r)) for r in named)
    assert (rec['base'], rec['attempt']) == (os.path.basename(s1), os.path.basename(s2)), rec
    ok, n, why = AF.links_test(os.path.join(s2, AF.LINKS_RECORD), base=s1)
    assert ok and n == len(images1), why
    assert u.meta['links'] == dict(base=s1, linked=len(images1), copied=rec['copied']), u.meta['links']
    assert any(o['class'] == 'attempt_links' and o['path'] == os.path.join(s2, AF.LINKS_RECORD) for o in u.outputs)
    assert any(t['name'].endswith('attempt_links') and t['passed'] for t in u.tests), [t['name'] for t in u.tests]
    u3, s3 = append(w, D[2])                                 # a third name of the same inodes
    assert not os.path.exists(os.path.join(u3.meta['attempt_staged'], AF.LINKS_RECORD)), 'the base\'s links.json was carried'
    assert u3.status == 'done' and all(os.lstat(os.path.join(s3, r)).st_ino == a[r].st_ino for r in images1)
    assert not json.load(open(os.path.join(s3, AF.LINKS_RECORD)))['attempt'] == os.path.basename(s2)
    print(f'      {len(images1)} image files linked, 3 copied (the new night\'s), {len(out)} other files copied', flush=True)


def test_a_file_that_changed_since_the_base_was_copied_is_copied():
    w = chain('changed', 1)
    s1 = w['steps'][0]
    rel = {k: f'{RUN}/sigstack/{CELL}_I_sigstack_{n}.fits' for k, n in (('staged', TA.D1), ('put_back', TA.D2))}
    cand = f'{RUN}/candidates/ID_{LST}_%s_{SCOPE}_0000/cutout.png'
    rel.update(base=cand % TA.D1, base_replaced=cand % TA.D2, mode=cand % D[0])
    b0 = files(s1)

    def during(att):                                         # while the engine runs
        with open(os.path.join(att, rel['staged']), 'ab') as fh:
            fh.write(b'more')
        p = os.path.join(att, rel['put_back'])               # rewritten with the size and the modification time put back
        st = os.stat(p)
        with open(p, 'r+b') as fh:
            fh.write(b'S')
        os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
        assert os.stat(p).st_size == st.st_size and os.stat(p).st_mtime_ns == st.st_mtime_ns
        p = os.path.join(s1, rel['base'])                    # the base's file rewritten, its modification time put back
        st = os.stat(p)
        with open(p, 'r+b') as fh:
            fh.write(b'B')
        os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
        p = os.path.join(s1, rel['base_replaced'])           # another inode under its name
        shutil.copy2(p, p + '.new')
        os.replace(p + '.new', p)
        os.chmod(os.path.join(s1, rel['mode']), 0o600)       # (its change time moves too)
    S['during'] = during
    try:
        u, s2 = append(w, D[1])
    finally:
        S['during'] = None
    assert u.status == 'done', u.reason
    rec = json.load(open(os.path.join(s2, AF.LINKS_RECORD)))
    assert not set(rel.values()) & set(rec['linked']), 'a changed file was linked'
    assert rec['copied'] == {'new in this attempt': 3, 'changed since the base was copied': 2,
                             'the base\'s file changed since': 3}, rec['copied']
    for k, r in rel.items():
        st = os.lstat(os.path.join(s2, r))
        assert st.st_nlink == 1 and RR.file_sha1(os.path.join(s2, r)) == RR.file_sha1(
            os.path.join(u.meta['attempt_staged'], r)), k
    assert RR.file_sha1(os.path.join(s2, rel['base'])) == b0[rel['base']][2], 'the base\'s changed bytes were published'


def test_what_the_file_system_does_not_link_is_copied():
    w = chain('nolink', 1)
    s1, real = w['steps'][0], os.link

    def refuse(src, dst, **kw):
        if 'sigstack' in src:
            raise OSError(18, 'Invalid cross-device link')
        return real(src, dst, **kw)
    os.link = refuse
    try:
        u, s2 = append(w, D[1])
    finally:
        os.link = real
    rec = json.load(open(os.path.join(s2, AF.LINKS_RECORD)))
    n = sum('/sigstack/' in r for r in AF.files_below(s1)[0])
    assert u.status == 'done' and rec['copied'] == {'new in this attempt': 3, 'link refused: EXDEV': n} and n == 4, rec['copied']
    assert not any('sigstack' in r for r in rec['linked']) and rec['linked']
    p = os.path.join(s2, f'{RUN}/sigstack')                  # a base's file of a mode the place would not take: a copy
    os.chmod(os.path.join(p, f'{CELL}_I_sigstack.fits'), 0o600)
    u, s3 = append(w, D[2])
    rec = json.load(open(os.path.join(s3, AF.LINKS_RECORD)))
    assert [k for k in rec['copied'] if 'mode 600' in k and 'a new file there takes' in k], rec['copied']
    assert os.lstat(os.path.join(s3, f'{RUN}/sigstack/{CELL}_I_sigstack.fits')).st_mode & 0o777 != 0o600


def test_a_short_staged_copy_refuses():
    w = chain('short', 1)
    real = shutil.copytree

    def short(src, dst, *a, **kw):
        r = real(src, dst, *a, **kw)
        p = glob.glob(os.path.join(dst, RUN, 'candidates', '*', 'cutout.png'))
        if p:
            st = os.stat(p[0])
            os.truncate(p[0], 7)
            os.utime(p[0], ns=(st.st_atime_ns, st.st_mtime_ns))
        return r
    shutil.copytree = short
    calls = S['calls']
    try:
        u, att = append(w, D[1])
    finally:
        shutil.copytree = real
    assert u.status == 'refused' and 'cutout.png (7 bytes' in u.reason and 'neither searched beside nor published' in u.reason, \
        (u.status, u.reason)
    assert S['calls'] == calls and att is None and len(os.listdir(os.path.join(w['out'], 'attempts'))) == 1


def test_only_the_image_subtrees_are_linked():
    w = chain('allow', 1)
    s1 = w['steps'][0]
    staged, part = os.path.join(w['root'], 'staged'), os.path.join(w['root'], 'part')
    shutil.copytree(s1, staged)
    c = AF.carried(s1, staged, LABEL, 'I')
    assert set(c['files']) == {r for r in AF.files_below(s1)[0] if is_image(r)}
    # even a file listed as carried is not linked outside the three subtrees
    for r in (f'{RUN}/{GP.FILE}', f'{RUN}/v_deep_ledger.csv', f'{RUN}/refusals/{CELL}_beam_excluded.csv', f'{CELL}.log',
              RR.RULES_RECORD, RR.ADOPTION_RECORD):
        c['files'][r] = (AF._four(os.lstat(os.path.join(staged, r))), AF._four(os.lstat(os.path.join(s1, r))))
    k = AF.Links(staged, part, c)
    n = 0
    for r in sorted(c['files']):
        os.makedirs(os.path.dirname(os.path.join(part, r)), exist_ok=True)
        got = k.place(os.path.join(staged, r), os.path.join(part, r))
        assert got == is_image(r) == os.path.lexists(os.path.join(part, r)), r
        n += got
    assert n == len(k.linked) and n + 6 == len(c['files'])
    # and a Stokes V attempt's own frames, never the Stokes I ones
    assert ATT.image_subtrees(LABEL, 'I') == SUBS and ATT.image_subtrees(LABEL, 'V') == SUBS[:2] + (f'Run_{LABEL}/vresid',)


def test_links_test_fails_on_what_is_not_as_recorded():
    w = chain('linkstest', 2)
    s1, s2 = w['steps']
    p = os.path.join(s2, AF.LINKS_RECORD)
    rec = json.load(open(p))
    r = sorted(rec['linked'])[0]
    f = os.path.join(s2, r)

    def no(needle, base=s1, publishing=False):
        ok, _n, why = AF.links_test(p, base=base, publishing=publishing)
        assert not ok and needle in why, (needle, ok, why)
    assert AF.links_test(p, base=s1)[0]
    st = os.lstat(f)
    with changed(f, open(f, 'rb').read()):                   # the same bytes in another inode: not the file the record names
        no(f'{r}: inode, size, time')
        os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))     # nor with the modification time put back
        no(f'{r}: inode, size, time')
    with changed(f, gone=True):
        no(f'{r}: FileNotFoundError')
    b = os.path.join(s1, r)                                  # the base's name is another file now
    with changed(b, open(b, 'rb').read()):
        no(f'{r}: not the file {os.path.basename(s1)} holds')
    no('names the base', base=s2)
    for bad, needle in ((dict(rec, linked=dict(rec['linked'], **{f'{RUN}/{GP.FILE}': [1, 2, 3]})), 'outside the image subtrees'),
                        (dict(rec, linked={r: [rec['linked'][r][0], 1, rec['linked'][r][2]]}), 'recorded'),
                        (dict(rec, linked={SUBS[1] + '/../v_deep_ledger.csv': [1, 2, 3]}), 'outside the image subtrees'),
                        (dict(rec, attempt=os.path.basename(s1)), 'the record is of'), (dict(rec, version=9), 'cannot be read'),
                        ({'version': 1}, 'cannot be read'), (dict(rec, base='../x'), 'cannot be read')):
        with changed(p, json.dumps(bad).encode()):
            no(needle)
    assert AF.links_test(p, base=s1, publishing=True)[0]
    side = os.path.join(w['root'], 'second_name')            # a table with a second name: refused before a publish
    os.link(os.path.join(s2, f'{RUN}/{GP.FILE}'), side)
    no(f'{RUN}/{GP.FILE}: a second name', publishing=True)
    os.remove(side)
    with changed(s1, gone=True):                             # the base gone: the record alone is compared
        ok, _n, why = AF.links_test(p, base=s1)
        assert ok and 'are gone' in why, why
        with changed(f, open(f, 'rb').read()):
            no(f'{r}: inode, size, time')
    assert AF.links_test(p, base=s1)[0]


def test_a_publish_whose_links_are_not_as_recorded_publishes_nothing():
    w = chain('publish', 1)
    s1 = w['steps'][0]
    before, reg = files(s1), open(os.path.join(w['out'], 'published_I.csv')).read()
    real = AF.Links.write

    def swap(self, name):                                    # a linked file replaced by another before the test
        p = real(self, name)
        q = os.path.join(self.part, sorted(self.linked)[0])
        b = open(q, 'rb').read()
        os.remove(q)
        put(q, b)
        return p
    AF.Links.write = swap
    try:
        u, att = append(w, D[1])
    finally:
        AF.Links.write = real
    assert u.status == 'refused' and 'the attempt is not published' in u.reason and AF.LINKS_RECORD in u.reason, (u.status, u.reason)
    assert att is None and os.listdir(os.path.join(w['out'], 'attempts')) == [os.path.basename(s1)]
    assert files(s1) == before and open(os.path.join(w['out'], 'published_I.csv')).read() == reg
    u, att = append(w, D[1])                                 # and the next run publishes it
    assert u.status == 'done' and att


# ---- removal ----------------------------------------------------------------------------------------------------------------
def test_the_third_append_prunes_the_first_step_only():
    w = chain('prune', 2)
    s1, s2 = w['steps']
    assert not ATT.pruned(s1), 'two attempts: there is no third'
    b1, b2, arch = files(s1), files(s2), files(w['arch'])
    u, s3 = append(w, D[2])
    assert u.status == 'done', u.reason
    assert files(s2) == b2 and files(w['arch']) == arch, 'the rollback or the archived attempt changed'
    after = files(s1)
    m = json.load(open(os.path.join(s1, ATT.PRUNED)))
    assert {r: v for r, v in after.items() if r != ATT.PRUNED} == {r: v for r, v in b1.items() if not is_image(r)}
    assert not any(os.path.lexists(os.path.join(s1, s)) for s in SUBS)
    n = sum(is_image(r) for r in b1)
    assert m['state'] == 'done' and (m['successor'], m['rollback'], m['current']) == tuple(
        os.path.basename(x) for x in (s2, s2, s3)), m
    assert set(m['removed']) == set(SUBS) and sum(v['files'] for v in m['removed'].values()) == n, m['removed']
    assert m['kept'] == {r: [v[0], v[1]] for r, v in b1.items() if not is_image(r)} and m['by'] == u.run.run_id and m['utc']
    p, = u.meta['pruned']
    assert p['attempt'] == os.path.basename(s1) and p['pruned'] and p['files'] == n and 'why' not in p, p
    rec = record.load_record(w['out'], 'search', f'{CELL}_I_{D[2]}')
    assert rec['status'] == 'done' and rec['meta']['pruned'] == u.meta['pruned'] and rec['meta']['base_attempt'] == s2
    ok, _n, why = AF.links_test(os.path.join(s2, AF.LINKS_RECORD), base=s1)      # the rollback's record, its base pruned
    assert ok and 'are gone' in why, why
    u4, s4 = append(w, D[3])                                 # the next one prunes the second step, and leaves the first
    m1 = open(os.path.join(s1, ATT.PRUNED)).read()
    assert [(x['attempt'], x['pruned']) for x in u4.meta['pruned']] == [(os.path.basename(s2), True)], u4.meta['pruned']
    assert json.loads(m1) == m and not ATT.pruned(s3) and not ATT.pruned(s4)
    assert AF.links_test(os.path.join(s2, AF.LINKS_RECORD), base=s1)[0]          # its own images gone: said, not failed
    assert all(os.path.exists(os.path.join(s4, r)) for r in b1 if is_image(r)), 'the current attempt lost a carried file'
    print(f'      {os.path.basename(s1)}: {n} image files removed, {len(after) - 1} files kept', flush=True)


def _kept(w, night, needle, first=None):
    """One append in the state the caller made: it is done, the first step stays whole, and its record says why (needle)."""
    s1 = first or w['steps'][0]
    b = files(s1)
    u, att = append(w, night)
    assert u.status == 'done' and att, (needle, u.status, u.reason)
    got = [x for x in u.meta['pruned'] if x['attempt'] == os.path.basename(s1)]
    assert len(got) == 1 and not got[0]['pruned'] and needle in got[0]['why'], (needle, u.meta['pruned'])
    assert files(s1) == b, f'{needle}: the attempt changed'
    rec = record.load_record(w['out'], 'search', u.name)
    assert rec['status'] == 'done' and rec['meta']['pruned'] == u.meta['pruned']
    return u, att


def test_each_condition_alone_keeps_the_attempt():
    """One chain; each condition is judged by attempt_files.prune on the same register, made to hold and undone in turn; the
    last call, with none, removes the images. test_the_append_stands_when_nothing_is_pruned: three of them through the append."""
    w = chain('why', 2)
    real = AF.prune
    AF.prune = lambda *a, **k: []                            # the third append, its removal left to this test
    try:
        u, s3 = append(w, D[2])
    finally:
        AF.prune = real
    s1, s2 = w['steps']
    n1 = os.path.basename(s1)
    b = {s: files(s) for s in (s1, s2, s3)}
    reg = os.path.join(w['out'], 'published_I.csv')

    def prune(current=s3, hold=w['hold']):
        return AF.prune(w['out'], reg, LABEL, CELL, 'I', os.path.basename(current), LST, hold,
                        lambda a: DS._nights(a, LABEL, 'I'), by='test')

    def keeps(needle, **kw):
        r, = prune(**kw)
        assert r['attempt'] == n1 and not r['pruned'] and needle in r['why'], (needle, r)
        assert not os.path.lexists(os.path.join(s1, ATT.PRUNED)), needle

    def json_with(path, **kw):
        return json.dumps(dict(json.load(open(path)), **kw)).encode()
    held = open(w['hold'], 'rb').read()
    with changed(w['hold'], held + f'{n1}   # the reference of a comparison\n'.encode()):
        keeps('named in the hold file')
    with changed(w['hold'], gone=True):
        keeps('nothing is removed without it')
    with changed(w['hold'], held + b'10h_Red_I_2026110\n'):
        keeps('is not an attempt\'s name')
    keeps('nothing is removed without it', hold=os.path.join(w['root'], 'no_such_file'))
    keeps('not the one just published', current=s2)
    adoption, table = 'adoption.json', f'{RUN}/v_deep_images.csv'
    for x in (s1, s2, s3):
        for f in (adoption, table):
            with changed(os.path.join(x, f), b''):
                keeps(f'{os.path.basename(x)} lacks')
            with changed(os.path.join(x, f), gone=True):
                keeps(f'{os.path.basename(x)} lacks')
    for x in (s1, s2, s3):
        p = os.path.join(x, adoption)
        with changed(p, json_with(p, archived_attempt=s1)):
            keeps(f'the archived attempt {os.path.basename(x)} was adopted from')
    with changed(os.path.join(S['ADOPT'], n1), b'an overlay'):
        keeps('an adoption overlay names it')
    prod = os.path.join(w['ops'], 'published_I.csv')
    with changed(prod, open(prod, 'rb').read() + f'{CELL},chainnode,{n1.rsplit("_", 1)[1]}\n'.encode()):
        keeps('the current attempt of the production register')
    r1, r2, r3 = (os.path.join(w['out'], '_records', 'search', f'{CELL}_I_{d}.json') for d in D[:3])
    with changed(r1, gone=True):
        keeps('no done record of an append')
    with changed(r1, json_with(r1, status='refused')):
        keeps('no done record of an append')
    with changed(r1, json_with(r1, meta=dict(json.load(open(r1))['meta'], mode='bulk'))):
        keeps('no done record of an append')
    other = os.path.join(os.path.dirname(r1), f'{CELL}_I_{D[4]}.json')
    redo = f'{CELL}_I_20261231T000000'                       # another attempt made from it, by the record's base or inputs
    m2 = json.load(open(r2))
    with changed(other, json_with(r2, meta=dict(m2['meta'], attempt=os.path.join(w['out'], 'attempts', redo)))):
        keeps(f'names it as the base of {redo}')
    old = dict(m2['meta'], attempt=os.path.join(w['out'], 'attempts', redo))
    old.pop('base_attempt')
    with changed(other, json_with(r2, meta=old, inputs={os.path.join(s1, table): {}})):
        keeps(f'names it as the base of {redo}')
    with changed(r3, b'{ "status": "done", "meta": ' + n1.encode()):     # a record that names it and cannot be read
        keeps('JSONDecodeError')
    for x, words in ((s2, [3, 3, 5]), (s3, [3, 4, 4])):
        p = os.path.join(x, table)
        rows = [r for r in csv.reader(open(p, newline='')) if r[3] != (D[0] if x == s2 else D[1])]
        with changed(p, '\n'.join(','.join(r) for r in rows).encode()):
            keeps(f'does not hold every night of it ({words} nights)')
    img = f'{RUN}/sigstack/{CELL}_I_sigstack_{D[0]}.fits'
    with changed(os.path.join(s2, img), gone=True):
        keeps('image files are not in the rollback')
    lk = os.path.join(w['served'], 'iresid', CELL)
    os.makedirs(os.path.dirname(lk))
    with _link(os.path.join(s1, SUBS[2], CELL), lk):
        keeps(f'served from it: {lk}')
    with _link(os.path.join(s3, SUBS[2], CELL), lk):         # (the current attempt served: no reason to keep the first)
        c = AF.serving_links(w['served'], LST, CELL, 'I', LABEL, CFG.catalog_incremental.DEEP_NIGHT_DIR, '_side/night_view')
        assert set(c) == {os.path.basename(s3)}, c
    lk = os.path.join(w['served'], 'sigstack', f'{CELL}_I_sigstack.fits')
    os.makedirs(os.path.dirname(lk))
    with _link(os.path.join(s1, RUN, 'sigstack', f'{CELL}_I_sigstack.fits'), lk):
        keeps(f'served from it: {lk}')
    nd = CFG.catalog_incremental.DEEP_NIGHT_DIR.format(frozen=w['served'], lst=LST, night=D[0])
    lk = os.path.join(nd, 'iresid', CELL)
    os.makedirs(os.path.dirname(lk))
    with _link(os.path.join(s1, SUBS[2], CELL), lk):
        keeps(f'served from it: {lk}')
    view = os.path.join(nd, '_side/night_view', f'{LABEL.lower()}_collect_chainnode', 'attempts', n1)
    os.makedirs(view)
    keeps(f'served from it: {view}')
    shutil.rmtree(nd)
    from exopipe.phase3.lib.serve import versions
    v = os.path.join(versions.root_of(w['served']), '20261201T000000Z', f'Run_{LABEL}', 'iresid', CELL)   # another version
    os.makedirs(os.path.dirname(v))
    with _link(os.path.join(s1, SUBS[2], CELL), v):
        keeps(f'served from it: {v}')
    with changed(w['served'], gone=True):
        keeps('is not on this host')
    lines = open(reg).read().splitlines()
    with changed(reg, ('\n'.join([lines[0]] + lines) + '\n').encode()):     # its row twice: the third newest is still s1
        keeps('names it more than once')
    with changed(s1, gone=True):
        os.symlink(s1 + '.kept_by_the_test', s1)
        keeps('not a plain directory')
    drop = n1 + 'stdrop'
    with changed(reg, ('\n'.join([lines[0] + 'stdrop'] + lines[1:]) + '\n').encode()), \
            _link(s1, os.path.join(w['out'], 'attempts', drop)):
        r, = prune()
        assert r['attempt'] == drop and 'not a search\'s own attempt name' in r['why'], r
    assert {s: files(s) for s in b} == b, 'a test changed an attempt'
    r, = prune()                                             # none of them: it goes
    assert r['pruned'] and ATT.pruned(s1)['state'] == 'done' and prune() == [], r


@contextlib.contextmanager
def _link(target, path):
    os.symlink(target, path)
    try:
        yield
    finally:
        os.remove(path)


def test_the_append_stands_when_nothing_is_pruned():
    w = chain('stands', 2)
    s1 = os.path.basename(w['steps'][0])
    put(w['hold'], f'{s1}\n'.encode())
    _u, s3 = _kept(w, D[2], 'named in the hold file')
    os.remove(w['hold'])
    _kept(w, D[3], 'nothing is removed without it', first=w['steps'][1])         # the third newest is the second step now
    put(w['hold'], b'')
    real = AF.remove

    def fails(top, *a, **k):
        raise OSError(5, 'Input/output error')
    AF.remove = fails
    try:
        _kept(w, D[4], 'OSError: [Errno 5] Input/output error', first=s3)
    finally:
        AF.remove = real


def test_a_removal_that_stopped_is_finished_by_the_next_append():
    w = chain('stopped', 2)
    s1, s2 = w['steps']
    n = sum(is_image(r) for r in AF.files_below(s1)[0])
    real, seen = shutil.rmtree, []

    def rmtree(p, *a, **k):
        if p.endswith('/sigstack') and p.startswith(w['out']):
            seen.append(p)
            raise OSError(5, 'Input/output error')
        return real(p, *a, **k)
    AF.shutil.rmtree = rmtree
    try:
        u, s3 = append(w, D[2])
    finally:
        AF.shutil.rmtree = real
    p, = u.meta['pruned']
    assert u.status == 'done' and seen and not p['pruned'] and 'Input/output' in p['why'], (u.status, p)
    m = json.load(open(os.path.join(s1, ATT.PRUNED)))
    assert m['state'] == 'started' and set(m['removed']) == set(SUBS) and ATT.pruned(s1)['state'] == 'started'
    assert not os.path.exists(os.path.join(s1, SUBS[0])) and os.path.isdir(os.path.join(s1, SUBS[1]))
    assert ATT.PRUNED in ATT.pruned_words(s1) and 'started' in ATT.pruned_words(s1)
    u, s4 = append(w, D[3])
    got = {x['attempt']: x['pruned'] for x in u.meta['pruned']}
    assert got == {os.path.basename(s1): True, os.path.basename(s2): True}, u.meta['pruned']
    m2 = json.load(open(os.path.join(s1, ATT.PRUNED)))
    assert m2['state'] == 'done' and m2['utc'] == m['utc'] and m2['resumed'] and m2['removed'] == m['removed']
    assert sum(v['files'] for v in m2['removed'].values()) == n and not any(os.path.lexists(os.path.join(s1, s)) for s in SUBS)


def test_a_removal_that_touched_another_file_is_not_called_done():
    w = chain('touched', 2)
    s1 = w['steps'][0]
    real = shutil.rmtree

    def rmtree(p, *a, **k):
        if p == os.path.join(s1, SUBS[0]):
            os.utime(os.path.join(s1, RUN, 'v_deep_ledger.csv'))
        return real(p, *a, **k)
    AF.shutil.rmtree = rmtree
    try:
        u, _s3 = append(w, D[2])
    finally:
        AF.shutil.rmtree = real
    p, = u.meta['pruned']
    assert u.status == 'done' and not p['pruned'] and '1 of ' in p['why'] and 'kept files changed' in p['why'], p
    assert json.load(open(os.path.join(s1, ATT.PRUNED)))['state'] == 'started'


def test_when_no_removal_is_tried():
    w = chain('nottried', 2)
    b = files(w['steps'][0])
    CFG.search_run.PRUNE_SUPERSEDED = False
    try:
        u, _a = append(w, D[2])
    finally:
        CFG.search_run.PRUNE_SUPERSEDED = True
    assert u.status == 'done' and 'pruned' not in u.meta and files(w['steps'][0]) == b
    S['fail_test'] = True                                    # an append one of whose content tests failed
    try:
        u, _a = append(w, D[3])
    finally:
        S['fail_test'] = False
    assert [(x['pruned'], 'content test of this append failed' in x['why']) for x in u.meta['pruned']] == [(False, True)], u.meta
    assert files(w['steps'][0]) == b and not ATT.pruned(w['steps'][1])
    calls, real = [], AF.prune
    AF.prune = lambda *a, **k: calls.append(a) or []
    try:
        for mode, rebase in (('bulk', None), ('incremental', {'register': 'x'}), ('incremental', None)):
            it = DS.Item(CELL, 'I', mode, dates=[D[0]])
            it.rebase = rebase
            DS.prune_superseded(S['run'].unit(f'x_{mode}_{bool(rebase)}'), it, dict(out=w['out']), LABEL, w['steps'][1], 'reg')
            assert len(calls) == int(mode == 'incremental' and rebase is None), (mode, rebase, calls)
    finally:
        AF.prune = real


# ---- the readers of an older attempt ------------------------------------------------------------------------------------------
@contextlib.contextmanager
def marker_gone(att):
    """As the 958 attempts of the one-off removal of 2026-12-22: the image files gone, no PRUNED.json."""
    with changed(os.path.join(att, ATT.PRUNED), gone=True):
        assert ATT.pruned(att)['state'] == 'unmarked', ATT.pruned(att)
        yield


def test_the_readers_that_need_the_image_files_refuse():
    w = chain('readers', 3)
    s1, s2, s3 = w['steps']
    assert ATT.pruned(s1) and not ATT.pruned(s2) and not ATT.pruned(s3) and not ATT.pruned(w['arch'])
    ctx = dict(S['ctx'], out=w['out'], dry_run=False, keep_work=True, roots={CELL: os.path.join(S['W'], 'coadd')})
    pre = S['real_preflight']
    inputs = _cell_inputs(os.path.join(ctx['roots'][CELL], CELL), D[4])
    calls = [('an append', Refusal, lambda: _with_inputs(pre, DS.Item(CELL, 'I', 'incremental', dates=[D[4]], base=s1), ctx)),
             ('a replay', Refusal, lambda: pre(DS.Item(CELL, 'I', 'replay', base=s1), ctx)),
             ('the night view', Refusal, lambda: _hour_attempts(s1)),
             ('frames --deep-adopt', Refusal, lambda: _adopt_unit(s1))]
    for how, needle in ((contextlib.nullcontext(), ATT.PRUNED), (marker_gone(s1), 'holds no image files (none of')):
        with how:
            for name, kind, fn in calls:
                why = refusal(kind, fn)
                assert needle in why and os.path.basename(s1) in why, (name, why)
    # (the same append onto the current attempt passes that point: a later gate, the fixture's size rule, refuses it)
    why = refusal(Refusal, _with_inputs, pre, DS.Item(CELL, 'I', 'incremental', dates=[D[4]], base='published'), ctx)
    assert f'{os.path.basename(s3)} was searched under the size rule' in why and os.path.exists(inputs), why
    got = _hour_attempts(s3)
    assert [a['dir'] for a in got] == [s3] and got[0]['cell'] == CELL and got[0]['node'] == 'chainnode', got
    # the chain with a pruned step is read as before; an adopted base without its images refuses
    c = DS.rebase_chain(CELL, 'I', w['out'], LABEL)
    assert c['groups'] == [[D[0]], [D[1]], [D[2]]] and c['chain'] == w['steps'] and c['base'] == w['arch'], c
    with contextlib.ExitStack() as es:
        for s in SUBS:
            es.enter_context(changed(os.path.join(w['arch'], s), gone=True))
            os.rename(os.path.join(w['arch'], s) + '.kept_by_the_test', os.path.join(w['arch'], s.replace('/', '_') + '.kept'))
            es.callback(os.rename, os.path.join(w['arch'], s.replace('/', '_') + '.kept'),
                        os.path.join(w['arch'], s) + '.kept_by_the_test')
        why = refusal(Refusal, DS.rebase_chain, CELL, 'I', w['out'], LABEL)
        assert 'the adopted base' in why and 'holds no image files' in why, why


def _hour_attempts(att):
    """The attempts a per-hour catalog's night view is built from, the register's current attempt being att."""
    real = DC.DeepRun.published_by_resolver
    DC.DeepRun.published_by_resolver = lambda self: ({'I': {CELL: ('chainnode', os.path.basename(att).rsplit('_', 1)[1], att)}}, [])
    try:
        return INC.hour_attempts(LABEL, LST, CFG)
    finally:
        DC.DeepRun.published_by_resolver = real


def _cell_inputs(base, night):
    """The cell's co-add folder as far as the real preflight of an append reads it: the masters' COADDOP card, the gate tables, one
    epoch product."""
    from astropy.io import fits
    for n in (f'I_deep_Taper_R075_{SCOPE}.fits', f'V_deep_Taper_R0_{SCOPE}.fits'):
        p = os.path.join(base, 'coadd_final', n)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        fits.PrimaryHDU(header=fits.Header([('COADDOP', CFG.search_inputs.MASTER_GEN)])).writeto(p, overwrite=True)
    for n in ('residuals_provisional.csv', 'coadd_final/night_image_gate.csv', 'coadd_final/epoch_gate.csv'):
        put(os.path.join(base, n), b'x\n')
    return put(os.path.join(base, 'subtracted', f'{night}_I_sub_{SCOPE}.fits'), b'')


def _with_inputs(pre, item, ctx):
    """The real preflight with the membership gate and the dates of the epoch products given (they read real masters)."""
    from exopipe.phase3.lib.masters import membership as MB
    from exopipe.phase3.lib.search import admitted as ADS
    saved = ADS.verify_master, MB.verify_products, DS.subtracted_dates
    ADS.verify_master, MB.verify_products = (lambda *a, **k: ([], [])), (lambda *a, **k: [])
    DS.subtracted_dates = lambda *a: list(item.dates)
    try:
        return pre(item, ctx)
    finally:
        ADS.verify_master, MB.verify_products, DS.subtracted_dates = saved


def _adopt_unit(d):
    """frames.deep_step._adopt_unit of the attempt ``d``: raises what its unit recorded."""
    run = record.Run('frames', ['test'], os.path.join(S['world']['root'], 'frames_out'), CFG)
    FD._adopt_unit(types.SimpleNamespace(run=run, args=None), d)
    u = run.units[-1]
    if u.status == 'refused':
        raise Refusal(u.reason)
    return u.status


def test_resume_and_stale_read_a_pruned_attempt():
    w = chain('resume', 3)
    s1, s2, s3 = w['steps']
    p = os.path.join(w['out'], '_records', 'search', f'{CELL}_I_{D[0]}.json')
    before = open(p).read()
    for how in (contextlib.nullcontext(), marker_gone(s1)):
        with how:
            calls = S['calls']
            u, _a = append(w, D[0], resume=True)
            assert u.status == 'skipped-valid' and 'done by' in u.reason and S['calls'] == calls, (u.status, u.reason)
            assert open(p).read() == before, 'the done record was written over'
    it = DS.Item(CELL, 'I', 'incremental', dates=[D[0]])
    assert DS.pruned_stands(it, w['out'], LABEL)
    assert DS.pruned_stands(DS.Item(CELL, 'I', 'incremental', dates=[D[2]]), w['out'], LABEL) is None      # not pruned
    assert DS.pruned_stands(DS.Item(CELL, 'I', 'bulk'), w['out'], LABEL) is None
    with changed(p, json.dumps(dict(json.loads(before), status='refused')).encode()):
        assert DS.pruned_stands(it, w['out'], LABEL) is None
    t = os.path.join(s3, RUN, 'v_deep_images.csv')           # the current attempt lacks the night
    rows = [r for r in csv.reader(open(t, newline='')) if r[3] != D[0]]
    with changed(t, '\n'.join(','.join(r) for r in rows).encode()):
        assert DS.pruned_stands(it, w['out'], LABEL) is None
    # status --stale: the outputs under the subtrees PRUNED.json names are gone by rule; without it they are missing
    rec = json.loads(before)
    img = [o['path'] for o in rec['outputs'] if not os.path.exists(o['path'])]
    assert img and all(ATT.removed_by_rule(x) for x in img), img[:2]

    def missing():
        return [x for x in SS.record_staleness(rec, None)[0] if x.startswith('output missing')]
    assert missing() == [], missing()
    with marker_gone(s1):
        assert missing() == [f'output missing: {img[0]}'], missing()
    with changed(os.path.join(s1, RUN, 'v_deep_ledger.csv'), gone=True):         # a record lost is reported, marker or not
        assert len(missing()) == 1 and 'v_deep_ledger.csv' in missing()[0], missing()
    assert not ATT.removed_by_rule(os.path.join(s3, img[0].split(os.path.basename(s1) + '/')[1]))
    assert not ATT.removed_by_rule(os.path.join(s1, RUN, 'v_deep_ledger.csv')) and not ATT.removed_by_rule('/x/y.fits')


def test_pruned_reads_the_marker_and_the_content():
    w = chain('content', 1)
    s1 = w['steps'][0]
    assert ATT.pruned(s1) is None and ATT.pruned_words(s1) == '' and ATT.pruned('/no/such') is None
    m = put(os.path.join(s1, ATT.PRUNED), b'not json')
    assert ATT.pruned(s1)['state'] == 'unreadable' and 'unreadable' in ATT.pruned_words(s1)
    os.remove(m)
    for s in SUBS:
        shutil.rmtree(os.path.join(s1, s))
    assert ATT.pruned(s1)['state'] == 'unmarked'
    t = os.path.join(s1, RUN, 'v_deep_images.csv')           # no night of its Stokes was searched: nothing to have lost
    rows = list(csv.DictReader(open(t, newline='')))
    for k in ('n_raw_floor', 'n_ident5'):
        assert k in rows[0], rows[0]
    out = [dict(r, n_raw_floor='0', n_ident5='0') for r in rows]
    with changed(t, ('\n'.join([','.join(rows[0])] + [','.join(r.values()) for r in out]) + '\n').encode()):
        assert ATT.pruned(s1) is None
    os.makedirs(os.path.join(s1, SUBS[2], CELL))
    assert ATT.pruned(s1) is None


# ---- core/placement ---------------------------------------------------------------------------------------------------------
def test_placement_link():
    d = os.path.join(S['W'], 'placement')
    a = put(os.path.join(d, 'a', 'f'), b'abc')
    os.makedirs(os.path.join(d, 'b'))
    b = os.path.join(d, 'b', 'f')
    assert PL.link(a, b) == '' and os.path.samefile(a, b) and os.stat(a).st_nlink == 2
    assert PL.link(a, b) == 'the destination exists'
    s = os.path.join(d, 'a', 's')
    os.symlink(a, s)
    assert PL.link(s, os.path.join(d, 'b', 's')) == 'not a regular file' and not os.path.lexists(os.path.join(d, 'b', 's'))
    c = put(os.path.join(d, 'a', 'c'), b'c')
    os.chmod(c, 0o600)
    why = PL.link(c, os.path.join(d, 'b', 'c'))
    assert 'mode 600' in why and not os.path.lexists(os.path.join(d, 'b', 'c')), why
    real = os.link
    e = put(os.path.join(d, 'a', 'e'), b'e')

    def other(src, dst):                                     # a link call that leaves another file there
        shutil.copy2(src, dst)
    os.link = other
    try:
        why = refusal(PL.PlacementRefusal, PL.link, e, os.path.join(d, 'b', 'e'))
    finally:
        os.link = real
    assert 'is not its inode' in why and not os.path.lexists(os.path.join(d, 'b', 'e')), why

    def raced(src, dst):
        put(dst, b'theirs')
        raise FileExistsError(17, 'File exists')
    os.link = raced
    try:
        why = refusal(PL.PlacementRefusal, PL.link, e, os.path.join(d, 'b', 'r'))
    finally:
        os.link = real
    assert 'appeared while' in why and open(os.path.join(d, 'b', 'r')).read() == 'theirs', why
    # copy_tree: a file place_link placed is not copied; a failure later removes it with the rest, never its source
    t = os.path.join(d, 't')
    put(os.path.join(t, 'x', '1'), b'1')
    put(os.path.join(t, 'x', '2'), b'2')
    got = PL.copy_tree(t, os.path.join(d, 't1'), place_link=lambda p, q: p.endswith('/1') and PL.link(p, q) == '')
    assert list(got) == [os.path.join(d, 't1', 'x', '2')] and os.path.samefile(os.path.join(t, 'x', '1'), os.path.join(d, 't1', 'x', '1'))

    def fails(p, q):
        if p.endswith('/2'):
            raise PL.PlacementRefusal('the test')
        return PL.link(p, q) == ''
    refusal(PL.PlacementRefusal, PL.copy_tree, t, os.path.join(d, 't2'), place_link=fails)
    assert not os.path.lexists(os.path.join(d, 't2')) and open(os.path.join(t, 'x', '1')).read() == '1'
    os.makedirs(os.path.join(d, 't3', 'x'))                  # a merge into a directory that stays: the link made goes, its source stays
    refusal(PL.PlacementRefusal, PL.copy_tree, t, os.path.join(d, 't3'), merge=True, place_link=fails)
    assert os.listdir(os.path.join(d, 't3', 'x')) == [] and os.stat(os.path.join(t, 'x', '1')).st_nlink == 2      # (t1's)


TESTS = [test_the_first_append_on_an_adoption_copies_everything, test_the_second_append_links_what_it_carried_over_and_nothing_else,
         test_a_file_that_changed_since_the_base_was_copied_is_copied, test_what_the_file_system_does_not_link_is_copied,
         test_a_short_staged_copy_refuses, test_only_the_image_subtrees_are_linked, test_links_test_fails_on_what_is_not_as_recorded,
         test_a_publish_whose_links_are_not_as_recorded_publishes_nothing, test_the_third_append_prunes_the_first_step_only,
         test_each_condition_alone_keeps_the_attempt, test_the_append_stands_when_nothing_is_pruned,
         test_a_removal_that_stopped_is_finished_by_the_next_append, test_a_removal_that_touched_another_file_is_not_called_done,
         test_when_no_removal_is_tried, test_the_readers_that_need_the_image_files_refuse,
         test_resume_and_stale_read_a_pruned_attempt, test_pruned_reads_the_marker_and_the_content, test_placement_link]


def main():
    want = set(sys.argv[1:])
    run = [t for t in TESTS if not want or t.__name__ in want]
    assert not want - {t.__name__ for t in TESTS}, want - {t.__name__ for t in TESTS}
    W = os.path.realpath(tempfile.mkdtemp(prefix='exopipe3_attempt_files_', dir=os.environ.get('EXOPIPE3_TEST_SCRATCH') or None))
    S.update(W=W, ADOPT=os.path.join(W, 'adopt'), calls=0, units=[], during=None)
    S['ctx'] = dict(attempts=os.path.join(W, 'stage', 'attempts'), tmp=os.path.join(W, 'stage', 'tmp'),
                    flow_root=os.path.join(W, 'flow'), archive_root=os.path.join(W, 'archive_mirror'), label=LABEL,
                    out=os.path.join(W, 'out'), launch=(1795737600.0, '20261127'))
    for d in (S['ctx']['attempts'], S['ctx']['tmp'], S['ctx']['flow_root'], S['ADOPT']):
        os.makedirs(d)
    sr, pa = CFG.search_run, CFG.paths
    saved = (legacy.run, DS.engine_env, DS.engine_tmpdir, DS.preflight, DS.add_inputs, DS.stage_verify, DS.stage_fit,
             sr.COLLECT_ROOTS, sr.REGISTER, sr.PRUNE_SUPERSEDED, pa.PHASE3_ARCHIVE_ROOT, pa.OPS_ROOT, pa.TRANSIENTS_ROOT)
    S['real_preflight'] = DS.preflight
    legacy.run = engine
    DS.engine_env = lambda parent, attempt, *a, **k: {RR.RULES_ENV: CFG.search_detect.REMOVAL_RULES,
                                                      RR.ELEV_EPOCH_ENV: 'frame', 'P3_STAGING_ROOT': attempt,
                                                      RR.ELEV_FUNCTION_ENV: CFG.catalog_conform.DEEP_ELEV_FUNCTION}
    DS.engine_tmpdir = lambda root, tag: tempfile.mkdtemp(prefix='e3_', dir=W)
    DS.preflight, DS.stage_verify = preflight, verify
    DS.add_inputs = lambda u, item, f: None
    DS.stage_fit = lambda u, item, ctx, f, out_csv: None     # the fit stage, faked (None: no file)
    failed = 0
    try:
        CFG.authorize(out=W)
        CFG.set('search_run.ADOPT_ROOT', S['ADOPT'])
        pa.PHASE3_ARCHIVE_ROOT = os.path.join(W, 'archive_prod')
        S['run'] = record.Run('search', ['test'], os.path.join(W, 'run_out'), CFG, dry_run=True)
        for t in run:
            try:
                t()
                print(f'PASS  {t.__name__}', flush=True)
            except Exception as e:             # noqa: BLE001 (a failing test is reported, the others still run)
                failed += 1
                import traceback
                traceback.print_exc()
                print(f'FAIL  {t.__name__}: {type(e).__name__}: {e}', flush=True)
    finally:
        (legacy.run, DS.engine_env, DS.engine_tmpdir, DS.preflight, DS.add_inputs, DS.stage_verify, DS.stage_fit,
         sr.COLLECT_ROOTS, sr.REGISTER, sr.PRUNE_SUPERSEDED, pa.PHASE3_ARCHIVE_ROOT, pa.OPS_ROOT, pa.TRANSIENTS_ROOT) = saved
        CFG.reset()
        shutil.rmtree(W, ignore_errors=True)
    print(f'{len(run) - failed}/{len(run)} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
