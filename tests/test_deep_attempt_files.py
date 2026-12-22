#!/usr/bin/env python3
"""STANDING TEST - the files of a deep attempt that an append carries over (lib/search/attempt_files.py; data-free).

A per-hour append publishes a new attempt: the one that was current plus one night. The image files it carries over unchanged
are published as hard links to the base attempt's files; everything else is a copy. When it is published, registered and
recorded as done, the attempts older than the rollback lose their image files, and say so in PRUNED.json.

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
     subtrees or with '..', another base, the record of another attempt, an image file that is a hard link the record does not name,
     and - before the publish - a second name of a file outside the image subtrees; stage_publish then publishes nothing and removes
     <attempt>.part, as it does when links.json cannot be written (no space, quota);
  7. the third append prunes the first step only: its three subtrees go, every other file stays (size and modification time),
     PRUNED.json says what went and what superseded it; the current attempt and the rollback are byte-identical before and after;
     the record of the append names what was pruned, and was on disk as done before the first file went;
  8. each condition of attempt_files._why_kept keeps the attempt whole, alone, with its reason recorded, and the append stands: named
     in the hold file; no hold file, or one with a line that is no attempt's name; the archived attempt; an overlay of its name; the
     production register's current; a lacking or empty adoption.json or image table; no done append record of its own; a record of
     another attempt that names it as its base; nights the rollback lacks; an image file the rollback lacks or holds in another
     size;
     a link of the served run, or of a directory among its night directories whose name is no night; the served run not on this
     host; registered twice; a patched attempt's name; a symbolic link. The served run's links are read again before each
     attempt's removal: one made while an earlier attempt's files go counts;
  9. an attempt that an earlier append left whole is looked at again by each later one, under the same conditions, oldest first; a
     removal that began and stopped is finished by the next append; a removal that fails is recorded and the append stands, as it
     does when the run is interrupted or its cell worker killed during the removal (its rerun does not search the night again); a
     failed content test of the append, search_run.PRUNE_SUPERSEDED False, a rebase or a whole search remove nothing, nor does an
     append while another search holds the cell's lock; an attempt pruned before PRUNED.json existed is not looked at again;
     9b. an attempt that only night directories of the served run name (made here as the per-hour deep catalog makes them, with
     night_view.build_deep) loses the rest and keeps the files of those nights: the links of the night directory resolve to the
     same bytes, the view passes its content test but for PRUNED.json itself, PRUNED.json counts what went and names what
     stayed, `status --stale` reports a kept file that is gone; a removal with such files that stops is finished, one that finds a
     kept file lost is not called done; the files go with the first append after the night directory is gone;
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
import fcntl
import glob
import json
import os
import shutil
import signal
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
from exopipe.phase3.lib.catalog import incremental_deep as INC, night_view as NV     # noqa: E402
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


def append(w, night, roots='scratch', workers=0, **run_kw):
    """One per-hour append through deep_step.run_cell - in this process, or in a cell worker of run_cells_parallel: (its unit, the
    published attempt or None). S['run_of_append']: its record.Run, also when it raised."""
    time.sleep(1.1)                                          # attempt directories are named by the second
    ctx = dict(S['ctx'], out=w['out'], dry_run=False, keep_work=True, published={})
    run = S['run_of_append'] = record.Run('search', ['test'], w['out'], CFG, **run_kw)
    items = [DS.Item(CELL, 'I', 'incremental', dates=[night])]
    if workers:
        DS.run_cells_parallel(run, ctx, DS.cell_groups(items), STAGES, roots, workers)
    else:
        DS.run_cell(run, ctx, items, STAGES, roots)
    u = run.units[-1]
    return u, u.meta.get('attempt')


def unit_record(w, night):
    return record.load_record(w['out'], 'search', f'{CELL}_I_{night}')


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
    # an image file that is a hard link the record does not name: one of the base's, before and after the publish
    with changed(p, json.dumps(dict(rec, linked={k: v for k, v in rec['linked'].items() if k != r})).encode()):
        for pub in (True, False):
            no(f'{r}: a hard link to a file of {os.path.basename(s1)} that the record does not name', publishing=pub)
    new = f'{RUN}/sigstack/{CELL}_I_sigstack_{D[1]}.fits'    # the new night's file, one name: a base's file under that name
    with changed(os.path.join(s2, new), gone=True):
        os.link(b, os.path.join(s2, new))
        no(f'{new}: a hard link to a file of {os.path.basename(s1)}', publishing=True)
        no(f'{new}: a hard link to a file of {os.path.basename(s1)}')
    os.link(os.path.join(s2, new), side)                     # linked to a file elsewhere: refused before the publish only ...
    no(f'{new}: a hard link the record does not name', publishing=True)
    assert AF.links_test(p, base=s1)[0]                      # ... for a later append gives the published file a second name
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

    def unnamed(self, name):                                 # a link the record does not name
        self.linked.popitem()
        return real(self, name)

    def full(self, name):                                    # links.json cannot be written, or half of it is there
        put(os.path.join(self.part, AF.LINKS_RECORD), b'{')
        raise OSError(S['errno'], os.strerror(S['errno']))

    def refused(self, name):
        raise PL.PlacementRefusal('the test: below the floor')
    for fn, no, needle in ((unnamed, 0, 'that the record does not name'), (full, 28, 'No space left on device'),
                           (full, 122, 'Disk quota exceeded'), (refused, 0, 'the test: below the floor')):
        S['errno'], AF.Links.write = no, fn
        try:
            u, att = append(w, D[1])
        finally:
            AF.Links.write = real
        assert u.status == 'refused' and 'the attempt is not published' in u.reason and needle in u.reason, (u.status, u.reason)
        assert att is None and os.listdir(os.path.join(w['out'], 'attempts')) == [os.path.basename(s1)], needle
        assert files(s1) == before and open(os.path.join(w['out'], 'published_I.csv')).read() == reg, needle
    u, att = append(w, D[1])                                 # and the next run publishes it
    assert u.status == 'done' and att


# ---- removal ----------------------------------------------------------------------------------------------------------------
def test_the_third_append_prunes_the_first_step_only():
    w = chain('prune', 2)
    s1, s2 = w['steps']
    assert not ATT.pruned(s1), 'two attempts: there is no third'
    b1, b2, arch = files(s1), files(s2), files(w['arch'])
    real, seen = AF.prune, []

    def prune(out, register, label, cell, stokes, current, *a, **k):
        seen.append((unit_record(w, D[2]), current, _lock_free()))
        return real(out, register, label, cell, stokes, current, *a, **k)
    AF.prune = prune
    try:
        u, s3 = append(w, D[2])
    finally:
        AF.prune = real
    assert u.status == 'done', u.reason
    (r0, current, free), = seen                              # as the removal began: the append's record done, the cell locked
    assert r0['status'] == 'done' and r0['run_id'] == u.run.run_id and r0['meta']['attempt'] == s3 and 'pruned' not in r0['meta'], r0
    assert current == os.path.basename(s3) and not free and _lock_free()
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
    rec = unit_record(w, D[2])
    assert rec['meta'].pop('pruned') == u.meta['pruned'] and rec == r0 and rec['meta']['base_attempt'] == s2      # nothing else changed
    ok, _n, why = AF.links_test(os.path.join(s2, AF.LINKS_RECORD), base=s1)      # the rollback's record, its base pruned
    assert ok and 'are gone' in why, why
    u4, s4 = append(w, D[3])                                 # the next one prunes the second step, and leaves the first
    m1 = open(os.path.join(s1, ATT.PRUNED)).read()
    assert [(x['attempt'], x['pruned']) for x in u4.meta['pruned']] == [(os.path.basename(s2), True)], u4.meta['pruned']
    assert json.loads(m1) == m and not ATT.pruned(s3) and not ATT.pruned(s4)
    assert AF.links_test(os.path.join(s2, AF.LINKS_RECORD), base=s1)[0]          # its own images gone: said, not failed
    assert all(os.path.exists(os.path.join(s4, r)) for r in b1 if is_image(r)), 'the current attempt lost a carried file'
    print(f'      {os.path.basename(s1)}: {n} image files removed, {len(after) - 1} files kept', flush=True)


def _lock_free():
    """Whether no search holds the cell's lock (deep_step.cell_lock)."""
    with open(os.path.join(S['ctx']['flow_root'], f'.{CELL}.search.lock'), 'a') as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(fh, fcntl.LOCK_UN)
        return True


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

    def keeps(needle, rows=1, **kw):
        got = prune(**kw)
        assert len(got) == rows and all(r['attempt'] == n1 and not r['pruned'] and needle in r['why'] for r in got), (needle, got)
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
    x = open(os.path.join(s2, img), 'rb').read()
    with changed(os.path.join(s2, img), x + b'x'):
        keeps(f'1 of its {sum(is_image(r) for r in b[s1])} image files have another size in the rollback {os.path.basename(s2)}: '
              f'[(\'{img}\', {len(x)}, {len(x) + 1})]')
    lk = os.path.join(w['served'], 'iresid', CELL)
    os.makedirs(os.path.dirname(lk))
    with _link(os.path.join(s1, SUBS[2], CELL), lk):
        keeps(f'served from it: {lk}')
    with _link(os.path.join(s3, SUBS[2], CELL), lk):         # (the current attempt served: no reason to keep the first)
        assert serving(w) == ({os.path.basename(s3): lk}, {}), serving(w)
    lk = os.path.join(w['served'], 'sigstack', f'{CELL}_I_sigstack.fits')
    os.makedirs(os.path.dirname(lk))
    with _link(os.path.join(s1, RUN, 'sigstack', f'{CELL}_I_sigstack.fits'), lk):
        keeps(f'served from it: {lk}')
    nd = CFG.catalog_incremental.DEEP_NIGHT_DIR.format(frozen=w['served'], lst=LST, night=D[0])
    lk = os.path.join(nd, 'iresid', CELL)
    os.makedirs(os.path.dirname(lk))
    run = os.path.join(w['served'], 'iresid', CELL)
    with _link(os.path.join(s1, SUBS[2], CELL), lk):         # a night directory: its night's files (test_a_night_directory_...)
        assert serving(w) == ({}, {n1: {D[0]: lk}}), serving(w)
        with _link(os.path.join(s1, SUBS[2], CELL), run):    # and the served run itself: whole
            keeps(f'served from it: {run}')
    view = os.path.join(nd, '_side/night_view', f'{LABEL.lower()}_collect_chainnode', 'attempts', n1)
    os.makedirs(view)
    assert serving(w) == ({}, {n1: {D[0]: view}}), serving(w)
    os.rename(nd, nd + '.old')                               # a directory there whose name is no night: whole
    keeps(f'served from it: {view.replace(nd, nd + ".old")}')
    shutil.rmtree(nd + '.old')
    from exopipe.phase3.lib.serve import versions
    v = os.path.join(versions.root_of(w['served']), '20261201T000000Z', f'Run_{LABEL}', 'iresid', CELL)   # another version
    os.makedirs(os.path.dirname(v))
    with _link(os.path.join(s1, SUBS[2], CELL), v):
        keeps(f'served from it: {v}')
    with changed(w['served'], gone=True):
        keeps('is not on this host')
    lines = open(reg).read().splitlines()
    with changed(reg, ('\n'.join([lines[0]] + lines) + '\n').encode()):     # its row twice
        keeps('names it more than once', rows=2)
    with changed(s1, gone=True):
        os.symlink(s1 + '.kept_by_the_test', s1)
        keeps('not a plain directory')
    drop = n1 + 'stdrop'
    with changed(reg, ('\n'.join([lines[0] + 'stdrop'] + lines[1:]) + '\n').encode()), \
            _link(s1, os.path.join(w['out'], 'attempts', drop)):
        r, = prune()
        assert r['attempt'] == drop and 'not a search\'s own attempt name' in r['why'], r
    assert {s: files(s) for s in b} == b, 'a test changed an attempt'
    p = os.path.join(s2, img)                                # (the rollback's file another inode of the same size: a base copied before
    shutil.copy2(p, p + '.new')                              # the links came in, or by another file system)
    os.replace(p + '.new', p)
    assert os.stat(p).st_ino != os.stat(os.path.join(s1, img)).st_ino
    r, = prune()                                             # none of them: it goes
    assert r['pruned'] and ATT.pruned(s1)['state'] == 'done' and prune() == [], r


def serving(w):
    return AF.serving_links(w['served'], LST, CELL, 'I', LABEL, CFG.catalog_incremental.DEEP_NIGHT_DIR, INC.VIEW_DIR)


@contextlib.contextmanager
def _link(target, path):
    os.symlink(target, path)
    try:
        yield
    finally:
        os.remove(path)


def test_the_append_stands_when_nothing_is_pruned():
    """And each attempt left whole is looked at again by every later append."""
    w = chain('stands', 2)
    s1, s2 = w['steps']
    put(w['hold'], f'{os.path.basename(s1)}\n'.encode())
    u, s3 = _kept(w, D[2], 'named in the hold file')
    assert len(u.meta['pruned']) == 1, u.meta['pruned']
    os.remove(w['hold'])
    b1 = files(s1)
    u, s4 = _kept(w, D[3], 'nothing is removed without it', first=s2)
    assert [(x['attempt'], 'nothing is removed without it' in x['why']) for x in u.meta['pruned']] == \
        [(os.path.basename(x), True) for x in (s1, s2)] and files(s1) == b1, u.meta['pruned']
    put(w['hold'], b'')
    real, order = AF.remove, []

    def fails(top, *a, **k):                                 # of the second one only: the others go, oldest first
        order.append(top)
        if top == s2:
            raise OSError(5, 'Input/output error')
        return real(top, *a, **k)
    AF.remove = fails
    try:
        u, s5 = _kept(w, D[4], 'OSError: [Errno 5] Input/output error', first=s2)
    finally:
        AF.remove = real
    assert order == [s1, s2, s3] and [(x['attempt'], x['pruned']) for x in u.meta['pruned']] == \
        [(os.path.basename(x), x != s2) for x in order], (order, u.meta['pruned'])
    assert [bool(ATT.pruned(x)) for x in (s1, s2, s3, s4, s5)] == [True, False, True, False, False]
    m = json.load(open(os.path.join(s1, ATT.PRUNED)))
    assert (m['successor'], m['rollback'], m['current']) == tuple(os.path.basename(x) for x in (s2, s4, s5)), m


def test_the_served_links_are_read_again_before_each_removal():
    """The served run gains a link to the second attempt while the first one's files go, in one and the same append: the second
    stays whole. In the next append it is a night directory that names the next attempt: that night's files stay."""
    w = chain('servedmeanwhile', 2)
    s1, s2 = w['steps']
    put(w['hold'], f'{os.path.basename(s1)}\n'.encode())
    _u, s3 = _kept(w, D[2], 'named in the hold file')
    put(w['hold'], b'')                                      # so the next append looks at two: s1, then s2
    nd = CFG.catalog_incremental.DEEP_NIGHT_DIR.format(frozen=w['served'], lst=LST, night=D[2])
    whole, night = os.path.join(w['served'], 'iresid', CELL), os.path.join(nd, 'iresid', CELL)
    meanwhile, real, b2, b3 = {s1: (whole, s2), s2: (night, s3)}, AF.remove, files(s2), files(s3)

    def remove(top, *a, **k):
        r = real(top, *a, **k)
        if top in meanwhile:
            lk, att = meanwhile.pop(top)
            os.makedirs(os.path.dirname(lk))
            os.symlink(os.path.join(att, SUBS[2], CELL), lk)
        return r
    AF.remove = remove
    try:
        u, _s4 = append(w, D[3])
        assert files(s2) == b2, 'an attempt the served run links to since the first removal lost files'
        assert u.status == 'done' and [(x['attempt'], x['pruned'], x.get('why')) for x in u.meta['pruned']] == \
            [(os.path.basename(s1), True, None), (os.path.basename(s2), False, f'served from it: {whole}')], u.meta['pruned']
        os.remove(whole)
        u, _s5 = append(w, D[4])                             # looks at s2, then s3
    finally:
        AF.remove = real
    left = {r for r in b3 if is_image(r) and of_night(r, D[2])}
    assert left and {r for r in files(s3) if is_image(r)} == left, 'the files of a night directory made since the first removal'
    assert [(x['attempt'], x['pruned'], x.get('kept_for')) for x in u.meta['pruned']] == \
        [(os.path.basename(s2), True, None), (os.path.basename(s3), True, [D[2]])] and not meanwhile, u.meta['pruned']


def test_an_append_interrupted_during_the_removal_is_done():
    """The run stops (Ctrl-C, SIGTERM: an interruption) while the superseded attempt's files go, and again while the record gets its
    entry: the append is recorded as done, its rerun by the per-hour chain searches nothing and leaves the record as it is, and the
    next append finishes the removal."""
    w = chain('interrupted', 2)
    s1, s2 = w['steps']
    real, real_write = shutil.rmtree, record.atomic_write_json

    def rmtree(p, *a, **k):
        if p.startswith(w['out']) and p.endswith('/sigstack'):
            raise KeyboardInterrupt
        return real(p, *a, **k)

    def write(path, obj, **k):
        if path.endswith(f'{CELL}_I_{D[3]}.json') and 'pruned' in obj['meta']:
            raise KeyboardInterrupt
        return real_write(path, obj, **k)
    calls, CFG.allow_key = S['calls'], DS.PERHOUR_KEY        # as the per-hour chain's own step
    try:
        for i, (night, mod, name, fn, orig) in enumerate(((D[2], AF.shutil, 'rmtree', rmtree, real),
                                                          (D[3], record, 'atomic_write_json', write, real_write))):
            setattr(mod, name, fn)
            try:
                refusal(KeyboardInterrupt, append, w, night, roots='production')
            finally:
                setattr(mod, name, orig)
            run = S['run_of_append']
            rec = unit_record(w, night)
            assert run.units[-1].status == rec['status'] == 'done' and rec['run_id'] == run.run_id and 'pruned' not in rec['meta'], rec
            now = DS.resolve_published(CELL, 'I', w['out'])
            assert rec['meta']['attempt'] == now and rec['allow_key'] == DS.PERHOUR_KEY and _lock_free()
            w['steps'].append(now)
            assert ATT.pruned(s1)['state'] == ('started', 'done')[i] and bool(ATT.pruned(s2)) == bool(i)
            u, att = append(w, night, roots='production')    # the rerun of the step: it stands
            assert u.status == 'skipped-valid' and att is None and 'done by the hour' in u.reason, (u.status, u.reason)
            assert S['calls'] == calls + i + 1 and unit_record(w, night) == rec, 'the rerun searched, or wrote over the record'
        u, att = append(w, D[4], roots='production')
    finally:
        CFG.allow_key = None
    assert u.status == 'done' and [(x['attempt'], x['pruned']) for x in u.meta['pruned']] == [(os.path.basename(w['steps'][2]), True)]
    assert all(ATT.pruned(x)['state'] == 'done' for x in w['steps'][:3])


def test_a_cell_worker_stopped_during_the_removal():
    """The same in a cell worker (deep_step.run_cells_parallel) that gets SIGTERM, then in one that is killed: the step has the
    append as done, its record stands, and the next append finishes the removal."""
    w = chain('worker', 2)
    s1, s2 = w['steps']
    real, step = shutil.rmtree, os.getpid()

    def rmtree(p, *a, **k):
        if p.startswith(w['out']) and p.endswith('/sigstack') and os.getpid() != step:
            os.kill(os.getpid(), S['signal'])
            time.sleep(20)
        return real(p, *a, **k)
    AF.shutil.rmtree = rmtree
    try:
        for night, S['signal'], needle in ((D[2], signal.SIGTERM, 'interrupted'), (D[3], signal.SIGKILL, 'without its end message')):
            why = refusal(RuntimeError, append, w, night, workers=1)
            run, rec = S['run_of_append'], unit_record(w, night)
            assert needle in why and [u.status for u in run.units] == ['done'] and run.exit_code() == 0, (why, run.units[-1].status)
            assert rec['status'] == 'done' and rec['run_id'] == run.run_id and rec['meta']['attempt'] == \
                DS.resolve_published(CELL, 'I', w['out']) and _lock_free(), rec
            assert ATT.pruned(s1)['state'] == 'started' and not ATT.pruned(s2)
    finally:
        AF.shutil.rmtree = real
    u, _a = append(w, D[4], workers=1)
    rec = unit_record(w, D[4])
    assert u.status == 'done' and [x['pruned'] for x in rec['meta']['pruned']] == [True] * 3, rec['meta']['pruned']


def test_the_removal_waits_for_no_other_search_and_writes_no_other_record():
    w = chain('lock', 2)
    CFG.search_run.PRUNE_SUPERSEDED = False
    try:
        u, _s3 = append(w, D[2])
    finally:
        CFG.search_run.PRUNE_SUPERSEDED = True
    s1, b = w['steps'][0], files(w['steps'][0])
    it, ctx = DS.Item(CELL, 'I', 'incremental', dates=[D[2]]), dict(S['ctx'], out=w['out'], dry_run=False)
    with open(os.path.join(S['ctx']['flow_root'], f'.{CELL}.search.lock'), 'a') as fh:       # another search of the cell
        fcntl.flock(fh, fcntl.LOCK_EX)
        DS.prune_superseded(u, it, ctx)
    p, = u.meta['pruned']
    assert not p['pruned'] and 'another search of the cell runs' in p['why'] and files(s1) == b, p
    assert unit_record(w, D[2])['meta']['pruned'] == [p]
    path = os.path.join(w['out'], '_records', 'search', f'{CELL}_I_{D[2]}.json')
    other = json.dumps(dict(json.load(open(path)), run_id='another run')).encode()
    with changed(path, other):                               # the record there is another run's: not written; the append stands
        DS.prune_superseded(u, it, ctx)
        assert open(path, 'rb').read() == other
    assert u.meta['pruned'][0]['pruned'] and ATT.pruned(s1)['state'] == 'done' and u.status == 'done'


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

    w = chain('leaves', 2)
    s1 = w['steps'][0]

    def rmtree_leaves(p, *a, **k):                           # the files go, their empty folder stays
        real(p, *a, **k)
        if p == os.path.join(s1, SUBS[2]):
            os.makedirs(p)
    AF.shutil.rmtree = rmtree_leaves
    try:
        u, _s3 = append(w, D[2])
    finally:
        AF.shutil.rmtree = real
    p, = u.meta['pruned']
    assert not p['pruned'] and f"after the removal ['{SUBS[2]}'] left, 0 of " in p['why'] and ATT.pruned(s1)['state'] == 'started', p


def night_directory(w, att, night):
    """The served run's directory of the night as the per-hour deep catalog leaves it: the view of the attempt that is current
    (night_view.build_deep) and production's merge of it (p3s3_merge.py): links to the frames' folder and to each sigma-stack file
    through the view, the night's candidates copied."""
    nd = CFG.catalog_incremental.DEEP_NIGHT_DIR.format(frozen=w['served'], lst=LST, night=night)
    v, name = os.path.join(nd, INC.VIEW_DIR), os.path.basename(att)
    NV.build_deep([dict(cell=CELL, stokes='I', node='chainnode', att=name.rsplit('_', 1)[1], dir=att)], v, LABEL, night)
    ok, _n, why = NV.verify_deep(v)
    assert ok, why
    va = os.path.join(v, f'{LABEL.lower()}_collect_chainnode', 'attempts', name)
    for sub in ('iresid', 'sigstack'):
        os.makedirs(os.path.join(nd, sub))
    os.symlink(os.path.join(va, SUBS[2], CELL), os.path.join(nd, 'iresid', CELL))
    for f in os.listdir(os.path.join(va, SUBS[1])):
        os.symlink(os.path.join(va, SUBS[1], f), os.path.join(nd, 'sigstack', f))
    shutil.copytree(os.path.join(va, SUBS[0]), os.path.join(nd, 'candidates'))
    return nd


def seen_through(nd, night):
    """{link below the night directory: its files' (name, sha1)} of what the catalog reads there of the night: the frames, the
    sigma-stack files, the view's candidates. Fails on a link that leads nowhere."""
    out = {}
    for d, ds, fs in os.walk(nd):
        for p in (os.path.join(d, x) for x in ds + fs):
            if os.path.islink(p):
                assert os.path.exists(p), f'{p} -> {os.readlink(p)}: gone'
                below = [os.path.join(p, f) for f in os.listdir(p)] if os.path.isdir(p) else [p]
                out[p] = sorted((os.path.basename(f), RR.file_sha1(f)) for f in below if os.path.isfile(f)
                                and (night in '/'.join(f.split('/')[-2:]) or '/sigstack/' in f or f.endswith('index.txt')))
    return out


def of_night(rel, night):
    """Whether the attempt's file is one that a night directory of the night needs (written out, not attempt_files.for_views)."""
    return rel in (f'{SUBS[2]}/{CELL}/{night}_I_redo_resid_{SCOPE}.fits', f'{SUBS[2]}/{CELL}/{night}_I_redo_resid_pbcorr_{SCOPE}.fits',
                   f'{SUBS[0]}/ID_{LST}_{night}_{SCOPE}_0000/cutout.png', f'{SUBS[2]}/{CELL}/index.txt') or rel.startswith(SUBS[1] + '/')


def test_a_night_directory_keeps_the_files_of_its_night():
    """Appends with the per-hour catalog's night directory made after each, as the per-hour chain runs them: each older attempt is
    pruned but for its night's files, until the night directory is gone."""
    w = world('views')
    nds, before, seen = [], {}, []
    for i in range(4):
        u, att = append(w, D[i])
        assert u.status == 'done', u.reason
        if i == 0:
            put(os.path.join(att, SUBS[2], CELL, 'index.txt'), b'a file whose path names no night')
        w['steps'].append(att)
        nds.append(night_directory(w, att, D[i]))
        before[att] = files(att)
        seen.append(seen_through(nds[i], D[i]))
        assert sum(len(x) for x in seen[i].values()) > 5, seen[i]
        got = [(x['attempt'], x['pruned'], x.get('kept_for')) for x in u.meta.get('pruned', ())]
        assert got == ([(os.path.basename(w['steps'][i - 2]), True, [D[i - 2]])] if i > 1 else []), got
        assert unit_record(w, D[i])['meta'].get('pruned', []) == u.meta.get('pruned', [])
    s1, s2, s3, s4 = w['steps']
    for i, s in enumerate((s1, s2)):
        b, a, m = before[s], files(s), json.load(open(os.path.join(s, ATT.PRUNED)))
        left = {r for r in a if is_image(r)}
        assert left == {r for r in b if is_image(r) and of_night(r, D[i])} and len(left) > 6, left
        assert {r: v for r, v in a.items() if r != ATT.PRUNED} == {r: v for r, v in b.items() if r in left or not is_image(r)}
        assert f'{SUBS[2]}/{CELL}/index.txt' in left and os.listdir(os.path.join(s, SUBS[0])) == [f'ID_{LST}_{D[i]}_{SCOPE}_0000']
        assert all(os.path.samefile(os.path.join(s, r), os.path.join(s4, r)) for r in left), 'a kept file is no hard link'
        assert seen_through(nds[i], D[i]) == seen[i], 'the night directory reads something else now'
        ok, _n, why = NV.verify_deep(os.path.join(nds[i], INC.VIEW_DIR))
        assert not ok and '; 1 defects' in why and f'{ATT.PRUNED}: not a link to the job' in why, why       # (the marker came later)
        # the record: what each subtree held, what went, what stayed
        n = {x: sum(r.startswith(x + '/') for r in b) for x in SUBS}
        k = {x: sum(r.startswith(x + '/') for r in left) for x in SUBS}
        assert m['state'] == 'done' and {x: v['files'] for x, v in m['held'].items()} == n and m['kept_images'] == sorted(left), m
        assert {x: v['files'] for x, v in m['removed'].items()} == {x: n[x] - k[x] for x in (SUBS[0], SUBS[2])}, m['removed']
        assert m['held'][SUBS[0]]['folders'] == len({r.split('/')[3] for r in b if r.startswith(SUBS[0] + '/ID_')}) + 1, m['held']
        assert m['removed'][SUBS[0]]['folders'] == m['held'][SUBS[0]]['folders'] - 2 and m['removed'][SUBS[2]]['folders'] == 0, m
        assert list(m['kept_for']) == [D[i]] and m['kept_for'][D[i]].startswith(nds[i] + '/'), m['kept_for']
        words = ATT.pruned_words(s)
        assert 'holds only the image files a night directory' in words and D[i] in words and ATT.PRUNED in words, words
        # a reader of files by name: what went is gone by rule, what was kept is not
        gone, kept = (sorted(os.path.join(s, r) for r in x) for x in ({r for r in b if is_image(r)} - left, left))
        assert gone and all(ATT.removed_by_rule(p) for p in gone) and not any(ATT.removed_by_rule(p) for p in kept)
        assert not ATT.removed_by_rule(os.path.dirname(kept[0])) and not ATT.removed_by_rule(os.path.join(s, SUBS[0]))
    assert AF.links_test(os.path.join(s2, AF.LINKS_RECORD), base=s1)[0] and AF.links_test(os.path.join(s3, AF.LINKS_RECORD), base=s2)[0]
    assert refusal(Refusal, _hour_attempts, s2).count('holds only the image files') == 1       # no reader takes it for whole
    p = os.path.join(s1, SUBS[2], CELL, f'{D[0]}_I_redo_resid_{SCOPE}.fits')
    rec = dict(status='done', inputs={p: record.fingerprint(p)}, outputs=[])

    def says():
        return [x for x in SS.record_staleness(rec, None)[0] if x.startswith('input changed')]
    assert says() == []
    with changed(p, gone=True):
        assert says() == [f'input changed: {p}'], says()
    # the first night's directory gone (a new all-nights pass): the next append frees its files, the second's stay
    shutil.rmtree(nds[0])
    a2 = files(s2)
    u, _s5 = append(w, D[4])
    got = [(x['attempt'], x['pruned'], x.get('kept_for')) for x in u.meta['pruned']]
    assert got == [(os.path.basename(s1), True, None), (os.path.basename(s3), True, [D[2]])], got
    m = json.load(open(os.path.join(s1, ATT.PRUNED)))
    assert not any(os.path.lexists(os.path.join(s1, x)) for x in SUBS) and files(s2) == a2
    assert m['state'] == 'done' and 'kept_images' not in m and {x: v['files'] for x, v in m['removed'].items()} == \
        {x: sum(r.startswith(x + '/') for r in before[s1]) for x in SUBS}, m
    assert ATT.removed_by_rule(p) and says() == [] and seen_through(nds[1], D[1]) == seen[1]
    print(f'      {os.path.basename(s2)}: {len([r for r in a2 if is_image(r)])} of {len([r for r in before[s2] if is_image(r)])} '
          f'image files kept for {D[1]}', flush=True)


def test_a_removal_with_kept_files_that_stops():
    """Two nights' directories name one attempt (the later night was searched again from it). The removal stops before a file goes,
    a file to keep is lost, and the file is back."""
    w = chain('views-stopped', 2)
    s1, s2 = w['steps']
    for n in (D[0], TA.D2):
        night_directory(w, s1, n)
    b = files(s1)
    want = {r for r in b if is_image(r) and (of_night(r, D[0]) or of_night(r, TA.D2))}
    other = f'{SUBS[2]}/{CELL}/{TA.D1}_I_redo_resid_{SCOPE}.fits'
    assert other in b and other not in want and len(want) == 8, want
    real = os.remove

    def remove(p, *a, **k):
        if p == os.path.join(s1, other):
            raise OSError(5, 'Input/output error')
        return real(p, *a, **k)
    AF.os.remove = remove
    try:
        u, _s3 = append(w, D[2])
    finally:
        AF.os.remove = real
    p, = u.meta['pruned']
    m = json.load(open(os.path.join(s1, ATT.PRUNED)))
    assert u.status == 'done' and not p['pruned'] and 'Input/output' in p['why'] and m['state'] == 'started', p
    assert set(m['kept_images']) == want and sorted(m['kept_for']) == sorted((D[0], TA.D2)) and other in files(s1), m['kept_images']
    lost = os.path.join(s1, SUBS[2], CELL, f'{D[0]}_I_redo_resid_{SCOPE}.fits')
    with changed(lost, gone=True):                           # (moved to a name of its own: one file too many as well)
        os.rename(lost + '.kept_by_the_test', os.path.join(w['root'], 'lost.fits'))
        u, s4 = append(w, D[3])
        os.rename(os.path.join(w['root'], 'lost.fits'), lost + '.kept_by_the_test')
        got = {x['attempt']: x for x in u.meta['pruned']}
        assert not got[os.path.basename(s1)]['pruned'] and '1 image files not as they should be' in got[os.path.basename(s1)]['why'], got
        assert got[os.path.basename(s2)]['pruned'] and ATT.pruned(s1)['state'] == 'started' and not ATT.removed_by_rule(lost), got
    u, _s5 = append(w, D[4])
    got = {x['attempt']: x for x in u.meta['pruned']}
    x, m2 = got[os.path.basename(s1)], json.load(open(os.path.join(s1, ATT.PRUNED)))
    a = files(s1)
    assert x['pruned'] and x['kept_for'] == sorted((D[0], TA.D2)) and x['kept_images'] == len(want), x
    assert {r: v for r, v in a.items() if r != ATT.PRUNED} == {r: v for r, v in b.items() if r in want or not is_image(r)}
    assert m2['state'] == 'done' and m2['resumed'] and (m2['held'], m2['removed'], m2['utc']) == (m['held'], m['removed'], m['utc']), m2
    assert x['files'] == sum(v['files'] for v in m2['removed'].values()) == len([r for r in b if is_image(r)]) - len(want), x


def test_an_attempt_pruned_without_a_marker_is_not_looked_at_again():
    """The attempts of the one-off removal of 2026-12-22, before their PRUNED.json is written: the next append of the cell neither
    lists them nor writes one."""
    w = chain('unmarked', 3)
    s1, s2, s3 = w['steps']
    with marker_gone(s1):
        b = files(s1)
        u, _s4 = append(w, D[3])
        assert u.status == 'done' and [x['attempt'] for x in u.meta['pruned']] == [os.path.basename(s2)], u.meta['pruned']
        assert files(s1) == b and not os.path.lexists(os.path.join(s1, ATT.PRUNED)) and ATT.pruned(s1)['state'] == 'unmarked'
    with changed(w['served'], gone=True):                    # nor is one with its PRUNED.json, when the served run is not on this host
        u, _s5 = append(w, D[4])
        (x,), ok = u.meta['pruned'], ATT.pruned(s1)['state'] == ATT.pruned(s2)['state'] == 'done'
        assert u.status == 'done' and ok and x['attempt'] == os.path.basename(s3) and 'is not on this host' in x['why'], x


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
    assert u.status == 'refused' and [(x['pruned'], x['why']) for x in u.meta['pruned']] == \
        [(False, 'this append ended refused, a content test failed: nothing removed')], u.meta
    assert unit_record(w, D[3])['meta']['pruned'] == u.meta['pruned'] and unit_record(w, D[3])['status'] == 'refused'
    assert files(w['steps'][0]) == b and not ATT.pruned(w['steps'][1])
    calls, real = [], AF.prune
    AF.prune = lambda *a, **k: calls.append(a) or []
    try:
        for mode, rebase, reg, status in (('bulk', None, 'reg', 'done'), ('incremental', {'register': 'x'}, 'reg', 'done'),
                                          ('incremental', None, None, 'done'), ('incremental', None, 'reg', 'error'),
                                          ('incremental', None, 'reg', 'done')):
            it = DS.Item(CELL, 'I', mode, dates=[D[0]])
            it.rebase = rebase
            u = S['run'].unit(f'x_{mode}_{bool(rebase)}_{reg}_{status}')
            u.status = status
            u.meta.update(attempt=w['steps'][1], register=reg)
            DS.prune_superseded(u, it, dict(S['ctx'], out=w['out'], dry_run=False))
            assert len(calls) == int((mode, rebase, reg, status) == ('incremental', None, 'reg', 'done')), (mode, rebase, reg, status)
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
    """The real preflight with the membership gate and the dates of the epoch products given (they read real masters), and
    an exclusion list that excludes nothing."""
    from exopipe.phase3.core import exclusions as EX
    from exopipe.phase3.lib.masters import membership as MB
    from exopipe.phase3.lib.search import admitted as ADS
    saved = ADS.verify_master, MB.verify_products, DS.subtracted_dates, EX.load
    ADS.verify_master, MB.verify_products = (lambda *a, **k: ([], [])), (lambda *a, **k: [])
    DS.subtracted_dates = lambda *a: list(item.dates)
    EX.load = lambda *a, **k: types.SimpleNamespace(admitted=lambda lst, band, n: list(n), is_excluded=lambda *a: False,
                                                    excluded_constituents=lambda *a: [], fingerprint=lambda: {})
    try:
        return pre(item, ctx)
    finally:
        ADS.verify_master, MB.verify_products, DS.subtracted_dates, EX.load = saved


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


def test_stale_excuses_only_an_input_the_marker_names_as_removed():
    """The per-hour photometry records the frames of the then current attempt as inputs. status --stale takes such a frame as
    unchanged only when it is gone and the PRUNED.json of its attempt names the subtree it was in."""
    w = chain('stale-inputs', 2)
    s1, s2 = w['steps']
    frames = sorted(os.path.join(s1, r) for r in files(s1) if r.startswith(SUBS[2] + '/'))
    other = sorted(os.path.join(s1, r) for r in files(s1) if is_image(r) and not r.startswith(SUBS[2] + '/'))[0]
    ledger = os.path.join(s1, RUN, 'v_deep_ledger.csv')
    current = sorted(os.path.join(s2, r) for r in files(s2) if r.startswith(SUBS[2] + '/'))[0]
    assert len(frames) > 1, frames

    def says(*paths):
        return [x for x in SS.record_staleness(dict(status='done', inputs={p: fp[p] for p in paths}, outputs=[]), None)[0]
                if x.startswith('input changed')]
    fp = {p: record.fingerprint(p) for p in frames + [other, ledger, current]}
    everything = frames + [other, ledger, current]
    assert says(*everything) == []
    u, s3 = append(w, D[2])
    assert u.status == 'done' and ATT.pruned(s1)['marker'] and not any(os.path.exists(p) for p in frames + [other])
    assert says(*everything) == [], says(*everything)                              # gone by rule: every image file of s1
    with changed(ledger, gone=True):                                               # not an image file
        assert says(*everything) == [f'input changed: {ledger}'], says(*everything)
    with changed(current, gone=True):                                              # an attempt that was not pruned
        assert not ATT.pruned(s2) and says(*everything) == [f'input changed: {current}'], says(*everything)
    with marker_gone(s1):                                                          # no PRUNED.json
        assert says(frames[0]) == [f'input changed: {frames[0]}'], says(frames[0])
    m = os.path.join(s1, ATT.PRUNED)
    d = json.load(open(m))
    part = dict(d, removed={k: v for k, v in d['removed'].items() if k != SUBS[2]})
    assert len(part['removed']) == 2, d['removed']
    with changed(m, json.dumps(part).encode()):                                    # PRUNED.json does not name this subtree
        assert says(other) == [] and says(frames[0]) == [f'input changed: {frames[0]}'], (says(other), says(frames[0]))
    with changed(m, b'not json'):                                                  # it names nothing
        assert says(frames[0]) == [f'input changed: {frames[0]}'] and not ATT.removed_by_rule(frames[0]), says(frames[0])
    top = os.path.join(s1, SUBS[2])
    with changed(top):                                                             # there, with other bytes
        put(frames[1], b'other bytes')
        assert ATT.removed_by_rule(frames[1]) and says(*frames) == [f'input changed: {frames[1]}'], says(*frames)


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
         test_the_served_links_are_read_again_before_each_removal,
         test_an_append_interrupted_during_the_removal_is_done, test_a_cell_worker_stopped_during_the_removal,
         test_the_removal_waits_for_no_other_search_and_writes_no_other_record,
         test_a_removal_that_stopped_is_finished_by_the_next_append, test_a_removal_that_touched_another_file_is_not_called_done,
         test_a_night_directory_keeps_the_files_of_its_night, test_a_removal_with_kept_files_that_stops,
         test_an_attempt_pruned_without_a_marker_is_not_looked_at_again, test_when_no_removal_is_tried,
         test_the_readers_that_need_the_image_files_refuse,
         test_resume_and_stale_read_a_pruned_attempt, test_stale_excuses_only_an_input_the_marker_names_as_removed,
         test_pruned_reads_the_marker_and_the_content, test_placement_link]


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
