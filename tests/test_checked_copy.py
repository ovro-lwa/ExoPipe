#!/usr/bin/env python3
"""Checked copies in Phase 1 staging and archiving (2026-11-29).

Python's shutil copies of archived 10-s measurement sets from Lustre to node-local /fast came out SHORT with no exception (2 of
358 sets on lwacalim07; 16-27 of 356-358 per stream with three streams at once on lwacalim10). exopipe/_safe_copy.py's
checked_copy and checked_untar copy with plain reads and writes, check every file and the whole tree, retry (3 attempts in
all) and then refuse (ShortCopyError). Phase 1 staging (pipeline_utils.copy_and_prepare_files) and the archive copies
(process_subband._archive_tree, _archive_file) use them and refuse the subband instead of dropping a set; the staging record
QA/staging_record_<subband>.json holds the sets found, staged, removed at calibration, pruned by the concat auto-heal and in the
final concat. The auto-heal prunes only on a corrupt-input read error (BucketCache, FilebufIO::readBlock) and refuses on any other.

1. A short first attempt (the chunk writer truncates once) is retried: the record says 2 attempts and the copy is exact.
2. Persistently short: ShortCopyError naming the file and the sizes, and the partial destination is removed.
3. A nested tree (subtables): a file missing from the copy, an extra file and a size difference are each found by the tree check.
4. A symbolic link or a FIFO in a source tree is refused (UnsupportedEntryError), never retried, nothing left.
5. A tar set (X.ms.tar holding X.ms/): staged as X.ms, a short extract retried, a link member refused, a missing parent of
   the destination made.
6. find_archive_files_for_subband lists X.ms.tar sets, stages a set archived in both forms from the directory, and skips a
   partial tar (X.ms.tar.tmp.<pid>).
7. copy_and_prepare_files refuses (raises) on a persistent short copy and removes the sets it staged.
8. The staging record: calibration removals and auto-heal prunes (CASA concat mocked; no CASA runs); a refusal cleared by a
   later successful concat; a setup re-run starts the record anew.
9. An archive copy failure raises and leaves no partial product; a file already at the destination that cannot be opened
   for writing (0444) is kept; no unchecked shutil copy is left in the staging and archive code.
10. Auto-heal with a mocked concat: a BucketCache error naming a set prunes that set and records it; a free-disk-space error, a
    write error in the output and a corrupt-signature line next to another error line refuse and prune nothing; an earlier
    run's line in the same attempt log (CASA appends to it) is not read.
No Lustre file is used: everything is under pytest's tmp_path. Runs data-free (casacore, casatasks and bdsf stubbed where absent).
"""
import errno
import json
import logging
import os
import shutil
import stat
import sys
import tarfile
import types

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')


def _stub_missing():
    """The data-free runner has no casacore, casatasks or bdsf: stub the names pipeline_utils and process_subband import."""
    try:
        import casacore.tables  # noqa: F401
    except ImportError:
        casacore = types.ModuleType('casacore')
        tables = types.ModuleType('casacore.tables')
        tables.table = None
        casacore.tables = tables
        sys.modules['casacore'], sys.modules['casacore.tables'] = casacore, tables
    try:
        import casatasks  # noqa: F401
    except ImportError:
        casatasks = types.ModuleType('casatasks')
        casatasks.casalog, casatasks.concat, casatasks.flagdata = None, None, None
        sys.modules['casatasks'] = casatasks
    for name in ('bdsf', 'h5py'):
        try:
            __import__(name)
        except ImportError:
            sys.modules[name] = types.ModuleType(name)


_stub_missing()
from exopipe import _safe_copy as S                                   # noqa: E402
from exopipe.phase2 import pipeline_utils as utils                   # noqa: E402

LOG = logging.getLogger('test_checked_copy')
_REAL_WRITE = S._write_chunk


def _ps():
    from exopipe.phase1 import process_subband
    return process_subband


def _make_set(root, name='20241228_070004_50MHz_averaged.ms', big=3 * 1024 * 1024 + 123):
    """A small measurement-set-shaped tree: table files at the top, two subtables, one nested a level deeper."""
    ms = os.path.join(root, name)
    for sub in ('', 'ANTENNA', 'SPECTRAL_WINDOW', os.path.join('SPECTRAL_WINDOW', 'NESTED')):
        os.makedirs(os.path.join(ms, sub), exist_ok=True)
    blobs = {'table.dat': 1500, 'table.f1': big, 'table.lock': 325, os.path.join('ANTENNA', 'table.f0'): 47160,
             os.path.join('ANTENNA', 'table.lock'): 325, os.path.join('SPECTRAL_WINDOW', 'table.f0'): 9000,
             os.path.join('SPECTRAL_WINDOW', 'NESTED', 'table.info'): 20, 'table.empty': 0}
    for rel, n in blobs.items():
        with open(os.path.join(ms, rel), 'wb') as f:
            f.write(os.urandom(n))
    return ms


def _same_tree(a, b):
    fa, da = S._tree(a)
    fb, db = S._tree(b)
    assert (fa, da) == (fb, db)
    for rel in fa:
        with open(os.path.join(a, rel), 'rb') as x, open(os.path.join(b, rel), 'rb') as y:
            assert x.read() == y.read(), rel


def _short_writer(monkeypatch, times=1, match=None):
    """Make S._write_chunk write only half of a chunk (but report all of it), `times` times (None: always), on files whose
    name contains `match` (None: any)."""
    real = _REAL_WRITE
    left = [times]

    def short(fdst, buf):
        if (match is None or match in fdst.name) and len(buf) > 1 and (left[0] is None or left[0] > 0):
            if left[0] is not None:
                left[0] -= 1
            real(fdst, buf[:len(buf) // 2])
            return len(buf)
        return real(fdst, buf)
    monkeypatch.setattr(S, '_write_chunk', short)


# 1. ------------------------------------------------------------------------------------------------------------------------
def test_short_first_attempt_is_retried(tmp_path, monkeypatch):
    src = _make_set(str(tmp_path / 'src'))
    dst = str(tmp_path / 'dst' / os.path.basename(src))
    os.makedirs(os.path.dirname(dst))
    _short_writer(monkeypatch, times=1, match='table.f1')
    rec = S.checked_copy(src, dst)
    assert rec['attempts'] == 2 and len(rec['failed_attempts']) == 1
    assert 'SHORT-COPY' in rec['failed_attempts'][0] and 'table.f1' in rec['failed_attempts'][0]
    assert rec['files'] == 8 and rec['bytes'] == sum(S._tree(src)[0].values())
    _same_tree(src, dst)
    # the file form too
    _short_writer(monkeypatch, times=1)
    one = str(tmp_path / 'one.bin')
    rec = S.checked_copy(os.path.join(src, 'table.f1'), one)
    assert rec['attempts'] == 2 and rec['files'] == 1 and os.path.getsize(one) == os.path.getsize(os.path.join(src, 'table.f1'))


# 2. ------------------------------------------------------------------------------------------------------------------------
def test_persistently_short_refuses_and_removes(tmp_path, monkeypatch):
    src = _make_set(str(tmp_path / 'src'))
    dst = str(tmp_path / 'dst.ms')
    _short_writer(monkeypatch, times=None, match='table.f1')
    with pytest.raises(S.ShortCopyError) as ei:
        S.checked_copy(src, dst)
    msg = str(ei.value)
    assert ei.value.errno == errno.EIO and 'no complete copy in 3 attempts' in msg and 'table.f1' in msg
    assert '%d bytes when opened' % os.path.getsize(os.path.join(src, 'table.f1')) in msg
    assert not os.path.lexists(dst)
    one = str(tmp_path / 'one.bin')
    _short_writer(monkeypatch, times=None)
    with pytest.raises(S.ShortCopyError):
        S.checked_copy(os.path.join(src, 'table.f1'), one)
    assert not os.path.lexists(one)


# 3. ------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('fault, words', [('missing', 'is missing from the copy'),
                                          ('extra', 'is in the copy but not in the source'),
                                          ('size', 'source 9000 bytes, copy 8999 bytes')])
def test_tree_check_finds_list_and_size_differences(tmp_path, monkeypatch, fault, words):
    src = _make_set(str(tmp_path / 'src'))
    dst = str(tmp_path / 'dst.ms')
    real = S._copy_file_once
    target = os.path.join('SPECTRAL_WINDOW', 'table.f0')

    def faulty(s, d, chunk_bytes, times, opened=None):
        n = real(s, d, chunk_bytes, times, opened)          # the per-file check passes; the fault comes after it
        if d.endswith(target):
            if fault == 'missing':
                os.remove(d)
            elif fault == 'extra':
                open(d + '.stray', 'wb').close()
            else:
                os.truncate(d, n - 1)
        return n
    monkeypatch.setattr(S, '_copy_file_once', faulty)
    with pytest.raises(S.ShortCopyError) as ei:
        S.checked_copy(src, dst, attempts=2)
    assert words in str(ei.value) and 'no complete copy in 2 attempts' in str(ei.value)
    assert not os.path.lexists(dst)


# 4. ------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('kind', ['symlink', 'fifo'])
def test_link_or_special_file_refused(tmp_path, monkeypatch, kind):
    src = _make_set(str(tmp_path / 'src'))
    odd = os.path.join(src, 'ANTENNA', 'odd')
    if kind == 'symlink':
        os.symlink(os.path.join(src, 'table.dat'), odd)
    else:
        os.mkfifo(odd)
    calls = []
    real = S._copy_tree_once
    monkeypatch.setattr(S, '_copy_tree_once', lambda *a: calls.append(1) or real(*a))
    dst = str(tmp_path / 'dst.ms')
    with pytest.raises(S.UnsupportedEntryError) as ei:
        S.checked_copy(src, dst)
    assert odd in str(ei.value) and len(calls) == 1 and not os.path.lexists(dst)
    with pytest.raises(S.UnsupportedEntryError):
        S.checked_copy(odd, str(tmp_path / 'odd.copy'))


# 5. ------------------------------------------------------------------------------------------------------------------------
def _tar_of(ms, tar_path, extra=None):
    with tarfile.open(tar_path, 'w') as tf:
        tf.add(ms, arcname=os.path.basename(ms))
        if extra:
            extra(tf)
    return tar_path


def test_tar_set_staged_checked(tmp_path, monkeypatch):
    ms = _make_set(str(tmp_path / 'src'))
    tar = _tar_of(ms, str(tmp_path / (os.path.basename(ms) + '.tar')))
    dst = str(tmp_path / 'stage' / os.path.basename(ms))
    os.makedirs(os.path.dirname(dst))
    _short_writer(monkeypatch, times=1, match=os.path.join(os.path.basename(ms), 'table.f1'))
    rec = S.checked_untar(tar, dst)
    assert rec['attempts'] == 2 and rec['files'] == 8
    _same_tree(ms, dst)
    assert sorted(os.listdir(os.path.dirname(dst))) == [os.path.basename(ms)]      # the local tar copy is gone


def test_tar_destination_parent_created(tmp_path):
    ms = _make_set(str(tmp_path / 'src'))
    tar = _tar_of(ms, str(tmp_path / (os.path.basename(ms) + '.tar')))
    dst = str(tmp_path / 'new' / 'stage' / os.path.basename(ms))            # its parent does not exist yet
    rec = S.checked_untar(tar, dst)
    assert rec['attempts'] == 1
    _same_tree(ms, dst)


@pytest.mark.skipif(os.geteuid() == 0, reason='root opens a read-only file for writing')
def test_unopenable_destination_kept(tmp_path):
    """A file already at dst that the copy cannot open for writing (mode 0444): the error is raised and the file is left as it
    was (it was never truncated); so too through _archive_file into a shared root."""
    src = str(tmp_path / 'new.txt')
    with open(src, 'w') as f:
        f.write('new content\n')
    dst = str(tmp_path / 'old.txt')
    with open(dst, 'w') as f:
        f.write('earlier product\n')
    os.chmod(dst, 0o444)
    with pytest.raises(PermissionError):
        S.checked_copy(src, dst)
    assert open(dst).read() == 'earlier product\n'
    root = str(tmp_path / 'samples')
    os.makedirs(root)
    kept = os.path.join(root, 'new.txt')
    with open(kept, 'w') as f:
        f.write('earlier product\n')
    os.chmod(kept, 0o444)
    with pytest.raises(PermissionError):
        _ps()._archive_file(src, root)
    assert open(kept).read() == 'earlier product\n'


def test_tar_link_member_refused(tmp_path):
    ms = _make_set(str(tmp_path / 'src'))
    name = os.path.basename(ms)

    def link(tf):
        ti = tarfile.TarInfo(name + '/ANTENNA/link')
        ti.type, ti.linkname = tarfile.SYMTYPE, '../table.dat'
        tf.addfile(ti)
    tar = _tar_of(ms, str(tmp_path / (name + '.tar')), link)
    dst = str(tmp_path / 'stage' / name)
    os.makedirs(os.path.dirname(dst))
    with pytest.raises(S.UnsupportedEntryError) as ei:
        S.checked_untar(tar, dst)
    assert 'ANTENNA/link' in str(ei.value)
    assert os.listdir(os.path.dirname(dst)) == []


# 6. ------------------------------------------------------------------------------------------------------------------------
def test_archive_listing_tars_pairs_and_partials(monkeypatch):
    from datetime import datetime
    hour = '/lustre/pipeline/night-time/averaged/73MHz/2025-05-07/05'
    names = ['20250507_050005_73MHz_averaged.ms.tar', '20250507_050015_73MHz_averaged.ms',
             '20250507_050015_73MHz_averaged.ms.tar', '20250507_050025_73MHz_averaged.ms.tar.tmp.1931520',
             '20250507_050025_73MHz_flagmeta.bin']
    real_isdir, real_listdir = os.path.isdir, os.listdir
    monkeypatch.setattr(utils.os.path, 'isdir', lambda p: p == hour or real_isdir(p))
    monkeypatch.setattr(utils.os, 'listdir', lambda p: list(names) if p == hour else real_listdir(p))
    got = utils.find_archive_files_for_subband(datetime(2025, 5, 7, 5, 0, 0), datetime(2025, 5, 7, 6, 0, 0), '73MHz', LOG)
    assert got == [os.path.join(hour, '20250507_050005_73MHz_averaged.ms.tar'),
                   os.path.join(hour, '20250507_050015_73MHz_averaged.ms')]


# 7. ------------------------------------------------------------------------------------------------------------------------
def test_copy_and_prepare_files_refuses_persistent_short(tmp_path, monkeypatch):
    arch = str(tmp_path / 'arch')
    a = _make_set(arch, '20241228_070004_50MHz_averaged.ms')
    b = _make_set(arch, '20241228_070014_50MHz_averaged.ms')
    stage = str(tmp_path / 'stage')
    os.makedirs(stage)
    _short_writer(monkeypatch, times=None, match='070014')
    with pytest.raises(S.ShortCopyError):
        utils.copy_and_prepare_files([a, b], stage, '50MHz', LOG)
    assert os.listdir(stage) == []                       # the set staged before the refusal is removed too
    # one short attempt: staged, and the attempts reported
    _short_writer(monkeypatch, times=1, match='070014')
    att = {}
    got = utils.copy_and_prepare_files([a, b], stage, '50MHz', LOG, attempts=att)
    assert got == [os.path.join(stage, os.path.basename(a)), os.path.join(stage, os.path.basename(b))]
    assert att == {os.path.basename(b): 2}
    _same_tree(b, got[1])
    # a tar set is staged as its directory
    tar = _tar_of(a, str(tmp_path / (os.path.basename(a) + '.tar')))
    stage2 = str(tmp_path / 'stage2')
    os.makedirs(stage2)
    assert utils.copy_and_prepare_files([tar], stage2, '50MHz', LOG) == [os.path.join(stage2, os.path.basename(a))]
    _same_tree(a, os.path.join(stage2, os.path.basename(a)))


# 8. and 10. ---------------------------------------------------------------------------------------------------------------
class _FakeCasalog(object):
    path = None

    def setlogfile(self, p):
        self.path = p


def _fake_concat(monkeypatch, failures):
    """utils.concat replaced: attempt k (0-based) appends failures[k] (a list of log lines) to the attempt's CASA log and
    raises; past the list it makes the output directory. Appends, as casalog does: setlogfile on an existing file keeps its
    lines (checked with casatasks in py38_orca_nkosogor, 2026-11-29)."""
    log = _FakeCasalog()
    seen = []
    monkeypatch.setattr(utils, 'casalog', log)

    def concat(vis, concatvis, timesort):
        k = len(seen)
        seen.append(list(vis))
        if k < len(failures):
            with open(log.path, 'a') as f:
                for ln in failures[k]:
                    f.write(ln.format(out=concatvis, **{'v%d' % i: v for i, v in enumerate(vis)}) + '\n')
            raise RuntimeError('concat failed')
        os.makedirs(concatvis)
    monkeypatch.setattr(utils, 'concat', concat)
    return seen


BUCKET = ['2026-03-01 02:00:01\tINFO\tconcat::::\tconcatenating {v2} into {out}',
          '2026-03-01 02:00:02\tSEVERE\tconcat::::\tException Reported: BucketCache::getBucket: bucket 0 exceeds nr of buckets',
          '2026-03-01 02:00:02\tSEVERE\tconcat::::\tTask concat raised an exception of class RuntimeError with the following '
          'message: BucketCache::getBucket: bucket 0 exceeds nr of buckets']


def _work(tmp_path, n=4):
    work = str(tmp_path / 'work')
    os.makedirs(os.path.join(work, 'QA'))
    sets = []
    for i in range(n):
        p = os.path.join(work, '20241218_0200%02d_59MHz_averaged.ms' % (i * 10))
        os.makedirs(p)
        sets.append(p)
    return work, sets


def test_auto_heal_bucketcache_prunes_named_set(tmp_path, monkeypatch):
    work, sets = _work(tmp_path)
    seen = _fake_concat(monkeypatch, [BUCKET])
    pruned = []
    out = utils.concatenate_with_auto_heal(sets, work, '59MHz', LOG, pruned=pruned)
    assert out == os.path.join(work, '59MHz_concat.ms') and os.path.isdir(out)
    assert pruned == [{'name': os.path.basename(sets[2]), 'attempt': 0, 'error': BUCKET[1].strip()}]
    assert seen == [sets, [s for s in sets if s != sets[2]]]
    # the contract for callers that pass no list: the output path, the prune made all the same
    seen2 = _fake_concat(monkeypatch, [BUCKET])
    assert utils.concatenate_with_auto_heal(sets, work, '59MHz', LOG) == out and len(seen2) == 2


def test_auto_heal_filebuf_path_names_the_set(tmp_path, monkeypatch):
    work, sets = _work(tmp_path)
    lines = ['x\tINFO\tconcat::::\tconcatenating {v3} into {out}',
             'x\tSEVERE\tconcat::::\tException Reported: FilebufIO::readBlock - incorrect number of bytes read for file '
             '{v1}/table.f1']
    _fake_concat(monkeypatch, [lines])
    pruned = []
    utils.concatenate_with_auto_heal(sets, work, '59MHz', LOG, pruned=pruned)
    assert [p['name'] for p in pruned] == [os.path.basename(sets[1])]


def test_auto_heal_ignores_an_earlier_runs_attempt_log(tmp_path, monkeypatch):
    """A re-run in the same work directory: run 1 was refused at attempt 0 for free disk space, so concat_attempt_0.log holds
    that line. Run 2's attempt 0 fails on a corrupt input: the culprit is pruned (the stale line is not read) and run 2
    succeeds."""
    work, sets = _work(tmp_path)
    stale = os.path.join(work, 'concat_attempt_0.log')
    with open(stale, 'w') as f:
        f.write('x\tSEVERE\tconcat::::\tThere does not appear to be enough free disk space (on the filesystem containing '
                '%s) for the concatenation\n' % os.path.join(work, '59MHz_concat.ms'))
    seen = _fake_concat(monkeypatch, [BUCKET])
    pruned = []
    out = utils.concatenate_with_auto_heal(sets, work, '59MHz', LOG, pruned=pruned)
    assert out == os.path.join(work, '59MHz_concat.ms') and len(seen) == 2
    assert pruned == [{'name': os.path.basename(sets[2]), 'attempt': 0, 'error': BUCKET[1].strip()}]
    assert 'free disk space' not in open(stale).read()


@pytest.mark.parametrize('lines', [
    ['x\tINFO\tconcat::::\tconcatenating {v2} into {out}',
     'x\tSEVERE\tconcat::::\tThere does not appear to be enough free disk space (on the filesystem containing {out}) for the '
     'concatenation'],
    ['x\tINFO\tconcat::::\tconcatenating {v2} into {out}',
     'x\tSEVERE\tconcat::::\tException Reported: FiledesIO::write - write error in {out}/table.f17_TSM1: No space left'],
    ['x\tINFO\tconcat::::\tconcatenating {v2} into {out}',
     'x\tSEVERE\tconcat::::\tException Reported: FilebufIO::readBlock - incorrect number of bytes read for file {out}/table.f3'],
    BUCKET + ['x\tSEVERE\timfit::::\tDirectionCoordinate conversion to pixel failed because wcslib wcsp2s error'],
    ['x\tINFO\tconcat::::\tconcatenating {v2} into {out}'],
], ids=['free-disk-space', 'write-error-in-output', 'read-error-in-output', 'corrupt-plus-wcslib', 'no-error-line'])
def test_auto_heal_other_errors_refuse(tmp_path, monkeypatch, lines):
    work, sets = _work(tmp_path)
    seen = _fake_concat(monkeypatch, [lines])
    pruned = []
    with pytest.raises(utils.ConcatRefused) as ei:
        utils.concatenate_with_auto_heal(sets, work, '59MHz', LOG, pruned=pruned)
    assert pruned == [] and len(seen) == 1 and all(os.path.isdir(s) for s in sets)
    assert ei.value.attempt == 0 and ei.value.error_lines
    if len(lines) > 1:
        assert ei.value.error_lines[0] == lines[1].format(out=os.path.join(work, '59MHz_concat.ms'), v2=sets[2])


def _zero_stub(monkeypatch, calls, fail=None):
    """process_subband's zero flag on the staged sets (aoflagger_step.flag_exact_zeros, tested on tables in
    test_aoflagger_item8.py) stubbed for these set-shaped trees: the i-th set (by its time in the name) has 10 i + 3 exact
    zeros, 10 i of them newly flagged; the set named fail raises.  The line-channel and known-bad baseline flags are stubbed
    too (calls recorded)."""
    def stub(table, ms):
        name = os.path.basename(ms)
        calls.append(('zeros', name))
        if name == fail:
            raise RuntimeError('zero flag refused: ' + name)
        i = int(name.split('_')[1][-2:]) // 10
        return 10 * i + 3, 10 * i

    def lines(table, ms, raw):          # the line-channel flag (tested in test_line_channel_flag.py) stubbed the same way
        calls.append(('lines', os.path.basename(ms)))
        return {'flagged_channels': [len(raw)]}

    def known_bad(table, ms, kb):       # the known-bad baseline flag (tested in test_known_bad_flag.py) stubbed the same way
        calls.append(('known_bad', os.path.basename(ms)))
        return {'pairs_listed': len(kb.entries)}
    monkeypatch.setattr(_ps().aoflagger_step, 'flag_exact_zeros', stub)
    monkeypatch.setattr(_ps().line_channel_flag, 'flag_line_channels', lines)
    monkeypatch.setattr(_ps().known_bad_flag, 'flag_known_bad', known_bad)


def test_staging_record(tmp_path, monkeypatch):
    ps = _ps()
    arch = str(tmp_path / 'arch')
    found = [_make_set(arch, '20241218_0200%02d_59MHz_averaged.ms' % (i * 10), big=1000) for i in range(6)]
    work = str(tmp_path / 'work')
    os.makedirs(os.path.join(work, 'QA'))
    bad_cal, bad_zero = os.path.basename(found[1]), os.path.basename(found[5])
    calls = []
    monkeypatch.setattr(utils, 'run_antenna_flagging', lambda ms, *a: calls.append(('antennas', os.path.basename(ms))))
    monkeypatch.setattr(utils, 'apply_calibration',
                        lambda ms, *a: calls.append(('calibration', os.path.basename(ms))) or os.path.basename(ms) != bad_cal)
    _zero_stub(monkeypatch, calls, fail=bad_zero)
    _short_writer(monkeypatch, times=1, match=os.path.basename(found[3]))
    valid = ps.stage_and_calibrate(found, work, '59MHz', 'bp', 'xy', {'bad_correlator_numbers': [3, 7]})
    names = [os.path.basename(f) for f in found]
    assert [os.path.basename(v) for v in valid] == [n for n in names if n not in (bad_cal, bad_zero)]
    assert not os.path.exists(os.path.join(work, bad_cal)) and not os.path.exists(os.path.join(work, bad_zero))
    # the zero flag is the first flagging step: every staged set's exact zeros are flagged before any set's bad-antenna flags
    # and calibration (and so before the peel); a set whose zero flag fails is removed and gets neither
    assert calls[:6] == [('zeros', n) for n in names], calls
    assert [c for c in calls[6:] if c[0] == 'zeros'] == [] and ('antennas', bad_zero) not in calls
    assert sorted(n for k, n in calls if k == 'antennas') == [n for n in names if n != bad_zero]
    path = os.path.join(work, 'QA', 'staging_record_59MHz.json')
    rec = json.load(open(path))
    assert rec['found'] == names and rec['staged'] == names and rec['removed_at_calibration'] == [bad_cal]
    assert rec['zero_flags'] == {n: {'zero_visibilities': 10 * i + 3, 'newly_flagged': 10 * i} for i, n in enumerate(names)
                                 if n != bad_zero}
    assert rec['removed_at_zero_flag'] == [{'name': bad_zero, 'error': 'zero flag refused: ' + bad_zero}]
    # the line-channel flag runs on every set that passed the zero flag, after all zero flags and before any bad-antenna flag
    kept = [n for n in names if n != bad_zero]
    assert calls[6:6 + len(kept)] == [('lines', n) for n in kept], calls
    assert rec['line_flags']['list']['list_sha256'] == _ps().line_channel_flag.LIST_SHA256
    assert {n: rec['line_flags'][n] for n in kept} == {n: {'flagged_channels': [38]} for n in kept}
    assert rec['removed_at_line_flag'] == []
    # the known-bad baseline flag runs on every set next, after all line flags and before any bad-antenna flag
    assert calls[6 + len(kept):6 + 2 * len(kept)] == [('known_bad', n) for n in kept], calls
    kb = _ps().known_bad_flag.load_list()
    assert rec['known_bad_flags']['list'] == _ps().known_bad_flag.list_record(kb) and kb.list_version == 2
    assert rec['known_bad_flags']['list']['list_sha256'] == kb.sha256 and rec['removed_at_known_bad_flag'] == []
    assert {n: rec['known_bad_flags'][n] for n in kept} == {n: {'pairs_listed': 741} for n in kept}
    assert rec['copy_attempts_above_1'] == {names[3]: 2} and rec['subband'] == '59MHz'
    # concat: attempt 0 fails on a corrupt input (the third valid set), attempt 1 succeeds
    _fake_concat(monkeypatch, [BUCKET])
    out = ps.concat_and_record(valid, work, '59MHz')
    assert out == os.path.join(work, '59MHz_concat.ms')
    rec = json.load(open(path))
    culprit = os.path.basename(sorted(valid)[2])
    assert rec['pruned_by_concat_auto_heal'] == [{'name': culprit, 'attempt': 0, 'error': BUCKET[1].strip()}]
    assert rec['final_concat'] == [os.path.basename(v) for v in sorted(valid) if os.path.basename(v) != culprit]
    assert rec['found'] == names and not os.path.exists(path + '.part')
    # a refused concat is recorded, then raised
    _fake_concat(monkeypatch, [['x\tSEVERE\tconcat::::\tThere does not appear to be enough free disk space']])
    with pytest.raises(utils.ConcatRefused):
        ps.concat_and_record(valid, work, '59MHz')
    rec = json.load(open(path))
    assert rec['final_concat'] is None and rec['pruned_by_concat_auto_heal'] == []
    assert rec['concat_refused']['attempt'] == 0 and 'free disk space' in rec['concat_refused']['error_lines'][0]
    # the image stage run again, now successful: the earlier refusal is cleared, not left beside final_concat
    _fake_concat(monkeypatch, [])
    ps.concat_and_record(valid, work, '59MHz')
    rec = json.load(open(path))
    assert rec['concat_refused'] is None and rec['final_concat'] == [os.path.basename(v) for v in sorted(valid)]
    assert rec['pruned_by_concat_auto_heal'] == []
    # the setup stage run again in this work directory: a new record, nothing of the earlier run's concat kept
    for v in valid:
        shutil.rmtree(v)
    ps.stage_and_calibrate(found, work, '59MHz', 'bp', 'xy', {'bad_correlator_numbers': [3, 7]})
    rec = json.load(open(path))
    assert sorted(rec) == ['bad_antennas', 'copy_attempts_above_1', 'found', 'known_bad_flags', 'line_flags',
                           'removed_at_calibration', 'removed_at_known_bad_flag', 'removed_at_line_flag',
                           'removed_at_zero_flag', 'setup_utc', 'staged', 'subband', 'zero_flags']


def test_staging_refusal_recorded(tmp_path, monkeypatch):
    ps = _ps()
    found = [_make_set(str(tmp_path / 'arch'), big=1000)]
    work = str(tmp_path / 'work')
    os.makedirs(os.path.join(work, 'QA'))
    _short_writer(monkeypatch, times=None)
    with pytest.raises(S.ShortCopyError):
        ps.stage_and_calibrate(found, work, '50MHz', 'bp', 'xy', {'bad_correlator_numbers': [3, 7]})
    rec = json.load(open(os.path.join(work, 'QA', 'staging_record_50MHz.json')))
    assert 'no complete copy in 3 attempts' in rec['staging_refused'] and 'staged' not in rec
    # staged again, now whole: the earlier refusal is not kept beside the sets staged
    monkeypatch.undo()
    monkeypatch.setattr(utils, 'run_antenna_flagging', lambda *a: True)
    monkeypatch.setattr(utils, 'apply_calibration', lambda *a: True)
    _zero_stub(monkeypatch, [])
    ps.stage_and_calibrate(found, work, '50MHz', 'bp', 'xy', {'bad_correlator_numbers': [3, 7]})
    rec = json.load(open(os.path.join(work, 'QA', 'staging_record_50MHz.json')))
    assert 'staging_refused' not in rec and rec['staged'] == [os.path.basename(found[0])]
    assert rec['zero_flags'] == {os.path.basename(found[0]): {'zero_visibilities': 3, 'newly_flagged': 0}}


# 9. ------------------------------------------------------------------------------------------------------------------------
def test_archive_copy_failure_raises(tmp_path, monkeypatch):
    ps = _ps()
    src = _make_set(str(tmp_path / 'work'), 'I')
    loose = os.path.join(str(tmp_path / 'work'), 'concat_attempt_0.log')
    with open(loose, 'wb') as f:
        f.write(os.urandom(5000))
    base = str(tmp_path / 'archive')
    os.makedirs(os.path.join(base, 'I'))                         # an earlier archive of the tree: replaced
    _short_writer(monkeypatch, times=None)
    with pytest.raises(S.ShortCopyError):
        ps._archive_tree(src, os.path.join(base, 'I'))
    with pytest.raises(S.ShortCopyError):
        ps._archive_file(loose, base)
    assert os.listdir(base) == []                                 # no partial product left
    monkeypatch.undo()
    ps._archive_tree(src, os.path.join(base, 'I'))
    ps._archive_file(loose, base)
    _same_tree(src, os.path.join(base, 'I'))
    assert os.path.getsize(os.path.join(base, 'concat_attempt_0.log')) == 5000


def test_no_unchecked_copies_left():
    """No shutil copy in Phase 1 staging (copy_and_prepare_files) or anywhere in process_subband.py."""
    import ast
    bad = []
    for path, func in (('exopipe/phase1/process_subband.py', None), ('exopipe/phase2/pipeline_utils.py', 'copy_and_prepare_files')):
        tree = ast.parse(open(os.path.join(REPO, path)).read())
        nodes = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == func] if func else [tree]
        assert nodes, (path, func)
        for node in nodes:
            for n in ast.walk(node):
                if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
                        and n.func.value.id == 'shutil' and n.func.attr in ('copy', 'copy2', 'copyfile', 'copytree',
                                                                            'copyfileobj')):
                    bad.append('%s:%d shutil.%s' % (path, n.lineno, n.func.attr))
    assert bad == []


def test_python36_syntax():
    """_safe_copy.py is loaded by path into in-place children, some under Python 3.6: no 3.7+ syntax (compiled with 3.6 where
    the cluster has it)."""
    py36 = '/opt/devel/pipeline/envs/development/bin/python'
    if not os.path.exists(py36):
        pytest.skip('no Python 3.6 here')
    import subprocess
    r = subprocess.run([py36, '-c', 'import ast, sys; ast.parse(open(sys.argv[1]).read())',
                        os.path.join(REPO, 'exopipe', '_safe_copy.py')], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True)
    assert r.returncode == 0, r.stderr


if __name__ == '__main__':
    sys.exit(pytest.main([os.path.abspath(__file__), '-q', '-p', 'no:cacheprovider']))
