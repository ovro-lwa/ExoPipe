#!/usr/bin/env python3
"""The known-bad baselines flagged before the peel (exopipe/phase1/known_bad_flag.py; Gregg 2026-12-15, ledger
R-GREGG-20261215-PEEL-SHELTER-AC-LENNOX-PAIRS-ON-KNOWN-BAD-LIST-FLAGGED-EARLY-LWA128-LWA160-EXEMPLAR, and 2026-12-16,
R-GREGG-20261216-PEEL-FLAG-TIER1-AC-HOT-BASELINES-AND-ADJACENT-ARX-LINES-KNOWN-BAD-LIST-V2).
1. The shipped list (exopipe/phase1/known_bad_baselines.json) is list_version 2 with 741 pairs, read by the hot-baseline
   step's loader; the record's list part carries its file, path, list_version, rulings, sha256 and number of pairs.
2. On a set of the whole array (the list's 352 antennas, the ANTENNA table in shuffled order, rows in either antenna order,
   some samples flagged before, read in chunks): exactly the rows of the listed pairs are flagged, in all channels and all
   four correlations; every other row's FLAG and all of DATA are unchanged; the record counts the pairs, the rows and the
   visibilities newly flagged (a second pass adds nothing and writes nothing).  The expected rows are found from the
   antenna numbers of the names, independently of the step's matching.
3. Names of either form (LWA128, LWA-128) and either order match by antenna number; a listed pair without rows in the set
   is recorded by name, not refused.
4. Gates (SubbandRefusal, step known_bad_flag, kind 'gate'; nothing written): a listed antenna the set does not name, a set
   that names an antenna number twice, and a list the loader refuses (a pair listed twice in either order or name form, an
   antenna paired with itself, a missing field, a missing or undecodable file).  A row naming an antenna row outside the
   ANTENNA table raises ValueError (the set is removed by the caller).
5. process_subband's setup stage (stage_and_calibrate) loads the list before anything is staged and flags each set after
   the exact-zero and line-channel flags and before the bad-antenna flags, the calibration and the peel (source order and a
   run with the real step on fake sets); its staging record carries list_version 2 and the file's sha256 and each set's
   counts; a set lacking a listed antenna refuses the subband with every staged set removed.
Data-free (casacore is replaced by a fake table; casacore, casatasks and bdsf stubbed where absent).
Run: python tests/test_known_bad_flag.py
"""
import hashlib
import json
import os
import shutil
import sys
import types

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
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
from exopipe.common import exclusions as EX               # noqa: E402
from exopipe.phase1 import hot_baseline_step as HBS        # noqa: E402
from exopipe.phase1 import known_bad_flag as KBF           # noqa: E402

LIST_PATH = HBS.KNOWN_BAD_PATH


class FakeTable:
    """casacore's table over in-memory columns: FakeTable.DB[path] = {column: array}; a set is ANTENNA1, ANTENNA2, DATA and
    FLAG, its ANTENNA table (<set>/ANTENNA) is NAME.  WRITES lists each putcol (path, column, startrow, nrow), OPENED_RW
    each table opened for writing."""
    DB, WRITES, OPENED_RW = {}, [], []

    def __init__(self, name, ack=False, readonly=True):
        self.name, self.c, self.readonly = name, FakeTable.DB[name], readonly
        if not readonly:
            FakeTable.OPENED_RW.append(name)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def nrows(self):
        return len(next(iter(self.c.values())))

    def getcol(self, col, startrow=0, nrow=-1):
        return self.c[col][startrow:startrow + nrow if nrow >= 0 else None].copy()

    def putcol(self, col, value, startrow=0, nrow=-1):
        assert not self.readonly, 'a column written to a table opened read-only'
        assert col == 'FLAG', f'{col} written'
        FakeTable.WRITES.append((self.name, col, startrow, nrow))
        self.c[col][startrow:startrow + nrow] = value


def _fake_set(name, names, ntime=2, nchan=3, seed=7, prior=0.05, drop=()):
    """A fake set at path name: antennas `names` (its ANTENNA NAME, in this row order), every baseline and autocorrelation
    at ntime times, every other cross baseline's rows with ANTENNA1 > ANTENNA2, nchan channels, 4 correlations, a fraction
    `prior` of samples flagged before; the baselines in drop (pairs of antenna rows, lower first) have no rows.  Returns
    copies of (DATA, FLAG)."""
    rng = np.random.default_rng(seed)
    i, j = np.triu_indices(len(names))
    if drop:
        keep = np.array([(int(a), int(b)) not in set(drop) for a, b in zip(i, j)])
        i, j = i[keep], j[keep]
    flip = (np.arange(i.size) % 2 == 1) & (i != j)
    i, j = np.where(flip, j, i), np.where(flip, i, j)
    a1, a2 = np.tile(i, ntime), np.tile(j, ntime)
    shape = (a1.size, nchan, 4)
    data = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)
    flags = rng.random(shape) < prior
    FakeTable.DB[name] = {'ANTENNA1': a1, 'ANTENNA2': a2, 'DATA': data, 'FLAG': flags}
    FakeTable.DB[os.path.join(name, 'ANTENNA')] = {'NAME': np.array(names)}
    return data.copy(), flags.copy()


def _expected_rows(name, kb):
    """The rows of the listed pairs, found from the antenna numbers of the set's names (not through the step)."""
    nums = np.array([int(str(x).replace('LWA', '').replace('-', '')) for x in FakeTable.DB[os.path.join(name, 'ANTENNA')]['NAME']])
    pairs = {(min(e.number_a, e.number_b), max(e.number_a, e.number_b)) for e in kb.entries}
    n1, n2 = nums[FakeTable.DB[name]['ANTENNA1']], nums[FakeTable.DB[name]['ANTENNA2']]
    return np.array([(int(a), int(b)) in pairs for a, b in zip(np.minimum(n1, n2), np.maximum(n1, n2))])


def _kb(*pairs, version=1):
    """A known-bad list of the given name pairs, as load_known_bad returns one."""
    return HBS.KnownBadList('test_list.json', '0' * 64, version, 'TEST-RULING', '2026-12-16',
                            tuple(HBS.KnownBadEntry(HBS.antenna_number(a), HBS.antenna_number(b), a, b, 'r', 'e')
                                  for a, b in pairs))


def _shipped_names(seed=3):
    """The shipped list's antennas as MS names, in a shuffled row order."""
    kb = KBF.load_list()
    nums = sorted({x for e in kb.entries for x in (e.number_a, e.number_b)})
    return [f'LWA{k:03d}' for k in np.random.default_rng(seed).permutation(nums)]


def _gate(fn, *a):
    """The SubbandRefusal fn raises: step known_bad_flag, a gate's (no cause)."""
    with pytest.raises(EX.SubbandRefusal) as ei:
        fn(*a)
    assert ei.value.step == KBF.STEP == 'known_bad_flag', ei.value.step
    assert EX.refusal_kind(ei.value) == ('gate', None)
    return str(ei.value)


# 1. -----------------------------------------------------------------------------------------------------------------------
def test_the_shipped_list_is_list_version_2_with_741_pairs_and_its_record():
    kb = KBF.load_list()
    with open(LIST_PATH, 'rb') as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    assert (kb.list_version, len(kb.entries), kb.sha256, kb.path) == (2, 741, sha, os.path.abspath(LIST_PATH))
    assert kb == HBS.load_known_bad(), 'the step reads the hot-baseline step\'s list through its loader'
    pairs = {(min(e.number_a, e.number_b), max(e.number_a, e.number_b)) for e in kb.entries}
    assert (128, 160) in pairs and len(pairs) == 741
    assert KBF.list_record(kb) == {'list_file': 'known_bad_baselines.json', 'list_path': os.path.abspath(LIST_PATH),
                                   'list_version': 2, 'list_sha256': sha, 'ruling': kb.ruling, 'pairs': 741}
    assert kb.ruling.startswith('R-GREGG-20261216-PEEL-FLAG-TIER1-AC-HOT-BASELINES-AND-ADJACENT-ARX-LINES-KNOWN-BAD-LIST-V2; ')


# 2. -----------------------------------------------------------------------------------------------------------------------
def test_exactly_the_listed_pairs_are_flagged_in_all_four_correlations_and_channels():
    kb = KBF.load_list()
    names = _shipped_names()
    assert len(names) == 352
    data0, flags0 = _fake_set('w.ms', names)
    rows = _expected_rows('w.ms', kb)
    assert rows.sum() == 2 * 741                                   # every listed pair at both times
    FakeTable.WRITES[:] = []
    rec = KBF.flag_known_bad(FakeTable, 'w.ms', kb, chunk_rows=7919)
    fl = FakeTable.DB['w.ms']['FLAG']
    assert fl[rows].all(), 'a listed row is not flagged in every channel and correlation'
    assert (fl[~rows] == flags0[~rows]).all(), 'a row not listed changed'
    assert (fl == (flags0 | rows[:, None, None])).all()
    assert (FakeTable.DB['w.ms']['DATA'] == data0).all()
    assert rec == {'pairs_listed': 741, 'pairs_named_in_set': 741, 'pairs_with_rows': 741, 'rows_flagged': 1482,
                   'newly_flagged': int((~flags0[rows]).sum()), 'pairs_without_rows': []}, rec
    nrow = len(rows)
    touched = {r0 for r0 in range(0, nrow, 7919) if rows[r0:r0 + 7919].any()}
    assert {w[2] for w in FakeTable.WRITES} == touched, 'FLAG written where no listed row is'
    FakeTable.WRITES[:] = []
    again = KBF.flag_known_bad(FakeTable, 'w.ms', kb)
    assert again['newly_flagged'] == 0 and again['rows_flagged'] == 1482 and FakeTable.WRITES == []


# 3. -----------------------------------------------------------------------------------------------------------------------
def test_either_name_form_and_order_and_a_pair_without_rows():
    names = ['LWA003', 'LWA160', 'LWA014', 'LWA128', 'LWA200', 'LWA007']
    kb = _kb(('LWA-160', 'LWA128'), ('LWA014', 'LWA-003'), ('LWA200', 'LWA007'))
    _, flags0 = _fake_set('e.ms', names, ntime=3, prior=0.0, drop=[(4, 5)])    # LWA200 & LWA007: no rows
    rec = KBF.flag_known_bad(FakeTable, 'e.ms', kb, chunk_rows=4)
    a1, a2 = FakeTable.DB['e.ms']['ANTENNA1'], FakeTable.DB['e.ms']['ANTENNA2']
    listed = {(1, 3), (0, 2)}
    want = np.array([(min(x, y), max(x, y)) in listed for x, y in zip(a1, a2)])
    assert (FakeTable.DB['e.ms']['FLAG'] == want[:, None, None]).all()
    assert rec == {'pairs_listed': 3, 'pairs_named_in_set': 3, 'pairs_with_rows': 2, 'rows_flagged': 6,
                   'newly_flagged': 6 * 3 * 4, 'pairs_without_rows': ['LWA200&LWA007']}, rec


# 4. -----------------------------------------------------------------------------------------------------------------------
def test_an_antenna_the_set_does_not_name_is_refused_and_nothing_is_written():
    names = ['LWA003', 'LWA160', 'LWA014', 'LWA128']
    _, flags0 = _fake_set('u.ms', names)
    FakeTable.WRITES[:], FakeTable.OPENED_RW[:] = [], []
    why = _gate(KBF.flag_known_bad, FakeTable, 'u.ms', _kb(('LWA128', 'LWA160'), ('LWA128', 'LWA999')))
    assert 'u.ms' in why and 'LWA128 & LWA999' in why and 'has no antenna LWA999' in why, why
    assert (FakeTable.DB['u.ms']['FLAG'] == flags0).all() and FakeTable.WRITES == [] and FakeTable.OPENED_RW == []


def test_a_set_that_names_an_antenna_number_twice_is_refused():
    _, flags0 = _fake_set('t.ms', ['LWA128', 'LWA160', 'LWA-128'])
    why = _gate(KBF.flag_known_bad, FakeTable, 't.ms', _kb(('LWA128', 'LWA160')))
    assert 'names antenna number 128 twice' in why, why
    assert (FakeTable.DB['t.ms']['FLAG'] == flags0).all()


def _list_file(tmp_path, d, raw=None):
    p = str(tmp_path / 'kb.json')
    with open(p, 'w' if raw is None else 'wb') as f:
        f.write(json.dumps(d) if raw is None else raw)
    return p


def test_a_list_the_loader_refuses_is_a_gate_refusal(tmp_path):
    e = {'reason': 'r', 'evidence': 'e'}
    good = {'list_version': 2, 'ruling': 'R', 'date': '2026-12-16',
            'baselines': [dict(e, antennas=['LWA128', 'LWA160']), dict(e, antennas=['LWA014', 'LWA015'])]}
    assert len(KBF.load_list(_list_file(tmp_path, good)).entries) == 2
    for bad, words in (
            (dict(good, baselines=good['baselines'] + [dict(e, antennas=['LWA-160', 'LWA128'])]), 'repeats entry 0'),
            (dict(good, baselines=good['baselines'] + [dict(e, antennas=['LWA015', 'LWA014'])]), 'repeats entry 1'),
            (dict(good, baselines=[dict(e, antennas=['LWA128', 'LWA-128'])]), 'with itself'),
            ({k: v for k, v in good.items() if k != 'baselines'}, 'no baselines'),
            (dict(good, baselines=[dict(e, antennas=['LWA128', 'X160'])]), 'is not of the form')):
        assert words in _gate(KBF.load_list, _list_file(tmp_path, bad)), words
    assert 'No such file' in _gate(KBF.load_list, str(tmp_path / 'missing.json'))
    assert 'known-bad baseline list' in _gate(KBF.load_list, _list_file(tmp_path, None, raw=b'{"list_version": 2,'))


def test_a_row_naming_an_antenna_row_outside_the_table_raises():
    _, flags0 = _fake_set('o.ms', ['LWA128', 'LWA160', 'LWA014'])
    FakeTable.DB['o.ms']['ANTENNA2'][5] = 3
    with pytest.raises(ValueError) as ei:
        KBF.flag_known_bad(FakeTable, 'o.ms', _kb(('LWA128', 'LWA160')))
    assert not isinstance(ei.value, EX.SubbandRefusal) and 'outside the ANTENNA table' in str(ei.value)
    assert (FakeTable.DB['o.ms']['FLAG'] == flags0).all()


# 5. -----------------------------------------------------------------------------------------------------------------------
def test_process_subband_loads_the_list_first_and_flags_after_the_line_flags_before_antennas_calibration_and_peel():
    with open(os.path.join(ROOT, 'exopipe', 'phase1', 'process_subband.py')) as f:
        src = f.read()
    body = src[src.index('def stage_and_calibrate('):src.index('def concat_and_record(')]
    ll = body.index('line_channel_flag.load_list()')
    kl = body.index('known_bad_flag.load_list()')
    cp = body.index('utils.copy_and_prepare_files(')
    z = body.index('aoflagger_step.flag_exact_zeros(table, ms)')
    fl = body.index('line_channel_flag.flag_line_channels(table, ms, raw_lines)')
    kb = body.index('known_bad_flag.flag_known_bad(table, ms, known_bad)')
    a = body.index('utils.run_antenna_flagging(')
    c = body.index('utils.apply_calibration(')
    assert ll < kl < cp < z < fl < kb < a < c                # the list is checked before anything is staged
    assert body.count('known_bad_flag.flag_known_bad(') == 1 and src.count('known_bad_flag.flag_known_bad(') == 1
    assert body.count("'known_bad_flags': known_bad_flags") == 3   # the known-bad and MNC refusals, the final record
    assert '\nfrom exopipe.phase1 import known_bad_flag' in src    # top level, outside any try
    setup = src[src.index('def run_stage_setup('):src.index('def run_stage_peel(')]
    assert setup.index('stage_and_calibrate(') < setup.index('--mode peel')     # flagged before the peel is submitted
    hour = src[src.index('def run_stage_hour('):]
    assert 'run_stage_setup(' in hour                         # the hour mode stages through the same setup


def _ps(monkeypatch, tmp_path, n_sets=3, lacking=None):
    """process_subband with the table replaced by FakeTable: the copy makes each set a directory and a fake set of the
    shipped list's 352 antennas (the set named lacking has LWA999 in place of LWA160); the zero and line flags, the
    bad-antenna lookup and the calibration stubbed (calls recorded); the known-bad flag is the real step, its calls
    recorded.  Returns (process_subband, archive names, work directory, calls, the sets' FLAG before)."""
    from exopipe.phase1 import process_subband as PS
    work = str(tmp_path / 'work')
    os.makedirs(os.path.join(work, 'QA'))
    found = ['/arch/20251101_10%02d00_46MHz.ms' % (10 + i) for i in range(n_sets)]
    names = _shipped_names()
    calls, before = [], {}

    def copy(files, work_dir, sb, lg, attempts=None):
        out = []
        for f in files:
            p = os.path.join(work_dir, os.path.basename(f))
            os.makedirs(p)
            own = [('LWA999' if x == 'LWA160' else x) for x in names] if os.path.basename(f) == lacking else names
            before[os.path.basename(f)] = _fake_set(p, own, ntime=1, nchan=2)[1]
            out.append(p)
        return out
    real = PS.known_bad_flag.flag_known_bad

    def known_bad(table, ms, kb):
        calls.append(('known_bad', os.path.basename(ms)))
        return real(table, ms, kb)
    monkeypatch.setattr(PS, 'table', FakeTable)
    monkeypatch.setattr(PS.utils, 'copy_and_prepare_files', copy)
    monkeypatch.setattr(PS.aoflagger_step, 'flag_exact_zeros', lambda table, ms: calls.append(('zeros', os.path.basename(ms))) or (0, 0))
    monkeypatch.setattr(PS.line_channel_flag, 'flag_line_channels',
                        lambda table, ms, raw: calls.append(('lines', os.path.basename(ms))) or {'flagged_channels': []})
    monkeypatch.setattr(PS.known_bad_flag, 'flag_known_bad', known_bad)
    monkeypatch.setattr(PS.utils, 'run_antenna_flagging',
                        lambda ms, *a: calls.append(('antennas', os.path.basename(ms))) or {'ms': os.path.basename(ms)})
    monkeypatch.setattr(PS.utils, 'apply_calibration', lambda ms, *a: calls.append(('calibration', os.path.basename(ms))) or True)
    return PS, found, work, calls, before


def test_the_setup_stage_flags_each_set_with_the_shipped_list_and_records_it(tmp_path, monkeypatch):
    PS, found, work, calls, before = _ps(monkeypatch, tmp_path)
    valid = PS.stage_and_calibrate(found, work, '46MHz', 'bp', 'xy', {'bad_correlator_numbers': [3, 7]})
    names = [os.path.basename(f) for f in found]
    assert [os.path.basename(v) for v in valid] == names
    assert [k for k, n in calls] == ['zeros'] * 3 + ['lines'] * 3 + ['known_bad'] * 3 + ['antennas'] * 3 + ['calibration'] * 3
    kb = KBF.load_list()
    rec = json.load(open(os.path.join(work, 'QA', 'staging_record_46MHz.json')))
    with open(LIST_PATH, 'rb') as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    assert rec['known_bad_flags']['list'] == KBF.list_record(kb)
    assert (rec['known_bad_flags']['list']['list_version'], rec['known_bad_flags']['list']['list_sha256']) == (2, sha)
    assert rec['removed_at_known_bad_flag'] == [] and 'known_bad_flag_refused' not in rec
    for v in valid:
        n = os.path.basename(v)
        rows = _expected_rows(v, kb)
        assert rows.sum() == 741
        assert (FakeTable.DB[v]['FLAG'] == (before[n] | rows[:, None, None])).all(), n
        assert rec['known_bad_flags'][n] == {'pairs_listed': 741, 'pairs_named_in_set': 741, 'pairs_with_rows': 741,
                                             'rows_flagged': 741, 'newly_flagged': int((~before[n][rows]).sum()),
                                             'pairs_without_rows': []}, rec['known_bad_flags'][n]


def test_a_set_lacking_a_listed_antenna_refuses_the_subband(tmp_path, monkeypatch):
    PS, found, work, calls, before = _ps(monkeypatch, tmp_path, lacking='20251101_101100_46MHz.ms')
    with pytest.raises(EX.SubbandRefusal) as ei:
        PS.stage_and_calibrate(found, work, '46MHz', 'bp', 'xy', {'bad_correlator_numbers': [3, 7]})
    assert ei.value.step == 'known_bad_flag' and EX.refusal_kind(ei.value) == ('gate', None)
    assert 'has no antenna LWA160' in str(ei.value), str(ei.value)
    names = [os.path.basename(f) for f in found]
    rec = json.load(open(os.path.join(work, 'QA', 'staging_record_46MHz.json')))
    assert 'has no antenna LWA160' in rec['known_bad_flag_refused'] and rec['removed_at_refusal'] == names, rec
    assert set(rec['known_bad_flags']) == {'list', names[0]} and rec['removed_at_known_bad_flag'] == [], rec
    assert not any(os.path.exists(os.path.join(work, n)) for n in names), 'a staged set was left'
    assert (FakeTable.DB[os.path.join(work, names[1])]['FLAG'] == before[names[1]]).all(), 'the refused set was written'
    assert [c for c in calls if c[0] in ('antennas', 'calibration')] == [], calls


if __name__ == '__main__':
    sys.exit(pytest.main([os.path.abspath(__file__), '-q', '-p', 'no:cacheprovider']))
