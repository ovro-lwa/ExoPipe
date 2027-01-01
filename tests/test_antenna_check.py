#!/usr/bin/env python3
"""The bad antennas of an hour (exopipe/phase1/antenna_check.py; Gregg 2026-12-29, "Yes, build it in.").

1. Levels of one set, from visibilities made with the noise of real ones (24 kHz x 10 s): a weak, a strong and an unconnected
   antenna (own power, no common signal) are bad, one feed is enough; the same at 192 and at 48 channels.
2. An array that sees nothing: a typical pair has only noise in common, and every antenna is bad in that set.
3. Missing data (exact zeros) are no fault of an antenna: not judged where more than half are missing, judged by the rest otherwise.
   A set without data of half of the antennas is replaced by a spare one; an antenna that no set has data of is listed.
   (2026-10-30 08h UTC: two empty and two partly empty sets of six had made 112 bad antennas 236.)
4. The sets read: two times in each of three subbands, then spare ones; other subbands stand in; more where there are few.
   The hour: bad in at least half of the sets with data; at least four sets; half of the antennas bad in half of them refuses.
5. The record: the last before the hour, at most 14 days old; more than 90 antennas count only when the check confirms half,
   otherwise the one before is taken and the plan says so; the store's answer from after the hour is no record of it.
6. The hour's list is the record's and the check's together.
7. The reader: a tar and a directory, nothing left in the scratch folder, also after a failure.
"""
import datetime
import errno
import json
import logging
import os
import sys
import tarfile
import types

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
for name, attrs in (('casacore', ()), ('casacore.tables', ('table',)), ('casatasks', ('casalog', 'concat', 'flagdata')), ('bdsf', ())):
    try:
        __import__(name)
    except ImportError:
        sys.modules[name] = types.ModuleType(name)
        for a in attrs:
            setattr(sys.modules[name], a, None)

from exopipe.common.exclusions import RawUnreadable, SubbandRefusal      # noqa: E402
from exopipe.phase1 import antenna_check as AC            # noqa: E402
from exopipe.phase2 import pipeline_utils as PU           # noqa: E402

LOG = logging.getLogger('test_antenna_check')
N = 24
A1, A2 = np.triu_indices(N)
KHZ24_10S = 23925.78 * 10.01


def visibilities(channels=192, common=0.01, seed=1):
    """(row, channel, feed): N antennas of unit power, noise as 24 kHz x 10 s leaves it, and a signal common to every pair"""
    rng = np.random.default_rng(seed)
    shape = (len(A1), channels, 2)
    noise = np.sqrt(channels / 192 / KHZ24_10S / 2) * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
    data = noise + common * np.exp(2j * np.pi * rng.random((len(A1), 1, 2)))
    data[A1 == A2] = 1
    return data


def scale(data, ant, power, feeds=(0, 1)):
    for f in feeds:
        data[:, :, f] *= (np.where(A1 == ant, power ** 0.5, 1) * np.where(A2 == ant, power ** 0.5, 1))[:, None]


def judged(data):
    return AC.bad_in_set(AC.levels(A1, A2, data, 192 / AC.CHANNELS * KHZ24_10S))


def bad(data):
    return np.flatnonzero(judged(data) == 1).tolist()


@pytest.mark.parametrize('channels', [192, 48])
def test_a_set(channels):
    d = visibilities(channels)
    assert bad(d) == []
    scale(d, 2, 0.1)                                                             # weak
    scale(d, 5, 20.0)                                                            # strong
    d[((A1 == 11) | (A2 == 11)) & (A1 != A2)] *= 0.15                            # unconnected: its own power, nothing in common
    scale(d, 19, 0.1, feeds=(1,))                                                # one feed
    scale(d, 21, 0.6)                                                            # within the limits
    assert bad(d) == [2, 5, 11, 19] and not np.isnan(judged(d)).any()
    with pytest.raises(ValueError, match='50 channels'):
        AC.levels(A1, A2, d[:, :50] if channels > 50 else np.concatenate([d, d[:, :2]], axis=1), 1.0)


@pytest.mark.parametrize('channels', [192, 48])
def test_missing_data(channels):
    d = visibilities(channels)
    scale(d, 2, 0.1)
    of = lambda a: (A1 == a) | (A2 == a)                                         # noqa: E731
    d[of(7)] = 0                                                                 # nothing of it
    d[of(9)] = np.nan
    d[(A1 == 13) & (A2 == 13), :channels * 3 // 5] = 0                           # more than half of its autocorrelation
    d[of(15) & (A1 != A2), :channels * 3 // 5] = 0                               # more than half of its products
    d[(A1 == 17) & (A2 == 17), :channels * 11 // 20] = 0.2                       # less than half: judged by the rest
    d[of(17), :channels * 2 // 5] = 0
    d[of(20) & (A1 != A2)] *= 0.4
    d[np.flatnonzero(of(20) & (A1 != A2))[:10]] = 0
    got = judged(d)
    assert np.flatnonzero(np.isnan(got)).tolist() == [7, 9, 13, 15] and np.flatnonzero(got == 1).tolist() == [2]
    e = visibilities(channels)
    e[of(22) & (A1 != A2), :channels * 9 // 20] = 0                              # its products alone: the channels that are there count
    assert abs(AC.levels(A1, A2, e, 4 * KHZ24_10S)['cross'][22, 0] / 0.01 - 1) < 0.05
    d[A2 < 14] = 0                                                               # most of the array: no reference is made of it
    got = judged(d)
    assert np.isnan(got[:14]).all() and np.nansum(got) == 0
    e = visibilities(channels)
    whole = AC.levels(A1, A2, e, 4 * KHZ24_10S)['pair']
    e[:, :channels * 9 // 20] = 0
    assert abs(AC.levels(A1, A2, e, 4 * KHZ24_10S)['pair'] / whole - 1) < 0.03   # channels without data do not count as no signal
    assert np.isnan(judged(np.zeros_like(d))).all()


@pytest.mark.parametrize('channels', [192, 48])
def test_nothing_seen(channels):
    d = visibilities(channels, common=0)
    lev = AC.levels(A1, A2, d, 4 * KHZ24_10S)
    assert abs(lev['pair'] - 1) < 0.03 and (AC.bad_in_set(lev) == 1).all()
    assert AC.levels(A1, A2, visibilities(channels, common=0.002), 4 * KHZ24_10S)['pair'] > AC.NO_SIGNAL


@pytest.mark.parametrize('channels', [192, 48])
def test_a_faint_sky(channels):
    """Receivers with power that see no sky are found where the noise is the larger part of every product, and a third of such
    antennas does not make the array blind"""
    d, dead = visibilities(channels, common=0.0017), np.arange(1, N, 3)
    of = np.isin(A1, dead) | np.isin(A2, dead)
    d[of] = visibilities(channels, common=0, seed=2)[of]
    lev = AC.levels(A1, A2, d, 4 * KHZ24_10S)
    assert np.array_equal(np.flatnonzero(AC.bad_in_set(lev) == 1), dead) and AC.NO_SIGNAL < lev['pair'] < 2.5


def test_the_sets_read():
    files = {sb: [f'{sb}/{i:03d}' for i in range(358)] for sb in AC.SUBBANDS}
    assert AC.choose_sets(files) == [f'{sb}/{i:03d}' for two in ((89, 268), (0, 179)) for sb in ('32MHz', '55MHz', '73MHz') for i in two]
    del files['55MHz']
    assert [p.split('/')[0] for p in AC.choose_sets(files)[:6]] == ['32MHz'] * 2 + ['73MHz'] * 2 + ['41MHz'] * 2
    for some in ({'82MHz': files['82MHz'], '18MHz': files['18MHz']}, {'46MHz': files['46MHz']}):
        assert len(AC.choose_sets(some)) == 12 and len({p for p in AC.choose_sets(some)[:6]}) == 6
    assert len(AC.choose_sets({sb: ['x' + sb] for sb in AC.SUBBANDS})) == 6                     # one time only: six subbands
    assert AC.choose_sets({'46MHz': ['a', 'b']}) == ['a', 'b'] and AC.choose_sets({}) == []


PLACE = np.column_stack([np.r_[np.arange(40.0), 700.0 + 40 * np.arange(21)], np.zeros((61, 2))])            # antennas 40 to 60: far out


def levels_of(*antennas, pair=3.0, n=60, without=()):
    power, lost = np.ones((n, 2)), np.zeros((n, 2))
    power[list(antennas), 0] = 0
    lost[list(without), 1] = 0.6
    return {'power': power, 'cross': np.ones((n, 2)), 'lost': lost, 'pair': pair, 'place': PLACE[:n]}


@pytest.fixture
def sets(monkeypatch):
    """read_levels replaced by a dictionary {path: levels or an exception}"""
    have = {}

    def read(path, scratch=None):
        assert scratch == have.get('scratch')
        if isinstance(have[path], Exception):
            raise have[path]
        return have[path]
    monkeypatch.setattr(AC, 'read_levels', read)
    return have


def test_the_hour_by_its_sets(sets):
    P = [f'/r/{i}.ms' for i in range(6)]
    sets.update({p: levels_of(4, *([8] if i < 3 else []), *([9] if i < 2 else [])) for i, p in enumerate(P)})
    got = AC.check_sets(P, LOG)
    assert got['bad_correlator_numbers'] == [4, 8] and [r['bad'] for r in got['sets']] == [3, 3, 2, 1, 1, 1]
    sets[P[4]] = sets[P[5]] = OSError('short read')
    got = AC.check_sets(P, LOG)
    assert got['bad_correlator_numbers'] == [4, 8, 9] and 'short read' in got['sets'][5]['error']
    sets[P[3]] = OSError('short read')
    with pytest.raises(SubbandRefusal, match='3 sets of the hour can be used, 4 are needed') as e:
        AC.check_sets(P, LOG)
    assert e.value.step == 'bad antennas'
    with pytest.raises(SubbandRefusal, match='0 sets of the hour'):
        AC.check_sets([], LOG)
    # spare sets are read only for sets that cannot be used; one without data of half of the antennas is such a set
    spare = [f'/r/s{i}.ms' for i in range(6)]
    sets.update({p: levels_of(4, 5) for p in spare})
    sets[P[4]] = levels_of(4, without=range(30, 60))
    got = AC.check_sets(P + spare, LOG)
    assert [r['set'] for r in got['sets'] if 'error' not in r] == ['0.ms', '1.ms', '2.ms', 's0.ms', 's1.ms', 's2.ms']
    assert got['bad_correlator_numbers'] == [4, 5, 8] and 'no data of 30 of 60 antennas' in got['sets'][4]['error']
    # an antenna is judged by the sets with its data; one that none has data of is listed
    sets.update({p: levels_of(*([6] if i in (0, 1) else []), without=[7] + ([6] if i > 3 else [6, 8] if i == 3 else [])) for i, p in enumerate(P)})
    got = AC.check_sets(P, LOG)
    assert got['bad_correlator_numbers'] == [6, 7] and got['sets'][3] == {'set': '3.ms', 'bad': 0, 'without_data': 3, 'pair_over_noise': 3.0}
    # a set with another number of antennas cannot be used
    sets.update({p: levels_of(4, n=61 if i == 2 else 60) for i, p in enumerate(P)})
    got = AC.check_sets(P + spare, LOG)
    assert got['bad_correlator_numbers'] == [4] and '61 antennas, the sets before it have 60' in got['sets'][2]['error']
    assert len(got['sets']) == 7


def test_an_array_that_sees_nothing_refuses(sets):
    P = [f'/r/{i}.ms' for i in range(6)]
    sets.update({p: levels_of(4, pair=1.31 if i < 2 else 3.0) for i, p in enumerate(P)})
    assert AC.check_sets(P, LOG)['bad_correlator_numbers'] == [4]
    sets[P[5]] = levels_of(4, 9)                                                # one of the four that see: the two blind sets have no vote
    assert AC.check_sets(P, LOG)['bad_correlator_numbers'] == [4]
    sets[P[2]] = levels_of(4, pair=1.31)
    with pytest.raises(SubbandRefusal, match='more than half of the antennas are bad in 3 of 6 sets'):
        AC.check_sets(P, LOG)
    sets.update({p: levels_of(*range(32, 60)) for p in P})                      # 28 of 60 bad
    assert len(AC.check_sets(P, LOG)['bad_correlator_numbers']) == 28


@pytest.fixture
def store(monkeypatch):
    """The antenna-health store: {MJD: list}; as the real one it gives the last record before the time, or its latest when there is none"""
    have = {}

    def lookup(mjd, name, logger):
        t = max([k for k in have if k <= mjd] or have)
        return {'ms': name, 'requested_mjd': mjd, 'matched_health_mjd': t, 'gap_days': t - mjd, 'bad_correlator_numbers': have[t]}
    monkeypatch.setattr(PU, 'lookup_bad_antennas', lookup)
    return have


def test_the_record(store):
    store.update({61000.1: [1, 2], 61001.1: [2, 3], 61002.1: [9]})
    rec, passed = AC.usable_record(61001.5, '01h', [], LOG)
    assert rec['bad_correlator_numbers'] == [2, 3] and passed == [] and abs(rec['gap_days'] + 0.4) < 1e-6
    long = list(range(100, 291))                                                # 191 antennas
    store[61001.1] = long
    rec, passed = AC.usable_record(61001.5, '01h', range(195), LOG)             # 95 of them confirmed: one too few
    assert rec['bad_correlator_numbers'] == [1, 2] and abs(rec['gap_days'] + 1.4) < 1e-6 and rec['requested_mjd'] == 61001.5
    assert passed == [{'matched_health_mjd': 61001.1, 'listed': 191, 'confirmed': 95}]
    rec, passed = AC.usable_record(61001.5, '01h', range(196), LOG)             # 96 confirmed
    assert rec['bad_correlator_numbers'] == long and passed == []
    store[61001.1] = long[:90]                                                  # 90 need no confirmation
    assert AC.usable_record(61001.5, '01h', [], LOG)[0]['bad_correlator_numbers'] == long[:90]
    assert AC.usable_record(61016.0, '01h', [], LOG)[0]['matched_health_mjd'] == 61002.1        # 13.9 days
    for t in (61016.2, 61000.0):                                                # 14.1 days old; none before the time
        with pytest.raises(SubbandRefusal, match='no usable antenna-health record in the 14 days'):
            AC.usable_record(t, '01h', [], LOG)
    store[61016.0] = store[61002.1] = long                                      # the 14 days count from the hour, not from a record passed over
    with pytest.raises(SubbandRefusal, match='nearest: MJD 61002.100; passed over'):
        AC.usable_record(61016.2, '01h', [], LOG)
    store.clear()
    store.update({61000.0 + k: long for k in range(20)})
    with pytest.raises(SubbandRefusal, match="passed over: .*'listed': 191, 'confirmed': 0"):
        AC.usable_record(61019.5, '01h', [], LOG)


def test_a_store_that_does_not_answer_refuses(monkeypatch):
    def fail(*a):
        raise PU.MncLookupFailed('the store did not answer')
    monkeypatch.setattr(PU, 'lookup_bad_antennas', fail)
    with pytest.raises(PU.MncLookupFailed):
        AC.usable_record(61000.0, '01h', [], LOG)


def test_the_hours_list(store, sets, monkeypatch):
    start = datetime.datetime(2026, 12, 29, 3)
    asked = []

    def find(a, b, sb, logger, input_dir=None):
        asked.append(sb)
        assert (a, b, input_dir) == (start, start + datetime.timedelta(hours=1), '/in')
        return [] if sb == '55MHz' else [f'/r/{sb}/{i}.ms' for i in range(many)]
    many = 4
    monkeypatch.setattr(PU, 'find_archive_files_for_subband', find)
    sets.update({f'/r/{sb}/{i}.ms': levels_of(4, 8) for sb in AC.SUBBANDS for i in range(4)})
    sets['scratch'] = '/fast/x'
    store[61402.125] = [8, 50]
    got = AC.hour_antennas(start, start + datetime.timedelta(hours=1), '10h 2026-12-29', LOG, input_dir='/in', scratch='/fast/x')
    assert got['bad_correlator_numbers'] == [4, 8, 50] and got['in_record'] == [8, 50] and got['ms'] == '10h 2026-12-29'
    assert got['own_check']['bad_correlator_numbers'] == [4, 8] and got['records_passed_over'] == []
    assert abs(got['requested_mjd'] - (61403 + 3.5 / 24)) < 1e-9 and got['matched_health_mjd'] == 61402.125     # the hour's middle
    assert asked == ['32MHz', '55MHz', '73MHz', '41MHz'] and len(got['own_check']['sets']) == 6
    many = 358                                                                  # a whole hour: two sets in each of three subbands
    sets.update({f'/r/{sb}/{i}.ms': levels_of(4, 8) for sb in AC.SUBBANDS for i in range(many)})
    asked.clear()
    read = []
    monkeypatch.setattr(AC, 'check_sets', lambda paths, *a: read.extend(paths) or {'bad_correlator_numbers': [], 'sets': []})
    AC.hour_antennas(start, start + datetime.timedelta(hours=1), '10h 2026-12-29', LOG, input_dir='/in', scratch='/fast/x')
    assert asked == ['32MHz', '55MHz', '73MHz', '41MHz']
    assert [p.split('/')[2] for p in read[:6]] == ['32MHz'] * 2 + ['73MHz'] * 2 + ['41MHz'] * 2 and len(read) == 12
    monkeypatch.undo()


def test_an_hour_with_one_set_in_each_subband(store, sets, monkeypatch):
    """the search goes on to other subbands until the hour has enough"""
    start, asked = datetime.datetime(2026, 12, 29, 3), []
    monkeypatch.setattr(PU, 'find_archive_files_for_subband', lambda a, b, sb, logger, input_dir=None: asked.append(sb) or [f'/r/{sb}/0.ms'])
    sets.update({f'/r/{sb}/0.ms': levels_of(4, 8) for sb in AC.SUBBANDS})
    store[61402.125], sets['scratch'] = [8, 50], '/fast/x'
    got = AC.hour_antennas(start, start + datetime.timedelta(hours=1), '10h 2026-12-29', LOG, input_dir='/in', scratch='/fast/x')
    assert got['bad_correlator_numbers'] == [4, 8, 50] and len(got['own_check']['sets']) == 6 and len(asked) == 15


def hour_of(monkeypatch, store, sets, n=6):
    """An hour with n sets in each subband, all with antenna 4 bad; runs the check"""
    start = datetime.datetime(2026, 12, 29, 3)
    monkeypatch.setattr(PU, 'find_archive_files_for_subband', lambda a, b, sb, logger, input_dir=None: [f'/r/20261229_03{i:02d}00_{sb}.ms' for i in range(n)])
    sets.update({f'/r/20261229_03{i:02d}00_{sb}.ms': levels_of(4) for sb in AC.SUBBANDS for i in range(n)})
    store[61402.125] = [8]
    return lambda: AC.hour_antennas(start, start + datetime.timedelta(hours=1), '10h 2026-12-29', LOG)


def test_the_begin_and_the_end_of_an_hour(store, sets, monkeypatch):
    """one bad set is not enough in the middle of the hour, but it is at its begin or its end"""
    run = hour_of(monkeypatch, store, sets)
    at = lambda i, sb=32: f'/r/20261229_03{i:02d}00_{sb}MHz.ms'                 # noqa: E731
    sets[at(0)], sets[at(4)], sets[at(5)] = levels_of(4, 11), levels_of(4, 12), levels_of(4, 13, without=[14])
    got = run()
    assert got['bad_correlator_numbers'] == [4, 8, 11, 13] and got['own_check']['bad_correlator_numbers'] == [4]
    assert got['ends_check'] == {'bad_correlator_numbers': [4, 11, 13], 'sets': [{'set': '20261229_030000_32MHz.ms', 'bad': 2, 'vote': True},
                                                                                 {'set': '20261229_030500_32MHz.ms', 'bad': 2, 'vote': True}]}
    json.dumps(got)
    # a set that cannot be used: the same time in the next subband, then the time beside it
    sets[at(5)], sets[at(5, 55)] = OSError('short read'), levels_of(4, without=range(30, 60))
    sets[at(5, 73)] = levels_of(4, 15)
    assert run()['ends_check']['sets'][1]['set'] == '20261229_030500_73MHz.ms' and 15 in run()['bad_correlator_numbers']
    sets[at(5, 73)] = OSError('short read')
    assert run()['ends_check']['sets'][1]['set'] == '20261229_030400_32MHz.ms' and 12 in run()['bad_correlator_numbers']
    # most antennas bad, or the array sees nothing: no vote
    for lev in (levels_of(*range(31)), levels_of(4, 16, pair=1.3)):
        sets[at(0)] = lev
        got = run()
        assert got['bad_correlator_numbers'] == [4, 8, 12] and got['ends_check']['sets'][0]['vote'] is False


def test_no_usable_set_at_an_end_refuses(store, sets, monkeypatch):
    run = hour_of(monkeypatch, store, sets, 12)
    late = [f'/r/20261229_03{i:02d}00_{sb}.ms' for sb in ('32MHz', '55MHz', '73MHz') for i in (9, 10, 11)]
    sets.update({p: ValueError('broken') for p in late})
    with pytest.raises(SubbandRefusal, match="cannot be checked at the hour's end"):
        run()
    sets[late[4]] = OSError(errno.ESHUTDOWN, 'no answer')                       # the file system, not the hour: it is tried again
    with pytest.raises(RawUnreadable, match='cannot be read'):
        run()


def test_an_hour_without_its_long_baselines_is_refused(store, sets, monkeypatch):
    """20 of the 60 antennas are far out. Longer than 500 m: their baselines to the 40 inner ones, and some of their own"""
    far = lambda bad: AC.long_baselines(PLACE[:60], bad)                        # noqa: E731
    i, j = np.triu_indices(60, 1)
    long = np.abs(PLACE[i, 0] - PLACE[j, 0]) > 500
    assert far([]) == 1 and abs(far([59]) - (long & (j != 59)).sum() / long.sum()) < 1e-12 and far(range(40, 60)) == 0
    run = hour_of(monkeypatch, store, sets)
    assert run()['long_baselines'] == round(far([4, 8]), 3) > 0.9
    few = next(n for n in range(20) if far([4, 8, *range(40, 40 + n)]) < AC.MIN_LONG)
    assert 8 < few < 12
    store[61402.125] = [8, *range(40, 40 + few - 1)]
    assert AC.MIN_LONG <= run()['long_baselines'] < AC.MIN_LONG + 0.05
    store[61402.125] = [8, *range(40, 40 + few)]
    with pytest.raises(SubbandRefusal, match=r'0\.4\d of the baselines beyond 500 m have two good antennas, 0\.45 are needed') as e:
        run()
    assert e.value.step == 'bad antennas'


def test_the_reader(tmp_path, monkeypatch):
    ms = tmp_path / '20261229_030000_55MHz.ms'
    (ms / 'SPECTRAL_WINDOW').mkdir(parents=True)
    (ms / 'ANTENNA').mkdir()
    (ms / 'table.dat').write_text('x')
    with tarfile.open(str(ms) + '.tar', 'w') as t:
        t.add(str(ms), arcname=ms.name)
    data = np.zeros((len(A1), 192, 4), complex)
    data[:, :, [0, 3]] = visibilities()
    data[:, :, [1, 2]] = 7                                                      # the cross-hand products are not read as feeds
    opened = []

    class Table:
        def __init__(self, path, ack=True):
            assert os.path.isdir(path)
            opened.append(path)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def getcol(self, c):
            return {'ANTENNA1': A1, 'ANTENNA2': A2, 'DATA': data, 'EXPOSURE': np.full(len(A1), 10.01), 'POSITION': PLACE}[c]

        def getcell(self, c, row):
            return np.full(192, 23925.78)
    monkeypatch.setattr(sys.modules['casacore.tables'], 'table', Table)
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    want = AC.levels(A1, A2, data[:, :, [0, 3]], 4 * KHZ24_10S)
    for path in (str(ms), str(ms) + '.tar'):
        got = AC.read_levels(path, str(scratch))
        assert abs(got['pair'] - want['pair']) < 1e-6 and all(np.array_equal(got[k], want[k]) for k in ('power', 'cross', 'lost'))
        assert os.listdir(scratch) == [] and np.array_equal(got['place'], PLACE)
    assert opened[0].startswith(str(ms)) and opened[2] == str(ms / 'ANTENNA') and opened[3].startswith(str(scratch))
    with open(str(ms) + '.tar', 'r+b') as f:
        f.truncate(700)
    with pytest.raises(Exception):
        AC.read_levels(str(ms) + '.tar', str(scratch))
    assert os.listdir(scratch) == []


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
