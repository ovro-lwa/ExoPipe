#!/usr/bin/env python3
"""The night plan (exopipe/phase1/night_plan.py; design STEP5B_GPU_PHASE1_DESIGN_20261130.md R2-R3, approved 2026-12-27).
A small raw tree under pytest's tmp_path; the readers of measurement sets and calibration tables are replaced where casacore is
absent, and one test runs the real readers on small real tables where it is present.

1. One plan per band-hour with everything the engine needs, one night_plan.json naming every subband's status and reason.
2. Sets: by their start, each in exactly one hour; the Sun limits; an archived set without its real-time flags left out by name;
   a new hour with 214 of 358 sets refused, with 215 planned, sets cut by the Sun not counted; an archived one with 100 planned; 96 channels refused.
3. Antennas: a failed lookup, or a record more than 30 h away, refuses every subband.
4. Tables: the other time convention refuses the hour; a subband all flagged, absent, not finite or named by --unusable is a gap.
5. The engine: refused while its versions are not pinned, and always without the peel's guards and its flag on exact zeros.
6. A changed table, list or plan is found before the engine starts; an existing plan is never rewritten.
"""
import datetime
import json
import os
import shutil
import sys
import tarfile
import types

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')

for name, attrs in (('casacore', ()), ('casacore.tables', ('table',)), ('casatasks', ('casalog', 'concat', 'flagdata')), ('bdsf', ()),
                    ('h5py', ())):
    try:
        __import__(name)
    except ImportError:
        sys.modules[name] = types.ModuleType(name)
        for a in attrs:
            setattr(sys.modules[name], a, None)
HAVE_CASACORE = getattr(sys.modules['casacore.tables'], 'table', None) is not None

from exopipe.common.exclusions import SubbandRefusal                             # noqa: E402
from exopipe.phase1 import engine_settings as ES, line_channel_flag as LCF, night_plan as NP   # noqa: E402
from exopipe.phase2 import pipeline_utils as PU                                  # noqa: E402

DATE, LST, RUN = '2026-10-28', '01h', 'Run_T'
START, END = NP.hour_range(LST, DATE)                  # 06:26:38.9 to 07:26:29.1 UTC, the Sun far down


def axis(subband, channels):
    """CHAN_FREQ and CHAN_WIDTH (Hz) of a set of the subband on the correlator's grid"""
    i = [LCF.subband_label(k) for k in range(16)].index(subband)
    n = LCF.RAW_CHANNELS_PER_SUBBAND // channels
    first = LCF.RAW_CHANNEL_OFFSET + 192 * i + n * np.arange(channels)
    return (first + (n - 1) / 2) * LCF.RAW_CHANNEL_HZ, np.full(channels, n * LCF.RAW_CHANNEL_HZ)


def window(subband, flagged=0.1, finite=True):
    return {'freq': axis(subband, 48)[0], 'flagged': flagged, 'finite': finite, 'dead': [3]}


class Site:
    """A raw tree, two tables and the replaced readers"""
    def __init__(self, tmp_path, monkeypatch):
        self.raw, self.out, self.mp = str(tmp_path / 'raw'), str(tmp_path / 'plans'), monkeypatch
        monkeypatch.setenv('EXOPIPE_RAW_ROOT', self.raw)
        self.tables = {}
        for what in ('bp', 'xy'):
            self.tables[what] = str(tmp_path / f'{what}.tab')
            os.makedirs(self.tables[what] + '/SPECTRAL_WINDOW')
            for f in ('table.dat', 'table.lock', 'SPECTRAL_WINDOW/table.f0'):
                with open(os.path.join(self.tables[what], f), 'w') as h:
                    h.write(what + f)
        self.windows = {'bp': [window('41MHz'), window('50MHz')], 'xy': [window('41MHz', 0.0), window('50MHz', 0.0)]}
        self.model_time, self.channels, self.gap_days = 'start', {}, -0.4
        monkeypatch.setattr(NP, 'read_solutions', lambda p: {'model_time': self.model_time if p == self.tables['bp'] else 'start',
                                                              'windows': self.windows['bp' if p == self.tables['bp'] else 'xy']})
        monkeypatch.setattr(NP, 'set_channels', lambda p: self.channels[p.split('/')[-4]])
        monkeypatch.setattr(PU, 'lookup_bad_antennas', self.lookup)

    def lookup(self, mjd, name, logger):
        self.mjd = mjd
        return {'ms': name, 'requested_mjd': mjd, 'matched_health_mjd': mjd + self.gap_days, 'gap_days': self.gap_days,
                'bad_correlator_numbers': [10, 33]}

    def sets(self, subband, n, channels=192, first=None, flagmeta=True):
        """n sets every 10 s from the first (default: the hour's first); returns their paths"""
        self.channels[subband] = axis(subband, channels)
        t0, paths = first or START + datetime.timedelta(seconds=1), []
        for k in range(n):
            t = t0 + datetime.timedelta(seconds=10 * k)
            d = os.path.join(self.raw, subband, f'{t:%Y-%m-%d}', f'{t:%H}')
            os.makedirs(d, exist_ok=True)
            stem = os.path.join(d, f'{t:%Y%m%d_%H%M%S}_{subband}')
            paths.append(stem + ('.ms.tar' if channels == 192 else '_averaged.ms.tar'))
            for p in paths[-1:] + ([stem + '_flagmeta.bin'] if channels != 192 and flagmeta else []):
                open(p, 'w').close()
        return paths

    def plan(self, subbands=('41MHz', '50MHz'), run=RUN, **kw):
        kw.setdefault('engine', 'standin')
        return NP.plan_hour(LST, DATE, run, list(subbands), self.tables['bp'], self.tables['xy'], self.out, **kw)['subbands']

    def night(self, run=RUN):
        return os.path.join(self.out, LST, DATE, run, 'night_plan.json')


@pytest.fixture
def site(tmp_path, monkeypatch):
    return Site(tmp_path, monkeypatch)


def test_a_plan_holds_everything_the_engine_needs(site):
    raw, archived = site.sets('41MHz', 358), site.sets('50MHz', 355, channels=48)
    got = site.plan()
    assert {sb: (r['status'], r['sets']) for sb, r in got.items()} == {'41MHz': ('planned', 358), '50MHz': ('planned', 355)}
    assert json.load(open(site.night()))['subbands'] == got
    p, q = NP.load_plan(site.night(), '41MHz'), NP.load_plan(site.night(), '50MHz')
    assert p['sets']['files'] == raw and q['sets']['files'] == archived
    assert (p['sets']['channels'], p['sets']['chanbin'], p['sets']['archived']) == (192, 4, False)
    assert (q['sets']['channels'], q['sets']['chanbin'], q['sets']['archived']) == (48, 1, True)
    assert not p['flags_before_peel']['realtime_flags'] and q['flags_before_peel']['realtime_flags']
    assert p['antennas']['bad_correlator_numbers'] == [10, 33]
    middle = datetime.datetime(1858, 11, 17) + datetime.timedelta(days=site.mjd)
    assert abs((middle - (START + (END - START) / 2)).total_seconds()) < 0.01
    # the listed line channels of 50 MHz: raw 77, 78, 82, 91, 117, 161, held by the coarse channels 19, 20, 22, 29, 40
    lines = q['flags_before_peel']['line_channels']
    assert lines['raw_channels'] == [77, 78, 82, 91, 117, 161] and lines['set_channels'] == [19, 20, 22, 29, 40]
    assert lines['list_sha256'] == LCF.LIST_SHA256
    known = p['flags_before_peel']['known_bad_baselines']
    assert known['list_version'] == 2 and known['pairs'] == 741
    assert p['engine']['peel'] == {'maxiter': 5, 'residual_guard': True, 'guard_uvmask': True, 'flag_zero': True, 'peel_fast': False,
                                   'save_solutions': 'sky,rfi'}
    assert not any(p['engine']['switches'].values()) and p['engine']['time_convention'] == 'start'
    assert {k: (t['path'], t['sha256']) for k, t in p['tables'].items()} == {
        k: (site.tables[s], NP.table_sha256(site.tables[s])) for k, s in (('bandpass', 'bp'), ('xy', 'xy'))}
    NP.check_inputs(p)


def test_a_set_belongs_to_the_hour_it_starts_in(site):
    """Sets starting 9 s and 4 s before the hour, 0.1 s after its start, and 4 s before and 1 s after its end; the CPU route's
    finder, which takes the middle of the set, would give the second to this hour and the fourth to the next"""
    t = [START + datetime.timedelta(seconds=s) for s in (-8.9, -3.9, 0.1)] + [END + datetime.timedelta(seconds=s) for s in (-4, 1)]
    want = [site.sets('41MHz', 1, channels=48, first=x)[0] for x in t]
    site.plan(['41MHz'])
    assert NP.load_plan(site.night(), '41MHz')['sets']['files'] == want[2:4]


@pytest.mark.parametrize('n,channels,status', [(214, 192, 'refused'), (215, 192, 'planned'), (100, 48, 'planned'), (0, 192, 'refused')])
def test_more_than_40_percent_missing_refuses_a_new_hour_only(site, n, channels, status):
    site.sets('41MHz', n, channels=channels)
    r = site.plan(['41MHz'])['41MHz']
    assert r['status'] == status, r
    if n == 214:
        assert r['reason'] == 'more than 40% of the sets are missing: 214 of the 358 sets that the hour has within the Sun limits (214 found, 0 cut by the Sun limits)'


def test_sun_limits_are_production_s():
    """OVRO, 2026-10-28: the Sun passes -12 deg rising at 13:11 UTC and -18 deg setting at 02:27 UTC (within a few minutes)"""
    day = datetime.datetime(2026, 10, 28)
    minutes = np.arange(0, 24 * 60, 2)
    ok = NP.sun_ok([day + datetime.timedelta(minutes=int(m)) for m in minutes])
    dark = minutes[ok]
    assert abs(dark.min() - 147) < 8 and abs(dark.max() - 791) < 8, (dark.min(), dark.max())
    assert ok[(minutes > 160) & (minutes < 780)].all()


@pytest.mark.parametrize('n,status', [(358, 'planned'), (125, 'planned'), (110, 'refused')])
def test_sets_the_sun_cuts_are_not_missing(site, monkeypatch, n, status):
    """The Sun limits end 2000 s into the hour, which leaves 200 of its 358 sets: 60 % of these are 120"""
    site.sets('41MHz', n)
    monkeypatch.setattr(NP, 'sun_ok', lambda starts: np.array([(t - START).total_seconds() < 2000 for t in starts]))
    r = site.plan(['41MHz'])['41MHz']
    assert r['status'] == status, r
    if n == 358:
        s = NP.load_plan(site.night(), '41MHz')['sets']
        assert (s['count'], s['expected'], s['found'], s['cut_by_sun']) == (200, 200, 358, 158)
    monkeypatch.setattr(NP, 'sun_ok', lambda starts: np.zeros(len(starts), bool))
    assert 'the Sun is above the Phase 1 limits in all' in site.plan(['41MHz'], run='Run_day')['41MHz']['reason']


def test_archived_sets_without_real_time_flags_are_left_out_by_name(site):
    paths = site.sets('50MHz', 300, channels=48)
    os.remove(NP.flagmeta_path(paths[7]))
    assert site.plan(['50MHz'])['50MHz']['sets'] == 299
    s = NP.load_plan(site.night(), '50MHz')['sets']
    assert s['without_flagmeta'] == [os.path.basename(paths[7])] and paths[7] not in s['files']


def test_a_set_of_48_channels_without_averaged_in_its_name_has_no_real_time_flags(site):
    paths = site.sets('50MHz', 300, channels=48)
    other = paths[9].replace('_averaged', '')
    os.rename(paths[9], other)
    assert NP.flagmeta_path(other) is None and site.plan(['50MHz'])['50MHz']['sets'] == 299
    s = NP.load_plan(site.night(), '50MHz')['sets']
    assert s['without_flagmeta'] == [os.path.basename(other)] and other not in s['files']


def test_other_channel_counts_are_refused(site):
    site.sets('41MHz', 358, channels=96)
    r = site.plan(['41MHz'])['41MHz']
    assert r['status'] == 'refused' and '96 channels, not 192 or 48' in r['reason'], r


@pytest.mark.parametrize('case', ['lookup fails', 'record 31 h away', 'other time convention', 'engine not pinned', 'guard off',
                                  'zeros not flagged', 'no XY table'])
def test_what_every_subband_shares_refuses_the_hour(site, monkeypatch, case):
    site.sets('41MHz', 358)
    site.sets('50MHz', 358)
    kw = {}
    if case == 'lookup fails':
        def fail(*a):
            raise PU.MncLookupFailed('the store did not answer')
        monkeypatch.setattr(PU, 'lookup_bad_antennas', fail)
    elif case == 'record 31 h away':
        site.gap_days = 31 / 24
    elif case == 'other time convention':
        site.model_time = 'middle'
    elif case == 'engine not pinned':
        kw['engine'] = 'gsi'
    elif case == 'guard off':
        monkeypatch.setitem(ES.PEEL, 'guard_uvmask', False)
    elif case == 'zeros not flagged':
        monkeypatch.delitem(ES.PEEL, 'flag_zero')
    else:
        shutil.rmtree(site.tables['xy'])
    got = site.plan(**kw)
    want = {'lookup fails': 'did not answer', 'record 31 h away': '31.0 h from the hour', 'other time convention': 'made with the middle',
            'engine not pinned': 'not pinned', 'guard off': 'guard_uvmask is not on',
            'zeros not flagged': 'flag_zero is not on', 'no XY table': 'is not a directory'}[case]
    assert [r['status'] for r in got.values()] == ['refused'] * 2 and all(want in r['reason'] for r in got.values()), got
    assert os.listdir(os.path.dirname(site.night())) == ['night_plan.json']


@pytest.mark.parametrize('case', ['all flagged', 'absent', 'not finite', 'named by the operator'])
def test_a_subband_without_usable_solutions_is_a_gap_by_name(site, case):
    site.sets('41MHz', 358)
    site.sets('50MHz', 358)
    site.windows['bp'][0] = window('41MHz', flagged=1.0 if case == 'all flagged' else 0.1, finite=case != 'not finite')
    if case == 'absent':
        del site.windows['bp'][0]
    got = site.plan(unusable={'41MHz': 'phases 21 deg from the template'} if case == 'named by the operator' else None)
    assert got['41MHz']['status'] == 'gap' and got['50MHz']['status'] == 'planned', got
    assert {'all flagged': 'is flagged', 'absent': '0 spectral windows', 'not finite': 'is not a number',
            'named by the operator': '21 deg'}[case] in got['41MHz']['reason']
    with pytest.raises(SubbandRefusal, match='41MHz is not planned .gap'):
        NP.load_plan(site.night(), '41MHz')


def test_changes_after_the_plan_are_found(site):
    site.sets('41MHz', 358)
    site.plan(['41MHz'])
    p = NP.load_plan(site.night(), '41MHz')
    with open(site.tables['bp'] + '/table.lock', 'w') as f:            # casacore's own lock file: not a change
        f.write('opened again')
    NP.check_inputs(p)
    with open(site.tables['bp'] + '/SPECTRAL_WINDOW/table.f0', 'a') as f:
        f.write('x')
    with pytest.raises(SubbandRefusal, match='bp.tab changed after the plan'):
        NP.check_inputs(p)
    q = json.loads(json.dumps(p))
    q['tables'] = {}
    q['flags_before_peel']['known_bad_baselines']['list_sha256'] = '0' * 64
    with pytest.raises(SubbandRefusal, match='known_bad_baselines.json changed'):
        NP.check_inputs(q)
    path = os.path.join(os.path.dirname(site.night()), '41MHz.json')
    with open(path, 'a') as f:
        f.write(' ')
    with pytest.raises(SubbandRefusal, match='sha256 differs'):
        NP.load_plan(site.night(), '41MHz')


def test_a_plan_is_never_rewritten_and_an_unfinished_one_is_cleared(site):
    site.sets('41MHz', 358)
    where = os.path.dirname(site.night())
    os.makedirs(where)
    for name in ('50MHz.json', 'notes.json'):                          # a run died before night_plan.json; not this program's
        open(os.path.join(where, name), 'w').close()
    site.plan(['41MHz'])
    assert sorted(os.listdir(where)) == ['41MHz.json', 'night_plan.json', 'notes.json']
    with pytest.raises(SubbandRefusal, match='never rewritten'):
        site.plan(['41MHz'])


def test_program_exit_status(site):
    site.sets('41MHz', 358)
    args = ['--date', DATE, '--lst', LST, '--bp_table', site.tables['bp'], '--xy_table', site.tables['xy'], '--out', site.out,
            '--subbands', '41MHz', '--raw_root', site.raw]
    assert NP.main(args + ['--run_label', 'A', '--engine', 'standin']) == 0
    assert NP.main(args + ['--run_label', 'A', '--engine', 'standin']) == 3      # the plan exists
    assert NP.main(args + ['--run_label', 'B']) == 3                             # the real engine is not pinned
    with pytest.raises(SystemExit):
        NP.main(args + ['--run_label', 'C', '--unusable', '41MHz'])


@pytest.mark.skipif(not HAVE_CASACORE, reason='casacore is not installed')
def test_the_real_readers(tmp_path):
    from casacore.tables import makearrcoldesc, makescacoldesc, maketabdesc, table
    f41, w41 = axis('41MHz', 48)
    f50, _ = axis('50MHz', 48)

    def spw(path, freqs):
        with table(path, maketabdesc([makearrcoldesc('CHAN_FREQ', 0.0, ndim=1), makearrcoldesc('CHAN_WIDTH', 0.0, ndim=1)]),
                   nrow=len(freqs), ack=False) as s:
            for i, f in enumerate(freqs):
                s.putcell('CHAN_FREQ', i, f)
                s.putcell('CHAN_WIDTH', i, np.full(f.size, w41[0]))
    cal = str(tmp_path / 'c.B')
    with table(cal, maketabdesc([makescacoldesc('SPECTRAL_WINDOW_ID', 0), makescacoldesc('ANTENNA1', 0), makearrcoldesc('CPARAM', 0j, ndim=2),
                                 makearrcoldesc('FLAG', False, ndim=2)]), nrow=6, ack=False) as t:
        for r in range(6):                                              # window 0: antenna 1 flagged and nan; window 1: a nan in use
            g, fl = np.ones((48, 2), complex), np.zeros((48, 2), bool)
            if r == 1:
                g[:], fl[:] = np.nan, True
            if r == 5:
                g[0, 0] = np.nan
            for c, v in (('SPECTRAL_WINDOW_ID', r // 3), ('ANTENNA1', r % 3), ('CPARAM', g), ('FLAG', fl)):
                t.putcell(c, r, v)
    spw(cal + '/SPECTRAL_WINDOW', [f41, f50])
    rec = NP.read_solutions(cal)
    assert rec['model_time'] == 'start' and [(round(w['flagged'], 3), w['finite'], w['dead']) for w in rec['windows']] == [
        (0.333, True, [1]), (0.0, False, [])]
    assert np.array_equal(rec['windows'][1]['freq'], f50)
    before = NP.table_sha256(cal)
    with table(cal, ack=False, readonly=False) as t:
        t.putkeyword('ModelTime', 'middle')
    assert NP.read_solutions(cal)['model_time'] == 'middle' and NP.table_sha256(cal) != before
    ms = str(tmp_path / '20261028_062640_41MHz.ms')
    with table(ms, maketabdesc([makescacoldesc('TIME', 0.0)]), nrow=1, ack=False):
        pass
    spw(ms + '/SPECTRAL_WINDOW', [f41])
    with tarfile.open(ms + '.tar', 'w') as t:
        t.add(ms, arcname=os.path.basename(ms))
    for p in (ms, ms + '.tar'):
        freq, width = NP.set_channels(p)
        assert np.array_equal(freq, f41) and np.array_equal(width, w41)
    with open(ms + '.tar', 'r+b') as f:
        f.truncate(2000)
    with pytest.raises(SubbandRefusal, match='channels could not be read'):
        NP.set_channels(ms + '.tar')


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
