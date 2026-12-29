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
7. The calibration record: names the table, its time and every subband's status; whatever does not agree refuses the hour, an
   'unusable' subband is a gap, and the plan says how much of a subband came from the template.
8. The turned antennas that stay out of Stokes V: from the day after the last normal one until the repair, by whole hours; a list
   that cannot be read refuses the hour; none before the day from which Gregg's ruling holds.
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
        turned_list(monkeypatch, tmp_path, [dict(TURNED[0], **_days('2024-02-13', '2024-04-19'), repaired='2024-05-01T00:00:00Z')])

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
        bp = None if kw.get('cal_record') else self.tables['bp']
        return NP.plan_hour(LST, DATE, run, list(subbands), bp, self.tables['xy'], self.out, **kw)['subbands']

    def record(self, change=lambda r: None, number=''):
        """The calibration's record of the bandpass table, as its sample of 2026-12-27; change(record) before it is written"""
        rows = [dict(subband=sb, mhz=0.0, status=s, reason='', antennas=301, antennas_filled=1, channels_filled=3, filled=f)
                for sb, s, f in (('41MHz', 'solved', 0.0), ('50MHz', 'partly_filled', 0.0161))]
        rec = {'format': 1, 'night': DATE, 'table': self.tables['bp'], 'sha256': NP.table_sha256(self.tables['bp']), 'kind': 'night',
               'reason': 'best run', 'valid_from': '2026-10-28T00:41:16Z', 'valid_to': '2026-10-28T20:00:00Z', 'commit': '6314d46',
               'runs': [], 'model_time': 'start', 'settings_file': 's.mat', 'run': 'calibration_2026-10-28_21h.B', 'subbands': rows}
        change(rec)
        path = os.path.join(os.path.dirname(self.tables['bp']), f'calibration_table_{DATE}{number}.json')
        with open(path, 'w') as f:
            json.dump(rec, f)
        return path

    def night(self, run=RUN):
        return os.path.join(self.out, LST, DATE, run, 'night_plan.json')


@pytest.fixture
def site(tmp_path, monkeypatch):
    return Site(tmp_path, monkeypatch)


TURNED = [{'index': 349, 'name': 'LWA264', 'turn_deg': 7.4, 'last_normal': '2026-02-13', 'first_turned': '2026-04-19', 'repaired': None},
          {'index': 22, 'name': 'LWA330', 'turn_deg': 7.2, 'last_normal': None, 'first_turned': '2026-04-19', 'repaired': None}]


def _days(last_normal, first_turned):
    return {'last_normal': last_normal, 'first_turned': first_turned}


def turned_list(monkeypatch, tmp_path, rows):
    path = tmp_path / 'turned.json'
    path.write_text(rows if isinstance(rows, str) else json.dumps({'antennas': rows}))
    monkeypatch.setattr(ES, 'TURNED_ANTENNAS', str(path))
    return str(path)


@pytest.mark.parametrize('change,out', [                                         # the hour: 2026-10-28 06:26:38.9 to 07:26:29.1 UTC
    ({}, True), (_days('2026-10-27', '2026-11-14'), True), (_days('2026-10-28', '2026-11-14'), False),
    (_days('2026-10-28', '2026-10-28'), True), (_days(None, '2026-10-28'), True), (_days(None, '2026-10-29'), False),
    ({'repaired': '2026-10-28T06:26:38Z'}, False), ({'repaired': '2026-10-28T06:26:39Z'}, True),
    ({'repaired': '2026-10-28T07:30:00Z'}, True)])
def test_a_turned_antenna_stays_out_of_stokes_v_until_its_repair(site, monkeypatch, tmp_path, change, out):
    path = turned_list(monkeypatch, tmp_path, [dict(TURNED[0], **change), TURNED[1]])
    site.sets('41MHz', 358)
    site.plan(('41MHz',))
    got = NP.load_plan(site.night(), '41MHz')['stokes_v_without']
    assert got['correlator_numbers'] == ([22, 349] if out else [22])
    assert {r['name'] for r in got['antennas']} == ({'LWA264', 'LWA330'} if out else {'LWA330'})
    assert (got['list_path'], got['list_sha256']) == (path, NP._file_sha256(path))


def test_an_antenna_that_turned_during_the_hour_stays_out(monkeypatch, tmp_path):
    """An hour over midnight UTC, and an antenna that is known to be turned from the second day on"""
    turned_list(monkeypatch, tmp_path, [dict(TURNED[0], **_days('2026-10-29', '2026-11-14'))])
    midnight = datetime.datetime(2026, 10, 30)
    for start, numbers in ((midnight - MINUTES(30), [349]), (midnight - MINUTES(60), []), (midnight, [349])):
        assert NP.turned_antennas(start, start + MINUTES(60))['correlator_numbers'] == numbers


def test_an_antenna_that_turned_again_has_two_rows(monkeypatch, tmp_path):
    """Repaired at noon and turned again the same day: out before the repair, as before, and after it"""
    turned_list(monkeypatch, tmp_path, [dict(TURNED[0], repaired='2026-10-28T12:00:00Z'), dict(TURNED[0], **_days('2026-10-28', '2026-10-28'))])
    for hour, date in ((6, 28), (18, 28), (6, 29)):
        start = datetime.datetime(2026, 10, date, hour)
        assert NP.turned_antennas(start, start + MINUTES(60))['correlator_numbers'] == [349]


@pytest.mark.parametrize('rows', ['', '{}', '{"antennas": ""}', [], [dict(TURNED[0], index='349')], [dict(TURNED[0], index=352)],
                                  [dict(TURNED[0], index=True)],
                                  [{k: v for k, v in TURNED[0].items() if k != 'repaired'}],
                                  [dict(TURNED[0], last_normal='13 Feb 2026')], [dict(TURNED[0], **_days(None, None))],
                                  [dict(TURNED[0], **_days('2027-02-13', '2026-04-19'))],                  # a wrong year
                                  [dict(TURNED[0], repaired='2026-03-10T12:00:00Z')],                      # of an earlier turn
                                  [dict(TURNED[0], repaired='2026-10-28')]])                               # before or after the hour?
def test_a_list_of_turned_antennas_that_cannot_be_used_refuses_the_hour(site, monkeypatch, tmp_path, rows):
    turned_list(monkeypatch, tmp_path, rows)
    site.sets('41MHz', 358)
    assert all(r['status'] == 'refused' and 'list of turned antennas' in r['reason'] for r in site.plan().values())


@pytest.mark.parametrize('date,numbers', [('2024-12-29', []), ('2025-06-01', [52]), ('2025-07-02', []), ('2026-02-13', []), ('2026-05-01', [349]),
                                          ('2026-12-29', [52, 349])])
def test_archived_nights_follow_the_windows_of_the_list(monkeypatch, tmp_path, date, numbers):
    """Gregg 2026-12-29: antennas are omitted 'from the windows affected', whether the night is new or archived"""
    again = dict(TURNED[0], index=52)
    turned_list(monkeypatch, tmp_path, [TURNED[0], dict(again, **_days('2025-05-01', '2025-05-20'), repaired='2025-07-01T18:00:00Z'),
                                        dict(again, **_days('2026-11-01', '2026-11-14'))])
    start = datetime.datetime.strptime(date, '%Y-%m-%d') + MINUTES(300)
    assert NP.turned_antennas(start, start + MINUTES(60))['correlator_numbers'] == numbers


LATER_LISTS = {'another antenna': ([dict(TURNED[0], index=52)] + TURNED, r'\[22, 52, 349\] stay out .* planned \[22, 349\]'),
               'repaired before the hour': ([dict(TURNED[0], repaired='2026-10-28T01:00:00Z'), TURNED[1]], r'\[22\] stay out'),
               'all repaired before the hour': ([dict(r, repaired='2026-10-28T01:00:00Z') for r in TURNED], 'none stay out'),
               'emptied': ([], 'cannot be used'), 'damaged': ('{"antennas": [', 'cannot be used'),
               'repaired after the hour': ([dict(r, repaired='2026-10-28T19:00:00Z') for r in TURNED], None),
               'turned after the hour': (TURNED + [dict(TURNED[0], index=52, **_days('2026-10-28', '2026-10-30'))], None)}


@pytest.mark.parametrize('case', sorted(LATER_LISTS))
def test_the_list_of_turned_antennas_is_read_again_when_the_engine_starts(site, monkeypatch, tmp_path, case):
    turned_list(monkeypatch, tmp_path, TURNED)
    site.sets('41MHz', 358)
    site.plan(('41MHz',))
    plan = NP.load_plan(site.night(), '41MHz')
    NP.check_inputs(plan)
    rows, said = LATER_LISTS[case]
    turned_list(monkeypatch, tmp_path, rows)
    if said is None:
        return NP.check_inputs(plan)
    with pytest.raises(SubbandRefusal, match=said):
        NP.check_inputs(plan)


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


def test_the_calibration_record_names_the_table(site):
    for sb in ('41MHz', '50MHz'):
        site.sets(sb, 358)
    path = site.record()
    got = site.plan(cal_record=path)
    assert [r['status'] for r in got.values()] == ['planned'] * 2, got
    plan = NP.load_plan(site.night(), '50MHz')
    bp = plan['tables']['bandpass']
    assert (bp['path'], bp['sha256']) == (site.tables['bp'], NP.table_sha256(site.tables['bp']))
    assert bp['calibration'] == {'record': path, 'record_sha256': NP._file_sha256(path), 'kind': 'night', 'run': 'calibration_2026-10-28_21h.B',
                                 'commit': '6314d46', 'status': 'partly_filled', 'filled_fraction': 0.0161, 'reason': 'best run'}
    assert 'calibration' not in plan['tables']['xy']
    NP.check_inputs(plan)


def _set(**kw):
    return lambda r: r.update(kw)


UTC = '%Y-%m-%dT%H:%M:%SZ'
RECORD_REFUSED = {
    'no table': (_set(table=None, sha256=None, kind='none', valid_from=None, valid_to=None, reason='no run passed'), 'names no table: no run passed'),
    'ends in the hour': (_set(valid_to=(END - datetime.timedelta(minutes=1)).strftime(UTC)), 'not for the whole of'),
    'starts in the hour': (_set(valid_from=(START + datetime.timedelta(minutes=1)).strftime(UTC)), 'not for the whole of'),
    'other table': (_set(sha256='a' * 64), 'is not the recorded one: sha256'),
    'other time': (_set(model_time='middle'), 'is not the recorded one: model_time'),
    'other format': (_set(format=2), 'format 2, not 1'),
    'no commit': (lambda r: r.pop('commit'), "KeyError: 'commit'"),
    'no status': (lambda r: r['subbands'][0].update(status=''), "nothing given for ['status']"),
    'time not a time': (_set(valid_to='tomorrow'), 'cannot be used: ValueError')}


@pytest.mark.parametrize('case', sorted(RECORD_REFUSED))
def test_a_calibration_record_that_does_not_fit_refuses_the_hour(site, case):
    change, said = RECORD_REFUSED[case]
    site.sets('41MHz', 358)
    got = site.plan(subbands=['41MHz'], cal_record=site.record(change))
    assert got['41MHz']['status'] == 'refused' and said in got['41MHz']['reason'], got


def test_a_table_holds_to_the_second_of_its_time(site):
    site.sets('41MHz', 358)
    later = (END + datetime.timedelta(seconds=1)).strftime(UTC)
    assert site.plan(subbands=['41MHz'], cal_record=site.record(_set(valid_from=START.strftime(UTC), valid_to=later)))['41MHz']['status'] == 'planned'


@pytest.mark.parametrize('change, status, said', [
    (lambda r: r['subbands'][1].update(status='unusable', reason='too few antennas'), 'gap', '50MHz is unusable: too few antennas'),
    (lambda r: r['subbands'][1].update(status='maybe'), 'refused', "says ['maybe'] for 50MHz"),
    (lambda r: r['subbands'].pop(1), 'refused', 'says [] for 50MHz')])
def test_a_subband_s_status_in_the_record_decides_for_it_alone(site, change, status, said):
    for sb in ('41MHz', '50MHz'):
        site.sets(sb, 358)
    got = site.plan(cal_record=site.record(change))
    assert got['41MHz']['status'] == 'planned' and got['50MHz']['status'] == status and said in got['50MHz']['reason'], got


def test_a_record_made_by_changed_code_is_for_tests_only(site):
    cal = NP.calibration_record(site.record(_set(commit='6314d46-dirty')), START, END)
    assert NP.open_recorded_table(cal, 'standin')['path'] == site.tables['bp']
    with pytest.raises(SubbandRefusal, match='made by changed code'):
        NP.open_recorded_table(cal, 'gsi')


def test_the_highest_number_is_the_newest_record(site):
    first = site.record()
    paths = [first] + [site.record(number=n) for n in ('_2', '_10', '_9')]
    other = first.replace(DATE, '2026-10-29')
    shutil.copy(first, other)
    assert all(NP.night_records(p) == [paths[2], paths[3], paths[1], first] for p in paths) and NP.night_records(other) == [other]
    os.remove(first)
    assert NP.night_records(first)[0] == paths[2] and NP.night_records('/no/such/record.json') == ['/no/such/record.json']


def _new_table_from(when):
    return _set(valid_from=when.strftime(UTC), sha256='b' * 64)


MINUTES = lambda n: datetime.timedelta(minutes=n)
LATER = {'a restart after the hour, new table': (_new_table_from(END + MINUTES(30)), None),
         'a restart at the end of the hour': (_new_table_from(END + datetime.timedelta(seconds=1)), None),
         'a restart in the hour, new table': (_new_table_from(START + MINUTES(30)), 'not for the whole of'),
         'a restart after the hour, no new table': (_set(table=None, valid_from=(END + MINUTES(30)).strftime(UTC), valid_to=None), None),
         'a restart in the hour, no new table': (_set(table=None, valid_from=(START + MINUTES(9)).strftime(UTC)), 'names no table'),
         'no table and no time': (_set(table=None, valid_from=None, valid_to=None), 'names no table'),
         'the same again': (_set(reason='more runs'), None),
         'a restart in the hour': (_set(valid_to=(END - datetime.timedelta(minutes=9)).strftime(UTC)), 'not for the whole of'),
         'a restart after the hour': (_set(valid_to=(END + datetime.timedelta(minutes=9)).strftime(UTC)), None),
         'another table': (_set(sha256='b' * 64), 'now names another bandpass table'),
         'no table': (_set(table=None), 'names no table'),
         'this subband unusable': (lambda r: r['subbands'][0].update(status='unusable'), '41MHz is unusable'),
         'the other subband unusable': (lambda r: r['subbands'][1].update(status='unusable'), None)}


@pytest.mark.parametrize('case', sorted(LATER))
def test_a_later_record_is_read_when_the_engine_starts(site, case):
    site.sets('41MHz', 358)
    site.plan(subbands=['41MHz'], cal_record=site.record())
    plan = NP.load_plan(site.night(), '41MHz')
    change, said = LATER[case]
    site.record(change, '_2')
    if said is None:
        return NP.check_inputs(plan)
    with pytest.raises(SubbandRefusal, match=said):
        NP.check_inputs(plan)


@pytest.mark.parametrize('restart, number', [(END + MINUTES(30), ''), (START + MINUTES(30), None), (START - MINUTES(30), '_2')])
def test_a_restart_in_the_night_leaves_the_hours_before_it_their_table(site, restart, number):
    site.sets('41MHz', 358)
    first = site.record()
    site.record(_set(valid_from=restart.strftime(UTC)), '_2')
    got = site.plan(subbands=['41MHz'], cal_record=first)['41MHz']
    if number is None:
        assert got['status'] == 'refused' and '_2.json holds from' in got['reason'], got
        return
    assert got['status'] == 'planned', got
    assert NP.load_plan(site.night(), '41MHz')['tables']['bandpass']['calibration']['record'] == first.replace('.json', number + '.json')


def test_one_table_or_one_record_not_both_nor_none(site):
    for bp, rec in ((site.tables['bp'], site.record()), (None, None)):
        with pytest.raises(ValueError, match='one of the two'):
            NP.plan_hour(LST, DATE, RUN, ['41MHz'], bp, site.tables['xy'], site.out, engine='standin', cal_record=rec)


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
    with pytest.raises(SystemExit):                                              # a table and a record
        NP.main(args + ['--run_label', 'D', '--engine', 'standin', '--cal_record', site.record()])
    k = args.index('--bp_table')
    assert NP.main(args[:k] + ['--cal_record', site.record()] + args[k + 2:] + ['--run_label', 'E', '--engine', 'standin']) == 0
    assert NP.load_plan(site.night('E'), '41MHz')['tables']['bandpass']['calibration']['status'] == 'solved'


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
