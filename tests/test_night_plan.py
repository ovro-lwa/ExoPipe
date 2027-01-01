#!/usr/bin/env python3
"""The night plan (exopipe/phase1/night_plan.py; design STEP5B_GPU_PHASE1_DESIGN_20261130.md R2-R3, approved 2026-12-27).
A small raw tree under pytest's tmp_path; the readers of measurement sets and calibration tables are replaced where casacore is
absent, and one test runs the real readers on small real tables where it is present.

1. One plan per band-hour with everything the engine needs, one night_plan.json naming every subband's status and reason.
2. Sets: by their start, each in exactly one hour; the Sun limits; an archived set without its real-time flags left out by name;
   a new hour with 214 of 358 sets refused, with 215 planned, sets cut by the Sun not counted; an archived one with 100 planned; 96 channels refused.
3. Antennas: the health record's and our own check's; a failed lookup, or no record of the 14 days before, refuses every subband.
4. Tables: the other time convention refuses the hour; a subband all flagged, absent, not finite or named by --unusable is a gap.
5. The engine: refused while its versions are not pinned, and always without the peel's guards and its flag on exact zeros.
6. A changed table, list or plan is found before the engine starts; an existing plan is never rewritten.
7. The calibration record: names the table, its time and every subband's status; whatever does not agree refuses the hour, an
   'unusable' subband is a gap, and the plan says how much of a subband came from the template.
8. The turned antennas that stay out of Stokes V: from the day after the last normal one until the repair, by whole hours, on
   new and archived nights alike; a list that cannot be read refuses the hour.
"""
import datetime
import errno
import hashlib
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
from exopipe.phase1 import antenna_check as AC, engine_settings as ES, line_channel_flag as LCF, night_plan as NP, sky_prior as SP   # noqa: E402
from exopipe.phase2 import pipeline_utils as PU                                  # noqa: E402

DATE, LST, RUN = '2026-10-28', '01h', 'Run_T'
REAL_SET_CHANNELS = NP.set_channels
START, END = NP.hour_range(LST, DATE)                  # 06:26:38.9 to 07:26:29.1 UTC, the Sun far down


def axis(subband, channels):
    """CHAN_FREQ and CHAN_WIDTH (Hz) of a set of the subband on the correlator's grid"""
    i = [LCF.subband_label(k) for k in range(16)].index(subband)
    n = LCF.RAW_CHANNELS_PER_SUBBAND // channels
    first = LCF.RAW_CHANNEL_OFFSET + 192 * i + n * np.arange(channels)
    return (first + (n - 1) / 2) * LCF.RAW_CHANNEL_HZ, np.full(channels, n * LCF.RAW_CHANNEL_HZ)


def window(subband, flagged=0.1, finite=True, **kw):
    return dict({'freq': axis(subband, 48)[0], 'without': np.zeros(48, bool), 'flagged': flagged, 'finite': finite, 'dead': [3], 'lost': False, 'alike': True, 'largest': 0.0}, **kw)


class Site:
    """A raw tree, two tables and the replaced readers"""
    def __init__(self, tmp_path, monkeypatch):
        self.raw, self.out, self.mp = str(tmp_path / 'raw'), str(tmp_path / 'plans'), monkeypatch
        os.makedirs(self.raw)                                                    # it is there also when an hour has no sets: else the plan waits
        monkeypatch.setenv('EXOPIPE_RAW_ROOT', self.raw)
        self.tables = {}
        for what in ('bp', 'xy'):
            self.tables[what] = str(tmp_path / f'{what}.tab')
            os.makedirs(self.tables[what] + '/SPECTRAL_WINDOW')
            for f in ('table.dat', 'table.lock', 'SPECTRAL_WINDOW/table.f0'):
                with open(os.path.join(self.tables[what], f), 'w') as h:
                    h.write(what + f)
        self.windows = {'bp': [window('41MHz'), window('50MHz')], 'xy': [window('41MHz', 0.0), window('50MHz', 0.0)],
                        'leakage': [window('41MHz', 0.0, largest=0.05), window('50MHz', 0.0)]}
        self.model_time, self.channels, self.gap_days = 'start', {}, -0.4
        monkeypatch.setattr(NP, 'read_solutions', lambda p: {'model_time': self.model_time if p == self.tables['bp'] else 'start',
                                                              'sky_model': {'ModelPolarization': 'beam'} if p == self.tables['bp'] else {},
                                                              'windows': self.windows['bp' if p == self.tables['bp'] else 'leakage' if p.endswith('.Df') else 'xy']})
        monkeypatch.setattr(NP, 'set_channels', lambda p: self.channels[p.split('/')[-4]])
        monkeypatch.setattr(PU, 'lookup_bad_antennas', self.lookup)
        monkeypatch.setattr(AC, 'read_levels', self.levels)
        self.maps = {}                                                           # the sky map's files, by name, and the lists beside them
        for what, names in (('SKY_MAPS', [SP.MAP_NAME.format(band=b) for b in SP.MAP_BANDS]), ('SKY_MODEL', SP.MODEL_FILES)):
            folder = tmp_path / what.lower()
            folder.mkdir()
            monkeypatch.setattr(ES, what, str(folder))
            for n in names:
                (folder / n).write_text(n)
                self.maps[n] = str(folder / n)
            (folder / 'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(n.encode()).hexdigest()}  {n}\n' for n in names))

    def levels(self, path, scratch=None):
        """a set in which antennas 33 and 40 have no power"""
        self.scratch = scratch
        power = np.ones((352, 2))
        power[[33, 40]] = 0
        place = np.column_stack([np.arange(352) + 1000.0 * (np.arange(352) >= 300), np.zeros((352, 2))])              # 52 far out
        return {'power': power, 'cross': np.ones((352, 2)), 'lost': np.zeros((352, 2)), 'pair': 3.0, 'place': place}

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
        rec = kw.pop('cal_record', None) or self.record()
        return NP.plan_hour(LST, DATE, run, list(subbands), rec, self.tables['xy'], self.out, **kw)['subbands']

    def record(self, change=lambda r: None, number=''):
        """The calibration's record of the bandpass table, as its sample of 2026-12-27; change(record) before it is written"""
        rows = [dict(subband=sb, mhz=0.0, status=s, reason='', antennas=301, antennas_filled=1, channels_filled=3, filled=f)
                for sb, s, f in (('41MHz', 'solved', 0.0), ('50MHz', 'partly_filled', 0.0161))]
        rec = {'format': 1, 'night': DATE, 'table': self.tables['bp'], 'sha256': NP.table_sha256(self.tables['bp']), 'kind': 'night',
               'reason': 'best run', 'valid_from': '2026-10-28T00:41:16Z', 'valid_to': '2026-10-28T20:00:00Z', 'commit': '6314d46',
               'runs': [], 'turned_antennas': [], 'turned_from': ['calibration_2026-10-28_21h.B'], 'model_time': 'start', 'settings_file': 's.mat', 'run': 'calibration_2026-10-28_21h.B', 'subbands': rows}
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


TURNED = [{'index': 349, 'turn_deg': 7.6}, {'index': 22, 'turn_deg': 7.2}]        # as a calibration record names them


def test_the_sky_map_that_the_recipe_starts_from(site):
    """Named with the checksums of the lists beside the files; none at 13 MHz; an unlisted or changed file refuses"""
    site.sets('50MHz', 300)
    assert site.plan(('50MHz',))['50MHz']['status'] == 'planned'
    plan = NP.load_plan(site.night(), '50MHz')
    names = ['50-AB-053-clean-map-v4-auto-astrom.fits', *SP.MODEL_FILES]
    assert plan['sky_prior']['files'] == [{'path': site.maps[n], 'sha256': hashlib.sha256(n.encode()).hexdigest()} for n in names]
    assert abs(plan['sky_prior']['freq_hz'] - axis('50MHz', 192)[0].mean()) < 1 and abs(axis('50MHz', 48)[0].mean() - axis('50MHz', 192)[0].mean()) < 1
    assert NP.sky_prior_record('13MHz', axis('13MHz', 192)[0]) is None
    assert NP.sky_prior_record('18MHz', axis('18MHz', 48)[0])['files'][0]['path'] == site.maps['36-AB-053-clean-map-v4-auto-astrom.fits']
    NP.check_inputs(plan)
    with open(site.maps[names[0]], 'a') as f:
        f.write('.')
    with pytest.raises(SubbandRefusal, match='50-AB-053.* changed after the plan was written'):
        NP.check_inputs(plan)
    with open(os.path.join(ES.SKY_MODEL, 'SHA256SUMS'), 'w') as f:
        f.write('')
    with pytest.raises(SubbandRefusal, match='no starting map for the imager: KeyError'):
        NP.sky_prior_record('50MHz', axis('50MHz', 192)[0])
    os.remove(os.path.join(ES.SKY_MAPS, 'SHA256SUMS'))
    assert 'no starting map' in site.plan(('50MHz',), run='Run_U')['50MHz']['reason']


def test_the_stand_in_s_plan_names_no_version_of_the_engine(site, monkeypatch):
    monkeypatch.setattr(ES, 'GSI_COMMIT', 'a' * 40)
    assert [NP.engine_record(e)[k] for e in ('standin', 'gsi') for k in ('gsi_commit', 'ttcalx_commit')] == [None, None, 'a' * 40, ES.TTCALX_COMMIT]


@pytest.mark.parametrize('rows,numbers', [(TURNED, [22, 349]), (TURNED[:1], [349]), ([], []), ([dict(TURNED[0], index=n) for n in (0, 351)], [0, 351])])
def test_the_antennas_that_the_night_s_calibration_found_turned_stay_out_of_stokes_v_and_i(site, rows, numbers):
    """Gregg 2026-12-29: "that night's calibration determines if there are turned antennas"; of a new night and an archived one. Stokes I
    since 2026-12-30: they are among the hour's bad antennas, which the engine flags in all four products"""
    site.sets('41MHz', 358)
    site.sets('50MHz', 358, channels=48)
    assert all(r['status'] == 'planned' for r in site.plan(cal_record=site.record(_set(turned_antennas=rows))).values())
    for sb in ('41MHz', '50MHz'):
        plan = NP.load_plan(site.night(), sb)
        assert plan['stokes_v_without'] == {'correlator_numbers': numbers, 'antennas': rows, 'runs': ['calibration_2026-10-28_21h.B']}
        assert plan['antennas']['bad_correlator_numbers'] == sorted({10, 33, 40, *numbers}) and plan['antennas']['turned'] == numbers


@pytest.mark.parametrize('change,said', [
    (lambda r: r.pop('turned_antennas'), 'no calibration run measured them'), (lambda r: r.update(turned_antennas=None), 'no calibration run measured them'),
    *((lambda r, rows=rows: r.update(turned_antennas=rows), 'its turned antennas cannot be used') for rows in (
        [349], [{'turn_deg': 7.6}], [dict(TURNED[0], index='349')], [dict(TURNED[0], index=352)], [dict(TURNED[0], index=-1)],
        [dict(TURNED[0], index=True)], [dict(TURNED[0], index=349.0)], TURNED[:1] * 2, 349))])
def test_a_night_without_a_measurement_of_the_turns_is_refused(site, change, said):
    site.sets('41MHz', 358)
    assert all(r['status'] == 'refused' and said in r['reason'] for r in site.plan(cal_record=site.record(change)).values())


@pytest.mark.parametrize('start,night', [('2026-12-27 19:59:59', '2026-12-27'), ('2026-12-27 20:00:00', '2026-12-28'), ('2026-12-28 08:00:00', '2026-12-28'),
                                         ('2026-12-28 19:59:59', '2026-12-28'), ('2026-12-31 23:30:00', '2027-01-01')])
def test_an_hour_from_20_utc_on_belongs_to_the_record_of_the_next_date(start, night):
    """The calibration's nights go from local noon to noon (its table_choice.py)"""
    assert NP.record_of_night('/cal', datetime.datetime.strptime(start, '%Y-%m-%d %H:%M:%S')) == f'/cal/calibration_table_{night}.json'


def test_the_turned_antennas_of_a_later_record_do_not_change_a_plan(site):
    """The subbands of an hour keep the antennas of the record it started with; the plan takes the very record it is given"""
    site.sets('41MHz', 358)
    first = site.record(_set(turned_antennas=TURNED))
    site.record(_set(turned_antennas=TURNED[:1]), '_2')
    site.plan(['41MHz'], cal_record=first)
    plan = NP.load_plan(site.night(), '41MHz')
    assert plan['stokes_v_without']['correlator_numbers'] == [22, 349] and plan['tables']['bandpass']['calibration']['record'] == first
    NP.check_inputs(plan)


def test_turned_antennas_count_as_missing_in_the_long_baselines(site):
    """An hour needs 0.45 of the array's baselines beyond 500 m, without its bad and its turned antennas"""
    site.sets('41MHz', 358)
    rows = [dict(TURNED[0], index=n) for n in range(300, 340)]
    got = site.plan(['41MHz'], cal_record=site.record(_set(turned_antennas=rows[:20])))
    assert got['41MHz']['status'] == 'planned', got
    got = site.plan(['41MHz'], cal_record=site.record(_set(turned_antennas=rows)), run='B')
    assert (got['41MHz']['status'], got['41MHz']['step']) == ('refused', 'bad antennas') and '0.2' in got['41MHz']['reason'], got
    assert 'of the baselines beyond 500 m have two good antennas, 0.45 are needed (43 antennas are bad or turned)' in got['41MHz']['reason']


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
    assert p['antennas']['bad_correlator_numbers'] == [10, 33, 40] and p['antennas']['in_record'] == [10, 33]
    middle = datetime.datetime(1858, 11, 17) + datetime.timedelta(days=site.mjd)
    assert abs((middle - (START + (END - START) / 2)).total_seconds()) < 0.01
    # the listed line channels of 50 MHz: raw 77, 78, 82, 91, 117, 161, held by the coarse channels 19, 20, 22, 29, 40
    lines = q['flags_before_peel']['line_channels']
    assert lines['raw_channels'] == [77, 78, 82, 91, 117, 161] and lines['set_channels'] == [19, 20, 22, 29, 40]
    assert lines['list_sha256'] == LCF.LIST_SHA256
    known = p['flags_before_peel']['known_bad_baselines']
    assert known['list_version'] == 2 and known['pairs'] == 741
    assert p['engine']['peel'] == {'maxiter': 5, 'residual_guard': True, 'guard_uvmask': True, 'flag_zero': True, 'peel_fast': False,
                                   'rfi': False, 'save_solutions': 'sky'}
    assert not any(p['engine']['switches'].values()) and p['engine']['time_convention'] == 'start'
    assert {k: (t['path'], t['sha256']) for k, t in p['tables'].items()} == {
        k: (site.tables[s], NP.table_sha256(site.tables[s])) for k, s in (('bandpass', 'bp'), ('xy', 'xy'))}
    NP.check_inputs(p)


def test_a_set_belongs_to_the_hour_it_starts_in(site):
    """Sets starting 9 s and 4 s before the hour, 0.1 s after its start, and 4 s before and 1 s after its end; the CPU route's
    finder, which takes the middle of the set, would give the second to this hour and the fourth to the next"""
    t = [START + datetime.timedelta(seconds=s) for s in (-8.9, -3.9, 0.1)] + [END + datetime.timedelta(seconds=s) for s in (-4, 1)]
    want = [site.sets('41MHz', 1, channels=48, first=x)[0] for x in t]
    site.sets('55MHz', 6)                                  # for the check of the antennas, which needs more sets than these
    site.plan(['41MHz'])
    assert NP.load_plan(site.night(), '41MHz')['sets']['files'] == want[2:4]


@pytest.mark.parametrize('n,channels,status', [(214, 192, 'refused'), (215, 192, 'planned'), (100, 48, 'planned'), (0, 192, 'refused')])
def test_more_than_40_percent_missing_refuses_a_new_hour_only(site, n, channels, status):
    site.sets('41MHz', n, channels=channels)
    r = site.plan(['41MHz'])['41MHz']
    assert r['status'] == status, r
    if n == 214:
        assert r['reason'] == 'more than 40% of the sets are missing: 214 of the 358 sets that the hour has within the Sun limits (214 found, 0 cut by the Sun limits, 0 outside the time of the bandpass table)'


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


@pytest.mark.parametrize('channels', [192, 48])
def test_sets_with_the_channels_of_another_subband_are_refused(site, channels):
    """The correlator's low channel map under the normal names, 2026-12-31: a table that has the other subband too would fit them"""
    site.sets('41MHz', 358, channels=channels)
    site.sets('50MHz', 358, channels=channels)
    assert {r['status'] for r in site.plan().values()} == {'planned'}
    site.channels['41MHz'] = site.channels['50MHz']
    r = site.plan(run='Run_U')
    assert r['50MHz']['status'] == 'planned' and r['41MHz']['status'] == 'refused', r
    assert 'the sets named 41MHz have channels around 52.43 MHz, not 43.26 MHz' in r['41MHz']['reason'], r
    site.channels['41MHz'] = tuple(a + b for a, b in zip(axis('41MHz', channels), (4 * LCF.RAW_CHANNEL_HZ, 0)))     # four raw channels off
    assert site.plan(['41MHz'], run='Run_V')['41MHz']['status'] == 'refused'


def test_other_channel_counts_are_refused(site):
    site.sets('41MHz', 358, channels=96)
    r = site.plan(['41MHz'])['41MHz']
    assert r['status'] == 'refused' and '96 channels, not 192 or 48' in r['reason'], r


@pytest.mark.parametrize('case', ['lookup fails', 'record 15 days old', 'other time convention', 'engine not pinned', 'guard off',
                                  'zeros not flagged', 'emitter', 'no XY table'])
def test_what_every_subband_shares_refuses_the_hour(site, monkeypatch, case):
    site.sets('41MHz', 358)
    site.sets('50MHz', 358)
    kw = {}
    if case == 'lookup fails':
        def fail(*a):
            raise PU.MncLookupFailed('the store did not answer')
        monkeypatch.setattr(PU, 'lookup_bad_antennas', fail)
    elif case == 'record 15 days old':
        site.gap_days = -15
    elif case == 'other time convention':
        site.model_time = 'middle'
    elif case == 'engine not pinned':
        kw['engine'] = 'gsi'
        monkeypatch.setattr(ES, 'GSI_COMMIT', None)
    elif case == 'guard off':
        monkeypatch.setitem(ES.PEEL, 'guard_uvmask', False)
    elif case == 'zeros not flagged':
        monkeypatch.delitem(ES.PEEL, 'flag_zero')
    elif case == 'emitter':
        monkeypatch.setitem(ES.PEEL, 'rfi', True)
    else:
        shutil.rmtree(site.tables['xy'])
    got = site.plan(**kw)
    want = {'lookup fails': 'did not answer', 'record 15 days old': 'no usable antenna-health record in the 14 days before', 'other time convention': 'made with the middle',
            'engine not pinned': 'not pinned', 'guard off': 'guard_uvmask is not on',
            'zeros not flagged': 'flag_zero is not on', 'emitter': 'rfi is not off', 'no XY table': 'is not a directory'}[case]
    assert [r['status'] for r in got.values()] == ['refused'] * 2 and all(want in r['reason'] for r in got.values()), got
    assert os.listdir(os.path.dirname(site.night())) == ['night_plan.json']


@pytest.mark.parametrize('case', ['all flagged', 'absent', 'not finite'])
def test_a_subband_without_usable_solutions_is_a_gap_by_name(site, case):
    site.sets('41MHz', 358)
    site.sets('50MHz', 358)
    site.windows['bp'][0] = window('41MHz', flagged=1.0 if case == 'all flagged' else 0.1, finite=case != 'not finite')
    if case == 'absent':
        del site.windows['bp'][0]
    got = site.plan()
    assert got['41MHz']['status'] == 'gap' and got['50MHz']['status'] == 'planned', got
    assert {'all flagged': 'is flagged', 'absent': '0 spectral windows', 'not finite': 'is not a number'}[case] in got['41MHz']['reason']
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
    assert bp['sky_model'] == {'ModelPolarization': 'beam'}
    assert bp['calibration'] == {'record': path, 'record_sha256': NP._file_sha256(path), 'holds_from': '2026-10-28T00:41:16Z',
                                 'holds_to': '2026-10-28T20:00:00Z', 'kind': 'night', 'run': 'calibration_2026-10-28_21h.B', 'commit': '6314d46', 'status': 'partly_filled', 'filled_fraction': 0.0161, 'reason': 'best run'}
    assert 'calibration' not in plan['tables']['xy']
    NP.check_inputs(plan)


def _set(**kw):
    return lambda r: r.update(kw)


UTC = '%Y-%m-%dT%H:%M:%SZ'
MINUTES = lambda n: datetime.timedelta(minutes=n)
RECORD_REFUSED = {
    'no table': (_set(table=None, sha256=None, kind='none', reason='no run passed'), 'names no table: no run passed'),
    'ends too early in the hour': (_set(valid_to=(END - MINUTES(24)).strftime(UTC)), 'no record that holds for 60% of'),
    'starts too late in the hour': (_set(valid_from=(START + MINUTES(24)).strftime(UTC)), 'no record that holds for 60% of'),
    'of another time': (_set(valid_to=(START - MINUTES(24)).strftime(UTC)), 'no record that holds for 60% of'),
    'no time': (_set(valid_from=None), 'cannot be used: TypeError'),
    'other table': (_set(sha256='a' * 64), 'is not the recorded one: sha256'),
    'other time': (_set(model_time='middle'), 'is not the recorded one: model_time'),
    'unknown format': (_set(format=3), 'format 3, not one of (1, 2)'),
    'no commit': (lambda r: r.pop('commit'), "KeyError: 'commit'"),
    'no status': (lambda r: r['subbands'][0].update(status=''), "nothing given for ['status']"),
    'time not a time': (_set(valid_to='tomorrow'), 'cannot be used: ValueError')}


@pytest.mark.parametrize('case', sorted(RECORD_REFUSED))
def test_a_calibration_record_that_does_not_fit_refuses_the_hour(site, case):
    change, said = RECORD_REFUSED[case]
    site.sets('41MHz', 358)
    got = site.plan(subbands=['41MHz'], cal_record=site.record(change))
    assert got['41MHz']['status'] == 'refused' and said in got['41MHz']['reason'], got


@pytest.mark.parametrize('channels', [192, 48])
def test_the_sets_outside_the_table_s_time_are_left_out(site, channels):
    """As missing ones: not used, counted against the 40 % of a new hour"""
    paths = site.sets('41MHz', 358, channels=channels)
    first, last = (t.replace(microsecond=0) for t in (START + MINUTES(10), END - MINUTES(5)))
    rec = site.record(_set(valid_from=first.strftime(UTC), valid_to=last.strftime(UTC)))
    assert site.plan(subbands=['41MHz'], cal_record=rec)['41MHz']['status'] == 'planned'
    sets = NP.load_plan(site.night(), '41MHz')['sets']
    want = [p for p in paths if first <= NP.set_start(p) < last]
    assert sets['files'] == want and sets['outside_table'] == len(paths) - len(want) and 260 < len(want) < 275, sets
    for p in want[:60]:
        os.remove(p)
    got = site.plan(subbands=['41MHz'], cal_record=rec, run='Run_fewer')['41MHz']
    assert got['status'] == ('planned' if channels == 48 else 'refused'), got
    assert channels == 48 or 'more than 40% of the sets are missing' in got['reason'] and 'outside the time of the bandpass table' in got['reason']


def with_pair(site, curve='array-frame-2', name='pair', leak='', **kw):
    """A change that makes a record one of format 2 with an X-Y phase and a leakage table, which it writes; the curve is a usable one"""
    site.mp.setattr(NP.engine_settings, 'XY_CURVES', {'array-frame-2': ('d' * 64, 'c' * 64)})
    new = {'format': 2, 'xy_curve': curve, 'xy_curve_sha256': 'c' * 64, 'leakage_not_corrected': ['50MHz'], 'xy_reason': ''}
    for k, end in (('xy', 'Xf'), ('leakage', 'Df')):
        path = os.path.join(os.path.dirname(site.tables['bp']), f'bp.tab.{name}{leak}.{end}')
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, 'table.dat'), 'w') as f:
            f.write(name + end + (leak if k == 'leakage' else ''))
        new.update({f'{k}_table': path, f'{k}_sha256': NP.table_sha256(path)})
    return _set(**dict(new, **kw))


NO_PAIR = dict({k: None for k in NP.XY_KEYS}, format=2, leakage_not_corrected=[], xy_reason='no curve for this night')


def test_the_record_s_x_y_and_leakage_tables_replace_the_fixed_one(site):
    site.mp.setattr(NP.engine_settings, 'XY_CURVE_TABLES', True)
    for sb in ('41MHz', '50MHz'):
        site.sets(sb, 358)
    change = with_pair(site)
    got = site.plan(cal_record=site.record(change))
    assert [r['status'] for r in got.values()] == ['planned'] * 2, got
    for sb, corrected in (('41MHz', True), ('50MHz', False)):
        plan = NP.load_plan(site.night(), sb)
        folder = os.path.dirname(site.tables['bp'])
        assert {k: t['path'] for k, t in plan['tables'].items()} == {'bandpass': site.tables['bp'], 'xy': folder + '/bp.tab.pair.Xf', 'leakage': folder + '/bp.tab.pair.Df'}
        assert json.load(open(site.night()))['xy_calibration'] == {'curve': 'array-frame-2', 'reason': None, 'switched_on': True}
        assert plan['xy_calibration'] == {'curve': 'array-frame-2', 'curve_sha256': 'c' * 64, 'reason': None, 'leakage_corrected': corrected}
        NP.check_inputs(plan)
    with open(folder + '/bp.tab.pair.Df/table.dat', 'a') as f:
        f.write('x')
    with pytest.raises(SubbandRefusal, match='pair.Df changed after the plan'):
        NP.check_inputs(plan)


@pytest.mark.parametrize('why, on, status', [
    ('FileNotFoundError: no antenna pattern file at /x.npz', True, 'refused'), ('OSError: [Errno 5]', True, 'refused'),
    ('ValueError: the curve holds from 2026-11-28 to now', True, 'planned'), ('FileNotFoundError: no file', False, 'planned')])
def test_a_record_that_lost_the_pair_to_a_fault_refuses_the_hour(site, why, on, status):
    site.sets('41MHz', 358)
    site.mp.setattr(NP.engine_settings, 'XY_CURVE_TABLES', on)
    got = site.plan(subbands=['41MHz'], cal_record=site.record(_set(**dict(NO_PAIR, xy_reason=why))))['41MHz']
    assert got['status'] == status and (status == 'planned' or f'not made: {why}' in got['reason']), got


@pytest.mark.parametrize('on, pair, reason', [(False, True, 'not switched on'), (True, False, 'no curve for this night'),
                                              (False, False, 'no curve for this night'), (True, None, 'the record names none')])
def test_the_fixed_x_y_table_is_named_as_such(site, on, pair, reason):
    site.mp.setattr(NP.engine_settings, 'XY_CURVE_TABLES', on)
    site.sets('41MHz', 358)
    change = with_pair(site) if pair is True else _set(**NO_PAIR) if pair is False else (lambda r: None)
    got = site.plan(subbands=['41MHz'], cal_record=site.record(change))
    assert got['41MHz']['status'] == 'planned', got
    plan = NP.load_plan(site.night(), '41MHz')
    assert set(plan['tables']) == {'bandpass', 'xy'} and plan['tables']['xy']['path'] == site.tables['xy']
    assert plan['xy_calibration'] == {'curve': 'fixed', 'curve_sha256': None, 'reason': reason, 'leakage_corrected': False}
    assert json.load(open(site.night()))['xy_calibration'] == {'curve': 'fixed', 'reason': reason, 'switched_on': on}
    NP.check_inputs(plan)


PAIR_REFUSED = {
    'one table without the other': (dict(leakage_table=None), "nothing given for ['leakage_table']"),
    'no name of the curve': (dict(xy_curve=''), "nothing given for ['xy_curve']"),
    'a curve that is not to be used': (dict(xy_curve='array-frame-1'), 'curve array-frame-1 with sha256 ccc'),
    'the fixed table by name': (dict(xy_curve='fixed'), 'curve fixed with sha256 ccc'),
    'another curve of the same name': (dict(xy_curve_sha256='e' * 64), 'curve array-frame-2 with sha256 eee'),
    'no list of the subbands not corrected': (dict(leakage_not_corrected=None), 'leakage_not_corrected is None'),
    'leakage table of another pair': (dict(leakage_table='/x/other.Df'), 'is not the leakage table of'),
    'made for another bandpass table': (dict(xy_table='/x/other.B.1.Xf', leakage_table='/x/other.B.1.Df'), 'was not made for the bandpass table'),
    'a subband the record does not have': (dict(leakage_not_corrected=['13']), "leakage_not_corrected is ['13'], not a list of subbands of the record"),
    'other X-Y table': (dict(xy_sha256='a' * 64), 'xy table'),
    'other leakage table': (dict(leakage_sha256='a' * 64), 'leakage table')}


@pytest.mark.parametrize('case', sorted(PAIR_REFUSED))
def test_a_pair_that_does_not_fit_refuses_the_hour(site, case):
    site.mp.setattr(NP.engine_settings, 'XY_CURVE_TABLES', True)
    change, said = PAIR_REFUSED[case]
    site.sets('41MHz', 358)
    got = site.plan(subbands=['41MHz'], cal_record=site.record(with_pair(site, **change)))
    assert got['41MHz']['status'] == 'refused' and said in got['41MHz']['reason'], got


BAD_WINDOW = {                                                   # of the pair's X-Y phase and of its leakage table at 41 MHz
    'flagged': (dict(flagged=1.0), 'is flagged'), 'not a number': (dict(finite=False), 'is not a number'),
    'absent': (None, 'has 0 spectral windows'), 'an antenna lost': (dict(lost=True), 'an antenna has no solution in one polarization'),
    'too short': (dict(freq=axis('41MHz', 48)[0][:40]), 'does not reach over the whole subband')}


@pytest.mark.parametrize('table, case', [(t, c) for t in ('xy', 'leakage') for c in sorted(BAD_WINDOW)] + [('leakage', 'antennas differ')])
def test_a_subband_whose_pair_is_unusable_is_refused_not_given_the_fixed_table(site, table, case):
    site.mp.setattr(NP.engine_settings, 'XY_CURVE_TABLES', True)
    for sb in ('41MHz', '50MHz'):
        site.sets(sb, 358)
    change, said = BAD_WINDOW.get(case) or (dict(alike=False), 'the antennas differ')
    site.windows[table] = ([] if change is None else [dict(window('41MHz', 0.0), **change)]) + [window('50MHz', 0.0)]
    got = site.plan(cal_record=site.record(with_pair(site)))
    assert (got['41MHz']['status'], got['50MHz']['status']) == ('refused', 'planned') and said in got['41MHz']['reason'], got
    assert ('bp.tab.pair.Xf' if table == 'xy' else 'bp.tab.pair.Df') in got['41MHz']['reason'], got


@pytest.mark.parametrize('on', [True, False])
def test_a_record_of_format_2_without_the_pair_s_names_is_no_record_without_a_pair(site, on):
    site.mp.setattr(NP.engine_settings, 'XY_CURVE_TABLES', on)
    site.sets('41MHz', 358)
    got = site.plan(subbands=['41MHz'], cal_record=site.record(_set(format=2)))['41MHz']
    assert (got['status'], 'the record has no' in got.get('reason', '')) == (('refused', True) if on else ('planned', False)), got


def test_a_leakage_that_the_record_calls_not_corrected_is_zero(site):
    site.mp.setattr(NP.engine_settings, 'XY_CURVE_TABLES', True)
    site.sets('50MHz', 358)
    site.windows['leakage'][1]['largest'] = 1e-3
    got = site.plan(subbands=['50MHz'], cal_record=site.record(with_pair(site)))
    assert got['50MHz']['status'] == 'refused' and 'is not zero, though the calibration record' in got['50MHz']['reason'], got


@pytest.mark.parametrize('started_with, now', [(False, True), (True, False)])
def test_an_hour_keeps_the_choice_it_started_with(site, started_with, now):
    """The front end hands it over (--xy_from), whatever the switch says when an hour is planned again"""
    site.mp.setattr(NP.engine_settings, 'XY_CURVE_TABLES', now)
    site.sets('41MHz', 358)
    site.plan(subbands=['41MHz'], cal_record=site.record(with_pair(site)), use_pair=started_with)
    assert NP.load_plan(site.night(), '41MHz')['xy_calibration']['curve'] == ('array-frame-2' if started_with else 'fixed')


def test_a_later_record_with_half_a_pair_does_not_stop_a_started_hour(site):
    site.sets('41MHz', 358)
    site.plan(subbands=['41MHz'], cal_record=site.record(with_pair(site)))
    site.record(with_pair(site, leakage_table=None), '_2')
    NP.check_inputs(NP.load_plan(site.night(), '41MHz'))


def test_a_plan_of_another_version_is_refused(site):
    site.sets('41MHz', 358)
    site.mp.setattr(NP, 'PLAN_VERSION', 1)
    site.plan(subbands=['41MHz'])
    site.mp.undo()
    with pytest.raises(SubbandRefusal, match='is a plan of version 1, this code reads version 3'):
        NP.load_plan(site.night(), '41MHz')


@pytest.mark.parametrize('later', ['another pair', 'no pair'])
def test_a_later_record_with_other_x_y_tables_changes_nothing_for_the_hour(site, later):
    """As with another bandpass table: the subbands of an hour keep the tables of the record that it started with"""
    site.mp.setattr(NP.engine_settings, 'XY_CURVE_TABLES', True)
    for sb in ('41MHz', '50MHz'):
        site.sets(sb, 358)
    first = site.record(with_pair(site))
    site.plan(subbands=['41MHz'], cal_record=first)
    site.record(with_pair(site, name='other') if later == 'another pair' else _set(**NO_PAIR), '_2')
    NP.check_inputs(NP.load_plan(site.night(), '41MHz'))
    site.plan(subbands=['50MHz'], cal_record=first, run='Run_late')
    plan = NP.load_plan(site.night('Run_late'), '50MHz')
    assert plan['xy_calibration']['curve'] == 'array-frame-2' and plan['tables']['xy']['path'].endswith('bp.tab.pair.Xf'), plan['tables']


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


def _part(first, last, **kw):
    return _set(valid_from=first.strftime(UTC), valid_to=last.strftime(UTC), **kw)


BEGIN, CLOSE = datetime.datetime(2026, 10, 28, 0, 41, 16), datetime.datetime(2026, 10, 28, 20)         # of the record that site.record() writes
LATER = {'a restart after the hour': ([_part(BEGIN, END + MINUTES(9)), _part(END + MINUTES(14), CLOSE, table=None)], None),
         'a restart in the hour': ([_part(BEGIN, END - MINUTES(9)), _part(END - MINUTES(4), CLOSE)], 'holds only until'),
         'a restart in the hour, the part before it not written again': ([_part(END - MINUTES(4), CLOSE)], 'holds only until'),
         'no table any more': ([_set(table=None, reason='no run passed')], 'names no table any more: no run passed'),
         'another table': ([_set(sha256='b' * 64)], None),
         'other antennas': ([_set(turned_antennas=TURNED)], None),
         'this subband unusable': ([lambda r: r['subbands'][0].update(status='unusable')], '41MHz is unusable'),
         'the other subband unusable': ([lambda r: r['subbands'][1].update(status='unusable')], None),
         'the newest counts': ([_set(table=None), _set()], None)}


@pytest.mark.parametrize('case', sorted(LATER))
def test_a_later_record_is_read_when_the_engine_starts(site, case):
    """The hour keeps its table while that holds for its sets, whatever later records of the same hours name: it never mixes two"""
    site.sets('41MHz', 358)
    site.plan(subbands=['41MHz'], cal_record=site.record())
    plan = NP.load_plan(site.night(), '41MHz')
    changes, said = LATER[case]
    for k, change in enumerate(changes, 2):
        site.record(change, f'_{k}')
    if said is None:
        return NP.check_inputs(plan)
    with pytest.raises(SubbandRefusal, match=said):
        NP.check_inputs(plan)


@pytest.mark.parametrize('restart, number', [(END + MINUTES(30), '_2'), (END - MINUTES(15), '_2'), (START + MINUTES(20), '_3'), (START - MINUTES(30), '_3'),
                                             (START + MINUTES(30), None)])
@pytest.mark.parametrize('again', [True, False])
def test_an_hour_takes_the_part_of_the_night_that_holds_for_most_of_it(site, restart, number, again):
    """again: the part before the restart is written again with its end; without that it ends where the next one begins"""
    restart = restart.replace(microsecond=0)
    paths = [site.record()] + ([site.record(_part(BEGIN, restart - MINUTES(5)), '_2')] if again else []) + [site.record(_part(restart, CLOSE), '_3')]
    if number is None:
        with pytest.raises(SubbandRefusal, match='no record that holds for 60% of'):
            NP.calibration_record(paths[0], START, END)
        return
    want = paths[-1] if number == '_3' else paths[-2]
    assert {NP.calibration_record(p, START, END)['path'] for p in paths} == {want}
    cal = NP.calibration_record(want, START, END, newest=False)
    assert cal == NP.calibration_record(want, START, END) and cal['record'] and cal['sha256'] == NP._file_sha256(want)
    assert (cal['from'], cal['to']) == ((restart, CLOSE) if number == '_3' else (BEGIN, restart - MINUTES(5 * again)))


def test_the_plan_takes_the_very_record_it_is_given(site):
    """... as long as its part lasts"""
    first = site.record()
    site.record(_set(sha256='b' * 64), '_2')
    assert NP.calibration_record(first, START, END)['path'] != first == NP.calibration_record(first, START, END, newest=False)['path']
    site.record(_part(START + MINUTES(20), CLOSE), '_3')
    with pytest.raises(SubbandRefusal, match='no record that holds for 60% of'):
        NP.calibration_record(first, START, END, newest=False)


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
    args = ['--date', DATE, '--lst', LST, '--cal_record', site.record(), '--xy_table', site.tables['xy'], '--out', site.out,
            '--subbands', '41MHz', '--raw_root', site.raw]
    assert NP.main(args + ['--run_label', 'A', '--engine', 'standin', '--work_root', site.out + '/work']) == 0
    assert site.scratch == site.out + '/work' and os.path.isdir(site.scratch)
    assert NP.main(args + ['--run_label', 'A', '--engine', 'standin']) == 3      # the plan exists
    site.mp.setattr(ES, 'GSI_COMMIT', None)
    assert NP.main(args + ['--run_label', 'B']) == 3                             # the real engine is not pinned
    k = args.index('--cal_record')
    with pytest.raises(SystemExit):                                              # no table without a record
        NP.main(args[:k] + args[k + 2:] + ['--run_label', 'C', '--engine', 'standin'])
    assert NP.load_plan(site.night('A'), '41MHz')['tables']['bandpass']['calibration']['status'] == 'solved'


@pytest.mark.parametrize('what', ['folder', 'root', 'listing', 'channels', 'antenna check', 'one set of the check', 'a broken set'])
def test_raw_data_that_cannot_be_read_are_a_wait_not_a_refusal(site, monkeypatch, what):
    """Lustre answers with an error, or is not mounted: no subband is refused, and the same run is planned once it answers. An error of
    one set that the antenna check can do without delays nothing, and a set that is broken itself still refuses its subband."""
    site.sets('41MHz', 358)
    site.sets('50MHz', 358)
    args = ['--date', DATE, '--lst', LST, '--cal_record', site.record(), '--xy_table', site.tables['xy'], '--out', site.out,
            '--subbands', '41MHz', '50MHz', '--raw_root', site.raw, '--run_label', 'A', '--engine', 'standin']
    folder = os.path.join(site.raw, '50MHz', DATE, '06')
    assert os.path.isdir(folder)
    stat, listdir, levels, channels, read = os.stat, os.listdir, AC.read_levels, NP.set_channels, []

    def broken(real, name, when):
        def f(path, *a, **k):
            if when(path):
                raise OSError(errno.ESHUTDOWN, 'broken', path)
            return real(path, *a, **k)
        m.setattr(*name, f)
    with monkeypatch.context() as m:
        if what == 'root':
            os.rename(site.raw, site.raw + '_away')
        elif what == 'folder':
            broken(stat, (os, 'stat'), lambda p: p == folder)
        elif what == 'listing':
            broken(listdir, (os, 'listdir'), lambda p: p == folder)
        elif what == 'channels':
            broken(channels, (NP, 'set_channels'), lambda p: '50MHz' in p)
        elif what == 'a broken set':
            m.setattr(NP, 'set_channels', REAL_SET_CHANNELS)                     # an empty file is no tar
        else:
            broken(levels, (AC, 'read_levels'), lambda p: read.append(p) or what == 'antenna check' or len(read) == 1)
        status = NP.main(args)
    where = os.path.dirname(site.night('A'))
    if what in ('one set of the check', 'a broken set'):
        rec = json.load(open(site.night('A')))['subbands']
        want = ('refused', 3) if what == 'a broken set' else ('planned', 0)
        assert ({r['status'] for r in rec.values()}, status) == ({want[0]}, want[1]) and NP.WAIT_FILE not in os.listdir(where), rec
        return
    assert status == os.EX_TEMPFAIL and not os.path.exists(site.night('A')), status
    assert 'cannot be read: ' in json.load(open(os.path.join(where, NP.WAIT_FILE)))['reason']
    if what == 'root':
        os.rename(site.raw + '_away', site.raw)
    assert NP.main(args) == 0 and {r['status'] for r in json.load(open(site.night('A')))['subbands'].values()} == {'planned'}


@pytest.mark.parametrize('fine, sets, without, want', [
    (192, 192, [0, 1, 80, 191], [0, 1, 80, 191]), (192, 48, [0, 1, 2, 3, 80, 81, 120, 121, 122, 188, 189, 190, 191], [0, 30, 47]),
    (48, 192, [0, 20, 21, 47], [0, 1, 82, 83, 84, 85, 190, 191]), (48, 48, [], [])])
def test_the_plan_names_the_channels_without_a_gain(site, fine, sets, without, want):
    """Channels of the sets between solutions that no antenna has, at both edges and inside; not one that has a gain on one side"""
    site.sets('41MHz', 358, channels=sets)
    lost = np.zeros(fine, bool)
    lost[without] = True
    site.windows['bp'][0].update(freq=axis('41MHz', fine)[0], without=lost)
    assert site.plan(('41MHz',))['41MHz']['status'] == 'planned'
    tables = json.load(open(os.path.join(os.path.dirname(site.night()), '41MHz.json')))['tables']
    assert tables['bandpass']['channels_without_gain'] == want and 'channels_without_gain' not in tables['xy']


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
    assert rec['model_time'] == 'start' and rec['sky_model'] == {} and [(round(w['flagged'], 3), w['finite'], w['dead']) for w in rec['windows']] == [
        (0.333, True, [1]), (0.0, False, [])]
    assert [(w['lost'], w['alike'], w['largest']) for w in rec['windows'][:1]] == [(True, False, 1.0)]
    with table(cal, ack=False, readonly=False) as t:                     # one polarization flagged; then all antennas alike
        fl, g = np.zeros((48, 2), bool), np.full((48, 2), 0.5j)
        fl[:, 1], g[:, 1] = True, 9.0
        for r in range(3):
            t.putcell('FLAG', r, fl)
            t.putcell('CPARAM', r, g)
    w = NP.read_solutions(cal)['windows'][0]
    assert (w['dead'], w['lost'], w['alike'], w['largest']) == ([], True, True, 0.5)
    assert np.array_equal(rec['windows'][1]['freq'], f50) and not w['without'].any()
    with table(cal, ack=False, readonly=False) as t:                     # channel 5: all antennas; 6: all but one polarization of one
        for r in range(3):
            fl = np.zeros((48, 2), bool)
            fl[5:7] = True
            fl[6, 1] = r != 1
            t.putcell('FLAG', r, fl)
    assert [np.flatnonzero(w['without']).tolist() for w in NP.read_solutions(cal)['windows']] == [[5], []]
    before = NP.table_sha256(cal)
    with table(cal, ack=False, readonly=False) as t:
        t.putkeyword('ModelTime', 'middle')
        t.putkeyword('ModelPolarization', 'beam')
        t.putkeyword('ModelQ', np.zeros(3))
        t.putkeyword('ModelShape', 'resolved')
    assert NP.read_solutions(cal)['sky_model'] == {'ModelPolarization': 'beam', 'ModelShape': 'resolved'}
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
