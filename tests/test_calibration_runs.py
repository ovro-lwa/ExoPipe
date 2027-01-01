"""The calibrations that the driver makes (exopipe/phase3/core/calibrations.py) and their step (exopipe/phase1/calibration_step.py):
the fake Slurm of tests/test_drive.py, a fake checkout of the calibration's code, a clock set by hand. No GPU, no data."""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_drive import _cli                                                                        # noqa: E402
from test_drive_front import DATE, E, KINDS, REPO                                                  # noqa: E402
from test_drive_front_gpu import ONE, Gpu                                                          # noqa: E402
from test_engine_step import Bench                                                                 # noqa: E402
from exopipe.phase1 import calibration_step as STEP, engine_settings as ES, engine_step as EN      # noqa: E402

# The hour E, LST 07h of 2026-01-03, lasts from 08:03 to 09:03 UTC. Runs of its night in the fake schedule: 22:30, 02:15 and 02:35 UTC
RUNS = ['2026-01-02T22:30:00Z', '2026-01-03T02:15:00Z', '2026-01-03T02:35:00Z']
JOB = 'exo3_calibration'
SOURCE = {
    '__init__': '',
    'schedule': """
        import os
        from datetime import datetime, timedelta
        from types import SimpleNamespace as Slot
        def windows(date):
            at = lambda h, m: Slot(time=datetime.strptime(date, '%Y-%m-%d') + timedelta(hours=h, minutes=m))
            late = os.path.exists(os.path.join(os.environ['FAKE_CAL'], 'february'))
            return {'night': [at(2, 15), at(2, 35)], 'day': [at(19, 45) if late else at(22, 30)]}
        def check_after(t):
            return Slot(time=t + timedelta(minutes=10))
        def first_after(t):
            return Slot(time=t + timedelta(minutes=40))
        """,
    'settings': """
        import os
        from types import SimpleNamespace as Load
        LOG = os.path.join(os.environ['FAKE_CAL'], 'settings.log')
        def loads():
            with open(LOG) as f:
                return [Load(time=float(t), user=u, state=(more or ['normal'])[0]) for t, u, *more in map(str.split, f)]
        def by_hand(load):
            return load.user != 'pipeline'
        def in_force(t, history):
            return [x for x in history if x.time <= t][-1:] or [Load(state='normal')]
        def state(load):
            return (None if load.state == 'unknown' else load.state), ''
        def can_calibrate(begin, end, history):
            seen = {x.state for x in in_force(begin, history) + [x for x in history if begin < x.time < end]}
            return seen in ({'normal'}, {'lowfreq'}), 'settings: ' + ' '.join(sorted(seen))
        """,
    'arrival': 'WINDOW_S = 120.0',
    'table_choice': """
        import json, os, sys
        broken = os.path.join(os.environ['FAKE_CAL'], 'broken')
        if os.path.exists(broken) and open(broken).read() in ('', sys.argv[1]):                      # for one night, or for all
            raise OSError('no results')
        with open(os.path.join(os.environ['FAKE_CAL'], 'choices'), 'a') as f:
            f.write(json.dumps(sys.argv[1:]) + chr(10))
        record = os.path.join(sys.argv[sys.argv.index('--write') + 1], 'calibration_table_%s.json' % sys.argv[1])
        if not os.path.exists(record):                                           # every night gets one, also without a table
            with open(record, 'w') as f:
                json.dump({'format': 2, 'kind': 'night', 'table': '', 'xy_reason': 'no bandpass table', 'subbands': [],
                           'valid_from': sys.argv[1] + 'T00:00:00Z', 'valid_to': sys.argv[1] + 'T20:00:00Z'}, f)
        print('NO TABLE' if os.path.exists(os.path.join(os.environ['FAKE_CAL'], 'none')) else 'a table')
        sys.exit(os.path.exists(os.path.join(os.environ['FAKE_CAL'], 'none')))
        """,
    'beamformer': """
        import os, sys
        table, folder = sys.argv[1:3]
        for n in os.listdir(folder):
            os.remove(os.path.join(folder, n))
        open(os.path.join(folder, table.split('/')[-3] + '_18MHz.bcal'), 'w').close()
        """,
    'flagging': """
        def combine_bad_antennas(found, more, fallback):
            return sorted(set(found) | set(more) if found else fallback)
        """,
    'production': """
        from types import SimpleNamespace
        def module(name):
            return {'pipeline_config': SimpleNamespace(ADDITIONAL_BAD_ANTENNAS=[29, 37], FALLBACK_BAD_ANTENNAS=[1, 2])}[name]
        """,
    '__main__': """
        import json, os, sys
        arg = lambda name: sys.argv[sys.argv.index(name) + 1]
        with open(arg('--run-record'), 'w') as f:
            json.dump({'argv': sys.argv[1:], 'env': {k: v for k, v in os.environ.items() if k.startswith(('OVRO_', 'NUMPY_'))}}, f)
        how = os.environ.get('FAKE_CAL_RUN', 'successful')
        for stamp in {'none': (), 'two': ('A', 'B')}.get(how, ('A',)):
            tables = os.path.join(arg('--output-dir'), 'lowfreq' if how == 'lowfreq' else '', arg('--date'), '00h', 'successful', stamp, 'tables')
            os.makedirs(tables)
            with open(os.path.join(tables, 'x.B.flagged'), 'w') as f:
                f.write('solutions')
            qa = os.path.join(os.path.dirname(tables), 'QA')
            os.makedirs(qa)
            if how != 'no verdict':
                with open(os.path.join(qa, 'calibration_verdict_x.json'), 'w') as f:
                    json.dump({'nightly': 'FAIL' if how == 'bad bandpass' else 'PASS', 'template': 'PASS',
                               'error': 'no store' if how == 'verdict error' else None}, f)
        open('casa-1.log', 'w').close()
        open(os.path.join(arg('--scratch-dir'), 'big'), 'w').close()
        sys.exit(how == 'status 1' or how == 'bad bandpass' and '--no-verdict-gate' not in sys.argv)
        """}
# The driver's job in the step's place: notes its arguments, and writes the record that <FAKE_CAL>/outcomes (a list, the last one stays) says
FAKE_JOB = """
import json, os, sys
arg = lambda name: sys.argv[sys.argv.index(name) + 1]
here = os.environ['FAKE_CAL']
with open(os.path.join(here, 'jobs'), 'a') as f:
    f.write(json.dumps(sys.argv[1:]) + chr(10))
with open(os.path.join(here, 'outcomes')) as f:
    todo = json.load(f)
with open(os.path.join(here, 'outcomes'), 'w') as f:
    json.dump(todo[1:] or todo, f)
if todo[0] == 'killed':
    os._exit(1)
rec = {'status': todo[0], 'slurm_job': os.environ['SLURM_JOB_ID'], 'reason': 'as told'}
if todo[0] == 'done':
    rec['result'] = os.path.join(here, 'root', 'results', arg('--t0')[:16].replace(':', ''))
    os.makedirs(os.path.join(rec['result'], 'tables'), exist_ok=True)
    open(os.path.join(rec['result'], 'tables', 'x.B.flagged'), 'w').close()
with open(arg('--record'), 'w') as f:
    json.dump(rec, f)
"""


def checkout(folder):
    """The fake calibration as a clean git checkout; returns its commit"""
    import textwrap
    src = os.path.join(folder, STEP.SOURCE, 'ovro_fastcal')
    os.makedirs(src)
    for name, text in SOURCE.items():
        with open(os.path.join(src, f'{name}.py'), 'w') as f:
            f.write(textwrap.dedent(text))

    def git(*args):
        return subprocess.run(['git', '-C', folder, '-c', 'user.name=t', '-c', 'user.email=t@t'] + list(args), check=True,
                              stdout=subprocess.PIPE, universal_newlines=True).stdout.strip()
    git('init', '-q')
    git('add', '.')
    git('commit', '-q', '-m', 'fake')
    return git('rev-parse', 'HEAD')


class Cal(Gpu):
    """The GPU route with the calibrations switched on: S.at(time) sets the clock, S.health the antenna-health record"""

    def __init__(self, name, monkeypatch, tmp_path, on=True, front=None, **kw):
        self.mp, self.here = monkeypatch, str(tmp_path / 'fake_cal')
        self.root, self.code = os.path.join(self.here, 'root'), os.path.join(self.here, 'code')
        os.makedirs(self.root)
        monkeypatch.setenv('FAKE_CAL', self.here)
        monkeypatch.setattr(STEP, 'FASTCAL_COMMIT', checkout(self.code))
        job = os.path.join(self.here, 'job.py')
        self.write('outcomes', '["done"]')
        self.write('settings.log', '')
        self.write('job.py', FAKE_JOB)
        self.write('root/curve.npz', 'a curve')
        self.write('root/xy_antenna_pattern.npz', 'a pattern')
        monkeypatch.setattr(ES, 'XY_CURVE_FILE', 'curve.npz')
        monkeypatch.setattr(ES, 'XY_CURVES', {'old': ('0' * 64,), 'of the test': (hashlib.sha256(b'a curve').hexdigest(),)})
        fr = {'CAL_ROOT': self.root if on else '', 'CAL_CODE': self.code, 'CAL_PROGRAM': (job,),
              'RESOURCES': {k: ONE for k in KINDS}}
        super().__init__(name, front=dict(fr, **(front or {})), **kw)
        from exopipe.phase2 import pipeline_utils
        from exopipe.phase3.core import calibrations
        self.cals, self.asked = calibrations, []
        self.health = ('2026-01-02T02:30:00Z', [7])
        monkeypatch.setattr(pipeline_utils, 'lookup_bad_antennas', self.lookup)
        monkeypatch.setattr(calibrations, 'WANTED', set())
        self.at('2026-01-03T02:00:00Z')

    def __enter__(self):
        super().__enter__()
        from exopipe.phase3.config import CFG
        CFG.site.NODE_POOLS['calibration'] = [('gpuA', 1)]
        return self

    def at(self, when):
        self.now = when
        t = self.cals._ts(when)
        self.mp.setattr(self.cals, 'time', types.SimpleNamespace(time=lambda: t, strftime=time.strftime, gmtime=time.gmtime))

    def lookup(self, mjd, name, logger):
        from exopipe.phase2.pipeline_utils import MncLookupFailed
        self.asked.append(self.cals._iso(round((mjd - 40587) * 86400)))
        if self.health is None:
            raise MncLookupFailed('no answer')
        return {'matched_health_mjd': self.cals._ts(self.health[0]) / 86400 + 40587, 'bad_correlator_numbers': self.health[1]}

    def write(self, name, text, how='w'):
        with open(os.path.join(self.here, name), how) as f:
            f.write(text)

    def load(self, when, user='gh', state='normal'):
        self.write('settings.log', f'{self.cals._ts(when)} {user} {state}\n', 'a')

    def lines(self, name):
        path = os.path.join(self.here, name)
        return [json.loads(x) for x in open(path)] if os.path.exists(path) else []

    def runs(self):
        return {t: r['status'] for t, r in sorted(self.cals.state()['runs'].items())}

    def only(self, t0):
        """The other runs count as made"""
        from exopipe.phase3.core import driver
        st = self.cals.state()
        for t, r in st['runs'].items():
            r['status'] = r['status'] if t == t0 else 'done'
        driver._wjson(self.cals.state_path(), st)

    def ready(self, epochs=(E,)):
        """The night's antennas are known; its runs are made one after the other until the table is chosen"""
        self.at('2026-01-03T05:00:00Z')
        self.health = ('2026-01-03T02:30:00Z', [3, 41])
        out = self.tick(epochs)
        for _ in range(3):
            assert self.where().get(JOB) == 'gpuA' or self.lines('choices'), (self.where(), out)
            self.run_ready()
            out = self.tick()
        return out


@pytest.fixture
def cal(monkeypatch, tmp_path):
    def make(name, **kw):
        return Cal(name, monkeypatch, tmp_path, **kw)
    return make


def starts(out, e=E):
    return any(l.startswith(f'FRONT {e}') for l in out)


def test_a_night_from_its_runs_to_its_hours(cal):
    """The hour waits although a record of its night is there: it is not the driver's last word"""
    with cal('cal_e2e') as S:
        out = S.tick([E])
        assert S.runs() == dict.fromkeys(RUNS, 'planned') and S.where() == {} and S.lines('jobs') == [], out
        assert any('calibration runs of 2026-01-03 wait: the newest antenna-health record is of 2026-01-02T02:30:00Z' in l for l in out), out
        assert any(l.startswith(f'{E} waits: no calibration record of its night that counts for it') for l in out), out
        S.at('2026-01-03T02:05:00Z')
        assert not any(' wait: ' in l for l in S.tick()) and len(S.asked) == 1                      # asked every ten minutes, said once
        S.at('2026-01-03T05:00:00Z')
        S.health = ('2026-01-03T02:30:00Z', [3, 41])
        S.tick()
        assert S.where() == {JOB: 'gpuA'} and list(S.runs().values()) == ['submitted', 'planned', 'planned'], S.runs()       # one at a time
        S.tick()
        assert len(S.where()) == 1
        for k in range(3):
            assert not S.lines('choices') and S.hour(E).get('front') is None
            S.run_ready()
            out = S.tick()
        jobs = S.lines('jobs')
        assert [a[a.index('--t0') + 1] for a in jobs] == RUNS and S.runs() == dict.fromkeys(RUNS, 'done')
        a = jobs[0]
        assert [a[a.index(k) + 1] for k in ('--antennas_before', '--code', '--root', '--work_root')] == [
            '2026-01-03T05:00:00Z', S.code, S.root, '/fast/engine']
        assert S.lines('choices') == [['2026-01-03', '--results', S.root + '/results', '--write', S.cal, *S.cals.xy_curve()]], S.lines('choices')
        assert starts(out) and '  a table' in out, out                                               # in the same pass
        S.tick()
        assert len(S.lines('choices')) == 1 and S.asked[-1] == '2026-01-03T05:00:00Z' and len(S.asked) == 2
        r = _cli('drive', 'status', '--all', '--cores', 'none', '--config', S.cfg, env={'FAKE_SLURM_STATE': S.state})
        assert 'calibration of 2026-01-03: tables chosen; antenna-health record there; runs 22:30 done, 02:15 done, 02:35 done' in r.stdout, r.stdout


def test_switched_off_nothing_is_asked_and_a_record_counts_as_it_stands(cal):
    with cal('cal_off', on=False) as S:
        assert starts(S.tick([E])) and S.asked == [] and not os.path.exists(S.cals.state_path())


def test_a_dry_run_writes_nothing(cal):
    with cal('cal_dry') as S:
        S.at('2026-01-03T05:00:00Z')
        S.health = ('2026-01-03T02:30:00Z', [3])
        out = S.tick(dry=True)
        assert any('SUBMIT calibration run 2026-01-02T22:30:00Z' in l for l in out) and any('sbatch' in l and '--nodelist=gpuA' in l for l in out), out
        assert S.where() == {} and not os.path.exists(S.cals.state_path())


@pytest.mark.parametrize('health,said', [
    (None, 'no answer'), (('2025-12-20T07:59:00Z', [3]), 'the newest antenna-health record is of 2025-12-20T07:5'),
    (('2026-01-03T08:01:00Z', [3]), 'the newest antenna-health record is of 2026-01-03T08:0')])
def test_no_run_without_a_usable_antenna_health_record(cal, health, said):
    """From 08:00 UTC on it is an alarm; the runs are held while their raw data are there, and given up after that. The last case: the
    store has nothing before the time asked for and gives its first record"""
    with cal('cal_antennas') as S:
        S.health = health
        out = S.tick([E])
        assert any(l.startswith('calibration runs of 2026-01-03 wait: ') and said in l for l in out), out
        S.at('2026-01-03T09:00:00Z')
        assert any(l.startswith('ALARM calibration runs of 2026-01-03 wait: ') and said in l for l in S.tick())
        assert S.asked[-1] == '2026-01-03T08:00:00Z'                                                  # the record nearest to the night's middle
        gone = f'ALARM calibration run {RUNS[0]}: not made while its raw data existed'
        S.at('2026-01-03T22:00:00Z')                                            # raw data go by whole hours, the run's of 22:30 with 22:00
        assert not any(l.startswith(gone) for l in S.tick())
        S.at('2026-01-03T22:00:01Z')
        assert any(l.startswith(gone) for l in S.tick())
        assert [S.runs()[t] for t in RUNS] == ['failed', 'planned', 'planned'] and S.lines('jobs') == S.lines('choices') == []
        S.at('2026-01-04T03:00:00Z')
        S.tick()
        S.tick()
        assert [S.runs()[t] for t in RUNS] == ['failed'] * 3
        assert len(S.lines('choices')) == 1                                                           # it says why there is no table


def test_from_16_h_utc_on_an_earlier_antenna_health_record_will_do(cal):
    """Not older than 14 days; the time that the runs are given stays 08:00 UTC, before which the night's own record would come first"""
    with cal('cal_late_health') as S:
        S.health = ('2025-12-20T08:01:00Z', [3])
        S.at('2026-01-03T15:59:00Z')
        out = S.tick()
        assert S.where() == {} and any(l.startswith('ALARM calibration runs of 2026-01-03 wait: ') for l in out), out
        S.at('2026-01-03T16:10:00Z')
        out = S.tick()
        assert S.where() == {JOB: 'gpuA'} and any('record is of 2025-12-20T08:0' in l and '; they use it' in l and 'ALARM' in l for l in out), out
        S.run_ready()
        S.tick()
        assert S.lines('jobs')[0][S.lines('jobs')[0].index('--antennas_before') + 1] == '2026-01-03T08:00:00Z'


@pytest.mark.parametrize('outcomes,after,jobs', [
    (['failed', 'done'], 'done', 2), (['failed', 'failed', 'done'], 'failed', 2), (['killed', 'done'], 'done', 2),
    (['waiting'] * 4 + ['done'], 'done', 5)])
def test_a_failed_run_is_made_once_more_and_a_waiting_one_until_it_runs(cal, outcomes, after, jobs):
    with cal('cal_fail') as S:
        S.write('outcomes', json.dumps(outcomes))
        S.tick()
        S.only(RUNS[0])
        S.health = ('2026-01-03T02:30:00Z', [3])
        for k in range(jobs):
            S.at(f'2026-01-03T{5 + k:02d}:00:00Z')
            S.tick()
            assert S.where() == {JOB: 'gpuA'}, S.runs()
            S.run_ready()
            S.at(f'2026-01-03T{5 + k:02d}:06:00Z')
            out = S.tick()
            if k < jobs - 1:
                assert S.runs()[RUNS[0]] == 'planned' and S.where() == {} and any('; once more' in l for l in out), out      # not at once
        assert S.runs()[RUNS[0]] == after and any(l.startswith('ALARM') for l in out) == (after == 'failed'), out


def test_a_job_that_slurm_has_forgotten_counts_as_failed_after_a_while(cal):
    with cal('cal_lost') as S:
        S.health = ('2026-01-03T02:30:00Z', [3])
        S.at('2026-01-03T05:00:00Z')
        S.tick()
        S.mark(next(iter(S.jobs())), state='CANCELLED')
        S.at('2026-01-03T05:04:00Z')
        S.tick()
        assert S.runs()[RUNS[0]] == 'submitted'
        S.at('2026-01-03T05:06:00Z')
        out = S.tick()
        assert any('ended without a record; once more' in l for l in out) and S.runs()[RUNS[0]] == 'planned', out


def test_a_submitted_job_is_remembered_even_if_the_driver_dies_in_that_pass(cal, monkeypatch):
    def killed(*args):
        raise KeyboardInterrupt
    with cal('cal_killed') as S:
        S.health = ('2026-01-03T02:30:00Z', [3])
        S.at('2026-01-03T05:00:00Z')
        monkeypatch.setattr(S.cals, 'publish', killed)
        with pytest.raises(KeyboardInterrupt):
            S.tick()
        assert S.where() == {JOB: 'gpuA'} and S.runs()[RUNS[0]] == 'submitted', S.runs()


def test_a_load_by_hand_gets_its_own_runs_and_the_hours_after_it_wait_for_them(cal):
    from exopipe.phase3.core import calibrations as C
    with cal('cal_load') as S:
        S.load('2026-01-03T00:41:00Z', 'pipeline')
        assert starts(S.ready()) and len(S.lines('choices')) == 1
        S.at('2026-01-03T09:10:00Z')
        S.load('2026-01-03T06:00:00Z', 'pipeline')                                                    # routine: the parts change, no run
        S.tick()
        assert len(S.lines('choices')) == 2 and list(S.runs()) == RUNS
        S.load('2026-01-03T08:20:00Z')
        out = S.tick()
        assert any('by hand at 2026-01-03T08:20:00Z; runs after it: 2026-01-03T08:30:00Z, 2026-01-03T09:00:00Z' in l for l in out), out
        assert len(S.lines('choices')) == 3                                                           # for the hours before the load
        assert S.where()[JOB] == 'gpuA' and S.runs()['2026-01-03T08:30:00Z'] == 'submitted', S.where()
        assert C.waits('2026-01-03', C._ts('2026-01-03T09:03:00Z')) and not C.waits('2026-01-03', C._ts('2026-01-03T08:03:00Z'))
        S.at('2026-01-03T09:20:00Z')
        S.run_ready()
        S.tick()                                                                                      # the check has ended: not enough
        assert S.runs()['2026-01-03T08:30:00Z'] == 'done' and S.runs()['2026-01-03T09:00:00Z'] == 'submitted', S.runs()
        assert len(S.lines('choices')) == 3 and C.waits('2026-01-03', C._ts('2026-01-03T09:03:00Z'))
        S.run_ready()
        S.tick()
        assert S.runs()['2026-01-03T09:00:00Z'] == 'done' and len(S.lines('choices')) == 4
        assert not C.waits('2026-01-03', C._ts('2026-01-03T09:03:00Z'))


@pytest.mark.parametrize('state, alarm', [('other', False), ('unknown', True)])
def test_no_run_of_a_minute_that_cannot_be_calibrated(cal, state, alarm):
    """Settings of a test, loaded 100 s after the start of the run of 02:15 UTC; those of the night are back for the run of 02:35"""
    with cal('cal_cannot') as S:
        S.load('2026-01-03T00:41:00Z', 'pipeline')
        S.at('2026-01-03T05:00:00Z')
        S.health = ('2026-01-03T02:30:00Z', [3])
        S.load('2026-01-03T02:16:40Z', 'pipeline', state), S.load('2026-01-03T02:30:00Z', 'pipeline')
        out = S.tick([E])
        for _ in range(2):
            S.run_ready()
            out += S.tick()
        said = [l for l in out if '2026-01-03T02:15:00Z not made: settings: ' in l]
        assert len(said) == 1 and said[0].startswith('ALARM') is alarm and S.runs() == dict(zip(RUNS, ('done', 'failed', 'done'))), out
        assert [a[a.index('--t0') + 1] for a in S.lines('jobs')] == [RUNS[0], RUNS[2]] and starts(out), out


def test_runs_of_a_low_frequency_session_do_not_wait_for_subbands_that_are_not_recorded(cal):
    with cal('cal_lowfreq') as S:
        S.load('2026-01-03T00:41:00Z', 'pipeline'), S.load('2026-01-03T02:20:00Z', 'pipeline', 'lowfreq')
        S.ready()
        got = {a[a.index('--t0') + 1]: a[a.index('--arrival_s') + 1] if '--arrival_s' in a else None for a in S.lines('jobs')}
        assert got == dict(zip(RUNS, (None, None, '60')))


def test_two_loads_by_hand(cal):
    """A run after the first load is made when it comes before the second one; a planned one that does not is dropped"""
    with cal('cal_loads') as S:
        S.load('2026-01-03T03:00:00Z')
        S.tick()
        assert {'2026-01-03T03:10:00Z', '2026-01-03T03:40:00Z'} < set(S.runs())
        S.load('2026-01-03T03:05:00Z')
        S.load('2026-01-03T03:20:00Z')
        S.load('2026-01-03T05:00:00Z')
        out = S.tick()
        after = [f'2026-01-03T{t}:00Z' for t in ('03:15', '03:30', '04:00', '05:10', '05:40')]
        assert list(S.runs()) == RUNS + after, S.runs()
        by_hand = S.cals.state()['nights']['2026-01-03']['by_hand']
        assert [len(by_hand[f'2026-01-03T{t}:00Z']) for t in ('03:00', '03:05', '03:20', '05:00')] == [0, 1, 2, 2], out


@pytest.mark.parametrize('lacks', [dict(table=None, reason='no run passed'), dict(turned_antennas=None)])
@pytest.mark.parametrize('helps', [True, False])
def test_an_hour_without_a_table_waits_for_the_next_evening_s_run(cal, lacks, helps):
    evening = '2026-01-03T22:30:00Z'
    with cal('cal_none') as S:
        S.record(**lacks)
        S.write('none', '')
        out = S.ready()
        assert not starts(out) and '  NO TABLE' in out and S.hour(E)['state'] != 'finished', out
        for when in ('2026-01-03T15:00:00Z', '2026-01-03T23:00:00Z'):
            S.at(when)
            S.tick()
            assert len(S.lines('choices')) == 1, when                                                 # nothing new to choose from
        assert S.runs()[evening] == 'planned'                                                         # the next night's, but it may help
        S.at('2026-01-04T05:00:00Z')
        S.health = ('2026-01-04T02:30:00Z', [3])
        S.tick()
        if helps:
            S.record('_2')
        S.run_ready()
        out = S.tick()
        assert S.lines('choices')[1][0] == '2026-01-03', S.lines('choices')
        if helps:
            assert starts(out), out
        else:
            out += S.tick()
            assert any(l.startswith(f'FRONT END {E}: refused: front end not started') for l in out), out


def test_an_hour_cut_by_a_load_does_not_wait_for_what_cannot_help(cal):
    with cal('cal_cut') as S:
        S.record(valid_to='2026-01-03T08:20:00Z')
        out = S.ready()
        assert any(l.startswith(f'FRONT END {E}: refused') and 'no record that holds for 60% of' in l for l in out), out


@pytest.mark.parametrize('broken', ['code', 'choice', 'code after the choice', 'choice after a load', 'no log'])
def test_a_fault_is_an_alarm_and_the_hours_wait(cal, broken):
    """A record is there all the time, but nobody can say that it still holds"""
    with cal('cal_broken') as S:
        def fault(on, name='broken'):
            path = os.path.join(S.here, name)
            os.rename(*((path + '_not', path) if on else (path, path + '_not')))
        S.write('broken_not', '')
        source = f'code/{STEP.SOURCE}/ovro_fastcal/schedule.py'
        before = open(os.path.join(S.here, source)).read()
        if broken == 'code':
            S.write(source, before + '# changed')
            out = S.tick([E])
        elif broken == 'choice':
            fault(True)
            out = S.ready()
        else:
            S.ready(())
            assert len(S.lines('choices')) == 1
            if broken == 'no log':
                fault(False, 'settings.log')
            else:
                S.load('2026-01-03T04:00:00Z', 'pipeline')                                            # known only now
                S.write(source, before + '# changed') if broken.startswith('code') else fault(True)
            out = S.tick([E])
        begin, said = {'code': (' of 2026-01-03: ', 'with changed files'), 'choice': (' of 2026-01-03: ', 'no results'),
                       'no log': (', plan: ', 'No such file')}[broken if broken == 'no log' else broken.split()[0]]
        assert any(l.startswith(f'ALARM calibrations{begin}') and said in l for l in out) and not starts(out), out
        assert S.hour(E).get('front') is None and 'no calibration record of its night that counts' in S.hour(E)['waiting_reason'], S.hour(E)
        if broken == 'no log':
            fault(True, 'settings.log')
        elif broken.startswith('code'):
            S.write(source, before)
        else:
            fault(False)
        assert starts(S.tick()) == (broken != 'code')                                                 # the next pass goes on; there the runs are due


def make_all(S, when, health):
    S.at(when)
    S.health = (health, [3])
    out = []
    for _ in range(5):
        out += S.tick()
        S.run_ready()
    return out


def test_a_night_whose_choice_fails_does_not_hold_up_the_next(cal):
    with cal('cal_next') as S:
        S.write('broken', '2026-01-03')
        assert any(l.startswith('ALARM calibrations of 2026-01-03: ') for l in make_all(S, '2026-01-03T05:00:00Z', '2026-01-03T02:30:00Z'))
        make_all(S, '2026-01-04T05:00:00Z', '2026-01-04T02:30:00Z')
        assert {n: e['chosen'] is not None for n, e in S.cals.state()['nights'].items()} == {'2026-01-03': False, '2026-01-04': True}


def test_a_night_that_passed_while_the_driver_was_down_is_made_up_for(cal):
    """Its runs while their raw data are there; one that passed wholly gets its records too, else its hours would wait for ever"""
    with cal('cal_down') as S:
        make_all(S, '2026-01-03T05:00:00Z', '2026-01-03T02:30:00Z')
        make_all(S, '2026-01-05T20:10:00Z', '2026-01-05T02:30:00Z')
        assert list(S.cals.state()['nights']) == ['2026-01-03', '2026-01-04', '2026-01-05', '2026-01-06']
        assert {t: r for t, r in S.runs().items() if '2026-01-03T22' < t < '2026-01-05T20'} == {
            '2026-01-03T22:30:00Z': 'failed', '2026-01-04T02:15:00Z': 'failed', '2026-01-04T02:35:00Z': 'failed',
            '2026-01-04T22:30:00Z': 'done', '2026-01-05T02:15:00Z': 'done', '2026-01-05T02:35:00Z': 'done'}
        assert [c[0] for c in S.lines('choices')] == ['2026-01-03', '2026-01-04', '2026-01-05']


def test_a_run_that_a_busy_node_sent_away_goes_to_another_one(cal):
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import front
    with cal('cal_away', front={'GPU_PAUSE_S': 900}) as S:
        CFG.site.NODE_POOLS['calibration'] = [('gpuA', 1), ('gpuB', 1)]
        S.write('outcomes', '["waiting"]')
        S.health = ('2026-01-03T02:30:00Z', [3])
        S.tick()
        S.only(RUNS[2])
        seen = []
        for when in ('05:00', '05:11', '05:22'):                                                      # at 05:22, 05:00 is over 900 s ago
            S.at(f'2026-01-03T{when}:00Z')
            S.mp.setattr(front, 'time', S.cals.time)
            S.tick()
            seen.append(S.where().get(JOB))
            S.run_ready()
            S.tick()
        assert seen == ['gpuA', 'gpuB', 'gpuA'], seen


@pytest.mark.parametrize('kind', ['night', 'day'])
def test_in_spring_the_hours_wait_for_the_runs_by_day_only_if_they_can_help(cal, kind):
    """There the runs by day come at the end of the night that they count for"""
    with cal('cal_spring') as S:
        S.write('february', '')
        S.record(kind=kind, table=S.bp if kind == 'night' else None)
        S.at('2026-01-03T05:00:00Z')
        S.health = ('2026-01-03T02:30:00Z', [3])
        out = S.tick([E])
        for _ in range(3):
            S.run_ready()
            out += S.tick()
        assert S.runs() == {RUNS[1]: 'done', RUNS[2]: 'done', '2026-01-03T19:45:00Z': 'planned'} and len(S.lines('choices')) == 1, out
        assert starts(out) == (kind == 'night') and any('  not final: ' in l for l in out) == (kind == 'day'), out
        S.record(kind='day')
        make_all(S, '2026-01-03T19:50:00Z', '2026-01-03T02:30:00Z')
        assert len(S.lines('choices')) == (1 if kind == 'night' else 2) and S.hour(E).get('front')


def test_a_night_from_before_the_driver_made_calibrations(cal):
    """Its record counts as it stands"""
    with cal('cal_before') as S:
        S.at('2026-01-03T20:01:00Z')
        out = S.tick([E])
        assert starts(out) and list(S.cals.state()['nights']) == ['2026-01-04'], out


def test_a_calibration_takes_one_of_the_node_s_places(cal):
    """... and gets it before the hours do"""
    with cal('cal_place', pool=(('gpuA', 1),)) as S:
        assert starts(S.ready())
        S.run_ready()                                                                                 # the plan
        S.at('2026-01-03T23:00:00Z')
        S.health = ('2026-01-03T20:30:00Z', [3])                                                      # of the night 2026-01-04
        out = S.tick()
        assert S.where() == {JOB: 'gpuA'} and any('gpuA has 1 of 1 jobs' in l for l in out), (S.where(), out)
        out = S.tick()
        assert S.where() == {JOB: 'gpuA'}, S.where()


def test_a_calibration_goes_only_to_the_nodes_named_for_it(cal):
    """Nodes without a data recorder: never to another node of the GPU jobs"""
    from exopipe.phase3.config import CFG
    with cal('cal_nodes', pool=(('gpuA', 2), ('gpuB', 2))) as S:
        S.at('2026-01-03T05:00:00Z')
        S.health = ('2026-01-03T02:30:00Z', [3])
        CFG.site.NODE_POOLS.pop('calibration')
        out = S.tick([E])
        assert JOB not in S.where() and any(l.startswith('ALARM calibration run ') and "NODE_POOLS['calibration']" in l for l in out), out
        CFG.site.NODE_POOLS['calibration'] = [('gpuB', 1)]
        out = S.tick()
        assert S.where()[JOB] == 'gpuB' and not any('ALARM' in l for l in out), (S.where(), out)
        from exopipe.phase3.core import front
        assert front.gpu_refusal() is None
        CFG.site.GPU_LOCKS.pop('gpuB')                                           # its job would wait for ever
        CFG.site.NODE_POOLS['phase1_gpu'] = [('gpuA', 2)]
        assert 'names no lock (GPU_LOCKS) of GPU 0, 1 of gpuB, in its pool calibration' in front.gpu_refusal()


def test_the_beamformer_gets_the_table_once_and_never_beside_another_publisher(cal):
    with cal('cal_beam', front={'CAL_BEAMFORMER': 'x'}) as S:
        from exopipe.phase3.config import CFG
        folder = os.path.join(S.here, 'latest')
        os.makedirs(folder)
        CFG.set('front.CAL_BEAMFORMER', folder)
        S.record(run_utc='2026-01-03T02:35:04Z')
        S.write('latest/20260102_050000_18MHz.bcal', '')
        os.utime(folder, (S.cals._ts('2026-01-02T05:00:00Z'),) * 2)
        out = S.ready()
        assert any(l.startswith('ALARM calibrations, publish: ') and 'is the daily calibration still running?' in l for l in out), out
        assert os.listdir(folder) == ['20260102_050000_18MHz.bcal']
        os.utime(folder, (S.cals._ts('2026-01-01T05:00:00Z'),) * 2)
        session = S.record('_2', valid_from='2026-01-03T06:00:00Z', run_utc='2026-01-03T02:15:04Z', settings_state='lowfreq')     # a later part
        out = S.tick()
        assert os.path.exists(session) and any('beamformer tables of ' in l for l in out) and os.listdir(folder) == ['2026-01-03T0235_18MHz.bcal'], out
        assert not any('beamformer' in l for l in S.tick())


@pytest.mark.parametrize('how', ['killed', 'refused'])
def test_a_publication_that_did_not_end_is_made_again(cal, monkeypatch, how):
    """The folder then holds newer files than any earlier publisher's: our own"""
    with cal('cal_beam2', front={'CAL_BEAMFORMER': 'x'}) as S:
        from exopipe.phase3.config import CFG
        folder = os.path.join(S.here, 'latest')
        os.makedirs(folder)
        CFG.set('front.CAL_BEAMFORMER', folder)
        S.record(run_utc='2026-01-03T02:35:04Z')
        whole, calls = S.cals.program, []

        def program(*argv):
            said = whole(*argv)
            if 'ovro_fastcal.beamformer' in argv:
                calls.append(argv)
                if len(calls) == 1:
                    raise KeyboardInterrupt if how == 'killed' else RuntimeError('refused')
            return said
        monkeypatch.setattr(S.cals, 'program', program)
        if how == 'killed':
            with pytest.raises(KeyboardInterrupt):
                S.ready()
        else:
            assert any(l.startswith('ALARM calibrations, publish: RuntimeError: refused') for l in S.ready())
        os.utime(folder, (S.cals._ts('2026-01-03T05:00:00Z'),) * 2)
        S.tick()
        assert len(calls) == 1                                                                        # not in every pass
        S.at('2026-01-03T05:11:00Z')
        out = S.tick()
        assert len(calls) == 2 and any('beamformer tables of ' in l for l in out) and not any('ALARM' in l for l in out), out


# ---- the step ------------------------------------------------------------------------------------------------------------
class StepBench(Bench):
    def __init__(self, tmp_path, monkeypatch):
        super().__init__(tmp_path, monkeypatch)
        self.root, self.code, self.rec = (os.path.join(self.tmp, n) for n in ('cal_root', 'cal_code', 'rec/run.json'))
        os.makedirs(self.root)
        os.makedirs(os.path.dirname(self.rec))
        monkeypatch.setattr(STEP, 'FASTCAL_COMMIT', checkout(self.code))
        monkeypatch.setattr(STEP.signal, 'signal', lambda *a: None)
        monkeypatch.setattr(EN, 'one_gpu', lambda wait_s: EN.contextlib.nullcontext(1))
        monkeypatch.setattr('exopipe.phase3.core.front.has_recorder', lambda: False)
        monkeypatch.setenv('FAKE_CAL', self.tmp)
        self.read, self.asked, self.power = [], [], np.ones((352, 2))
        for sb in ('32MHz', '41MHz', '73MHz'):
            hour = os.path.join(self.tmp, 'raw', sb, '2026-01-03', '02')
            os.makedirs(hour)
            for t in ('021459', '021503', '021513', '021523', '021553', '021603'):
                open(os.path.join(hour, f'20260103_{t}_{sb}.ms.tar'), 'w').close()
            open(os.path.join(hour, f'20260103_021533_{sb}.ms.tar.tmp.12'), 'w').close()
        monkeypatch.setattr(STEP, 'RAW', os.path.join(self.tmp, 'raw'))
        monkeypatch.setattr(STEP.antenna_check, 'read_levels', self.levels)
        monkeypatch.setattr('exopipe.phase2.pipeline_utils.lookup_bad_antennas', self.lookup)

    def levels(self, path, scratch):
        assert scratch.startswith(self.work) and os.path.isdir(scratch)
        self.read.append(os.path.basename(path))
        return {'power': self.power, 'cross': np.ones((352, 2)), 'lost': np.zeros((352, 2)), 'pair': 9.0}

    def lookup(self, mjd, name, logger):
        self.asked.append(mjd)
        return {'matched_health_mjd': 61043.1, 'gap_days': 61043.1 - mjd, 'bad_correlator_numbers': self.listed}

    def calibrate(self, listed=(3, 41)):
        self.listed = list(listed)
        rc = STEP.main(['--t0', '2026-01-03T02:15:00Z', '--antennas_before', '2026-01-03T08:00:00Z', '--code', self.code, '--root', self.root,
                        '--record', self.rec, '--work_root', self.work])
        with open(self.rec) as f:
            return rc, json.load(f)


@pytest.fixture
def step(tmp_path, monkeypatch):
    b = StepBench(tmp_path, monkeypatch)
    yield b
    assert b.left_on_the_node() == []


@pytest.mark.parametrize('how', ['successful', 'bad bandpass', 'lowfreq'])
def test_a_run_is_copied_to_the_results(step, monkeypatch, how):
    """Also one whose own bandpass failed its check: table_choice may use its template table"""
    monkeypatch.setenv('FAKE_CAL_RUN', how)
    rc, rec = step.calibrate()
    to = os.path.join(step.root, 'results', *(['lowfreq'] if how == 'lowfreq' else []), '2026-01-03', '00h', 'successful', 'A')
    assert (rc, rec['status'], rec['result'], rec['bad_antennas']) == (0, 'done', to, [3, 29, 37, 41]), rec
    assert rec['verdict'] == {'nightly': 'FAIL' if how == 'bad bandpass' else 'PASS', 'template': 'PASS'}
    assert not [n for n in os.listdir() if n.startswith('casa-1')]
    assert open(os.path.join(to, 'tables', 'x.B.flagged')).read() == 'solutions' and os.listdir(os.path.dirname(to)) == ['A']
    with open(step.rec.replace('.json', '.run.json')) as f:
        run = json.load(f)
    a = run['argv']
    assert [a[a.index(k) + 1] for k in ('--date', '--t0', '--bad-antennas', '--slow-dir', '--gpus', '--aoflag-gpu-pin')] == [
        '2026-01-03', '02:15:00', '3,29,37,41', STEP.RAW, str(rec['gpu']), STEP.AOFLAG_PIN]
    assert {'--watch', '--skip_imaging', '--no-iono'} <= set(a) and not {'--no-store-update', '--skip_qa'} & set(a), a
    assert run['env'] == {'OVRO_FASTCAL_TEMPLATE_STORE': step.root + '/template_store', 'NUMPY_MADVISE_HUGEPAGE': '0',
                          'OVRO_FASTCAL_XY_PATTERN': step.root + '/xy_antenna_pattern.npz',
                          'OVRO_FASTCAL_FILTER_RESPONSE': step.root + '/filter_response.npz'}
    assert all(a[a.index(k) + 1].startswith(step.work) for k in ('--output-dir', '--scratch-dir', '--gpu-cache-dir')) and a[0].startswith(step.work)


def test_no_bad_antenna_in_the_record_means_the_calibration_s_fallback_list(step):
    assert step.calibrate([])[1]['bad_antennas'] == [1, 2]


def test_the_antennas_are_those_of_the_record_and_of_the_minute_s_own_sets(step):
    step.power[200, 1] = 9.0
    rec = step.calibrate()[1]
    assert rec['bad_antennas'] == [3, 29, 37, 41, 200] and rec['antennas']['in_record'] == [3, 41], rec
    assert rec['antennas']['own_check']['bad_correlator_numbers'] == [200]
    assert sorted(step.read) == sorted(f'20260103_{t}_{sb}.ms.tar' for sb in ('32MHz', '41MHz', '73MHz') for t in ('021513', '021553'))
    assert abs(step.asked[0] - (61043 + 8 / 24)) < 1e-6


def test_no_run_when_the_antennas_cannot_be_checked(step):
    step.power[:200] = 0.0
    step.power[:90] = 9.0
    rc, rec = step.calibrate()
    assert (rc, rec['status']) == (1, 'failed') and 'more than half of the antennas are bad' in rec['reason'], rec
    assert not os.path.exists(step.rec.replace('.json', '.log'))


@pytest.mark.parametrize('how,said', [
    ('none', 'status 0 and 0 finished runs'), ('two', 'status 0 and 2 finished runs'), ('status 1', 'status 1 and 1 finished'),
    ('no verdict', '0 records of the check'), ('verdict error', 'did not work: no store')])
def test_a_run_without_one_checked_result_has_failed(step, monkeypatch, how, said):
    monkeypatch.setenv('FAKE_CAL_RUN', how)
    rc, rec = step.calibrate()
    assert (rc, rec['status']) == (1, 'failed') and said in rec['reason'] and not os.path.exists(os.path.join(step.root, 'results')), rec


def test_a_copy_that_fails_leaves_nothing_in_the_results(step, monkeypatch):
    def half(src, dst):
        os.makedirs(dst)
        raise OSError('disk full')
    monkeypatch.setattr(STEP, 'checked_copy', half)
    rc, rec = step.calibrate()
    assert (rc, rec['status']) == (1, 'failed') and 'disk full' in rec['reason']
    assert os.listdir(os.path.join(step.root, 'results', '2026-01-03', '00h', 'successful')) == []


@pytest.mark.parametrize('cause', ['recorder', 'gpu', 'raw data', 'code', 'new file'])
def test_a_busy_gpu_is_waited_for_and_a_recording_node_or_changed_code_refused(step, monkeypatch, cause):
    if cause == 'recorder':
        monkeypatch.setattr('exopipe.phase3.core.front.has_recorder', lambda: True)
    elif cause == 'gpu':
        def busy(wait_s):
            raise EN.NodeBusy('no free GPU')
        monkeypatch.setattr(EN, 'one_gpu', busy)
    elif cause == 'raw data':
        def unread(*a):
            raise STEP.exclusions.RawUnreadable('the raw data cannot be read: broken')
        monkeypatch.setattr(STEP.antenna_check, 'bad_antennas', unread)
    elif cause == 'new file':                                                                         # the program would call its code changed
        open(os.path.join(step.code, STEP.SOURCE, 'notes.txt'), 'w').close()
    else:
        with open(os.path.join(step.code, STEP.SOURCE, 'ovro_fastcal', 'schedule.py'), 'a') as f:
            f.write('# changed\n')
    rc, rec = step.calibrate()
    want = {'recorder': (1, 'failed', 'a data recorder runs on this node'), 'gpu': (os.EX_TEMPFAIL, 'waiting', 'no free GPU'),
            'raw data': (os.EX_TEMPFAIL, 'waiting', 'the raw data cannot be read'),
            'code': (1, 'failed', 'with changed files')}.get(cause, (1, 'failed', 'with changed files'))
    assert (rc, rec['status']) == want[:2] and want[2] in rec['reason'] and not os.path.exists(step.rec.replace('.json', '.log')), rec


def test_the_driver_starts_this_step():
    from exopipe.phase3.config import CFG
    assert CFG.front.CAL_PROGRAM == ('exopipe/phase1/calibration_step.py',) and os.path.exists(os.path.join(REPO, CFG.front.CAL_PROGRAM[0]))
    assert (CFG.front.CAL_ROOT, CFG.front.CAL_CODE, CFG.front.CAL_BEAMFORMER) == ('', '', '')         # switched off


def test_the_records_name_the_pair_of_the_curve_when_it_is_used(cal, monkeypatch):
    with cal('cal_curve') as S:
        monkeypatch.setattr(ES, 'XY_CURVE_TABLES', False)
        assert S.cals.xy_curve() == []
        monkeypatch.setattr(ES, 'XY_CURVE_TABLES', True)
        assert S.cals.xy_curve() == ['--xy-curve', S.root + '/curve.npz']


@pytest.mark.parametrize('fault, said', [
    ('no curve', 'FileNotFoundError: .*curve.npz'), ('no pattern', 'FileNotFoundError: .*xy_antenna_pattern.npz'),
    ('another curve', 'ValueError: .*curve.npz .* is none of engine_settings.XY_CURVES')])
def test_without_the_files_of_the_pair_nothing_is_chosen_and_the_hour_waits(cal, monkeypatch, fault, said):
    monkeypatch.setattr(ES, 'XY_CURVE_TABLES', True)
    with cal('cal_nofile') as S:
        if fault == 'another curve':
            S.write('root/curve.npz', 'x')
        else:
            os.remove(S.here + {'no curve': '/root/curve.npz', 'no pattern': '/root/xy_antenna_pattern.npz'}[fault])
        S.at('2026-01-03T05:00:00Z')
        S.health = ('2026-01-03T02:30:00Z', [3, 41])
        out = S.tick([E])
        for _ in range(3):
            S.run_ready()
            out = S.tick()
        assert any(re.match('ALARM calibrations of 2026-01-03: ' + said, l) for l in out), out
        assert S.lines('choices') == [] and not starts(out) and S.cals.state()['nights']['2026-01-03']['chosen'] is None


@pytest.mark.parametrize('why, counts', [('OSError: [Errno 5] Input/output error', False), ('BadZipFile: not a zip file', False),
                                         ('ValueError: the curve holds from 2026-11-28 to now, not for the night', True)])
def test_a_choice_that_lost_the_pair_to_a_fault_is_made_again(cal, monkeypatch, why, counts):
    monkeypatch.setattr(ES, 'XY_CURVE_TABLES', True)
    with cal('cal_lost') as S:
        monkeypatch.setattr(S.cals, 'records', lambda night: [{'kind': 'night', 'xy_reason': why}])
        S.at('2026-01-03T05:00:00Z')
        S.health = ('2026-01-03T02:30:00Z', [3, 41])
        out = S.tick([E])
        for _ in range(3):
            S.run_ready()
            out = S.tick()
        told = [l for l in out if l.startswith('ALARM calibrations of 2026-01-03: RuntimeError: records without X-Y phase and leakage tables: ' + why)]
        assert len(S.lines('choices')) == 1 and bool(told) != counts and starts(out) == counts, out
        monkeypatch.setattr(S.cals, 'records', lambda night: [{'kind': 'night', 'xy_reason': ''}])
        out = S.tick()
        assert len(S.lines('choices')) == (1 if counts else 2) and starts(out) != counts, out
