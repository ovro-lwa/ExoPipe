"""The new hours of the driver (exopipe/phase3/core/new_hours.py): where raw data are read, which hours are started by themselves and
when, and the refusal of those whose raw data will be gone. The fake Slurm and the fake programs of tests/test_drive_front_gpu.py, a
clock of its own, and a recorders' folder of empty files."""
import datetime
import json
import os
import re
import sys
import time
import types

import pytest

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
from exopipe.phase3.core import driver, front, new_hours                                             # noqa: E402
from test_drive import _cli, REPO                                                                        # noqa: E402
from test_drive_front import DATE, E, SBS, _pre                                                    # noqa: E402
from test_drive_front_gpu import Gpu                                                               # noqa: E402

BEGIN, END = driver.hour_utc_range(E)
GONE = BEGIN // 3600 * 3600 + 86400                              # the folder of the UTC hour of its first set is deleted
SHARES = {'05h': 0.59, '06h': 0.6, '07h': 1.0, '08h': 1.0}


def at(t):
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t))


class New(Gpu):
    """Automatic start from the night DATE on: S.now is the clock, S.record_sets writes the recorders' files"""

    def __init__(self, name, plan=None, front=None, **kw):
        super().__init__(name, plan, front=dict({'RAW_FIRST_NIGHT': DATE}, **(front or {})), **kw)

    def __enter__(self):
        super().__enter__()
        from exopipe.phase3.config import CFG
        self.buffer = os.path.join(self.d, 'slow')
        os.makedirs(self.buffer)
        with open(self.cfg, 'a') as f:
            f.write(f'paths.RAW_BUFFER_ROOT = {self.buffer!r}\n')
        CFG.apply_override_file(self.cfg)
        self.saved, self.now = (new_hours._now, dict(new_hours._DARK)), END + 200
        new_hours._now = lambda: self.now
        new_hours._DARK.clear()
        self.dark({'07h': 1.0})
        with open(self.allow_file, 'a') as f:
            f.write(''.join(f'{lst} {DATE}\n' for lst in SHARES))
        return self

    def __exit__(self, *exc):
        new_hours._now = self.saved[0]
        new_hours._DARK.clear()
        new_hours._DARK.update(self.saved[1])
        super().__exit__(*exc)

    def dark(self, shares, date=DATE):
        """The share of each LST hour of the date within the Sun limits; none on every other date near it"""
        for k in range(-12, 13):
            d = (datetime.date(*map(int, DATE.split('-'))) + datetime.timedelta(days=k)).isoformat()
            new_hours._DARK.setdefault(d, {})
        new_hours._DARK[date] = dict(shares)

    def record_sets(self, first, last, subbands=SBS):
        """One set a minute of each subband from first to last (s since 1970)"""
        for sb in subbands:
            for t in range(int(first), int(last), 60):
                folder = os.path.join(self.buffer, sb, time.strftime('%Y-%m-%d/%H', time.gmtime(t)))
                os.makedirs(folder, exist_ok=True)
                open(os.path.join(folder, time.strftime(f'%Y%m%d_%H%M%S_{sb}.ms.tar', time.gmtime(t))), 'w').close()

    def hours(self):
        return sorted(set(driver.load_hours()) | driver.finished_epochs())


# ---- where the raw data are read -----------------------------------------------------------------------------------------
def test_a_new_hour_is_read_from_the_recorders_folder_an_older_one_from_the_archive():
    """The recorders' folder of a UTC hour is deleted as a whole: the hour's first set decides. And the site's own folders"""
    from exopipe.phase3.config import CFG
    CFG.reset()
    assert (CFG.paths.RAW_BUFFER_ROOT, CFG.paths.RAW_ROOT) == ('/lustre/pipeline/slow', '/lustre/pipeline/night-time/averaged')
    with New('raw_root') as S:
        assert 0 < BEGIN % 3600
        for t, root in ((GONE - 1, S.buffer), (GONE, S.raw)):
            S.now = t
            assert new_hours.raw_root(E) == root


@pytest.mark.parametrize('age_h, new', [(2, True), (30, False)])
def test_an_added_hour_gets_the_raw_folder_by_its_age(age_h, new):
    with New('raw_added', front={'RAW_FIRST_NIGHT': None}) as S:
        S.now = BEGIN + age_h * 3600
        S.tick([E])
        root = S.buffer if new else S.raw
        assert S.spec()['roots']['raw'] == root
        S.run_ready()
        assert S.calls('plan')[0]['roots']['raw'] == root                        # in the plan's environment, and so in Phase 1's
        S.now = BEGIN + 40 * 3600                                               # the hour keeps it
        S.tick()
        S.run_ready()
        assert S.calls('p1.23MHz')[0]['roots']['raw'] == root


# ---- which hours, and when -----------------------------------------------------------------------------------------------
def test_a_complete_hour_starts_once():
    with New('start') as S:
        S.record_sets(BEGIN, END + 120)
        S.now = END + 179                                                        # its last files may still be on their way
        assert S.tick() == [] and S.hours() == []
        S.now = END + 181
        out = S.tick()
        assert any(l.startswith(f'NEW HOUR {E} (night): {at(BEGIN)} to {at(END)}, 100% of it') and 'no set' not in l for l in out), out
        assert S.hours() == [E] and S.where() == {_pre('plan'): None}
        h = S.hour(E)
        assert (h['tier'], h['source'], h['state']) == ('night', 'raw', 'front') and S.spec()['roots']['raw'] == S.buffer
        for _ in range(2):                                                       # each tick reads the records anew, as after a restart
            assert not any('NEW HOUR' in l for l in S.tick())
        assert len(S.jobs()) == 1, S.jobs()
        S.through(8)
        assert S.hour(E)['state'] == 'finished' and len(S.calls('plan')) == 1 and len(S.calls('p1.23MHz')) == 1
        assert not any('NEW HOUR' in l for l in S.tick()) and S.hours() == [E]


def test_off_by_default():
    from exopipe.phase3.config import CFG
    CFG.reset()
    assert CFG.front.RAW_FIRST_NIGHT is None and new_hours.refusal() is None
    with New('off', front={'RAW_FIRST_NIGHT': None}) as S:
        S.record_sets(BEGIN, END + 120)
        assert S.tick() == [] and S.hours() == []


def test_only_from_the_first_night_and_only_dark_hours():
    """05h lies to 59 % within the Sun limits, 06h to 60 %; the night before the first one is not looked at"""
    with New('which') as S:
        S.dark(dict.fromkeys(SHARES, 1.0), '2026-01-02')
        S.dark(SHARES)
        S.record_sets(BEGIN - 86400, END + 3700)
        S.now = END + 3500                                                       # 08h ends 90 s later
        S.tick()
        assert S.hours() == [f'06h_{DATE}', E]
        S.now += 300
        S.tick()
        assert S.hours() == [f'06h_{DATE}', E, f'08h_{DATE}']


def test_an_hour_waits_for_the_last_sets_of_every_subband():
    with New('grace') as S:
        S.record_sets(BEGIN, END + 120, SBS[1:])
        S.record_sets(BEGIN, END, SBS[:1])                                       # stopped with the hour
        for S.now in (END + 200, END + 1799):
            assert S.tick() == [] and S.hours() == []
        S.record_sets(END + 1801, END + 1900, SBS[:1])                           # it comes back
        assert any('NEW HOUR' in l and 'no set' not in l for l in S.tick())
    with New('silent') as S:
        S.record_sets(BEGIN, END + 120, SBS[1:])
        S.now = END + 1801
        assert any(l.startswith(f'NEW HOUR {E}') and l.endswith('no set after its end after 1800 s: 18MHz') for l in S.tick())


def test_a_set_after_the_end_may_lie_in_a_later_folder():
    with New('folders') as S:
        late = (int(END) // 3600 + 1) * 3600 + 5                                 # a break until the next hour of UTC
        S.record_sets(late, late + 50)
        S.now = late + 20
        assert all(new_hours.recorded_past(sb, END) for sb in SBS) and not new_hours.recorded_past('82MHz', END)
        assert not new_hours.recorded_past(SBS[0], late + 1)


def test_13_mhz_and_all_others_are_looked_for():
    """An hour has the subbands of the GPU route; here all but 13 MHz have ended"""
    with New('all', front={'SUBBANDS': None}) as S:
        every = front.hour_subbands('gpu')
        S.record_sets(END - 60, END + 120, every[1:])
        assert every[0] == '13MHz' and len(every) == 16 and S.tick() == []
        S.record_sets(END - 60, END + 120, every[:1])
        assert any('NEW HOUR' in l for l in S.tick())


def test_the_newest_hour_is_first():
    """By time: on 2026-10-20 LST 23h (05 UTC) comes before 01h (07 UTC)"""
    from exopipe.phase3.config import CFG
    CFG.reset()
    hours = [driver.new_hour(e, 'night', 'raw') for e in ('01h_2026-10-20', '23h_2026-10-20', '05h_2026-10-19')]
    assert [h['epoch'] for h in sorted(hours, key=driver._order_key)] == ['05h_2026-10-19', '23h_2026-10-20', '01h_2026-10-20']


def test_the_sun_limits_are_those_of_the_plan():
    """The night of 2026-12-29: the first and the last hour are dark in part"""
    pytest.importorskip('astropy')
    new_hours._DARK.clear()
    got = new_hours.dark_share('2026-12-29')
    whole = [lst for lst, x in got.items() if x == 1]
    part = {lst: round(x, 2) for lst, x in got.items() if 0 < x < 1}
    new_hours._DARK.clear()
    assert abs(part['00h'] - 0.08) < 0.03 and abs(part['12h'] - 0.75) < 0.03               # 28 and 268 of the 358 sets
    assert whole == [f'{h:02d}h' for h in range(1, 12)] and list(part) == ['00h', '12h'], (whole, part)


def test_an_error_does_not_stop_the_pass(monkeypatch):
    def broken(date):
        raise OSError('Lustre is away')
    with New('error') as S:
        monkeypatch.setattr(new_hours, 'dark_share', broken)
        out = S.tick([E])
        assert 'ALARM new hours not looked for: OSError: Lustre is away' in out and S.hour(E)['state'] == 'front'


# ---- raw data that will be gone ------------------------------------------------------------------------------------------
def test_an_hour_that_cannot_be_read_in_time_is_refused():
    """Three jobs on 2 + 1 places take 1900 s: until then before the deletion it may start; it waited for its calibration"""
    with New('late') as S:
        os.remove(S.record())
        S.record_sets(BEGIN, END + 120)
        S.tick()
        S.now = GONE - 1901
        out = S.tick()
        assert S.hour(E)['state'] == 'waiting' and any(l.startswith(f'ALARM new hour {E}: Phase 1 has not ended 12 h') for l in out)
        assert not any('ALARM' in l for l in S.tick())                           # once
        S.now += 2
        out = S.tick()
        h = S.hour(E)
        assert (h['state'], h['outcome']) == ('finished', 'refused') and not S.jobs()
        why = (f'not started: its raw data in {S.buffer} are deleted from {at(GONE)} on, before Phase 1 could have read them: 3 GPU '
               f'jobs after 0 of the hours under way, on 3 places, take about 0.5 h (it waited: {front.NO_RECORD} in {S.cal})')
        assert h['front']['reason'] == why and f'ALARM new hour {E} refused: {why}' in out, h['front']
        S.now += 86400                                                           # its averaged sets are in the archive now
        S.record()
        driver.request('retry', [E])
        S.tick()
        assert S.hour(E)['state'] == 'front' and S.spec()['roots']['raw'] == S.raw


def test_the_jobs_under_way_count():
    """08h has three jobs on one place: 07h needs six runs"""
    with New('queue', pool=(('gpuA', 1),)) as S:
        S.record_sets(BEGIN, END + 3720)
        with open(S.cfg, 'a') as f:
            f.write("driver.WINDOW_HOURS = {'night': 1, 'backlog': 1}\n")
        from exopipe.phase3.config import CFG
        CFG.apply_override_file(S.cfg)
        S.dark({'07h': 1.0, '08h': 1.0})
        S.now = END + 3800
        S.tick()
        assert (S.hour(E)['state'], S.hour(f'08h_{DATE}')['state']) == ('waiting', 'front')
        S.now = GONE - 6 * 1900 - 1
        S.tick()
        assert S.hour(E)['state'] == 'waiting'
        S.now += 2
        S.tick()
        assert '3 GPU jobs after 3 of the hours under way, on 1 places' in S.hour(E)['front']['reason']


def test_hours_that_passed_while_the_driver_was_down_are_named():
    """Two days later: refused, each with an ALARM, once; not read from the archive in silence"""
    with New('down') as S:
        S.dark(SHARES)
        S.now = END + 2 * 86400
        out = S.tick()
        assert S.hours() == [f'06h_{DATE}', E, f'08h_{DATE}'] and not S.jobs()
        assert sum(l.startswith('ALARM new hour ') and 'are deleted from' in l for l in out) == 3, out
        assert not any('ALARM' in l for l in S.tick())


def test_an_hour_added_by_hand_is_refused_too_but_not_the_archive_s():
    with New('by_hand', front={'RAW_FIRST_NIGHT': None}) as S:
        S.now = GONE - 100
        S.tick([E])
        assert S.hour(E)['outcome'] == 'refused' and 'are deleted from' in S.hour(E)['front']['reason']
        S.tick(['06h_2026-01-03'])                                               # its 24 h are over: the archive
        assert S.hour('06h_2026-01-03')['state'] == 'front', S.hour('06h_2026-01-03')


def test_a_new_hour_under_way_that_takes_too_long_is_named():
    with New('slow_hour', plan={'p1.18MHz': ['wait'] * 9}) as S:
        S.record_sets(BEGIN, END + 120)
        S.tick()
        for _ in range(2):
            S.run_ready()
            S.tick()
        S.now = END + 12 * 3600 + 1
        said = [l for l in S.tick() if l.startswith('ALARM')]
        assert len(said) == 1 and f'ALARM new hour {E}: Phase 1 has not ended 12 h after the hour' in said[0] and 'Phase 1 2/3 done' in said[0], said


def test_a_failed_new_hour_raises_an_alarm_an_added_one_does_not():
    for how in ('new', 'added'):
        with New(f'alarm_{how}', plan={'plan': ['refuse']}, front={'RAW_FIRST_NIGHT': DATE if how == 'new' else None}) as S:
            S.record_sets(BEGIN, END + 120)
            out = S.tick([] if how == 'new' else [E]) + S.through(2)
            assert S.hour(E)['outcome'] == 'refused', S.hour(E)
            assert any(l.startswith(f'ALARM new hour {E} refused: the plan step refused') for l in out) == (how == 'new'), out


# ---- switches ------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('change, said', [
    ({}, None), ({'RAW_FIRST_NIGHT': 'tonight'}, 'no date'), ({'ENABLED': False}, 'front.ENABLED is False'),
    ({'PHASE1_ROUTE': 'cpu'}, "front.PHASE1_ROUTE 'cpu'"), ({'CAL_RECORDS': ''}, 'CAL_RECORDS names no folder'),
    ({'ENGINE_FLAGS': ()}, 'front.ENGINE_FLAGS names no engine'), ({'GPU_POOL': 'other'}, "NODE_POOLS['other']"), ('buffer', 'cannot be read')])
def test_the_driver_does_not_start_where_every_new_hour_would_be_refused(change, said):
    with New('refusal', front={} if change == 'buffer' else change) as S:
        if change == 'buffer':
            os.rmdir(S.buffer)
        why = new_hours.refusal()
        assert (why is None) == (said is None) and (said or '') in (why or ''), why


def test_the_key_of_the_front_end():
    """Entered in no commit yet. Its roots are the four that the front end writes in production"""
    from exopipe.phase3.config import CFG
    from exopipe.phase3.config.shared import _FRONT_ROOTS
    CFG.reset()
    p, fr = CFG.paths, CFG.front
    assert front.ALLOW_KEY == 'front:epoch' and front.ALLOW_KEY not in p.PRODUCTION_WRITES_ALLOWED and not p.PRODUCTION_WRITES
    assert _FRONT_ROOTS == (p.PHASE1_ROOT, p.PHASE2_ROOT, fr.PHASE2_WORK_ROOT, fr.JUPITER_ROOT)
    with open(os.path.join(REPO, 'exopipe', 'phase1', 'jupiter_flag_qa.py')) as f:
        assert f'\nJOVIAN_ROOT = "{fr.JUPITER_ROOT}"' in f.read()
    assert front.roots()['phase1'] == p.PHASE1_TEST_ROOT and front.root_refusal(front.roots()) is None


def test_with_its_key_the_front_end_writes_production_and_the_chain_needs_no_other_root(monkeypatch):
    from exopipe.phase3.config import CFG
    with New('key') as S:
        prod = {k: os.path.join(S.d, 'production', k) for k in front.WRITE_ROOTS}
        for key, name in (('paths.PHASE1_ROOT', 'phase1'), ('paths.PHASE2_ROOT', 'phase2'), ('front.PHASE2_WORK_ROOT', 'phase2_work'),
                          ('front.JUPITER_ROOT', 'jupiter')):
            CFG.set(key, prod[name])
        S.record_sets(BEGIN, END + 120)
        S.tick()
        assert S.spec()['roots']['phase1'] == S.p1 and len(front.chain_forward(S.hour(E))) == 4        # not entered: as before
        assert 'production root' in front.root_refusal(prod)
        for left_out in front.WRITE_ROOTS:
            monkeypatch.setattr(CFG.paths, 'PRODUCTION_WRITES_ALLOWED', {front.ALLOW_KEY: [r for k, r in prod.items() if k != left_out]})
            assert front.roots() == prod
            if left_out != 'jupiter':                                            # in this test it lies under no production root
                assert f'the {left_out} root {prod[left_out]} is or overlaps' in front.root_refusal(prod)
                assert 'refactor window' in new_hours.refusal()
        monkeypatch.setattr(CFG.paths, 'PRODUCTION_WRITES_ALLOWED', {front.ALLOW_KEY: tuple(prod.values())})
        assert front.root_refusal(prod) is None and new_hours.refusal() is None
        assert front.root_refusal(S.spec()['roots']) is None                     # an hour under way keeps its test roots
        S.dark({'08h': 1.0})
        S.record_sets(END, END + 3800)
        S.now = END + 3900
        S.tick()
        e8 = f'08h_{DATE}'
        assert {k: S.spec(e8)['roots'][k] for k in prod} == prod and front.chain_forward(S.hour(e8)) == []


def test_a_user_who_cannot_write_the_results_does_not_start(monkeypatch):
    with New('user') as S:
        monkeypatch.setattr(os, 'access', lambda path, mode: path != S.d)        # the test roots lie there, not made yet
        assert new_hours.refusal().endswith(f'cannot write in {S.p1}, the phase1 root')


def test_drive_tick_and_loop_end_with_2():
    with New('refusal_cli', front={'CAL_RECORDS': ''}) as S:
        for action in ('tick', 'loop'):
            r = _cli('drive', action, '--cores', 'none', '--config', S.cfg, env={'FAKE_SLURM_STATE': S.state})
            assert r.returncode == 2 and 'front.CAL_RECORDS names no folder' in r.stdout + r.stderr, r.stdout + r.stderr
        r = _cli('drive', 'tick', '--dry-run', '--cores', 'none', '--config', S.cfg, env={'FAKE_SLURM_STATE': S.state})
        assert r.returncode == 0 and 'without --dry-run, drive tick refuses: front.RAW_FIRST_NIGHT' in r.stdout, r.stdout + r.stderr


def test_the_settings_of_the_front_end_do_not_reach_the_chain():
    """A step with an allowance key refuses every setting that names a path; no step of the chain reads front.* or driver.*"""
    with New('forward') as S:
        own, mixed = os.path.join(S.d, 'own.cfg'), os.path.join(S.d, 'mixed.cfg')
        with open(own, 'w') as f:
            f.write("# a comment\n\nfront.CAL_ROOT = '/a/folder'   # driver.X\ndriver.POLL_S = 5\n")
        with open(mixed, 'w') as f:
            f.write('front.ENABLED = True\nsearch.X = 1\n')
        fw = ['--config', own, '--set', 'front.CAL_ROOT=/a/folder', '--ruling-for', 'front.CAL_ROOT=F1', '--set', 'driver.POLL_S=5',
              '--config', mixed, '--set', 'search.X=1', '--config', '/no/such/file']
        assert driver.step_forward(fw) == ['--config', mixed, '--set', 'search.X=1', '--config', '/no/such/file']
        assert driver.Pass(forward=fw).forward == fw                             # the driver's own jobs get all of them
    for folder in ('steps', 'lib'):
        for d, _, names in os.walk(os.path.join(REPO, 'exopipe', 'phase3', folder)):
            for n in names:
                if n.endswith('.py') and (folder, n) != ('steps', 'drive.py'):
                    with open(os.path.join(d, n)) as f:
                        assert not re.search(r'\b(CFG|cfg|_cfg\(\))\.(front|driver)\b', f.read()), n


def test_a_new_hour_waits_while_the_front_end_is_off_and_lets_others_go():
    """Never into Phase 3 without its images"""
    from exopipe.phase3.config import CFG
    with New('switched_off') as S:
        S.record_sets(BEGIN, END + 120)
        S.tick(dry=True)
        assert S.hours() == []
        h = driver.new_hour(E, 'night', 'raw')
        os.makedirs(os.path.join(driver.root(), 'hours'))
        driver._wjson(driver.hour_path(E), h)
        with open(S.cfg, 'a') as f:
            f.write('front.ENABLED = False\nfront.RAW_FIRST_NIGHT = None\n')
        CFG.apply_override_file(S.cfg)
        S.tick(['06h_2026-01-03'], tier='night')
        assert S.hour(E)['waiting_reason'] == front.OFF and S.hour('06h_2026-01-03')['state'] == 'active'


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
