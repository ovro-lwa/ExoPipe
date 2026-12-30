"""The new hours of the driver (exopipe/phase3/core/new_hours.py): where raw data are read, which hours are started by themselves and
when, and the refusal of those whose raw data will be gone. The fake Slurm and the fake programs of tests/test_drive_front_gpu.py, a
clock of its own, and a recorders' folder of empty files."""
import datetime
import json
import os
import re
import subprocess
import sys
import time
import types

import pytest

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
from exopipe.phase3.core import driver, front, new_hours                                             # noqa: E402
from test_drive import _cli, NO_KEY, REPO                                                                        # noqa: E402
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
        super().__init__(name, plan, front=dict({'RAW_FIRST_NIGHT': DATE, 'ENGINE_JOB_S': 1900}, **(front or {})), **kw)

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


@pytest.mark.parametrize('last', SBS)
def test_an_hour_waits_for_the_last_sets_of_every_subband(last):
    others = [sb for sb in SBS if sb != last]
    with New('grace') as S:
        S.record_sets(BEGIN, END + 120, others)
        S.record_sets(BEGIN, END, [last])                                        # stopped with the hour
        for S.now in (END + 200, END + 1799):
            assert S.tick() == [] and S.hours() == []
        S.record_sets(END + 1801, END + 1900, [last])                            # it comes back
        assert any('NEW HOUR' in l and 'no set' not in l for l in S.tick())
    with New('silent') as S:
        S.record_sets(BEGIN, END + 120, others)
        S.now = END + 1801
        assert any(l.startswith(f'NEW HOUR {E}') and l.endswith(f'no set after its end after 1800 s: {last}') for l in S.tick())


def test_an_added_hour_waits_for_its_last_sets_too():
    """It holds no other hour back; after the grace time it goes as it is"""
    old = '07h_2026-01-02'                                                       # read from the archive, so behind it
    with New('added_early', front={'RAW_FIRST_NIGHT': None}) as S:
        with open(S.allow_file, 'a') as f:
            f.write('07h 2026-01-02\n')
        S.record(night='2026-01-02')
        S.record_sets(BEGIN, END + 120, SBS[1:])
        S.now = END - 600
        S.tick([E, old])
        assert S.hour(E)['waiting_reason'] == f'{new_hours.INCOMPLETE}: 18MHz, 23MHz, 27MHz' and S.hour(old)['state'] == 'front'
        assert not any(' waits: ' in l for l in S.tick())                        # said once
        S.now = END + 200
        S.tick()
        assert (S.hour(E)['state'], S.hour(E)['waiting_reason']) == ('waiting', f'{new_hours.INCOMPLETE}: 18MHz')
        S.record_sets(END, END + 120, SBS[:1])
        S.tick()
        assert S.hour(E)['state'] == 'front' and S.spec()['roots']['raw'] == S.buffer
    with New('added_grace', front={'RAW_FIRST_NIGHT': None}) as S:
        S.now = END + 1801
        S.tick([E])
        assert S.hour(E)['state'] == 'front'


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


def in_order(hours):
    return [h['epoch'] for h in sorted(hours, key=driver._order_key)]


def test_the_newest_hour_of_the_archive_is_first():
    """By time: on 2026-10-20 LST 23h (05 UTC) comes before 01h (07 UTC)"""
    with New('order_archive') as S:
        S.now = driver.hour_utc_range('01h_2026-10-20')[0] + 30 * 3600
        hours = [driver.new_hour(e, 'night', 'raw') for e in ('23h_2026-10-20', '01h_2026-10-20', '05h_2026-10-19')]
        assert in_order(hours) == ['01h_2026-10-20', '23h_2026-10-20', '05h_2026-10-19']


def test_the_hour_whose_raw_data_are_deleted_first_is_first():
    """Within its tier, before those of the archive, also while it is under way; once its subbands have ended it goes among the others"""
    old, first, later = f'07h_2026-01-01', E, f'08h_{DATE}'
    with New('order_raw', WINDOW_HOURS={'night': 9, 'backlog': 9}) as S:
        S.now = END + 4000
        hours = {e: driver.new_hour(e, 'night', 'add') for e in (old, later, first)}
        hours['06h_2026-01-03'] = driver.new_hour('06h_2026-01-03', 'backlog', 'add')
        assert in_order(hours.values()) == [first, later, old, '06h_2026-01-03']
        S.record_sets(BEGIN, END + 3700)
        S.dark({'07h': 1.0, '08h': 1.0})
        S.tick()
        S.run_ready()                                                            # the two plans
        S.tick()
        assert set(S.where()) == {_pre(f'p1.{sb}') for sb in SBS}                # all three places
        hours = driver.load_hours()
        assert in_order(hours.values()) == [first, later] and [new_hours.unread(h) for h in hours.values()] == [3, 3]
        S.run_ready()
        S.tick()
        assert in_order(driver.load_hours().values()) == [later, first]


NIGHT = [f'{k:02d}h' for k in range(1, 13)]


@pytest.mark.parametrize('order', ['deleted first', 'newest first'])
def test_a_night_that_waited_for_its_calibration_is_read_in_time(monkeypatch, order):
    """Twelve hours of 16 subbands may start 14.5 h after the first one began, on 8 places, 1900 s per job. Slurm is simulated: a job ends
    when its time is over. In the order of the deletion nothing is lost; with the newest hour first (as it was) something is"""
    start = driver.hour_utc_range(f'01h_{DATE}')[0] + 14.5 * 3600
    clock, jobs, ended, lost, gmtime = [start], {}, {}, [], time.gmtime
    pool = tuple((f'gpu{x}', 2) for x in 'ABCD')
    with New('night', pool=pool, front={'SUBBANDS': None, 'ENGINE_SUBBAND_BYTES': 0}, WINDOW_HOURS={'night': 24, 'backlog': 4}) as S:
        every = front.hour_subbands('gpu')
        S.dark(dict.fromkeys(NIGHT, 1.0))
        cal = {'record': {'table': S.bp}, 'path': S.record()}, [], None
        if order == 'newest first':
            monkeypatch.setattr(driver, '_order_key', lambda h: -driver.hour_utc_range(h['epoch'])[0])

        def submit(cmd, **kw):
            jid = str(len(jobs) + len(ended) + 1)
            jobs[jid] = kw['name'][len('exo3_'):].split('.', 1) + [clock[0]]
            return jid
        for name, fake in (('submit', submit), ('live', lambda user: {j: dict(state='RUNNING', reason='None', name='exo3_' + '.'.join(v[:2]))
                                                                      for j, v in jobs.items()}),
                           ('accounting', lambda ids: {j: ended[j] for j in ids if j in ended}), ('nodes', lambda: {'cpu'}),
                           ('node_states', lambda nodes: dict.fromkeys(nodes, 'idle')), ('partitions', lambda: {'nightp', 'backp'})):
            monkeypatch.setattr(driver.slurm, name, fake)
        monkeypatch.setattr(new_hours, 'recorded_past', lambda sb, t: True)
        monkeypatch.setattr(front, 'calibration', lambda lst, date: cal)
        monkeypatch.setattr(new_hours, '_now', lambda: clock[0])
        monkeypatch.setattr(time, 'time', lambda: clock[0])
        monkeypatch.setattr(time, 'gmtime', lambda t=None: gmtime(clock[0] if t is None else t))
        most, said = 0, []
        while clock[0] < start + 24 * 3600 and not (len(ended) and not jobs):
            for j, (epoch, key, t) in list(jobs.items()):
                if clock[0] - t < {'plan': 300}.get(key, 1900) or key == 'wb':
                    continue
                if key != 'plan' and clock[0] > new_hours.gone(epoch):
                    lost.append((epoch, key))
                front._wjson(front.stage_path(epoch, key), {'stage': key, 'status': 'done', 'slurm_job': j, 'started': driver._now()})
                ended[j] = {'state': 'COMPLETED', 'exit': '0:0', 'elapsed': '00:30:00', 'nodes': 'cpu'}
                del jobs[j]
            said += [l for l in S.tick() if l.startswith('ALARM')]
            most = max(most, sum(key.startswith('p1.') for _, key, _ in jobs.values()))
            if all(key == 'wb' for _, key, _ in jobs.values()) and jobs:
                break
            clock[0] += 120
        done = {lst: sum(front.stage_record(f'{lst}_{DATE}', f'p1.{sb}').get('status') == 'done' for sb in every) for lst in NIGHT}
        monkeypatch.undo()
    assert most == 8 and len(every) == 16
    good = not lost and not said and set(done.values()) == {16}
    assert good == (order == 'deleted first'), (lost, done, said)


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
        S.record_sets(BEGIN, END + 120)
        monkeypatch.setattr(new_hours, 'dark_share', broken)
        out = S.tick([E])
        assert 'ALARM new hours not looked for: OSError: Lustre is away' in out and S.hour(E)['state'] == 'front'


def test_an_error_at_one_hour_does_not_hold_the_others_back(monkeypatch):
    real = new_hours.recorded_past

    def broken(subband, t):
        if t == END:
            raise OSError('Lustre is away')
        return real(subband, t)
    with New('error_one') as S:
        S.dark(SHARES)
        S.record_sets(BEGIN - 3600, END + 3800)
        S.now = END + 3900                                                       # 07h is past its grace time: it is not looked at any more
        monkeypatch.setattr(new_hours, 'recorded_past', broken)
        out = S.tick()
        assert S.hours() == [f'06h_{DATE}', f'08h_{DATE}'] and f'ALARM new hour {E} not looked at: OSError: Lustre is away' in out, out
        monkeypatch.undo()
        S.tick()
        assert S.hours() == [f'06h_{DATE}', E, f'08h_{DATE}']


def test_an_hour_whose_record_cannot_be_read_is_not_taken_again():
    with New('unreadable') as S:
        S.record_sets(BEGIN, END + 120)
        S.tick()
        path, jobs = driver.hour_path(E), set(S.jobs())
        with open(path) as f:
            kept = f.read()
        with open(path, 'w') as f:
            f.write(kept[:40])
        out = S.tick() + S.tick([E])
        assert sum(l.startswith(f'ALARM {E}: its record {path} cannot be read') for l in out) == 2 and set(S.jobs()) == jobs, out
        assert any(l == f'{E}: its record {path} cannot be read; not added' for l in out), out
        with open(path) as f:
            assert f.read() == kept[:40]
        with open(path, 'w') as f:
            f.write(kept)
        S.through(8)
        assert S.hour(E)['state'] == 'finished' and len(S.calls('plan')) == 1


# ---- raw data that will be gone ------------------------------------------------------------------------------------------
def test_an_hour_that_cannot_be_read_in_time_is_refused():
    """Three jobs on 2 + 1 places take 1900 s: until then before the deletion it may start; it waited for its calibration"""
    with New('late') as S:
        os.remove(S.record())
        S.record_sets(BEGIN, END + 120)
        S.tick()
        S.now = GONE - 7201
        assert not any('ALARM' in l for l in S.tick())
        S.now = GONE - 7199                                                      # less than 2 h
        out = S.tick()
        assert S.hour(E)['state'] == 'waiting' and any(l.startswith(f'ALARM hour {E}: 3 of its subbands are not read yet') for l in out), out
        S.now = GONE - 1901
        assert not any('ALARM' in l for l in S.tick())                           # once
        S.now += 2
        out = S.tick()
        h = S.hour(E)
        assert (h['state'], h['outcome']) == ('finished', 'refused') and not S.jobs()
        why = (f'not started: its raw data in {S.buffer} are deleted from {at(GONE)} on, before Phase 1 could have read them: 3 GPU '
               f'jobs after 0 of the hours before it, on 3 places, take about 0.5 h (it waited: {front.NO_RECORD} in {S.cal})')
        assert h['front']['reason'] == why and f'ALARM new hour {E} refused: {why}' in out, h['front']
        S.now += 86400                                                           # its averaged sets are in the archive now
        S.record()
        driver.request('retry', [E])
        S.tick()
        assert S.hour(E)['state'] == 'front' and S.spec()['roots']['raw'] == S.raw


def test_the_hours_before_it_count():
    """07h has three jobs on one place: 08h needs six runs, whether 07h is under way or waits as well"""
    e8 = f'08h_{DATE}'
    last = new_hours.gone(e8) - 6 * 1900
    with New('queue_waiting', pool=(('gpuA', 1),)) as S:
        os.remove(S.record())
        S.dark({'07h': 1.0, '08h': 1.0})
        S.now = last + 1
        S.tick()
        assert S.hour(E)['state'] == 'waiting' and '3 GPU jobs after 3 of the hours before it' in S.hour(e8)['front']['reason']
    with New('queue_archive', pool=(('gpuA', 1),), front={'RAW_FIRST_NIGHT': None}) as S:        # of the hours behind it, their jobs in Slurm
        S.record_sets(BEGIN, END + 120)
        old = '07h_2026-01-02'
        with open(S.allow_file, 'a') as f:
            f.write('07h 2026-01-02\n')
        S.record(night='2026-01-02')
        S.tick([old])
        S.run_ready()
        S.tick()
        assert list(S.where()) == [f'exo3_{old}.p1.18MHz']
        os.remove(S.record())
        S.now = GONE - 4 * 1900 - 1
        S.tick([E])
        assert S.hour(E)['state'] == 'waiting', S.hour(E)
        S.now += 2
        S.tick()
        assert '3 GPU jobs after 1 of the hours before it, on 1 places' in S.hour(E)['front']['reason']
    with New('queue', pool=(('gpuA', 1),)) as S:
        S.record_sets(BEGIN, END + 3720)
        with open(S.cfg, 'a') as f:
            f.write("driver.WINDOW_HOURS = {'night': 1, 'backlog': 1}\n")
        from exopipe.phase3.config import CFG
        CFG.apply_override_file(S.cfg)
        S.dark({'07h': 1.0, '08h': 1.0})
        S.now = END + 3800
        S.tick()
        assert (S.hour(E)['state'], S.hour(e8)['state']) == ('front', 'waiting')
        S.now = last - 1
        S.tick()
        assert S.hour(e8)['state'] == 'waiting'
        S.now += 2
        S.tick()
        assert '3 GPU jobs after 3 of the hours before it, on 1 places' in S.hour(e8)['front']['reason']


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


def test_an_hour_under_way_that_cannot_be_read_in_time_is_named():
    """With less than 2 h left; earlier if its subbands take longer than what is left; not before"""
    with New('slow_hour', plan={'p1.18MHz': ['wait'] * 9}) as S:
        S.record_sets(BEGIN, END + 120)
        S.tick()
        for _ in range(2):
            S.run_ready()
            S.tick()
        S.now = GONE - 7201
        assert not any(l.startswith('ALARM') for l in S.tick())
        S.now = GONE - 7199
        said = [l for l in S.tick() + S.tick() if l.startswith('ALARM')]
        assert len(said) == 1 and said[0].startswith(f'ALARM hour {E}: 1 of its subbands are not read yet, and its raw data are deleted from '
                                                     f'{at(GONE)} on: 1 GPU jobs after 0') and 'Phase 1 2/3 done' in said[0], said
    with New('long_hour', pool=(('gpuA', 1),), front={'ENGINE_JOB_S': 4000}) as S:
        S.record_sets(BEGIN, END + 120)
        S.tick()
        S.now = GONE - 12001
        assert not any(l.startswith('ALARM') for l in S.tick())
        S.now += 2
        assert sum(l.startswith(f'ALARM hour {E}: 3 of its subbands') for l in S.tick()) == 1 and S.hour(E)['state'] == 'front'


def test_a_failed_new_hour_raises_an_alarm_an_added_one_does_not():
    for how in ('new', 'added'):
        with New(f'alarm_{how}', plan={'plan': ['refuse']}, front={'RAW_FIRST_NIGHT': DATE if how == 'new' else None}) as S:
            S.record_sets(BEGIN, END + 120)
            out = S.tick([] if how == 'new' else [E]) + S.through(2)
            assert S.hour(E)['outcome'] == 'refused', S.hour(E)
            assert any(l.startswith(f'ALARM new hour {E} refused: the plan step refused') for l in out) == (how == 'new'), out


# ---- a part of the hour is lost ------------------------------------------------------------------------------------------
def retry(S, dry=False):
    r = _cli('drive', 'retry', '--epochs', E, '--cores', 'none', '--config', S.cfg)
    assert r.returncode == 0, r.stdout + r.stderr
    return S.tick(dry=dry)


def test_the_refused_subbands_of_a_finished_new_hour_run_again():
    """One ALARM names them; `drive retry` makes them, the later stages and a new chain, and nothing that is done"""
    with New('lost', plan={'p1.23MHz': ['refuse', 'done']}) as S:
        S.record_sets(BEGIN, END + 120)
        out = S.tick() + S.through(12)
        said = [l for l in out if l.startswith('ALARM')]
        assert len(said) == 1 and said[0].startswith(f'ALARM new hour {E} goes on without 1 of its 3 subbands; `drive retry`'), said
        assert "now, if the hour waits for its LST's new co-adds" in said[0], said
        assert f'(until {at(GONE)}): now, ' in said[0] and ' finished: 23MHz: ' in said[0] and 'antenna lookup failed' in said[0], said
        h = S.hour(E)
        assert (h['state'], h['outcome']) == ('finished', 'done') and len(S.calls('p1.23MHz')) == 1
        before = json.dumps(h), len(S.jobs())
        out = retry(S, dry=True)
        assert any(l.startswith(f'DRY-RUN RETRY {E}: ended done; front stages plan, p1.23MHz, wb, p2, p2out run again') for l in out), out
        assert (json.dumps(S.hour(E)), len(S.jobs())) == before and S.stage('p1.23MHz')['status'] == 'refused'
        out = S.tick() + S.through(12)
        assert any(l.startswith(f'{E}: finished without 23MHz: they run again, then a new Phase 3 chain') for l in out), out
        new = S.hour(E)
        assert (new['state'], new['outcome'], new['jobs_previous']) == ('finished', 'done', [h['job']]) and new['job'] not in (None, h['job'])
        assert new['front']['refused'] == {} and new['phase2_run'] != h['phase2_run'] and not any(l.startswith('ALARM') for l in out), out
        assert [len(S.calls(k)) for k in ('plan', 'p1.18MHz', 'p1.23MHz', 'p1.27MHz', 'wb', 'p2')] == [2, 1, 2, 1, 2, 2]
        n = len([x for x in h['submissions'] if x['kind'] == 'stage'])
        assert len([x for x in new['submissions'] if x['kind'] == 'stage']) == 2 * n > 0


def test_refused_subbands_stay_refused_once_their_raw_data_are_deleted():
    """The hour keeps its folder once a subband is done. A finished hour is retried as before; one that failed goes on without them"""
    with New('lost_late', plan={'p1.23MHz': ['refuse', 'done']}) as S:
        S.record_sets(BEGIN, END + 120)
        S.tick()
        S.through(12)
        h, S.now = S.hour(E), GONE
        assert h['state'] == 'finished'
        out = retry(S)
        assert any(l == f'{E}: p1.23MHz stay refused: the raw data in {S.buffer} are deleted' for l in out), out
        assert any(l.startswith(f'RETRY {E}: ended done; every step ended done') for l in out) and S.hour(E)['job'] == h['job'], out
        S.through(3)
        assert len(S.calls('p1.23MHz')) == 1
    with New('lost_failed', plan={'p1.23MHz': ['refuse', 'done'], 'wb': ['fail'] * 3 + ['done']}) as S:
        S.record_sets(BEGIN, END + 120)
        S.tick()
        S.through(8)
        assert S.hour(E)['outcome'] == 'failed' and S.hour(E)['state'] == 'finished', S.hour(E)
        S.now = GONE
        out = retry(S)
        assert any('front stages wb, p2, p2out run again' in l for l in out), out
        S.through(12)
        assert S.hour(E)['outcome'] == 'done' and len(S.calls('plan')) == len(S.calls('p1.23MHz')) == 1, S.hour(E)


@pytest.mark.parametrize('late', [False, True])
def test_a_retry_looks_for_the_raw_data_anew_while_no_subband_is_done(late):
    with New('lost_all', plan={f'p1.{sb}': ['refuse', 'done'] for sb in SBS}) as S:
        S.record_sets(BEGIN, END + 120)
        S.tick()
        S.through(4)
        h = S.hour(E)
        assert h['outcome'] == 'refused' and S.spec()['roots']['raw'] == S.buffer and h['raw_until'] == at(GONE)
        S.now = GONE if late else GONE - 7300
        out = retry(S)
        root = S.raw if late else S.buffer
        assert S.spec()['roots']['raw'] == root and (S.hour(E).get('raw_until') is None) == late, S.hour(E)
        assert any('no subband is done, and its raw data are now looked for in' in l for l in out) == late, out
        assert new_hours.unread(S.hour(E)) == (0 if late else 3)
        S.through(3)
        assert S.calls('plan')[-1]['roots']['raw'] == S.calls('p1.18MHz')[-1]['roots']['raw'] == root and len(S.calls('plan')) == 2


# ---- switches ------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('change, said', [
    ({}, None), ({'RAW_FIRST_NIGHT': 'tonight'}, 'no date'), ({'ENABLED': False}, 'front.ENABLED is False'),
    ({'PHASE1_ROUTE': 'cpu'}, "front.PHASE1_ROUTE 'cpu'"), ({'CAL_RECORDS': ''}, 'CAL_RECORDS names no folder'),
    ({'ENGINE_FLAGS': ()}, 'front.ENGINE_FLAGS names no engine'), ({'GPU_POOL': 'other'}, "NODE_POOLS['other']"), ('buffer', 'cannot be read'),
    ('partition', "no Slurm partition for the tier 'night'")])
def test_the_driver_does_not_start_where_every_new_hour_would_be_refused(change, said):
    from exopipe.phase3.config import CFG
    with New('refusal', front={} if isinstance(change, str) else change) as S:
        if change == 'buffer':
            os.rmdir(S.buffer)
        elif change == 'partition':
            CFG.set('driver.PARTITIONS', None)
            assert new_hours.refusal('general') is None
        why = new_hours.refusal()
        assert (why is None) == (said is None) and (said or '') in (why or ''), why


def test_the_key_of_the_front_end():
    """Its roots are the four that the front end writes in production. No driver test has the key, nor a program that one starts"""
    from exopipe.phase3.config import CFG
    from exopipe.phase3.config.shared import _FRONT_ROOTS
    CFG.reset()
    p, fr = CFG.paths, CFG.front
    assert front.ALLOW_KEY == 'front:epoch' and p.PRODUCTION_WRITES_ALLOWED[front.ALLOW_KEY] == _FRONT_ROOTS and not p.PRODUCTION_WRITES
    assert _FRONT_ROOTS == (p.PHASE1_ROOT, p.PHASE2_ROOT, fr.PHASE2_WORK_ROOT, fr.JUPITER_ROOT) == tuple(front.roots().values())
    assert fr.PHASE2_WORK_ROOT.startswith('/fast/pipeline/') and fr.ENGINE_WORK_ROOT.startswith('/fast/pipeline/')   # its own user's
    with open(os.path.join(REPO, 'exopipe', 'phase1', 'jupiter_flag_qa.py')) as f:
        assert f'\nJOVIAN_ROOT = "{fr.JUPITER_ROOT}"' in f.read()
    assert front.root_refusal(front.roots()) is None
    with New('no_key') as S:
        assert front.roots()['phase1'] == S.p1 and front.roots()['phase2'] == S.p2
    assert front.ALLOW_KEY in p.PRODUCTION_WRITES_ALLOWED
    ask = NO_KEY.split('from exopipe.phase3.cli')[0] + 'from exopipe.phase3.core import front; print(front.roots()["phase1"])'
    r = subprocess.run([sys.executable, '-c', ask], cwd=REPO, env=dict(os.environ, PYTHONPATH=REPO), capture_output=True, text=True)
    assert r.stdout.strip() == p.PHASE1_TEST_ROOT, r.stdout + r.stderr


def test_with_its_key_the_front_end_writes_production_and_the_chain_needs_no_other_root():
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
            CFG.paths.PRODUCTION_WRITES_ALLOWED = {front.ALLOW_KEY: [r for k, r in prod.items() if k != left_out]}
            assert front.roots() == prod
            if left_out != 'jupiter':                                            # in this test it lies under no production root
                assert f'the {left_out} root {prod[left_out]} is or overlaps' in front.root_refusal(prod)
                assert 'refactor window' in new_hours.refusal()
        CFG.paths.PRODUCTION_WRITES_ALLOWED = {front.ALLOW_KEY: tuple(prod.values())}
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


def test_a_recorders_folder_that_cannot_be_read_ends_them_with_74_and_takes_no_hour():
    """It may be back in a minute: no refusal for which a person must act. A driver that runs already does not take its hours for empty"""
    with New('away') as S:
        S.now = END + 1801
        os.rmdir(S.buffer)
        for _ in range(2):
            assert [l for l in S.tick() if 'ALARM new hours not looked for: OSError' in l and 'cannot be read on this node' in l]
        assert S.hours() == []
        for action in ('tick', 'loop'):
            r = _cli('drive', action, '--cores', 'none', '--config', S.cfg, env={'FAKE_SLURM_STATE': S.state})
            assert r.returncode == driver.EXIT_LATER == 74 and 'cannot be read on this node; nothing submitted' in r.stdout, r.stdout + r.stderr
        os.mkdir(S.buffer)
        assert any('NEW HOUR' in l for l in S.tick())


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
