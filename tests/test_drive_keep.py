"""How `exopipe3 drive loop` is kept running and how its alarms leave it: driver.alarm, and deploy/cron/exopipe3-drive-keep.sh with a
fake driver."""
import fcntl
import glob
import os
import signal
import subprocess
import sys
import time

import pytest

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
from exopipe.phase3.core import driver                                                             # noqa: E402
from test_drive import REPO, Scenario                                                              # noqa: E402

KEEP = os.path.join(REPO, 'deploy', 'cron', 'exopipe3-drive-keep.sh')
FAKE = """#!/bin/bash
echo "$PWD|$EXOPIPE3_SITE|$*" >> {d}/started
echo "last line of the log"
[ -e {d}/run ] || exit $(cat {d}/status)
while [ -e {d}/run ]; do sleep 0.1; done
exit $(cat {d}/status)
"""


def lines(path):
    return open(path).read().splitlines() if os.path.exists(path) else []


# ---- the driver's own alarms -----------------------------------------------------------------------------------------------
def test_an_alarm_line_is_kept_and_sent_once_an_hour(monkeypatch):
    from exopipe.phase3.config import CFG
    with Scenario('alarm', ['s1 --epochs {item} --out OUT --units 1']) as S:
        sent, log = os.path.join(S.d, 'sent'), os.path.join(driver.root(), 'alarms.log')
        prog = os.path.join(S.d, 'send.sh')
        with open(prog, 'w') as f:
            f.write(f'#!/bin/bash\necho "$#|$1|$2" >> {sent}\n')
        os.chmod(prog, 0o755)
        os.makedirs(driver.root())
        CFG.set('driver.ALARM_CMD', f'{prog} -x')
        now = [1e9]
        monkeypatch.setattr(driver.time, 'time', lambda: now[0])
        said = []
        ps = driver.Pass(out=said.append)
        for t, text in ((0, 'ALARM a $(date) b'), (1, 'no ALARM'), (3599, 'ALARM a $(date) b'), (3599, 'ALARM c'), (3600, 'ALARM a $(date) b')):
            now[0] = 1e9 + t
            ps.out(text)
        assert len(said) == 5 and [l.split(' ', 1)[1] for l in lines(log)] == ['ALARM a $(date) b', 'ALARM c', 'ALARM a $(date) b']
        assert lines(sent) == ['2|-x|ALARM a $(date) b', '2|-x|ALARM c', '2|-x|ALARM a $(date) b']
        driver.Pass(dry=True, out=said.append).out('ALARM dry')
        assert len(lines(log)) == 3 and said[-1] == 'ALARM dry'


@pytest.mark.parametrize('cmd', ['/no/such/program', 'false'])
def test_an_alarm_that_cannot_be_sent_stops_nothing(cmd, capsys):
    from exopipe.phase3.config import CFG
    with Scenario('alarm_bad', ['s1 --epochs {item} --out OUT --units 1']):
        CFG.set('driver.ALARM_CMD', cmd)
        driver.alarm('ALARM x')                                                  # and no folder for alarms.log yet
        out = capsys.readouterr().out
        assert 'alarms.log not written' in out and 'driver.ALARM_CMD failed: ' in out


def test_a_failed_pass_is_an_alarm(monkeypatch):
    with Scenario('alarm_pass', ['s1 --epochs {item} --out OUT --units 1']):
        os.makedirs(driver.root())
        keep = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)

        def broken():
            signal.raise_signal(signal.SIGTERM)                                  # the last pass
            raise ValueError('broken')
        try:
            driver.loop(broken, interval=0)
        finally:
            signal.signal(signal.SIGTERM, keep[0]), signal.signal(signal.SIGINT, keep[1])
        assert [l.split(' ', 1)[1] for l in lines(os.path.join(driver.root(), 'alarms.log'))] == \
            ['ALARM a pass of the driver failed: ValueError: broken']


# ---- the launcher ------------------------------------------------------------------------------------------------------------
class Keep:
    def __init__(self, tmp_path):
        self.d, self.root = str(tmp_path), str(tmp_path / 'root')
        self.environ = dict(os.environ, TMPDIR=self.path('tmp', folder=True))
        self.path('code', folder=True)
        with open(self.path('python'), 'w') as f:
            f.write(FAKE.format(d=self.d))
        with open(self.path('send'), 'w') as f:
            f.write(f'#!/bin/bash\necho "$#|$1" >> {self.d}/sent\n')
        for p in ('python', 'send'):
            os.chmod(self.path(p), 0o755)
        self.status(0)
        self.env()

    def local(self, name=''):
        """The launcher's own lock on the node, or the time of an hourly alarm"""
        found, = [f for f in glob.glob(os.path.join(self.d, 'tmp', 'exopipe3-drive-keep.*' + name)) if name or f[-1].isdigit()]
        return found

    def path(self, name, folder=False):
        p = os.path.join(self.d, name)
        if folder:
            os.makedirs(p, exist_ok=True)
        return p

    def env(self, **change):
        env = dict(EXOPIPE3_CODE=self.path('code'), EXOPIPE3_PYTHON=self.path('python'), EXOPIPE3_SITE='/the/site.py',
                   DRIVE_ARGS='--nodes deep', DRIVE_ROOT=self.root, DRIVE_LOG=self.path('log'), ALERT_CMD=self.path('send'))
        env.update(change)
        with open(self.path('env'), 'w') as f:
            f.write('# a comment\n\n' + ''.join(f'{k}={v}\n' for k, v in env.items()))

    def status(self, n):
        with open(self.path('status'), 'w') as f:
            f.write(str(n))

    def call(self):
        r = subprocess.run([KEEP, self.path('env')], env=self.environ, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True, timeout=30)
        return r.returncode, r.stdout

    def alarms(self):
        return [l.split(' ', 1)[1] for l in lines(os.path.join(self.root, 'alarms.log'))]

    def started(self):
        return len(lines(self.path('started')))


@pytest.fixture
def keep(tmp_path):
    k = Keep(tmp_path)
    yield k
    if os.path.exists(k.path('run')):
        os.remove(k.path('run'))


def aged(path, minutes):
    os.utime(path, (time.time() - 60 * minutes,) * 2)


def test_it_starts_the_driver_and_never_a_second_one(keep):
    open(keep.path('run'), 'w').close()
    p = subprocess.Popen([KEEP, keep.path('env')], env=keep.environ)
    for _ in range(100):
        if keep.started():
            break
        time.sleep(0.1)
    assert lines(keep.path('started')) == [f'{keep.path("code")}|/the/site.py|-m exopipe.phase3 drive loop --nodes deep']
    for _ in range(3):
        assert keep.call() == (0, '')
    os.kill(p.pid, signal.SIGKILL)                                               # the launcher dies, the driver goes on
    p.wait()
    assert keep.call() == (0, '') and keep.started() == 1 and not keep.alarms()
    os.remove(keep.path('run'))
    time.sleep(0.5)
    assert keep.call() == (0, '') and keep.started() == 2 and not keep.alarms()                  # SIGTERM, a reboot: again


def test_a_crash_is_an_alarm_and_it_starts_again(keep):
    keep.status(1)
    assert keep.call() == (0, '') and keep.call() == (0, '') and keep.started() == 2
    assert len(keep.alarms()) == 2 and keep.alarms()[0].startswith(
        'ALARM the driver ended with status 1 and is started again within 5 min: last line of the log (')
    assert lines(keep.path('sent')) == [f'1|{l}' for l in keep.alarms()]


def test_after_a_refusal_a_person_must_act(keep):
    keep.status(2)
    for _ in range(3):
        assert keep.call() == (0, '')
    stop = os.path.join(keep.root, 'STOP')
    assert keep.started() == 1 and len(keep.alarms()) == 1 and f'stays stopped until {stop} is removed' in keep.alarms()[0]
    os.remove(stop)
    keep.status(0)
    assert keep.call() == (0, '') and keep.started() == 2


def test_a_refusal_that_can_pass_is_tried_again(keep):
    keep.status(driver.EXIT_LATER)
    for _ in range(3):
        assert keep.call() == (0, '')
    assert keep.started() == 3 and not os.path.exists(os.path.join(keep.root, 'STOP'))
    assert len(keep.alarms()) == 1 and 'cannot start now and is tried again every 5 min: last line of the log' in keep.alarms()[0]
    aged(keep.local('.later'), 61)
    keep.call()
    assert len(keep.alarms()) == 2


def test_another_driver_s_lock_is_no_alarm(keep):
    keep.status(75)
    os.makedirs(keep.root)
    with open(os.path.join(keep.root, 'LOCK'), 'w') as f:
        f.write('host other pid 1')
    assert keep.call() == (0, '') and keep.call() == (0, '') and keep.started() == 2 and not keep.alarms()
    assert lines(keep.path('log'))[-1] == f'another driver holds {keep.root}/LOCK: host other pid 1'
    open(os.path.join(keep.root, 'last_pass.json'), 'w').close()
    aged(os.path.join(keep.root, 'LOCK'), 300)
    keep.call()
    assert not keep.alarms()
    aged(os.path.join(keep.root, 'last_pass.json'), 300)                         # it was started by hand and hangs
    keep.call(), keep.call()
    assert len(keep.alarms()) == 1 and 'has ended no pass for 30 min: host other pid 1' in keep.alarms()[0]


def test_when_lustre_hangs_the_alarm_leaves_first_and_the_call_ends(keep):
    """A named pipe that nobody reads stands for a file on a Lustre that does not answer: whoever opens it waits"""
    keep.env(DRIVE_LUSTRE_S='1')
    os.makedirs(keep.root)
    for name in ('keep.lock', 'alarms.log'):
        os.mkfifo(os.path.join(keep.root, name))
    assert keep.call()[0] == 1 and keep.call()[0] == 1 and not keep.started()
    assert len(lines(keep.path('sent'))) == 1 and f'{keep.root} cannot be written within 1 s' in lines(keep.path('sent'))[0]


def test_calls_do_not_pile_up_behind_one_that_hangs(keep):
    assert keep.call() == (0, '') and keep.started() == 1
    with open(keep.local()) as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        assert keep.call() == (0, '') and not keep.alarms()
        aged(keep.local(), 31)
        keep.call(), keep.call()
    assert keep.started() == 1 and len(keep.alarms()) == 1 and 'has hung for 30 min' in keep.alarms()[0]
    assert keep.call() == (0, '') and keep.started() == 2


def test_the_last_line_of_the_settings_may_lack_its_newline(keep):
    with open(keep.path('env')) as f:
        text = f.read()
    with open(keep.path('env'), 'w') as f:
        f.write(text.rstrip('\n'))
    keep.status(1)
    assert text.splitlines()[-1].startswith('ALERT_CMD=') and keep.call() == (0, '') and len(lines(keep.path('sent'))) == 1


def test_a_driver_that_hangs_is_an_alarm_once_an_hour(keep):
    open(keep.path('run'), 'w').close()
    p = subprocess.Popen([KEEP, keep.path('env')], env=keep.environ)
    lock, last = (os.path.join(keep.root, n) for n in ('keep.lock', 'last_pass.json'))
    while not keep.started():
        time.sleep(0.1)
    aged(lock, 31)
    open(last, 'w').close()
    keep.call()
    assert not keep.alarms()                                                     # a pass has ended just now
    aged(last, 31)
    aged(lock, 1)
    keep.call()
    assert not keep.alarms()                                                     # it has only started
    aged(lock, 31)
    keep.call(), keep.call()
    assert len(keep.alarms()) == 1 and 'has ended no pass for 30 min' in keep.alarms()[0]
    aged(keep.local('.pass'), 61)
    keep.call()
    assert len(keep.alarms()) == 2 and keep.started() == 1
    os.remove(keep.path('run'))
    assert p.wait(10) == 0


@pytest.mark.parametrize('key', ['EXOPIPE3_CODE', 'EXOPIPE3_PYTHON', 'EXOPIPE3_SITE', 'DRIVE_ROOT', 'DRIVE_LOG'])
def test_a_missing_value_is_named(keep, key):
    keep.env(**{key: ''})
    rc, out = keep.call()
    assert rc == 1 and out.strip().endswith(f'does not set {key}') and not keep.started()


def test_a_missing_code_folder_is_an_alarm(keep):
    keep.env(EXOPIPE3_CODE='/no/such/folder')
    assert keep.call()[0] == 1 and 'ALARM the driver was not started: no folder /no/such/folder' in keep.alarms()[0]


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
