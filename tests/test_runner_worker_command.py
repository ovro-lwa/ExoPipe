"""runner.worker_command / start_lane (2026-12-17, the 10-minute re-search on lwacalim09): the launch command returns at
once (only the worker goes to the background), so the supervisor's ssh does not wait for the worker, time out and kill
the supervisor; a lane that cannot start is logged and recorded, and a job none of whose lanes started ends."""
import json
import os
import signal
import stat
import subprocess
import time

import pytest

from exopipe.phase3.core import runner


@pytest.fixture
def job(tmp_path, monkeypatch):
    """A job record with a stand-in python (writes its pid, then sleeps) and a job directory under tmp_path."""
    monkeypatch.setattr(runner, 'job_dir', lambda job: str(tmp_path / 'jobs' / job))
    (tmp_path / 'jobs' / 'J' / 'logs').mkdir(parents=True)
    fake, pidfile = tmp_path / 'fake_python', tmp_path / 'worker.pid'
    fake.write_text(f'#!/bin/bash\necho $$ > {pidfile}\nexec sleep 30\n')
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    (tmp_path / 'pkg').mkdir()
    j = {'pkg_root': str(tmp_path / 'pkg'), 'python': str(fake), 'jobs_root': str(tmp_path / 'jobs'),
         'nodes': [['lwacalim09', 1]]}
    return j, pidfile, tmp_path


def _stop(pidfile):
    """Stop the stand-in worker by its exact pid (its command is the sleep it exec'd)."""
    for _ in range(50):
        if pidfile.exists() and pidfile.read_text().strip():
            break
        time.sleep(0.1)
    pid = int(pidfile.read_text())
    with open(f'/proc/{pid}/cmdline', 'rb') as f:
        assert f.read().split(b'\0')[:2] == [b'sleep', b'30']
    os.kill(pid, signal.SIGTERM)


def test_worker_command_form(job):
    j, _, _ = job
    inner = runner.worker_command(j, 'J', 'lwacalim09', 1)
    assert inner.startswith(f"cd {j['pkg_root']} || exit 1; ") and ' && ' not in inner
    assert f"PYTHONPATH={j['pkg_root']} " in inner and ' run worker J --lane 1 ' in inner
    assert inner.endswith('< /dev/null &')


def test_start_lane_returns_at_once_with_output_on_pipes(job):
    """As over ssh: the launching shell's output is a pipe; the call returns while the worker runs."""
    j, pidfile, tmp = job
    t = time.time()
    try:
        line = runner.start_lane(j, 'J', 'lwacalim09', 0, local=True)
        assert line == 'started worker lwacalim09 lane 0' and time.time() - t < 10, (line, time.time() - t)
    finally:
        _stop(pidfile)
    assert os.path.exists(tmp / 'jobs' / 'J' / 'logs' / '_worker_lwacalim09_0.log')
    assert not os.path.exists(tmp / 'jobs' / 'J' / runner.WORKERS_DIR)


def test_the_old_form_waited_for_the_worker(job):
    """The command before 2026-12-17 (`cd X && ... &`): the backgrounded list held the output pipes open."""
    j, pidfile, _ = job
    old = runner.worker_command(j, 'J', 'lwacalim09', 0).replace(' || exit 1; ', ' && ', 1)
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            subprocess.run(['bash', '-c', old], capture_output=True, timeout=3)
    finally:
        _stop(pidfile)


def test_a_lane_that_cannot_start_is_logged_and_recorded(job):
    j, pidfile, tmp = job
    j['pkg_root'] = str(tmp / 'not_on_this_node')
    line = runner.start_lane(j, 'J', 'lwacalim09', 0, local=True)
    assert line.startswith('FAILED to start worker lwacalim09 lane 0: exit 1 (') and 'No such file or directory' in line
    assert not pidfile.exists()
    (rec,) = runner.worker_records('J')
    assert (rec['status'], rec['code'], rec['host'], rec['lane']) == ('error', 'LANE-START', 'lwacalim09', 0)
    assert 'No such file or directory' in rec['reason']


def test_no_answer_logs_but_records_nothing(job, monkeypatch):
    """A launch that does not answer in 60 s may still have started its worker: logged, no worker record."""
    j, _, tmp = job

    def slow(*a, **k):
        raise subprocess.TimeoutExpired(a[0], 60)
    monkeypatch.setattr(runner.subprocess, 'run', slow)
    assert runner.start_lane(j, 'J', 'lwacalim09', 0, local=False) == \
        'FAILED to start worker lwacalim09 lane 0: no answer in 60 s'
    assert runner.worker_records('J') == []


def test_a_job_none_of_whose_lanes_started_ends(job, monkeypatch):
    """The LANE-START record feeds end_unrunnable: the job's items end instead of waiting for a worker."""
    j, _, tmp = job
    j['pkg_root'] = str(tmp / 'not_on_this_node')
    runner.start_lane(j, 'J', 'lwacalim09', 0, local=True)
    ended = {}
    monkeypatch.setattr(runner, 'load_job', lambda job: dict(j))
    monkeypatch.setattr(runner, 'items', lambda job: ['a'])
    monkeypatch.setattr(runner, 'item_state', lambda job, it: ended.get(it, {'status': 'pending'}))
    real = runner._wjson

    def wjson(path, obj):
        if os.sep + 'items' + os.sep in path:
            ended['a'] = obj
        return real(path, obj)
    monkeypatch.setattr(runner, '_wjson', wjson)
    try:
        n = runner.end_unrunnable('J')
    except Exception as e:                     # closing steps of a chain job are out of this test's scope
        pytest.fail(f'end_unrunnable raised {e!r}')
    assert n == 1 and ended['a']['status'] in ('failed', 'refused'), ended
    assert 'did not start' in json.dumps(ended['a'])
