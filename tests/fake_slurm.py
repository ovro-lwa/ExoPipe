#!/usr/bin/env python3
"""A fake Slurm for tests/test_drive.py: sbatch, squeue, sacct, scancel and sinfo over one JSON state file (env
FAKE_SLURM_STATE), in the output formats core/slurm.py reads, and srun (it runs its command in place); and, for the test
itself, run_ready() / start() / wait(), which run the jobs.

    python tests/fake_slurm.py sbatch --parsable --job-name=N ... --dependency=afterok:1001,singleton --wrap CMD
    python tests/fake_slurm.py squeue -h -u USER -o '%i|%T|%r|%j'
    python tests/fake_slurm.py sacct -n -P -j 1001,1002 -o JobIDRaw,State,ExitCode,Elapsed,MaxRSS,NodeList
    python tests/fake_slurm.py scancel 1001 1002
    python tests/fake_slurm.py sinfo -h -N -n nodeA,nodeB -o '%N|%T'
    python tests/fake_slurm.py sinfo -h -N -o %N                  (all nodes: state['all_nodes'], default those of state['nodes'])
    python tests/fake_slurm.py sinfo -h -o %R                     (the partitions: state['partitions'], default PARTITIONS)
    python tests/fake_slurm.py srun --ntasks=1 ... CMD ARGS     (exec CMD ARGS)

Jobs run only when the test calls run_ready() (every eligible job, one at a time, in id order) or start() (one job, in the
background, so the test can scancel it mid-way). Eligible: PENDING, every afterok parent COMPLETED, and (singleton) no RUNNING
job of the same name. A pending job whose afterok parent ended other than COMPLETED shows the reason DependencyNeverSatisfied
and stays pending (Slurm without kill_invalid_depend, design 5.3) - unless state['kill_invalid_dep'] is set and the job was
submitted with --kill-on-invalid-dep=yes: then squeue and run_ready first cancel it, as Slurm does (state CANCELLED, listed
in state['killed_invalid']), and its own dependents after it. scancel ends a running job with SIGTERM to its process group
(as Slurm signals every process of a job step) and marks it CANCELLED. Node states: state['nodes'] {node: sinfo state}
(default 'idle'); a pending job whose --nodelist node is not usable shows 'ReqNodeNotAvail, UnavailableNodes:<node>' and
never starts. state['sacct_hide']: job ids sacct does not list yet (slurmdbd lag). sacct's NodeList of a job that never
started is 'None assigned', as Slurm's.
"""
import fcntl
import json
import os
import signal
import subprocess
import sys
import time

ENDED = ('COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL')
PARTITIONS = ('nightp', 'backp', 'debug')      # sinfo -o %R when the state names none (tests/test_drive.py's partitions)


class State:
    """The state file under an exclusive flock for the block; written back when the block ends without an exception."""

    def __init__(self, path=None):
        self.path = path or os.environ['FAKE_SLURM_STATE']

    def __enter__(self):
        self.lf = open(self.path + '.lock', 'a')
        fcntl.flock(self.lf, fcntl.LOCK_EX)
        try:
            with open(self.path) as f:
                self.s = json.load(f)
        except FileNotFoundError:
            self.s = {'next': 1001, 'jobs': {}, 'refuse_sbatch': False, 'cancelled': []}
        return self.s

    def __exit__(self, exc, *rest):
        if exc is None:
            tmp = f'{self.path}.tmp'
            with open(tmp, 'w') as f:
                json.dump(self.s, f, indent=1)
            os.replace(tmp, self.path)
        fcntl.flock(self.lf, fcntl.LOCK_UN)
        self.lf.close()


def node_ok(s, node):
    return (s.get('nodes') or {}).get(node, 'idle') in ('idle', 'mixed', 'allocated')


def reason(s, j):
    if j['state'] == 'RUNNING':
        return 'None'
    node = j['opts'].get('nodelist')
    if node and not node_ok(s, node):
        return f'ReqNodeNotAvail, UnavailableNodes:{node}'
    for p in j['afterok']:
        pj = s['jobs'].get(p)
        if pj and pj['state'] in ENDED and not (pj['state'] == 'COMPLETED' and pj['rc'] == 0):
            return 'DependencyNeverSatisfied'
    for p in j['afterok']:
        if s['jobs'].get(p, {}).get('state') != 'COMPLETED':
            return 'Dependency'
    if j['singleton'] and any(o['state'] == 'RUNNING' and o['name'] == j['name'] and o['id'] != j['id']
                              for o in s['jobs'].values()):
        return 'Dependency'
    return 'Priority'


def kill_invalid(s):
    """Slurm's --kill-on-invalid-dep=yes (when state['kill_invalid_dep']): every pending job with the flag whose dependency
    can never be satisfied is cancelled, repeated until none is left (a cancelled job's own dependents follow)."""
    if not s.get('kill_invalid_dep'):
        return
    while True:
        dead = [j for j in s['jobs'].values() if j['state'] == 'PENDING'
                and j['opts'].get('kill-on-invalid-dep') == 'yes' and reason(s, j) == 'DependencyNeverSatisfied']
        if not dead:
            return
        for j in dead:
            j['state'] = 'CANCELLED'
            s.setdefault('killed_invalid', []).append(j['id'])


def sbatch(argv):
    opts, flags, cmd = {}, [], None
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == '--wrap':
            cmd = argv[i + 1]
            i += 2
            continue
        if a.startswith('--') and '=' in a:
            k, v = a[2:].split('=', 1)
            opts[k] = v
        else:
            flags.append(a)
        i += 1
    with State() as s:
        if s.get('refuse_sbatch'):
            print('sbatch: error: Batch job submission failed: Invalid partition name specified', file=sys.stderr)
            return 1
        dep = opts.get('dependency', '')
        afterok = [t.split(':', 1)[1] for t in dep.split(',') if t.startswith('afterok:')]
        for p in afterok:
            if p not in s['jobs']:
                print(f'sbatch: error: Batch job submission failed: Job dependency problem ({p})', file=sys.stderr)
                return 1
        jid = str(s['next'])
        s['next'] += 1
        s['jobs'][jid] = {'id': jid, 'name': opts.get('job-name'), 'opts': opts, 'flags': flags, 'cmd': cmd,
                          'afterok': afterok, 'singleton': 'singleton' in dep.split(','), 'state': 'PENDING',
                          'rc': None, 'pid': None, 'submitted': time.time(), 'elapsed': 0}
    print(jid if '--parsable' in flags else f'Submitted batch job {jid}')
    return 0


def squeue(argv):
    with State() as s:
        kill_invalid(s)
        for jid in sorted(s['jobs'], key=int):
            j = s['jobs'][jid]
            if j['state'] in ('PENDING', 'RUNNING'):
                print(f'{jid}|{j["state"]}|{reason(s, j)}|{j["name"]}')
    return 0


def sacct(argv):
    ids = argv[argv.index('-j') + 1].split(',')
    with State() as s:
        for jid in ids:
            j = s['jobs'].get(jid)
            if not j or jid in (s.get('sacct_hide') or []):
                continue
            rc = j['rc'] if j['rc'] is not None else 0
            sig = 15 if j['state'] == 'CANCELLED' else 0
            el = time.strftime('%H:%M:%S', time.gmtime(j['elapsed']))
            node = j['opts'].get('nodelist', 'fakenode') if j.get('started') else 'None assigned'  # never started: no node
            print(f'{jid}|{j["state"] if j["state"] != "CANCELLED" else "CANCELLED by 1008"}|{rc}:{sig}|{el}||{node}')
            if j['state'] in ENDED:
                print(f'{jid}.batch|{j["state"]}|{rc}:{sig}|{el}|2048K|{node}')
    return 0


def scancel(argv):
    with State() as s:
        for jid in argv:
            j = s['jobs'].get(jid)
            if not j or j['state'] in ENDED:
                continue
            if j['state'] == 'RUNNING' and j['pid']:
                try:
                    os.killpg(j['pid'], signal.SIGTERM)
                except ProcessLookupError:
                    pass
            j['state'] = 'CANCELLED'
            s['cancelled'].append(jid)
    return 0


def sinfo(argv):
    if '-N' in argv and '-n' not in argv:
        with State() as s:
            print('\n'.join(s.get('all_nodes') or s.get('nodes') or {}))
        return 0
    if '-n' not in argv:                          # sinfo -h -o %R: the partition names
        with State() as s:
            for p in s.get('partitions', PARTITIONS):
                print(p)
        return 0
    nodes = argv[argv.index('-n') + 1].split(',')
    with State() as s:
        for n in nodes:
            print(f'{n}|{(s.get("nodes") or {}).get(n, "idle")}')
    return 0


def srun(argv):
    i = 0
    while i < len(argv) and argv[i].startswith('-'):
        i += 1
    os.execvp(argv[i], argv[i:])


# ---- used by the test: run the jobs ---------------------------------------------------------------------------------

def _shell(j, env):
    o = j['opts'].get('output')
    if o:
        os.makedirs(os.path.dirname(o), exist_ok=True)
    out = open(o, 'a') if o else subprocess.DEVNULL
    e = dict(env or os.environ)
    e['SLURM_JOB_ID'] = j['id']
    e['SLURM_RESTART_COUNT'] = '0'
    return subprocess.Popen(['bash', '-c', j['cmd']], stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            cwd=j['opts'].get('chdir'), env=e, start_new_session=True)


def start(path, jid, env=None):
    """Start one job in the background (it must be eligible); returns its Popen."""
    with State(path) as s:
        j = s['jobs'][jid]
        assert j['state'] == 'PENDING' and reason(s, j) == 'Priority', (jid, j['state'], reason(s, j))
        p = _shell(j, env)
        j.update(state='RUNNING', pid=p.pid, started=time.time())
    return p


def wait(path, jid, p, timeout=300):
    rc = p.wait(timeout=timeout)
    with State(path) as s:
        j = s['jobs'][jid]
        j['elapsed'] = int(time.time() - j.get('started', time.time()))
        if j['state'] == 'RUNNING':
            j.update(state='COMPLETED' if rc == 0 else 'FAILED', rc=rc)
        elif j['rc'] is None:
            j['rc'] = rc
    return rc


def preempt(path, jid, p, timeout=60):
    """What Slurm does to a running job that a partition of higher priority displaces (PreemptMode=REQUEUE, sbatch --requeue): SIGTERM to
    its processes, then it is pending again under its own number"""
    os.killpg(p.pid, signal.SIGTERM)
    rc = p.wait(timeout=timeout)
    with State(path) as s:
        s['jobs'][jid].update(state='PENDING', pid=None)
    return rc


def run_ready(path, env=None, limit=200):
    """Run every eligible job, one at a time, in id order, until none is eligible; [(id, name, state, rc)]."""
    done = []
    for _ in range(limit):
        with State(path) as s:
            kill_invalid(s)
            ready = [jid for jid in sorted(s['jobs'], key=int)
                     if s['jobs'][jid]['state'] == 'PENDING' and reason(s, s['jobs'][jid]) == 'Priority']
        if not ready:
            return done
        p = start(path, ready[0], env)
        rc = wait(path, ready[0], p)
        with State(path) as s:
            j = s['jobs'][ready[0]]
            done.append((j['id'], j['name'], j['state'], rc))
    raise AssertionError(f'run_ready: more than {limit} jobs')


def jobs(path):
    with State(path) as s:
        return s['jobs']


def main(argv):
    cmd, rest = argv[0], argv[1:]
    return {'sbatch': sbatch, 'squeue': squeue, 'sacct': sacct, 'scancel': scancel, 'sinfo': sinfo, 'srun': srun}[cmd](rest)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
