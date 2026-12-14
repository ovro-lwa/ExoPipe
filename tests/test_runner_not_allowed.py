#!/usr/bin/env python3
"""STANDING TEST - chain steps not yet allowed to write production (core/runner.py NOT_ALLOWED; runner.NOT_ALLOWED_CHAINS),
data-free.

Before the cutover a per-hour step writes production only once its key is in paths.PRODUCTION_WRITES_ALLOWED (Gregg
2026-12-14, R-GREGG-20261214-PERHOUR-SIZE-RULE-EXTENSION-AND-PUBLISH-ALLOWANCE-APPROVED: each step "once its check passes"),
so the tiers of the per-hour chain go live one at a time. A step refused at its --out guard for that reason alone must not
stop the hour's other tiers, and the hour must never look done.

  1. the step side: cli.main refuses a writer step whose --out lies under a production root that the allowance does not
     open, and hands runner.not_allowed_outcome to the runner's descriptor (key, --out, root; no unit); without the
     descriptor nothing is written; runner.not_allowed_of accepts that outcome only (an exit 2 with units, without the
     root, or with another exit is not it)
  2. a synthetic chain (fake step processes, base fixtures of test_runner_cell_refusal): a not-allowed step is recorded
     with its key and the chain goes on through a cell refusal to its end; the item ends 'not-allowed' (rc 2, never done),
     "PARTIAL: 1 of 3 steps not allowed to write production yet (...)", with the refused cell; the closing step runs; the
     hour's email and `run status` say so; a retry resumes at the not-allowed step and runs every later step again
  3. what still stops the item: the same outcome in a chain that is not in NOT_ALLOWED_CHAINS, and an exit 2 whose
     outcome is not the --out refusal
  4. the Slurm driver's rules: item_outcome, resume_steps, the step statuses after which the chain goes on and the
     hour ends, and the release of raw data (retention_subbands refuses a not-allowed hour)
  5. the per-hour chain 'epoch' is a NOT_ALLOWED chain; not-allowed is terminal and not a good end for --after
  6. (PR #230 review) a key entered in the allowance that does not open --out is a misconfiguration: refused, nothing
     handed back, the item stops; a step's own production trees (curves) are refused at the guard with the same outcome;
     a refusal after a not-allowed step stops the item and the summary, email and `run status` name both; a NOT_ALLOWED
     chain without cell refusals resumes at the not-allowed step; the email lists only steps before the stop; every
     writer step of the per-hour chain is allowed or refused at its guard

Run standalone:  python tests/test_runner_not_allowed.py [test_name ...]
"""
import json
import os
import socket
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_runner_cell_refusal as base  # noqa: E402  (fixtures: Scratch, runner_cfg, _fake_repo, _write, _outcome)

REPO = base.REPO
PY = base.PY
HOUR = '04h_2025-10-14'


def test_guard_hands_not_allowed_outcome():
    from exopipe.phase3.core import runner
    with base.Scratch('na_fd') as d:
        root = os.path.join(d, 'prod')
        os.makedirs(root)
        env = dict(os.environ, PYTHONPATH=REPO + os.pathsep + os.environ.get('PYTHONPATH', ''))
        code = ('import sys; from exopipe.phase3.config import CFG; CFG.paths.PRODUCTION_ROOTS = (%r,); '
                'from exopipe.phase3 import cli; sys.exit(cli.main(["notify", "--epochs", %r, "--out", %r, "--cores", '
                '"none"]))' % (root, HOUR, os.path.join(root, 'notify_out')))
        with tempfile.TemporaryFile() as f:
            e = dict(env, **{runner.OUTCOME_FD_ENV: str(f.fileno())})
            p = subprocess.run([PY, '-c', code], env=e, cwd=REPO, pass_fds=(f.fileno(),), capture_output=True, text=True,
                               timeout=300)
            o = runner.read_outcome(f)
        assert p.returncode == 2 and 'is under the production root' in p.stderr, (p.returncode, p.stderr[-2000:])
        assert o is not None and o['rc'] == 2 and o['units'] == [], o
        assert o['not_allowed'] == {'key': 'notify', 'out': os.path.join(root, 'notify_out'), 'root': root}, o
        assert runner.not_allowed_of(o, 2) == o['not_allowed']
        assert runner.cell_refusals(o, 2) is None                 # never taken for a cell refusal (run_reason is set)
        # no descriptor: nothing handed back, same refusal
        with tempfile.TemporaryFile() as f:
            p = subprocess.run([PY, '-c', code], env=env, cwd=REPO, pass_fds=(f.fileno(),), capture_output=True,
                               text=True, timeout=300)
            assert p.returncode == 2 and runner.read_outcome(f) is None, p.stderr[-2000:]
        # what is not the --out refusal
        assert runner.not_allowed_of(o, 0) is None and runner.not_allowed_of(dict(o, rc=3), 2) is None
        assert runner.not_allowed_of(dict(o, units=[{'unit': 'x', 'status': 'refused'}]), 2) is None
        assert runner.not_allowed_of(dict(o, not_allowed={'key': 'k', 'out': '/x'}), 2) is None
        assert runner.not_allowed_of(dict(o, not_allowed=None), 2) is None and runner.not_allowed_of(None, 2) is None
        # a key ENTERED in the allowance whose roots do not cover --out: a misconfiguration - refused, nothing handed back
        other = os.path.join(d, 'other')
        entered = code.replace('CFG.paths.PRODUCTION_ROOTS = (%r,); ' % root,
                               'CFG.paths.PRODUCTION_ROOTS = (%r,); CFG.paths.PRODUCTION_WRITES_ALLOWED = {"notify": (%r,)}; '
                               % (root, other))
        assert entered != code
        with tempfile.TemporaryFile() as f:
            p = subprocess.run([PY, '-c', entered], env=dict(env, **{runner.OUTCOME_FD_ENV: str(f.fileno())}), cwd=REPO,
                               pass_fds=(f.fileno(),), capture_output=True, text=True, timeout=300)
            assert p.returncode == 2 and runner.read_outcome(f) is None, (p.returncode, p.stderr[-2000:])
            assert "the allowance key 'notify' is entered but does not open" in p.stderr, p.stderr[-2000:]
        # a step's OWN production trees (curves: spec B2, not in paths.PRODUCTION_ROOTS) are refused at the guard too, with
        # the same outcome - not later, by the step's own gate, which would stop the chain item (PR #230 review)
        lc = os.path.join(d, 'lightcurves')
        os.makedirs(lc)
        code_c = ('import sys; from exopipe.phase3.config import CFG; CFG.curves.PRODUCT_ROOT = %r; '
                  'from exopipe.phase3 import cli; sys.exit(cli.main(["curves", "--tier", "snapshot", "--epochs", %r, '
                  '"--out", %r, "--cores", "none"]))' % (lc, HOUR, lc))
        with tempfile.TemporaryFile() as f:
            p = subprocess.run([PY, '-c', code_c], env=dict(env, **{runner.OUTCOME_FD_ENV: str(f.fileno())}), cwd=REPO,
                               pass_fds=(f.fileno(),), capture_output=True, text=True, timeout=300)
            o = runner.read_outcome(f)
        assert p.returncode == 2 and f'is under the production root {lc}' in p.stderr, (p.returncode, p.stderr[-2000:])
        assert o is not None and o['not_allowed'] == {'key': 'curves', 'out': lc, 'root': lc}, o


def test_chain_goes_on_past_not_allowed_steps():
    from exopipe.phase3.core import runner
    from exopipe.phase3.lib.notify import block
    with base.Scratch('na_chain') as d:
        repo, sha = base._fake_repo(d)
        jobs = os.path.join(d, 'jobs')
        na = base._write(d, 'na', runner.not_allowed_outcome('search', 'search:deep:epoch', '/prod/p3/search', '/prod/p3',
                                                             '--out /prod/p3/search is under the production root /prod/p3'))
        red = base._write(d, 'red', base._outcome(d, [
            ('04h_Full_I', '04h_Full', 'done', ''),
            ('04h_Red_I', '04h_Red', 'refused', '04h_Red: the master violates the membership rulings (gate E3): x')],
            name='frames'))
        # an exit 2 whose outcome names units: not the --out refusal
        withunits = base._write(d, 'withunits', dict(json.load(open(na)), units=[{'unit': 'u', 'status': 'refused',
                                                                                   'reason': 'x', 'cell': None,
                                                                                   'subband': None, 'upstream': False}]))
        stopper = base._write(d, 'stopper', base._outcome(d, [], run_reason='refused: G-X: a gate', name='frames'))
        chains = {
            'na': [f'search {na} 2 --tier deep --epochs {{item}}', f'frames {red} 2 --tier sublst --epochs {{item}}',
                   'pages - 0 --epochs {item}'],
            'nd': [f'search {na} 2 --tier deep --epochs {{item}}', f'frames {stopper} 2 --tier sublst --epochs {{item}}',
                   'pages - 0 --epochs {item}'],                                     # not-allowed, then a refusal
            'ne': [f'search {na} 2 --tier deep --epochs {{item}}', 'pages - 0 --epochs {item}'],  # no cell refusals
            'nb': [f'search {na} 2 --tier deep --epochs {{item}}', 'pages - 0 --epochs {item}'],    # not a NOT_ALLOWED chain
            'nc': [f'search {withunits} 2 --tier deep --epochs {{item}}', 'pages - 0 --epochs {item}'],
        }
        fin = {'na': ['notify - 0 --chain-record {record}']}
        with base.runner_cfg(JOBS_ROOT=jobs, CODE_REPO=repo, CODE_WORKTREES_ROOT=os.path.join(d, '_code'), POLL_S=1,
                             CHAINS=chains, CHAIN_FINALLY=fin, CELL_REFUSAL_CHAINS=('na', 'nb', 'nc', 'nd'),
                             NOT_ALLOWED_CHAINS=('na', 'nc', 'nd', 'ne')):
            host = socket.gethostname()

            def run(chain):
                job = runner.submit(None, [], [HOUR], [(host, 1)], start=False, chain=chain, code=sha)
                runner.worker(job)
                return job, runner.item_state(job, HOUR)

            job, st = run('na')
            assert runner.load_job(job)['not_allowed_goes_on'] is True
            assert [s['status'] for s in st['steps']] == ['not-allowed', 'cells-refused', 'done'], st
            assert st['status'] == 'not-allowed' and st['chain_status'] == 'not-allowed' and st['rc'] == 2, st
            assert st['steps'][0]['not_allowed'] == {'key': 'search:deep:epoch', 'out': '/prod/p3/search',
                                                     'root': '/prod/p3'}, st['steps'][0]
            assert st['summary'] == ('PARTIAL: 1 of 3 steps not allowed to write production yet (search --tier deep '
                                     '[search:deep:epoch]); 1 refused cell (04h_Red: frames --tier sublst [E3])'), st['summary']
            assert [f['status'] for f in st['finally']] == ['done'], st['finally']
            log = open(st['log']).read()
            assert 'FAKE-STEP pages fd' in log and 'FAKE-STEP notify nofd' in log, log
            assert 'not allowed to write production: --out /prod/p3/search' in log and 'the chain goes on' in log, log
            assert runner.job_state(job) == ('finished', {'not-allowed': 1})
            # the hour's email
            t, ok = block.chain_summary(os.path.join(runner.job_dir(job), 'items', f'{HOUR}.json'))
            assert ok is False and 'PARTIAL, 1 of 3 steps not yet allowed to write production' in t, t
            assert '<code>search --tier deep</code> (allowance key <code>search:deep:epoch</code>)' in t, t
            assert 'Cells refused:' in t and '04h_Red' in t, t
            # `run status`
            r = subprocess.run([PY, '-m', 'exopipe.phase3', 'run', 'status', job, '--cores', 'none', '--set',
                                f'runner.JOBS_ROOT={jobs}'], cwd=REPO, capture_output=True, text=True, timeout=120,
                               env=dict(os.environ, PYTHONPATH=REPO))
            assert r.returncode == 0 and 'PARTIAL: 1 of 3 steps not allowed' in r.stdout, (r.stdout, r.stderr)
            assert 'not-allowed ' in r.stdout and 'steps 3/3' in r.stdout, r.stdout
            # a retry resumes at the not-allowed step and runs every later step again
            assert runner.retry(job, ('not-allowed',), start=False) == 1
            runner.worker(job)
            st2 = runner.item_state(job, HOUR)
            log = open(st2['log']).read()
            assert log.count('FAKE-STEP search') == 2 and log.count('FAKE-STEP pages') == 2, log
            assert st2['status'] == 'not-allowed' and len(st2['steps']) == 3, st2

            # --- what still stops the item
            for chain in ('nb', 'nc'):
                job, st = run(chain)
                assert st['status'] == 'refused' and [s['status'] for s in st['steps']] == ['refused'], (chain, st)
                assert 'FAKE-STEP pages' not in open(st['log']).read(), chain
            assert runner.load_job(job)['not_allowed_goes_on'] is True        # 'nc': the chain is one, the outcome is not

            # --- a refusal after a not-allowed step stops the item; the summary, `run status` and the email name both
            job, st = run('nd')
            assert [s['status'] for s in st['steps']] == ['not-allowed', 'refused'] and st['status'] == 'refused', st
            assert st['summary'] == ('REFUSED at step 2 (frames --tier sublst, exit 2); before it 1 of 3 steps not allowed '
                                     'to write production yet (search --tier deep [search:deep:epoch])'), st['summary']
            assert 'FAKE-STEP pages' not in open(st['log']).read()
            t, ok = block.chain_summary(os.path.join(runner.job_dir(job), 'items', f'{HOUR}.json'))
            assert ok is False and 'REFUSED at step 2' in t and 'Steps not yet allowed to write production before it:' in t \
                and '<code>search --tier deep</code> (allowance key <code>search:deep:epoch</code>)' in t, t
            r = subprocess.run([PY, '-m', 'exopipe.phase3', 'run', 'status', job, '--cores', 'none', '--set',
                                f'runner.JOBS_ROOT={jobs}'], cwd=REPO, capture_output=True, text=True, timeout=120,
                               env=dict(os.environ, PYTHONPATH=REPO))
            assert r.returncode == 0 and 'before it 1 of 3 steps not allowed' in r.stdout, (r.stdout, r.stderr)

            # --- a NOT_ALLOWED chain that is not a cell-refusal chain: the item ends not-allowed and a retry resumes at the
            # not-allowed step (the runner's resume rule for not_allowed_goes_on alone)
            job, st = run('ne')
            assert [s['status'] for s in st['steps']] == ['not-allowed', 'done'] and st['status'] == 'not-allowed', st
            assert runner.retry(job, ('not-allowed',), start=False) == 1
            runner.worker(job)
            st2 = runner.item_state(job, HOUR)
            log = open(st2['log']).read()
            assert log.count('FAKE-STEP search') == 2 and log.count('FAKE-STEP pages') == 2, log
            assert st2['status'] == 'not-allowed' and [s['status'] for s in st2['steps']] == ['not-allowed', 'done'], st2


def test_email_lists_only_steps_before_the_stop():
    """A retry that stops sooner than the attempt before it leaves that attempt's later entries in the item record: the
    email lists only the not-allowed steps before the step that stopped the item (PR #230 review, finding 3)."""
    from exopipe.phase3.lib.notify import block
    with base.Scratch('na_email') as d:
        na = {'key': 'search:sublst:epoch', 'out': '/p/x', 'root': '/p'}
        rec = {'status': 'refused', 'chain_status': 'refused', 'log': os.path.join(d, 'x.log'), 'steps': [
            {'step': 0, 'argv': [PY, '-m', 'exopipe.phase3'] + ['frames', '--tier', 'sublst'], 'status': 'not-allowed', 'rc': 2, 'not_allowed': na},
            {'step': 1, 'argv': [PY, '-m', 'exopipe.phase3'] + ['flow', '--tier', 'sublst'], 'status': 'refused', 'rc': 2},
            {'step': 2, 'argv': [PY, '-m', 'exopipe.phase3'] + ['search', '--tier', 'sublst'], 'status': 'not-allowed', 'rc': 2, 'not_allowed': na}]}
        p = os.path.join(d, 'item.json')
        with open(p, 'w') as f:
            json.dump(rec, f)
        t, ok = block.chain_summary(p)
        assert ok is False and 'at step 2 (<code>flow --tier</code>' in t, t
        assert '<code>frames --tier sublst</code>' in t and '<code>search --tier sublst</code>' not in t, t


def test_every_epoch_step_is_allowed_or_refused_at_its_guard():
    """No writer step of the per-hour chain passes the CLI's --out guard into a production tree it may not write: each is
    allowed, or refused at the guard (and so recorded not-allowed while its key is not entered). The PR #230 review found
    curves, whose own production trees are not in paths.PRODUCTION_ROOTS, refusing later in its own gate - a refusal that
    stops every hour."""
    import argparse
    import importlib
    import shlex
    from exopipe.phase3 import cli
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import runner
    CFG.reset()
    slipped = []
    for line in CFG.runner.CHAINS['epoch']:
        argv = runner._subst(shlex.split(line), HOUR)
        name = argv[0]
        mod = importlib.import_module(f'exopipe.phase3.steps.{name}')
        if not getattr(mod, 'WRITES', True):
            continue
        sp = argparse.ArgumentParser(prog=name)
        mod.add_arguments(sp)
        cli._common(sp, mod)
        args = sp.parse_args(argv[1:])
        key = cli._perhour_key(name, sp, args) or cli._allow_key(name, args)
        out = args.out or mod.default_out(args)
        if CFG.writes_allowed(key, out):
            continue
        if cli._guard_out(out, key, mod) is None:
            slipped.append((runner.step_label(argv), key, out))
    assert slipped == [], slipped


def test_driver_rules():
    from exopipe.phase3.core import driver, runner
    assert driver.NOT_ALLOWED == runner.NOT_ALLOWED
    assert driver.NOT_ALLOWED in driver.DONE_STEP and driver.NOT_ALLOWED in driver.CHAIN_END
    assert set(driver.CHAIN_END) == set(runner.TERMINAL)
    j = {'chain_steps': [['a'], ['b'], ['c']], 'cell_refusals': False, 'not_allowed_goes_on': True}
    rec = {'steps': [{'status': 'done'}, {'status': 'not-allowed'}, {'status': 'cells-refused'}]}
    assert driver.item_outcome(j, rec) == 'not-allowed'
    assert driver.resume_steps(j, rec) == [1, 2]
    assert driver.resume_steps(dict(j, not_allowed_goes_on=False), rec) == [1, 2]      # not done: runs again either way
    rec2 = {'steps': [{'status': 'not-allowed'}, {'status': 'done'}, {'status': 'done'}]}
    assert driver.resume_steps(j, rec2) == [0, 1, 2]
    assert driver.resume_steps(dict(j, not_allowed_goes_on=False), rec2) == [0]       # the old rule: done steps skipped
    keep, why = driver.retention_subbands(j, {'outcome': 'not-allowed'}, {'status': 'not-allowed'})
    assert keep is None and 'ended not-allowed' in why, why


def test_epoch_chain_is_a_not_allowed_chain():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import runner
    assert 'epoch' in CFG.runner.NOT_ALLOWED_CHAINS and set(CFG.runner.NOT_ALLOWED_CHAINS) <= set(CFG.runner.CHAINS)
    assert runner.NOT_ALLOWED in runner.TERMINAL and runner.NOT_ALLOWED not in runner.AFTER_OK


def main(argv):
    names = argv or [n for n in ('test_guard_hands_not_allowed_outcome', 'test_chain_goes_on_past_not_allowed_steps',
                                 'test_email_lists_only_steps_before_the_stop',
                                 'test_every_epoch_step_is_allowed_or_refused_at_its_guard',
                                 'test_driver_rules', 'test_epoch_chain_is_a_not_allowed_chain')]
    for n in names:
        globals()[n]()
        print(f'PASS {n}', flush=True)
    print(f'ALL {len(names)} PASSED')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
