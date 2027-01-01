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
     hour's email and `run status` say so; a retry runs the not-allowed step and every later step that did not end done
     again (and every step after the cells-refused one)
  3. what still stops the item: the same outcome in a chain that is not in NOT_ALLOWED_CHAINS, and an exit 2 whose
     outcome is not the --out refusal
  4. the Slurm driver's rules: item_outcome, resume_steps, the step statuses after which the chain goes on and the
     hour ends, and the release of raw data (retention_subbands refuses a not-allowed hour)
  5. the per-hour chain 'epoch' is a NOT_ALLOWED chain; not-allowed is terminal and not a good end for --after
  6. (PR #230 review) a key entered in the allowance that does not open --out is a misconfiguration: refused, nothing
     handed back, the item stops; a step's own production trees (curves) are refused at the guard with the same outcome;
     a refusal after a not-allowed step stops the item and the summary, email and `run status` name both; a NOT_ALLOWED
     chain without cell refusals runs its not-allowed step again on a retry; the email lists only steps before the stop;
     every writer step of the per-hour chain is allowed or refused at its guard
  7. (PR #234 review, FINDING-20261214-V2-CHAIN-RETRY-RERUNS-DONE-STEPS) a retry keeps the steps that ended done after a
     not-allowed step (runner.rerun_steps; after a cells-refused step they run again), and `run retry --code COMMIT`
     re-pins the job (runner.repin_code): the earlier pin is kept, each step entry names the commit it ran
  8. (PR #235 review) a done step of RETRY_RERUN_DONE runs again after a step that does; the retry's decision is kept in
     the record ('queued' entries) when an attempt stops part way; every step of the per-hour chain is in exactly one
     retry class, and the entered per-hour keys of each tier are a chain-order prefix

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
            'nf': [f'search {na} 2 --tier deep --epochs {{item}}', 'pages - 0 --epochs {item}'],  # pages: RETRY_RERUN_DONE
            'nb': [f'search {na} 2 --tier deep --epochs {{item}}', 'pages - 0 --epochs {item}'],    # not a NOT_ALLOWED chain
            'nc': [f'search {withunits} 2 --tier deep --epochs {{item}}', 'pages - 0 --epochs {item}'],
        }
        fin = {'na': ['notify - 0 --chain-record {record}']}
        with base.runner_cfg(JOBS_ROOT=jobs, CODE_REPO=repo, CODE_WORKTREES_ROOT=os.path.join(d, '_code'), POLL_S=1,
                             CHAINS=chains, CHAIN_FINALLY=fin, CELL_REFUSAL_CHAINS=('na', 'nb', 'nc', 'nd'),
                             NOT_ALLOWED_CHAINS=('na', 'nc', 'nd', 'ne', 'nf'), RETRY_RERUN_DONE={'nf': ('pages',)}):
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
            # a retry runs the not-allowed step and every step that did not end done again; a step after the cells-refused
            # step runs again even when it ended done (it must see the re-run cells)
            assert runner.retry(job, ('not-allowed',), start=False) == 1
            runner.worker(job)
            st2 = runner.item_state(job, HOUR)
            log = open(st2['log']).read()
            assert log.count('FAKE-STEP search') == 2 and log.count('FAKE-STEP frames') == 2, log
            assert log.count('FAKE-STEP pages') == 2, log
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

            # --- a NOT_ALLOWED chain without cell refusals: the item ends not-allowed; a retry runs the not-allowed step
            # again and keeps the done step after it (runner.rerun_steps): its products stay, it is not run again
            job, st = run('ne')
            assert [s['status'] for s in st['steps']] == ['not-allowed', 'done'] and st['status'] == 'not-allowed', st
            assert runner.retry(job, ('not-allowed',), start=False) == 1
            runner.worker(job)
            st2 = runner.item_state(job, HOUR)
            log = open(st2['log']).read()
            assert log.count('FAKE-STEP search') == 2 and log.count('FAKE-STEP pages') == 1, log
            assert st2['status'] == 'not-allowed' and [s['status'] for s in st2['steps']] == ['not-allowed', 'done'], st2
            assert st2['steps'][1] == st['steps'][1], (st['steps'], st2['steps'])     # the done entry: kept as is
            assert st2['steps'][0]['started'] >= st['steps'][0]['finished'], st2['steps']
            assert st2['summary'].startswith('PARTIAL: 1 of 2 steps not allowed'), st2['summary']

            # --- `run retry --code`: the retry runs from the commit that entered the key (runner.repin_code); the earlier
            # pin is kept in job.json, every step entry names the code it ran (the kept done step: the first commit)
            open(os.path.join(repo, 'entered_key.txt'), 'w').write('the allowance key entered\n')
            base._git(repo, 'add', '-A')
            base._git(repo, 'commit', '-q', '-m', 'enter a key')
            sha2 = base._git(repo, 'rev-parse', 'HEAD')
            assert runner.retry(job, ('done',), start=False, code=sha2) == 0       # nothing re-queued: no re-pin
            assert runner.load_job(job)['code_commit'] == sha and 'code_previous' not in runner.load_job(job)
            assert runner.retry(job, ('not-allowed',), start=False, code=sha2) == 1
            jj = runner.load_job(job)
            assert jj['code_commit'] == sha2 and jj['code_root'].endswith(sha2) and os.path.isdir(jj['code_root']), jj
            assert [p['code_commit'] for p in jj['code_previous']] == [sha], jj['code_previous']
            runner.worker(job)
            st3 = runner.item_state(job, HOUR)
            assert [(e['status'], e.get('code_commit')) for e in st3['steps']] == [('not-allowed', sha2), ('done', sha)], \
                st3['steps']
            assert open(st3['log']).read().count('FAKE-STEP pages') == 1
            assert runner.repin_code(job, sha2)[2] is False                          # the same commit: unchanged
            assert len(runner.load_job(job)['code_previous']) == 1

            # --- a step of RETRY_RERUN_DONE (it rebuilds from the state as it stands: it ends done whatever the hour
            # added) runs again after a step that runs again (PR #235 review, finding 1)
            job, st = run('nf')
            assert runner.load_job(job)['retry_rerun_done'] == ['pages'], runner.load_job(job)
            assert [s['status'] for s in st['steps']] == ['not-allowed', 'done'] and st['status'] == 'not-allowed', st
            assert runner.retry(job, ('not-allowed',), start=False) == 1
            runner.worker(job)
            st2 = runner.item_state(job, HOUR)
            log = open(st2['log']).read()
            assert log.count('FAKE-STEP search') == 2 and log.count('FAKE-STEP pages') == 2, log
            assert [s['status'] for s in st2['steps']] == ['not-allowed', 'done'], st2


def test_a_retry_refuses_what_cannot_run():
    """`run retry` on a job whose submission folder is gone, and `run retry --code` on a commit without a setting that a recorded step
    overrides (2026-12-31: both queued the item, which then failed): refused, the job and its item unchanged."""
    from exopipe.phase3.core import runner
    from exopipe.phase3.config import CFG
    with base.Scratch('na_retry') as d:
        keep = CFG.runner.JOBS_ROOT, runner.ensure_code_worktree
        CFG.runner.JOBS_ROOT, runner.ensure_code_worktree = d, lambda commit, **k: (commit, REPO, False)
        try:
            def job(name, steps, pkg=REPO):
                for sub in ('items', 'logs', 'claims'):
                    os.makedirs(os.path.join(d, name, sub))
                with open(os.path.join(d, name, 'job.json'), 'w') as f:
                    json.dump(dict(id=name, chain_steps=steps, chain_finally=[], step_argv=['chain:x'], forward_argv=[], pkg_root=pkg,
                                   python=PY, code_commit='a' * 40, code_root=REPO), f)
                with open(os.path.join(d, name, 'items.txt'), 'w') as f:
                    f.write(HOUR + '\n')
                with open(os.path.join(d, name, 'items', f'{HOUR}.json'), 'w') as f:
                    json.dump({'item': HOUR, 'status': 'failed', 'attempts': 1}, f)
                return {p: open(os.path.join(d, name, p)).read() for p in ('job.json', f'items/{HOUR}.json')}

            def refused(name, before, words, **k):
                try:
                    runner.retry(name, ('failed',), start=False, **k)
                except SystemExit as e:
                    assert all(w in str(e) for w in words), e
                else:
                    raise AssertionError(f'{name}: retried')
                assert {p: open(os.path.join(d, name, p)).read() for p in before} == before, name

            now = ['search', '--tier', 'sublst', '--epochs', '{item}', '--set', 'search_sublst.SIZE_RULE_BY_LST[05h]=production']
            gone = ['catalog', '--tier', 'sublst', '--set', 'search_sublst.SIZE_RULE=production', '--ruling-for', 'search_sublst.SIZE_RULE=R-X']
            refused('old_key', job('old_key', [now, gone]), ('has no setting search_sublst.SIZE_RULE,', 'old_key'), code='b' * 40)
            refused('no_section', job('no_section', [['x', '--set', 'no_such.KEY=1']]), ('no setting no_such.KEY,',), code='b' * 40)
            refused('no_folder', job('no_folder', [now], pkg=os.path.join(d, 'removed')), (os.path.join(d, 'removed'), 'no longer holds'))
            job('good', [now, ['pages']])
            assert runner.retry('good', ('failed',), start=False, code='b' * 40) == 1
            assert runner.load_job('good')['code_commit'] == 'b' * 40 and runner.item_state('good', HOUR)['status'] == 'queued'
            job('same_code', [gone])                                     # the job's own code is not asked again
            assert runner.retry('same_code', ('failed',), start=False) == 1
            assert runner.unknown_settings({'chain_steps': [['pages']]}, '/no/such/folder') == []       # no override: nothing read
        finally:
            CFG.runner.JOBS_ROOT, runner.ensure_code_worktree = keep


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
    # a done step of retry_rerun_done runs again after a step that runs again (and only then)
    assert driver.resume_steps(dict(j, retry_rerun_done=['c']), rec2) == [0, 2]
    assert driver.resume_steps(dict(j, retry_rerun_done=['c']), {'steps': [{'status': 'done'}] * 3}) == []
    assert driver.resume_steps(dict(j, retry_rerun_done=['a']), rec2) == [0]
    # the done steps after a not-allowed step keep their products: a retry once the key has entered runs only the
    # not-allowed step (their units could not resume: the key changed the code; FINDING-20261214-V2-CHAIN-RETRY-RERUNS-DONE-
    # STEPS); the same with or without not_allowed_goes_on
    assert driver.resume_steps(j, rec2) == [0]
    assert driver.resume_steps(dict(j, not_allowed_goes_on=False), rec2) == [0]
    assert driver.resume_steps(j, {'steps': [{'status': 'cells-refused'}, {'status': 'done'}]}) == [0, 1, 2]
    keep, why = driver.retention_subbands(j, {'outcome': 'not-allowed'}, {'status': 'not-allowed'})
    assert keep is None and 'ended not-allowed' in why, why


def test_retry_decision_survives_a_stop():
    """The retry's decision is kept in the record (runner.mark_rerun: 'queued' entries), so an attempt that stops in the
    re-run of a cells-refused step does not lose the later steps that must run again (PR #235 review, finding 2)."""
    from exopipe.phase3.core import runner
    names = ['frames', 'flow', 'search', 'pages']
    steps = [{'status': 'done'}, {'status': 'cells-refused'}, {'status': 'done'}, {'status': 'done'}]
    ks = runner.rerun_steps(steps, names)
    assert ks == [1, 2, 3], ks
    assert runner.mark_rerun(steps, ks) is True and runner.mark_rerun(steps, ks) is False
    assert [e['status'] for e in steps] == ['done', 'queued', 'queued', 'queued']
    assert steps[1]['previous_status'] == 'cells-refused'
    for stop in ('error', 'refused', 'running', 'interrupted'):    # the attempt stops in step 2; step 3 and 4 still queued
        st = [dict(e) for e in steps]
        st[1] = {'status': stop}
        assert runner.rerun_steps(st, names) == [1, 2, 3], (stop, runner.rerun_steps(st, names))
    # without the queued entries (the old record) the trigger is lost: this is what mark_rerun prevents
    assert runner.rerun_steps([{'status': 'done'}, {'status': 'error'}, {'status': 'done'}, {'status': 'done'}], names) \
        == [1]


def test_epoch_chain_retry_classes_and_key_order():
    """Every step of the per-hour chain is in exactly one of runner.RETRY_KEEP_DONE / RETRY_RERUN_DONE (a new step must be
    classed), a submitted 'epoch' job carries RETRY_RERUN_DONE, and the entered per-hour keys of each tier are a prefix of
    that tier's keys in chain order: a step a retry keeps never ran before a step of its tier that it reads was allowed."""
    import argparse
    import importlib
    import shlex
    from exopipe.phase3 import cli
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import runner
    CFG.reset()
    keep, again = set(CFG.runner.RETRY_KEEP_DONE['epoch']), set(CFG.runner.RETRY_RERUN_DONE['epoch'])
    names = {shlex.split(line)[0] for line in CFG.runner.CHAINS['epoch']}
    assert not keep & again, keep & again
    assert names == keep | again, (names - keep - again, (keep | again) - names)
    assert set(CFG.runner.RETRY_KEEP_DONE) == set(CFG.runner.RETRY_RERUN_DONE)
    order = {}
    for line in CFG.runner.CHAINS['epoch']:
        argv = runner._subst(shlex.split(line), HOUR)
        name = argv[0]
        mod = importlib.import_module(f'exopipe.phase3.steps.{name}')
        if not getattr(mod, 'WRITES', True):
            continue
        sp = argparse.ArgumentParser(prog=name)
        mod.add_arguments(sp)
        cli._common(sp, mod)
        key = cli._perhour_key(name, sp, sp.parse_args(argv[1:]))
        if key:
            tier = key.split(':')[1]
            if key not in order.setdefault(tier, []):
                order[tier].append(key)
    assert set(order) == set(cli.PERHOUR_TIERS), order
    # a closing step of the chain (the measurements before the email) has a key without a tier and follows no other step's key
    closing = {f'{shlex.split(line)[0]}:epoch' for line in CFG.runner.CHAIN_FINALLY['epoch']}
    entered = {k for k in CFG.paths.PRODUCTION_WRITES_ALLOWED if k.endswith(':epoch')} - closing - {'front:epoch'}      # Phase 1 and 2: before the chain
    assert entered <= {k for ks in order.values() for k in ks}, entered
    for tier, ks in order.items():
        m = sum(k in entered for k in ks)
        assert set(ks[:m]) == entered & set(ks), (tier, ks, sorted(entered))
    print(f'  retry classes: keep {sorted(keep)}, run again {sorted(again)}; entered keys a chain-order prefix per tier '
          f'({", ".join(f"{t}: {sum(k in entered for k in ks)} of {len(ks)}" for t, ks in sorted(order.items()))})')


def test_epoch_chain_is_a_not_allowed_chain():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import runner
    assert 'epoch' in CFG.runner.NOT_ALLOWED_CHAINS and set(CFG.runner.NOT_ALLOWED_CHAINS) <= set(CFG.runner.CHAINS)
    assert runner.NOT_ALLOWED in runner.TERMINAL and runner.NOT_ALLOWED not in runner.AFTER_OK


def main(argv):
    names = argv or [n for n in ('test_guard_hands_not_allowed_outcome', 'test_chain_goes_on_past_not_allowed_steps',
                                 'test_a_retry_refuses_what_cannot_run', 'test_email_lists_only_steps_before_the_stop',
                                 'test_every_epoch_step_is_allowed_or_refused_at_its_guard',
                                 'test_driver_rules', 'test_retry_decision_survives_a_stop',
                                 'test_epoch_chain_retry_classes_and_key_order',
                                 'test_epoch_chain_is_a_not_allowed_chain')]
    for n in names:
        globals()[n]()
        print(f'PASS {n}', flush=True)
    print(f'ALL {len(names)} PASSED')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
