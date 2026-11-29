#!/usr/bin/env python3
"""STANDING TEST - in-place scripts run as child processes are named in the run record (core/record.inplace_script).

The audit hook of core/record.py hashes every module the step process executes; a clv15 / exopipe_ops script it STARTS as a
child (core.legacy.run, a bash script, a server) is hashed by the one resolver core/record.inplace_script at launch:
  - the helper returns the path unchanged and records sha1[:12] of the file under 'script:<root>/<path>' in the record's
    'code' (code_files: the file), next to the modules;
  - a script resolved again after an edit is recorded 'mixed:<h1>,<h2>' (never resumed), as a reloaded module;
  - code_current (the one code rule of --resume and status --stale) refuses a record whose script changed, is gone, or whose
    legacy root this site no longer lists, and resolves the script again through the site's roots (another checkout of the
    same code resumes);
  - end to end on a stub legacy root: core.legacy.run on a script (lib/serve/scripts.run: a Python script, the hash in
    the unit record even when the child is killed before it writes its own fingerprint) and lib/serve/scripts.run_shell
    (a bash script); a child that resolves a script through the helper passes its hash to the parent (meta.legacy_code);
  - run_shell gives the bash script's Python children the fingerprint channel of core.legacy.run (an edit of one makes the
    unit not current); the hash is taken BEFORE the child starts (a child that rewrites its own file);
  - every direct call site reaches the helper, on stubs: the servers (lib/serve/procs.start, lib/jupiter/serve.start, the
    script found after the interpreter's options: record.argv_script), the remote exclusion gate (plain ssh), the archive
    ship script (lib/archive/snapshot.run_supersede) and the V110 wrapper (lib/search/deep_search).

Every test makes its own scratch directory and removes it (scratch root: $EXOPIPE3_TEST_SCRATCH, else
/fast/gh/refactor_scratch/infra when it exists and is writable, else the system temp directory). Needs the site file
(EXOPIPE3_SITE, default /lustre/gh/main/exopipe_ops/exopipe3_site.py): the children run under its PYTHON 'default'.

Run standalone:  python tests/test_inplace_script_hashes.py [test_name ...]
Under pytest:    pytest tests/test_inplace_script_hashes.py
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from unittest import mock

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
os.environ.setdefault('EXOPIPE3_SITE', '/lustre/gh/main/exopipe_ops/exopipe3_site.py')
INFRA_SCRATCH = '/fast/gh/refactor_scratch/infra'


def _scratch_root():
    r = os.environ.get('EXOPIPE3_TEST_SCRATCH')
    if r:
        os.makedirs(r, exist_ok=True)
        return r
    if os.path.isdir(INFRA_SCRATCH) and os.access(INFRA_SCRATCH, os.W_OK):
        return INFRA_SCRATCH
    return tempfile.gettempdir()


def sha12(path):
    with open(path, 'rb') as f:
        return hashlib.sha1(f.read()).hexdigest()[:12]


class StubRoots:
    """A scratch directory with stub legacy roots <d>/clv15 and <d>/exopipe_ops as the site's LEGACY_CODE_ROOTS. On exit the
    roots are restored, the scratch removed, and every in-place script registered under it forgotten (the record's
    fingerprint is process-wide: the next test must not see this one's scripts)."""

    def __init__(self, name):
        self.name = name

    def __enter__(self):
        from exopipe.phase3.config import CFG
        self.d = tempfile.mkdtemp(prefix=f'test_inplace_hashes_{self.name}_', dir=_scratch_root())
        self.clv, self.ops = os.path.join(self.d, 'clv15'), os.path.join(self.d, 'exopipe_ops')
        for r in (self.clv, self.ops):
            os.makedirs(r)
        self.patch = mock.patch.object(CFG.site, 'LEGACY_CODE_ROOTS', [self.clv, self.ops])
        self.patch.start()
        return self

    def write(self, root, rel, text, mode=0o644):
        p = os.path.join(root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w') as f:
            f.write(text)
        os.chmod(p, mode)
        return p

    def __exit__(self, *exc):
        from exopipe.phase3.core import record
        self.patch.stop()
        for p in [p for p in record._SCRIPTS if p.startswith(self.d + '/')]:
            record._SCRIPTS.pop(p, None)
            record._CODE_RAN.pop(p, None)
        shutil.rmtree(self.d, ignore_errors=True)


def _run(out, step='t_inplace'):
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import record
    return record.Run(step, ['exopipe3', step], out, CFG)


# =====================================================================================================================

def test_helper_records_hash():
    """inplace_script returns the path it was given (argv byte-identical) and the record's code names the file's sha1[:12]
    under 'script:<root>/<path>' - a .py and a .sh, a relative path with the child's cwd; nothing for a missing file."""
    from exopipe.phase3.core import env, record
    with StubRoots('helper') as s:
        py = s.write(s.clv, 'phase3_stub_engine.py', 'print("ENGINE")\n')
        sh = s.write(s.ops, 'sub/stub_runner.sh', 'echo RUNNER\n', 0o755)
        given = os.path.join(env.legacy_root('clv15'), 'phase3_stub_engine.py')
        assert record.inplace_script(given) is given
        assert record.inplace_script('sub/stub_runner.sh', cwd=s.ops) == 'sub/stub_runner.sh'
        missing = os.path.join(s.ops, 'absent.py')
        assert record.inplace_script(missing) == missing                     # the caller refuses with its own text
        changed, files = {}, {}
        code = record.code_fingerprint(changed, files)
        assert code.get('script:clv15/phase3_stub_engine.py') == sha12(py), code
        assert code.get('script:exopipe_ops/sub/stub_runner.sh') == sha12(sh), code
        assert files['script:clv15/phase3_stub_engine.py'] == py and files['script:exopipe_ops/sub/stub_runner.sh'] == sh
        assert not [k for k in code if 'absent' in k] and not changed, (code, changed)
        # the unit record names them next to the modules (and a script of another root as its absolute path)
        other = os.path.join(s.d, 'elsewhere', 'tool.py')
        os.makedirs(os.path.dirname(other))
        open(other, 'w').write('X = 1\n')
        record.inplace_script(other)
        run = _run(os.path.join(s.d, 'out'))
        with run.unit('u1') as u:
            u.add_output(py, 'stub', test=False)
        rec = record.load_record(run.out_root, run.step, 'u1')
        assert rec['status'] == 'done', rec['reason']
        assert rec['code']['script:clv15/phase3_stub_engine.py'] == sha12(py)
        assert rec['code']['script:exopipe_ops/sub/stub_runner.sh'] == sha12(sh)
        assert rec['code']['script:' + other] == sha12(other)
        assert rec['code_files']['script:clv15/phase3_stub_engine.py'] == py
        assert 'exopipe.phase3.core.record' in rec['code']                  # beside the in-process modules
        assert 'code_changed_on_disk' not in rec
        assert record.code_current(rec) == (True, ''), record.code_current(rec)
        print('record excerpt:', json.dumps({k: v for k, v in rec['code'].items() if k.startswith('script:')}, indent=1,
                                            sort_keys=True))


def test_package_script_key():
    """A file of this package run as a script (lib/serve/app_probe.py, lib/jupiter/_inplace.py) is named by its module name
    and resolved through the import system; an absolute key outside every root is resolved as recorded."""
    from exopipe.phase3.core import record
    pkg = os.path.dirname(os.path.dirname(os.path.abspath(record.__file__)))
    probe = os.path.join(pkg, 'lib', 'serve', 'app_probe.py')
    assert record.script_key(probe) == 'script:exopipe.phase3.lib.serve.app_probe'
    assert os.path.abspath(record.script_file('script:exopipe.phase3.lib.serve.app_probe')) == probe
    assert record.script_key(os.path.join(pkg, 'lib', 'serve', '__init__.py')) == 'script:exopipe.phase3.lib.serve'
    assert record.script_file('script:/x/y/z.sh') == '/x/y/z.sh'
    assert record.script_file('script:nosuchroot/z.sh') is None
    assert record.code_current({'code': {'script:exopipe.phase3.lib.serve.app_probe': sha12(probe)}}) == (True, '')


def test_edit_after_resolution_gives_mixed():
    """A script resolved, edited and resolved again in one process is recorded 'mixed:<h1>,<h2>' (as ran_hash for a reloaded
    module): never resumed. Edited but not resolved again: the record keeps the hash of the launch and names the edit."""
    from exopipe.phase3.core import record
    with StubRoots('mixed') as s:
        p = s.write(s.clv, 'phase3_stub_loo.py', 'V = 1\n')
        q = s.write(s.ops, 'stub_once.sh', 'echo 1\n')
        h1, k1 = sha12(p), sha12(q)
        record.inplace_script(p)
        record.inplace_script(q)
        record.inplace_script(p)                                             # the same content: one hash
        assert record.code_fingerprint()['script:clv15/phase3_stub_loo.py'] == h1
        s.write(s.clv, 'phase3_stub_loo.py', 'V = 2\n')
        s.write(s.ops, 'stub_once.sh', 'echo 2\n')
        h2 = sha12(p)
        record.inplace_script(p)                                             # launched again, now in its edited version
        changed = {}
        code = record.code_fingerprint(changed)
        assert code['script:clv15/phase3_stub_loo.py'] == f'mixed:{h1},{h2}', code
        assert code['script:exopipe_ops/stub_once.sh'] == k1                 # what was launched, not what is on disk now
        assert changed['script:exopipe_ops/stub_once.sh'] == sha12(q) and changed['script:clv15/phase3_stub_loo.py'] == h2
        ok, why = record.code_current({'code': {'script:clv15/phase3_stub_loo.py': code['script:clv15/phase3_stub_loo.py']}})
        assert not ok and why == f'code changed during the run that made the unit: script:clv15/phase3_stub_loo.py ' \
                                 f'(mixed:{h1},{h2})', why
        run = _run(os.path.join(s.d, 'out'))
        with run.unit('u1') as u:
            u.add_output(p, 'stub', test=False)
        rec = record.load_record(run.out_root, run.step, 'u1')
        assert rec['code']['script:clv15/phase3_stub_loo.py'].startswith('mixed:')
        assert rec['code_changed_on_disk']['script:exopipe_ops/stub_once.sh'] == sha12(q)
        assert record.code_current(rec)[0] is False


def test_code_current_flags_changed_script():
    """code_current treats an in-place script as a module: current while its file (resolved through the site's legacy roots
    now) has the recorded hash; changed, gone or under a root the site no longer lists -> not current. A shell script is
    checked too (module entries skip non-.py files). Another checkout of the same code (the root moved, same content)
    resumes; the recorded path itself is not trusted."""
    from exopipe.phase3.core import record
    with StubRoots('current') as s:
        p = s.write(s.clv, 'phase3_tier_rules_stub.py', 'R = 4\n')
        sh = s.write(s.ops, 'stub_nocat.sh', 'echo nocat\n')
        rec = {'code': {'script:clv15/phase3_tier_rules_stub.py': sha12(p), 'script:exopipe_ops/stub_nocat.sh': sha12(sh)},
               'code_files': {'script:clv15/phase3_tier_rules_stub.py': p, 'script:exopipe_ops/stub_nocat.sh': sh}}
        assert record.code_current(rec) == (True, '')
        s.write(s.ops, 'stub_nocat.sh', 'echo nocat edited\n')
        assert record.code_current(rec) == (False, 'code changed: script:exopipe_ops/stub_nocat.sh')
        s.write(s.ops, 'stub_nocat.sh', 'echo nocat\n')
        assert record.code_current(rec) == (True, '')
        # another checkout of the same code: the site lists a copy of the roots elsewhere; the old tree edited
        copy = os.path.join(s.d, 'copy')
        shutil.copytree(s.clv, os.path.join(copy, 'clv15'))
        shutil.copytree(s.ops, os.path.join(copy, 'exopipe_ops'))
        s.write(s.clv, 'phase3_tier_rules_stub.py', 'R = 5\n')
        from exopipe.phase3.config import CFG
        with mock.patch.object(CFG.site, 'LEGACY_CODE_ROOTS', [os.path.join(copy, 'clv15'), os.path.join(copy, 'exopipe_ops')]):
            assert record.code_current(rec) == (True, ''), record.code_current(rec)
        assert record.code_current(rec) == (False, 'code changed: script:clv15/phase3_tier_rules_stub.py')
        with mock.patch.object(CFG.site, 'LEGACY_CODE_ROOTS', [s.ops]):          # clv15 no longer a site root
            assert record.code_current(rec) == (False, 'code not found now: script:clv15/phase3_tier_rules_stub.py')
        os.remove(sh)
        rec2 = {'code': {'script:exopipe_ops/stub_nocat.sh': rec['code']['script:exopipe_ops/stub_nocat.sh']}}
        assert record.code_current(rec2) == (False, 'code not found now: script:exopipe_ops/stub_nocat.sh')


def test_call_sites_end_to_end_stub_root():
    """Two call sites on a stub exopipe_ops root: lib/serve/scripts.run (core.legacy.run: the script's hash at launch is in
    the unit record with the child's own fingerprint, and also when the child is killed at its timeout before it writes
    one) and lib/serve/scripts.run_shell (bash: a shell script, which no child fingerprint names). An edit after the run
    makes the record not current."""
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.serve import scripts
    with StubRoots('e2e') as s:
        py = s.write(s.ops, 'stub_queue.py', 'import sys\nprint("QUEUE", sys.argv[1:])\n')
        slow = s.write(s.ops, 'stub_slow.py', 'import time\ntime.sleep(60)\n')
        sh = s.write(s.ops, 'stub_publish.sh', 'echo "PUBLISH $1"\n', 0o755)
        names = {'stub_queue': ('stub_queue.py', 'test'), 'stub_slow': ('stub_slow.py', 'test'),
                 'stub_publish': ('stub_publish.sh', 'test')}
        run = _run(os.path.join(s.d, 'out'), step='t_serve')
        with mock.patch.dict(scripts.SCRIPTS, names):
            with run.unit('u_py') as u:
                res = scripts.run('stub_queue', ['a', 'b'], unit=u, log=os.path.join(s.d, 'q.log'))
                assert res.ok and "QUEUE ['a', 'b']" in res.tail, res.tail
                assert res.argv[1] == py                                     # the argv core.legacy.run always gave
                u.add_output(os.path.join(s.d, 'q.log'), 'stub', test=False)
            with run.unit('u_slow') as u:
                t0 = time.time()
                res = scripts.run('stub_slow', [], unit=u, timeout=3, log=os.path.join(s.d, 's.log'))
                assert res.rc == -9 and time.time() - t0 < 30 and not res.fingerprint, (res.rc, res.fingerprint)
                u.add_output(os.path.join(s.d, 's.log'), 'stub', test=False)
            with run.unit('u_sh') as u:
                rc, out = scripts.run_shell('stub_publish', ['x'], unit=u)
                assert rc == 0 and 'PUBLISH x' in out, (rc, out)
                assert u.meta['legacy_calls'][-1]['argv'] == ['bash', sh, 'x']   # unchanged argv
                u.add_output(sh, 'stub', test=False)
        r_py = record.load_record(run.out_root, run.step, 'u_py')
        assert r_py['code']['script:exopipe_ops/stub_queue.py'] == sha12(py), sorted(r_py['code'])
        assert r_py['meta']['legacy_code'][py] == sha12(py)                    # the child's own fingerprint, as before
        r_slow = record.load_record(run.out_root, run.step, 'u_slow')
        assert r_slow['code']['script:exopipe_ops/stub_slow.py'] == sha12(slow)
        assert slow not in (r_slow['meta'].get('legacy_code') or {})          # killed: the child wrote no fingerprint
        r_sh = record.load_record(run.out_root, run.step, 'u_sh')
        assert r_sh['code']['script:exopipe_ops/stub_publish.sh'] == sha12(sh), sorted(r_sh['code'])
        assert all(record.code_current(r) == (True, '') for r in (r_py, r_slow, r_sh))
        s.write(s.ops, 'stub_publish.sh', 'echo "PUBLISH2 $1"\n', 0o755)
        assert record.code_current(r_sh) == (False, 'code changed: script:exopipe_ops/stub_publish.sh')


def test_child_resolution_reaches_parent_fingerprint():
    """A child started by core.legacy.run that resolves a script through the helper (lib/search/deep_search's V110 wrapper
    in the deep engine child) passes the hash to the parent: res.fingerprint / meta.legacy_code name the script - here a
    bash script the child runs, which no fingerprint of its own would name."""
    from exopipe.phase3.core import legacy
    with StubRoots('child') as s:
        sh = s.write(s.ops, 'stub_grandchild.sh', 'echo GRAND\n', 0o755)
        child = s.write(s.d, 'child.py',
                        'import subprocess, sys\n'
                        'from exopipe.phase3.core.record import inplace_script\n'
                        f'r = subprocess.run(["bash", inplace_script({sh!r})], capture_output=True, text=True)\n'
                        'print("CHILD", r.stdout.strip())\n')
        res = legacy.run(child, [], env={'PYTHONPATH': REPO}, log=os.path.join(s.d, 'c.log'))
        assert res.ok and 'CHILD GRAND' in res.tail, res.tail
        assert res.fingerprint.get(sh) == sha12(sh), sorted(res.fingerprint)
        assert res.fingerprint.get(child) == sha12(child)


def _fake_unit():
    """A stand-in for a record unit, for a call site reached outside a Run: meta, and no-op check / note / add_output."""
    import types
    return types.SimpleNamespace(meta={}, check=lambda *a, **k: None, note=lambda *a, **k: None,
                                 add_output=lambda *a, **k: None)


def _fp_files_made():
    """Patch tempfile.mkstemp to list the exopipe3_fp_* files made inside the block (made[...] after it)."""
    made, mkstemp = [], tempfile.mkstemp

    def _mk(*a, **k):
        fd, path = mkstemp(*a, **k)
        made.append(path)
        return fd, path
    return made, mock.patch.object(tempfile, 'mkstemp', _mk)


def test_run_shell_python_children_fingerprinted():
    """lib/serve/scripts.run_shell gives the bash script's Python children the code fingerprint channel of core.legacy.run
    (the localize step: snapshot_localize_tiers.sh runs build_localizations.py, source_astrometry_panel.py, ... which write
    the unit's outputs): each child's main script and its modules under the legacy roots reach the unit's meta.legacy_code,
    the per-process files are removed, and an edit of the Python child makes code_current refuse the unit."""
    import glob as _glob
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.serve import scripts
    with StubRoots('shellfp') as s:
        lib = s.write(s.clv, 'stub_loc_lib.py', 'K = 3\n')
        child = s.write(s.ops, 'stub_build_loc.py', f'import sys\nsys.path.insert(0, {s.clv!r})\nimport stub_loc_lib\n'
                                                     'print("LOC", stub_loc_lib.K)\n')
        sh = s.write(s.ops, 'stub_localize.sh', f'set -e\n"{sys.executable}" "{child}"\n"{sys.executable}" - <<EOF\n'
                                                'print("HEREDOC")\nEOF\necho LOCALIZE-TIERS-OK\n', 0o755)
        run = _run(os.path.join(s.d, 'out'), step='t_localize')
        made, patch = _fp_files_made()
        with mock.patch.dict(scripts.SCRIPTS, {'stub_localize': ('stub_localize.sh', 'test')}), patch:
            with run.unit('u') as u:
                rc, out = scripts.run_shell('stub_localize', [], unit=u)
                assert rc == 0 and 'LOC 3' in out and 'HEREDOC' in out and 'LOCALIZE-TIERS-OK' in out, (rc, out)
                u.add_output(child, 'stub', test=False)
        fps = [m for m in made if os.path.basename(m).startswith('exopipe3_fp_')]
        assert len(fps) == 1 and not _glob.glob(fps[0] + '*'), (made, _glob.glob(fps[0] + '*') if fps else None)
        rec = record.load_record(run.out_root, run.step, 'u')
        lc = rec['meta'].get('legacy_code') or {}
        assert lc.get(child) == sha12(child) and lc.get(lib) == sha12(lib), lc
        assert rec['code']['script:exopipe_ops/stub_localize.sh'] == sha12(sh)
        assert record.code_current(rec) == (True, ''), record.code_current(rec)
        s.write(s.ops, 'stub_build_loc.py', open(child).read() + '# edited\n')
        assert record.code_current(rec) == (False, f'child code changed: {child}'), record.code_current(rec)


def test_hash_taken_before_launch():
    """core.legacy.run hashes a script BEFORE the child starts: a child that rewrites its own file leaves the record with the
    pre-launch hash (in 'code' and in the child's own fingerprint, meta.legacy_code), the edit listed in
    code_changed_on_disk, and the record not current (a hash taken after the child exits would record the edited file)."""
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.serve import scripts
    with StubRoots('prelaunch') as s:
        py = s.write(s.ops, 'stub_selfedit.py', 'open(__file__, "a").write("# rewritten by itself\\n")\nprint("EDITED")\n')
        h0 = sha12(py)
        run = _run(os.path.join(s.d, 'out'), step='t_prelaunch')
        with mock.patch.dict(scripts.SCRIPTS, {'stub_selfedit': ('stub_selfedit.py', 'test')}):
            with run.unit('u') as u:
                res = scripts.run('stub_selfedit', [], unit=u, log=os.path.join(s.d, 'e.log'))
                assert res.ok and 'EDITED' in res.tail, res.tail
                u.add_output(os.path.join(s.d, 'e.log'), 'stub', test=False)
        h1 = sha12(py)
        assert h1 != h0
        rec = record.load_record(run.out_root, run.step, 'u')
        key = 'script:exopipe_ops/stub_selfedit.py'
        assert rec['code'][key] == h0, (rec['code'][key], h0, h1)               # never the edited file's hash
        assert rec['meta']['legacy_code'][py] == h0, rec['meta']['legacy_code']
        assert rec['code_changed_on_disk'][key] == h1
        ok, why = record.code_current(rec)
        assert not ok and 'stub_selfedit.py' in why, why


def test_argv_script_and_server_starts():
    """A server's script is found after the interpreter's options (record.argv_script, as parity_sitecustomize reads a command
    line): lib/serve/procs.start and lib/jupiter/serve.start started as `python -u <script>` (a --restart reuses the
    /proc cmdline) record the script; '-c' / '-m' / '-' name none."""
    import types
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.serve import procs
    from exopipe.phase3.lib.jupiter import serve as jserve
    A = record.argv_script
    assert A(['py', '-u', 's.py', '--port', '1']) == 's.py'
    assert A(['py', '-X', 'importtime', '-W', 'ignore', '-uB', 's.py']) == 's.py'
    assert A(['py', 's.py', '-u']) == 's.py' and A(['bash', 'x.sh', 'a']) == 'x.sh'
    assert A(['py', '-m', 'http.server']) is None and A(['py', '-c', 'print(1)']) is None and A(['py', '-']) is None
    assert A(['py']) is None and A(['py', '-u']) is None
    with StubRoots('servers') as s:
        srv = s.write(s.ops, 'stub_server.py', 'print("SERVER")\n')
        jsrv = s.write(s.ops, 'stub_jupiter_server.py', 'print("JUPITER")\n')
        argv = [sys.executable, '-u', 'stub_server.py', '--port', '0']
        p = procs.start(argv, s.ops, dict(os.environ), os.path.join(s.d, 'logs', 'srv.log'))
        assert p.wait(60) == 0 and p.args == argv, p.args                    # the argv as given
        spec = {'argv': [sys.executable, '-u', 'stub_jupiter_server.py'], 'cwd': s.ops,
                'log': os.path.join(s.d, 'logs', 'jup.log')}
        p = jserve.start(spec, types.SimpleNamespace(guard=None))
        assert p.wait(60) == 0, open(spec['log']).read()
        code = record.code_fingerprint()
        assert code.get('script:exopipe_ops/stub_server.py') == sha12(srv), sorted(k for k in code if k.startswith('script:'))
        assert code.get('script:exopipe_ops/stub_jupiter_server.py') == sha12(jsrv)
        assert 'SERVER' in open(os.path.join(s.d, 'logs', 'srv.log')).read()
        assert 'JUPITER' in open(spec['log']).read()


def test_remote_exclusion_gate_hashed():
    """lib/serve/exclusion_gate.run_inplace_gate on the chain host (plain ssh, its verdict binds G17): the gate script is
    hashed locally (the file is on the shared Lustre: the one the host runs) and the ssh command line is unchanged."""
    import subprocess
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.serve import exclusion_gate, scripts
    with StubRoots('gate') as s:
        gate = s.write(s.ops, scripts.SCRIPTS['snapshot_gate'][0], 'print("GATE")\n')
        seen = []

        def fake_run(argv, **kw):
            seen.append(argv)
            return subprocess.CompletedProcess(argv, 0, b'gate: 0 rows on excluded cell-bands\n')
        run_dir = os.path.join(s.d, 'Run_X')
        with mock.patch.object(subprocess, 'run', fake_run):
            rc, out, refusals = exclusion_gate.run_inplace_gate(run_dir, host='stubhost')
        assert rc == 0 and refusals is None and 'excluded' in out, (rc, out, refusals)
        assert seen == [['ssh', '-n', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', 'stubhost',
                         f'{scripts.interpreter("py36")} {gate} {run_dir}']], seen
        assert record.code_fingerprint().get('script:exopipe_ops/' + scripts.SCRIPTS['snapshot_gate'][0]) == sha12(gate)


def test_archive_ship_script_call_through():
    """lib/archive/snapshot.run_supersede --apply: the ship script (archive_snapshot.SHIP_SCRIPT, bash through core.legacy.run
    '-c' exec) is hashed at launch - here a stub ship script on a stub root, with a work directory that passes the pre-ship
    checks; the child's argv is unchanged."""
    import types
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.archive import snapshot as AS
    with StubRoots('ship') as s:
        cell = '21h_2025-08-26'
        wd, ship, phot, quar = (os.path.join(s.d, x) for x in ('work', 'ship', 'phot', 'quar'))
        for x in (os.path.join(wd, 'out'), ship, phot, quar):
            os.makedirs(x)
        open(os.path.join(wd, 'kept_10s_check.log'), 'w').close()
        real = AS._sn()
        for k in real.SUPERSEDE_PRESHIP_TESTS:
            open(os.path.join(wd, f'test_{k}.log'), 'w').write(f'TEST {k} {cell}: synthetic -> PASS\n')
        sh = s.write(s.ops, 'stub_frametime_ship.sh', 'mkdir -p "$5/q" && : > "$5/q/MANIFEST.csv"\n'
                                                      'echo "SHIPPED $1 files=0 cutouts=0 quarantined=0 bad=0 quarantine=$5/q"\n',
                     0o755)
        sec = types.SimpleNamespace(**{k: getattr(real, k) for k in dir(real) if k.isupper()})
        sec.SHIP_SCRIPT = sh
        ctx = types.SimpleNamespace(dry=False, apply=True, guard_writes=lambda *a, **k: None, out=s.d, stamp='T')
        args = types.SimpleNamespace(cells=cell, workdir=wd, ship_root=ship, phot_root=phot, quar_root=quar)
        units = []

        def unit_fn(name, body, describe=None):
            u = _fake_unit()
            units.append(u)
            body(u)
        with mock.patch.object(AS, '_sn', lambda: sec):
            AS.run_supersede(ctx, args, None, unit_fn)
        u, = units
        assert u.meta['shipped']['bad'] == 0, u.meta
        from exopipe.phase3.core import legacy
        assert u.meta['legacy_calls'][-1]['argv'] == [legacy.interpreter('default'), '-c', AS._EXEC_BASH, sh, cell, wd,
                                                      ship, phot, quar], u.meta['legacy_calls']
        assert record.code_fingerprint().get('script:exopipe_ops/stub_frametime_ship.sh') == sha12(sh)


def test_v110_wrapper_call_through():
    """lib/search/deep_search._v110_cell_verdicts: the in-place FP-gate wrapper (exopipe_ops/design/FP_PREDICTION/
    fp_gate_redo_wrapper.py, run by a plain subprocess inside the deep engine child) is hashed at launch - a stub wrapper on a
    stub root that writes the verdict table."""
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.search import deep_search as DS
    with StubRoots('v110') as s:
        wrap = s.write(s.ops, 'design/FP_PREDICTION/fp_gate_redo_wrapper.py',
                       'import os, sys\n'
                       'open(os.path.join(sys.argv[3], "V_top100_fp_gate_p3.csv"), "w").write("cand_id,fp_prediction\\n")\n')
        cw = os.path.join(s.d, 'cell_work')
        os.makedirs(cw)
        with mock.patch.object(DS, '_V110_WRAP', wrap):
            got = DS._v110_cell_verdicts('12h', 'Red', os.path.join(s.d, 'coadd', 'base'), cw, None, None, None, None, [])
        assert got == {} and os.path.exists(os.path.join(cw, 'v110_out', 'V_top100_fp_gate_p3.csv')), got
        key = 'script:exopipe_ops/design/FP_PREDICTION/fp_gate_redo_wrapper.py'
        assert record.code_fingerprint().get(key) == sha12(wrap), sorted(k for k in record.code_fingerprint()
                                                                          if k.startswith('script:'))


def _all_tests():
    return [(n, f) for n, f in sorted(globals().items()) if n.startswith('test_') and callable(f)]


def main(argv):
    names = argv or [n for n, _ in _all_tests()]
    fails = 0
    for n, f in _all_tests():
        if n not in names:
            continue
        t0 = time.time()
        try:
            f()
            print(f'PASS {n} ({time.time() - t0:.1f} s)')
        except Exception as e:                     # noqa: BLE001 - report every failure
            fails += 1
            import traceback
            traceback.print_exc()
            print(f'FAIL {n}: {e}')
    return 1 if fails else 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
