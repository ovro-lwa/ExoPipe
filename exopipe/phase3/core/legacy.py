"""Run a clv15 / exopipe_ops script or module in a child process - the ONE helper every step uses during the refactor
window (DESIGN 11.1: steps call production code in place; crosscheck 4.6 found six home-grown variants).

    res = legacy.run('/lustre/gh/main/exopipe_ops/p3s3_merge.py', ['--run', run_dir], python='default',
                     env={'P3_COADD_ROOT': root}, log=run_dir + '/merge.log', unit=u)
    if res.refused: u.refuse(res.reason)

What the child gets:
- the interpreter named by the site file's PYTHON[python] ('default', 'flow', 'py36', 'casa', 'tess');
- the parent's environment with inherited production switches CLEARED (runner.CHILD_ENV_CLEAR_PREFIXES: P3_*, P3S*,
  P3T*, SUBLST_*, SNAP_*, ... - a stale P3_COADD_ROOT or SUBLST_TABLES never leaks in), then ``env``,
  then runner.ENV_DEFAULTS (NUMPY_MADVISE_HUGEPAGE=0) and EXOPIPE3_SITE;
- PYTHONPATH prefixed with core/parity_sitecustomize: under ``parity_root`` (or the parent's --parity) every write outside
  the parity roots is refused in the child too; and the child writes at exit the sha1 of every imported legacy / exopipe
  source file (returned in ``res.fingerprint`` and added to the unit's record, so --resume notices a production edit);
- B-30: the policy of every fallback key (EXOPIPE3_FALLBACK_POLICY, the parent's config with its overrides); a branch
  module in the child that reaches a fallback site counts or refuses there, and its counts and refusals come back in
  ``res.fallbacks`` / ``res.fallback_refusals`` and into this process's fallback state, so the running unit records
  them (a refusal makes ``refused`` True even at exit 0, and the unit refuses - core/fallback.py); its NOTES (a child that
  took the step's GITTAG of its code tree) come back in ``res.notes`` and in the call's entry of meta.legacy_calls;
- the refusal of a memory map of a Lustre file (core/parity_sitecustomize/sitecustomize.py): EXOPIPE3_MAP_REFUSAL_LOG names
  a file of this call, where the child and its descendants write one line per refused map (and to stderr: the gate's
  lines in this call's own output count too); any line makes ``refused`` True even at exit 0 (a child that caught the
  refusal carried on without that file's data), the lines come back in ``res.map_refusals`` and go into this process's
  fallback state under fallback.MAP_KEY, so the running unit refuses whatever the caller does with ``res`` (sticky, as a
  B-30 refusal; core/fallback.py). A child's own nested core.legacy.run calls report theirs through its fallback dump;
- in an INJECTED run (core/injected.py) EXOPIPE3_INJECTED and P3_SNAP_INJECTED=1, set after ``env`` so no caller drops them;
  the write guard reaches the child through EXOPIPE3_PARITY_ROOT, as for a parity run. P3_SNAP_INJECTED binds only an engine
  that honors it: phase3_snapshot_search.run_search resets it from its own --inject argument and regen_cutouts removes it,
  so the cutout protection of an --injected run is P3_SNAP_CUTOUTS=0, a cutout root under --out and the guard;
- the script's own sys.path handling is left alone: it runs exactly as production runs it.
In THIS process, a script ``target`` (not a module, not '-c') is hashed as it is launched (core/record.inplace_script, the
one resolver of in-place scripts run as children): every record written by this process from then on names it in 'code'
('script:clv15/phase3_sublst_stack.py': sha1[:12]), whether or not the child writes its own fingerprint (a child killed at
its timeout, an interpreter that does not load sitecustomize, a call without ``unit``), and --resume re-runs a unit whose
script changed since (record.code_current).
The child's stdout and stderr go to ``log`` (and a tail is kept). ``refused`` is True when the exit code is in
``refusal_codes``, the output contains one of ``refusal_text`` (at a non-zero exit), a fallback site refused or a map of a
Lustre file was refused in the child; ``ok`` only when rc == 0 and not refused.
"""
import glob
import json
import os
import re
import subprocess
import tempfile
import time

# B-01 (b), Gregg 2026-10-13 ("no patch path in the new code; patched Run_P3S4 results stay in Run_P3S5 until the next full
# re-search"): the production scripts that patch Run_P3S4 attempts into Run_P3S5 - p3s5_patch_cell.py, p3s5_patch_runner.sh,
# p3s5_patch_untouched.sh, p3s5_repatch_epochgate.py and any later p3s5_*patch* - and the ops runners that call them are
# never run or imported by the branch: every in-place entry point refuses them (refuse_patch_path).
PATCH_NAME = re.compile(r'^p3s5_(re)?patch')
PATCH_RUNNERS = ('mdewarp_rbf_20261004/install_runner.sh', 'mdewarp_rbf_20261004/lst_watch.sh',
                 'mdewarp_rbf_20261004/chain_11h.sh', 'membership_rebuild_20261007/install_runner.sh')


def merge_fingerprint(into, more):
    """Merge code fingerprints {file: sha1[:12]} (one per process of a child, or one per child of a unit): a file two
    processes ran in different versions becomes 'mixed:<h1>,<h2>' - a value no file matches, so --resume re-runs the unit
    (2026-10-15 second review: the last process in pid order used to win)."""
    for f, h in (more or {}).items():
        old = into.get(f)
        if old is None or old == h:
            into[f] = h
            continue
        hs = []
        for x in (old, h):
            for y in (str(x)[6:].split(',') if str(x).startswith('mixed:') else [str(x)]):
                if y not in hs:
                    hs.append(y)
        into[f] = hs[0] if len(hs) == 1 else 'mixed:' + ','.join(hs)
    return into


def patch_path(target):
    """True when ``target`` - a script path, a module name ('p3s5_patch_cell', 'a.b.p3s5_repatch_epochgate') or a command
    line ('bash -c "p3s5_patch_runner.sh cells.txt 4"': each word) - names one of the patch scripts or of the runners
    that call them."""
    for t in str(target or '').replace('"', ' ').replace("'", ' ').replace(';', ' ').split():
        name = os.path.basename(t.rstrip('/'))
        if '/' not in t and not t.endswith(('.py', '.sh')):
            name = name.rsplit('.', 1)[-1]                    # a dotted module name: its last component
        if PATCH_NAME.match(name) or any(os.path.normpath(t).endswith(r) for r in PATCH_RUNNERS):
            return True
    return False


def refuse_patch_path(target, where):
    """Raise Refusal when ``target`` is a patch path (B-01 b)."""
    if patch_path(target):
        from exopipe.phase3.core.record import Refusal
        raise Refusal(f'{where}: {target} is a Run_P3S4 -> Run_P3S5 patch path - the new code has none (B-01 b, Gregg '
                      f'2026-10-13: patched results stay in Run_P3S5 until the next full re-search)')


class _PatchImportGuard:
    """sys.meta_path finder (first): importing a patch module refuses - whatever spelling reached the import system."""

    def find_spec(self, name, path=None, target=None):
        if PATCH_NAME.match(name.rsplit('.', 1)[-1]):
            refuse_patch_path(name, 'import')
        return None


def install_patch_import_guard():
    """Put _PatchImportGuard first on sys.meta_path (idempotent; core/env.legacy installs it for every step)."""
    import sys
    if not any(isinstance(f, _PatchImportGuard) for f in sys.meta_path):
        sys.meta_path.insert(0, _PatchImportGuard())


class LegacyResult:
    def __init__(self, rc, log, tail, fingerprint, refused, reason, wall_s, argv, fallbacks=None, fallback_refusals=(),
                 map_refusals=(), notes=()):
        self.rc, self.log, self.tail, self.fingerprint = rc, log, tail, fingerprint
        self.refused, self.reason, self.wall_s, self.argv = refused, reason, wall_s, argv
        self.fallbacks, self.fallback_refusals = dict(fallbacks or {}), list(fallback_refusals)
        self.map_refusals = list(map_refusals)
        self.notes = list(notes)                # the child's fallback NOTES (core/fallback.py), e.g. a step GITTAG it took

    @property
    def ok(self):
        return self.rc == 0 and not self.refused


def _cfg():
    from exopipe.phase3.config import CFG
    return CFG


def interpreter(name='default'):
    py = _cfg().site.PYTHON.get(name)
    if not py:
        from exopipe.phase3.core.record import Refusal
        raise Refusal(f"no interpreter {name!r} in the site file PYTHON (keys: {sorted(_cfg().site.PYTHON)})")
    return py


def run(target, args=(), python='default', module=False, env=None, cwd=None, log=None, parity_root=None,
        timeout=None, refusal_codes=(2,), refusal_text=('REFUSED', 'REFUSING', 'REFUSE:'), unit=None, tail_lines=40,
        nice=None, record_as=None, pass_fds=()):
    """Run ``target`` (a script path, or a module name with module=True) with ``args``. See the module docstring.
    ``nice``: the child's niceness increment (os.nice in the child before it starts; None = the caller's).
    ``pass_fds``: descriptors the child inherits (subprocess pass_fds), e.g. a run-directory lease that must outlive
    the child (lib/pages/common.Lease children=True).
    ``record_as``: ``target`` is a byte-identical temporary copy of the script ``record_as`` (a package file launched
    from outside the frozen-code guard's live roots - lib/pages/tier_sublst.prep_wrapper_copy). REFUSES before the
    child starts unless the two files have the same sha1; this process's code fingerprint (inplace_script), the
    result's fingerprint and the unit's meta.legacy_code then name ``record_as``, never the copy, which is gone after
    the launch (a record naming it would never resume). The argv - the result's, the log's ===== header and the unit's
    meta.legacy_calls - stays the command that ran, so it names the copy, a path deleted after the launch; the header
    and the legacy_calls entry ('record_as') name the pinned file beside it (review of v2 PR 281)."""
    refuse_patch_path(target, 'core.legacy.run')
    for a in args:                                            # a patch script handed to an interpreter or shell as an argument
        refuse_patch_path(a, 'core.legacy.run')
    cfg = _cfg()
    py = interpreter(python)
    argv = [py] + (['-m', target] if module else [target]) + [str(a) for a in args]
    copy_of = None
    if record_as is not None:
        copy_of = _same_file_or_refuse(target, record_as, module, cwd)
    from exopipe.phase3.core import outside_code
    prog = [] if module or target == '-c' else [os.path.join(cwd or os.getcwd(), copy_of or target)]
    outside_code.refuse_changed('REFUSED, no child started',        # the outside programs are the reviewed versions
                                starts=prog + [str(a) for a in args if str(a).startswith('/')])
    if prog:
        from exopipe.phase3.core.record import inplace_script
        inplace_script(copy_of or target, cwd=cwd)   # the script's hash at launch, in this process's fingerprint
    clear = tuple(getattr(cfg.runner, 'CHILD_ENV_CLEAR_PREFIXES', ('P3_',)))
    child = {k: v for k, v in os.environ.items() if not k.startswith(clear)}
    child.update({k: str(v) for k, v in (env or {}).items()})
    child.update(cfg.runner.ENV_DEFAULTS)
    from exopipe.phase3.core import injected
    child.update(injected.child_env())         # an injected run's children are injected (after env: never dropped)
    if os.environ.get('EXOPIPE3_SITE'):
        child['EXOPIPE3_SITE'] = os.environ['EXOPIPE3_SITE']
    here = os.path.dirname(os.path.abspath(__file__))
    boot = os.path.join(here, 'parity_sitecustomize')
    child['PYTHONPATH'] = boot + (os.pathsep + child['PYTHONPATH'] if child.get('PYTHONPATH') else '')
    proot = parity_root or os.environ.get('EXOPIPE3_PARITY_ROOT')
    if proot:
        child['EXOPIPE3_PARITY_ROOT'] = proot
    from exopipe.phase3.core import fallback, wrap
    child.update(fallback.child_env())
    child.pop('EXOPIPE3_WRAPS', None)          # the wraps of THIS config only (core/wrap.py; B-32)
    child.update(wrap.child_env())
    child['EXOPIPE3_FINGERPRINT_ROOTS'] = os.pathsep.join(cfg.site.LEGACY_CODE_ROOTS)
    # this call's own files - fingerprints, fallback state, refused maps - are read and removed in `finally` (an exception
    # or an interrupt never leaves one behind, and a refused map is recorded whatever ends the call)
    fp_path = fb_path = mr_path = lf = None
    fp, fb_counts, fb_refs, map_refusals, own, fb_notes = {}, {}, [], [], [], []
    t0 = time.time()
    try:
        fp_fd, fp_path = tempfile.mkstemp(prefix='exopipe3_fp_', suffix='.json')
        os.close(fp_fd)
        child['EXOPIPE3_FINGERPRINT_OUT'] = fp_path
        fb_fd, fb_path = tempfile.mkstemp(prefix='exopipe3_fb_', suffix='.json')
        os.close(fb_fd)
        os.remove(fb_path)              # written by the child only when it imported core/fallback
        child['EXOPIPE3_FALLBACK_OUT'] = fb_path
        mr_path = fallback.map_log_new()
        child[fallback.MAP_ENV] = mr_path
        lf = open(log, 'a') if log else tempfile.TemporaryFile(mode='w+')
        start = 0                       # where this call's own output starts in ``lf``
        if log:
            lf.write(f'\n===== {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} {" ".join(argv)}'
                     + (f'   (the script is a byte-identical copy of {copy_of}, deleted after the launch)' if copy_of
                        else '') + '\n')
            lf.flush()
            start = os.lseek(lf.fileno(), 0, os.SEEK_CUR)
        try:
            from exopipe.phase3.core.runner import refuse_if_interrupted
            refuse_if_interrupted(f'the child {target}')     # an interrupted step's unit threads start no child
            p = subprocess.run(argv, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=cwd, env=child,
                               timeout=timeout, preexec_fn=(lambda: os.nice(int(nice))) if nice else None,
                               pass_fds=tuple(pass_fds or ()))
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = -9
        lf.flush()
        tail = _tail(log, tail_lines) if log else _tail_file(lf, tail_lines)
        own = _map_lines_from(log if log else lf, start)
    finally:
        if lf is not None:
            lf.close()
        if fp_path:
            fp = _fingerprints(fp_path)
        if fb_path:
            fb_counts, fb_refs = fallback.load(fb_path, notes=fb_notes)   # the child's and its descendants'
                                                                            # (<fb_path>.<pid>), removed
            fallback.absorb(fb_counts, fb_refs, fb_notes)    # into this process's state: the running unit takes them
        if mr_path:     # this call's file + the gate's lines in its own output not already reported by the child's
                        # nested calls (fb_refs), recorded in this process's state (sticky); the file removed
            map_refusals = fallback.map_collect(mr_path, own, seen=[d for k, d in fb_refs if k == fallback.MAP_KEY])
    hit = next((t for t in refusal_text if t in tail), None)
    refused = rc in refusal_codes or (hit is not None and rc != 0)
    map_refusals = map_refusals + [d for k, d in fb_refs if k == fallback.MAP_KEY]   # + the child's nested calls'
    sticky = bool(fb_refs or map_refusals)      # refused in the child, whatever the child did next
    reason = '' if rc == 0 and not refused else (
        f"{os.path.basename(target)} exit {rc}" + (f" ({hit}: {_line_with(tail, hit)})" if hit else '')
        + ('' if refused or sticky else ' - error'))
    if fb_refs:                         # B-30: sticky - refused in the child even if the child carried on
        reason = (f'{os.path.basename(target)}: {fallback.refusal_text(*fb_refs[0])} - REFUSED'
                  + (f' (exit {rc})' if rc else ''))
    if map_refusals and not (fb_refs and fb_refs[0][0] == fallback.MAP_KEY):
        # a refused map, sticky as B-30 (the child may have caught the refusal and carried on): added to any reason above
        mr = (f'{os.path.basename(target)}: {map_refusals[0][:300]}'
              + (f' (+{len(map_refusals) - 1} more refused maps)' if len(map_refusals) > 1 else '') + ' - REFUSED')
        reason = f'{reason}; {mr}' if reason else mr + (f' (exit {rc})' if rc else '')
    refused = refused or sticky
    if copy_of:                         # the child's main script is the copy: its entry names the pinned file, in the
        tgt = os.path.abspath(os.path.join(cwd, target) if cwd else target)    # result and the unit alike (PR 281)
        fp = {(copy_of if k == tgt else k): v for k, v in fp.items()}
    res = LegacyResult(rc, log, tail, fp, refused, reason, round(time.time() - t0, 1), argv, fb_counts, fb_refs,
                       map_refusals, fb_notes)
    if unit is not None:
        unit.meta.setdefault('legacy_calls', []).append({'argv': argv, 'rc': rc, 'wall_s': res.wall_s, 'log': log,
                                                         **({'record_as': copy_of} if copy_of else {}),
                                                         **({'notes': [list(n) for n in fb_notes]} if fb_notes else {})})
        merge_fingerprint(unit.meta.setdefault('legacy_code', {}), fp)
    return res


def _same_file_or_refuse(target, record_as, module, cwd):
    """The absolute path of ``record_as`` when ``target`` (a script path) is a byte-identical copy of it; else REFUSES
    (run's ``record_as``)."""
    import hashlib
    from exopipe.phase3.core.record import Refusal

    def sha1(p):
        h = hashlib.sha1()
        with open(p, 'rb') as f:
            for blk in iter(lambda: f.read(1 << 20), b''):
                h.update(blk)
        return h.hexdigest()
    tgt = os.path.abspath(os.path.join(cwd, target) if cwd else target)
    pin = os.path.abspath(record_as)
    try:
        same = not module and target != '-c' and tgt != pin and sha1(tgt) == sha1(pin)
    except OSError as e:
        raise Refusal(f'core.legacy.run: the copy {tgt} of {pin} cannot be read ({e}) - REFUSED, no child started')
    if not same:
        raise Refusal(f'core.legacy.run: {tgt} is not a byte-identical copy of {pin} (record_as) - REFUSED, no child '
                      f'started')
    return pin


def _fingerprints(fp_path):
    """The child's code fingerprints: one file per process of the child (sitecustomize), merged; the files removed."""
    fp = {}
    for p in [fp_path] + sorted(glob.glob(glob.escape(fp_path) + '.*')):
        try:
            with open(p) as f:
                merge_fingerprint(fp, json.load(f))
        except (OSError, ValueError):
            pass
        finally:
            try:
                os.remove(p)
            except OSError:
                pass
    return fp


def _map_lines_from(src, start):
    """The map gate's lines (core/fallback.map_lines) in this call's own output: the log ``src`` (a path) from byte
    ``start`` on - its header line - or the call's temporary file (an open file) from its start; read line by line."""
    from exopipe.phase3.core import fallback
    try:
        if isinstance(src, str):
            with open(src, 'rb') as f:
                f.seek(start)
                return fallback.map_lines(ln.decode('utf-8', 'replace') for ln in f if ln.startswith(b'NO-LUSTRE-MAP: '))
        src.seek(start)
        return fallback.map_lines(ln for ln in src if ln.startswith('NO-LUSTRE-MAP: '))
    except (OSError, ValueError):
        return []


def _tail(path, n):
    try:
        with open(path, 'rb') as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 65536))
            return '\n'.join(f.read().decode('utf-8', 'replace').splitlines()[-n:])
    except OSError:
        return ''


def _tail_file(f, n):
    try:
        f.seek(0)
        return '\n'.join(f.read().splitlines()[-n:])
    except Exception:
        return ''


def _line_with(text, needle):
    for line in reversed(text.splitlines()):
        if needle in line:
            return line.strip()[:200]
    return ''
