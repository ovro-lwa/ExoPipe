"""The production scripts serve uses in place during the refactor window (DESIGN 11.1; spec serve.md 7.2) - WHERE they are.

Every Python script is RUN through the one child runner, ``exopipe.phase3.core.legacy.run`` (refactor-chat decision 1,
2026-10-13: site interpreter, inherited P3_* cleared, parity guard, child code fingerprint in the unit record). This module
only names the scripts (resolved under ``core.env.legacy_root('exopipe_ops')``) and holds the two things core.legacy.run
does not do, each documented where it is used:
  run_shell()   the one bash script serve calls in place (snapshot_localize_tiers.sh): core.legacy.run always puts a
                Python interpreter in front of its target, so the script runs through bash with the SAME environment rules
                (runner.CHILD_ENV_CLEAR_PREFIXES cleared, runner.ENV_DEFAULTS, EXOPIPE3_SITE, the parity sitecustomize first
                on PYTHONPATH - always, as core.legacy.run: it guards a parity run's writes and installs the B-32 import wraps
                (EXOPIPE3_WRAPS) in every Python child; with neither variable set it installs nothing), and the same
                code fingerprint channel (EXOPIPE3_FINGERPRINT_OUT / _ROOTS: every Python process the script starts
                writes its main script's and legacy modules' hashes, merged into the unit's meta.legacy_code); the bash
                script itself is hashed at launch (core/record.inplace_script)
  server_env()  the environment of a long-lived server (procs.start): the same rules, without the exit-time fingerprint
                file (a server never exits normally); its code identity is recorded by the App probe child instead
A memory map of a Lustre file refused in a child (core/parity_sitecustomize/sitecustomize.py; core/fallback.py): run_shell
collects the refusal lines of its call as core.legacy.run does - the running unit refuses, whatever the script's exit
code; a server is never a unit, so server_env drops the collector's variable and the server's refusals stay in its log.
The scripts move into lib/serve/ at absorption (MOVE_PLAN 2.11), when the owning chats stop editing them.
"""
import os
import subprocess
import time

# name -> (path relative to the exopipe_ops root, where production calls it)
SCRIPTS = {
    'classify_transients': ('classify_transients.py', 'p3s3_serve_stokes.sh:79 (the review server)'),
    'jupiter_server': ('jupiter_server.py', 'the live 8800 server (no launcher)'),
    'stokes_queue': ('p3s3_stokes_queue.py', 'p3s3_serve_stokes.sh:11; sublst_serve.sh:73'),
    'merge_review_dir': ('p3s3_merge_review_dir.py', 'sublst_serve.sh:52 (sub-LST cumulative build; deep: pages owns it)'),
    'multiples_fork': ('multiples_fork.py', 'p3s3_serve_multiples.sh:136 (served <S>)'),
    'build_review_hub': ('build_review_hub.py', 'p3s3_serve_stokes.sh:84 and every serve launcher'),
    'deep_carry': ('deep_carry_judgements.py', 'deep_carry_judgements.py docstring (by hand, 2026-10-06)'),
    'snapshot_carry': ('snapshot_carry_judgements.py', 'snapshot_serve.sh:37; snapshot_rechain_batch.sh:374; '
                                                       'snapshot_forced_serve_20261007.sh:77'),
    'snapshot_gate': ('snapshot_serve_exclusion_gate.py', 'snapshot_serve.sh:26-27, 47-48'),
    'snapshot_localize': ('snapshot_localize_tiers.sh', 'snapshot_serve.sh:44-46'),
    'sublst_cumulative': ('sublst_cumulative.py', 'sublst_cumulative.sh:26'),
    'sublst_master_identity': ('sublst_master_identity.py', 'sublst_cumulative.sh:107 (right after the merge; R-GREGG-20261117-'
                                                            'TENMIN-MASTER-IDENTITY-BEFORE-RELEASE1, exopipe_ops fa669f0)'),
    'build_localizations': ('build_localizations.py', 'sublst_cumulative.sh:29'),
    'astrometry_panel': ('source_astrometry_panel.py', 'sublst_cumulative.sh:53'),
    'pages_index': ('p3t_pages_index.py', 'sublst_cumulative.sh:62-64'),
    'page_context_tenmin': ('page_context_tenmin.py', 'sublst_cumulative.sh:295-300 (after the swap; page text)'),
    'bright_source_filter': ('bright_source_filter_precompute.py', 'sublst_cumulative.sh:177-178 (the new build, before the swap); '
                                                                  'snapshot_serve.sh:184-190 (the review copy, per Stokes and cadence)'),
    'scintillation_index': ('scintillation_index.py', 'sublst_cumulative.sh:179-180 (the new build, before the swap); '
                                                      'snapshot_serve.sh:168-170 (the review copy)'),
    'page_context_snapshot': ('page_context_snapshot.py', 'snapshot_serve.sh:176-178 (the review copy, after the scintillation index; '
                                                          'page text and the n_i_epoch / n_v_epoch sliders\' frame counts)'),
    'build_detections_index': ('build_detections_index.py', 'snapshot_serve.sh:196-198 (the review copy\'s page index, before any '
                                                            'page starts)'),
    'tess_coverage': ('tess/tess_coverage.py', 'snapshot_serve.sh TESS COVERAGE step (exopipe_ops 1a9f9c8: the review copy, after the '
                                               'page context, before the bright-source filter; --epoch-from-cand-id); '
                                               'sublst_cumulative.sh:192-200 (the new build, after the filters)'),
    'frame_times_tenmin': ('tess/frame_times_tenmin.py', 'sublst_cumulative.sh:192-200 (the new build\'s window times, before '
                                                         'tess_coverage.py)'),
    'sublst_served_test': ('sublst_reserve_test_served.py', 'sublst_catalog_publish.sh:106'),
    'forced_adleo': ('test_snapshot_forced_reserve.py', 'snapshot_forced_serve_20261007.sh:68'),
    'snapshot_filter_catalog': ('snapshot_filter_catalog.py', 'snapshot_batch/comb_build_20261102.sh:52 (the combined view)'),
    'snapshot_page_figures': ('snapshot_page_figures_check.py', 'snapshot_batch/comb_build_wave_20261104.sh step 4b (exopipe_ops '
                                                                '0e05399; the combined view)'),
}


def ops_root():
    from exopipe.phase3.core.env import legacy_root
    from exopipe.phase3.core.record import Refusal
    try:
        return os.path.normpath(legacy_root('exopipe_ops'))
    except KeyError as e:
        raise Refusal(f'site file: {e} - serve calls the exopipe_ops scripts in place during the refactor window')


def clv15_root():
    from exopipe.phase3.core.env import legacy_root
    return os.path.normpath(legacy_root('clv15'))


def path(name):
    return os.path.join(ops_root(), SCRIPTS[name][0])


def interpreter(key='default'):
    from exopipe.phase3.core import legacy
    return legacy.interpreter(key)


def site_value(name, default=None):
    from exopipe.phase3.config import CFG
    return getattr(CFG.site, name, default)


def _base_env(extra=None, with_parity=True):
    """os.environ with every inherited production switch family cleared (runner.CHILD_ENV_CLEAR_PREFIXES: P3_*, P3S*,
    SUBLST_*, ... - as core.legacy.run), then ``extra`` (a value None or '' = left unset), runner.ENV_DEFAULTS,
    EXOPIPE3_SITE; the parity sitecustomize first on PYTHONPATH, always (core.legacy.run's rules: it applies the B-32 import
    wraps in every Python child of the script - the snapshot localization's build_localizations.py and astrometry panel - and
    guards a parity run's writes), EXOPIPE3_PARITY_ROOT in a parity run."""
    from exopipe.phase3.config import CFG
    clear = tuple(getattr(CFG.runner, 'CHILD_ENV_CLEAR_PREFIXES', ('P3_',)))
    env = {k: v for k, v in os.environ.items() if not k.startswith(clear)}
    for k, v in (extra or {}).items():
        if v is None or v == '':
            env.pop(k, None)
        else:
            env[k] = str(v)
    env.update(CFG.runner.ENV_DEFAULTS)
    if os.environ.get('EXOPIPE3_SITE'):
        env['EXOPIPE3_SITE'] = os.environ['EXOPIPE3_SITE']
    from exopipe.phase3.core import guard
    parts = [p for p in (env.get('PYTHONPATH') or '').split(os.pathsep) if p and p != guard.SITECUSTOMIZE_DIR]
    env['PYTHONPATH'] = os.pathsep.join([guard.SITECUSTOMIZE_DIR] + parts)     # B-32 review M1: always (was parity only)
    if with_parity and os.environ.get('EXOPIPE3_PARITY_ROOT'):
        env['EXOPIPE3_PARITY_ROOT'] = os.environ['EXOPIPE3_PARITY_ROOT']
    return env


def server_env(extra):
    from exopipe.phase3.core import fallback
    env = _base_env(extra)
    env.pop(fallback.MAP_ENV, None)     # a server is never a unit: its refused maps stay in its own log (module docstring)
    return env


def run_shell(name, args, env=None, cwd=None, timeout=None, log=None, unit=None):
    """bash <ops>/<script> args (see the module docstring). Returns (rc, combined output). A map of a Lustre file refused
    in any of its children is recorded as a sticky refusal (core/fallback.py): the running unit refuses."""
    import tempfile
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import fallback, legacy
    from exopipe.phase3.core.record import inplace_script
    argv = ['bash', inplace_script(path(name))] + [str(a) for a in args]     # its hash at launch: the run's records name it
    to = timeout or CFG.serve.LEGACY_TIMEOUT_S
    t0 = time.time()
    child = _base_env(env)
    out = ''
    fp, fp_path = {}, None
    mr_path = fallback.map_log_new()
    child[fallback.MAP_ENV] = mr_path
    # the code fingerprint channel of core.legacy.run: every Python process the script starts (sitecustomize) writes the
    # hashes of its main script and of its modules under the legacy roots to <fp_path>.<pid>; merged into the unit's
    # meta.legacy_code below (build_localizations.py, source_astrometry_panel.py, ...: the localize unit's outputs)
    child['EXOPIPE3_FINGERPRINT_ROOTS'] = os.pathsep.join(CFG.site.LEGACY_CODE_ROOTS)
    try:
        fp_fd, fp_path = tempfile.mkstemp(prefix='exopipe3_fp_', suffix='.json')
        os.close(fp_fd)
        child['EXOPIPE3_FINGERPRINT_OUT'] = fp_path
        try:
            p = subprocess.run(argv, cwd=cwd or ops_root(), env=child, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, timeout=to)
            out, rc = p.stdout.decode('utf-8', 'replace'), p.returncode
        except subprocess.TimeoutExpired as e:
            out, rc = (e.stdout or b'').decode('utf-8', 'replace') + f'\nTIMEOUT after {to} s', 124
    finally:
        fallback.map_collect(mr_path, out.splitlines())   # the call's file + the gate's lines in its output; removed
        if fp_path:
            fp = legacy._fingerprints(fp_path)          # every process's file, merged ('mixed:' on disagreement); removed
    if log:
        with open(log, 'a') as f:
            f.write(out if out.endswith('\n') or not out else out + '\n')
    if unit is not None:
        unit.meta.setdefault('legacy_calls', []).append({'argv': argv, 'rc': rc, 'wall_s': round(time.time() - t0, 1),
                                                         'log': log})
        legacy.merge_fingerprint(unit.meta.setdefault('legacy_code', {}), fp)
    return rc, out


def last_line(text):
    lines = [l for l in (text or '').strip().splitlines() if l.strip()]
    return lines[-1] if lines else ''


def run(name, args=(), python='default', env=None, cwd=None, log=None, unit=None, timeout=None, **kw):
    """core.legacy.run on the named script, cwd the exopipe_ops root (as every serve launcher), timeout
    serve.LEGACY_TIMEOUT_S. Returns the LegacyResult (rc, tail, ok, refused, reason)."""
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import legacy
    clean = {k: v for k, v in (env or {}).items() if v not in (None, '')}
    return legacy.run(path(name), args, python=python, env=clean, cwd=cwd or ops_root(), log=log, unit=unit,
                      timeout=timeout or CFG.serve.LEGACY_TIMEOUT_S, **kw)


def run_through(runner, name, args=(), python='default', env=None, cwd=None, log=None, unit=None, timeout=None, **kw):
    """core.legacy.run on the branch RUNNER ``runner`` - a self-contained file of lib/*/wraps/ that runs the named production
    script as its own __main__ with one stated change (e.g. lib/catalog/wraps/sublst_rejudge_per_lst.py) - with argv
    [runner, <the script's path>, *args], cwd and timeout as run(). The production script is hashed into this process's
    code fingerprint (core.record.inplace_script), since the child's main script is the runner. Returns the LegacyResult."""
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import legacy
    from exopipe.phase3.core.record import inplace_script
    script = inplace_script(path(name))
    clean = {k: v for k, v in (env or {}).items() if v not in (None, '')}
    return legacy.run(runner, [script] + list(args), python=python, env=clean, cwd=cwd or ops_root(), log=log, unit=unit,
                      timeout=timeout or CFG.serve.LEGACY_TIMEOUT_S, **kw)
