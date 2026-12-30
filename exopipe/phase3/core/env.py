"""Process environment defaults applied by `exopipe3` BEFORE anything imports numpy (no imports here).

NUMPY_MADVISE_HUGEPAGE=0: numpy asks for transparent hugepages on large arrays; on nodes with fragmented memory every
such page fault stalls in kernel compaction - one 5.5-Mpixel array step took 14.3 s with the request and 0.09 s
without on lwacalim07 (2026-10-04, ledger FINDING-LWACALIM07-NUMPY-HUGEPAGE-COMPACTION-STALL); arithmetic unchanged.
Thread caps are NOT set by default (they can change floating-point reduction order); use a step's --threads N.
"""
import os

ENV_DEFAULTS = {'NUMPY_MADVISE_HUGEPAGE': '0'}
# umask of every ExoPipe process (its children inherit it): files 664, directories 775 - group-writable, so outputs written as
# user pipeline stay modifiable by the group that shares them with gh's chats. A login shell gives pipeline 0002, a batch job's
# non-login shell 0022 (checked 2026-11-17; plan/CUTOVER_READINESS.md, run-as-pipeline audit). Files a step makes read-only
# (pins, code worktrees) are chmod'ed explicitly and are not affected.
UMASK = 0o002


def apply(threads=None):
    os.umask(UMASK)
    for k, v in ENV_DEFAULTS.items():
        os.environ.setdefault(k, v)
    if threads:
        for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
            os.environ[k] = str(threads)


def parse_cores(text):
    """The set of core numbers in a core list '0-23,28-39' (the form of node_free_cores.sh, taskset and --cores); blank
    parts are skipped. One parser for cli._pin, lib/jupiter/common.pin_free_cores and core/driver.stage_cores."""
    cpus = set()
    for part in (text or '').strip().split(','):
        if part.strip():
            a, _, b = part.strip().partition('-')
            cpus.update(range(int(a), int(b or a) + 1))
    return cpus


def cores_text(cpus):
    """A core list '0-23,28-39' of a set of core numbers (the inverse of parse_cores)."""
    runs = []
    for c in sorted(cpus):
        if runs and c == runs[-1][1] + 1:
            runs[-1][1] = c
        else:
            runs.append([c, c])
    return ','.join(f'{a}-{b}' if b > a else f'{a}' for a, b in runs)


def trust_code_roots(roots):
    """git refuses a repository that another user owns ('detected dubious ownership'): user pipeline runs the code trees of gh, and
    without their commits no product could name its version (core/record.check_code_identity). Each tree of ``roots`` with another
    owner is named to git as a safe.directory, in the environment (GIT_CONFIG_COUNT), so for this process and the programs it
    starts and no other. A tree that is not in ``roots`` is refused as before; nothing changes for a user who owns them all."""
    n = int(os.environ.get('GIT_CONFIG_COUNT') or 0)
    have = {os.environ.get(f'GIT_CONFIG_VALUE_{i}') for i in range(n) if os.environ.get(f'GIT_CONFIG_KEY_{i}') == 'safe.directory'}
    for root in roots:
        try:
            owners = {os.stat(p).st_uid for p in (root, os.path.join(root, '.git'))}
        except OSError:
            continue                    # not there, or no checkout: the check of the code trees names it
        for p in (root.rstrip('/'), os.path.realpath(root)):
            if owners != {os.geteuid()} and p not in have:
                os.environ.update({f'GIT_CONFIG_KEY_{n}': 'safe.directory', f'GIT_CONFIG_VALUE_{n}': p, 'GIT_CONFIG_COUNT': str(n + 1)})
                have.add(p); n += 1


def legacy():
    """Refactor window (DESIGN 11.1): let clv15 / exopipe_ops modules be called in place. Appends the site file's
    LEGACY_CODE_ROOTS to sys.path (after the package, so nothing in them shadows it) and installs the import finder that
    maps pre-refactor dotted names (exopipe.phase3.coadd_full_pipeline, ...) to their new modules without any file at
    the old paths (core/_shim.py), and the guard that refuses to import a Run_P3S4 -> Run_P3S5 patch module (B-01 b,
    core/legacy.PATCH_NAME: a plain import or importlib.import_module of p3s5_patch_cell, p3s5_repatch_epochgate, ...).
    git answers in these trees for a user who does not own them (trust_code_roots). Idempotent."""
    import sys
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import _shim, legacy as _legacy
    trust_code_roots(CFG.site.LEGACY_CODE_ROOTS)
    for root in CFG.site.LEGACY_CODE_ROOTS:
        if root not in sys.path:
            sys.path.append(root)
    _shim.install_legacy_finder()
    _legacy.install_patch_import_guard()


def legacy_root(name):
    """The site's legacy code root named 'clv15' or 'exopipe_ops' (refactor window only)."""
    from exopipe.phase3.config import CFG
    for r in CFG.site.LEGACY_CODE_ROOTS:
        if r.rstrip('/').endswith('/' + name):
            return r
    raise KeyError(f'no legacy code root {name!r} in the site file LEGACY_CODE_ROOTS')


def host():
    """This host's short name (lwacalim07), the key of every per-host site table."""
    import socket
    return socket.gethostname().split('.')[0]


def node_local_holder(path):
    """The host whose site NODE_LOCAL_ROOTS hold ``path`` (None: shared storage, readable from every node)."""
    from exopipe.phase3.config import CFG
    p = os.path.abspath(path)
    for h, roots in (CFG.site.NODE_LOCAL_ROOTS or {}).items():
        if any(p == r.rstrip('/') or p.startswith(r.rstrip('/') + '/') for r in roots):
            return h
    return None


def readable_here(path):
    """False when ``path`` is node-local to ANOTHER host: the same path here is a different disk (or absent)."""
    h = node_local_holder(path)
    return h is None or h == host()
