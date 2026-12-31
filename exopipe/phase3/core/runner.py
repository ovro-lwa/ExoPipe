"""The multi-node runner behind `exopipe3 run` - one implementation for every fleet, queue and driver.

A JOB runs one step (or a CHAIN of steps) over a list of ITEMS (cells, LSTs, frame batches) on a set of nodes. Its
record lives in ``CFG.runner.JOBS_ROOT/<job>/`` (a handful of files per item, on Lustre):

    job.json              id, step argv template, nodes and lanes, --after, --retry, state, created, launch host;
                          forward_argv / overrides (the --set, --config, --ruling-for, --parity, --injected given to
                          `run submit`, forwarded into every step command); chain + chain_steps (a chain job); code_commit +
                          code_root (a --code job)
    items.txt             the items in run order (rewritten by `run reorder`)
    items/<item>.json     per item: status (queued|running|done|refused|no-input|error|failed|cells-refused), host,
                          pid, rc, attempts, started, finished, log path; code_commit (--code); steps (chain: one entry
                          per step run, with its own status, rc, started, finished, units {status: count} and, for a
                          step that went on past refused cells, refused_cells); refused_cells + summary (chain: every
                          cell refusal of the item, and its one-line outcome); chain_status + finally (a chain with
                          closing steps: the chain's outcome, and one entry per closing step)
    claims/<item>/        atomic claim (mkdir) by the worker that runs the item
    logs/<item>.log       the step's stdout/stderr for that item (every step of a chain, in order)
    HOLD                  present = workers take no new items (running items finish)
    DRAIN.<host>          present = workers on <host> exit after their current item

Workers are started with ssh on each node (``nohup setsid``), so a job survives the session that launched it. Each
item runs as ``python -m exopipe.phase3 <step> ... `` with the item substituted for ``{item}`` (or appended as
``--cells <item>``), pinned to the node's recorder-free cores (``--cores auto`` read at every launch). An item's status
is the step's exit code: 0 done, 2 refused, 3 no-input, other error; an error is retried up to --retry times.
``--after JOB`` waits until that job's record is finished (every item in a terminal state) - never on log text,
process names or pids.

Chains (``run submit --chain NAME``; ``CFG.runner.CHAINS``): one worker runs every step of an item in order on its
node; a step that ends no-input (exit 3: nothing to do for this item) is recorded and the chain goes on; the item stops
at its first refused (2) or error exit, and its status is that step's. An item where every step had no input ends
no-input. Gate R-ROOTS (the roots of ``CFG.runner.CHAIN_REQUIRED_ROOTS[NAME]``, resolved at submit with the job's
forwarded --config/--set): a submit whose --nodes has no node that can read them refuses; a worker on a node that cannot
(a root not a directory there, or node-local to another host in the site file's NODE_LOCAL_ROOTS) claims nothing and
exits with a worker record (``workers/``: refused, or error when the check itself raised); when every lane has such a
record, the supervisor ends the unfinished items (refused, naming each lane's reason) and runs their closing steps. A
retried chain item runs every step that did not end done again and keeps the steps that ended done, except that every
step after a step that ended cells-refused (CELL_REFUSAL_CHAINS, below) runs again, and a done step of
``CFG.runner.RETRY_RERUN_DONE`` (forced, pages, serve, archive push: they rebuild from the state as it stands) runs again
after any step that does (``rerun_steps``; a later entry stays in the record, set 'queued', until replaced).
``run retry --code COMMIT`` re-pins the job first (``repin_code``). Closing
steps (``CFG.runner.CHAIN_FINALLY[NAME]``, e.g. the hour's peel measurements and its
email): run for every item once its chain has ended in a terminal status - done, refused, no-input, failed or
cells-refused, not when it is queued for a retry - with the item's record path for ``{record}``; the record then holds
``chain_status``, ``refused_cells``, ``summary`` and the steps so far. Their exit codes are recorded under ``finally``
and never change the item's status.

Cell refusals (``CFG.runner.CELL_REFUSAL_CHAINS``, the per-hour chain 'epoch': an item holds every cell of an hour). Each
chain step gets an inherited file descriptor in ``EXOPIPE3_STEP_OUTCOME_FD``; the step (cli.main) writes its outcome
there as JSON at its end (``step_outcome``: exit code, the exit its units give, the refusal before any unit, refusals
outside the units, and every unit's name, status, reason, cell and subband). A step's exit 2 is a CELL refusal when the
exit its units give (Run.exit_code) is that 2, no refusal was made before or outside a unit, and the refused units each
name their cell (``cell_refusals``). In a chain of CELL_REFUSAL_CHAINS the step is then recorded 'cells-refused' with one
entry per refused unit (cell, subband when the unit names one, unit, refusal code, reason) and the chain goes on: the
hour's other cells continue through the later steps. Every later step gets the item's refused (cell, subband) pairs in
``record.UPSTREAM_ENV`` (a refusal by the admission steps reaches no 10-second, 1-minute or 10-minute step: ``upstream_of``).
Each per-cell unit loop calls the guard ``run.upstream_refused(name, **meta)`` before it opens
a unit: a unit of a refused cell (of that subband, or of the whole cell) is recorded refused, code UPSTREAM-REFUSED
naming the step that refused it, and never opened; a refused cell's unit opened without the guard refuses the whole
step (core/record.py). Units of many cells (a shard, a run-wide stage) are not covered. Any other exit 2 (a refusal before or outside the units, a refused unit without a
cell, no outcome handed back - e.g. a --code commit older than this protocol) and every error stop the item as before.
An item that ran to its end with cell refusals ends 'cells-refused', never done; its ``summary`` reads "COMPLETE with N
refused cells (<cell>: <step> [<refusal code>], ...)" (``chain_outcome``: each cell once), and ``refused_by_cell`` holds
the same per-cell list for the hour's email. A job submitted with --after takes the refused cells of the upstream job's
items through the same exclusion (``carry_refused_cells``), and with after_ok an upstream item that ended
'cells-refused' counts as finished well (``AFTER_OK``).

Steps not yet allowed to write production (``CFG.runner.NOT_ALLOWED_CHAINS``, the per-hour chain 'epoch'): before the
cutover each per-hour step may write production only once its key enters paths.PRODUCTION_WRITES_ALLOWED (Gregg
2026-12-14: each step "once its check passes"), so the steps of a tier go live one tier at a time. A step that cli.main
refuses at its --out guard for that reason alone (cli._guard_out: --out under a production root that the allowance does
not open to the step's key; nothing opened, no unit) hands back ``not_allowed_outcome``; the runner records the step
'not-allowed' with its key, --out and root, and the chain goes on with the next step. Every other refusal stops the item
as before, and a later step that needs the skipped step's products refuses or ends no-input by its own gates. An item that
ran to its end with such a step ends 'not-allowed', never done: its ``summary`` reads "PARTIAL: N of M steps not allowed
to write production yet (<step> [<key>], ...)"; it is not a good end for --after (``AFTER_OK``) or for the release of the
hour's raw data (driver.retention_subbands). A retry runs its not-allowed steps and every later step that did not end
done, and the RETRY_RERUN_DONE steps after them; the other steps that ended done keep their products (``rerun_steps``). The allowance is code: a retry once a key has
entered runs with ``--code`` of a commit that holds it (``repin_code``).

Pinned code (``run submit --code COMMIT``): ``ensure_code_worktree`` makes ONE read-only ``git worktree add --detach``
of the commit under ``CFG.runner.CODE_WORKTREES_ROOT/<sha>`` (reused by every later job of that commit) and every step
process of the job runs from it (cwd and PYTHONPATH). The supervisor and worker loops run from the tree that submitted
the job, so the job record format is the submitting runner's; the step code is the commit's. Legacy code roots of the
site file (clv15, exopipe_ops) are still imported in place. To delete a code worktree: ``chmod -R u+w <path> && git -C
<repo> worktree remove <path>``.
"""
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import tempfile
import time

from exopipe.phase3.core import outside_code
from exopipe.phase3.core.record import UPSTREAM_ENV
import threading
from concurrent.futures import ThreadPoolExecutor

# Set by the CLI's SIGTERM handler BEFORE it ends the step's children (cli._sigterm_interrupts; cleared when the handler is
# installed): from then on no UnitPool unit starts, and no thread but the main one starts a child (refuse_if_interrupted).
STEP_INTERRUPTED = threading.Event()


class StepInterrupted(KeyboardInterrupt):
    """Raised in a unit thread once the step was interrupted (STEP_INTERRUPTED): a unit not started, a child not launched.
    A KeyboardInterrupt: a unit's record ends 'interrupted' (record.py), and the steps' `except Exception` loops let it pass
    (an ordinary exception would be printed or recorded as the unit's error and the loop would go on)."""


def refuse_if_interrupted(what):
    """Raises StepInterrupted when the step was interrupted and this is not the main thread: called by core.legacy.run just
    before it starts its child, so a unit that was before its child at the SIGTERM (waiting for a lease, preparing its
    inputs) does not start one after the handler has ended the step's children (the handler stops when it finds none
    live, and a child started later would run to its end while the pool's exit waits). The main thread is exempt: once
    Terminated was raised there it runs the rollbacks, which may start children. Left open: a thread past this check and
    not yet forked when the handler sets the flag (microseconds; the handler's second pass after the rollbacks ends it)."""
    if STEP_INTERRUPTED.is_set() and threading.current_thread() is not threading.main_thread():
        raise StepInterrupted(f'the step was interrupted (SIGTERM): {what} not started')


class UnitPool(ThreadPoolExecutor):
    """The thread pool of a step's units (each thread waits on its unit's child processes): a unit not yet started when the
    step is interrupted never starts. On lwacalim07, 2026-12-14, ONE SIGTERM to `search --tier sublst --workers 2` ended
    the running unit's engine child, the unit was recorded as an error, and its thread STARTED THE NEXT UNIT with a new
    engine child; only a second SIGTERM stopped the step, and that engine was left running. The cause: while the SIGTERM
    handler ends the step's children, before it raises Terminated (cli._sigterm_interrupts), a worker thread whose child it
    ended takes the next queued unit. Here every unit checks STEP_INTERRUPTED, which the handler sets first, before it
    starts; a unit skipped so raises StepInterrupted and runs none of its code. Also: on Python 3.8 the exit of a
    ``with ThreadPoolExecutor(...)`` block waits for EVERY queued item whatever the exception (shutdown(cancel_futures=True)
    is 3.9's; ``map`` cancels its own queued items when the exception passes through its iterator, a submit loop does
    not): an exception leaving the block cancels every unit not yet started, and one a thread takes meanwhile does not
    start, so the exit waits only for the running ones. A running unit that had not yet started its child at the SIGTERM
    is stopped at the launch (refuse_if_interrupted, in core.legacy.run). tests/test_unit_pool.py"""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._unit_futures = []
        self._unit_stop = False

    def submit(self, fn, *a, **k):      # ThreadPoolExecutor.map submits through self.submit: its items are units too
        def unit(*a, **k):
            if self._unit_stop or STEP_INTERRUPTED.is_set():
                raise StepInterrupted('the step was interrupted before this unit started')
            return fn(*a, **k)
        f = super().submit(unit, *a, **k)
        self._unit_futures.append(f)
        return f

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            self._unit_stop = True
            for f in self._unit_futures:
                f.cancel()              # False (and no effect) for a unit already running or done
        return super().__exit__(exc_type, exc, tb)


CELLS_REFUSED = 'cells-refused'         # a chain item (or step) that went on past refused cells: complete with refusals, not done
# a chain step refused ONLY because it may not yet write production (cli._guard_out: its --out is under a production root and
# paths.PRODUCTION_WRITES_ALLOWED does not open it to the step's key), in a chain of runner.NOT_ALLOWED_CHAINS: recorded and
# the chain goes on. An item with such a step ends 'not-allowed' when it reaches its end: never done, not a good end for
# --after (AFTER_OK) or for retention (driver.retention_subbands); a retry runs its not-allowed steps again (rerun_steps).
NOT_ALLOWED = 'not-allowed'
TERMINAL = ('done', 'refused', 'no-input', 'failed', CELLS_REFUSED, NOT_ALLOWED)
# --after with after_ok (run update): the upstream job's items must all end in one of these. 'cells-refused' is one: its
# refused cells carry over to the dependent job through the same exclusion (carry_refused_cells, record.UPSTREAM_ENV)
AFTER_OK = ('done', 'no-input', CELLS_REFUSED)
ITEM_CELL_RE = re.compile(r'^(?P<lst>\d\dh)_(?P<scope>\S+)$')   # an <LST>_<scope> item: {item_lst} / {item_scope} (run update)
RC_STATUS = {0: 'done', 2: 'refused', 3: 'no-input'}
_CLOSING_STOP_S = 60.0        # s to end after SIGTERM, then after SIGKILL (_end_closing_step); a step needs up to 10 s for its
#                               descendants alone (cli._CHILD_TERM_S + _CHILD_KILL_S)
OUTCOME_FD_ENV = 'EXOPIPE3_STEP_OUTCOME_FD'   # the descriptor a chain step writes its outcome to (step_outcome / hand_outcome)
OUTCOME_PROTOCOL = 1
REASON_CHARS = 600                      # a refused cell's reason kept in the item record (the step's unit record holds all of it)


def _cfg():
    from exopipe.phase3.config import CFG
    return CFG


def _pkg_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def jobs_root():
    return _cfg().runner.JOBS_ROOT


def job_dir(job):
    return os.path.join(jobs_root(), job)


def _wjson(path, obj):
    from exopipe.phase3.core.record import atomic_write_json
    atomic_write_json(path, obj)


def _rjson(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _safe(item):
    return item.replace('/', '_')


def load_job(job):
    j = _rjson(os.path.join(job_dir(job), 'job.json'))
    if j is None:
        raise SystemExit(f'no such job {job!r} under {jobs_root()}')
    return j


def items(job):
    with open(os.path.join(job_dir(job), 'items.txt')) as f:
        return [l.strip() for l in f if l.strip()]


def item_state(job, item):
    return _rjson(os.path.join(job_dir(job), 'items', f'{_safe(item)}.json'), {'status': 'queued', 'attempts': 0})


def job_items(job, status):
    """Items of JOB with the given status (used by the item grammar 'JOB:STATUS')."""
    return [it for it in items(job) if item_state(job, it).get('status') == status]


def job_state(job):
    sts = [item_state(job, it).get('status', 'queued') for it in items(job)]
    by = {}
    for s in sts:
        by[s] = by.get(s, 0) + 1
    if os.path.exists(os.path.join(job_dir(job), 'HOLD')):
        state = 'held'
    elif sts and all(s in TERMINAL for s in sts):
        state = 'finished'
    elif 'running' in sts:
        state = 'running'
    else:
        state = 'queued'
    return state, by


def parse_nodes(spec):
    """'lwacalim09:8,lwacalim07:2' or a site pool name ('deep') -> [(host, lanes)]."""
    cfg = _cfg()
    out = []
    for tok in spec.split(','):
        tok = tok.strip()
        if not tok:
            continue
        if tok in cfg.site.NODE_POOLS:
            for h in cfg.site.NODE_POOLS[tok]:
                out.append(tuple(h) if isinstance(h, (list, tuple)) else (h, 1))
            continue
        host, _, lanes = tok.partition(':')
        out.append((host, int(lanes or 1)))
    if not out:
        raise SystemExit('give --nodes host:lanes[,host:lanes] or a site pool name')
    return out


# ---------------------------------------------------------------------------------------------------------------------
# pinned code: read-only git worktrees of a commit (run submit --code COMMIT)
# ---------------------------------------------------------------------------------------------------------------------

def code_repo():
    """The repository `--code` commits come from (runner.CODE_REPO, default the repository this package runs from)."""
    return _cfg().runner.CODE_REPO or _pkg_root()


def _git(repo, *args, timeout=600):
    return subprocess.run(['git', '-C', repo] + list(args), capture_output=True, text=True, timeout=timeout)


def _is_code_worktree(path, sha):
    if not os.path.isdir(path):
        return False
    r = _git(path, 'rev-parse', 'HEAD', timeout=60)
    return r.returncode == 0 and r.stdout.strip() == sha


def _make_read_only(path):
    for dp, dn, fn in os.walk(path, topdown=False):
        for x in fn + dn:
            p = os.path.join(dp, x)
            if not os.path.islink(p):
                os.chmod(p, os.stat(p).st_mode & ~0o222)
    os.chmod(path, os.stat(path).st_mode & ~0o222)


def ensure_code_worktree(commit, repo=None, root=None, python=None, wait_s=900):
    """(sha, path, created): a read-only ``git worktree add --detach`` of ``commit`` under ``root``/<full sha>, made
    once per commit (an existing worktree of that sha is reused; concurrent submits serialise on <path>.lock). The
    sources are byte-compiled with ``python`` before the tree is made read-only."""
    cfg = _cfg()
    repo = repo or code_repo()
    root = root or cfg.runner.CODE_WORKTREES_ROOT
    r = _git(repo, 'rev-parse', '--verify', '--quiet', f'{commit}^{{commit}}', timeout=60)
    sha = r.stdout.strip()
    if r.returncode != 0 or len(sha) != 40:
        raise SystemExit(f'refused: --code {commit}: not a commit of {repo}')
    path = os.path.join(root, sha)
    if _is_code_worktree(path, sha):
        return sha, path, False
    os.makedirs(root, exist_ok=True)
    lock = path + '.lock'
    t0 = time.time()
    while True:
        try:
            os.mkdir(lock)
            break
        except FileExistsError:
            if time.time() - t0 > wait_s:
                raise SystemExit(f'refused: {lock} held for more than {wait_s} s (another submit is creating the '
                                 f'worktree, or a stale lock: remove it by hand)')
            time.sleep(2)
    try:
        if _is_code_worktree(path, sha):
            return sha, path, False
        if os.path.exists(path):
            raise SystemExit(f'refused: {path} exists but is not a worktree of {sha}; remove it by hand')
        r = _git(repo, 'worktree', 'add', '--detach', path, sha)
        if r.returncode != 0:
            raise SystemExit(f'refused: git worktree add {path} {sha} failed: {r.stderr.strip()[-400:]}')
        subprocess.run([python or sys.executable, '-m', 'compileall', '-q', path], capture_output=True, timeout=1800)
        _make_read_only(path)
    finally:
        os.rmdir(lock)
    return sha, path, True


# ---------------------------------------------------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------------------------------------------------

def chain_steps(name):
    """The step argv templates of the chain ``name`` (runner.CHAINS; each a command-line string or an argv list)."""
    chains = _cfg().runner.CHAINS
    if name not in chains:
        raise SystemExit(f'refused: no chain {name!r} in runner.CHAINS (chains: {", ".join(sorted(chains)) or "none"})')
    steps = [shlex.split(s) if isinstance(s, str) else list(s) for s in chains[name]]
    if not steps or not all(steps):
        raise SystemExit(f'refused: chain {name!r} has an empty step')
    return steps


def chain_finally(name):
    """The closing step templates of the chain ``name`` (runner.CHAIN_FINALLY; none for most chains)."""
    fin = (getattr(_cfg().runner, 'CHAIN_FINALLY', None) or {}).get(name) or []
    steps = [shlex.split(s) if isinstance(s, str) else list(s) for s in fin]
    if not all(steps):
        raise SystemExit(f'refused: chain {name!r} has an empty closing step')
    return steps


def _forwarded_overrides(forward):
    """[(dotted key, value text, source)] of the overrides a step applies from the job's forwarded argv, in the order
    cli.py applies them: the --config file's lines first, then each --set."""
    ov, out = _overrides_of(forward), []
    if ov['config']:
        try:
            lines = open(ov['config']).read().splitlines()
        except OSError as e:
            raise SystemExit(f'refused: the forwarded --config {ov["config"]} cannot be read ({e})')
        for n, line in enumerate(lines, 1):
            line = line.split('#', 1)[0].strip()
            if '=' in line:
                k, v = line.split('=', 1)
                out.append((k.strip(), v.strip(), f'{ov["config"]}:{n}'))
    for it in ov['set']:
        if '=' in it:
            k, v = it.split('=', 1)
            out.append((k.strip(), v.strip(), '--set'))
    return out


def chain_roots(name, forward=()):
    """[[config name, path]] of the roots the steps of the chain ``name`` read that must be directories on the node running
    an item (runner.CHAIN_REQUIRED_ROOTS: 'section.KEY' or 'section.KEY.dict_key' config names), resolved once at submit as
    the steps resolve them: the config value with the job's forwarded --config and --set overrides of that name (a whole
    value or its entry; the last one wins), never changing this process's config. An unknown name, an override that does
    not parse, or a value that is not an absolute path refuses the submit."""
    from exopipe.phase3.config import _coerce, _parse_key
    cfg = _cfg()
    ovs = []
    for k, text, src in _forwarded_overrides(forward):
        try:
            ovs.append((_parse_key(k), k, text, src))
        except KeyError:
            continue                          # not a config key: the step itself refuses it
    out = []
    for ref in (getattr(cfg.runner, 'CHAIN_REQUIRED_ROOTS', None) or {}).get(name) or ():
        sec, key, *sub = ref.split('.')

        def at(v, toks):
            for t in toks:
                v = v[t]
            return v
        try:
            base = getattr(getattr(cfg, sec), key)
            v = at(base, sub)
        except (AttributeError, KeyError, TypeError):
            raise SystemExit(f'refused: runner.CHAIN_REQUIRED_ROOTS[{name!r}] names {ref!r}, which is not a config value')
        for (s2, k2, path), dotted, text, src in ovs:
            n = len(path)
            if (s2, k2) != (sec, key) or n > len(sub) or path != [[t] for t in sub[:n]]:
                continue
            try:
                v = at(_coerce(text, at(base, sub[:n])), sub[n:])
            except (ValueError, SyntaxError, KeyError, TypeError) as e:
                raise SystemExit(f'refused: the forwarded override {dotted}={text} ({src}) of {ref} does not resolve: {e}')
        if not isinstance(v, str) or not os.path.isabs(v):
            raise SystemExit(f'refused: runner.CHAIN_REQUIRED_ROOTS[{name!r}] {ref!r} = {v!r} is not an absolute path')
        out.append([ref, v])
    return out


def missing_roots(roots, host=None):
    """Gate R-ROOTS: [(config name, path, why)] of the required roots (chain_roots) that ``host`` (default this host)
    cannot read - a root the site file's NODE_LOCAL_ROOTS give to another host (the same path there is another disk, or
    absent), or, on this host, a path that is not a directory (a disk not mounted). Another host's mounts are not seen
    from here: only the site file decides for it. Hosts come from the site file only."""
    from exopipe.phase3.core import env as E
    me = E.host()
    host = me if host in (None, 'localhost') else host.split('.')[0]
    bad = []
    for ref, p in roots:
        h = E.node_local_holder(p)
        if h is not None and h != host:
            bad.append((ref, p, f'node-local to {h} (site NODE_LOCAL_ROOTS)'))
        elif host == me and not os.path.isdir(p):
            bad.append((ref, p, 'not a directory on this host (not mounted)' + (f'; the site file gives it to {h}' if h else '')))
    return bad


def _overrides_of(forward):
    out = {'set': [], 'config': None, 'ruling_for': [], 'parity': False, 'injected': False}
    i = 0
    while i < len(forward):
        a = forward[i]
        if a in ('--set', '--ruling-for') and i + 1 < len(forward):
            out['set' if a == '--set' else 'ruling_for'].append(forward[i + 1])
            i += 2
            continue
        if a == '--config' and i + 1 < len(forward):
            out['config'] = forward[i + 1]
            try:
                import hashlib
                out['config_sha1'] = hashlib.sha1(open(forward[i + 1], 'rb').read()).hexdigest()
            except OSError:
                out['config_sha1'] = None
            i += 2
            continue
        if a == '--parity':
            out['parity'] = True
        if a == '--injected':
            out['injected'] = True
        i += 1
    return out


def submit(name, step_argv, item_list, nodes, after=None, retry=0, gpu=False, python=None, start=True, chain=None,
           forward=(), code=None, after_ok=False):
    """Create a job record and (unless start=False) launch its supervisor in the background.

    chain:   a runner.CHAINS name: every item runs through its steps in order (step_argv must then be empty).
    forward: argv tokens added to every step command (`run submit --set/--config/--ruling-for/--parity/--injected`).
    code:    a commit: step processes run from its read-only worktree (``ensure_code_worktree``).
    after_ok: with ``after``, run only when every item of that job ended in AFTER_OK; otherwise every item of this job is
             refused without running (so a failure upstream stops a `run update` plan at that point, and the refusal
             passes down the chain of --after jobs)."""
    cfg = _cfg()
    if chain and step_argv:
        raise SystemExit('refused: give either --chain NAME or a step command after --, not both')
    steps = chain_steps(chain) if chain else None
    if gpu:
        bad = [h for h, _ in nodes if h not in cfg.site.GPU_HOSTS]
        if bad:
            raise SystemExit(f'refused: --gpu but {bad} are not GPU hosts in the site file (GPU_HOSTS)')
    roots = chain_roots(chain, forward) if chain else None
    if roots:
        # gate R-ROOTS at submit: a node list with no node that can read the chain's roots refuses (a node without them
        # among others only runs no item: its workers refuse, see worker)
        cant = {h: missing_roots(roots, h) for h, _ in nodes}
        if all(cant.values()):
            raise SystemExit(f'refused (R-ROOTS): no node of --nodes can read the roots the chain {chain} reads: '
                             + '; '.join(f'{h}: ' + ', '.join(f'{ref} = {p} ({why})' for ref, p, why in m)
                                         for h, m in cant.items()))
    python = python or sys.executable
    code_commit = code_root = None
    if code:
        code_commit, code_root, _ = ensure_code_worktree(code, python=python)
    stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    label = name or chain or step_argv[0]
    job = f'{stamp}_{label}'
    d = job_dir(job)
    os.makedirs(os.path.join(d, 'items'))
    os.makedirs(os.path.join(d, 'claims'))
    os.makedirs(os.path.join(d, 'logs'))
    with open(os.path.join(d, 'items.txt'), 'w') as f:
        f.write(''.join(f'{it}\n' for it in item_list))
    forward = list(forward or ())
    j = {'id': job, 'step_argv': list(step_argv) if not chain else [f'chain:{chain}'],
         'nodes': [list(n) for n in nodes], 'after': after, 'after_ok': bool(after_ok),
         'retry': int(retry), 'gpu': bool(gpu), 'created': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
         'launch_host': socket.gethostname(), 'python': python, 'pkg_root': _pkg_root(),
         'site_file': os.environ.get('EXOPIPE3_SITE', ''), 'n_items': len(item_list), 'jobs_root': jobs_root(),
         'forward_argv': forward, 'overrides': _overrides_of(forward),
         'chain': chain, 'chain_steps': steps, 'chain_finally': chain_finally(chain) if chain else None,
         'chain_roots': roots,                # gate R-ROOTS on the node of each worker (with the forwarded overrides)
         # fixed at submit, as the steps are: a step's refusal of some cells is recorded per cell and the chain goes on
         'cell_refusals': bool(chain) and chain in (getattr(cfg.runner, 'CELL_REFUSAL_CHAINS', None) or ()),
         # fixed at submit: a step not yet allowed to write production is recorded 'not-allowed' and the chain goes on
         'not_allowed_goes_on': bool(chain) and chain in (getattr(cfg.runner, 'NOT_ALLOWED_CHAINS', None) or ()),
         # fixed at submit: the steps that end done whatever the hour added, run again by a retry (rerun_steps)
         'retry_rerun_done': list((getattr(cfg.runner, 'RETRY_RERUN_DONE', None) or {}).get(chain) or ()) if chain else [],
         'code_commit': code_commit, 'code_root': code_root, 'code_repo': code_repo() if code else None}
    _wjson(os.path.join(d, 'job.json'), j)
    if start:
        start_supervisor(job)
    return job


def start_supervisor(job):
    """Launch the job's supervisor in the background (it starts the workers on every node)."""
    j = load_job(job)
    log = os.path.join(job_dir(job), 'supervisor.log')
    cmd = [j['python'], '-m', 'exopipe.phase3', 'run', 'supervise', job, '--cores', 'none'] + _root_set(j)
    subprocess.Popen(cmd, stdout=open(log, 'a'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                     cwd=j['pkg_root'], start_new_session=True, env=_child_env(j))


def _child_env(j, root=None):
    """Environment of a process the runner starts. ``root`` (a --code worktree) replaces the package root on
    PYTHONPATH, so the step imports the pinned commit's exopipe and nothing from the submitting tree."""
    env = dict(os.environ)
    root = root or j['pkg_root']
    rest = [p for p in (env.get('PYTHONPATH') or '').split(os.pathsep) if p and p not in (j['pkg_root'], root)]
    env['PYTHONPATH'] = os.pathsep.join([root] + rest)
    if j.get('site_file'):
        env['EXOPIPE3_SITE'] = j['site_file']
    env.update(_cfg().runner.ENV_DEFAULTS)
    return env


def supervise(job):
    """Wait for --after, then start one worker per lane on each node; return when the job is finished."""
    cfg = _cfg()
    j = load_job(job)
    if j.get('after'):
        print(f'{_now()} waiting for job {j["after"]} to finish', flush=True)
        while job_state(j['after'])[0] != 'finished':
            time.sleep(cfg.runner.POLL_S)
        st = job_state(j['after'])[1]
        print(f'{_now()} job {j["after"]} finished: {st}', flush=True)
        carry_refused_cells(job, j['after'])
        bad = {k: n for k, n in st.items() if k not in AFTER_OK}
        if j.get('after_ok') and bad:
            why = f'upstream job {j["after"]} ended with {bad} (after_ok: every item must end {"/".join(AFTER_OK)})'
            for it in items(job):
                _wjson(os.path.join(job_dir(job), 'items', f'{_safe(it)}.json'),
                       {'status': 'refused', 'attempts': 0, 'reason': why, 'finished': _now()})
            print(f'{_now()} refused every item: {why}', flush=True)
            return
    me = socket.gethostname()
    wd = os.path.join(job_dir(job), WORKERS_DIR)
    for n in (os.listdir(wd) if os.path.isdir(wd) else ()):
        os.remove(os.path.join(wd, n))       # an earlier supervisor's workers' records (run retry starts a new one)
    for host, lanes in j['nodes']:
        for lane in range(int(lanes)):
            print(f'{_now()} {start_lane(j, job, host, lane, host in (me, "localhost"))}', flush=True)
    while job_state(job)[0] != 'finished':
        time.sleep(cfg.runner.POLL_S)
        n = end_unrunnable(job)
        if n:
            print(f'{_now()} every worker lane refused (R-ROOTS): {n} unfinished item(s) ended here', flush=True)
    print(f'{_now()} job finished: {job_state(job)[1]}', flush=True)


WORKERS_DIR = 'workers'                 # <job>/workers/<host>_<lane>_<pid>.json: a worker that refused to claim (R-ROOTS)


def worker_records(job):
    wd = os.path.join(job_dir(job), WORKERS_DIR)
    return ([_rjson(os.path.join(wd, n), {}) for n in sorted(os.listdir(wd)) if n.endswith('.json')]
            if os.path.isdir(wd) else [])


def end_unrunnable(job):
    """Gate R-ROOTS at run time: when every worker lane of the job wrote a refusal record (worker: a node without the
    chain's roots, or the check itself raised) and no item is running, no worker will ever claim the unfinished items:
    each ends here - refused, or failed when every lane's check raised - naming every lane's reason, and its closing steps
    run from the supervisor's host. Returns the number of items ended."""
    j = load_job(job)
    lanes = sum(int(n) for _, n in j['nodes'])
    recs = [r for r in worker_records(job) if r.get('status') in ('refused', 'error')]
    if not lanes or len({(r.get('host'), r.get('lane')) for r in recs}) < lanes:
        return 0                              # a lane without a refusal record may still claim them
    sts = {it: item_state(job, it) for it in items(job)}
    if any(st.get('status') == 'running' for st in sts.values()):
        return 0
    status = 'refused' if any(r['status'] == 'refused' for r in recs) else 'failed'
    why = ('R-ROOTS: no worker lane of the job can run it - '
           + '; '.join(f"{r.get('host')} lane {r.get('lane')}: {r.get('reason')}" for r in recs))
    me, n = socket.gethostname(), 0
    for it, st in sts.items():
        if st.get('status') in TERMINAL:
            continue
        ipath = os.path.join(job_dir(job), 'items', f'{_safe(it)}.json')
        log = os.path.join(job_dir(job), 'logs', f'{_safe(it)}.log')
        rec = dict(st, status='running', host=me, lane=None, log=log, refusal=why, started=_now())
        rc = 2 if status == 'refused' else 1
        with open(log, 'a') as lf:
            lf.write(f'\n===== {_now()} supervisor on {me}: {status.upper()} before any step of this attempt - {why}\n')
        if j.get('chain_steps'):
            rec['summary'] = f'{status.upper()} before any step of this attempt ({why})'
            rec.setdefault('refused_cells', [])
            rec.setdefault('refused_by_cell', {})
        if j.get('chain_finally'):
            _closing_steps(j, it, ipath, rec, log, me, None, int(st.get('attempts', 0)), status, rc,
                           [j['python'], '-m', 'exopipe.phase3'], j.get('code_root') or j['pkg_root'])
        rec.update(status=status, rc=rc, finished=_now())
        _wjson(ipath, rec)
        n += 1
    return n


UPSTREAM_FILE = 'upstream_refused.json'


def carry_refused_cells(job, after):
    """--after: the upstream job's refused cells carry over to this job through the same exclusion as within a chain item
    (record.UPSTREAM_ENV): {item: [entries]} of every upstream item that recorded refused cells. An item of this job takes
    the list of the upstream item of the same name; an item with no upstream item of its name takes every upstream item's
    list (the upstream job's items need not be this job's). Written once, before any worker starts."""
    carry = {}
    for it in items(after):
        st = item_state(after, it)
        refused = st.get('refused_cells') or []
        if refused:
            carry[it] = [dict(e, step=f"job {after} item {it}: {e['step']}") for e in upstream_of(refused)]
    _wjson(os.path.join(job_dir(job), UPSTREAM_FILE), carry)
    if carry:
        print(f'{_now()} cells refused in job {after} carried over: '
              + '; '.join(f'{it}: {len(v)}' for it, v in sorted(carry.items())), flush=True)


def carried_refused_cells(job, item):
    """This item's share of the refused cells carried over from the --after job (carry_refused_cells)."""
    carry = _rjson(os.path.join(job_dir(job), UPSTREAM_FILE), {}) or {}
    if item in carry:
        return list(carry[item])
    return [e for v in carry.values() for e in v]


def _root_set(j):
    return ['--set', f"runner.JOBS_ROOT={j['jobs_root']}"]


def worker_command(j, job, host, lane):
    """The shell command that starts worker ``lane`` of ``job`` on ``host`` (locally by bash, else over ssh), in the
    submitting tree (pkg_root), which must exist on ``host``. Only the worker itself goes to the background, with every
    descriptor redirected: ``cd X && ... &`` backgrounded the whole list in a subshell that held ssh's output open until
    the worker ended, so ssh waited, timed out at 60 s and the supervisor died at its first remote lane (2026-12-17,
    lwacalim09). A tree missing on ``host`` exits 1 with the shell's message; the supervisor logs it (start_lane)."""
    wl = os.path.join(job_dir(job), 'logs', f'_worker_{host}_{lane}.log')
    return (f'cd {shlex.quote(j["pkg_root"])} || exit 1; '
            + ' '.join(f'{k}={shlex.quote(v)}' for k, v in sorted(_worker_env(j).items()))
            + f' nohup setsid {shlex.quote(j["python"])} -m exopipe.phase3 run worker {job} --lane {lane}'
            + ' --cores none ' + ' '.join(map(shlex.quote, _root_set(j)))
            + f' >> {shlex.quote(wl)} 2>&1 < /dev/null &')


def start_lane(j, job, host, lane, local):
    """Start worker ``lane`` on ``host`` (worker_command; bash locally, else ssh) and return the supervisor's log line:
    'started worker ...', or 'FAILED to start worker ...' with the exit status and the shell's message. A lane that
    cannot start never stops the supervisor: the job's other lanes run. A non-zero exit means no worker started: the
    lane gets an 'error' worker record (code LANE-START), so a job none of whose lanes started ends (end_unrunnable)
    instead of waiting. No answer in 60 s writes none - that worker may have started."""
    inner = worker_command(j, job, host, lane)
    if local:
        argv, env = ['bash', '-c', inner], None
    else:
        env = dict(os.environ)
        env.update(_cfg().runner.SSH_PREFIX_ENV)
        argv = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', host, inner]
    try:
        r = subprocess.run(argv, env=env, check=False, timeout=60, stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except subprocess.TimeoutExpired:
        return f'FAILED to start worker {host} lane {lane}: no answer in 60 s'
    if r.returncode:
        msg = ' '.join(r.stdout.decode(errors='replace').split())[-300:]
        why = f'the worker did not start: exit {r.returncode} ({msg})'
        _wjson(os.path.join(job_dir(job), WORKERS_DIR, f'{_safe(host)}_{lane}_start.json'),
               {'status': 'error', 'code': 'LANE-START', 'host': host, 'lane': lane, 'pid': None, 'reason': why,
                'time': _now()})
        return f'FAILED to start worker {host} lane {lane}: exit {r.returncode} ({msg})'
    return f'started worker {host} lane {lane}'


def _worker_env(j):
    env = {'PYTHONPATH': j['pkg_root']}
    if j.get('site_file'):
        env['EXOPIPE3_SITE'] = j['site_file']
    env.update(_cfg().runner.ENV_DEFAULTS)
    return env


def _claim(job, item):
    try:
        os.mkdir(os.path.join(job_dir(job), 'claims', _safe(item)))
        return True
    except FileExistsError:
        return False


def _release(job, item):
    try:
        os.rmdir(os.path.join(job_dir(job), 'claims', _safe(item)))
    except OSError:
        pass


def _subst_vars(argv):
    out = list(argv)
    for k, v in (getattr(_cfg().runner, 'CHAIN_VARS', None) or {}).items():   # named variables, e.g. {deep_run}
        out = [a.replace('{' + k + '}', str(v)) for a in out]
    return out


def _subst(argv, item):
    """The step argv of one item: {item} replaced, and {item_lst} / {item_scope} by the parts of an <LST>_<scope> item (run
    update's hybrid and tilefill entries; ITEM_CELL_RE); a template with none of them gets '--cells <item>' appended. Any other
    brace text (a config glob's {scope}) is passed through unchanged."""
    out = _subst_vars(argv)
    if any('{item_lst}' in a or '{item_scope}' in a for a in out):
        m = ITEM_CELL_RE.match(item)
        if not m:
            raise SystemExit(f'refused: item {item!r} is not <LST>_<scope>, which {{item_lst}} / {{item_scope}} in the step '
                             f'command need')
        out = [a.replace('{item_lst}', m['lst']).replace('{item_scope}', m['scope']) for a in out]
        return [a.replace('{item}', item) for a in out]
    if any('{item}' in a for a in out):
        return [a.replace('{item}', item) for a in out]
    return out + ['--cells', item]


def _argv_for(j, item):
    """The step command of one item (single-step job): the template with the item, plus the forwarded arguments."""
    return _subst(j['step_argv'], item) + list(j.get('forward_argv') or [])


def step_argvs(j, item):
    """Every step command of one item, in order (one for a step job, one per chain step for a chain job)."""
    if j.get('chain_steps'):
        return [_subst(a, item) + list(j.get('forward_argv') or []) for a in j['chain_steps']]
    return [_argv_for(j, item)]


# ---------------------------------------------------------------------------------------------------------------------
# a chain step's outcome (EXOPIPE3_STEP_OUTCOME_FD) and cell refusals
# ---------------------------------------------------------------------------------------------------------------------

UNIT_STATUSES = ('done', 'skipped-valid', 'no-input', 'planned', 'waiting', 'refused')   # a cell refusal needs every unit in one of these
_CODE_TOKEN = r'[A-Z][A-Z0-9]{0,9}(?:-[A-Z0-9]+){1,2}'                         # G-M05, CP-GEN, C-NOCUBE, FE-10MIN-APPEND
_CODE_LEAD = re.compile(r'^\s*(' + _CODE_TOKEN + r')(?=[\s:(]|$)')
_CODE_GATE = re.compile(r'\bgates? ([A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*)')     # 'gate E3', 'gate G-A12'


def refusal_code(reason):
    """The gate code a refusal's reason names, or None: its leading code ('CP-GEN: ...') or the code after 'gate'
    ('... (gate E3)'). v2 has no registry of gate codes, so a code-shaped token elsewhere in the text is never taken for
    one (a ledger ID is not a code); ledger IDs (a run of 8 digits, more than three parts) are refused in both forms.
    The reason itself is always kept beside the code."""
    text = str(reason or '')

    def ok(tok):
        return tok and not re.search(r'\d{8}', tok) and tok.count('-') <= 2 and (re.search(r'[\d-]', tok) is not None)

    m = _CODE_LEAD.match(text)
    if m and ok(m.group(1)):
        return m.group(1)
    for m in _CODE_GATE.finditer(text):
        if ok(m.group(1)):
            return m.group(1)
    return None


def step_outcome(name, rc, run, record=None):
    """What a step hands back to the runner at its end (cli.main; JSON on the descriptor in EXOPIPE3_STEP_OUTCOME_FD): its
    exit code, the exit its units give (Run.exit_code), the refusal or no-input before any unit (run_reason), the number
    of refusals outside every unit (B-30 fallback sites, refused memory maps: they refuse the whole run) and each unit's
    name, status, reason, cell and subband (the unit's meta; None for a unit that is not one cell's) and whether the unit
    framework refused it as a cell an earlier step refused (record.UPSTREAM_CODE)."""
    try:
        outside = len(run.fallback_outside()[0])
    except Exception:                       # noqa: BLE001 - unknown is never zero: the runner then stops the item at a refusal
        outside = None
    try:
        unit_exit = run.exit_code()
    except Exception:                       # noqa: BLE001 - unknown: the runner stops the item at a refusal
        unit_exit = None
    return {'protocol': OUTCOME_PROTOCOL, 'step': name, 'rc': rc, 'unit_exit': unit_exit,
            'run_id': getattr(run, 'run_id', None),
            'run_reason': getattr(run, 'run_reason', None), 'refusals_outside_units': outside, 'record': record,
            'units': [{'unit': u.name, 'status': u.status, 'reason': str(u.reason or '')[:4000],
                       'cell': (u.meta or {}).get('cell'), 'subband': (u.meta or {}).get('subband'),
                       'upstream': bool(getattr(u, 'upstream', None)) and u.status == 'refused'} for u in run.units]}


def hand_outcome(fd, outcome):
    """Write ``outcome`` (step_outcome) to the inherited descriptor ``fd`` (no path is opened: the parity and injected-run
    write guards watch paths, and the runner reads the file it made)."""
    view = memoryview(json.dumps(outcome, default=str, sort_keys=True).encode())
    fd = int(fd)
    while view:
        view = view[os.write(fd, view):]


def read_outcome(f):
    """The outcome a step wrote to the runner's file ``f``, or None (nothing written, unreadable, another protocol)."""
    try:
        f.seek(0)
        data = f.read()
        out = json.loads(data.decode()) if data else None
    except (OSError, ValueError):
        return None
    return out if isinstance(out, dict) and out.get('protocol') == OUTCOME_PROTOCOL else None


def cell_refusals(outcome, rc):
    """The step's NEW cell refusals [{'cell', 'subband', 'unit', 'code', 'reason'}] (possibly none: every refused unit was
    a cell an earlier step refused, record.UPSTREAM_CODE) when the step's exit 2 is cell refusals only: the process exit,
    the outcome's exit and the exit its units give (Run.exit_code) are all 2, no refusal before or outside its units, the
    refused units each name their cell, none was refused because an outside program is not in its reviewed version
    (core/outside_code.py), and every other unit is done, skipped as valid, planned or without input. None
    otherwise (the exit then stops a chain item as any refusal does)."""
    if rc != 2 or not isinstance(outcome, dict) or outcome.get('rc') != 2 or outcome.get('unit_exit') != 2:
        return None
    if outcome.get('run_reason') or outcome.get('refusals_outside_units') != 0:
        return None
    units = outcome.get('units') or []
    refused = [u for u in units if u.get('status') == 'refused']
    if not refused or any(u.get('status') not in UNIT_STATUSES for u in units) or any(not u.get('cell') for u in refused):
        return None
    if any(outside_code.NAME in str(u.get('reason')) for u in refused):     # an outside program changed: no property of a cell
        return None
    out = []
    for u in refused:
        if u.get('upstream'):
            continue
        sb = u.get('subband')
        out.append({'cell': str(u['cell']), 'subband': str(sb) if isinstance(sb, str) and sb else None,
                    'unit': u.get('unit'), 'code': refusal_code(u.get('reason')),
                    'reason': str(u.get('reason') or '')[:REASON_CHARS]})
    return out


def not_allowed_outcome(name, key, out, root, reason):
    """The outcome a step hands back when cli.main refused it at its --out guard (cli._guard_out), before any unit: --out
    ``out`` lies under the production root ``root`` and paths.PRODUCTION_WRITES_ALLOWED does not open it to ``key``."""
    return {'protocol': OUTCOME_PROTOCOL, 'step': name, 'rc': 2, 'unit_exit': None, 'run_id': None,
            'run_reason': f'refused: {reason}', 'refusals_outside_units': None, 'record': None, 'units': [],
            'not_allowed': {'key': key, 'out': str(out), 'root': str(root)}}


def not_allowed_of(outcome, rc):
    """{'key', 'out', 'root'} when the step's exit 2 is ONLY the production-write refusal of its --out (not_allowed_outcome:
    process exit and outcome exit 2, no unit opened, the --out and its production root named), else None (the exit then
    stops a chain item as any refusal does)."""
    if rc != 2 or not isinstance(outcome, dict) or outcome.get('rc') != 2 or outcome.get('units'):
        return None
    na = outcome.get('not_allowed')
    if not isinstance(na, dict) or not na.get('out') or not na.get('root'):
        return None
    return {'key': na.get('key'), 'out': str(na['out']), 'root': str(na['root'])}


def not_allowed_steps(steps):
    """'<step label> [<key>]' of every step of a chain item that was not allowed to write production, in step order."""
    return [f"{step_label(s.get('argv'))} [{(s.get('not_allowed') or {}).get('key') or 'no key'}]"
            for s in steps or [] if s.get('status') == NOT_ALLOWED]


def waiting_of(outcome):
    """[{'cell', 'subband', 'unit', 'reason'}] of the step's units that wait (record.Waiting, core/v_state.py): a later run
    does them; the step and the item go on and end as they would without them."""
    return [{'cell': u.get('cell'), 'subband': u.get('subband'), 'unit': u.get('unit'),
             'reason': str(u.get('reason') or '')[:REASON_CHARS]}
            for u in (outcome or {}).get('units') or [] if u.get('status') == 'waiting']


def waiting_steps(steps):
    """['<step label> (<number> units)'] of the steps of a chain item with waiting units, in step order."""
    return [f"{step_label(s.get('argv'))} ({len(s['waiting'])})" for s in steps or [] if s.get('waiting')]


def upstream_of(refused, argv=()):
    """The list the runner hands a later step of command ``argv`` (record.UPSTREAM_ENV): one entry per refused (cell, subband).
    The admission of a night judges its one-hour images against the Master, so a cell it refuses stays out of the steps of the
    deep tier and of those without a tier. The 10-second, 1-minute and 10-minute steps process it: their own tests judge the
    night (R-GREGG-20261024-DEEP-OMISSION-DESIGN-APPROVED-AND-10MIN-HOLD-RELEASED), on a first run as on a retry."""
    label = step_label(argv)
    short = '--tier snapshot' in label or '--tier sublst' in label
    out, seen = [], set()
    for c in refused or ():
        if short and '--stages admit' in (c.get('name') or ''):
            continue
        key = (c['cell'], c.get('subband'))
        if key not in seen:
            seen.add(key)
            out.append({'cell': c['cell'], 'subband': c.get('subband'), 'step': c.get('name'), 'code': c.get('code')})
    return out


def unit_counts(outcome):
    by = {}
    for u in (outcome or {}).get('units') or []:
        by[u.get('status')] = by.get(u.get('status'), 0) + 1
    return dict(sorted(by.items(), key=lambda kv: str(kv[0])))


def step_label(argv):
    """'search --tier deep' from a step command (the step, an archive action, --tier and --stages)."""
    a = [str(x) for x in (argv or [])]
    if 'exopipe.phase3' in a:
        a = a[a.index('exopipe.phase3') + 1:]
    if not a:
        return '?'
    out = [a[0]] + ([a[1]] if a[0] == 'archive' and len(a) > 1 and not a[1].startswith('-') else [])
    for flag in ('--tier', '--stages'):
        if flag in a and a.index(flag) + 1 < len(a):
            out += [flag, a[a.index(flag) + 1]]
    return ' '.join(out)


def refused_cells_of(steps):
    """Every cell refusal of a chain item, in step order: [{'step', 'name', 'cell', 'subband', 'unit', 'code', 'reason'}]."""
    return [dict(c, step=s.get('step'), name=step_label(s.get('argv')))
            for s in steps or [] if s.get('status') == CELLS_REFUSED for c in s.get('refused_cells') or []]


def refused_by_cell(refused):
    """One entry per refused cell (a (cell, subband) pair when the refusal named a subband), in order of refusal:
    [{'cell': '<cell>[ <subband>]', 'refusals': ['<step> [<code>]', ...], 'reason': <its first reason>}]. A cell's I and V
    units refused alike are one entry. The record keeps it (item 'refused_by_cell'); chain_outcome and the hour's email
    (lib/notify/block.py) are both built from it."""
    by = {}
    for c in refused or ():
        key = c['cell'] + (f" {c['subband']}" if c.get('subband') else '')
        e = by.setdefault(key, {'cell': key, 'refusals': [], 'reason': c.get('reason') or ''})
        r = f"{c.get('name')} [{c.get('code') or 'no code named'}]"
        if r not in e['refusals']:
            e['refusals'].append(r)
    return list(by.values())


def rerun_steps(steps, names, rerun_done=()):
    """The chain steps a retried item runs (indexes, in order), from its record ``steps`` (one entry per step run so far)
    and the chain's step names ``names`` (argv[0] of each step): every step that did not end done (no-input, not-allowed,
    cells-refused, refused, error, interrupted, queued, a 'running' step of a worker that died, a step never reached);
    every step after a step that ended cells-refused (a retry re-runs that step's refused cells, and the later steps must
    see them); and a step that ended done when its name is in ``rerun_done`` (job.json retry_rerun_done, from
    runner.RETRY_RERUN_DONE: steps that rebuild from the state as it stands and end done whether or not the hour added
    anything - forced, pages, serve, archive push) and a step before it runs again. Every other step that ended done keeps
    its products: it made the hour's own products once, and without its inputs it would have refused or ended no-input
    (and so runs again); its units could not be resumed anyway once the allowance that lets the retry write has entered,
    since entering a key changes the code and the config the resume check compares (PR #234 review,
    FINDING-20261214-V2-CHAIN-RETRY-RERUNS-DONE-STEPS). The runner (_run_item, mark_rerun) and the Slurm driver
    (driver.resume_steps, requeue) both apply it and persist it as 'queued' entries, so a retry that stops part way keeps
    the decision for the next attempt."""
    cr = next((k for k, e in enumerate(steps) if e.get('status') == CELLS_REFUSED), len(steps))
    out = []
    for k in range(len(names)):
        e = steps[k] if k < len(steps) else None
        if e is None or e.get('status') != 'done' or k > cr or (out and names[k] in rerun_done):
            out.append(k)
    return out


def mark_rerun(steps, ks):
    """Set the entries of steps ``ks`` to 'queued' (their earlier status kept as previous_status): the retry's decision
    stays in the record when the attempt stops before it reaches them (rerun_steps reads 'queued' as not done). Returns
    whether any entry changed."""
    changed = False
    for k in ks:
        if k < len(steps) and steps[k].get('status') != 'queued':
            steps[k]['previous_status'] = steps[k].get('status')
            steps[k]['status'] = 'queued'
            changed = True
    return changed


def step_names(j):
    """argv[0] of each step of chain job ``j`` (rerun_steps)."""
    return [(a[0] if a else '') for a in j.get('chain_steps') or []]


def unknown_settings(j, code_root):
    """The keys a recorded step of job ``j`` overrides (--set KEY=VALUE, --ruling-for KEY=ID) and the config of the code in ``code_root``
    does not have, sorted. A step with such a key ends in an error whenever it runs (2026-12-31: two hours, search_sublst.SIZE_RULE)."""
    argvs = list(j.get('chain_steps') or [j.get('step_argv') or []]) + list(j.get('chain_finally') or []) + [j.get('forward_argv') or []]
    keys = {v.split('=', 1)[0] for a in argvs for o, v in zip(a, a[1:]) if o in ('--set', '--ruling-for')}
    if not keys:
        return []
    code = ('import json, sys\nfrom exopipe.phase3 import config as C\nout = []\nfor k in sys.argv[1:]:\n    sec, key, _ = C._parse_key(k)\n'
            '    if not hasattr(getattr(C.CFG, sec, None), key):\n        out.append(k)\nprint(json.dumps(out))')
    r = subprocess.run([j.get('python') or sys.executable, '-c', code] + sorted(keys), cwd=code_root, env=_child_env(j, code_root),
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=300)
    if r.returncode != 0:
        raise SystemExit(f'refused: the config of {code_root} cannot be read: {r.stderr.strip()[-300:]}')
    return json.loads(r.stdout.strip().splitlines()[-1])


def repin_code(job, commit):
    """Pin job ``job``'s step code to ``commit`` (`run retry --code`, `drive retry --code`): from now on every step of the
    job (each item's next attempt, re-queued or not yet claimed) runs from a read-only worktree of it (ensure_code_worktree;
    one attempt never mixes code: _run_item takes the code root once per attempt). The earlier pin is kept in job.json 'code_previous' (commit,
    root, until), and each step entry names the commit it ran (entry 'code_commit'). For an item that ended not-allowed:
    the allowance that lets its steps write production is code, so its retry needs the commit that entered it. A commit
    without a setting that a recorded step overrides is refused (unknown_settings), the job unchanged. Returns (sha, path,
    changed)."""
    j = load_job(job)
    sha, path, _ = ensure_code_worktree(commit, python=j.get('python'))
    if j.get('code_commit') == sha and j.get('code_root') == path:
        return sha, path, False
    bad = unknown_settings(j, path)
    if bad:
        raise SystemExit(f'refused: commit {sha[:12]} has no setting {", ".join(bad)}, which a recorded step of {job} overrides: '
                         f'submit the item as a new job')
    j.setdefault('code_previous', []).append({'code_commit': j.get('code_commit'), 'code_root': j.get('code_root'),
                                              'until': _now()})
    j.update(code_commit=sha, code_root=path, code_repo=j.get('code_repo') or code_repo())
    _wjson(os.path.join(job_dir(job), 'job.json'), j)
    return sha, path, True


def chain_outcome(status, steps, n_steps, carried=()):
    """A chain item's one-line outcome (record 'summary', `run status`, the hour's email). 'COMPLETE (N steps)'; 'COMPLETE with
    N refused cells (<cell>: <step> [<refusal code>], ...; ...)' - N counts distinct cells (refused_by_cell), each listed
    once with every step and code that refused it; or the status and the step that stopped the item, with the cells
    refused before it. Steps with waiting units (waiting_of) are named after it, whatever the status."""
    out, wait = _chain_outcome(status, steps, n_steps, carried), waiting_steps(steps)
    return out + (f'; Stokes V waits for a new co-add (V-WAIT): {", ".join(wait)}' if wait else '')


def _chain_outcome(status, steps, n_steps, carried):
    by = refused_by_cell(list(carried) + refused_cells_of(steps))
    listing = '; '.join(f"{e['cell']}: {', '.join(e['refusals'])}" for e in by)
    na = not_allowed_steps(steps)
    na_text = (f'{len(na)} of {n_steps} step{"" if n_steps == 1 else "s"} not allowed to write production yet '
               f'({", ".join(na)})')
    if status == 'done':
        return f'COMPLETE ({n_steps} steps)'
    if status == NOT_ALLOWED:
        return f'PARTIAL: {na_text}' + (f'; {len(by)} refused cell{"" if len(by) == 1 else "s"} ({listing})' if by else '')
    if status == CELLS_REFUSED:
        return f'COMPLETE with {len(by)} refused cell{"" if len(by) == 1 else "s"} ({listing})'
    if status == 'no-input':
        return f'NO INPUT (none of the {n_steps} steps had anything to do)'
    stop = next((s for s in reversed(steps or []) if s.get('status') not in ('done', 'no-input', CELLS_REFUSED,
                                                                            NOT_ALLOWED)), None)
    where = f' at step {stop.get("step", 0) + 1} ({step_label(stop.get("argv"))}, exit {stop.get("rc")})' if stop else ''
    return (f'{str(status).upper()}{where}' + (f'; refused cells before it: {len(by)} ({listing})' if by else '')
            + (f'; before it {na_text}' if na else ''))


def worker(job, lane=0):
    """Claim items in order and run them until none is left, HOLD stops new claims, or DRAIN.<host> exists."""
    cfg = _cfg()
    host = socket.gethostname()
    d = job_dir(job)
    while True:
        j = load_job(job)
        if os.path.exists(os.path.join(d, f'DRAIN.{host}')):
            print(f'{_now()} drain requested for {host}; worker exits', flush=True)
            return
        if os.path.exists(os.path.join(d, 'HOLD')):
            time.sleep(cfg.runner.POLL_S)
            continue
        if j.get('chain_roots') and not _roots_here(j, job, host, lane):
            return                            # gate R-ROOTS: no item claimed (end_unrunnable when no lane can run them)
        picked = None
        for it in items(job):
            st = item_state(job, it)
            if st.get('status') in TERMINAL or st.get('status') == 'running':
                continue
            if _claim(job, it):
                picked = (it, st)
                break
        if picked is None:
            print(f'{_now()} no unclaimed items; worker exits', flush=True)
            return
        _run_item(j, job, picked[0], picked[1], host, lane)
        _release(job, picked[0])


def _roots_here(j, job, host, lane):
    """Gate R-ROOTS on this worker, before every claim: False (and a worker record) when this host cannot read a root the
    chain's steps read (refused) or the check itself raised (error); the worker then claims nothing and exits."""
    try:
        miss = missing_roots(j['chain_roots'])
        status = 'refused' if miss else None
        why = ('this host cannot read root(s) the chain %s reads: ' % j['chain']
               + '; '.join(f'{ref} = {p}: {w}' for ref, p, w in miss)) if miss else None
    except Exception as e:                    # the check could not run: no item is claimed on a host it cannot vouch for
        status, why = 'error', f'the roots check raised {type(e).__name__}: {e}'
    if status is None:
        return True
    _wjson(os.path.join(job_dir(job), WORKERS_DIR, f'{_safe(host)}_{lane}_{os.getpid()}.json'),
           {'status': status, 'code': 'R-ROOTS', 'host': host, 'lane': lane, 'pid': os.getpid(), 'reason': why,
            'time': _now()})
    print(f'{_now()} {status.upper()} (R-ROOTS): {why}; worker exits without claiming an item', flush=True)
    return False


def _closing_steps(j, it, ipath, rec, log, host, lane, attempts, status, rc, head, root):
    """The chain's closing steps (runner.CHAIN_FINALLY) for an item whose chain ended in ``status``; they read the outcome
    from its record ({record}); their exit codes go under 'finally' and never change the item's status. A closing step that
    is still running after runner.CLOSING_STEP_LIMIT_S is stopped (_end_closing_step) and recorded as an error with that
    reason, so that a step that hangs holds up neither the lane nor the closing steps after it (the email)."""
    fin = []
    rec.update(chain_status=status, rc=rc)
    rec['finally'] = fin
    _wjson(ipath, rec)
    with open(log, 'a') as lf:
        for k, tmpl in enumerate(j['chain_finally']):
            full = (head + [a.replace('{item}', it).replace('{record}', ipath) for a in _subst_vars(tmpl)]
                    + list(j.get('forward_argv') or []))     # no '--cells <item>' is appended to a closing step
            lf.write(f'\n===== {_now()} {host} lane {lane} attempt {attempts} closing step {k + 1}/'
                     f'{len(j["chain_finally"])} (chain {status}): {" ".join(map(shlex.quote, full))}\n')
            lf.flush()
            p = subprocess.Popen(full, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=root,
                                 env=_child_env(j, root))
            entry = {'step': k, 'name': tmpl[0], 'argv': full, 'status': 'running', 'started': _now(),
                     'pid': p.pid, 'attempt': attempts}
            fin.append(entry)
            _wjson(ipath, rec)
            limit = float(_cfg().runner.CLOSING_STEP_LIMIT_S)
            try:
                frc = p.wait(timeout=limit)
            except subprocess.TimeoutExpired:
                frc = _end_closing_step(p)
                entry['reason'] = (f'stopped at its time limit of {limit / 60:g} minutes (runner.CLOSING_STEP_LIMIT_S)'
                                   + (f'; process {p.pid} on {host} has not ended' if frc is None else ''))
                lf.write(f'\n===== {_now()} closing step {k + 1} {entry["reason"]}\n')
                lf.flush()
            entry.update(status='error' if entry.get('reason') else RC_STATUS.get(frc, 'error'), rc=frc, finished=_now())
            _wjson(ipath, rec)


def _end_closing_step(p):
    """Stop the closing step ``p`` (its own process number only): SIGTERM, on which a step records its unit as interrupted
    (cli._sigterm_interrupts), then SIGKILL, _CLOSING_STOP_S after each. Returns its exit code, or None when it has not ended
    (a process waiting for a hung file system cannot be killed): it is left behind and the caller goes on."""
    for stop in (p.terminate, p.kill):
        stop()
        try:
            return p.wait(timeout=_CLOSING_STOP_S)
        except subprocess.TimeoutExpired:
            pass
    return None


def _run_item(j, job, it, st, host, lane):
    d = job_dir(job)
    ipath = os.path.join(d, 'items', f'{_safe(it)}.json')
    attempts = int(st.get('attempts', 0)) + 1
    log = os.path.join(d, 'logs', f'{_safe(it)}.log')
    argvs = step_argvs(j, it)
    chain = bool(j.get('chain_steps'))
    steps = list(st.get('steps') or []) if chain else None
    cellwise = chain and bool(j.get('cell_refusals'))
    goes_on = chain and bool(j.get('not_allowed_goes_on'))
    # the retry rule (rerun_steps): every step that did not end done runs again (no-input, not-allowed, cells-refused,
    # refused, error, queued, a 'running' step of a worker that died); a step that ended done runs again after a step that
    # ended cells-refused (the later steps must see the cells it re-runs), and a step of runner.RETRY_RERUN_DONE after any
    # step that runs again. No entry is dropped: a later entry stays in the record (set 'queued') until this attempt
    # replaces it (its 'attempt' says which).
    rerun = set(rerun_steps(steps, step_names(j), j.get('retry_rerun_done') or ())) if chain else None
    if chain:
        mark_rerun(steps, sorted(rerun))   # written with the record below: a stop before them keeps the decision
    # cells refused in the --after job (carry_refused_cells): this item's refused cells from its start
    carried = [{'cell': e['cell'], 'subband': e.get('subband'), 'name': e.get('step'), 'code': e.get('code'),
                'unit': None, 'step': None, 'reason': f"refused in job {j['after']} (carried over by --after)"}
               for e in (carried_refused_cells(job, it) if j.get('after') else [])]
    root = j.get('code_root') or j['pkg_root']
    head = [j['python'], '-m', 'exopipe.phase3']
    rec = {'status': 'running', 'host': host, 'lane': lane, 'attempts': attempts, 'started': _now(), 'log': log,
           'argv': head + argvs[0]}
    if j.get('code_commit'):
        rec['code_commit'] = j['code_commit']
    if chain:
        rec.update(chain=j['chain'], steps=steps)
    _wjson(ipath, rec)
    status, rc = 'done', 0
    n_noinput = 0
    ran_to = -1
    stopped = False
    with open(log, 'a') as lf:
        for k, argv in enumerate(argvs):
            if chain and k not in rerun:
                continue                      # done in an earlier attempt and kept (rerun_steps)
            ran_to = k
            full = head + argv
            tag = f' step {k + 1}/{len(argvs)}' if chain else ''
            lf.write(f'\n===== {_now()} {host} lane {lane} attempt {attempts}{tag}: {" ".join(map(shlex.quote, full))}'
                     + (f'  [code {j["code_commit"]}]' if j.get('code_commit') else '') + '\n')
            lf.flush()
            env = _child_env(j, root)
            env.pop(OUTCOME_FD_ENV, None)
            env.pop(UPSTREAM_ENV, None)
            if cellwise or carried:
                # every cell this item refused so far (and the --after job's): the unit framework refuses them in this
                # step before any work (record.UPSTREAM_ENV, code UPSTREAM-REFUSED)
                upstream = upstream_of(carried + (refused_cells_of(steps[:k]) if cellwise else []), full)
                if upstream:
                    env[UPSTREAM_ENV] = json.dumps(upstream, sort_keys=True)
            ofile = tempfile.TemporaryFile(prefix='exopipe3_step_outcome_') if chain else None   # the step's outcome
            if ofile is not None:
                env[OUTCOME_FD_ENV] = str(ofile.fileno())
            try:
                p = subprocess.Popen(full, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=root,
                                     env=env, pass_fds=(ofile.fileno(),) if ofile is not None else ())
                rec.update(argv=full, pid=p.pid)
                if chain:
                    entry = {'step': k, 'name': argv[0], 'argv': full, 'status': 'running', 'started': _now(),
                             'pid': p.pid, 'attempt': attempts}
                    if j.get('code_commit'):
                        entry['code_commit'] = j['code_commit']     # the code this step ran (a retry may re-pin the job)
                    if k < len(steps):
                        steps[k] = entry
                    else:
                        steps.append(entry)
                    rec['step'] = k
                _wjson(ipath, rec)
                rc = p.wait()
                outcome = read_outcome(ofile) if ofile is not None else None
            finally:
                if ofile is not None:
                    ofile.close()
            s = RC_STATUS.get(rc, 'error')
            cells = cell_refusals(outcome, rc) if cellwise else None
            na = not_allowed_of(outcome, rc) if goes_on else None
            n_up = sum(1 for u in (outcome or {}).get('units') or [] if u.get('upstream')) if cells is not None else 0
            if chain:
                entry.update(status=CELLS_REFUSED if cells is not None else NOT_ALLOWED if na else s, rc=rc,
                             finished=_now())
                if outcome is not None:
                    entry['units'] = unit_counts(outcome)
                    if waiting_of(outcome):
                        entry['waiting'] = waiting_of(outcome)
                if cells is not None:
                    entry['refused_cells'] = cells
                    entry['upstream_refused_units'] = n_up
                if na:
                    entry['not_allowed'] = na
                _wjson(ipath, rec)
            if na:                            # not yet allowed to write production: recorded, the chain goes on
                lf.write(f'===== {_now()} step {k + 1}/{len(argvs)} not allowed to write production: --out {na["out"]} is '
                         f'under the production root {na["root"]} and paths.PRODUCTION_WRITES_ALLOWED does not open it to '
                         f'{na["key"]!r}; the chain goes on (the item ends not-allowed, never done)\n')
                lf.flush()
                continue
            if cells is not None:             # the step refused these cells only: recorded per cell, the chain goes on
                for c in cells:
                    lf.write(f'===== {_now()} step {k + 1}/{len(argvs)} refused cell {c["cell"]}'
                             + (f' {c["subband"]}' if c.get('subband') else '')
                             + f' (unit {c["unit"]}, code {c["code"] or "none named"}): {c["reason"]}\n')
                lf.write(f'===== {_now()} step {k + 1}/{len(argvs)}: {len(cells)} refused unit(s) recorded, {n_up} unit(s) '
                         f'of cells refused earlier refused again (UPSTREAM-REFUSED); the chain goes on for the other '
                         f'cells\n')
                lf.flush()
                continue
            if rc == 3 and chain:
                n_noinput += 1                # nothing to do for this item in this step: the chain goes on (DESIGN 12)
                continue
            if rc != 0:
                status = s
                stopped = True
                break
    if chain:
        # entries of this attempt and the earlier ones it kept; after a stop, the later ones are stale (an earlier attempt's)
        steps_now = steps[:ran_to + 1] if stopped else steps[:len(argvs)]
    refused = ((carried if cellwise else []) + refused_cells_of(steps_now)) if chain else []
    if chain and status == 'done' and not_allowed_steps(steps_now):
        status, rc = NOT_ALLOWED, 2           # ran to its end with steps not yet allowed to write production: never done
    elif chain and status == 'done' and refused:
        status, rc = CELLS_REFUSED, 2         # ran to its end with refused cells: complete with N refused, never done
    elif chain and status == 'done' and n_noinput == len(argvs):
        status = 'no-input'                   # every step had nothing to do
    if status == 'error' and attempts <= int(j.get('retry', 0)):
        status = 'queued'                       # retried by the next free worker
    elif status == 'error':
        status = 'failed'
    if chain:
        rec.update(refused_cells=refused, refused_by_cell=refused_by_cell(refused),
                   summary=chain_outcome(status, steps_now, len(argvs), carried if cellwise else ()))
    if chain and j.get('chain_finally') and status != 'queued':
        # closing steps (runner.CHAIN_FINALLY): whatever the chain's outcome; they read it from the record ({record})
        _closing_steps(j, it, ipath, rec, log, host, lane, attempts, status, rc, head, root)
    rec.update(status=status, rc=rc, finished=_now())
    _wjson(ipath, rec)


def hold(job, on=True):
    p = os.path.join(job_dir(job), 'HOLD')
    if on:
        open(p, 'w').write(_now() + '\n')
    elif os.path.exists(p):
        os.remove(p)


def drain(job, host):
    open(os.path.join(job_dir(job), f'DRAIN.{host}'), 'w').write(_now() + '\n')


def retry(job, which=('failed',), start=True, code=None):
    """Re-queue items whose status is in ``which`` (e.g. failed, refused) and start a supervisor again. A chain item
    keeps its per-step record and runs the steps ``rerun_steps`` names. ``code`` (`run retry --code COMMIT`): the job's
    steps run from that commit from now on (``repin_code``), when at least one item is re-queued. Refused, nothing changed,
    when the folder the job was submitted from is gone (its supervisor and workers start there)."""
    todo = [it for it in items(job) if item_state(job, it).get('status') in which]
    pkg = load_job(job)['pkg_root']
    if todo and not os.path.isdir(os.path.join(pkg, 'exopipe', 'phase3')):
        raise SystemExit(f'refused: {pkg}, the folder {job} was submitted from, no longer holds exopipe/phase3: make it again '
                         f'(git worktree add) or submit the items as a new job')
    if todo and code:
        repin_code(job, code)
    n = 0
    for it in todo:
        st = item_state(job, it)
        if st.get('status') in which:
            st.update(status='queued', attempts=0)
            _wjson(os.path.join(job_dir(job), 'items', f'{_safe(it)}.json'), st)
            n += 1
    if n and start:
        start_supervisor(job)
    return n


def reorder(job, first):
    """Move the given items to the front of the run order (takes effect at the next claim; nothing restarts)."""
    cur = items(job)
    first = [x for x in first if x in cur]
    new = first + [x for x in cur if x not in first]
    tmp = os.path.join(job_dir(job), f'items.txt.tmp.{os.getpid()}')
    with open(tmp, 'w') as f:
        f.write(''.join(f'{it}\n' for it in new))
    os.replace(tmp, os.path.join(job_dir(job), 'items.txt'))
    return len(first)


def list_jobs(n=20):
    """The latest job ids (directories holding a job.json; the code-worktree root and other entries are skipped)."""
    root = jobs_root()
    if not os.path.isdir(root):
        return []
    return sorted(x for x in os.listdir(root)
                  if not x.startswith(('_', '.')) and os.path.isfile(os.path.join(root, x, 'job.json')))[-n:]


def _now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
