"""exopipe3 drive - the per-hour driver: each hour's chain as Slurm jobs over the stage records, and the periodic jobs.

    exopipe3 drive loop --nodes deep                     # the driver: a pass each driver.POLL_S s (one driver at a time)
    exopipe3 drive tick --nodes deep                     # one pass
    exopipe3 drive tick --dry-run --epochs 13h_2026-04-19 --nodes lwacalim07 --partition lowprio
                                                         # what one pass would submit for that hour: nothing submitted,
                                                         # cancelled or written
    exopipe3 drive add --epochs @backlog.txt             # hours of the archive (tier 'backlog'), run newest night first
    exopipe3 drive add --epochs 13h_2026-11-30 --bp-table /lustre/pipeline/calibration/results/<...>.B.flagged
                                                         # with front.ENABLED: from v2 Phase 1; on its CPU route
                                                         # calibrated with this bandpass table (required; it must exist),
                                                         # on its GPU route without --bp-table: the calibration record of
                                                         # the night names it (front.CAL_RECORDS)
    exopipe3 drive add --epochs 13h_2026-11-30 --phase1-root /lustre/pipeline/exopipe/phase1
                                                         # from ORCA's Phase 1 output (after the cutover): the front
                                                         # end's wideband step, Phase 2 and copy-out, then Phase 3
    exopipe3 drive retry --epochs 13h_2026-11-30         # a finished hour that ended refused or failed: run it again from
                                                         # the step that ended it
    exopipe3 drive status [--epochs E] [--all]           # hours waiting or in flight (--all: finished ones too), live jobs
    exopipe3 drive retention-skip --epochs 13h_2026-11-30 --reason "why"
                                                         # an ended hour whose production record fails: finish it without
                                                         # one (the skip, its reason and user kept in the hour's record)
    exopipe3 drive stage JOB ITEM K | finally JOB ITEM   # the body of a Slurm job (submitted by the driver, not by hand)
    exopipe3 drive front-stage EPOCH STAGE               # the body of a front-end stage job (core/front.py: plan,
                                                         # p1.<subband>, wb, p2, p2out; submitted by the driver, not by hand)

Inputs:  hours <LST>_<date> found by discovery (driver.FIRST_NIGHT; Phase 2's last write, driver.PHASE2_READY_FILE), just recorded
         by the array (front.RAW_FIRST_NIGHT; core/new_hours.py) or added with `drive add`; the runner's chain record of each
         hour (runner.JOBS_ROOT/<job>/items/<epoch>.json); squeue and sacct of the user's jobs.
         --set / --config / --ruling-for are forwarded into every step command (as `run submit` does), except the settings of the
         driver's own sections, driver.* and front.*, and a --config file with only such settings; every step command gets --resume;
         --parity and --injected are refused (such runs are `run submit` jobs).
Outputs: driver state under driver.ROOT (hours/, finished/, periodic.json, requests/, last_pass.json, alarms.log, LOCK); one runner
         job record per hour (`exopipe3 run status <job>` shows it); Slurm jobs <driver.JOB_PREFIX><epoch>.s<k> (stage k),
         .fin (the closing steps: the peel measurements and the email) and periodic.<name>; with front.ENABLED, the front end of
         each added hour (core/front.py: v2 Phase 1 per subband, the wideband step, Phase 2 --defer_email; jobs
         <prefix><epoch>.p1.<subband>, .wb, .p2; records under driver.ROOT/front/<epoch>/; Phase 1 and Phase 2 products
         under the write roots of core/front.roots: the test roots in the refactor window, paths.PHASE1_ROOT / PHASE2_ROOT
         after the cutover).
Failure modes: a second driver (`drive loop` / `drive tick` exit 75, driver.EXIT_LOCK_HELD: the LOCK is held - a wait, the
service restarts on it); a partition of driver.PARTITIONS (or --partition) that sinfo does not list
for this user - the Slurm configuration not applied, or a group not allowed (`drive loop` and `drive tick` refuse, exit 2,
naming it; in a pass, the hours of its tier wait); front.RAW_FIRST_NIGHT set with a front end that would refuse every new hour (the
same: exit 2, naming why), or while the recorders' folder cannot be read (exit 74, driver.EXIT_LATER: the service tries again);
squeue failing (that pass does nothing); no partition for a tier, no node, no space (the hour waits, with the reason in `drive
status`); a stage ending error / killed / timeout / out of memory (the chain is resubmitted from it, driver.RETRY times, then the
hour ends 'failed' and its closing steps run); a refused stage (the hour ends 'refused'); a failed production record (an ALARM
line, tried again with back-off; `drive retention-skip`).
Design: core/driver.py.
"""
import os

SUMMARY = 'per-hour driver: Slurm jobs per night-hour chain over the stage records; periodic jobs'
TIERS = None
SELECTORS = ()
WRITES = False
CONFIG = ('driver', 'runner', 'front')


def add_arguments(p):
    p.add_argument('action', choices=['loop', 'tick', 'add', 'retry', 'retention-skip', 'status', 'stage', 'finally',
                                      'front-stage'])
    p.add_argument('job', nargs='?', help='runner job id (stage, finally); the hour <LST>_<date> (front-stage)')
    p.add_argument('item', nargs='?', help='the hour <LST>_<date> (stage, finally); the stage p1.<subband>, wb or p2 '
                                         '(front-stage)')
    p.add_argument('step', nargs='?', type=int, help='chain step index, 0-based (stage)')
    p.add_argument('--epochs', help='hours <LST>_<date>: list or @file (add, retry, retention-skip, status; tick, loop: add '
                                    'them as backlog first, with no bandpass table: with front.ENABLED such an hour is '
                                    'refused on the CPU route, use drive add --bp-table)')
    p.add_argument('--phase1-root', help='add: the hours enter the front end at the wideband step, from the latest Phase 1 '
                   'run <root>/<LST>/<date>/Run_* (ORCA\'s Phase 1 output of a production night); refused in the refactor '
                   'window when the root is a production root')
    p.add_argument('--bp-table', help='add: the bandpass table Phase 1 of these hours calibrates with (with front.ENABLED, CPU '
                   'route only; it '
                   'must exist, and an hour with none is refused at its first start; not checked otherwise); retry: another '
                   'table, for an hour that waits or ended with no subband done and no image in its Phase 1 run')
    p.add_argument('--tier', default='backlog', choices=['backlog', 'night'], help='tier of hours added (add, tick --epochs)')
    p.add_argument('--nodes', help='nodes an hour may run on: a site pool name or host[,host] (default driver.NODE_POOL)')
    p.add_argument('--partition', help='Slurm partition of every job (default driver.PARTITIONS per tier)')
    p.add_argument('--code', metavar='COMMIT', help='every step of a newly started hour runs from a read-only worktree of '
                                                   'COMMIT (the runner\'s --code); retry: the retried hours\' steps run '
                                                   'from it from now on (runner.repin_code; an hour that ended not-allowed '
                                                   'needs the commit whose allowance lets its steps write)')
    p.add_argument('--interval', type=float, help='s between passes (loop; default driver.POLL_S)')
    p.add_argument('--all', action='store_true', help='finished hours too (status)')
    p.add_argument('--reason', help='retention-skip: why the hour is finished without its production record (required)')


def default_out(args):
    return '/tmp'


def _epochs(spec):
    from exopipe.phase3.core import cells
    try:
        return cells.expand_epochs(spec)
    except ValueError as e:
        raise SystemExit(f'refused: {e}')


def _pass(args, dry):
    from exopipe.phase3.core import driver
    from exopipe.phase3.steps.run import forward_argv
    return driver.Pass(dry=dry, nodes=args.nodes, partition=args.partition, forward=forward_argv(args), code=args.code)


def _lock(action):
    """The driver's LOCK, or None (printed) when another driver holds it: the caller exits driver.EXIT_LOCK_HELD."""
    from exopipe.phase3.core import driver
    try:
        return driver.Lock()
    except driver.LockHeld as e:
        import sys
        print(f'LOCK HELD: drive {action}: {e}; exit {driver.EXIT_LOCK_HELD}', file=sys.stderr, flush=True)
        return None


def run(args, run):
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import driver, new_hours, slurm
    a = args.action
    if getattr(args, 'injected', False) or getattr(args, 'parity', False):
        raise SystemExit('refused: the driver runs the production chain; an injected or parity run is a `run submit` job')
    if args.bp_table and a not in ('add', 'retry'):
        raise SystemExit('--bp-table is an option of drive add and drive retry')
    if args.bp_table and CFG.front.PHASE1_ROUTE == 'gpu':
        raise SystemExit('refused: --bp-table: on the GPU route (front.PHASE1_ROUTE) the calibration record of the night names the table')
    if a == 'stage':
        if not (args.job and args.item and args.step is not None):
            raise SystemExit('drive stage needs JOB ITEM K')
        return driver.run_stage(args.job, args.item, args.step)
    if a == 'front-stage':
        if not (args.job and args.item):
            raise SystemExit('drive front-stage needs EPOCH STAGE')
        from exopipe.phase3.core import front
        return front.run_stage(args.job, args.item)
    if a == 'finally':
        if not (args.job and args.item):
            raise SystemExit('drive finally needs JOB ITEM')
        return driver.run_finally(args.job, args.item)
    if a == 'status':
        import getpass
        live = slurm.live(getpass.getuser())
        for line in driver.status_lines(live, _epochs(args.epochs) if args.epochs else None, finished=args.all):
            print(line)
        if live is None:
            print('(squeue failed: live jobs not shown)')
        return 0
    if a in ('add', 'retry'):
        if not args.epochs:
            raise SystemExit(f'drive {a} needs --epochs')
        eps = _epochs(args.epochs)
        if args.phase1_root and a != 'add':
            raise SystemExit('--phase1-root is an option of drive add')
        if args.phase1_root and args.bp_table:
            raise SystemExit('--bp-table does not go with --phase1-root: no Phase 1 runs')
        if args.bp_table is not None and not os.path.exists(args.bp_table):
            raise SystemExit(f'refused: the bandpass table {args.bp_table!r} (--bp-table) does not exist')
        if args.dry_run:
            print(f'DRY-RUN drive {a}: {", ".join(eps)}')
            return 0
        code = None
        if a == 'retry' and args.code:             # the full sha now: a branch that moves later does not change the request
            from exopipe.phase3.core import runner
            code = runner.ensure_code_worktree(args.code)[0]
        p = driver.request(a, eps, args.tier if a == 'add' else None, args.phase1_root, code=code,
                           bp_table=args.bp_table)
        print(f'drive {a}: {len(eps)} hour(s) requested ({p}); the driver applies it at its next pass')
        return 0
    if a == 'retention-skip':
        if not args.epochs or not (args.reason or '').strip():
            raise SystemExit('drive retention-skip needs --epochs and --reason')
        if args.phase1_root:
            raise SystemExit('--phase1-root is an option of drive add')
        eps = _epochs(args.epochs)
        if args.dry_run:
            print(f'DRY-RUN drive retention-skip: {", ".join(eps)} ({args.reason.strip()})')
            return 0
        p = driver.request(a, eps, reason=args.reason.strip())
        print(f'drive retention-skip: {len(eps)} hour(s) requested ({p}); the driver applies it at its next pass to each '
              f'hour waiting for its production record')
        return 0
    eps = _epochs(args.epochs) if args.epochs else ()
    if a in ('tick', 'loop'):
        later = new_hours.away()
        why = later or driver.partitions_refusal(_pass(args, False)) or new_hours.refusal(args.partition)
        if why and args.dry_run:
            print(f'without --dry-run, drive {a} refuses: {why}', flush=True)
        elif later:
            print(f'drive {a}: {later}; nothing submitted', flush=True)
            return driver.EXIT_LATER
        elif why:
            from exopipe.phase3.core.record import Refusal
            raise Refusal(f'drive {a}: {why}; nothing submitted')
    if a == 'tick':
        if args.dry_run:
            driver.tick(_pass(args, True), eps, args.tier)
            return 0
        lock = _lock(a)
        if lock is None:
            return driver.EXIT_LOCK_HELD
        try:
            driver.tick(_pass(args, False), eps, args.tier)
        finally:
            lock.release()
        return 0
    if a == 'loop':
        if args.dry_run:
            raise SystemExit('drive loop has no dry run: use `drive tick --dry-run`')
        lock = _lock(a)
        if lock is None:
            return driver.EXIT_LOCK_HELD
        try:
            if eps:
                driver.request('add', eps, args.tier)
            driver.loop(lambda: _pass(args, False), args.interval)
        finally:
            lock.release()
        return 0
    raise SystemExit(f'unknown action {a}')
