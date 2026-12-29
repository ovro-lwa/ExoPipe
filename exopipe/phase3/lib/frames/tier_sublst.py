"""exopipe3 frames --tier sublst - sub-LST (10-minute sidereal window) frames.

Stages (always run in the order of frames_sublst.ORDER; defaults per operating mode in frames_sublst.STAGES):
  stack     PER HOUR (--epochs <LST>_<date>): the night's window stacks through the ONE wrapper of lib/masters/tier_sublst.py
            (crosscheck decision 6; config section masters_sublst): its 'admit' (the job-list rules of
            sublst_run_lst_nocat.sh:82-186) then its 'stack' (clv15/phase3_sublst_stack.py in place, Stokes I then V).
            Called as tier_sublst.stack_night(run, lst, night, ...): units, products and content tests are the masters
            wrapper's (admit_<LST>_<night> with its plan under <out>/_plans/, stack_<LST>_<night>_<sb>; classes
            sublst_job_plan, sublst_window*, sublst_admission, sublst_fluxdc_record), recorded under <out>/_records/frames/.
  nonmember-list  PER HOUR, on request (in no default), before stack: puts ONE night on the non-member nights list
            (<paths.OPS_ROOT>/sublst_nonmember_nights.txt, the one switch production's readers and the stack admission
            read) when a subband of the night has no usable qa3_scale in the frozen deep weights - locked, once, recorded;
            nothing is written when not needed or already listed. lib/masters/sublst_nonmember.list_night (rules
            L-1..L-6 there), unit nonmember-list_<LST>_<night>.
  nonmember PER HOUR, on request (in no default): the arm-A residuals of ONE night that is NOT in the installed window
            Masters (Gregg 2026-11-12: nights that are not in a Master are searched as non-members against the frozen
            Masters) - residual = the night's window stack minus the installed window Master <root>/<LST>_masters/...,
            no other night's stack read. Through lib/masters/sublst_nonmember.nonmember_night (unit of work, inputs,
            outputs and failure modes N-1..N-12 in that module): units nonmember_<LST>_<night>_<sb>, one per subband of
            the night's plan, outputs <root>/<LST>/<LST>_<night>/<sb>/<S>/..._w<k>_resid_loo.fits
            [sublst_nonmember_residual], recorded under <out>/_records/frames/. A night that IS in the Masters refuses
            (its residual is `masters --tier sublst --stages loo`), as does a missing installed Master or an incomplete
            stack of the night.
  wideband  Red/Green/Blue windows = inverse-variance stacks of the member subband windows, both residual sets:
            clv15/phase3_sublst_wideband.py in place (site PYTHON['default']), one process per (group, night),
            frames_sublst.WIDEBAND_PARALLEL at a time. Gates: arm A complete for every member subband (the done record of
            `masters --tier sublst --stages loo`, unit loo_<LST>_<sb>; frames_sublst.LOO_EVIDENCE='log' reads production's
            SUBLST-LOO lines instead) and the x2 refine complete (S-G8: <LST>_x2/logs/<LST>_<sb>.log newer than the
            subband's newest window stack ends 'refused=0', or exopipe_ops/sublst_refine_approved.py accepts its refusals).
            Per hour with ONE night, arm A of a member subband is judged by the record of the night's own unit
            nonmember_<LST>_<night>_<sb> (stage nonmember, under this root) where this root holds one: done passes, any
            other status refuses; a subband without such a record (the batch stage wrote its residuals) keeps the
            LST-wide evidence above (night_arm_a_complete, wideband_arm_a). The record is read against the night's job
            plan where this root holds it: a subband with a stack job in the plan needs the record (a missing one
            refuses, the LST-wide record does not stand in), done for every Stokes the plan owes; and a done record
            older than the night's newest window stack of the subband refuses. Per hour, a member of
            frames_sublst.WIDEBAND_OPTIONAL (18 MHz) whose unit of the night was refused as a whole (any gate, N-1 to
            N-12) is left out of its groups instead of refusing them, when no residual of that night at the subband is on
            disk and the refusal is newer than the night's stacks, the subband's window Masters there and the exclusion
            list (Gregg 2026-10-17: Red is built from the other 4 subbands, as the all-nights path does at S-G9;
            optional_member_left_out). Per hour, a group where
            the night IS in the window Masters of any member subband (sublst_nonmember.band_member) ends no-input before
            these gates: its windows stack that subband's batch residuals, so they are the batch chain's (Gregg
            2026-11-13).
            Outputs <root>/<LST>/<LST>_<night>/<G>/<S>/sublst_<LST>_<night>_<G>_<S>_w<k>{,_pb,_nframes,_resid_loo}.fits and
            <root>/<LST>_x2/.../..._resid_loo.fits [sublst_wideband]; logs <root>/<LST>/logs/wideband_<LST>_<G>_<night>.log.
            Per hour: the epoch's night; intermittent: every night (or --nights), and a group with no window over the LST
            refuses (S-G10). A (LST, group, night) excluded under core.exclusions is not passed to the engine.
            REQUIRED MEMBERS (the engine since clv15 582c92e, 2026-10-23; Gregg 2026-10-23 "If a subband is missing the
            wideband does not get created", 18 MHz the one exception): per Stokes a window is built only when every member
            but 18 MHz has that Stokes' five products and its V stack; a refused (window, Stokes) is the engine's
            REFUSED-INCOMPLETE line, recorded as an item refusal (gate S-G9), and a window built in one Stokes only
            ('(Stokes X only)') records that Stokes' products. Every engine log is reconciled with its final count line
            (SUBLST-WIDEBAND ... refused_incomplete=; wideband_outcome).
  tree      tree B for the 10-minute search: clv15/phase3_sublst_tenmin_tree.py in place (site PYTHON['py36']), one process
            per band (15 subbands + Red/Green/Blue). Outputs <root>/tenmin_root_x2/<LST>_<band>/{frames.csv, subtracted/
            links, bin_masters/PB_bin<k>_<band>.fits} or NO_WINDOWS.txt [tenmin_tree].
  tree-nonmember  PER HOUR, on request (in no default), after the night's x2 refine (`flow --tier sublst --stages
            refine-nonmember`): the entry of ONE night of co-add weight 0 in the tree of each band that has an x2 residual
            of the night - its links, its rows in frames.csv (the builder's order, the other rows byte for byte), PBNNIGHT
            (and the header, when the night is the earliest of a window) of the window primary-beam maps, whose pixels a
            weight-0 night does not change. lib/frames/sublst_tree_nonmember.py (unit of work, inputs, outputs and failure
            modes T-1..T-8 in that module): units <LST>_tree-nonmember_<band>_<night> [tenmin_tree]. A member night
            refuses and names the stage `tree`. One writer per band's tree: the lease <tree>/.leases/<LST>_<band>, which
            the stage `tree` takes too.
  searchframes  optional: REFUSED in the window (crosscheck decision 6, group 14: `search --tier sublst` stays the producer
            of the sub-LST search frames; a frames-only call needs the frames_only seam, frames.md B1/B15).
  verify    content test (b) of exopipe_ops/sublst_reserve_test_residuals.py, ported (R1 per-night rule + LOONCOAD, R2
            completeness, R3 wideband members, plus the cards of every residual) [sublst_residual_set], and every band's
            tree [tenmin_tree].

Per hour vs intermittent (DESIGN 12): --epochs 09h_2025-01-01 (per hour; default stages: stack) or --cells with night cells;
--lsts 09h (intermittent; default stages: wideband,tree,verify; --nights narrows wideband). The per-hour chain is
`frames --stages stack` -> `flow --tier sublst` (x2 refine, GPU) -> `frames --stages wideband,tree,verify`; arm A
(window masters + leave-one-out residuals) is `masters --tier sublst --stages loo` (intermittent, LST-wide).

Roots: the sub-LST root is --out (default paths.SUBLST_ROOT, production; refused while paths.PRODUCTION_WRITES is False):
<root>/<LST>/ (stacks, arm-A residuals, wideband), <root>/<LST>_x2/ (arm B, wideband set B), <root>/<LST>_masters/,
<root>/tenmin_root_x2/, as production. A non-production --out holds only what earlier steps wrote into it (masters stacks
and loo, flow refine) - nothing is read from production implicitly. --sublst-mirror (frames-only parity runs on production
inputs) first symlinks the production inputs a stage reads but the root lacks (one link per file, never over a real file;
symlinks in a directory an engine writes into are removed first, so no engine writes through a link into production);
use it with --parity.

Failure modes (exit 2 = refused, the gate named): a site PYTHON key missing; an override of a PROTECTED key; a production
root while paths.PRODUCTION_WRITES is False; exclusion list missing (C-09); masters wrapper refusals (G-S01..G-S09);
the nonmember stage's refusals (N-1..N-12 of lib/masters/sublst_nonmember.py: excluded night, no plan or incomplete stack
of the night, a member night, a missing or unusable installed window Master, differing flux scales, earlier residuals);
arm A incomplete (no masters loo record / log line); S-G8 x2 refine incomplete or older than the stacks; wideband engine
REFUSED (S-G9: mixed or disagreeing flux scales, shapes); S-G10 no window of a group over the LST; tree engine REFUSED
(S-G11); S-G12 (production's run-starts-clean rule) products of an earlier run where a unit writes, no record of this unit
lists them and no --fresh, or - after the wideband engine - any file in the unit's write directories this run did not write;
searchframes requested; any content test failed (R1-R3 included). Exit 1 also when a wideband log disagrees with its count
line. Exit 3: every unit had nothing to do.
"""
import glob
import os
import re
import sys
import threading
import time

TIER = 'sublst'
SUMMARY = 'sub-LST: night window stacks (per hour, via masters), wideband windows, tree B, content test (b)'
_GROUPS_ALL = ('Red', 'Green', 'Blue', 'Full')
_PRINT_LOCK = threading.Lock()


# =====================================================================================================================
# Helpers shared with tier_snapshot.py
# =====================================================================================================================

def cfg():
    from exopipe.phase3.config import CFG
    return CFG


def say(msg):
    with _PRINT_LOCK:
        print(msg, file=sys.stderr, flush=True)


def plan(msg):
    with _PRINT_LOCK:
        print(msg, flush=True)


def split_list(v):
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        out = []
        for x in v:
            out += split_list(x)
        return out
    return [x.strip() for x in str(v).split(',') if x.strip()]


def requested_stages(args, order, default):
    """The stages to run, in ``order``: --stages (or ``default``), cut by --from / --until (steps/frames.py adds the flags,
    dest from_stage / until_stage)."""
    order = list(order)
    req = split_list(getattr(args, 'stages', None)) or list(default)
    frm, until = getattr(args, 'from_stage', None), getattr(args, 'until_stage', None)
    unknown = [s for s in req + [x for x in (frm, until) if x] if s not in order]
    if unknown:
        raise ValueError(f'unknown stage(s) {unknown}; stages in order: {", ".join(order)}')
    lo = order.index(frm) if frm else 0
    hi = order.index(until) if until else len(order) - 1
    sel = [s for i, s in enumerate(order) if s in req and lo <= i <= hi]
    if not sel:
        raise ValueError(f'no stage selected (stages in order: {", ".join(order)})')
    return sel


def production_roots():
    C = cfg()
    extra = tuple(getattr(getattr(C, 'frames', None), 'EXTRA_PRODUCTION_ROOTS', ()) or ())
    p = C.paths
    return tuple(p.PRODUCTION_ROOTS) + extra + (p.SUBLST_ROOT, p.SNAPSHOT_CUBES_ROOT, p.SNAPSHOT_FLEET_OUT,
                                                p.SNAPSHOT_FLOW_ROOT, p.OPS_ROOT)


def production_root_of(path):
    rp = os.path.realpath(path)
    for root in production_roots():
        r = os.path.realpath(root)
        if rp == r or rp.startswith(r.rstrip('/') + '/'):
            return root
    return None


def refuse_production_writes(paths):
    """README rule 10: while paths.PRODUCTION_WRITES is False nothing is written under a production root (incl. the
    tiers' roots that paths.PRODUCTION_ROOTS does not list yet: OPS_ROOT, SNAPSHOT_FLEET_OUT; spec B8) - unless the run's
    own allowance key opens the path (CFG.run_writes_allowed: a per-hour chain step's key in paths.PRODUCTION_WRITES_ALLOWED,
    R-GREGG-20261214-PERHOUR-SIZE-RULE-EXTENSION-AND-PUBLISH-ALLOWANCE-APPROVED; no key = the flag alone, as before)."""
    from exopipe.phase3.core.record import Refusal
    if cfg().paths.PRODUCTION_WRITES:
        return
    for p in paths:
        root = production_root_of(p)
        if root and not cfg().run_writes_allowed(p):
            raise Refusal(f'this run would write under the production root {root} ({p}), paths.PRODUCTION_WRITES is '
                          f'False (refactor window) and paths.PRODUCTION_WRITES_ALLOWED does not open it to '
                          f'{cfg().allow_key!r}: pass --out (and --work) to your own roots')


def check_overrides(sections):
    """config.py refuses --set/--config on a PROTECTED_KEYS key already; checked again here so a programmatic CFG.set
    (tests, wrappers) cannot reach an engine literal either."""
    from exopipe.phase3.core.record import Refusal
    C = cfg()
    for o in C.overrides:
        sec, _, rest = o[0].partition('.')
        key = re.split(r'\[', rest, 1)[0]
        if sec in sections and key in (getattr(getattr(C, sec), 'PROTECTED_KEYS', ()) or ()):
            raise Refusal(f'{sec}.{key} is protected (an engine literal or a pinned input): no override can change it')


def interpreter_key(section, engine_name):
    return getattr(cfg(), section).INTERPRETER[engine_name]


def legacy_script(root_name, fname):
    from exopipe.phase3.core import env
    from exopipe.phase3.core.record import Refusal
    try:
        root = env.legacy_root(root_name)
    except KeyError as e:
        raise Refusal(str(e))
    p = os.path.join(root, fname)
    if not os.path.isfile(p):
        raise Refusal(f'in-place code {p} not found (refactor window, DESIGN 11.1)')
    return p


def check_interpreter(key):
    """(ok, detail) for a site PYTHON key (dry-run gate)."""
    from exopipe.phase3.core import legacy
    try:
        py = legacy.interpreter(key)
    except Exception as e:
        return False, str(e)
    return os.access(py, os.X_OK), py


def engine(script, args_, python, log, unit=None, env=None, refusal_codes=(2,), refusal_text=None):
    """One in-place engine run through core.legacy.run (the one child runner). Returns (res, lines) where lines are the
    lines THIS call appended to ``log`` (legacy.run appends, with a header line). refusal_text: what in the output marks a
    failed call as a refusal (default legacy.run's). A failed call is judged by its OWN last lines (judge_own_lines)."""
    from exopipe.phase3.core import legacy
    os.makedirs(os.path.dirname(log), exist_ok=True)
    off = os.path.getsize(log) if os.path.exists(log) else 0
    kw = {} if refusal_text is None else {'refusal_text': tuple(refusal_text)}
    res = legacy.run(script, list(args_), python=python, env=env or {}, log=log, unit=unit, refusal_codes=refusal_codes,
                     **kw)
    with open(log, errors='replace') as f:
        f.seek(off)
        lines = f.read().splitlines()
    judge_own_lines(res, lines, script, refusal_codes, refusal_text)
    return res, lines


def judge_own_lines(res, lines, script, refusal_codes, refusal_text=None):
    """legacy.run judges a call that failed outside its refusal codes (refused or error) by the last lines of the WHOLE log,
    and these logs are appended across calls: an earlier call's refusal line would make this call's crash a refusal. Re-judge
    it by THIS call's own last lines - legacy.run's rule, texts and window (its refusal_text and tail_lines defaults, read from
    its signature) - and the reason as legacy.run words it. Exit 0, an exit in refusal_codes, a B-30 fallback refusal and a
    refused memory map of a Lustre file (both sticky) are left as legacy.run judged them. (The fix in core would be
    legacy.run reading its tail from after its own header line; then this is a no-op.)"""
    import inspect
    from exopipe.phase3.core import legacy
    if res.rc == 0 or res.rc in tuple(refusal_codes) or res.fallback_refusals or getattr(res, 'map_refusals', None):
        return
    par = inspect.signature(legacy.run).parameters
    texts = tuple(refusal_text) if refusal_text is not None else tuple(par['refusal_text'].default)
    own = lines
    for i, l in enumerate(lines[:3]):                 # this call's text starts with legacy.run's '===== <UTC> <argv>' line
        if l.startswith('===== '):
            own = lines[i + 1:]
            break
    tail = own[-int(par['tail_lines'].default):]
    hit = next((t for t in texts if any(t in l for l in tail)), None)
    if (hit is not None) == bool(res.refused):
        return
    res.refused = hit is not None
    line = next((l.strip()[:200] for l in reversed(tail) if hit and hit in l), '')
    res.reason = f'{os.path.basename(script)} exit {res.rc}' + (f' ({hit}: {line})' if hit else ' - error')


def refusal_line(lines, res):
    ref = [l.strip() for l in lines if re.match(r'^(?:\w+Error: )?REFUS(?:ED|ING)\b', l.strip())]
    if ref:
        return ref[-1][:600]
    return res.reason or f'exit {res.rc}'


def unlink_symlinks(d, pattern='*'):
    n = 0
    for p in glob.glob(os.path.join(d, pattern)):
        if os.path.islink(p):
            os.unlink(p)
            n += 1
    return n


def link_tree(src, dst, include):
    """Symlink mirror: dst/rel -> src/rel for every file under src with include(rel) true, unless dst/rel exists."""
    n = 0
    if not os.path.isdir(src) or os.path.realpath(src) == os.path.realpath(dst):
        return 0
    for dp, _, fns in os.walk(src):
        rel = os.path.relpath(dp, src)
        for fn in fns:
            r = os.path.normpath(os.path.join(rel, fn))
            if not include(r):
                continue
            t = os.path.join(dst, r)
            if os.path.lexists(t):
                continue
            os.makedirs(os.path.dirname(t), exist_ok=True)
            os.symlink(os.path.join(src, r), t)
            n += 1
    return n


def clean_start(run, args, unit, present):
    """S-G12 (nocat:62-68): real files of an earlier run where this unit writes refuse, unless an earlier record of this
    same unit lists them (rebuilt by this step) or --fresh is given (the engine overwrites them)."""
    from exopipe.phase3.core import record
    from exopipe.phase3.core.record import Refusal
    present = sorted(p for p in present if os.path.exists(p) and not os.path.islink(p))
    if not present or getattr(args, 'fresh', False):
        return
    rec = record.load_record(run.out_root, run.step, unit)
    mine = {o['path'] for o in (rec or {}).get('outputs', [])}
    foreign = [p for p in present if os.path.abspath(p) not in mine]
    if foreign:
        raise Refusal(f'S-G12 products of an earlier run present ({len(foreign)}, e.g. {foreign[0]}) that no record of this '
                      f'unit lists - move them aside, or pass --fresh to let the engine overwrite them')


def try_resume(run, args, name, inputs, admitted):
    if not getattr(args, 'resume', False) or getattr(args, 'fresh', False):
        return False
    ok, why = run.resume_check(name, inputs=inputs, admitted=admitted)
    if ok:
        u = run.unit(name)
        u.status, u.reason = 'skipped-valid', why
        say(f'frames: {name} skipped (--resume: {why})')
    return ok


def parallel(fn, items, workers):
    """fn(item) for every item, ``workers`` at a time (threads: the work is in engine subprocesses). A unit's error is in
    its record already; it is printed and the others go on."""
    from exopipe.phase3.core.runner import UnitPool
    if not items:
        return
    with UnitPool(max_workers=max(1, min(int(workers or 1), len(items)))) as ex:
        futs = [ex.submit(fn, it) for it in items]
        for f in futs:
            try:
                f.result()
            except Exception as e:
                say(f'frames: unit error: {type(e).__name__}: {str(e)[:300]}')


def exclusions():
    """What the 10-minute tier admits: its read of the exclusions, per night (core.exclusions.for_tier; the in-place tree and
    wideband read the same way, clv15 3e64f79), and what Phase 2 refused (core.exclusions.admission)."""
    from exopipe.phase3.core import exclusions as ex
    return ex.admission('sublst')


def report(u):
    say(f'frames: {u.name} -> {u.status}' + (f' ({u.reason[:300]})' if u.reason else ''))


def mtime(p, default=0.0):
    try:
        return os.stat(p).st_mtime
    except OSError:
        return default


def newest_mtime(paths, threads=16):
    """max mtime of many files (stat in threads: Lustre metadata latency dominates a serial scan)."""
    from concurrent.futures import ThreadPoolExecutor
    if not paths:
        return 0.0
    with ThreadPoolExecutor(max_workers=min(threads, len(paths))) as ex:
        return max(ex.map(mtime, paths))


def unit_refused(run, name, reason, dry, counter=None, **meta):
    if dry:
        plan(f'  UNIT {name}: WOULD REFUSE - {reason}')
        if counter is not None:
            counter.would_refuse += 1
        return
    with run.unit(name, **meta) as u:
        u.refuse(reason)
    report(u)


def unit_no_input(run, name, reason, dry, counter=None, **meta):
    """A unit with nothing to do (exit 3 when no other unit of the step did anything; the per-hour chain goes on)."""
    from exopipe.phase3.core.record import NoInput
    if dry:
        plan(f'  UNIT {name}: NO-INPUT - {reason}')
        return
    with run.unit(name, **meta) as u:
        raise NoInput(reason)
    report(u)


# =====================================================================================================================
# tier sublst
# =====================================================================================================================

def add_arguments(p):
    S = cfg().frames_sublst
    g = p.add_argument_group('tier sublst (lib/frames/tier_sublst.py; config frames_sublst)',
                             f'--stages of --tier sublst, in order: {",".join(S.ORDER)}; default per hour (--epochs) '
                             f'{",".join(S.STAGES["per-hour"])}, intermittent (--lsts) {",".join(S.STAGES["intermittent"])}')
    g.add_argument('--sublst-groups', metavar='G[,G]',
                   help='wideband groups (default frames_sublst.GROUPS = Red,Green,Blue; Full is not built today)')
    g.add_argument('--sublst-mirror', action='store_true',
                   help='non-production --out: link the production inputs a stage needs but the root lacks (frames-only '
                        'parity runs on production stacks / residuals; spec 7.3)')
    g.add_argument('--supersede', metavar='TAG',
                   help='stages stack and nonmember, with --fresh: move a unit\'s earlier outputs aside under '
                        '<out>/_superseded/<TAG>/ with a sha1 manifest instead of refusing (as `masters --supersede`; the '
                        'stages read it already, the flag was missing here)')
    g.add_argument('--sublst-loo-evidence', choices=('record', 'log'),
                   help="what proves arm A complete before wideband: 'record' = the done masters loo record (default "
                        "frames_sublst.LOO_EVIDENCE), 'log' = production's SUBLST-LOO log lines (parity on production inputs)")


def default_out(args):
    return cfg().paths.SUBLST_ROOT


class _Ctx:
    def __init__(self, args, run):
        self.args, self.run, self.C = args, run, cfg()
        self.S = self.C.frames_sublst
        self.dry = bool(getattr(args, 'dry_run', False))
        self.root = os.path.abspath(run.out_root)
        self.prod = os.path.abspath(self.C.paths.SUBLST_ROOT)
        self.mirror = os.path.realpath(self.root) != os.path.realpath(self.prod) and bool(getattr(args, 'sublst_mirror', False))
        self.scopes = split_list(getattr(args, 'scopes', None))
        self.stokes = [s for s in ('I', 'V') if s in (split_list(getattr(args, 'stokes', None)) or ['I', 'V'])]
        self.workers = getattr(args, 'workers', None)
        self.would_refuse = 0
        self.planned = 0
        self.stages = ()              # the stages of this invocation, set by run()
        self._owed = {}               # night_owed(): one read of a night's job plan per run

    def night_owed(self, lst, night):
        """What ONE night's job plan under this root (the stack's admit record) says the night owes, read once per run:
          ('plan', {subband: [Stokes]})  the stack jobs of the night (lib/masters/sublst_nonmember.night_owed);
          ('none', why)                  this root holds no usable plan of the night (the stack ran elsewhere, or has not
                                         run): the caller keeps the evidence it had without a plan;
          ('unreadable', why)            reading it failed in any other way: the caller refuses on it (a plan that cannot
                                         be read is never taken for 'no plan')."""
        key = (lst, night)
        if key not in self._owed:
            from exopipe.phase3.core.record import Refusal
            from exopipe.phase3.lib.masters import sublst_nonmember as NM
            from exopipe.phase3.lib.masters import tier_sublst as MT
            try:
                self._owed[key] = ('plan', NM.night_owed(self.run, MT.Opts.from_args(self.args), lst, night))
            except (Refusal, SystemExit) as e:
                self._owed[key] = ('none', str(e)[:200])
            except Exception as e:                                        # noqa: BLE001
                self._owed[key] = ('unreadable', f'{type(e).__name__}: {str(e)[:200]}')
        return self._owed[key]

    def lst_dir(self, lst, base=None):
        return os.path.join(base or self.root, lst)

    def x2_dir(self, lst, base=None):
        return os.path.join(base or self.root, f'{lst}_x2')

    def tree_dir(self, base=None):
        return os.path.join(base or self.root, self.S.TREE_SUBDIR)

    def input_base(self, sub):
        """For a dry run / verify: the root that holds an input directory (this root; production when mirroring and absent)."""
        return self.prod if (self.mirror and not os.path.isdir(os.path.join(self.root, sub))) else self.root

    def groups(self):
        g = split_list(getattr(self.args, 'sublst_groups', None)) or list(self.S.GROUPS)
        bad = [x for x in g if x not in _GROUPS_ALL]
        if bad:
            raise ValueError(f'--sublst-groups: unknown group(s) {bad}')
        if self.scopes and any(s in _GROUPS_ALL for s in self.scopes):
            g = [x for x in g if x in self.scopes]
        return g

    def loo_evidence(self):
        v = getattr(self.args, 'sublst_loo_evidence', None) or self.S.LOO_EVIDENCE
        if v not in ('record', 'log'):
            raise ValueError(f'frames_sublst.LOO_EVIDENCE must be record or log, not {v!r}')
        return v

    def gate(self, name, ok, detail):
        if self.dry:
            plan(f'    gate {name}: {"pass" if ok else "WOULD REFUSE"} - {detail}')
            if not ok:
                self.would_refuse += 1
        return ok


def parse_items(args):
    """({lst: [nights]} from --epochs / --cells (night cells), [lsts] from --lsts)."""
    from exopipe.phase3.core import cells
    by = {}
    toks = []
    if getattr(args, 'epochs', None):
        toks += cells.expand_epochs(args.epochs)
    if getattr(args, 'cells', None):
        toks += cells.expand(args.cells, kind='night cell')
    for t in toks:
        lst, night, scope = cells.parse_night_cell(t)
        if scope:
            raise ValueError(f'{t}: a sub-LST frames item is a whole night (<LST>_<date>); narrow bands with --scopes')
        by.setdefault(lst, [])
        if night not in by[lst]:
            by[lst].append(night)
    lsts = [cells.parse_lst(x) for x in cells.expand(getattr(args, 'lsts', None), universe=cells.LSTS, kind='LST')] \
        if getattr(args, 'lsts', None) else []
    return by, lsts


def run(args, run):
    import exopipe.phase3.lib.frames.tests_sublst  # noqa: F401  (registers this tier's content tests)
    ctx = _Ctx(args, run)
    try:
        by_night, lsts = parse_items(args)
        if by_night and lsts:
            raise ValueError('give --epochs/--cells (per hour: nights) or --lsts (intermittent: every night), not both')
        if not by_night and not lsts:
            raise ValueError('tier sublst needs --epochs <LST>_<date> (per hour) or --lsts <LST> (intermittent)')
        mode = 'per-hour' if by_night else 'intermittent'
        stages = requested_stages(args, ctx.S.ORDER, ctx.S.STAGES[mode])
        ctx.stages = tuple(stages)
        ctx.groups()
        ctx.loo_evidence()
        from exopipe.phase3.core import cells
        nights_sel = cells.expand(args.nights) if getattr(args, 'nights', None) else []
        for n in nights_sel:
            cells.parse_date(n)
    except ValueError as e:
        print(f'error: {e}', file=sys.stderr)
        return 1
    check_overrides(('frames_sublst',))
    exclusions()                                      # C-09: a missing exclusion list refuses before anything runs
    if not ctx.dry:
        refuse_production_writes([ctx.root])
    work = {lst: sorted(ns) for lst, ns in by_night.items()}
    for lst in lsts:
        work[lst] = sorted(nights_sel)
    plan(f'frames --tier sublst ({mode}): stages {",".join(stages)}; LSTs {",".join(sorted(work))}; sub-LST root '
         f'{ctx.root}' + (f' (inputs it lacks are linked from {ctx.prod})' if ctx.mirror else
                          (' (PRODUCTION root)' if os.path.realpath(ctx.root) == os.path.realpath(ctx.prod) else ''))
         + ('; DRY RUN (nothing written)' if ctx.dry else ''))
    for lst in sorted(work):
        ns = work[lst]
        for st in stages:
            if st == 'stack':
                stage_stack(ctx, lst, ns)
            elif st == 'nonmember-list':
                stage_nonmember_list(ctx, lst, ns)
            elif st == 'nonmember':
                stage_nonmember(ctx, lst, ns)
            elif st == 'wideband':
                stage_wideband(ctx, lst, ns or None, per_hour=(mode == 'per-hour'))
            elif st == 'tree':
                stage_tree(ctx, lst)
            elif st == 'tree-nonmember':
                from exopipe.phase3.lib.frames import sublst_tree_nonmember
                sublst_tree_nonmember.stage(ctx, lst, ns)
            elif st == 'searchframes':
                unit_refused(run, f'{lst}_searchframes', 'not offered in the window: `search --tier sublst` '
                             '(run_deep_cell(cadence=\'10min\')) stays the producer of the sub-LST search frames '
                             '(crosscheck decision 6, group 14; frames.md B1/B15)', ctx.dry, ctx, tier=TIER)
            elif st == 'verify':
                stage_verify(ctx, lst)
    if ctx.dry:
        plan(f'plan: {ctx.planned} unit(s) of this tier; {ctx.would_refuse} gate(s) would refuse')
        return 2 if ctx.would_refuse else (0 if ctx.planned else 3)
    return None


# ---------------------------------------------------------------------------------------------------------------------
# stage: stack (per hour) - the masters wrapper (crosscheck decision 6)
# ---------------------------------------------------------------------------------------------------------------------

def stage_stack(ctx, lst, nights):
    """The night's window stacks through lib/masters/tier_sublst.stack_night (the ONE wrapper, config masters_sublst):
    its admit unit (admit_<LST>_<night>: the job-list rules of nocat:82-186) and one stack unit per admitted subband
    (stack_<LST>_<night>_<sb>: clv15/phase3_sublst_stack.py in place, Stokes I then V), recorded under this run."""
    from exopipe.phase3.core.record import Refusal
    if not nights:
        unit_refused(ctx.run, f'{lst}_stack', 'the stack stage stacks ONE night per hour: give --epochs <LST>_<date> (or '
                     '--lsts with --nights); every night of an LST is `masters --tier sublst --stages admit,stack`',
                     ctx.dry, ctx, tier=TIER)
        return
    from exopipe.phase3.lib.masters import tier_sublst as MT
    from exopipe.phase3.lib.masters import sublst_nonmember as NM
    sel = [s for s in ctx.C.instrument.ALL_SUBBANDS if not ctx.scopes or s in ctx.scopes]
    for n in nights:
        # a subband where the night IS in the installed window Masters is not restacked: its stacks are the Masters'
        # constituents and its 10-minute products the batch chain's (Gregg 2026-11-13) - one no-input unit each
        # (an excluded subband night is not a member here: the stack's own exclusion refusal judges it; a unit name of its
        # own, never stack_<LST>_<night>_<sb>, whose record would shadow the batch stack's done record)
        try:
            member = {sb: m for sb in sel for m in [NM.member_unless_excluded(ctx.root, lst, sb, n)] if m}
        except Refusal as e:
            unit_refused(ctx.run, f'stack-member_{lst}_{n}', str(e), ctx.dry, ctx, tier=TIER, lst=lst)
            continue
        for sb, m in sorted(member.items()):
            unit_no_input(ctx.run, NM.member_stack_unit_name(lst, n, sb), NM.member_why(lst, n, sb, m), ctx.dry, ctx,
                          tier=TIER, lst=lst, subband=sb, master_member=[list(x) for x in m])
        if member and len(member) == len(sel):
            continue
        sbs = [s for s in sel if s not in member] if member else (sel or None)      # (sel or None): as before
        if ctx.dry:
            plan(f'  STAGE stack {lst}_{n}: lib/masters/tier_sublst.stack_night (admit + stack; config masters_sublst) '
                 f'into {ctx.root}')
        try:
            res = MT.stack_night(ctx.run, lst, n, sublst_root=ctx.root, subbands=sbs, stokes=tuple(ctx.stokes),
                                 workers=ctx.workers, fresh=bool(getattr(ctx.args, 'fresh', False)),
                                 supersede=getattr(ctx.args, 'supersede', None),
                                 resume=bool(getattr(ctx.args, 'resume', False)))
        except (Refusal, SystemExit) as e:
            unit_refused(ctx.run, f'{lst}_{n}_stack', f'masters sub-LST wrapper: {e}', ctx.dry, ctx, tier=TIER)
            continue
        if ctx.dry:
            ctx.planned += 1
            ctx.would_refuse += int(res.get('would_refuse') or 0)
        else:
            say(f'frames: stack {lst}_{n}: {len(res.get("stack_units", []))} stack unit(s), {len(res.get("jobs", []))} '
                f'job(s), left out: {"; ".join(res.get("left_out") or []) or "none"}')


# ---------------------------------------------------------------------------------------------------------------------
# stage: nonmember (per hour) - the masters wrapper's residual of a night that is not in the window Masters
# ---------------------------------------------------------------------------------------------------------------------

def stage_nonmember_list(ctx, lst, nights):
    """Put the named night(s) on the non-member nights list when the stack admission needs them there, through
    lib/masters/sublst_nonmember.list_night (rules L-1 .. L-6 there): one unit nonmember-list_<LST>_<night>. Writes nothing
    when every subband has a usable qa3_scale in the frozen deep weights, or when the night is listed already. A line of
    the list switches the admission of the night in EVERY subband, so the step always decides from every subband:
    --scopes does not narrow it."""
    from exopipe.phase3.core.record import Refusal
    if not nights:
        unit_refused(ctx.run, f'{lst}_nonmember-list', 'the nonmember-list stage lists ONE named night: give --epochs '
                     '<LST>_<date> (or --lsts with --nights)', ctx.dry, ctx, tier=TIER)
        return
    from exopipe.phase3.lib.masters import sublst_nonmember as NM
    if ctx.scopes:
        say(f'frames: nonmember-list {lst}: --scopes is not applied (a line of the list is per LST and night: every '
            f'subband is read)')
    for n in nights:
        try:
            res = NM.list_night(ctx.run, lst, n)
        except (Refusal, SystemExit) as e:
            unit_refused(ctx.run, NM.list_unit_name(lst, n), f'masters sub-LST wrapper: {e}', ctx.dry, ctx, tier=TIER)
            continue
        if ctx.dry:
            ctx.planned += 1
            ctx.would_refuse += int(res.get('would_refuse') or 0)
        else:
            say(f'frames: nonmember-list {lst}_{n}: {res.get("action")}')


def stage_nonmember(ctx, lst, nights):
    """The arm-A residuals of the named night(s) against the INSTALLED window Masters, through
    lib/masters/sublst_nonmember.nonmember_night (config masters_sublst): one unit nonmember_<LST>_<night>_<sb> per subband
    of the night's plan, recorded under this run. A night that is in the Masters refuses there and names the batch stage."""
    from exopipe.phase3.core.record import Refusal
    if not nights:
        unit_refused(ctx.run, f'{lst}_nonmember', 'the nonmember stage subtracts ONE named night against the installed '
                     'window Masters: give --epochs <LST>_<date> (or --lsts with --nights); the residuals of every night '
                     'of an LST are `masters --tier sublst --stages loo`', ctx.dry, ctx, tier=TIER)
        return
    from exopipe.phase3.lib.masters import sublst_nonmember as NM
    sbs = [s for s in ctx.C.instrument.ALL_SUBBANDS if not ctx.scopes or s in ctx.scopes] or None
    for n in nights:
        if ctx.dry:
            plan(f'  STAGE nonmember {lst}_{n}: lib/masters/sublst_nonmember.nonmember_night (night minus the installed '
                 f'window Masters under {os.path.join(ctx.root, lst + "_masters")}; config masters_sublst) into {ctx.root}')
        try:
            res = NM.nonmember_night(ctx.run, lst, n, sublst_root=ctx.root, subbands=sbs, stokes=tuple(ctx.stokes),
                                     workers=ctx.workers, fresh=bool(getattr(ctx.args, 'fresh', False)),
                                     supersede=getattr(ctx.args, 'supersede', None),
                                     resume=bool(getattr(ctx.args, 'resume', False)),
                                     stack_planned='stack' in ctx.stages)
        except (Refusal, SystemExit) as e:
            unit_refused(ctx.run, f'{lst}_{n}_nonmember', f'masters sub-LST wrapper: {e}', ctx.dry, ctx, tier=TIER)
            continue
        if ctx.dry:
            ctx.planned += 1
            ctx.would_refuse += int(res.get('would_refuse') or 0)
        else:
            done = [u for u in ctx.run.units if u.name in res.get('units', []) and u.status == 'done']
            say(f'frames: nonmember {lst}_{n}: {len(res.get("units", []))} unit(s), {len(done)} done')


# ---------------------------------------------------------------------------------------------------------------------
# mirrors (non-production root): production inputs this root lacks
# ---------------------------------------------------------------------------------------------------------------------

def _is_band_dir(rel, lst, bands):
    parts = rel.split(os.sep)
    return len(parts) == 4 and parts[0].startswith(lst + '_') and parts[1] in bands and parts[2] in ('I', 'V')


def mirror_inputs(ctx, lst, subbands, with_groups=False):
    """Link into this root the production inputs of wideband / tree that it lacks: member window stacks, _pb, _nframes and
    arm-A residuals (<LST>/), arm-B residuals (<LST>_x2/), the refine logs and arm A's loo logs; with_groups also the
    wideband products of production for groups this root has no real product of (tree / verify without a wideband here)."""
    if not ctx.mirror:
        return 0
    bands = set(subbands) | (set(_GROUPS_ALL) if with_groups else set())
    pat = re.compile(r'^sublst_%s_\d{4}-\d\d-\d\d_(\d+MHz|Red|Green|Blue|Full)_[IV]_w\d(_pb|_nframes|_resid_loo)?\.fits$' % lst)
    own_groups = set()
    for p in glob.glob(os.path.join(ctx.lst_dir(lst), f'{lst}_*', '*', '[IV]', '*.fits')):
        g = os.path.basename(os.path.dirname(os.path.dirname(p)))
        if g in _GROUPS_ALL and not os.path.islink(p):
            own_groups.add(g)

    def inc_stack(rel):
        if rel.startswith('logs' + os.sep):
            return bool(re.match(r'^loo_%s_\d+MHz_[IV]\.log$' % lst, os.path.basename(rel)))
        m = pat.match(os.path.basename(rel))
        return bool(m and _is_band_dir(rel, lst, bands) and m.group(1) not in own_groups)

    def inc_x2(rel):
        if rel.startswith('logs' + os.sep):
            return bool(re.match(r'^%s_\d+MHz\.log$' % lst, os.path.basename(rel)))
        m = pat.match(os.path.basename(rel))
        return bool(m and m.group(2) == '_resid_loo' and _is_band_dir(rel, lst, bands) and m.group(1) not in own_groups)
    n = link_tree(ctx.lst_dir(lst, ctx.prod), ctx.lst_dir(lst), inc_stack)
    n += link_tree(ctx.x2_dir(lst, ctx.prod), ctx.x2_dir(lst), inc_x2)
    say(f'frames: mirror {lst}: {n} new link(s) into {ctx.root} from {ctx.prod}')
    return n


# ---------------------------------------------------------------------------------------------------------------------
# stage: wideband
# ---------------------------------------------------------------------------------------------------------------------

def _stacks(root, lst, sb, St):
    return sorted(glob.glob(os.path.join(root, f'{lst}_*', sb, St, f'sublst_{lst}_*_{sb}_{St}_w[0-9].fits')))


def _nights(root, lst):
    out = []
    for p in glob.glob(os.path.join(root, f'{lst}_*')):
        n = os.path.basename(p).split('_', 1)[1]
        if os.path.isdir(p) and re.match(r'^\d{4}-\d\d-\d\d$', n):
            out.append(n)
    return sorted(out)


def arm_a_complete(ctx, lst, sb, base=None):
    """(ok, why, evidence path): arm A of (LST, sb) is complete - the masters loo record (default) or production's log lines."""
    from exopipe.phase3.core import record
    base = base or ctx.root
    if ctx.loo_evidence() == 'record':
        p = record.record_path(base, 'masters', f'loo_{lst}_{sb}')
        rec = record.load_record(base, 'masters', f'loo_{lst}_{sb}')
        st = rec.get('status') if rec else 'missing'
        return st == 'done', f'masters loo record {p}: {st}', p
    root = ctx.lst_dir(lst, base)
    bad = []
    for St in ('I', 'V'):
        log = os.path.join(root, 'logs', f'loo_{lst}_{sb}_{St}.log')
        try:
            ok = any(l.startswith(f'SUBLST-LOO {lst} {sb} {St} windows=') for l in open(log, errors='replace'))
        except OSError:
            ok = False
        if not ok:
            bad.append(log)
    return not bad, (f'no SUBLST-LOO line in {bad}' if bad else 'SUBLST-LOO lines present (production logs)'), \
        os.path.join(root, 'logs', f'loo_{lst}_{sb}_I.log')


BOTH = ('', ('I', 'V'))       # one unit of both Stokes (flow/sublst_nonmember_refine.parts: the end of its name, its Stokes)


def night_parts(ctx, lst, night):
    """The units of ONE night per subband and group: one of both Stokes, or, for a night whose Stokes V waits or waited
    (core/v_state.py), one of Stokes I and - once its V Masters are installed - one of Stokes V."""
    from exopipe.phase3.lib.flow import sublst_nonmember_refine as RN
    return RN.parts(ctx.root, lst, night) if night else [BOTH]


def night_arm_a_complete(ctx, lst, sb, night, part=BOTH):
    """Arm A of ONE night of the per-hour path at one subband, from the record of the night's own unit
    nonmember_<LST>_<night>_<sb> (stage nonmember) under this root: (ok, why, record path), ok only for status done. None
    when this root holds no record of that unit, or its record ended no-input because the night was in the window Masters
    there (meta master_member; Gregg 2026-11-13; a group with such a subband ends no-input before this is read, unless
    the Masters have changed since): the night's arm-A residuals at that subband are then not the per-hour unit's (the
    batch stage wrote them) and the LST-wide evidence decides.

    Where this root holds the night's job plan (ctx.night_owed: the stack's admit record), the plan says what the night
    owes at the subband, and the record is read against it:
      - a stack job of the subband in the plan and no record of the unit: not complete (the nonmember stage has not run
        for it; the LST-wide record must not stand in for a night it never held);
      - no stack job of the subband in the plan: a record of the unit is of an earlier plan and says nothing (None);
      - a done record must cover every Stokes the plan owes at the subband, of the Stokes of this run and of ``part``
        (night_parts: a night whose Stokes V waited has a unit, and a record, per Stokes);
      - a plan that could not be read: not complete.
    With or without a plan, a done record older than the night's newest window stack of the subband is not complete: its
    residuals are of an earlier stack (the rule of S-G8, refine_complete)."""
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.masters import sublst_nonmember as NM
    name = NM.unit_name(lst, night, sb) + part[0]
    p = record.record_path(ctx.root, 'frames', name)
    rec = record.load_record(ctx.root, 'frames', name)
    kind, owed = ctx.night_owed(lst, night)
    if kind == 'unreadable':
        return False, f'the job plan of the night {lst}_{night} could not be read ({owed}): what the night owes at {sb} ' \
                      f'is not known', p
    if rec and rec.get('status') == 'no-input' and (rec.get('meta') or {}).get('master_member'):
        return None
    planned = kind == 'plan'
    if not rec:
        if planned and sb in owed:
            return False, f'the night\'s job plan holds a stack job of {sb} and this root holds no record of the night\'s ' \
                          f'own arm-A unit {name} ({p}): missing', p
        return None
    if planned and sb not in owed:
        return None
    st = rec.get('status')
    why = f'record of the night\'s own arm-A unit {name} ({p}): {st}'
    if st != 'done':
        return False, why, p
    if planned:
        have = list((rec.get('meta') or {}).get('stokes') or [])
        lack = [S for S in owed[sb] if S in ctx.stokes and S in part[1] and S not in have]
        if lack:
            return False, f'{why}, for Stokes {",".join(have) or "none"} only: the night\'s job plan owes Stokes ' \
                          f'{",".join(lack)} too', p
    stacks = [q for St in ('I', 'V') for q in glob.glob(os.path.join(
        ctx.lst_dir(lst), f'{lst}_{night}', sb, St, f'sublst_{lst}_{night}_{sb}_{St}_w[0-9].fits'))]
    if mtime(p) < newest_mtime(stacks):
        return False, f'{why}, but the record is older than the night\'s newest {sb} window stack (residuals of an ' \
                      f'earlier stack)', p
    return True, why, p


def wideband_arm_a(ctx, lst, sb, night=None, base=None, part=BOTH):
    """The arm-A evidence the wideband stage reads for one member subband: (ok, why, evidence path, how to complete it).
    With `night` (per hour, ONE night) the night's own record decides where this root holds one (night_arm_a_complete);
    otherwise, and for every LST-wide run, arm_a_complete."""
    own = night_arm_a_complete(ctx, lst, sb, night, part) if night else None
    if own is not None:
        return own + (f'run `frames --tier sublst --stages nonmember --epochs {lst}_{night}` for {sb} first',)
    return arm_a_complete(ctx, lst, sb, base) + ('run `masters --tier sublst --stages loo` first (nocat:232-234; '
                                                 'crosscheck decision 6)',)


def night_unit_evidence(ctx, lst, sb, night):
    """Every file the night's arm-A unit nonmember_<LST>_<night>_<sb> judges by, as sublst_nonmember reads them under this
    root: the night's admit records (its job plan; N-2) and the subband's stack records (N-3) under every stack step; per
    Stokes the stack log (N-3/N-4 'log' evidence), admission record, window stacks and their _nframes / _pb siblings (N-4,
    N-8, N-10), the flux-scale record (N-9); the installed window Masters and their weights records (N-5 to N-7); the
    exclusion list and the GPU-frame cell list that sets its per-night scope (N-1, G-M01). Existing files only; a refusal
    older than any of them may no longer hold."""
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.masters import sublst_nonmember as NM
    from exopipe.phase3.lib.masters import tier_sublst as MT
    cell = f'{lst}_{night}'
    out = [record.record_path(ctx.root, step, name) for step in MT.STACK_RECORD_STEPS
           for name in (f'admit_{cell}', MT.stack_unit_name(lst, night, sb))]
    for St in ('I', 'V'):
        P = MT.stack_products(ctx.root, lst, cell, sb, St)
        out += [P['log'], P['admission'], P['fluxdc']]
        out += [q for sfx in ('', '_nframes', '_pb')
                for q in glob.glob(os.path.join(P['dir'], f'sublst_{cell}_{sb}_{St}_w[0-9]{sfx}.fits'))]
        out += [q for pat in NM.master_products(ctx.root, lst, sb, St, '[0-9]') for q in glob.glob(pat)]
    out += [cfg().paths.DATA_DECISIONS, cfg().paths.SNAPSHOT_GPU_FRAME_CELLS]
    return sorted(q for q in set(out) if os.path.exists(q))


def optional_member_left_out(ctx, lst, sb, night, part=BOTH):
    """Per hour, ONE night: whether member `sb` is left out of its wideband groups instead of refusing them. The rule
    holds only for a subband of frames_sublst.WIDEBAND_OPTIONAL (18 MHz; Gregg 2026-10-17: "Red can be built without
    18 MHz, i.e. using just the 4 other subbands. This is the only allowed case where wideband data can be built without
    a full 5-subband set.", and Full may form without it). It also needs the night's own arm-A unit
    nonmember_<LST>_<night>_<sb> refused as a whole (record status refused), whatever the gate: N-1 (excluded), N-4 (an
    incomplete stack), N-6/N-7 (no window Master), N-9 (flux scales differ), ... - the all-nights path builds the group
    from the other members whenever 18 MHz has no residual of the night (engine gate S-G9), and the per-hour path follows
    it (2026-11-14, widened from N-6/N-7). Any other status (error, running, done) is not a refusal of the unit. The
    record is read where night_arm_a_complete reads it.
    Returns None when the rule does not apply (the arm-A and S-G8 gates decide), else (left out, why):
      - left out (True) when no arm-A or x2 residual of the night at the subband is on disk and the refusal is newer than
        every file the unit judges by (night_unit_evidence: the night's job plan and stack records, the subband's stack
        logs, admission records, windows and flux-scale record, the installed window Masters and their weights, the
        exclusion lists). The engine then builds the group from the other members, as it does for a window 18 MHz lacks
        (S-G9);
      - not left out (False) when a residual of the night is on disk (an earlier run's, which the engine would stack) or
        the refusal is older than one of those files (it may no longer hold: a stack that completed after an N-3, a
        Master installed after an N-6)."""
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.masters import sublst_nonmember as NM
    if sb not in ctx.S.WIDEBAND_OPTIONAL:
        return None
    if ctx.night_owed(lst, night)[0] == 'unreadable':       # the plan gate refuses; a refused record never overrides it
        return None
    own = night_arm_a_complete(ctx, lst, sb, night, part)
    if own is None or own[0]:
        return None
    name = NM.unit_name(lst, night, sb) + part[0]
    p = record.record_path(ctx.root, 'frames', name)
    rec = record.load_record(ctx.root, 'frames', name)
    reason = str((rec or {}).get('reason') or '')
    if not rec or rec.get('status') != 'refused':
        return None
    cell = f'{lst}_{night}'
    bases = [ctx.root] + ([ctx.prod] if ctx.mirror else [])
    resid = sorted(q for b in bases for d in (ctx.lst_dir(lst, b), ctx.x2_dir(lst, b)) for St in part[1]
                   for q in glob.glob(os.path.join(d, cell, sb, St, f'sublst_{cell}_{sb}_{St}_w[0-9]_resid_loo.fits')))
    m = re.match(r'([A-Z]+-[A-Z]?[0-9]+)\b', reason)
    gate = m.group(1) if m else 'refused'
    if resid:
        return False, (f'{sb} is not left out: its unit of the night was refused ({gate}) but {len(resid)} residual(s) '
                       f'of the night are on disk, e.g. {resid[0]} (an earlier run\'s, which the engine would stack): move '
                       f'them aside')
    newer = sorted(q for q in night_unit_evidence(ctx, lst, sb, night) if mtime(q) > mtime(p))
    if newer:
        return False, (f'{sb} is not left out: its unit of the night was refused ({gate}) before {newer[0]} was last '
                       f'written, so the refusal may no longer hold: run the unit again')
    return True, (f'{sb} left out: its unit of the night {name} was refused as a whole ({reason[:160]}) and no residual of '
                  f'the night at {sb} is on disk; the group is built from its other members (Gregg 2026-10-17: Red '
                  f'without 18 MHz)')


def refine_complete(ctx, lst, sb, base=None):
    """S-G8 (nocat:236-247): (ok, why, log). THIS run's refine = its log newer than the subband's newest window stack (the
    production driver compared with its RUN-START, before the stacks); complete = final line refused=0, or
    exopipe_ops/sublst_refine_approved.py (in place) accepts the refusals as exactly the approved windows."""
    from exopipe.phase3.core import legacy
    log = os.path.join(ctx.x2_dir(lst, base), 'logs', f'{lst}_{sb}.log')
    if not os.path.exists(log):
        return False, f'no refine log {log}', log
    newest = newest_mtime([p for St in ('I', 'V') for p in _stacks(ctx.lst_dir(lst, base), lst, sb, St)])
    if mtime(log) < newest:
        return False, f'refine log {log} is older than the newest {sb} window stack (a refine of an earlier run)', log
    fin = [l.strip() for l in open(log, errors='replace') if l.startswith(f'SUBLST-REFINE {lst} {sb} ')]
    if not fin:
        return False, f'refine log {log} has no final SUBLST-REFINE line', log
    if re.search(r'refused=0\b', fin[-1]):
        return True, fin[-1], log
    try:
        script = legacy_script('exopipe_ops', ctx.S.REFINE_APPROVED_SCRIPT)
        res = legacy.run(script, [lst, sb, log], python=interpreter_key('frames_sublst', 'refine_approved'),
                         refusal_codes=())
    except Exception as e:
        return False, f'{fin[-1]} - approvals not judged: {e}', log
    if res.rc == 0:
        return True, f'{fin[-1]} (refusals are exactly the approved windows)', log
    last = res.tail.strip().splitlines()[-1][:200] if res.tail.strip() else f'exit {res.rc}'
    return False, f'{fin[-1]} - refusals not approved ({last})', log


def group_members(G):
    from exopipe.phase3.core import cells
    return list(cells.band_members(G))


# The wideband engine's lines (clv15/phase3_sublst_wideband.py since clv15 582c92e, 2026-10-23). Per (night, window k, group)
# and Stokes, a window is built only when every member but 18 MHz has every product of that window for that Stokes and the V
# stack its weight comes from; else one REFUSED-INCOMPLETE line per Stokes. A window built in one Stokes says
# '(Stokes X only)'. The call ends with one count line, SUBLST-WIDEBAND ... refused_incomplete=<n>.
_WB_WINDOW = re.compile(r'^WIDEBAND (?P<lst>\S+) (?P<night>\S+) (?P<g>\S+) w(?P<k>\d+) members=(?P<members>[^\s;]+) '
                        r'weights=(?P<weights>[^\s;]+)(?: \(Stokes (?P<only>[IV]) only\))?(?:; left out: (?P<left>.*))?$')
_WB_INCOMPLETE = re.compile(r'^REFUSED-INCOMPLETE (?P<lst>\S+) (?P<night>\S+) (?P<g>\S+) (?P<S>[IV]) w(?P<k>\d+): '
                            r'required member\(s\) (?P<missing>\S*) lack a product\b')
_WB_SKIP = re.compile(r'^SKIP (?P<lst>\S+) (?P<night>\S+) (?P<g>\S+) w(?P<k>\d+): ')
_WB_BAND_RULE = re.compile(r'^REFUSED-BAND-RULE (?P<lst>\S+) (?P<night>\S+) (?P<g>\S+): ')
_WB_COUNTS = re.compile(r'^SUBLST-WIDEBAND (?P<lst>\S+) groups=(?P<groups>\S+) windows=(?P<windows>\d+) '
                        r'skipped=(?P<skipped>\d+) refused_band_rule=(?P<band_rule>\d+) '
                        r'refused_incomplete=(?P<incomplete>\d+)$')
_WB_ITEM_LINES = ('REFUSED-INCOMPLETE ', 'REFUSED-BAND-RULE ')    # item outcomes: never the reason an engine call refused
# what marks a failed call as the engine's refusal: its sys.exit('REFUSED: ...'), and production modules it calls refuse with
# RuntimeError('... REFUSING ...') (exopipe flux_correction.pixel_factor: FLUXBAKE without FLUXCORR; coadd_full_pipeline
# .load_exclusions: no exclusion list, C-09) - legacy.run's texts with 'REFUSED' narrowed to 'REFUSED:', so the item lines
# above never make a crash a refusal
_WB_REFUSAL_TEXT = ('REFUSED:', 'REFUSING', 'REFUSE:')


def wideband_outcome(lines, lst, night, G):
    """What one wideband engine call (--lst <lst> --groups <G> --nights <night>) reported, reconciled with its count line.
    Returns {'windows': [(k, built Stokes tuple, members, line)], 'incomplete': [(S, k, missing members, line)],
    'skipped': [line], 'band_rule': [line], 'counts': {windows, skipped, band_rule, incomplete}, 'count_line': line}.
    ValueError when a line names another LST / night / group, a WIDEBAND, REFUSED-INCOMPLETE or count line does not parse (an
    engine older than clv15 582c92e prints no refused_incomplete=), a window or a (Stokes, window) is reported twice, a Stokes
    is both built and refused, a window built in one Stokes has no REFUSED-INCOMPLETE line for the other, or the count line is
    missing (the call did not finish) or disagrees with the lines."""
    out = {'windows': [], 'incomplete': [], 'skipped': [], 'band_rule': [], 'counts': None, 'count_line': None}
    built_at, refused_at = {}, set()
    for raw in lines:
        line = raw.strip()
        q = _WB_COUNTS.match(line)
        if q:
            if out['counts'] is not None:
                raise ValueError(f'two count lines: {line[:160]}')
            if (q['lst'], q['groups']) != (lst, G):
                raise ValueError(f'count line of another LST / group: {line[:160]}')
            out['counts'] = {k: int(q[k]) for k in ('windows', 'skipped', 'band_rule', 'incomplete')}
            out['count_line'] = line
            continue
        for kind, rx in (('windows', _WB_WINDOW), ('incomplete', _WB_INCOMPLETE), ('skipped', _WB_SKIP),
                         ('band_rule', _WB_BAND_RULE)):
            q = rx.match(line)
            if q:
                break
        else:
            if line.startswith('SUBLST-WIDEBAND '):
                raise ValueError(f'count line not understood (an engine before clv15 582c92e prints no refused_incomplete=): '
                                 f'{line[:160]}')
            if line.startswith(('WIDEBAND ', 'REFUSED-INCOMPLETE ')):
                raise ValueError(f'engine line not understood: {line[:160]}')
            continue
        if (q['lst'], q['night'], q['g']) != (lst, night, G):
            raise ValueError(f'a line of another LST / night / group: {line[:160]}')
        if kind == 'windows':
            k = int(q['k'])
            if k in built_at:
                raise ValueError(f'window w{k} reported twice')
            built_at[k] = (q['only'],) if q['only'] else ('I', 'V')
            out['windows'].append((k, built_at[k], q['members'].split(','), line))
        elif kind == 'incomplete':
            key = (q['S'], int(q['k']))
            if key in refused_at:
                raise ValueError(f'Stokes {key[0]} w{key[1]} refused twice')
            refused_at.add(key)
            out['incomplete'].append((key[0], key[1], [x for x in q['missing'].split(',') if x], line))
        else:
            out[kind].append(line)
    if out['counts'] is None:
        raise ValueError('no count line "SUBLST-WIDEBAND ... refused_incomplete=<n>" (the call did not finish)')
    seen = {'windows': len(out['windows']), 'skipped': len(out['skipped']), 'band_rule': len(out['band_rule']),
            'incomplete': len(out['incomplete'])}
    if seen != out['counts']:
        raise ValueError(f'the count line "{out["count_line"][:200]}" disagrees with the lines: {seen}')
    for k, built in built_at.items():
        for S in ('I', 'V'):
            if S in built and (S, k) in refused_at:
                raise ValueError(f'w{k} Stokes {S} both built and refused as incomplete')
            if S not in built and (S, k) not in refused_at:
                raise ValueError(f'w{k} built in Stokes {built[0]} only, with no REFUSED-INCOMPLETE line for Stokes {S}')
    return out


def wideband_products(root, x2, lst, night, G, S, k):
    """The five products of one wideband (night, window, Stokes): stack, _pb, _nframes, set-A residual (<root>), set-B
    residual (<x2>) - the engine's names (wideband:181-185, clv15 582c92e)."""
    b = f'sublst_{lst}_{night}_{G}_{S}_w{k}'
    d, dx = os.path.join(root, f'{lst}_{night}', G, S), os.path.join(x2, f'{lst}_{night}', G, S)
    return [os.path.join(d, b + '.fits'), os.path.join(d, b + '_pb.fits'), os.path.join(d, b + '_nframes.fits'),
            os.path.join(d, b + '_resid_loo.fits'), os.path.join(dx, b + '_resid_loo.fits')]


WB_SET_B = 4      # the set-B (x2) residual's index in wideband_products


def set_primary_card(path, key, value=None, comment=None):
    """Set (``value`` not None) or remove the primary-header card ``key`` of the FITS file ``path`` without touching its data:
    the header read with astropy (Header.fromfile, which leaves the file at the data's first byte), the card changed, the new
    header's bytes (whole 2880-byte records) followed by every byte after the old header copied verbatim with ordinary reads (no
    memory map, no pixel decode), into a temporary file beside it, fsync'd, then os.replace - never a rewrite in place, so a
    reader keeps the file it opened. Structural cards (SIMPLE, BITPIX, NAXIS*, EXTEND, BSCALE, BZERO, BLANK) are refused."""
    import shutil
    from astropy.io import fits
    from exopipe.phase3.core import fitsio
    if key in ('SIMPLE', 'BITPIX', 'EXTEND', 'BSCALE', 'BZERO', 'BLANK') or key.startswith('NAXIS'):
        raise ValueError(f'{key} describes the data: not changed by a header-only rewrite')
    d = os.path.dirname(os.path.abspath(path))
    tmp = os.path.join(d, f'.{os.path.basename(path)}.part.{os.getpid()}')
    with open(path, 'rb') as src:
        h = fits.Header.fromfile(src)
        if value is None:
            h.remove(key, ignore_missing=True)
        else:
            h[key] = (value, comment) if comment else value
        try:
            with open(tmp, 'wb') as dst:
                dst.write(h.tostring(padding=True).encode('ascii'))
                shutil.copyfileobj(src, dst, 16 << 20)
                dst.flush()
                fitsio.fsync_fd(dst.fileno())
            shutil.copymode(path, tmp)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    fitsio.fsync_path(d)
    return path


def name_wideband_residual(u, root, lst, night, G, S, k, path, members=None):
    """THE WIDEBAND x2 RESIDUAL'S NAME (R-GREGG-20261113-SPEEDUP-CHECKIN-TEN-ANSWERS (9b)): every set-B residual of a group carries
    the GROUP's own name, built from the group itself and independent of whatever the engine copied in. The engine
    (clv15/phase3_sublst_wideband.py, run in place as a subprocess) takes no name and copies its first member's header into every
    product it writes (wideband:145-185), so the set-B residual inherits that subband's PRODNAME when the members were named
    (lib/flow/sublst_nonmember_refine.residual_header) and none when they were not (the batch refine, production's
    phase3_sublst_refine.py). Either way, on a file this unit just wrote, PRODNAME is set to sublst_nonmember.window_residual_name
    of group ``G``, epoch = the earliest DATE-OBS of the member window stacks (tenmin_archive_release1.py:770-778). The members
    are the group window stack's WBMEMB, which must equal the residual's own WBMEMB and the engine's log line (``members``).
    Written header-only (set_primary_card: the data bytes copied verbatim, a temporary file and os.replace). A group that cannot
    be named refuses the unit, and any inherited card is removed first, so no file keeps a name that is not its own. Returns
    the name."""
    from astropy.io import fits
    from exopipe.phase3.lib.masters import sublst_nonmember as NM
    h = fits.getheader(path, memmap=False)
    inherited = str(h['PRODNAME']) if 'PRODNAME' in h else None
    try:
        stack = wideband_products(root, root, lst, night, G, S, k)[0]      # the group's window stack (x2 not used)
        group = [x for x in str(fits.getheader(stack, memmap=False).get('WBMEMB', '') or '').split(',') if x]
        own = [x for x in str(h.get('WBMEMB', '') or '').split(',') if x]
        if group != own:
            raise ValueError(f'WBMEMB of the group window stack {group} != the residual\'s {own}')
        if members is not None and list(members) != group:
            raise ValueError(f'the engine\'s log names members {list(members)}, the group window stack {group}')
        name = NM.window_residual_name(G, S, lst, k, NM.wideband_window_epoch(root, lst, night, group, S, k))
    except (OSError, KeyError, ValueError) as e:
        if inherited is not None:
            set_primary_card(path, 'PRODNAME', None)
        u.refuse(f'the wideband x2 residual {path} cannot be named as {G} ({type(e).__name__}: {e})'
                 + (f'; the PRODNAME it inherited from a member subband ({inherited}) was removed - no file keeps a name that '
                    f'is not its own' if inherited is not None else ''))
    set_primary_card(path, 'PRODNAME', name, NM.PRODNAME_COMMENT)
    u.meta.setdefault('wideband_names', {})[os.path.basename(path)] = dict(name=name, inherited=inherited)
    return name


def refine_input(ctx, lst, sb, night, log, part=BOTH):
    """The input a wideband unit records for a member's x2 refine: in a per-hour run of one night, the night's own
    refine record (flow refine-nonmember_<LST>_<sb>_<night>) when this root holds one; else the LST-wide refine log
    (S-G8's evidence, which the gate reads either way). The LST-wide log is rewritten by every later night's refine of
    the LST (sublst_nonmember_refine.merge_log), so a recorded log would keep an earlier night's unit from ever standing
    (wideband_stands); the night's record changes only when the night's own refine runs again."""
    if night:
        from exopipe.phase3.core import record as _rec
        from exopipe.phase3.lib.flow import sublst_nonmember_refine as RN
        p = _rec.record_path(ctx.root, 'flow', RN.unit_name(lst, sb, night) + part[0])
        if os.path.exists(p):
            return p
    return log


def wideband_view(root, x2, lst, night, mem, stokes, view):
    """Links under ``view`` to what the engine needs of the night's member subbands to build ``stokes`` and no more: their
    five products per window, and the V stacks its weights come from. It then writes that Stokes alone, into the view, and
    the other Stokes' products of the group stay as they are. Returns the view's (stack root, x2 root)."""
    vroot, vx2 = os.path.join(view, lst), os.path.join(view, f'{lst}_x2')
    cell = f'{lst}_{night}'
    for d, v in ((root, vroot), (x2, vx2)):
        for sb in mem:
            link_tree(os.path.join(d, cell, sb), os.path.join(v, cell, sb), lambda rel, sb=sb: rel.split(os.sep)[0] in stokes or
                      bool(re.match(rf'^V/sublst_{cell}_{sb}_V_w[0-9]\.fits$', rel)))
    os.makedirs(os.path.join(vroot, cell), exist_ok=True)            # the engine lists its nights here
    return vroot, vx2


def place_products(view, final):
    """Copy each product the engine wrote in the view to its place: a temporary file beside it, then one rename."""
    import shutil
    for a, b in zip(view, final):
        os.makedirs(os.path.dirname(b), exist_ok=True)
        tmp = os.path.join(os.path.dirname(b), f'.{os.path.basename(b)}.part.{os.getpid()}')
        try:
            shutil.copyfile(a, tmp)
            if os.path.getsize(tmp) != os.path.getsize(a):
                raise RuntimeError(f'short copy of {a}: {os.path.getsize(tmp)} of {os.path.getsize(a)} bytes')
            os.replace(tmp, b)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)


def wideband_stands(ctx, name, lst, G, mem, ev, inputs, admitted, alln, root, x2, stokes=('I', 'V')):
    """The per-hour chain's rerun of its own wideband unit of one night (masters/tier_sublst.perhour_stand, the rule of the
    night's stack and non-member units in the same step): the unit stands - skipped-valid, nothing written, its done record
    kept - when its last record is the hour's own 'done' under the per-hour frames key, the inputs it would record now are
    its recorded ones with their recorded fingerprints, the admitted nights are the same, the files in its write directories
    are exactly its recorded products and each passes its content tests. Without it every retry of an hour re-ran the engine,
    and its byte-identical products' new modification times made the hour's own done sub-LST search of the group refuse its
    stand (11h 2026-12-12 Blue and Green, 2026-12-16: a file over record's 16 MiB sha1 limit is compared by size, mtime and
    DATASUM). ``ev``: the unit's arm-A and S-G8 evidence (its gates are judged on it, in the unit's order). A member's
    refine input is the night's own refine record (refine_input). perhour_done's newer-record check sees no other step
    here: a batch wideband unit is named without the night; the hour's sub-LST search compares its own input
    fingerprints anyway."""
    from exopipe.phase3.lib.masters import tier_sublst as MT
    run_n = [n for n in alln if n in admitted]
    outdirs = [os.path.join(r, f'{lst}_{n}', G, St) for n in run_n for r in (root, x2) for St in stokes]

    def now():
        for sb in mem:
            if sb in ev:
                (aok, awhy, _, _), (rok, rwhy, _) = ev[sb]
                if not aok:
                    return f'arm A of {lst} {sb} not complete ({awhy})', inputs
                if not rok:
                    return f'S-G8 x2 refine of {lst} {sb} not complete: {rwhy}', inputs
        return (None if run_n else 'no admitted night'), inputs

    return MT.perhour_stand(ctx.run, ctx.args, name,
                            lambda: [p for d in outdirs for p in glob.glob(os.path.join(d, '*'))],
                            admitted, now, tier=TIER, stage='wideband', lst=lst, group=G, nights=alln)


def stage_wideband(ctx, lst, nights, per_hour):
    from exopipe.phase3.core.record import NoInput
    from exopipe.phase3.lib.masters import sublst_nonmember as NM
    S = ctx.S
    groups = ctx.groups()
    members = sorted({sb for G in groups for sb in group_members(G)}, key=lambda s: int(s[:-3]))
    if ctx.dry:
        base = ctx.input_base(lst)
        alln = nights or _nights(ctx.lst_dir(lst, base), lst)
        plan(f'  STAGE wideband {lst}: groups {",".join(groups)}; nights '
             f'{",".join(alln) if len(alln) <= 6 else "all %d" % len(alln)}; inputs {ctx.lst_dir(lst, base)} + '
             f'{ctx.x2_dir(lst, base)}; outputs {ctx.lst_dir(lst)} + {ctx.x2_dir(lst)}')
        one_night = alln[0] if per_hour and len(alln) == 1 else None
        # as the run decides it (one() below): a group where the night IS in the window Masters ends no-input before its
        # gates, so the arm-A and S-G8 gates are judged only for the subbands of the groups that would run
        ex = exclusions()
        member_of = {G: (NM.band_member(ctx.root, lst, G, one_night) if one_night and ex.admitted(lst, G, [one_night])
                         else None) for G in groups}
        live = {sb for G in groups if not member_of[G] for sb in group_members(G)}
        ends = night_parts(ctx, lst, one_night)
        for sb, part in [(s, x) for s in members if s in live for x in ends]:
            lo = optional_member_left_out(ctx, lst, sb, one_night, part) if one_night else None
            if lo and lo[0]:
                plan(f'    gate arm A complete {sb}: not required - {lo[1]}')
                plan(f'    gate S-G8 x2 complete {sb}: not required - {sb} is left out')
                continue
            ok, why, _, _ = wideband_arm_a(ctx, lst, sb, one_night, base if ctx.loo_evidence() == 'log' else None, part)
            ctx.gate(f'arm A complete {sb}', ok, why + (f'; {lo[1]}' if lo else ''))
            ok, why, _ = refine_complete(ctx, lst, sb, base)
            ctx.gate(f'S-G8 x2 complete {sb}', ok, why)
        ok, py = check_interpreter(interpreter_key('frames_sublst', 'wideband'))
        ctx.gate('interpreter', ok, py)
        for G in groups:
            bm = member_of[G]
            if bm:
                plan(f'    UNIT {lst}_wideband_{G}_{one_night}: NO-INPUT - {NM.band_member_why(lst, one_night, G, bm)}')
                continue
            for end, stokes in ends:
                plan(f'    UNIT {lst}_wideband_{G}' + (f'_{alln[0]}{end}' if per_hour and len(alln) == 1 else '')
                     + f': phase3_sublst_wideband.py --root {ctx.lst_dir(lst)} --x2-root {ctx.x2_dir(lst)} --lst {lst} '
                       f'--groups {G} --nights <each of {len(alln)}>'
                     + ('' if (end, stokes) == BOTH else f' (Stokes {",".join(stokes)} alone)'))
                ctx.planned += 1
        return
    script = legacy_script('clv15', 'phase3_sublst_wideband.py')
    py = interpreter_key('frames_sublst', 'wideband')
    if ctx.mirror:
        mirror_inputs(ctx, lst, members)
    root, x2 = ctx.lst_dir(lst), ctx.x2_dir(lst)
    alln = list(nights) if nights else _nights(root, lst)
    ex = exclusions()
    one_night = alln[0] if per_hour and len(alln) == 1 else None

    def one(G, part=BOTH):
        end, stokes = part
        name = f'{lst}_wideband_{G}' + (f'_{one_night}{end}' if one_night else '')
        mem = group_members(G)
        from exopipe.phase3.core.record import Refusal
        try:
            bm = NM.band_member(ctx.root, lst, G, one_night) if one_night and ex.admitted(lst, G, [one_night]) else None
        except Refusal as e:    # an unreadable weights record or G-M01: the unit's record says so (parallel only prints)
            unit_refused(ctx.run, name, str(e), False, None, tier=TIER, stage='wideband', lst=lst, group=G, nights=alln)
            return
        if bm:                  # the night's group windows are the batch chain's (Gregg 2026-11-13)
            unit_no_input(ctx.run, name, NM.band_member_why(lst, one_night, G, bm), False, None, tier=TIER,
                          stage='wideband', lst=lst, group=G, nights=alln,
                          master_member={sb: [list(x) for x in m] for sb, m in bm.items()})
            return
        left = {sb: optional_member_left_out(ctx, lst, sb, one_night, part) for sb in mem} if one_night else {}
        gone = {sb for sb, lo in left.items() if lo and lo[0]}     # left out: its arm-A and S-G8 evidence is not read
        ev = {sb: (wideband_arm_a(ctx, lst, sb, one_night, part=part), refine_complete(ctx, lst, sb))
              for sb in mem if sb not in gone}
        from exopipe.phase3.core import record as _rec           # a left-out member's input is its refused night record
        inputs = [p for sb in mem for p in ((ev[sb][0][2], refine_input(ctx, lst, sb, one_night, ev[sb][1][2], part))
                                            if sb in ev else
                                            (_rec.record_path(ctx.root, 'frames', NM.unit_name(lst, one_night, sb) + end),))
                  if os.path.exists(p)] + [script]
        admitted = ex.admitted(lst, G, alln)
        if one_night and wideband_stands(ctx, name, lst, G, mem, ev, inputs, admitted, alln, root, x2, stokes):
            return
        if try_resume(ctx.run, ctx.args, name, inputs, admitted):
            return
        with ctx.run.unit(name, tier=TIER, stage='wideband', lst=lst, group=G, nights=alln) as u:
            for p in inputs:
                u.add_input(p)
            u.set_admitted(admitted)
            for sb in mem:
                lo = left.get(sb)
                if lo and lo[0]:        # 18 MHz without a residual of the night: the engine builds the group without it
                    u.note(lo[1])
                    u.meta.setdefault('left_out', {})[sb] = lo[1]
                    continue
                (aok, awhy, _, ahow), (rok, rwhy, _) = ev[sb]
                if not aok:
                    u.refuse(f'arm A of {lst} {sb} not complete ({awhy}' + (f'; {lo[1]}' if lo else '') + f'): {ahow}')
                if not rok:
                    u.refuse(f'S-G8 x2 refine of {lst} {sb} not complete: {rwhy}')
            run_n = []
            for n in alln:
                if n in admitted:
                    run_n.append(n)
                else:
                    u.refuse_item(os.path.join(root, f'{lst}_{n}', G), f'({lst}, {G}, {n}) is excluded under '
                                  f'core.exclusions (band rule: {ex.why(lst, G, n)}) - not passed to the engine',
                                  gate='exclusions')
            if not run_n:
                raise NoInput(f'no admitted night with window stacks under {root}'
                              + (f' ({len(u.refused_items)} excluded)' if u.refused_items else ''))
            outdirs = [os.path.join(r, f'{lst}_{n}', G, St) for n in run_n for r in (root, x2) for St in stokes]
            if ctx.mirror:
                for d in outdirs:
                    unlink_symlinks(d)
            clean_start(ctx.run, ctx.args, name, [p for d in outdirs for p in glob.glob(os.path.join(d, '*.fits'))])
            t0 = time.time()
            results = {}
            from exopipe.phase3.core import fitsio
            view = None if part == BOTH else fitsio.scratch_dir(f'wideband_{lst}_{G}', getattr(ctx.args, 'work', None))
            eroot, ex2 = (root, x2) if view is None else wideband_view(root, x2, lst, one_night, mem, stokes, view)

            def night(n):
                log = os.path.join(root, 'logs', f'wideband_{lst}_{G}_{n}.log')
                # a call refuses by the engine's REFUSED: / REFUSING exits only; its REFUSED-INCOMPLETE / REFUSED-BAND-RULE
                # lines are item outcomes, so a crash after them stays an error (_WB_REFUSAL_TEXT)
                results[n] = (log,) + engine(script, ['--root', eroot, '--x2-root', ex2, '--lst', lst, '--groups', G,
                                                      '--nights', n], py, log, unit=u, refusal_text=_WB_REFUSAL_TEXT)
            try:
                parallel(night, run_n, ctx.workers or S.WIDEBAND_PARALLEL)
                if view and one_night in results and results[one_night][1].ok:
                    for line in results[one_night][2]:
                        q = _WB_WINDOW.match(line.strip())
                        if q:
                            place_products(wideband_products(eroot, ex2, lst, one_night, G, stokes[0], int(q['k'])),
                                           wideband_products(root, x2, lst, one_night, G, stokes[0], int(q['k'])))
            finally:
                if view:
                    fitsio.cleanup(view)
            nwin = n_one = 0
            tally = {'windows': 0, 'skipped': 0, 'band_rule': 0, 'incomplete': 0}
            u.meta['wideband_counts'] = {}
            for n in run_n:
                if n not in results:
                    raise RuntimeError(f'wideband {G} {n}: the engine call did not complete (see the run log)')
                log, res, lines = results[n]
                if not res.ok:
                    why = refusal_line([l for l in lines if not l.strip().startswith(_WB_ITEM_LINES)], res)
                    if res.refused:
                        u.refuse(f'wideband {G} {n}: {why} (log {log})')
                    raise RuntimeError(f'wideband {G} {n} failed: {why} (log {log})')
                try:
                    o = wideband_outcome(lines, lst, n, G)
                except ValueError as e:
                    raise RuntimeError(f'wideband {G} {n}: the engine log is not understood - {e} (log {log})')
                if view:                    # the other Stokes was not asked of the engine: its lines are no refusal
                    o['incomplete'] = [x for x in o['incomplete'] if x[0] in stokes]
                    o['counts'] = dict(o['counts'], incomplete=len(o['incomplete']))
                    u.meta['stokes'] = list(stokes)
                    u.note(f'Stokes {stokes[0]} alone: the night\'s Stokes V ' + ('came after its Stokes I' if end else
                           'waits for window Masters of its own calibration, or has a unit of its own') + ' (V-WAIT)')
                u.meta['wideband_counts'][n] = o['counts']
                for kk in tally:
                    tally[kk] += o['counts'][kk]
                for k, built, wmembers, l in o['windows']:
                    nwin += 1
                    n_one += len(built) == 1
                    for St in built:                 # a window built in one Stokes only has that Stokes' products only
                        for i, p in enumerate(wideband_products(root, x2, lst, n, G, St, k)):
                            if not (os.path.exists(p) and mtime(p) >= t0 - 2):
                                raise RuntimeError(f'wideband reported "{l[:120]}" but did not write {p}')
                            if i == WB_SET_B:        # the group's own name, never a member subband's (9b)
                                name_wideband_residual(u, root, lst, n, G, St, k, p, members=wmembers)
                            u.add_output(p, 'sublst_wideband')
                for St, k, _missing, l in o['incomplete']:
                    # S-G9 required members (clv15 582c92e): no wideband from a partial set, 18 MHz the one exception
                    u.refuse_item(wideband_products(root, x2, lst, n, G, St, k)[0], l[:300], gate='S-G9')
                for l in o['skipped']:
                    u.note(l[:300])
                for l in o['band_rule']:                        # the engine's own band-rule refusal (clv15 6f5fb31)
                    u.refuse_item(os.path.join(root, f'{lst}_{n}', G), l[:300], gate='exclusions')
            # S-G12, production's RUN-STARTS-CLEAN rule (nocat:76-82: an earlier run's products refuse the whole LST at its
            # start). Here --fresh (or this unit's own earlier record) lets the engine overwrite them, so what it did NOT write is
            # caught after it: any file or link in this unit's write directories that is not a product of this run's WIDEBAND
            # lines - a window the engine no longer builds, a (window, Stokes) it now refuses as incomplete, a .part leftover -
            # would be paired by the tree with this run's products
            mine = {os.path.abspath(o['path']) for o in u.outputs}
            stale = sorted(p for d in outdirs for p in glob.glob(os.path.join(d, '*')) if os.path.abspath(p) not in mine)
            if stale:
                u.refuse(f'S-G12 {len(stale)} file(s) in this unit\'s write directories that this run did not write, e.g. '
                         f'{stale[0]} - an earlier run\'s, which the tree would pair with this run\'s products (production '
                         f'refuses such an LST at its start, nocat:76-82): move them aside and re-run with --fresh')
            u.note(f'{nwin} wideband {G} window(s) over {len(run_n)} night(s)'
                   + (f', {n_one} built in one Stokes only' if n_one else '')
                   + (f'; {tally["incomplete"]} (night, window, Stokes) refused as incomplete (S-G9: a required member lacks '
                      f'a product; 18 MHz the one exception)' if tally['incomplete'] else ''))
            why0 = (f'{tally["incomplete"]} (night, window, Stokes) refused as incomplete (a required member lacks a product), '
                    f'{tally["skipped"]} window(s) skipped (fewer than {S.WIDEBAND_MIN_MEMBERS} members), '
                    f'{tally["band_rule"]} night(s) refused under the band rule; REFUSED-INCOMPLETE / SKIP lines in the logs')
            if nwin == 0 and not per_hour:
                u.refuse(f'S-G10 no wideband {G} windows over {lst} (nocat:261): {why0}')
            if nwin == 0:
                raise NoInput(f'no wideband {G} window for {",".join(run_n)}: {why0}')
        report(u)

    ends = night_parts(ctx, lst, one_night)
    for G in groups:              # one group at a time; its nights run WIDEBAND_PARALLEL at a time (nocat:258)
        for part in ends:
            parallel(lambda g: one(g, part), [G], 1)


# ---------------------------------------------------------------------------------------------------------------------
# stage: tree
# ---------------------------------------------------------------------------------------------------------------------

def tree_refine_gate(ctx, lst, b, base=None):
    """S-G8 for tree B: [(subband, ok, why, refine log)] for every subband whose arm-B residuals the band's tree reads (the
    band itself, or a group's members - its wideband set-B residuals are built from theirs). Production builds the tree only
    after the x2 refine of every subband is complete (nocat:236-247, then :264)."""
    sbs = group_members(b) if b in _GROUPS_ALL else [b]
    return [(sb,) + tuple(refine_complete(ctx, lst, sb, base)) for sb in sbs]


def stage_tree(ctx, lst):
    S = ctx.S
    bands = [b for b in S.TREE_BANDS if not ctx.scopes or b in ctx.scopes]
    tree = ctx.tree_dir()
    if ctx.dry:
        base = ctx.input_base(f'{lst}_x2')
        plan(f'  STAGE tree {lst}: {len(bands)} band(s) ({S.TREE_PARALLEL} at a time); residuals {ctx.x2_dir(lst, base)}; '
             f'window PBs {ctx.lst_dir(lst, base)}; tree -> {tree}')
        ok, py = check_interpreter(interpreter_key('frames_sublst', 'tree'))
        ctx.gate('interpreter', ok, py)
        for b in bands:
            n = len(glob.glob(os.path.join(ctx.x2_dir(lst, base), f'{lst}_*', b, '?', f'sublst_{lst}_*_{b}_?_w?_resid_loo.fits')))
            plan(f'    UNIT {lst}_tree_{b}: {n} arm-B residual file(s)')
            for sb, ok, why, _ in tree_refine_gate(ctx, lst, b, base):
                ctx.gate(f'S-G8 x2 complete {sb}', ok, why)
            ctx.planned += 1
        return
    script = legacy_script('clv15', 'phase3_sublst_tenmin_tree.py')
    py = interpreter_key('frames_sublst', 'tree')
    if ctx.mirror:
        mirror_inputs(ctx, lst, list(ctx.C.instrument.ALL_SUBBANDS), with_groups=True)
    os.makedirs(tree, exist_ok=True)
    root, x2 = ctx.lst_dir(lst), ctx.x2_dir(lst)
    from exopipe.phase3.lib.masters.tier_sublst import frozen_weights

    def one(b):
        name = f'{lst}_tree_{b}'
        res_ = sorted(glob.glob(os.path.join(x2, f'{lst}_*', b, '?', f'sublst_{lst}_*_{b}_?_w?_resid_loo.fits')))
        pbs = sorted(glob.glob(os.path.join(root, f'{lst}_*', b, 'I', f'sublst_{lst}_*_{b}_I_w?_pb.fits')))
        wp = frozen_weights(lst, b)
        rlog = os.path.join(x2, 'logs', f'{lst}_{b}.log')
        gate = tree_refine_gate(ctx, lst, b)
        inputs = res_ + pbs + [p for p in (wp, rlog, script) if os.path.exists(p)] \
            + [g[3] for g in gate if g[3] != rlog and os.path.exists(g[3])]
        nights = sorted({re.search(r'_(\d{4}-\d\d-\d\d)_', os.path.basename(p)).group(1) for p in res_})
        admitted = exclusions().admitted(lst, b, nights)
        if try_resume(ctx.run, ctx.args, name, inputs, admitted):
            return
        with ctx.run.unit(name, tier=TIER, stage='tree', lst=lst, band=b) as u:
            for p in inputs:
                u.add_input(p)
            u.set_admitted(admitted)
            for sb, ok, why, _ in gate:
                if not ok:
                    u.refuse(f'S-G8 x2 refine of {lst} {sb} not complete ({why}): tree B is built only after the refine of '
                             f'every subband it reads (nocat:236-247 before :264)')
            cdir = os.path.join(tree, f'{lst}_{b}')
            # one writer per band's tree: the per-night entry (stage tree-nonmember) takes the same lease
            from exopipe.phase3.lib.frames import sublst_tree_nonmember as TN
            lease = TN.tree_lease(tree, lst, b, name)
            lease.acquire(say=lambda m: say(f'frames: [{name}] {m}'))
            try:
                clean_start(ctx.run, ctx.args, name, [os.path.join(cdir, 'frames.csv')])
                log = os.path.join(root, 'logs', f'tree_{lst}_{b}.log')
                res, lines = engine(script, ['--resid-root', x2, '--stack-root', root, '--tree', tree, '--lst', lst,
                                             '--subbands', b], py, log, unit=u)
            finally:
                lease.release()
            fin = [l for l in lines if l.startswith(f'TREE {lst} {b} ')]
            if not res.ok or not fin:
                why = refusal_line(lines, res)
                if res.refused:
                    u.refuse(f'S-G11 tree: {why} (log {log})')
                raise RuntimeError(f'tree failed: {why} (log {log})')
            u.note(fin[-1][:300])
            u.add_output(os.path.join(cdir, 'frames.csv'), 'tenmin_tree', lst=lst, band=b)
            if 'NO-WINDOWS' in fin[-1]:
                u.add_output(os.path.join(cdir, 'NO_WINDOWS.txt'), 'tenmin_tree', lst=lst, band=b)
            for p in sorted(glob.glob(os.path.join(cdir, 'bin_masters', f'PB_bin*_{b}.fits'))):
                u.add_output(p, 'tenmin_tree', lst=lst, band=b)
        report(u)

    parallel(one, bands, ctx.workers or S.TREE_PARALLEL)


# ---------------------------------------------------------------------------------------------------------------------
# stage: verify (content test (b))
# ---------------------------------------------------------------------------------------------------------------------

def stage_verify(ctx, lst):
    base = ctx.input_base(lst)
    root, x2 = ctx.lst_dir(lst, base), ctx.x2_dir(lst, base)
    tree = ctx.tree_dir()
    if ctx.mirror and not glob.glob(os.path.join(tree, f'{lst}_*')):
        tree = ctx.tree_dir(ctx.prod)
    bands = [b for b in ctx.S.TREE_BANDS if os.path.isdir(os.path.join(tree, f'{lst}_{b}'))]
    name = f'{lst}_verify'
    if ctx.dry:
        plan(f'  STAGE verify {lst}: content test (b) R1-R3 + residual cards on {root} + {x2}; trees of {len(bands)} band(s) '
             f'under {tree}')
        plan(f'    UNIT {name}')
        ctx.planned += 1
        return
    with ctx.run.unit(name, tier=TIER, stage='verify', lst=lst) as u:
        u.set_admitted(exclusions().admitted(lst, 'Full', _nights(root, lst)))
        u.add_output(root, 'sublst_residual_set', x2_root=x2, lst=lst)
        for b in bands:
            u.add_output(os.path.join(tree, f'{lst}_{b}', 'frames.csv'), 'tenmin_tree', lst=lst, band=b)
            nw = os.path.join(tree, f'{lst}_{b}', 'NO_WINDOWS.txt')
            if os.path.exists(nw):
                u.add_output(nw, 'tenmin_tree', lst=lst, band=b)
    report(u)
