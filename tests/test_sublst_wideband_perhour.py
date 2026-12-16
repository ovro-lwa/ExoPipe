#!/usr/bin/env python3
"""Data-free tests of the wideband stage's arm-A evidence in a per-hour run of ONE night (lib/frames/tier_sublst.py:
night_arm_a_complete, wideband_arm_a, stage_wideband).

A night of the per-hour path that is not in the window Masters gets its arm-A residuals from the unit
nonmember_<LST>_<night>_<sb> (stage nonmember), not from the LST-wide stage `masters --tier sublst --stages loo`. The
wideband stage of that one night therefore reads the record of the night's own unit where this root holds one (done
passes, any other status refuses) and keeps the LST-wide evidence for a subband without one. An LST-wide wideband run
reads the LST-wide evidence only.

The engine (clv15/phase3_sublst_wideband.py, production code) is replaced by a stub that refuses: a unit whose reason is
the stub's line passed every gate before the engine. The x2 residual's name tests replace it by a stand-in that writes the
group's products with the engine's header rule (the first member's header of each kind). The engine's own run on real data is in the record
exopipe_ops refactor_20261012/plan/stage_map_tools/perhour_wideband_nonmember_20261113/RECORD.md.

Run: python tests/test_sublst_wideband_perhour.py [test names]   (exit 0 = all passed, 1 = a failure, 2 = imports missing)
"""
import argparse
import contextlib
import csv
import inspect
import io
import json
import os
import shutil
import sys
import tempfile
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')

_IMPORT_ERROR = None
try:
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import cells, record
    from exopipe.phase3.lib.frames import tier_sublst as FT
    from exopipe.phase3.lib.masters import sublst_nonmember as NM
except Exception as e:  # noqa: BLE001
    _IMPORT_ERROR = e
    if __name__ != '__main__':
        raise

LST = '09h'
NIGHT = '2024-02-01'
G = 'Red'
STUB_LINE = 'REFUSED: stub engine (the gates before the engine passed)'


class Patch:
    """Set attributes for the duration of a with-block (module functions, config section values)."""

    def __init__(self, *triples):
        self.triples, self.old = triples, []

    def __enter__(self):
        for obj, name, val in self.triples:
            self.old.append((obj, name, getattr(obj, name)))
            setattr(obj, name, val)
        return self

    def __exit__(self, *exc):
        for obj, name, val in reversed(self.old):
            setattr(obj, name, val)


class Root:
    """A synthetic sub-LST root: a complete refine log for every member of the group, the night's directory, an exclusion
    list of its own, and a stub in place of the wideband engine (its calls are kept in `calls`)."""

    def __init__(self):
        self.dir = tempfile.mkdtemp(prefix='sublst_wideband_perhour_')
        self.root = os.path.join(self.dir, 'sublst')
        self.members = list(cells.band_members(G))
        self.calls = []
        os.makedirs(os.path.join(self.root, LST, f'{LST}_{NIGHT}'))
        logs = os.path.join(self.root, f'{LST}_x2', 'logs')
        os.makedirs(logs)
        for sb in self.members:
            with open(os.path.join(logs, f'{LST}_{sb}.log'), 'w') as f:
                f.write(f'SUBLST-REFINE {LST} {sb} aligned=12 refused=0 refused_rule=0 refused_night=0\n')
        self.decisions = os.path.join(self.dir, 'data_decisions.csv')
        with open(self.decisions, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['lst', 'subband', 'date', 'verdict', 'reason'])
            w.writerow(['23h', '18', '2020-01-01', 'exclude', 'unrelated'])
        self.gpu_cells = os.path.join(self.dir, 'snapshot_gpu_frame_cells.txt')
        with open(self.gpu_cells, 'w') as f:
            f.write('# none\n')
        self.script = os.path.join(self.dir, 'phase3_sublst_wideband.py')
        open(self.script, 'w').close()

        def engine(script, args_, python, log, unit=None, env=None, refusal_codes=(2,), refusal_text=None):
            self.calls.append(list(args_))
            res = types.SimpleNamespace(ok=False, refused=True, rc=2, reason='stub', tail=STUB_LINE, fallback_refusals=[])
            return res, [STUB_LINE]
        self._patch = Patch((CFG.paths, 'DATA_DECISIONS', self.decisions),
                            (CFG.paths, 'SNAPSHOT_GPU_FRAME_CELLS', self.gpu_cells),
                            (FT, 'legacy_script', lambda _r, _f: self.script), (FT, 'engine', engine))

    def __enter__(self):
        self._patch.__enter__()
        return self

    def __exit__(self, *exc):
        self._patch.__exit__(*exc)
        shutil.rmtree(self.dir, ignore_errors=True)

    def write_record(self, step, name, status, reason=None, **meta):
        p = record.record_path(self.root, step, name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w') as f:
            json.dump({'unit': name, 'status': status, 'reason': reason if reason is not None else
                       ('' if status == 'done' else 'N-9 test'), 'meta': meta}, f)
        return p

    def night_record(self, sb, status='done', stokes=('I', 'V'), reason=None):
        return self.write_record('frames', NM.unit_name(LST, NIGHT, sb), status, reason, stokes=list(stokes))

    def stack(self, sb, S='I', k=0, night=NIGHT):
        """One window stack of a night at a subband (an empty file: only its modification time is read)."""
        p = os.path.join(self.root, LST, f'{LST}_{night}', sb, S, f'sublst_{LST}_{night}_{sb}_{S}_w{k}.fits')
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, 'w').close()
        return p

    def batch_record(self, sb, status='done'):
        return self.write_record('masters', f'loo_{LST}_{sb}', status)

    def forget(self, step, name):
        os.remove(record.record_path(self.root, step, name))

    def args(self, **kw):
        a = dict(epochs=f'{LST}_{NIGHT}', cells=None, lsts=None, nights=None, scopes=G, stokes=None, stages='wideband',
                 from_stage=None, until_stage=None, dry_run=False, workers=1, fresh=False, supersede=None, resume=False,
                 sublst_groups=None, sublst_mirror=False, sublst_loo_evidence=None)
        a.update(kw)
        return argparse.Namespace(**a)

    def ctx(self, **kw):
        return FT._Ctx(self.args(**kw), record.Run('frames', ['test'], self.root, CFG))

    def run(self, **kw):
        """Run the stage through the frames tier; returns (the units of the run, what it printed)."""
        del self.calls[:]
        r = record.Run('frames', ['test'], self.root, CFG, dry_run=bool(kw.get('dry_run')))
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            FT.run(self.args(**kw), r)
        return r.units, out.getvalue()


def only(units, name):
    assert [u.name for u in units] == [name], [(u.name, u.status, u.reason) for u in units]
    return units[0]


# =====================================================================================================================
# the evidence
# =====================================================================================================================

def test_the_nights_own_record_decides_where_this_root_holds_one():
    with Root() as t:
        c, sb = t.ctx(), t.members[1]
        name = NM.unit_name(LST, NIGHT, sb)
        assert name == f'nonmember_{LST}_{NIGHT}_{sb}'
        # no record of the night's unit: nothing to say, and the LST-wide evidence decides (missing here)
        assert FT.night_arm_a_complete(c, LST, sb, NIGHT) is None
        ok, why, path, how = FT.wideband_arm_a(c, LST, sb, NIGHT)
        assert not ok and 'masters loo record' in why and why.endswith(': missing') and '--stages loo' in how, (why, how)
        assert path == record.record_path(t.root, 'masters', f'loo_{LST}_{sb}')
        # the night's record, done
        p = t.night_record(sb)
        assert FT.night_arm_a_complete(c, LST, sb, NIGHT) == (True, f"record of the night's own arm-A unit {name} ({p}): done", p)
        ok, why, path, how = FT.wideband_arm_a(c, LST, sb, NIGHT)
        assert ok and path == p and f'--stages nonmember --epochs {LST}_{NIGHT}' in how and sb in how, (why, how)
        # another night's record says nothing about this night
        assert FT.night_arm_a_complete(c, LST, sb, '2024-02-02') is None
        # any status but done refuses, also when the LST-wide record is done
        t.batch_record(sb)
        for status in ('refused', 'error', 'no-input', 'running', 'skipped-valid'):
            t.night_record(sb, status)
            ok, why, path, how = FT.wideband_arm_a(c, LST, sb, NIGHT)
            assert not ok and why.endswith(f': {status}') and path == p and '--stages nonmember' in how, (status, why)
        # an LST-wide run (no single night) reads the LST-wide evidence only
        ok, why, path, how = FT.wideband_arm_a(c, LST, sb)
        assert ok and 'masters loo record' in why and '--stages loo' in how
        t.forget('masters', f'loo_{LST}_{sb}')
        t.night_record(sb)
        assert not FT.wideband_arm_a(c, LST, sb)[0] and FT.wideband_arm_a(c, LST, sb, NIGHT)[0]


def plan_of(sbs, stokes=('I', 'V')):
    """A night_plan (the stack's admit record) with one stack job of the night per subband, and one of another night."""
    return lambda run, opts, lst, night, planned_now=False: (
        [(f'{LST}_{NIGHT}', sb, list(stokes), '/cubes') for sb in sbs]
        + [(f'{LST}_2024-01-02', '73MHz', ['I', 'V'], '/cubes')], ['plan.txt'], 'record')


def test_the_record_is_read_against_the_nights_job_plan():
    """Where this root holds the night's job plan: a subband with a stack job needs the night's own record (the LST-wide
    record does not stand in for it), done for every Stokes the plan owes; a record of a subband the plan does not hold
    says nothing; a plan that cannot be read refuses. The plan is read once per run."""
    with Root() as t:
        a, b, other = t.members[0], t.members[1], t.members[2]
        reads = []

        def plan(run, opts, lst, night, planned_now=False):
            reads.append(night)
            return plan_of([a, b])(run, opts, lst, night)

        with Patch((NM, 'night_plan', plan)):
            c = t.ctx()
            assert NM.night_owed(c.run, None, LST, NIGHT) == {a: ['I', 'V'], b: ['I', 'V']}   # the other night's job apart
            # a stack job in the plan and no record of the night's unit: not complete, also with the LST-wide record done
            t.batch_record(a)
            ok, why, path, how = FT.wideband_arm_a(c, LST, a, NIGHT)
            assert not ok and 'holds a stack job' in why and why.endswith(': missing') and '--stages nonmember' in how, why
            assert path == record.record_path(t.root, 'frames', NM.unit_name(LST, NIGHT, a))
            t.night_record(a)                                   # done for both Stokes: complete
            assert FT.wideband_arm_a(c, LST, a, NIGHT)[0]
            t.night_record(b, stokes=('I',))                    # done for Stokes I only: the plan owes V too
            ok, why, _p, how = FT.wideband_arm_a(c, LST, b, NIGHT)
            assert not ok and 'for Stokes I only' in why and 'owes Stokes V too' in why and '--stages nonmember' in how, why
            assert FT.wideband_arm_a(t.ctx(stokes='I'), LST, b, NIGHT)[0]     # ... which a run of Stokes I alone does not need
            # no stack job of the subband in the plan: a record of an earlier plan says nothing, the LST-wide evidence decides
            t.night_record(other, 'refused')
            assert FT.night_arm_a_complete(c, LST, other, NIGHT) is None
            ok, why, _p, how = FT.wideband_arm_a(c, LST, other, NIGHT)
            assert not ok and 'masters loo record' in why and '--stages loo' in how, why
            del reads[:]
            c = t.ctx()
            for sb in t.members:
                FT.wideband_arm_a(c, LST, sb, NIGHT)
            assert reads == [NIGHT], reads                      # one read of the plan per run
            # the stage: the group refuses on the subband whose record is missing
            for sb in t.members:
                t.night_record(sb)
                t.batch_record(sb)
            t.forget('frames', NM.unit_name(LST, NIGHT, b))
            u = only(t.run()[0], f'{LST}_wideband_{G}_{NIGHT}')
            assert u.status == 'refused' and f'arm A of {LST} {b} not complete' in u.reason and 'holds a stack job' in u.reason \
                and not t.calls, (u.status, u.reason)

        def broken(run, opts, lst, night, planned_now=False):
            raise ValueError('bad plan line')

        with Patch((NM, 'night_plan', broken)):                 # never taken for "no plan"
            ok, why, _p, _how = FT.wideband_arm_a(t.ctx(), LST, a, NIGHT)
            assert not ok and 'could not be read' in why and 'ValueError: bad plan line' in why, why
            u = only(t.run()[0], f'{LST}_wideband_{G}_{NIGHT}')
            assert u.status == 'refused' and 'could not be read' in u.reason and not t.calls, (u.status, u.reason)


def test_a_record_older_than_the_nights_newest_stack_is_not_complete():
    """The night's residuals are of the stack the unit read: a done record older than the night's newest window stack of
    the subband refuses (S-G8's rule); another night's stack, or another subband's, does not count."""
    with Root() as t:
        sb, name = t.members[1], f'{LST}_wideband_{G}_{NIGHT}'
        for m in t.members:
            t.night_record(m)
        p = record.record_path(t.root, 'frames', NM.unit_name(LST, NIGHT, sb))
        s = t.stack(sb, 'V', 2)
        os.utime(p, (1000, 1000))
        os.utime(s, (2000, 2000))
        c = t.ctx()
        ok, why, path, how = FT.wideband_arm_a(c, LST, sb, NIGHT)
        assert not ok and "older than the night's newest" in why and path == p and '--stages nonmember' in how, why
        u = only(t.run()[0], name)
        assert u.status == 'refused' and f'arm A of {LST} {sb} not complete' in u.reason and 'older than' in u.reason \
            and not t.calls, (u.status, u.reason)
        os.utime(s, (500, 500))                               # the stack is older than the record: complete
        os.utime(t.stack(sb, 'I', 0, night='2024-01-02'), (3000, 3000))
        os.utime(t.stack(t.members[2], 'I', 0), (900, 900))
        assert FT.wideband_arm_a(c, LST, sb, NIGHT)[0]
        u = only(t.run()[0], name)
        assert u.status == 'refused' and STUB_LINE in u.reason and len(t.calls) == 1, (u.status, u.reason)


# =====================================================================================================================
# the stage
# =====================================================================================================================

def test_per_hour_wideband_of_one_night_passes_on_the_nights_records():
    with Root() as t:
        name = f'{LST}_wideband_{G}_{NIGHT}'
        # nothing recorded: refused on arm A (the LST-wide evidence, missing), before the engine
        u = only(t.run()[0], name)
        assert u.status == 'refused' and u.reason.startswith(f'arm A of {LST} {t.members[0]} not complete (masters loo record') \
            and '`masters --tier sublst --stages loo`' in u.reason and not t.calls, (u.status, u.reason, t.calls)
        # the night's unit done at every member: every gate passes and the engine is called for that night only
        recs = [t.night_record(sb) for sb in t.members]
        u = only(t.run()[0], name)
        assert u.status == 'refused' and STUB_LINE in u.reason, (u.status, u.reason)
        assert len(t.calls) == 1 and t.calls[0][t.calls[0].index('--nights') + 1] == NIGHT \
            and t.calls[0][t.calls[0].index('--groups') + 1] == G, t.calls
        ins = [(i['path'] if isinstance(i, dict) else i) for i in u.inputs]
        assert all(p in ins for p in recs), (recs, ins)                  # the records are inputs: a rerun of one re-opens it
        assert not [p for p in ins if os.sep + 'masters' + os.sep in p], ins


def test_a_member_whose_unit_of_the_night_is_not_done_refuses():
    with Root() as t:
        name = f'{LST}_wideband_{G}_{NIGHT}'
        for sb in t.members:
            t.night_record(sb)
        bad = t.members[2]
        t.night_record(bad, 'refused')
        u = only(t.run()[0], name)
        assert u.status == 'refused' and u.reason.startswith(f'arm A of {LST} {bad} not complete (record of the night\'s own '
                                                             f'arm-A unit nonmember_{LST}_{NIGHT}_{bad}') \
            and u.reason.rstrip().endswith(f'run `frames --tier sublst --stages nonmember --epochs {LST}_{NIGHT}` for {bad} '
                                           f'first') and not t.calls, (u.status, u.reason, t.calls)
        # ... also when the LST-wide record of that subband is done: the night's own unit wrote (or refused) its residuals
        t.batch_record(bad)
        u = only(t.run()[0], name)
        assert u.status == 'refused' and f'nonmember_{LST}_{NIGHT}_{bad}' in u.reason and not t.calls, (u.status, u.reason)


def test_a_member_without_a_record_of_the_night_keeps_the_lst_wide_evidence():
    with Root() as t:
        name = f'{LST}_wideband_{G}_{NIGHT}'
        other = t.members[-1]                      # the night is in the window Masters there: no unit of the night
        for sb in t.members[:-1]:
            t.night_record(sb)
        u = only(t.run()[0], name)
        assert u.status == 'refused' and u.reason.startswith(f'arm A of {LST} {other} not complete (masters loo record') \
            and not t.calls, (u.status, u.reason)
        p = t.batch_record(other)
        u = only(t.run()[0], name)
        assert u.status == 'refused' and STUB_LINE in u.reason and len(t.calls) == 1, (u.status, u.reason, t.calls)
        assert p in [(i['path'] if isinstance(i, dict) else i) for i in u.inputs]


def test_an_lst_wide_run_reads_the_lst_wide_evidence_only():
    with Root() as t:
        for sb in t.members:
            t.night_record(sb)
        u = only(t.run(epochs=None, lsts=LST)[0], f'{LST}_wideband_{G}')
        assert u.status == 'refused' and 'masters loo record' in u.reason and '--stages loo' in u.reason and not t.calls, \
            (u.status, u.reason)
        # ... and so does an LST-wide run narrowed to the one night with --nights (intermittent mode: never a per-hour unit)
        u = only(t.run(epochs=None, lsts=LST, nights=NIGHT)[0], f'{LST}_wideband_{G}')
        assert u.status == 'refused' and 'masters loo record' in u.reason and not t.calls, (u.status, u.reason)


def test_the_dry_run_reads_the_same_evidence():
    with Root() as t:
        for sb in t.members[:-1]:
            t.night_record(sb)
        units, out = t.run(dry_run=True)
        lines = [l.strip() for l in out.splitlines() if 'gate arm A complete' in l]
        assert len(lines) == len(t.members), out
        for sb, l in zip(t.members[:-1], lines):
            assert l.startswith(f'gate arm A complete {sb}: pass - record of the night\'s own arm-A unit '
                                f'nonmember_{LST}_{NIGHT}_{sb}'), l
        assert lines[-1].startswith(f'gate arm A complete {t.members[-1]}: WOULD REFUSE - masters loo record'), lines[-1]
        assert f'UNIT {LST}_wideband_{G}_{NIGHT}:' in out and not t.calls
        assert not os.path.exists(os.path.join(t.root, '_records', 'frames', f'{LST}_wideband_{G}_{NIGHT}.json'))


# =====================================================================================================================
# 18 MHz whose unit of the night was refused as a whole (Gregg 2026-10-17: "Red can be built without 18 MHz, i.e. using
# just the 4 other subbands"): the refused unit leaves it out of the group instead of refusing the group, whatever the
# gate (widened 2026-11-14 from N-6/N-7: the all-nights path builds the group without it at S-G9 whatever the reason)
# =====================================================================================================================

N6 = 'N-6: no installed window Master of 09h 18MHz Stokes I under /x: the batch stage writes them'
N7 = "N-7: 09h_2024-02-01 18MHz: no window of the night has an installed window Master (6 window stack(s)): ..."
N1 = ('N-1: 09h 18MHz 2024-02-01 is excluded in data_decisions.csv (core.exclusions): exclusion is absolute - no residual '
      'of an excluded night')
N4 = 'N-4: no admission record /x/admit.json; N-4: no window stack of Stokes V under /x'
N9 = 'N-9: 09h_2024-02-01 18MHz: the stack and the installed window Master carry different flux scales (...)'
N12 = 'N-12: 2 of 6 residual(s) failed the content test, e.g. /x/r.fits: every residual this unit wrote was removed'
GM01 = 'G-M01: the two exclusion readers disagree on (09h, 18MHz, 2024-02-01)'
WHOLE_UNIT = (N1, N4, N6, N7, N9, N12, GM01)


def resid(t, sb, x2=False, S='V', k=1):
    """One residual of the night at a subband: arm A under <root>/<LST>/, the x2-aligned one under <root>/<LST>_x2/."""
    d = os.path.join(t.root, f'{LST}_x2' if x2 else LST, f'{LST}_{NIGHT}', sb, S)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f'sublst_{LST}_{NIGHT}_{sb}_{S}_w{k}_resid_loo.fits')
    open(p, 'w').close()
    return p


def test_eighteen_mhz_refused_as_a_whole_is_left_out():
    with Root() as t:
        name, sb = f'{LST}_wideband_{G}_{NIGHT}', '18MHz'
        assert t.members[0] == sb and tuple(CFG.frames_sublst.WIDEBAND_OPTIONAL) == (sb,)
        for m in t.members:
            t.night_record(m)
        for reason in WHOLE_UNIT:
            p = t.night_record(sb, 'refused', reason=reason)
            lo = FT.optional_member_left_out(t.ctx(), LST, sb, NIGHT)
            assert lo[0] and f'nonmember_{LST}_{NIGHT}_{sb}' in lo[1] and reason[:40] in lo[1], lo
            u = only(t.run()[0], name)
            assert u.status == 'refused' and STUB_LINE in u.reason and len(t.calls) == 1, (u.status, u.reason)
            assert list(u.meta['left_out']) == [sb] and any(n.startswith(f'{sb} left out') for n in u.notes), (u.meta, u.notes)
            assert p in [(i['path'] if isinstance(i, dict) else i) for i in u.inputs]      # a new record re-opens the unit
        # S-G8 is not read for it either: the refine-nonmember stage writes no 18 MHz residual of the night
        os.remove(os.path.join(t.root, f'{LST}_x2', 'logs', f'{LST}_{sb}.log'))
        u = only(t.run()[0], name)
        assert u.status == 'refused' and STUB_LINE in u.reason and len(t.calls) == 1, (u.status, u.reason)
        units, out = t.run(dry_run=True)
        assert f'gate arm A complete {sb}: not required - {sb} left out' in out and f'gate S-G8 x2 complete {sb}: not ' \
            f'required' in out and f'{sb}: WOULD REFUSE' not in out and not units and not t.calls, out
        # an LST-wide run is untouched: it reads the LST-wide evidence
        u = only(t.run(epochs=None, lsts=LST)[0], f'{LST}_wideband_{G}')
        assert u.status == 'refused' and f'arm A of {LST} {sb} not complete (masters loo record' in u.reason, u.reason


def test_eighteen_mhz_is_not_left_out_on_another_status():
    with Root() as t:
        name, sb = f'{LST}_wideband_{G}_{NIGHT}', '18MHz'
        for m in t.members:
            t.night_record(m)
        # a unit that was not refused as a whole: it failed, is running, or ended no-input outside the Masters
        for status, reason in (('error', N6), ('error', N1), ('running', ''), ('no-input', 'nothing to subtract')):
            t.night_record(sb, status, reason=reason)
            assert FT.optional_member_left_out(t.ctx(), LST, sb, NIGHT) is None, (status, reason)
            u = only(t.run()[0], name)
            assert u.status == 'refused' and u.reason.startswith(f'arm A of {LST} {sb} not complete') and not t.calls, \
                (status, u.reason)
        # another subband refused as a whole refuses the group, whatever the gate: 18 MHz is the one exception
        t.night_record(sb)
        other = t.members[1]
        for reason in WHOLE_UNIT:
            t.night_record(other, 'refused', reason=reason.replace(sb, other))
            assert FT.optional_member_left_out(t.ctx(), LST, other, NIGHT) is None
            u = only(t.run()[0], name)
            assert u.status == 'refused' and u.reason.startswith(f'arm A of {LST} {other} not complete') and \
                not t.calls, (reason, u.reason)


def test_eighteen_mhz_with_a_residual_of_the_night_on_disk_refuses():
    """A residual of the night left by an earlier run would be stacked by the engine: the group refuses, naming it."""
    with Root() as t:
        name, sb = f'{LST}_wideband_{G}_{NIGHT}', '18MHz'
        for m in t.members:
            t.night_record(m)
        for x2, reason in ((False, N7), (True, N7), (False, N1), (True, N9)):
            t.night_record(sb, 'refused', reason=reason)
            r = resid(t, sb, x2=x2)
            lo = FT.optional_member_left_out(t.ctx(), LST, sb, NIGHT)
            assert lo[0] is False and r in lo[1] and 'move them aside' in lo[1] and \
                f'refused ({reason.split(":")[0]})' in lo[1], lo
            u = only(t.run()[0], name)
            assert u.status == 'refused' and u.reason.startswith(f'arm A of {LST} {sb} not complete') and r in u.reason \
                and u.reason.rstrip().endswith('first') and not t.calls, u.reason
            units, out = t.run(dry_run=True)
            assert f'gate arm A complete {sb}: WOULD REFUSE' in out and r in out, out
            os.remove(r)
        resid(t, t.members[1])                    # another subband's residual does not count
        assert FT.optional_member_left_out(t.ctx(), LST, sb, NIGHT)[0]


def test_eighteen_mhz_refusal_older_than_a_stack_or_a_master_refuses():
    """The refusal holds for the stacks, Masters and exclusion list it read: a newer window stack of the night, a window
    Master installed after it, or a later edit of the exclusion list refuses until the unit runs again."""
    with Root() as t:
        name, sb = f'{LST}_wideband_{G}_{NIGHT}', '18MHz'
        for m in t.members:
            t.night_record(m)
        p = t.night_record(sb, 'refused', reason=N6)
        os.utime(p, (2000, 2000))
        os.utime(t.decisions, (1000, 1000))
        os.utime(t.gpu_cells, (1000, 1000))
        s = t.stack(sb, 'I', 0)
        md = os.path.join(t.root, f'{LST}_masters', sb, 'V')
        os.makedirs(md)
        mp = os.path.join(md, f'sublst_master_{LST}_{sb}_V_w4.fits')
        open(mp, 'w').close()
        for newer, older in ((s, mp), (mp, s), (t.decisions, s)):
            os.utime(newer, (3000, 3000))
            os.utime(older, (1000, 1000))
            os.utime(mp if newer is t.decisions else t.decisions, (1000, 1000))
            lo = FT.optional_member_left_out(t.ctx(), LST, sb, NIGHT)
            assert lo[0] is False and newer in lo[1] and 'run the unit again' in lo[1], lo
            u = only(t.run()[0], name)
            assert u.status == 'refused' and newer in u.reason and not t.calls, u.reason
        os.utime(t.decisions, (1000, 1000))
        os.utime(t.stack(sb, 'V', 2, night='2024-01-02'), (3000, 3000))     # another night's stack does not count
        assert FT.optional_member_left_out(t.ctx(), LST, sb, NIGHT)[0]
        u = only(t.run()[0], name)
        assert u.status == 'refused' and STUB_LINE in u.reason and len(t.calls) == 1, u.reason


def test_eighteen_mhz_refusal_older_than_any_evidence_of_the_unit_refuses():
    """Review of PR 68: the refusal is judged against every file the unit judges by (FT.night_unit_evidence), not only the
    window stacks: e.g. an N-3 refusal (stack record not complete), then the stack record completes with no new window file
    - the refusal no longer holds and the group refuses until the unit runs again."""
    from exopipe.phase3.lib.masters import tier_sublst as MT
    with Root() as t:
        name, sb, cell = f'{LST}_wideband_{G}_{NIGHT}', '18MHz', f'{LST}_{NIGHT}'
        for m in t.members:
            t.night_record(m)
        win = t.stack(sb, 'I', 0)
        files = [t.write_record('frames', f'admit_{cell}', 'done'), t.write_record('masters', f'admit_{cell}', 'done'),
                 t.write_record('frames', MT.stack_unit_name(LST, NIGHT, sb), 'done'),
                 t.write_record('masters', MT.stack_unit_name(LST, NIGHT, sb), 'done')]
        P = MT.stack_products(t.root, LST, cell, sb, 'V')
        for q in (P['log'], P['admission'], P['fluxdc'], win[:-5] + '_nframes.fits', win[:-5] + '_pb.fits',
                  NM.master_products(t.root, LST, sb, 'I', 3)[1]):
            os.makedirs(os.path.dirname(q), exist_ok=True)
            open(q, 'w').close()
            files.append(q)
        files += [win, t.decisions, t.gpu_cells]
        assert sorted(files) == FT.night_unit_evidence(t.ctx(), LST, sb, NIGHT), FT.night_unit_evidence(t.ctx(), LST, sb, NIGHT)
        # the admit records (the night's job plan) are evidence too; a record without a readable plan is the plan gate's
        # (test_eighteen_mhz_review60_plan_gate_kept_...), so the rest is judged without them
        for q in files[:2]:
            os.remove(q)
        files = files[2:]
        p = t.night_record(sb, 'refused', reason='N-3 (G-S05): stack job(s) not complete by their record: [...]')
        os.utime(p, (2000, 2000))
        for q in files:
            os.utime(q, (1000, 1000))
        assert FT.optional_member_left_out(t.ctx(), LST, sb, NIGHT)[0]
        for q in files:
            os.utime(q, (3000, 3000))
            lo = FT.optional_member_left_out(t.ctx(), LST, sb, NIGHT)
            assert lo[0] is False and q in lo[1] and '(N-3)' in lo[1] and 'run the unit again' in lo[1], (q, lo)
            os.utime(q, (1000, 1000))
        os.utime(files[0], (3000, 3000))                  # the stack record completed after the refusal
        u = only(t.run()[0], name)
        assert u.status == 'refused' and files[0] in u.reason and not t.calls, u.reason


def test_eighteen_mhz_excluded_at_the_night_builds_the_group_from_the_rest():
    """An exclusion row of the night at 18 MHz: the nonmember stage refuses the night's 18 MHz unit (N-1), and the group is
    built from its other members, as the all-nights path builds it (engine gate S-G9)."""
    with Root() as t:
        name, sb = f'{LST}_wideband_{G}_{NIGHT}', '18MHz'
        with open(t.decisions, 'a', newline='') as f:
            csv.writer(f).writerow([LST, '18', NIGHT, 'exclude', 'test: 18 MHz of the night'])
        os.utime(t.decisions, (1000, 1000))
        for m in t.members:
            t.night_record(m)
        p = t.night_record(sb, 'refused', reason=N1)
        assert FT.exclusions().is_excluded(LST, sb, NIGHT) and FT.exclusions().admitted(LST, G, [NIGHT]) == [NIGHT]
        u = only(t.run()[0], name)
        assert u.status == 'refused' and STUB_LINE in u.reason and len(t.calls) == 1, (u.status, u.reason)
        assert list(u.meta['left_out']) == [sb] and 'N-1: ' in u.meta['left_out'][sb], u.meta
        assert p in [(i['path'] if isinstance(i, dict) else i) for i in u.inputs]


def test_eighteen_mhz_review60_plan_gate_kept_and_left_out_evidence_not_read():
    """Review of PR 60: a job plan that cannot be read is never overridden by a refused 18 MHz record; a left-out
    member's arm-A and S-G8 evidence is not read, and its refused record of the night is the unit's input for it."""
    with Root() as t:
        name, sb = f'{LST}_wideband_{G}_{NIGHT}', '18MHz'
        for m in t.members:
            t.night_record(m)
        p = t.night_record(sb, 'refused', reason=N6)

        def broken(run, opts, lst, night, planned_now=False):
            raise ValueError('bad plan line')

        with Patch((NM, 'night_plan', broken)):
            assert FT.optional_member_left_out(t.ctx(), LST, sb, NIGHT) is None
            u = only(t.run()[0], name)
            assert u.status == 'refused' and 'could not be read' in u.reason and not t.calls, (u.status, u.reason)
        seen = []
        arm, ref = FT.wideband_arm_a, FT.refine_complete
        with Patch((FT, 'wideband_arm_a', lambda c, l, s, *a, **k: (seen.append(s), arm(c, l, s, *a, **k))[1]),
                   (FT, 'refine_complete', lambda c, l, s, *a, **k: (seen.append(s), ref(c, l, s, *a, **k))[1])):
            u = only(t.run()[0], name)
        assert u.status == 'refused' and STUB_LINE in u.reason and len(t.calls) == 1, u.reason
        assert sb not in seen and set(seen) == set(t.members) - {sb}, seen
        ins = [(i['path'] if isinstance(i, dict) else i) for i in u.inputs]
        assert p in ins and os.path.join(t.root, f'{LST}_x2', 'logs', f'{LST}_{sb}.log') not in ins, ins


# =====================================================================================================================
# a night IN the window Masters (Gregg 2026-11-13): the per-hour 10-minute steps end no-input
# =====================================================================================================================

def window_weights(t, sb, w, S='I', k=3):
    """One installed window Master's weights record of (LST, sb) giving the night the weight w."""
    p = os.path.join(t.root, f'{LST}_masters', sb, S, f'sublst_master_{LST}_{sb}_{S}_w{k}_weights.csv')
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w') as f:
        f.write(f'night,weight\n2024-01-02,0.8\n{NIGHT},{w}\n')
    open(p[:-len('_weights.csv')] + '.fits', 'w').close()             # membership counts an installed Master only


def test_a_group_with_a_member_subband_ends_no_input():
    with Root() as t:
        name = f'{LST}_wideband_{G}_{NIGHT}'
        for sb in t.members:
            t.night_record(sb)
        sb = t.members[1]
        window_weights(t, sb, 0.0)                    # listed at weight 0: not a constituent, the gates and engine run
        u = only(t.run()[0], name)
        assert u.status == 'refused' and STUB_LINE in u.reason and len(t.calls) == 1, (u.status, u.reason)
        window_weights(t, sb, 0.6)                    # a constituent of ONE member subband's window Master
        u = only(t.run()[0], name)
        assert u.status == 'no-input' and not t.calls, (u.status, u.reason, t.calls)
        assert f'Masters of 1 member subband(s) ({sb})' in u.reason and "'sublst-lst'" in u.reason, u.reason
        assert u.meta['master_member'] == {sb: [['I', 3, 0.6]]}, u.meta
        units, out = t.run(dry_run=True)
        assert not units and f'UNIT {name}: NO-INPUT - ' in out and not t.calls, out
        # an LST-wide run is the batch chain's: membership does not apply
        u = only(t.run(epochs=None, lsts=LST, nights=f'{NIGHT},2024-01-02')[0], f'{LST}_wideband_{G}')
        assert u.status != 'no-input' or 'IS in the installed window' not in u.reason, (u.status, u.reason)


def test_the_stack_of_a_member_subband_ends_no_input():
    got = []

    def stack_night(run, lst, night, subbands=None, **kw):
        got.append(list(subbands or []))
        return {'stack_units': [], 'jobs': [], 'left_out': []}

    from exopipe.phase3.lib.masters import tier_sublst as MT
    with Root() as t, Patch((MT, 'stack_night', stack_night)):
        a, b = t.members[1], t.members[2]
        window_weights(t, a, 0.9, S='V', k=0)
        units, _out = t.run(stages='stack', scopes=f'{a},{b}')
        from exopipe.phase3.lib.masters import sublst_nonmember as NM
        u = only(units, NM.member_stack_unit_name(LST, NIGHT, a))   # its own name: never the night's stack unit
        assert u.name != MT.stack_unit_name(LST, NIGHT, a), u.name
        assert u.status == 'no-input' and 'w0 Stokes V weight 0.9' in u.reason, (u.status, u.reason)
        assert u.meta['master_member'] == [['V', 0, 0.9]] and got == [[b]], (u.meta, got)
        window_weights(t, b, 0.2)                     # every selected subband a member: no stack call at all
        del got[:]
        units, _out = t.run(stages='stack', scopes=f'{a},{b}')
        assert sorted(x.status for x in units) == ['no-input', 'no-input'] and not got, ([(x.name, x.status) for x in units], got)


# =====================================================================================================================
# the wideband x2 residual's name (R-GREGG-20261113-SPEEDUP-CHECKIN-TEN-ANSWERS (9b))
# =====================================================================================================================

KINDS = {'stack': '.fits', 'pb': '_pb.fits', 'nf': '_nframes.fits', 'rA': '_resid_loo.fits', 'rB': '_resid_loo.fits'}


def product(t, sb, S, kind, k=0):
    d = os.path.join(t.root, f'{LST}_x2' if kind == 'rB' else LST, f'{LST}_{NIGHT}', sb, S)
    return os.path.join(d, f'sublst_{LST}_{NIGHT}_{sb}_{S}_w{k}{KINDS[kind]}')


def members_written(t, named=True):
    """Every member's five window-0 products in both Stokes (64 x 64 px, value 1 + member index), DATE-OBS staggered so
    the EARLIEST is the third member's, never the first's (the engine copies the first member's header); the x2 residual
    (set B) carries the member's own name when ``named`` (lib/flow/sublst_nonmember_refine.residual_header), as the
    per-hour refine writes it. The stack and residuals carry the night's own frequency (RESTFRQ = FREQAXIS = the member's
    config center - 11.7 kHz, FREQSRC = a Phase-1 frame name) as the stack engine writes them since 2026-12-11; the PB and
    count maps carry none. Returns {sb: DATE-OBS}."""
    import numpy as np
    from astropy.io import fits
    from exopipe.common import phase2_config as P2
    dob = {sb: f'{NIGHT}T10:0{5 - i if i != 2 else 0}:01.000' for i, sb in enumerate(t.members)}
    assert min(dob.values()) == dob[t.members[2]] and dob[t.members[0]] != dob[t.members[2]], dob
    for i, sb in enumerate(t.members):
        for S in ('I', 'V'):
            for kind in KINDS:
                h = fits.Header()
                h['DATE-OBS'], h['DATE-END'] = dob[sb], f'{NIGHT}T10:09:59.000'
                h['LSTBIN'] = 0
                if kind == 'rB' and named:
                    h['PRODNAME'] = (NM.window_residual_name(sb, S, LST, 0, dob[sb]), NM.PRODNAME_COMMENT)
                if kind not in ('pb', 'nf'):
                    own = P2.SUBBAND_FREQ_HZ[sb]['center'] - 11700.0
                    h['RESTFRQ'], h['FREQAXIS'] = own, own
                    h['FREQSRC'] = f"{sb}-Clean-Snapshot-{NIGHT.replace('-', '')}_100000-image.fits"
                p = product(t, sb, S, kind)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                fits.writeto(p, np.full((64, 64), 1.0 + i, np.float32), h, overwrite=True)
    later = os.stat(product(t, t.members[-1], 'V', 'rB')).st_mtime + 2     # the refine logs after the stacks (S-G8)
    for sb in t.members:
        os.utime(os.path.join(t.root, f'{LST}_x2', 'logs', f'{LST}_{sb}.log'), (later, later))
    return dob


def wideband_engine(t, wbmemb_of_rb=None, log_members=None):
    """A stand-in for clv15/phase3_sublst_wideband.py that does what it does to a header (wideband:145-185): every product
    of the group takes its FIRST member's header of that kind, plus WIDEBAND / WBMEMB / WBWGTS; pixels = the equal-weight
    member mean (the minimum for _nframes); a window and its residuals carry the WBWGTS-weighted mean of the members' own
    RESTFRQ and FREQAXIS (WBFREQ = that axis), FREQSRC = the window stack's name (2026-12-11). ``wbmemb_of_rb``: a WBMEMB written on the x2 residual only (to make its name
    unbuildable); ``log_members``: the members its log line names, when not the real ones."""
    import numpy as np
    from astropy.io import fits

    def engine(script, args_, python, log, unit=None, env=None, refusal_codes=(2,), refusal_text=None):
        t.calls.append(list(args_))
        w = ','.join(['0.2'] * len(t.members))
        for S in ('I', 'V'):
            for kind in KINDS:
                with fits.open(product(t, t.members[0], S, kind), memmap=False) as hd:
                    h0 = hd[0].header.copy()
                arr = (np.min if kind == 'nf' else np.mean)([fits.getdata(product(t, sb, S, kind), memmap=False)
                                                            for sb in t.members], axis=0)
                h0['WIDEBAND'] = G
                h0['WBMEMB'] = wbmemb_of_rb if (kind == 'rB' and wbmemb_of_rb) else ','.join(t.members)
                h0['WBWGTS'] = w
                if kind not in ('pb', 'nf'):
                    hs = []
                    for sb in t.members:
                        with fits.open(product(t, sb, S, kind), memmap=False) as hd:
                            hs.append(hd[0].header)
                    h0['RESTFRQ'] = float(np.mean([x['RESTFRQ'] for x in hs]))      # equal weights 0.2
                    h0['FREQAXIS'] = h0['WBFREQ'] = float(np.mean([x['FREQAXIS'] for x in hs]))
                    h0['FREQSRC'] = os.path.basename(product(t, G, S, 'stack'))
                p = product(t, G, S, kind)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                fits.PrimaryHDU(arr.astype(np.float32), h0).writeto(p + '.part.fits', overwrite=True)
                os.replace(p + '.part.fits', p)
        lines = [f'WIDEBAND {LST} {NIGHT} {G} w0 members={",".join(log_members or t.members)} weights={w}',
                 f'SUBLST-WIDEBAND {LST} groups={G} windows=1 skipped=0 refused_band_rule=0 refused_incomplete=0']
        res = types.SimpleNamespace(ok=True, refused=False, rc=0, reason='', tail='\n'.join(lines), fallback_refusals=[])
        return res, lines
    return engine


def test_the_red_x2_residual_carries_the_red_name_never_a_members():
    """The engine copies the first member's header, so the Red x2 residual inherits 18 MHz's PRODNAME; the stage replaces
    it with Red's own name in the archive writer's form, epoch = the earliest member window stack DATE-OBS (the third
    member's here), pixels unchanged; no other product carries a name; no temporary file is left."""
    import numpy as np
    from astropy.io import fits
    from exopipe.phase3.core import products
    with Root() as t:
        dob = members_written(t)
        for sb in t.members:
            t.night_record(sb)
        with Patch((FT, 'engine', wideband_engine(t))):
            u = only(t.run()[0], f'{LST}_wideband_{G}_{NIGHT}')
        assert u.status == 'done', (u.status, u.reason)
        assert len(t.calls) == 1 and len(u.outputs) == 10 and all(x['passed'] for x in u.tests), u.tests
        for S in ('I', 'V'):
            rb = product(t, G, S, 'rB')
            h = fits.getheader(rb, memmap=False)
            want = NM.window_residual_name(G, S, LST, 0, dob[t.members[2]])
            assert h['PRODNAME'] == want and h.comments['PRODNAME'] == NM.PRODNAME_COMMENT, (h['PRODNAME'], want)
            p = products.parse_name(h['PRODNAME'])
            assert p['grammar'] == 'phase3' and products.build_name(**p) == h['PRODNAME']
            assert (p['scope'], p['stokes'], p['cadence'], p['lst'], p['lst_bin'], p['epoch']) == \
                (G, S, '10min', LST, 0, dob[t.members[2]][:19].replace('-', '').replace(':', '')), p
            for sb in t.members:          # never a member subband's name, of any member's epoch
                assert h['PRODNAME'] != NM.window_residual_name(sb, S, LST, 0, dob[sb]), sb
                assert not h['PRODNAME'].startswith(sb + '_'), h['PRODNAME']
            assert u.meta['wideband_names'][os.path.basename(rb)] == {
                'name': want, 'inherited': NM.window_residual_name(t.members[0], S, LST, 0, dob[t.members[0]])}
            data = fits.getdata(rb, memmap=False)
            assert data.dtype == np.dtype('>f4') and np.array_equal(data, np.mean(
                [fits.getdata(product(t, sb, S, 'rB'), memmap=False) for sb in t.members], axis=0).astype(np.float32))
            for kind in ('stack', 'pb', 'nf', 'rA'):
                assert 'PRODNAME' not in fits.getheader(product(t, G, S, kind), memmap=False), kind
            assert sorted(os.listdir(os.path.dirname(rb))) == [os.path.basename(rb)]       # no temporary file left
        # the content test refuses an inherited (member's) name on the group's x2 residual, and a name on any other product
        from exopipe.phase3.lib.frames import tests_sublst as TS
        rb = product(t, G, 'I', 'rB')
        with fits.open(rb, memmap=False) as hd:
            d, h = hd[0].data, hd[0].header.copy()
        h['PRODNAME'] = NM.window_residual_name(t.members[0], 'I', LST, 0, dob[t.members[0]])
        fits.writeto(rb, d, h, overwrite=True)
        ok, _n, why = TS.wideband_content(rb)
        assert not ok and 'is not the group\'s name' in why, why
        st = product(t, G, 'I', 'stack')
        with fits.open(st, memmap=False) as hd:
            d, h = hd[0].data, hd[0].header.copy()
        h['PRODNAME'] = NM.window_residual_name(G, 'I', LST, 0, dob[t.members[2]])
        fits.writeto(st, d, h, overwrite=True)
        ok, _n, why = TS.wideband_content(st)
        assert not ok and 'on a stack product' in why, why
        # ... and a set-B residual without a name (9b: every one carries the group's own)
        with fits.open(rb, memmap=False) as hd:
            d, h = hd[0].data, hd[0].header.copy()
        del h['PRODNAME']
        fits.writeto(rb, d, h, overwrite=True)
        ok, _n, why = TS.wideband_content(rb)
        assert not ok and 'no PRODNAME on the set-B residual' in why, why


def test_an_unnamed_member_set_still_names_the_group_residual():
    """Members written by the batch refine (production's phase3_sublst_refine.py in place) carry no PRODNAME, so the engine
    copies none; the group's x2 residual is named from the group all the same (its WBMEMB and the member window stacks),
    independent of the first member's header. A difference from production, which writes no name there (9b)."""
    from astropy.io import fits
    with Root() as t:
        dob = members_written(t, named=False)
        for sb in t.members:
            t.night_record(sb)
        with Patch((FT, 'engine', wideband_engine(t))):
            u = only(t.run()[0], f'{LST}_wideband_{G}_{NIGHT}')
        assert u.status == 'done' and all(x['passed'] for x in u.tests), (u.status, u.reason, u.tests)
        for S in ('I', 'V'):
            rb = product(t, G, S, 'rB')
            want = NM.window_residual_name(G, S, LST, 0, dob[t.members[2]])
            assert fits.getheader(rb, memmap=False)['PRODNAME'] == want
            assert u.meta['wideband_names'][os.path.basename(rb)] == {'name': want, 'inherited': None}


def test_a_group_name_that_cannot_be_built_refuses_and_leaves_no_member_name():
    """WBMEMB of the x2 residual differs from the group window stack's: the group's name cannot be built, so the unit
    refuses and the inherited member name is removed - no file keeps a name that is not its own. Unnamed members: the same
    refusal, nothing to remove."""
    from astropy.io import fits
    for named in (True, False):
        with Root() as t:
            members_written(t, named=named)
            for sb in t.members:
                t.night_record(sb)
            with Patch((FT, 'engine', wideband_engine(t, wbmemb_of_rb=','.join(t.members[1:])))):
                u = only(t.run()[0], f'{LST}_wideband_{G}_{NIGHT}')
            assert u.status == 'refused' and f'cannot be named as {G}' in u.reason, u.reason
            assert ('was removed' in u.reason) == named, u.reason
            assert 'PRODNAME' not in fits.getheader(product(t, G, 'I', 'rB'), memmap=False)


def test_members_of_the_engine_log_must_be_the_group_stacks():
    """The members the engine's log line names must be the group window stack's WBMEMB, else the group is not named."""
    with Root() as t:
        members_written(t)
        for sb in t.members:
            t.night_record(sb)
        with Patch((FT, 'engine', wideband_engine(t, log_members=t.members[:-1]))):
            u = only(t.run()[0], f'{LST}_wideband_{G}_{NIGHT}')
        assert u.status == 'refused' and "the engine's log names members" in u.reason, u.reason


def test_a_rerun_of_the_hours_own_unit_stands_on_its_unchanged_products():
    """The per-hour chain's rerun of its own wideband unit (allowance key frames:sublst:epoch) stands: skipped-valid, no
    engine call, its done record and its products' bytes and modification times untouched (11h 2026-12-12, 2026-12-16: the
    rebuilt products' new modification times refused the hour's own done sub-LST search of Blue and Green). A member's
    refine input is the night's own refine record, so another night's refine rewriting the LST-wide log keeps the stand.
    The unit runs again under --fresh, when the night's refine record changed, when a product is gone, fails its content
    test or a file it did not write is in its directories (S-G12 then refuses), when a gate fails now, and outside the
    per-hour key."""
    from astropy.io import fits
    from exopipe.phase3.lib.flow import sublst_nonmember_refine as RN
    from exopipe.phase3.lib.masters import tier_sublst as MT
    name = f'{LST}_wideband_{G}_{NIGHT}'
    with Root() as t:
        members_written(t)
        for sb in t.members:
            t.night_record(sb)
            t.write_record('flow', RN.unit_name(LST, sb, NIGHT), 'done')
        rec = record.record_path(t.root, 'frames', name)
        logs = os.path.join(t.root, f'{LST}_x2', 'logs')

        def state(u):
            outs = sorted(o['path'] for o in u.outputs)
            return open(rec).read(), {p: (os.stat(p).st_mtime_ns, open(p, 'rb').read()) for p in outs}

        def ran(u, why):
            assert u.status == 'done' and len(t.calls) == 1, (why, u.status, u.reason, t.calls)
            return u

        def stands(why):
            s = only(t.run()[0], name)
            assert s.status == 'skipped-valid' and not t.calls and "hour's own frames run" in s.reason, \
                (why, s.status, s.reason)

        with Patch((FT, 'engine', wideband_engine(t)), (CFG, 'allow_key', MT.PERHOUR_KEY)):
            u = ran(only(t.run()[0], name), 'first run')
            assert len(u.outputs) == 10
            rec_in = json.load(open(rec))['inputs']
            assert all(record.record_path(t.root, 'flow', RN.unit_name(LST, sb, NIGHT)) in rec_in for sb in t.members)
            assert not [p for p in rec_in if p.startswith(logs)], rec_in
            before = state(u)
            stands('a rerun')
            assert state(u) == before, 'the stand wrote'
            u = ran(only(t.run(fresh=True)[0], name), '--fresh')
            with open(os.path.join(logs, f'{LST}_{t.members[1]}.log'), 'a') as f:   # another night's refine (merge_log)
                f.write(f'SUBLST-REFINE {LST} {t.members[1]} aligned=13 refused=0 refused_rule=0 refused_night=0\n')
            stands("another night's refine rewrote the LST-wide log")
            t.write_record('flow', RN.unit_name(LST, t.members[1], NIGHT), 'done', 'the night refined again')
            u = ran(only(t.run()[0], name), "the night's own refine record changed")
            stands('after the rerun')
            os.remove(product(t, G, 'V', 'pb'))
            ran(only(t.run()[0], name), 'a product gone')
            st = product(t, G, 'I', 'stack')
            with fits.open(st, memmap=False) as hd:
                d, h = hd[0].data, hd[0].header.copy()
            h['PRODNAME'] = 'not_a_stack_name'
            fits.writeto(st, d, h, overwrite=True)
            ran(only(t.run()[0], name), 'a product failing its content test')
            part = os.path.join(os.path.dirname(st), 'leftover.part.fits')
            open(part, 'w').close()
            u = only(t.run()[0], name)
            assert u.status == 'refused' and 'S-G12' in u.reason and not t.calls, (u.status, u.reason)
            os.remove(part)         # the refusal replaced the done record: S-G12's remedy is --fresh
            ran(only(t.run(fresh=True)[0], name), 'after the leftover is gone, --fresh')
        with Patch((FT, 'engine', wideband_engine(t))):      # an ordinary run (no per-hour key) never stands
            ran(only(t.run()[0], name), 'outside the per-hour key')
            ran(only(t.run()[0], name), 'outside the per-hour key, again')
        with Patch((FT, 'engine', wideband_engine(t)), (CFG, 'allow_key', MT.PERHOUR_KEY)):
            ran(only(t.run()[0], name), 'back under the per-hour key: the last record is not the hour\'s own')
            stands('back under the per-hour key, after its own run')
            late = os.stat(os.path.join(logs, f'{LST}_{t.members[0]}.log')).st_mtime + 100
            os.utime(product(t, t.members[0], 'I', 'stack'), (late, late))     # a gate fails now: arm A (stack newer)
            u = only(t.run()[0], name)
            assert u.status == 'refused' and 'arm A' in u.reason and not t.calls, (u.status, u.reason)


def test_without_the_nights_refine_record_the_lst_wide_log_is_the_input():
    """A member without a refine record of the night (LST-wide evidence): the LST-wide log is the recorded input, so a
    rewrite of it runs the unit again."""
    from exopipe.phase3.lib.masters import tier_sublst as MT
    name = f'{LST}_wideband_{G}_{NIGHT}'
    with Root() as t:
        members_written(t)
        for sb in t.members:
            t.night_record(sb)
        log = os.path.join(t.root, f'{LST}_x2', 'logs', f'{LST}_{t.members[1]}.log')
        with Patch((FT, 'engine', wideband_engine(t)), (CFG, 'allow_key', MT.PERHOUR_KEY)):
            u = only(t.run()[0], name)
            assert u.status == 'done' and log in json.load(open(record.record_path(t.root, 'frames', name)))['inputs']
            assert only(t.run()[0], name).status == 'skipped-valid' and not t.calls
            with open(log, 'a') as f:
                f.write('# rewritten\n')
            u = only(t.run()[0], name)
            assert u.status == 'done' and len(t.calls) == 1, (u.status, u.reason)


def test_a_header_only_rewrite_keeps_the_data_bytes():
    """tier_sublst.set_primary_card: the card set or removed, every byte after the header unchanged (no pixel decode), a new
    file through os.replace (a reader of the old one keeps it), no temporary file left, a structural card refused."""
    import numpy as np
    from astropy.io import fits
    with Root() as t:
        p = os.path.join(t.root, 'card.fits')
        arr = np.arange(64 * 64, dtype=np.float32).reshape(64, 64)
        arr[3, 5] = np.nan
        fits.writeto(p, arr, fits.Header([('DATE-OBS', '2024-01-01T00:00:00'), ('PRODNAME', 'old')]))

        def data_bytes(path):
            with open(path, 'rb') as f:
                fits.Header.fromfile(f)
                return f.read()
        before, ino = data_bytes(p), os.stat(p).st_ino
        long_name = NM.window_residual_name(G, 'I', LST, 0, '2024-01-01T00:00:00.000') + '_' + 'x' * 70   # CONTINUE cards
        FT.set_primary_card(p, 'PRODNAME', long_name, NM.PRODNAME_COMMENT)
        h = fits.getheader(p, memmap=False)
        assert h['PRODNAME'] == long_name and h.comments['PRODNAME'] == NM.PRODNAME_COMMENT and h['DATE-OBS'] == '2024-01-01T00:00:00'
        assert data_bytes(p) == before and os.stat(p).st_ino != ino
        assert np.array_equal(fits.getdata(p, memmap=False), arr, equal_nan=True)
        FT.set_primary_card(p, 'PRODNAME', None)
        assert 'PRODNAME' not in fits.getheader(p, memmap=False) and data_bytes(p) == before
        for key in ('BITPIX', 'NAXIS1', 'BZERO'):
            try:
                FT.set_primary_card(p, key, 1)
                raise AssertionError(f'{key} changed')
            except ValueError:
                pass
        assert not [x for x in os.listdir(t.root) if '.part.' in x], os.listdir(t.root)       # no temporary file left


def test_the_per_hour_chain_names_the_ten_minute_stages_in_order():
    """runner.CHAINS['epoch']: the 10-minute tier of ONE night is the list line + stack + arm A, the x2-aligned residual,
    the wideband groups + the tree entry, then the search and the catalog - each stage named (the tier's defaults are the
    stack alone and the LST-wide refine), each a stage the step knows, in the tier's own order; its pages and serve come
    last, after the deep tier's, before the archive push."""
    from exopipe.phase3.core import runner
    from exopipe.phase3.steps import flow as FLOW
    steps = runner.chain_steps('epoch')
    ten = [(i, a) for i, a in enumerate(steps) if '--tier' in a and a[a.index('--tier') + 1] == 'sublst']
    assert [a[0] for _, a in ten] == ['frames', 'flow', 'frames', 'search', 'catalog', 'pages', 'serve'], \
        [a[:3] for _, a in ten]
    assert [i for i, _ in ten[:5]] == list(range(ten[0][0], ten[0][0] + 5)), 'the 10-minute night steps are consecutive'
    assert [a[0] for a in steps[ten[5][0] - 2:]] == ['pages', 'serve', 'pages', 'serve', 'archive'], steps[ten[5][0] - 2:]
    assert all('--tier' not in a for a in steps[ten[5][0] - 2:ten[5][0]]), 'the deep pages and serve come first'
    assert all(a[a.index('--epochs') + 1] == '{item}' for _, a in ten)
    assert '--incremental' in ten[4][1]

    def stages(a):
        return a[a.index('--stages') + 1].split(',') if '--stages' in a else None

    got = [stages(a) for _, a in ten]
    assert got == [['nonmember-list', 'stack', 'nonmember'], ['refine-nonmember'], ['wideband', 'tree-nonmember'], None,
                   None, None, None], got
    S = CFG.frames_sublst
    for st in (got[0], got[2]):
        args = argparse.Namespace(stages=','.join(st), from_stage=None, until_stage=None)
        assert FT.requested_stages(args, S.ORDER, S.STAGES['per-hour']) == st, st          # known, and in pipeline order
    assert got[1][0] in FLOW.STAGES['sublst'] and got[1][0] not in CFG.flow.DEFAULT_STAGES['sublst']
    # the defaults would not make the night's residuals or its tree entry: the stages must be named
    assert tuple(S.STAGES['per-hour']) == ('stack',)


def test_the_per_hour_chain_makes_the_night_cubes_before_the_ten_minute_tier():
    """Gregg 2026-11-13: the 10-minute stack reads the night's 10-second cubes (G-S02), so CHAINS['epoch'] runs snapshot
    frames, snapshot flow and `frames --tier snapshot --stages cube,movies` before the 10-minute steps, the rest of the
    snapshot steps after them, and pages / serve (deep, then 10-minute) / archive last."""
    from exopipe.phase3.core import runner
    steps = [a[:a.index('--epochs')] if '--epochs' in a else a for a in runner.chain_steps('epoch')]

    def tier(a):
        return a[a.index('--tier') + 1] if '--tier' in a else None

    ten = [i for i, a in enumerate(steps) if tier(a) == 'sublst' and a[0] not in ('pages', 'serve')]
    snap = [(i, a) for i, a in enumerate(steps) if tier(a) == 'snapshot']
    before = [a for i, a in snap if i < ten[0]]
    after = [a for i, a in snap if i > ten[-1]]
    assert before == [['frames', '--tier', 'snapshot'], ['flow', '--tier', 'snapshot'],
                      ['frames', '--tier', 'snapshot', '--stages', 'cube,movies']], before
    assert [a[0] for a in after] == ['search', 'curves', 'photometry', 'catalog', 'forced'], after
    assert all(i < ten[0] for i, a in enumerate(steps) if tier(a) == 'deep')
    assert [a[0] for a in steps[snap[-1][0] + 1:]] == ['pages', 'serve', 'pages', 'serve', 'archive'], steps[snap[-1][0] + 1:]
    T = CFG.frames_snapshot
    args = argparse.Namespace(stages='cube,movies', from_stage=None, until_stage=None)
    assert FT.requested_stages(args, T.ORDER, T.DEFAULT_STAGES) == ['cube', 'movies']    # known, in pipeline order
    assert 'cube' not in T.DEFAULT_STAGES             # the default frames step makes no cube: the stage must be named
    # every catalog step of the per-hour chain is incremental: steps/catalog.py takes --epochs only with --incremental (a
    # usage error, exit 1, otherwise); a tier with no incremental path then refuses (exit 2) with its reason recorded
    cats = [a for a in runner.chain_steps('epoch') if a[0] == 'catalog']
    assert [tier(a) for a in cats] == ['deep', 'sublst', 'snapshot'] and all('--incremental' in a for a in cats), cats


def main(argv):
    if _IMPORT_ERROR is not None:
        print(f'imports missing: {type(_IMPORT_ERROR).__name__}: {_IMPORT_ERROR}')
        return 2
    tests = [(n, f) for n, f in sorted(globals().items(), key=lambda kv: inspect.getsourcelines(kv[1])[1]
                                       if callable(kv[1]) and kv[0].startswith('test_') else 0)
             if callable(f) and n.startswith('test_') and (not argv or n in argv)]
    failed = 0
    for n, f in tests:
        try:
            f()
            print(f'PASS {n}')
        except Exception as e:  # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print(f'FAIL {n}: {type(e).__name__}: {str(e)[:600]}')
    print(f'{len(tests) - failed} of {len(tests)} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
