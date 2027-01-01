"""The calibrations of `exopipe3 drive`: which runs to make and when, and from when on a night's records count for its hours. Off
while front.CAL_ROOT or front.CAL_CODE is ''.

The rules are the calibration's own (ovro_fastcal, at calibration_step.FASTCAL_COMMIT): `schedule` says when to run, `settings`
which loads of the array's settings need a new run, `table_choice` which bandpass table each part of a night gets. Here is the order:

- A night N lasts from 20:00 UTC of the day before to 20:00 UTC, as in the calibration records. The driver follows tonight and every
  earlier night since the first one that it has followed, until it is closed.
- Runs of N: those of the schedule within N, and up to two more after every load by hand (as after an F-engine restart): one as soon as
  it can tell whether anything moved, so that a table from before the load may stay (Gregg 2026-12-29), and one fit for a new table.
- Bad antennas: each run takes those of the antenna-health record of N and of its own check (phase1/antenna_check.py). The runs wait
  for the record, asked for every ASK_S, until 16:00 UTC; then they take the last one before it, up to 14 days old (Gregg 2026-12-29).
- One Slurm job per run (exopipe/phase1/calibration_step.py), one at a time. A run that failed is made once more. No run is made of a
  minute in which the array did not observe with normal settings, or with those of a low-frequency session (settings.can_calibrate).
- When the runs by night have ended (all runs, if these do not give every part of the night its table), table_choice writes the
  records of N into front.CAL_RECORDS, one for each part (a load of other settings ends a part); until then the hours of N wait. It is
  asked again after every load, and after the runs that follow a load by hand; the hours that end after such a load wait for them.
- An hour whose record names no table, or no measurement of turned antennas, waits while the runs up to LATE_S after the end of N can
  still help (the calibration uses a run by day up to 18 h from the middle of the night), and the choice is made again after each.
  Without such an hour it is not: the hours of a part of the night share one table.

State: <driver root>/calibrations.json; per run <driver root>/calibrations/<t0>.json (its job's record), .log and .run.json."""
import datetime
import glob
import hashlib
import json
import logging
import os
import shlex
import sys
import time

ASK_S = 600                      # s between two questions for the antenna-health record, and before a run that had to wait is tried again
DUE_S = 180                      # a run's raw files are complete this long after its start
GRACE_S = 300                    # a job that is not in the queue this long after its submission, and left no record, has died
RETRY = 1
HEALTH_WAIT_S = 8 * 3600         # after the middle of the night (08:00 UTC): from then on an earlier antenna-health record will do
RAW_KEPT_S = 24 * 3600           # after the start of its UTC hour: raw data are deleted by whole hours, 20 minutes later (seen 2026-12-29)
LATE_S = 6 * 3600
KEEP_S = 10 * 86400              # a night's state is dropped this long after its end
OTHERS_S = 30 * 3600             # beamformer tables that others published within this time: another publisher is at work
MIN_BANDS = 15                   # ... and the fewest sub-bands worth publishing (the calibration's own number)
ENDED = ('done', 'failed')
WANTED = set()                   # nights in which an hour of this pass found no table or no measurement of its antennas (more_to_come)
logger = logging.getLogger('calibrations')

# Run with the calibration's own code: the runs that its schedule names for a night's two dates; the loads by hand of the night, each
# with the runs due after it and before the next one; and how many loads of any kind the night has had
ASK = """
import json, os, sys
from datetime import datetime, timedelta
from ovro_fastcal import schedule, settings
night, size = datetime.strptime(sys.argv[1], '%Y-%m-%d'), os.path.getsize(settings.LOG)
iso = lambda t: t.strftime('%Y-%m-%dT%H:%M:%SZ')
runs = [[iso(s.time), kind] for k in (-1, 0) for kind, slots in
        schedule.windows((night + timedelta(days=k)).strftime('%Y-%m-%d')).items() for s in slots]
loads = [(datetime.utcfromtimestamp(x.time), settings.by_hand(x)) for x in settings.loads()]
loads = [(t, hand) for t, hand in loads if timedelta(0) <= t - night + timedelta(hours=4) < timedelta(days=1)]
hand, after = [t for t, x in loads if x], {}
for t, end in zip(hand, hand[1:] + [datetime.max]):
    after[iso(t)] = sorted({iso(s.time) for s in (schedule.check_after(t), schedule.first_after(t)) if s and s.time < end})
print(json.dumps({'runs': runs, 'by_hand': after, 'loads': len(loads), 'log': settings.LOG, 'size': size}))
"""

# Whether the sets of a run, which begin within WINDOW_S of its start, can be calibrated, why not, and the state of the settings at its
# start; null: a settings file of these minutes is not known
CAN = """
import json, sys
from ovro_fastcal import arrival, settings
t, history = float(sys.argv[1]), settings.loads()
end = t + arrival.WINDOW_S
can, why = settings.can_calibrate(t, end, history)
states = [settings.state(x)[0] for x in [settings.in_force(t, history)[0]] + [x for x in history if t < x.time < end]]
print(json.dumps([can, why, None if None in states else states[0]]))
"""
LOWFREQ = 'lowfreq'              # the state of a low-frequency session: 78 and 82 MHz are not recorded, no set of theirs is waited for
LOWFREQ_ARRIVAL_S = 60


def _drv():
    from exopipe.phase3.core import driver
    return driver


def _front():
    return _drv()._cfg().front


def _iso(t):
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t))


def _ts(text):
    return _drv()._ts(text)


def enabled():
    return bool(_front().CAL_ROOT and _front().CAL_CODE)


def state_path():
    return os.path.join(_drv().root(), 'calibrations.json')


def run_path(t0, end='.json'):
    return os.path.join(_drv().root(), 'calibrations', t0 + end)


def state():
    return _drv()._rjson(state_path(), {}) or {}


def night_of(t):
    """The night (YYYY-MM-DD) of an instant (s since 1970)."""
    return time.strftime('%Y-%m-%d', time.gmtime(t + 4 * 3600))


def bounds(night):
    """The begin and the end of a night (s since 1970)."""
    end = _ts(f'{night}T20:00:00Z')
    return end - 86400, end


def jobs():
    """The jobs of the calibrations that had not ended at the last pass (front.gpu_node counts them)."""
    return [r for r in state().get('runs', {}).values() if r['status'] == 'submitted'] if enabled() else []


def program(*argv):
    """What a program of the calibration says (calibration_step.program)."""
    from exopipe.phase1 import calibration_step
    fr = _front()
    return calibration_step.program(argv, fr.CAL_CODE, fr.CAL_ROOT, fr.PYTHON or sys.executable)


def waited():
    """{node: when it sent a run away because it was busy}, newest of all runs (front.gpu_node leaves the node alone for a while)."""
    out = {}
    for r in state().get('runs', {}).values() if enabled() else ():
        for node, t in r.get('waited', {}).items():
            out[node] = max(t, out.get(node, ''))
    return out


# ---- one pass ------------------------------------------------------------------------------------------------------------
def advance(ps):
    """One pass (module docstring). An error is printed, and the next pass goes on from the state."""
    if not enabled():
        return
    st, now = state(), time.time()
    st.setdefault('nights', {})
    st.setdefault('runs', {})
    os.makedirs(_drv().root(), exist_ok=True)

    def forget(ps, st, now):
        for night in [n for n in st['nights'] if now > bounds(n)[1] + KEEP_S]:
            del st['nights'][night]
        st['runs'] = {t: r for t, r in st['runs'].items() if now <= _ts(t) + KEEP_S}
    for step in (plan, collect, choose, submit, publish, forget):
        try:
            step(ps, st, now)
        except Exception as e:                      # noqa: BLE001 - the other steps, and the hours, go on
            ps.out(f'ALARM calibrations, {step.__name__}: {type(e).__name__}: {e}')
        if not ps.dry:
            _drv()._wjson(state_path(), st)         # after each step: front.gpu_node reads there which nodes were busy


def each_night(ps, nights, do):
    """do(night) for each; an error is printed and does not stop the later ones."""
    for night in sorted(nights):
        try:
            do(night)
        except Exception as e:                      # noqa: BLE001
            ps.out(f'ALARM calibrations of {night}: {type(e).__name__}: {e}')


def plan(ps, st, now):
    """The runs of tonight, of the nights still open, and of those that passed since the last one followed (the driver was down); asked
    again when the settings log has grown."""
    size, tonight = os.path.getsize(st['log']) if st.get('log') else None, night_of(now)
    nights, last = {tonight} | {n for n, e in st['nights'].items() if not e['final']}, max(st['nights'], default=tonight)
    nights |= {n for n in (night_of(now - 86400 * k) for k in range(1, int(KEEP_S // 86400))) if n > last}

    def one(night):
        start, end = bounds(night)
        if size is not None and st['nights'].get(night, {}).get('asked') == size:
            return
        got = json.loads(program('-c', ASK, night).splitlines()[-1])
        e = st['nights'].setdefault(night, {'by_hand': {}, 'antennas_before': None, 'chosen': None, 'settled': [], 'chosen_loads': 0,
                                              'wanted': False, 'day_too': False, 'final': False})
        for t0, kind in got['runs']:
            if start <= _ts(t0) < end:
                st['runs'].setdefault(t0, _new(kind))
        for load, after in got['by_hand'].items():
            if load not in e['by_hand']:
                ps.act(f'CALIBRATION {night}: settings loaded by hand at {load}; runs after it: '
                       f'{", ".join(after) or "none, the next load comes first"}')
            for t0 in after:
                st['runs'].setdefault(t0, _new('after a load'))
        e.update(asked=got['size'], loads=got['loads'], by_hand=got['by_hand'])
        st['log'] = got['log']
        due = {t0 for x in st['nights'].values() for after in x['by_hand'].values() for t0 in after}
        for t0 in [t for t, r in st['runs'].items() if r['kind'] == 'after a load' and r['status'] == 'planned' and t not in due]:
            del st['runs'][t0]                      # another load came before it
    each_night(ps, nights, one)


def _new(kind):
    return {'kind': kind, 'status': 'planned', 'failures': 0}


def collect(ps, st, now):
    """What became of the submitted jobs."""
    for t0, r in sorted(st['runs'].items()):
        if r['status'] != 'submitted' or r['jobid'] in ps.live:
            continue
        rec = _drv()._rjson(run_path(t0)) or {}
        if str(rec.get('slurm_job')) != str(r['jobid']):
            if now - _ts(r['submitted']) < GRACE_S:
                continue
            rec = {'status': 'failed', 'reason': f'Slurm job {r["jobid"]} ended without a record'}
        r['failures'] += rec['status'] == 'failed'
        again = rec['status'] == 'waiting' or rec['status'] == 'failed' and r['failures'] <= RETRY
        r.update(status='planned' if again else rec['status'], reason=rec.get('reason'), result=rec.get('result'))
        if again:
            r['not_before'] = _iso(now + ASK_S)
        if rec['status'] == 'waiting':
            r.setdefault('waited', {})[r['node']] = _iso(now)
        ps.out(f'{"ALARM " if r["status"] == "failed" else ""}calibration run {t0}: {rec["status"]} '
               f'{rec.get("reason") or rec.get("result")}{"; once more" if again else ""}')


def records(night):
    """The calibration records of a night's parts, as the hours read them."""
    from exopipe.phase1 import night_plan
    first = night_plan.record_of_night(_front().CAL_RECORDS, datetime.datetime.utcfromtimestamp(bounds(night)[0]))
    return [p['record'] for p in night_plan.night_parts(first)]


def xy_curve():
    """The option of table_choice with which its records name X-Y phase and leakage tables, too; [] while they are not used. Refuses
    without the two files that they are made from, or with another curve than those of engine_settings.XY_CURVES: table_choice would
    write records without the tables, and every night's Stokes V would be made with the fixed table."""
    from exopipe.phase1 import calibration_step, engine_settings as es
    if not es.XY_CURVE_TABLES:
        return []
    path = os.path.join(_front().CAL_ROOT, es.XY_CURVE_FILE)
    with open(path, 'rb') as f:
        got = hashlib.sha256(f.read()).hexdigest()
    if got not in [s for sums in es.XY_CURVES.values() for s in sums]:
        raise ValueError(f'{path} (sha256 {got}) is none of engine_settings.XY_CURVES')
    with open(calibration_step.program_env(_front().CAL_CODE, _front().CAL_ROOT)['OVRO_FASTCAL_XY_PATTERN'], 'rb') as f:
        f.read(1)
    return ['--xy-curve', path]


def choose(ps, st, now):
    """The choice of the nights' tables, where it is due: after the runs by night, which come first in it; if that gives every part of
    the night the table of a run by night, no run by day can change it. Else after all runs of the schedule."""
    from exopipe.phase1 import engine_settings as es
    from exopipe.phase1.night_plan import xy_fault

    def one(night):
        e, (start, end) = st['nights'][night], bounds(night)
        after = {t for due in e['by_hand'].values() for t in due}
        runs = {t for t in st['runs'] if start <= _ts(t) < end + LATE_S or t in after}
        ended = {t for t in runs if st['runs'][t]['status'] in ENDED}
        own = {t for t in runs if _ts(t) < end and st['runs'][t]['kind'] != 'after a load'}
        dark = {t for t in own if st['runs'][t]['kind'] == 'night'}
        settled = sorted(load for load, due in e['by_hand'].items() if ended.issuperset(due))
        due = (e['chosen'] is None or [settled, e['loads']] != [e['settled'], e['chosen_loads']]
               or e['wanted'] and ended - set(e['chosen']))
        if due and (own if e['day_too'] else dark or own) <= ended:
            ps.act(f'CALIBRATION {night}: the tables are chosen; runs ended: {", ".join(sorted(ended)) or "none"}')
            if ps.dry:
                return
            os.makedirs(_front().CAL_RECORDS, exist_ok=True)
            said = program('-m', 'ovro_fastcal.table_choice', night, '--results', os.path.join(_front().CAL_ROOT, 'results'),
                           '--write', _front().CAL_RECORDS, *xy_curve())
            for line in said.splitlines():
                ps.out('  ' + line)
            lost = sorted({why for why in map(xy_fault, records(night)) if why}) if es.XY_CURVE_TABLES else []
            if lost:                                 # the choice does not count: it is made again, and the hours wait
                raise RuntimeError(f'records without X-Y phase and leakage tables: {"; ".join(lost)}')
            if not own <= ended and any(r['kind'] != 'night' for r in records(night)):
                e['day_too'] = True
                ps.out('  not final: the runs by day of this night may still give a better table')
                return
            e.update(chosen=sorted(ended), settled=settled, chosen_loads=e['loads'], wanted=False)
        e['final'] = now >= end + LATE_S and e['chosen'] is not None and runs == ended
    each_night(ps, [n for n, e in st['nights'].items() if not e['final']], one)


def antennas_before(ps, st, night, now):
    """The time before which the runs of a night look for their antenna-health record, or None: not known yet. The night's own record is
    waited for until HEALTH_WAIT_S after its middle; then the last one before it will do, if it is recent enough for a run."""
    from exopipe.phase1.antenna_check import MAX_RECORD_AGE_D
    from exopipe.phase2.pipeline_utils import MncLookupFailed, lookup_bad_antennas
    e = st['nights'].get(night)
    if e is None or e['antennas_before'] or now < _ts(e.get('ask_after') or '1970-01-01T00:00:00Z'):
        return e and e['antennas_before']
    e['ask_after'] = _iso(now + ASK_S)
    middle = bounds(night)[1] - 12 * 3600           # 08:00 UTC; the record is made between 04:45 and 12:50 UTC, at first from data of 02 to 04 UTC
    before = min(now, middle)
    try:
        made = (lookup_bad_antennas(before / 86400 + 40587, f'the calibrations of {night}', logger)['matched_health_mjd'] - 40587) * 86400
        why, own = f'the newest antenna-health record is of {_iso(made)}', night_of(made) == night
        if 0 < before - made <= MAX_RECORD_AGE_D * 86400 and (own or now > middle + HEALTH_WAIT_S):
            e['antennas_before'] = _iso(before)
            if not own:
                ps.out(f'ALARM calibration runs of {night}: {why}; they use it, with their own check of the antennas')
            return e['antennas_before']
    except MncLookupFailed as ex:
        why = str(ex)
    why = f'{"ALARM " if now > middle else ""}calibration runs of {night} wait: {why}'
    if why != e.get('why'):
        e['why'] = why
        ps.out(why)
    return None


def submit(ps, st, now):
    """One job for the earliest run that is due, unless one is under way."""
    from exopipe.phase3.core import front
    drv, fr = _drv(), _front()
    if any(r['status'] == 'submitted' for r in st['runs'].values()):
        return
    for t0, r in sorted(st['runs'].items()):
        if r['status'] != 'planned' or now < _ts(t0) + DUE_S or now < _ts(r.get('not_before') or t0):
            continue
        if now > _ts(t0) // 3600 * 3600 + RAW_KEPT_S:
            r.update(status='failed', reason='its raw data are gone')
            ps.out(f'ALARM calibration run {t0}: not made while its raw data existed')
            continue
        if 'settings' not in r:                     # once: its minutes are over, no later load changes what was in force
            can, why, r['settings'] = json.loads(program('-c', CAN, str(_ts(t0))).splitlines()[-1])
            if not can:
                r.update(status='failed', reason=f'not made: {why}')
                ps.out(f'{"" if r["settings"] else "ALARM "}calibration run {t0} {r["reason"]}')
                continue
        before = antennas_before(ps, st, night_of(_ts(t0)), now)
        if before is None:
            continue
        node, busy = front.gpu_node(ps, fr.CAL_POOL)
        if not node:
            ps.out(f'{"" if front.gpu_pool(fr.CAL_POOL) else "ALARM "}calibration run {t0} waits for a GPU node: {busy}')
            return
        r_ = drv._runner()
        res, part = fr.RESOURCES['calibration'], ps.partition_of('night')
        argv = [fr.PYTHON or sys.executable, *fr.CAL_PROGRAM, '--t0', t0,
                '--antennas_before', before, '--code', fr.CAL_CODE, '--root', fr.CAL_ROOT, '--record', run_path(t0),
                '--work_root', fr.ENGINE_WORK_ROOT, '--gpu_wait_s', str(fr.GPU_WAIT_S)]
        argv += ['--arrival_s', str(LOWFREQ_ARRIVAL_S)] if r['settings'] == LOWFREQ else []
        cmd = drv.shell_command(r_._pkg_root(), os.environ.get('EXOPIPE3_SITE', ''), argv, cpus=res['cpus'])
        kw = dict(name=f'{drv._cfg().driver.JOB_PREFIX}calibration', partition=part, time_limit=res['time'], mem=res['mem'],
                  cpus=res['cpus'], output=run_path(t0, '.job.log'), chdir=r_._pkg_root(), nodelist=node, dependency='singleton')
        ps.act(f'SUBMIT calibration run {t0} ({r["kind"]}; partition {part}; node {node})')
        ps.gpu_jobs[node] = ps.gpu_jobs.get(node, 0) + 1
        if ps.dry:
            ps.out('    ' + ' '.join(map(shlex.quote, drv.slurm.sbatch_argv(cmd, **kw))))
            return
        os.makedirs(os.path.dirname(run_path(t0)), exist_ok=True)
        r.update(jobid=drv.slurm.submit(cmd, **kw), node=node, submitted=_iso(now), status='submitted')
        drv._wjson(state_path(), st)                # at once: a job that nobody remembers would be submitted again
        return


def publish(ps, st, now):
    """The beamformer's tables (front.CAL_BEAMFORMER; '' = not published) from the run by night that the newest records of tonight name,
    those of low-frequency sessions aside, once per run. Never beside another publisher, such as the daily calibration."""
    folder, night = _front().CAL_BEAMFORMER, night_of(now)
    if not folder or ps.dry or (st['nights'].get(night) or {'chosen': None})['chosen'] is None or now < st.get('beamformer_again', 0):
        return
    recs = [r for r in records(night) if r['kind'] == 'night' and r.get('settings_state') != LOWFREQ]
    runs = [r for t, r in st['runs'].items() if recs and r.get('result') and abs(_ts(t) - _ts(recs[-1]['run_utc'])) < 120]
    if not runs or runs[0]['result'] == st.get('beamformer'):
        return
    mine = {os.path.basename(st.get(k) or '') for k in ('beamformer', 'beamformer_begun')}         # the files' names begin with these
    there = {n.rsplit('_', 1)[0] for n in os.listdir(folder) if n.endswith('.bcal')} if os.path.isdir(folder) else set()
    if there - mine and now - os.path.getmtime(folder) < OTHERS_S:
        raise RuntimeError(f'beamformer tables not published: {folder} holds others ({", ".join(sorted(there))}) of the last '
                           f'{OTHERS_S / 3600:.0f} h; is the daily calibration still running?')
    st.update(beamformer_begun=runs[0]['result'], beamformer_again=now + ASK_S)
    _drv()._wjson(state_path(), st)                 # first: should this pass die, its files are still known as ours
    table, = glob.glob(os.path.join(runs[0]['result'], 'tables', '*.B.flagged'))
    program('-m', 'ovro_fastcal.beamformer', table, folder, '--min-bands', str(MIN_BANDS))
    st['beamformer'] = runs[0]['result']
    ps.out(f'beamformer tables of {table} published to {folder}')


# ---- what the hours ask --------------------------------------------------------------------------------------------------
def waits(night, end):
    """Must an hour of the night that ends at `end` (s since 1970) wait, because the records are not made yet that hold for it? No for
    an earlier night that was not followed: there a record counts as it stands."""
    if not enabled():
        return False
    st = state()
    e = st.get('nights', {}).get(night)
    if e is None:
        return night >= night_of(time.time())                          # tonight, and plan() could not ask about it
    if e['final']:
        return False
    try:
        asked = e['asked'] == os.path.getsize(st['log'])
    except OSError:
        asked = False
    return (not asked or e['chosen'] is None or e['chosen_loads'] != e['loads']
            or any(end > _ts(load) for load in e['by_hand'] if load not in e['settled']))


def more_to_come(night):
    """May a later run still give the night what an hour did not find in its records? Then the choice is made again after it."""
    e = state().get('nights', {}).get(night) if enabled() else None
    if not e or e['final']:
        return False
    WANTED.add(night)
    return True


def remember(ps):
    """The end of a pass: what its hours asked for, for the next pass."""
    st = state() if WANTED and not ps.dry else {}
    for night in WANTED & set(st.get('nights', {})):
        st['nights'][night]['wanted'] = True
    if st:
        _drv()._wjson(state_path(), st)
    WANTED.clear()


def status_lines():
    st = state() if enabled() else {}
    out = []
    for night, e in sorted(st.get('nights', {}).items())[-3:]:
        start, end = bounds(night)
        runs = [f'{t[11:16]} {r["status"]}' for t, r in sorted(st['runs'].items()) if start <= _ts(t) < end]
        out.append(f'calibration of {night}: {"tables chosen" if e["chosen"] is not None else "open"}; antenna-health record '
                   f'{"there" if e["antennas_before"] else "awaited"}; runs {", ".join(runs) or "none"}')
    return out
