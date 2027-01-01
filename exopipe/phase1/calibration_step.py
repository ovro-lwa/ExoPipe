#!/usr/bin/env python3
"""One calibration run: the bandpass solutions of one minute of raw data, made by the calibration's own program (ovro_fastcal).
Started by the driver (exopipe/phase3/core/calibrations.py), which also has the choice of a night's table made.

    calibration_step.py --t0 2026-12-29T02:15:00Z --antennas_before 2026-12-29T08:00:00Z --code <checkout> --root <front.CAL_ROOT>
                        --record <file> --work_root <node-local folder> [--gpu_wait_s <s>]

- The checkout must be clean and at FASTCAL_COMMIT. No option of the program is changed but these: no images for quality checks, no
  measurement of the ionosphere (the hourly peeling solutions give it), and no failure when the run's bandpass fails its check: the
  choice of the night's table (table_choice) reads the verdict, and may still use the run's template table.
- Bad antennas: those of the last usable antenna-health record before the given time and those that our own check finds in the
  minute's raw files (antenna_check.py, as for an hour of images), and the program's standing list.
- The program takes the raw files of its minute itself as they arrive, and adds the run to its store of earlier runs
  (<root>/template_store), from which it makes the templates that later runs are checked against and filled from.
- Never on a node with a data recorder: on 2026-12-29 a run on such a node cost its fast recorders up to 1.7 GB within a minute.
- One GPU under its lock, as for the engine (engine_step.one_gpu), and the node's one turn to load raw data for the whole run (it
  takes minutes). Its scratch, about 100 GB, lies on the node's own disk and is gone afterwards whatever happens.
- The finished run is copied to <root>/results/<date>/<LST>h/<status>/<stamp>, where table_choice looks for it; it stands there whole
  or not at all.

--record: {"status": "done" | "failed" | "waiting" (the node was busy: nothing was tried), "reason", "result", ...}.
Exit status: 0 done, 75 (os.EX_TEMPFAIL) waiting, 1 failed."""
import argparse
import datetime
import glob
import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from exopipe._safe_copy import checked_copy                                                        # noqa: E402
from exopipe.common import exclusions                                                              # noqa: E402
from exopipe.phase1 import antenna_check, engine_step                                              # noqa: E402
from exopipe.phase1.engine_step import AttemptFailed, NodeBusy                                     # noqa: E402

# The calibration that Gregg signed off on 2026-12-29 and whose repair he approved on 2026-12-30: the gain amplitudes come from the
# template, the phases from the night, because the calibrators scintillate and a night's amplitudes with them (12-30: far antennas 15 %
# low at 34 MHz). Commit of ovro-lwa/ovro-lwa-calibration-pipeline, branch gh/next (its folder fast-calibration has git tree a8c2a6b2),
# made after the reviews of the calibration's document and program by another model (2026-12-30). A night whose runs are all 1.0 degrees
# or more from the template in the phases beyond 700 m (disturbed ionosphere, or not measured) gets the template table with the delays of
# its quietest run. It has the flux densities of Cas A as measured with the array (Gregg 2026-12-29), flags channels that neither the
# night nor its template measured, and reads a store of earlier runs of format 5 only (CAL_ROOT). The template's phases of the outer
# antennas were wrong in polarization Y near 39, 80 and 85 MHz before 2026-12-31 (image of 12-30 at 78 MHz 0.08 pixel off; now 0.02).
# Low-frequency sessions (Gregg 2027-01-01: "Can we just create a sub-directory for calibrations done with those settings?"): their runs
# lie in <results>/lowfreq/<date>/, with the template multiplied by the measured response of the open filter; a run takes sets of its own
# two minutes only.
FASTCAL_COMMIT = 'f8bf3243b5997fbd897a3ca52a12b4efe107a232'
SOURCE = os.path.join('fast-calibration', 'src')         # the program's package within its repository
GPU_PYTHON = '/opt/devel/pipeline/gsi-v5/venv/bin/python'
AOFLAG_GPU = '/opt/devel/pipeline/fastcal-v1.1/ttcalx/python/ttcalx_imager/src'       # AOFlagger on the GPU, as the daily calibration's;
AOFLAG_PIN = 'cb50580775b5'                              # the program checks it against this and else flags on the CPU
RAW = '/lustre/pipeline/slow'
ARRIVAL_S = 600                  # raw files that are not there after this long are done without
TIMEOUT_S = 3600                 # a run takes a few minutes
# The program's own rule for the antennas to leave out: those found bad and its standing list, or its fallback list when none was found
ANTENNAS = """
import json, sys
from ovro_fastcal import flagging, production
cfg = production.module('pipeline_config')
print(json.dumps(flagging.combine_bad_antennas(json.loads(sys.argv[1]), cfg.ADDITIONAL_BAD_ANTENNAS, cfg.FALLBACK_BAD_ANTENNAS)))
"""
logger = logging.getLogger('calibration_step')


def program_env(code, root):
    """The environment of the calibration's programs."""
    return dict(os.environ, PYTHONPATH=os.path.join(code, SOURCE), PYTHONDONTWRITEBYTECODE='1', NUMPY_MADVISE_HUGEPAGE='0',
                CUDA_DEVICE_ORDER='PCI_BUS_ID',                                      # as one_gpu numbers them
                GIT_CONFIG_COUNT='1', GIT_CONFIG_KEY_0='safe.directory', GIT_CONFIG_VALUE_0=code,       # it asks git for its commit
                OVRO_FASTCAL_TEMPLATE_STORE=os.path.join(root, 'template_store'),
                OVRO_FASTCAL_XY_PATTERN=os.path.join(root, 'xy_antenna_pattern.npz'),
                OVRO_FASTCAL_FILTER_RESPONSE=os.path.join(root, 'filter_response.npz'))


def program(argv, code, root, python=sys.executable):
    """What a program of the calibration says; raises when it failed (table_choice ends with status 1 when there is no table). It runs in
    a folder of its own, because CASA writes a log where it is started."""
    engine_step.check_checkout(code, FASTCAL_COMMIT, 'the calibration', untracked=True)
    with tempfile.TemporaryDirectory(prefix='fastcal_') as here:
        r = subprocess.run([python] + list(argv), env=program_env(code, root), cwd=here, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True, timeout=600)
    if r.returncode not in (0, 1) or 'Traceback' in r.stderr:
        raise RuntimeError(f'{" ".join(argv[:2])[:60]} ended with status {r.returncode}: {r.stderr.strip()[-300:]}')
    return r.stdout


def find_antennas(a, scratch):
    """The bad antennas of the run's minute, with where each comes from (antenna_check.bad_antennas)."""
    t0, before = (datetime.datetime.strptime(t, '%Y-%m-%dT%H:%M:%SZ') for t in (a.t0, a.antennas_before))
    files = {sb: sorted(p for p in glob.glob(os.path.join(RAW, sb, f'{t0:%Y-%m-%d}', f'{t0:%H}', f'{t0:%Y%m%d_%H%M}*_{sb}.ms*'))
                        if p.endswith(('.ms', '.ms.tar'))) for sb in antenna_check.SUBBANDS}
    mjd = (before - datetime.datetime(1858, 11, 17)).total_seconds() / 86400
    try:
        return antenna_check.bad_antennas(mjd, f'the calibration run {a.t0}', files, logger, scratch)
    except exclusions.RawUnreadable as e:
        raise NodeBusy(str(e)) from e


def command(a, work, cores, gpu, bad):
    t0 = datetime.datetime.strptime(a.t0, '%Y-%m-%dT%H:%M:%SZ')
    return [sys.executable, '-m', 'ovro_fastcal', os.path.join(work, 'raw') + '/', '--output-dir', os.path.join(work, 'out'),
            '--scratch-dir', os.path.join(work, 'scratch'), '--cpus', cores, '--gpu-python', GPU_PYTHON, '--gpu-device', str(gpu),
            '--gpus', str(gpu), '--aoflag-gpu-path', AOFLAG_GPU, '--aoflag-gpu-pin', AOFLAG_PIN,
            '--gpu-cache-dir', os.path.join(work, 'gpucache'), '--run-record', os.path.splitext(a.record)[0] + '.run.json',
            '--bad-antennas', ','.join(map(str, bad)), '--skip_imaging', '--no-iono', '--no-verdict-gate', '--watch',
            '--date', f'{t0:%Y-%m-%d}', '--t0', f'{t0:%H:%M:%S}', '--slow-dir', RAW, '--arrival-timeout', str(a.arrival_s)]


def verdict_of(run):
    """The program's record of its check of the run's bandpass. Raises when the check did not work: such a run counts for nothing."""
    paths = glob.glob(os.path.join(run, 'QA', 'calibration_verdict_*.json'))
    if len(paths) != 1:
        raise AttemptFailed(f'the finished run has {len(paths)} records of the check of its bandpass')
    with open(paths[0]) as f:
        verdict = json.load(f)
    if verdict.get('error'):
        raise AttemptFailed(f'the check of the bandpass did not work: {verdict["error"]}')
    return {k: verdict.get(k) for k in ('nightly', 'template')}


def publish(run, out, results):
    """Copies the run's folder to its place in results, under a name that no reader looks at until it is complete."""
    to = os.path.join(results, os.path.relpath(run, out))
    part = os.path.join(os.path.dirname(to), f'.{os.path.basename(to)}.part')
    os.makedirs(os.path.dirname(to), exist_ok=True)
    try:
        checked_copy(run, part)
        os.rename(part, to)
    finally:
        shutil.rmtree(part, ignore_errors=True)
    return to


def calibrate(a):
    """One run; returns what its record says of it."""
    from exopipe.phase3.core import driver, front
    from exopipe.phase3.core.env import parse_cores
    if front.has_recorder():
        raise AttemptFailed('a data recorder runs on this node: no calibration run here')
    cores, why = driver.stage_cores()
    if cores is None:
        raise AttemptFailed(why)
    os.sched_setaffinity(0, parse_cores(cores))
    os.makedirs(engine_step.SHM_ROOT, exist_ok=True)                             # the turn's lock file is there
    with engine_step.own_folder(a.work_root, exclusions.new_attempt_id()) as work, engine_step.loading_turn(), \
            engine_step.one_gpu(a.gpu_wait_s) as gpu:
        out = os.path.join(work, 'out')
        for name in ('raw', 'out', 'scratch', 'gpucache'):
            os.makedirs(os.path.join(work, name))
        found = find_antennas(a, work)
        bad = json.loads(program(['-c', ANTENNAS, json.dumps(found['bad_correlator_numbers'])], a.code, a.root).splitlines()[-1])
        cmd, log = command(a, work, cores, gpu, bad), os.path.splitext(a.record)[0] + '.log'
        logger.info(f'{a.t0}: started on GPU {gpu}: {" ".join(cmd)}')
        status = engine_step.run_engine(cmd, program_env(a.code, a.root), log, TIMEOUT_S, lambda: None, cwd=work)
        runs = [r for top in ('', 'lowfreq') for r in glob.glob(os.path.join(out, top, '????-??-??', '*h', '*', '*'))]
        if status or len(runs) != 1:
            raise AttemptFailed(f'the calibration ended with status {status} and {len(runs)} finished runs (log {log})')
        verdict = verdict_of(runs[0])
        return {'result': publish(runs[0], out, os.path.join(a.root, 'results')), 'verdict': verdict, 'gpu': gpu, 'bad_antennas': bad,
                'antennas': found}


def main(argv=None):
    from exopipe.phase3.core.record import atomic_write_json
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--t0', required=True)
    ap.add_argument('--antennas_before', required=True, help='the antenna-health record is the last usable one before this time')
    ap.add_argument('--code', required=True)
    ap.add_argument('--root', required=True)
    ap.add_argument('--record', required=True)
    ap.add_argument('--work_root', required=True)
    ap.add_argument('--gpu_wait_s', type=float, default=0.0)
    ap.add_argument('--arrival_s', type=int, default=ARRIVAL_S)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))                      # scancel: the folder is removed on the way out
    rec = {'t0': a.t0, 'slurm_job': os.environ.get('SLURM_JOB_ID'), 'host': socket.gethostname(), 'commit': FASTCAL_COMMIT,
           'started': engine_step._now()}
    try:
        rec.update(calibrate(a), status='done')
    except NodeBusy as e:
        rec.update(status='waiting', reason=str(e))
    except Exception as e:                                                       # recorded, not lost: the driver decides
        logger.exception(f'{a.t0}: the run failed')
        rec.update(status='failed', reason=f'{type(e).__name__}: {e}')
    atomic_write_json(a.record, dict(rec, finished=engine_step._now()))
    logger.info(f"{a.t0}: {rec['status']} {rec.get('reason') or rec.get('result')}")
    return {'done': 0, 'waiting': os.EX_TEMPFAIL}.get(rec['status'], 1)


if __name__ == '__main__':
    sys.exit(main())
