#!/usr/bin/env python3
"""One calibration run: the bandpass solutions of one minute of raw data, made by the calibration's own program (ovro_fastcal).
Started by the driver (exopipe/phase3/core/calibrations.py), which also has the choice of a night's table made.

    calibration_step.py --t0 2026-12-29T02:15:00Z --bad_antennas 3,41 --code <checkout> --root <front.CAL_ROOT> --record <file>
                        --work_root <node-local folder> [--gpu_wait_s <s>]

- The checkout must be clean and at FASTCAL_COMMIT. No option of the program is changed but these: no images for quality checks, and
  no measurement of the ionosphere (the hourly peeling solutions give it).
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
import logging
import os
import shutil
import signal
import socket
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from exopipe._safe_copy import checked_copy                                                        # noqa: E402
from exopipe.common import exclusions                                                              # noqa: E402
from exopipe.phase1 import engine_step                                                             # noqa: E402
from exopipe.phase1.engine_step import AttemptFailed, NodeBusy                                     # noqa: E402

# The calibration that Gregg signed off on 2026-12-29 on condition that the trial passes in the nights of 12-29 and 12-30.
# PROVISIONAL until it has: then the calibration chat names the commit.
FASTCAL_COMMIT = '059fdf8e6124e952baed77978f61e3d71156bdd1'
SOURCE = os.path.join('fast-calibration', 'src')         # the program's package within its repository
GPU_PYTHON = '/opt/devel/pipeline/gsi-v5/venv/bin/python'
AOFLAG_GPU = '/opt/devel/pipeline/fastcal-v1.1/ttcalx/python/ttcalx_imager/src'       # AOFlagger on the GPU, as the daily calibration's;
AOFLAG_PIN = 'cb50580775b5'                              # the program checks it against this and else flags on the CPU
RAW = '/lustre/pipeline/slow'
ARRIVAL_S = 600                  # raw files that are not there after this long are done without
TIMEOUT_S = 3600                 # a run takes a few minutes
logger = logging.getLogger('calibration_step')


def program_env(code, root):
    """The environment of the calibration's programs."""
    return dict(os.environ, PYTHONPATH=os.path.join(code, SOURCE), PYTHONDONTWRITEBYTECODE='1', NUMPY_MADVISE_HUGEPAGE='0',
                OVRO_FASTCAL_TEMPLATE_STORE=os.path.join(root, 'template_store'),
                OVRO_FASTCAL_XY_PATTERN=os.path.join(root, 'xy_antenna_pattern.npz'))


def antennas(code, found):
    """The antennas to leave out, by the program's own rule: those found bad and its standing list, or its fallback list when the
    antenna-health record names none."""
    sys.path.insert(0, os.path.join(code, SOURCE))
    from ovro_fastcal import flagging, production
    cfg = production.module('pipeline_config')
    return flagging.combine_bad_antennas(found, cfg.ADDITIONAL_BAD_ANTENNAS, cfg.FALLBACK_BAD_ANTENNAS)


def command(a, work, cores, gpu, bad):
    t0 = datetime.datetime.strptime(a.t0, '%Y-%m-%dT%H:%M:%SZ')
    return [sys.executable, '-m', 'ovro_fastcal', os.path.join(work, 'raw') + '/', '--output-dir', os.path.join(work, 'out'),
            '--scratch-dir', os.path.join(work, 'scratch'), '--cpus', cores, '--gpu-python', GPU_PYTHON, '--gpu-device', str(gpu),
            '--gpus', str(gpu), '--aoflag-gpu-path', AOFLAG_GPU, '--aoflag-gpu-pin', AOFLAG_PIN,
            '--gpu-cache-dir', os.path.join(work, 'gpucache'), '--run-record', os.path.splitext(a.record)[0] + '.run.json',
            '--bad-antennas', ','.join(map(str, bad)), '--skip_imaging', '--no-iono', '--watch', '--date', f'{t0:%Y-%m-%d}',
            '--t0', f'{t0:%H:%M:%S}', '--slow-dir', RAW, '--arrival-timeout', str(ARRIVAL_S)]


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
    engine_step.check_checkout(a.code, FASTCAL_COMMIT, 'the calibration')
    if front.has_recorder():
        raise AttemptFailed('a data recorder runs on this node: no calibration run here')
    cores, why = driver.stage_cores()
    if cores is None:
        raise AttemptFailed(why)
    os.sched_setaffinity(0, parse_cores(cores))
    bad = antennas(a.code, [int(x) for x in a.bad_antennas.split(',') if x])
    os.makedirs(engine_step.SHM_ROOT, exist_ok=True)                             # the turn's lock file is there
    with engine_step.own_folder(a.work_root, exclusions.new_attempt_id()) as work, engine_step.loading_turn(), \
            engine_step.one_gpu(a.gpu_wait_s) as gpu:
        out = os.path.join(work, 'out')
        for name in ('raw', 'out', 'scratch', 'gpucache'):
            os.makedirs(os.path.join(work, name))
        cmd, log = command(a, work, cores, gpu, bad), os.path.splitext(a.record)[0] + '.log'
        logger.info(f'{a.t0}: started on GPU {gpu}: {" ".join(cmd)}')
        status = engine_step.run_engine(cmd, program_env(a.code, a.root), log, TIMEOUT_S, lambda: None)
        runs = glob.glob(os.path.join(out, '*', '*h', '*successful', '*'))       # successful or unsuccessful: table_choice judges
        if status or len(runs) != 1:
            raise AttemptFailed(f'the calibration ended with status {status} and {len(runs)} finished runs (log {log})')
        return {'result': publish(runs[0], out, os.path.join(a.root, 'results')), 'gpu': gpu, 'bad_antennas': bad}


def main(argv=None):
    from exopipe.phase3.core.record import atomic_write_json
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--t0', required=True)
    ap.add_argument('--bad_antennas', required=True, help='correlator numbers of the antennas found bad, with commas')
    ap.add_argument('--code', required=True)
    ap.add_argument('--root', required=True)
    ap.add_argument('--record', required=True)
    ap.add_argument('--work_root', required=True)
    ap.add_argument('--gpu_wait_s', type=float, default=0.0)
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
