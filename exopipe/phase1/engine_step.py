#!/usr/bin/env python3
"""The engine step of the GPU Phase 1: runs the GPU engine (gsi's band-hour worker) on one planned band-hour.
Design: STEP5B_GPU_PHASE1_DESIGN_20261130.md R2-R5, approved by Gregg 2026-12-27.

    engine_step.py --night <plan root>/<LST>/<date>/<run label>/night_plan.json --subband 41MHz --out <Phase 1 root>
                   --work_root <node-local folder> (--gsi <checkout> --ttcalx <checkout> | --standin_source <band-hour folder>)
                   [--gpu_wait_s <s>] [--gate]

The engine makes no choice of its own: its configuration is its own template with the values of the plan written over it.
- Attempt: ATTEMPT.json in the subband's archive folder, as for the CPU route. The engine writes into a new folder,
  <Phase 1 root>/_engine_attempts/<LST>/<date>/<run label>/<subband>/<attempt id>, and holds a lock on it while it runs. So images
  of an earlier attempt are never taken for this one's and nothing unfinished stands in the archive. The engine gate
  (engine_gate.py) judges that folder, moves the products into the archive, and writes COMPLETED.json; this step never does.
- Inputs: every table and flag list must have the plan's checksum, and the night's calibration records must still give the plan its
  table (night_plan.check_inputs), before the engine starts and after it ended; the engine's two
  checkouts must be clean and at the plan's commits. Tables go into a new work folder by checked copy, under the name by which
  the engine looks for them, so it copies nothing and never meets an earlier attempt's copy. Sets stored as plain folders are
  staged on the node's disk by checked copy; tar files the engine checks itself. A cut flagmeta.bin refuses the band-hour.
- Starting map: made here for the hour from the plan's files (sky_prior.py) and handed to the imager, which without it would leave
  out the recipe: the second tapered pass, the large-scale step of the untapered images, and the diffuse images.
- Copies and moves by the engine's worker are v2's safe ones (engine_sitecustomize).
- GPU: one of this node's, by PCI bus number from the site file (GPU_PCI_BUS), under the lock that the other GPU programs take
  (GPU_LOCKS); a node that shows fewer GPUs than the site file names is an error, and a GPU in use without its lock is not taken.
- Loading: one v2 job of a node loads raw data at a time (engine_settings.LOADING_*). On a node with recorders it starts only with
  memory free in every bank, and not after they lost packets (front.recorder_busy, asked again when the turn has come). The turn
  comes before the GPU and ends when the engine's log says that all sets are read.
- Afterwards nothing of the engine is left on the node: no process, no folder, none of its files in /dev/shm.

Exit status: 0 = the engine ended without an error (engine_run.json in the attempt's folder, for the gate); 3
(exclusions.REFUSED_EXIT_CODE) = refused, REFUSED.json written; 75 (os.EX_TEMPFAIL) = the node was busy (no free GPU within
--gpu_wait_s seconds, or no turn to load) or the raw data could not be read for another reason than that they are deleted, nothing is
wrong; 1 = the attempt failed and may be tried again. With --gate the engine
gate follows in the same process, after the GPU is free again, and the exit status is the gate's."""
import argparse
import concurrent.futures
import contextlib
import ctypes
import datetime
import fcntl
import glob
import importlib.util
import json
import logging
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from exopipe._safe_copy import checked_copy                                                        # noqa: E402
from exopipe.common import exclusions                                                              # noqa: E402
from exopipe.common.exclusions import REFUSED_EXIT_CODE, SubbandRefusal                            # noqa: E402
from exopipe.phase1 import engine_settings, night_plan, sky_prior                                  # noqa: E402
from exopipe.phase1.image_grid import GRID                                                         # noqa: E402

STEP = 'GPU engine'
ATTEMPTS_DIR = '_engine_attempts'
RUN_RECORD = 'engine_run.json'
COPY_THREADS = 2
DEV_SHM = '/dev/shm'
SHM_ROOT = f'{DEV_SHM}/exopipe_engine_{os.getuid()}'     # the engine unpacks its sets here, in memory
MEMORY_BANKS = '/sys/devices/system/node/node*/meminfo'
# What the engine puts into /dev/shm itself, each name with the number of the process that owns it: the slots of its sets, its
# memory reservation, the GPU flagger's buffers, and the imager's blocks. It removes them only when it ends by itself.
SHM_NAMES = re.compile(r'(?:gsi3_mem_\d+_|gsi3_|gsi_aof_|ttcalx_)(\d+)(?:[_.].*)?')
PR_SET_CHILD_SUBREAPER = 36          # linux/prctl.h
logger = logging.getLogger('engine_step')


class AttemptFailed(RuntimeError):
    """The attempt failed for a reason that is not in the data (no GPU, no space, the engine's error): it may be repeated."""


class NodeBusy(AttemptFailed):
    """Other programs hold what the attempt needs of the node (a GPU, the turn to load, memory): it is a wait, nothing failed."""


def _now():
    return datetime.datetime.utcnow().isoformat(timespec='seconds') + 'Z'


# ---- the inputs ----------------------------------------------------------------------------------------------------------
def check_checkout(path, commit, what, untracked=False):
    """Refuses unless path is a clean git checkout at the commit; untracked: files that git does not know count too."""
    def git(*args):
        r = subprocess.run(['git', '-c', f'safe.directory={path}', '-C', path] + list(args), stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True)
        if r.returncode:
            raise AttemptFailed(f'{what} {path}: git {args[0]} failed: {r.stderr.strip()}')
        return r.stdout.strip()
    head, changed = git('rev-parse', 'HEAD'), git('status', '--porcelain', f'--untracked-files={"normal" if untracked else "no"}')
    if head != commit or changed:
        raise SubbandRefusal(f'{what} {path} is at {head}{" with changed files" if changed else ""}, not the planned {commit}', step=STEP)


def check_settings(plan):
    """Refuses what the engine would not do as the plan says."""
    wrong = engine_settings.not_as_ruled(plan['engine']['peel'])
    if wrong:
        raise SubbandRefusal(f'peel setting {wrong} in the plan: the engine must not start', step=STEP)
    on = [k for k, v in plan['engine']['switches'].items() if v]
    if on:
        raise SubbandRefusal(f'{", ".join(on)} is switched on in the plan; the engine step cannot switch it on yet', step=STEP)
    ignored = sorted(k for k, v in plan['flags_before_peel'].items() if v and not engine_settings.FLAGS_APPLIED.get(k))
    if ignored and plan['engine']['name'] != 'standin':
        raise SubbandRefusal(f'the pinned engine does not apply the plan\'s flags before the peel: {", ".join(ignored)}', step=STEP)
    if plan['stokes_v_without']['correlator_numbers'] and not engine_settings.V_EXCLUDE_APPLIED and plan['engine']['name'] != 'standin':
        raise SubbandRefusal('the pinned engine cannot leave the plan\'s turned antennas out of Stokes V', step=STEP)
    curve, tables = plan['xy_calibration']['curve'], plan['tables']
    if ('leakage' in tables) != (curve != engine_settings.FIXED_XY) or 'leakage' in tables and not night_plan.is_pair(
            tables['xy']['path'], tables['leakage']['path']):
        raise SubbandRefusal(f"the plan's X-Y tables {sorted(t['path'] for k, t in tables.items() if k != 'bandpass')} are not those of "
                             f'the curve that it names, {curve}', step=STEP)
    if 'leakage' in plan['tables'] and not engine_settings.XY_CURVE_TABLES:
        raise SubbandRefusal('the plan has a leakage table, which is not switched on: the engine would ignore it', step=STEP)
    if not plan['antennas']['bad_correlator_numbers']:
        raise SubbandRefusal('the plan lists no bad antenna: the engine would look them up itself', step=STEP)


def place_tables(plan, work):
    """Checked copies of the plan's tables where the engine looks for them, <work>/_calcache/<name>; returns that folder."""
    cache = os.path.join(work, '_calcache')
    os.makedirs(cache)
    names = [os.path.basename(t['path']) for t in plan['tables'].values()]
    if len(set(names)) != len(names):
        raise SubbandRefusal(f'two tables have the same name, by which the engine tells them apart: {names}', step=STEP)
    for name, t in zip(names, plan['tables'].values()):
        part = os.path.join(cache, f'.{name}.part')
        checked_copy(t['path'], part)
        os.rename(part, os.path.join(cache, name))
    check_placed(plan, work)
    return cache


def check_placed(plan, work):
    """Refuses unless the engine's copies of the tables have the plan's checksums; returns {name: sha256}."""
    out = {}
    for t in plan['tables'].values():
        copy = os.path.join(work, '_calcache', os.path.basename(t['path']))
        out[os.path.basename(copy)] = got = night_plan.table_sha256(copy)
        if got != t['sha256']:
            raise SubbandRefusal(f"the engine's copy of {t['path']} has sha256 {got}, planned {t['sha256']}", step=STEP)
    return out


def make_sky_prior(plan, work):
    """Makes the hour's starting map for the imager's recipe, <work>/prior.npz, from the plan's files only; returns its path, or None
    for a subband that is imaged without the recipe. The field center is the engine's: the middle of the LST hour, at the array."""
    from astropy.coordinates import Angle
    prior, sb = plan['sky_prior'], plan['subband']
    if not prior:
        return None
    npix, scale = GRID[sb]
    first, last = (night_plan.set_start(plan['sets']['files'][k]).isoformat() for k in (0, -1))
    try:
        made = sky_prior.build(sb, npix + npix % 2, scale, 15.0 * (int(plan['lst'].rstrip('h')) + 0.5), float(Angle(sky_prior.OVRO_DEC).deg),
                               prior['freq_hz'], first, last, engine_settings.SKY_MAPS, engine_settings.SKY_MODEL,
                               log=lambda *a: logger.info(' '.join(map(str, a))),
                               sha256={os.path.basename(f['path']): f['sha256'] for f in prior['files']})
        return sky_prior.write(made, os.path.join(work, 'prior.npz'))
    except sky_prior.Refused as e:
        raise SubbandRefusal(f'{sb}: no starting map for the imager: {e}', step=STEP) from e


def out_of_cache(path, written=False):
    """Drops a file, or the files of a folder, from the node's page cache. An hour of archived sets, 34 GiB, would stay there and
    leave a memory bank without the free memory that the engine then waits for."""
    for name in [path] if os.path.isfile(path) else [os.path.join(d, n) for d, _, names in os.walk(path) for n in names]:
        with open(name, 'rb') as f:
            if written:
                os.fsync(f.fileno())                                             # what is not on the disk yet cannot be dropped
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def raw_size(path):
    """Size of a raw file (B); None: there is no such file. Any other answer of the file system is its own trouble: a wait."""
    try:
        return os.stat(path).st_size
    except FileNotFoundError:
        return None
    except OSError as e:
        raise NodeBusy(f'the raw data cannot be read: {e}') from e


def stage_sets(plan, work):
    """The sets as the engine will read them: tar files where they are, plain folders as checked copies in <work>/sets. An
    archived set's real-time flags (flagmeta.bin) lie beside the set in both cases: that is where the engine looks for them."""
    files, flags = plan['sets']['files'], []
    gone = [f for f in files if raw_size(f) is None]
    if gone:                                                     # refused, not failed: the hour's other subbands go on
        root = os.path.abspath(os.path.join(gone[0], *[os.pardir] * 4))          # <root>/<subband>/<date>/<UTC hour>/<set>
        try:
            os.listdir(root)
        except OSError as e:                                     # nothing is there because the file system is not
            raise NodeBusy(f'the folder of the raw data cannot be read: {e}') from e
        raise SubbandRefusal(f'{len(gone)} of the {len(files)} raw sets of the plan are not there any more, first {gone[0]} (the '
                             'recorders\' own sets are deleted after about a day)', step=STEP)
    if plan['sets']['archived']:
        flags = [night_plan.flagmeta_path(f) for f in files]
        cut = [f for f in flags if raw_size(f) != engine_settings.FLAGMETA_BYTES]
        if cut:
            raise SubbandRefusal(f'{len(cut)} real-time flag files do not have {engine_settings.FLAGMETA_BYTES} bytes, first '
                                 f'{cut[0]}', step=STEP)
    plain = [f for f in files if f.endswith('.ms')]
    if not plain:
        return files
    folder = os.path.join(work, 'sets')
    os.makedirs(folder)
    one = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(plain[0]) for f in fs)
    free = shutil.disk_usage(folder).free
    if free < 1.1 * one * len(plain):
        raise AttemptFailed(f'{folder}: {free / 1e9:.0f} GB free, {1.1 * one * len(plain) / 1e9:.0f} GB needed for {len(plain)} sets')

    def stage(path):
        copy = os.path.join(folder, os.path.basename(path))
        checked_copy(path, copy)
        out_of_cache(path)
        out_of_cache(copy, written=True)
    with concurrent.futures.ThreadPoolExecutor(COPY_THREADS) as pool:
        list(pool.map(stage, plain + flags))
    return [os.path.join(folder, os.path.basename(f)) if f.endswith('.ms') else f for f in files]


# ---- the engine's configuration ------------------------------------------------------------------------------------------
IMAGER_SRC = os.path.join('python', 'ttcalx_imager', 'src')      # in a checkout of TTCalX
SAFE_COPIES = os.path.join(HERE, 'engine_sitecustomize')


def write_config(plan, template, folder, out, work, shm, gpu, ttcalx, prior=None):
    """Writes the engine's pipeline.yaml, cluster.yaml and subbands.yaml, and the plan, into folder: the template's values, over
    them those of engine_settings, over them the plan's. Whatever the template says of a planned value is lost, per band too."""
    es, eng, sets, conf = engine_settings, plan['engine'], plan['sets'], {}
    for name in ('pipeline', 'cluster'):
        with open(os.path.join(template, f'{name}.yaml')) as f:
            conf[name] = yaml.safe_load(f)
    p, c = conf['pipeline'], conf['cluster']
    p.update(es.RUN, date=plan['date'], lst_hours=[int(plan['lst'].rstrip('h'))], run_label=plan['run_label'],
             bands=[int(plan['subband'].replace('MHz', ''))], batch_size=sets['count'], batch_timeout_seconds=es.TIMEOUT_S,
             chanbin=sets['chanbin'], data_root=os.path.dirname(sets['files'][0]), output_root=out,
             description='ExoPipe v2 engine step; plan.json beside this configuration')
    p['cal'].update(bp=plan['tables']['bandpass']['path'], xy=plan['tables']['xy']['path'],
                    leakage=(plan['tables'].get('leakage') or {}).get('path'),
                    unknown_gains=es.UNKNOWN_GAINS, aoflagger_strategy=eng['aoflagger_strategy']['path'],
                    badants=','.join(map(str, plan['antennas']['bad_correlator_numbers'])))
    before = plan['flags_before_peel']
    p['cal']['flags_before_peel'] = {
        'line_channels': {'list_sha256': before['line_channels']['list_sha256'],
                          'channels': {b: before['line_channels']['set_channels'] for b in p['bands']}},
        'known_bad_baselines': {'list_sha256': before['known_bad_baselines']['list_sha256']},          # the engine has the list itself
        'realtime_flags': before['realtime_flags']}
    p['env']['ttcalx'] = ttcalx
    p['imaging'].pop('v_exclude_antennas', None)                 # an engine without this setting would refuse its name
    if plan['stokes_v_without']['correlator_numbers']:
        p['imaging']['v_exclude_antennas'] = plan['stokes_v_without']['correlator_numbers']
    # The imager from the pinned checkout: without this path the engine takes the one installed in its Python environment. The worker
    # replaces its own PYTHONPATH with this one, so that the safe copies (engine_env) are named here again.
    p['hour_imaging'].setdefault('env', {}).update(CUPY_CACHE_DIR=os.path.join(os.path.dirname(work), 'cupy_cache'),        # stays
                                                   PYTHONPATH=os.pathsep.join([SAFE_COPIES, os.path.join(ttcalx, IMAGER_SRC)]))
    for env in (p['hour_imaging']['env'], p['imaging'].get('gpu_env') or {}):
        env.pop('TTCALX_NUFFT_EXACT', None)                      # stays off; the provenance does not hold the hour imager's environment
        env.pop('TTCALX_MIN_BASELINE_M', None)
    # the engine reads the sets with this environment too; 0, every baseline, is said as well: the shell of the run may have another
    p['hour_imaging']['env']['TTCALX_MIN_BASELINE_M'] = f"{es.MIN_BASELINE_M.get(plan['subband'], 0):g}"
    p['hour_imaging'].update(timeout_seconds=es.HOUR_TIMEOUT_S, qa_max_over_median=es.MAX_NOISE_OVER_MEDIAN)
    p['hour_imaging']['extra_args'] = ['--recipe-prior', prior] if prior else []       # without it the imager makes no recipe
    fixed = dict(es.SWITCHED_OFF['peel'], **eng['peel'])
    p['peel'].update(fixed)
    p.pop('peel_overrides', None)                                # settings of one subband come from its plan only, never from the template
    p['v3'].update(es.RUN_V3, **es.SWITCHED_OFF['v3'])
    p['v3'].update(untar_to=os.path.join(shm, 'untar'), spill_dirs=[os.path.join(work, 'spill')])
    c['control'] = {'state_dir': os.path.join(out, '_state')}
    c['defaults']['work_root'] = work
    c['nodes'] = [{'alias': socket.gethostname().split('.')[0], 'gpus': [gpu]}]
    # One grid for the images of the sets and of the hour: v2's. The hour imager has the same table in itself (bands.py).
    conf['subbands'] = {'tiers': {sb: {'pixels': n, 'scale': scale} for sb, (n, scale) in GRID.items()},
                        'bands': {int(sb.replace('MHz', '')): sb for sb in GRID}}
    os.makedirs(folder)
    for name, d in conf.items():
        with open(os.path.join(folder, f'{name}.yaml'), 'w') as f:
            yaml.safe_dump(d, f)
    with open(os.path.join(folder, 'plan.json'), 'w') as f:
        json.dump(plan, f, indent=1)


def engine_env(out, *checkouts):
    """The engine's environment: safe copies, this process's own cores, Lustre writes in the attempt's folder only, no switch of the
    imager (TTCALX_*) from the shell: they come from the engine's settings, where the gate finds them; and git's answers
    about the engine's checkouts, which another user may own (git refuses such a folder; the engine would write no commit)."""
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONHOME' and not k.startswith('TTCALX_')}
    env.update(PYTHONPATH=SAFE_COPIES, NUMPY_MADVISE_HUGEPAGE='0', CUDA_DEVICE_ORDER='PCI_BUS_ID',
               CASARCFILES=engine_settings.CASARCFILES, GSI_ALLOWED_LUSTRE_WRITE_ROOT=out, GSI_NICE='10',
               GSI_TASKSET_CPUS=','.join(map(str, sorted(os.sched_getaffinity(0)))), GIT_CONFIG_COUNT=str(len(checkouts)))
    for i, path in enumerate(checkouts):
        env.update({f'GIT_CONFIG_KEY_{i}': 'safe.directory', f'GIT_CONFIG_VALUE_{i}': path})
    return env


# ---- the node: folders, GPU, loading -------------------------------------------------------------------------------------
IN_USE = '.in_use'


def _remove_own(path):
    """Removes an attempt's folder, its lock file last: a removal cut short is finished by the next attempt."""
    for name in os.listdir(path):
        p = os.path.join(path, name)
        if os.path.isdir(p) and not os.path.islink(p):
            shutil.rmtree(p)
        elif name != IN_USE:
            os.remove(p)
    shutil.rmtree(path)


@contextlib.contextmanager
def folder_gate(root):
    """Only its holder makes or removes attempts' folders in root."""
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, '.lock'), 'a') as gate:
        fcntl.flock(gate, fcntl.LOCK_EX)
        yield


def clear_folders(root, dry_run=False):
    """Removes the attempts' folders in root that nobody holds any more (their lock is free: ended or killed); returns their
    names. Left alone: one in use, and anything that is no attempt's folder. The caller holds folder_gate(root)."""
    gone = []
    for old in sorted(os.listdir(root)):                         # the errors: in use, no attempt's folder, or just removed by its owner
        with contextlib.suppress(BlockingIOError, NotADirectoryError, FileNotFoundError), open(os.path.join(root, old, IN_USE)) as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            gone.append(old)
            if not dry_run:
                logger.info(f'removing {os.path.join(root, old)}, an attempt that has ended')
                _remove_own(os.path.join(root, old))
    return gone


@contextlib.contextmanager
def own_folder(root, name, keep=False):
    """A new folder <root>/<name>, on which its owner holds a lock. Removed at the end, and before it is made the folders of
    attempts that were killed; with keep neither (clear_folders does it later)."""
    path = os.path.join(root, name)
    with folder_gate(root):
        if not keep:
            clear_folders(root)
        os.makedirs(path)
        mine = open(os.path.join(path, IN_USE), 'w')
        fcntl.flock(mine, fcntl.LOCK_EX)
        os.set_inheritable(mine.fileno(), True)
    try:
        yield path
    finally:
        if not keep:
            _remove_own(path)
        mine.close()


def visible_gpus():
    """{PCI bus number: (index in PCI order, MiB in use)} of the GPUs the driver shows on this node."""
    r = subprocess.run(['nvidia-smi', '--query-gpu=index,pci.bus_id,memory.used', '--format=csv,noheader,nounits'],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=60)
    if r.returncode:
        raise AttemptFailed(f'nvidia-smi failed: {(r.stderr or r.stdout).strip()}')
    rows = [[x.strip() for x in line.split(',')] for line in r.stdout.splitlines() if line.strip()]
    return {bus: (int(i), int(used)) for i, bus, used in rows}


def pass_on(locks):
    """Lets the engine inherit this process's open lock files: should this step be killed outright, the GPU stays locked until
    the engine has ended too."""
    files = {(s.st_dev, s.st_ino) for s in map(os.stat, locks)}
    for fd in map(int, os.listdir('/proc/self/fd')):
        with contextlib.suppress(OSError):                       # the listing's own descriptor is closed by now
            s = os.fstat(fd)
            if (s.st_dev, s.st_ino) in files:
                os.set_inheritable(fd, True)


@contextlib.contextmanager
def one_gpu(wait_s, pause_s=10.0):
    """The index of a free GPU of this node, held under its lock; waits up to wait_s seconds for one."""
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.flow import steps_common as flow
    host, t0 = flow.host(), time.time()
    named = (getattr(CFG.site, 'GPU_PCI_BUS', None) or {}).get(host) or {}
    if not named:
        raise AttemptFailed(f'the site file names no GPU for {host} (GPU_PCI_BUS)')
    while True:
        why = []
        for gpu, bus in sorted(named.items()):
            with contextlib.ExitStack() as held:
                try:
                    locks = flow.required_gpu_locks(gpu, STEP)
                except flow.Refusal as e:                            # no lock named, or its file is missing: waiting does not help
                    raise AttemptFailed(str(e)) from None
                try:
                    held.enter_context(flow.hold_locks(locks, 0))
                except flow.Refusal as e:
                    why.append(str(e))
                    continue
                pass_on(locks)
                shown = visible_gpus()
                lost = sorted(set(named.values()) - set(shown))
                if lost:
                    raise AttemptFailed(f'{host} shows {len(shown)} GPU(s); {", ".join(lost)} of the site file is missing')
                index, used = shown[bus]
                if used > engine_settings.GPU_IDLE_MIB:
                    why.append(f'GPU {bus} has {used} MiB in use without its lock')
                    continue
                yield index
                return
        if time.time() - t0 > wait_s:
            raise NodeBusy(f'no free GPU on {host} within {wait_s:.0f} s: {"; ".join(why)}')
        time.sleep(pause_s)


def wait_until(ready, wait_s, why, pause_s=5.0):
    """Returns when ready() is true; NodeBusy when it was not for wait_s seconds."""
    end = time.time() + wait_s
    while not ready():
        if time.time() > end:
            raise NodeBusy(f'{why} for {wait_s:.0f} s')
        time.sleep(pause_s)


def wait_for_memory():
    """Returns when every memory bank of the node has engine_settings.LOADING_FREE_GIB free."""
    free = []

    def enough():
        free.clear()
        for path in sorted(glob.glob(MEMORY_BANKS)):
            with open(path) as f:
                free.extend(int(line.split()[-2]) / 1024 ** 2 for line in f if ' MemFree:' in line)
        if not free:
            raise AttemptFailed(f'{MEMORY_BANKS} names no memory bank')
        return min(free) >= engine_settings.LOADING_FREE_GIB
    try:
        wait_until(enough, engine_settings.MEMORY_WAIT_S,
                   f'a memory bank of this node had less than {engine_settings.LOADING_FREE_GIB} GiB free')
    except NodeBusy as e:
        raise NodeBusy(f"{e}; free at the end, GiB per bank: {', '.join(f'{x:.2f}' for x in free)}") from None


@contextlib.contextmanager
def loading_turn():
    """The one turn of this node's v2 jobs to load raw data: held until the yielded function is called, at the latest until the end.
    The engine inherits the lock, so should this step be killed outright, no other job loads beside its engine."""
    with open(os.path.join(SHM_ROOT, '.loading'), 'a') as turn:
        def taken():
            with contextlib.suppress(BlockingIOError):
                fcntl.flock(turn, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
        wait_until(taken, engine_settings.LOADING_WAIT_S, 'other jobs of this node were loading raw data')
        os.set_inheritable(turn.fileno(), True)
        try:
            yield lambda: fcntl.flock(turn, fcntl.LOCK_UN)
        finally:
            fcntl.flock(turn, fcntl.LOCK_UN)                     # closing it would not do while a process has inherited it


def descendants():
    """The process numbers of everything this process started, directly or not."""
    children = {}
    for name in filter(str.isdigit, os.listdir('/proc')):
        with contextlib.suppress(OSError), open(f'/proc/{name}/stat') as f:
            children.setdefault(int(f.read().rsplit(')', 1)[1].split()[1]), []).append(int(name))
    found, todo = [], [os.getpid()]
    while todo:
        new = children.get(todo.pop(), [])
        found += new
        todo += new
    return found


def end_descendants(term_s=20.0, kill_s=10.0):
    """Ends everything this process started, first asking (SIGTERM). The engine runs some of its programs in sessions of their
    own, which a signal to its process group would miss."""
    for sig, wait_s in ((signal.SIGTERM, term_s), (signal.SIGKILL, kill_s)):
        t0 = time.time()
        for pid in descendants():
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, sig)
        while time.time() - t0 < wait_s:
            with contextlib.suppress(ChildProcessError):
                while os.waitpid(-1, os.WNOHANG)[0]:
                    pass
            if not descendants():
                return
            time.sleep(0.1)
    raise AttemptFailed(f'processes {descendants()} of the engine did not end')


def clear_shared_memory():
    """Removes this user's engine files in /dev/shm whose process has ended (the engine's own rule at its start, which covers
    the slots only): one that was stopped leaves them, tens of GB of memory. Files of a running engine stay."""
    for name in os.listdir(DEV_SHM):
        m, path = SHM_NAMES.fullmatch(name), os.path.join(DEV_SHM, name)
        with contextlib.suppress(FileNotFoundError):             # another engine's start removed it
            if m and os.lstat(path).st_uid == os.getuid() and not os.path.exists(f'/proc/{m.group(1)}'):
                logger.info(f'removing {path}, left by process {m.group(1)}')
                shutil.rmtree(path) if os.path.isdir(path) and not os.path.islink(path) else os.remove(path)


def run_engine(cmd, env, log, timeout_s, loaded, cwd=None):
    """Runs the engine, output to log; returns its exit status. Calls loaded() when the log says that all sets are read. Nothing the
    engine started outlives this call, and its files in /dev/shm go too; should this process be killed outright, the engine keeps
    the locks of the GPU, of the turn to load and of the attempt's folders."""
    if ctypes.CDLL(None, use_errno=True).prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0):
        raise AttemptFailed(f'prctl: {os.strerror(ctypes.get_errno())}')          # orphans of the engine become our children
    clear_shared_memory()
    end, said = time.time() + timeout_s, ''
    with open(log, 'w') as f:
        p = subprocess.Popen(cmd, env=env, cwd=cwd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True,
                             close_fds=False)                                      # inheritable: the locks, nothing else
    try:
        with open(log, errors='replace') as f:
            while True:
                status = None
                with contextlib.suppress(subprocess.TimeoutExpired):
                    status = p.wait(min(2.0, timeout_s))
                with contextlib.suppress(OSError):                                 # the log lies on Lustre
                    said = said[-len(engine_settings.LOADED):] + f.read()          # a line may arrive in pieces
                if engine_settings.LOADED in said:
                    loaded()
                    said = ''
                if status is not None:
                    return status
                if time.time() >= end:
                    raise AttemptFailed(f'the engine did not end within {timeout_s} s (log {log})')
    finally:
        end_descendants()
        clear_shared_memory()


# ---- one attempt ---------------------------------------------------------------------------------------------------------
def night_labels(night):
    """(LST, date, run label) of a night_plan.json: its own, which must be the names of its folders. A copy that lies elsewhere
    would otherwise have its records written under another hour."""
    with open(night) as f:
        own = json.load(f)
    own, names = [own[k] for k in ('lst', 'date', 'run_label')], os.path.abspath(night).split(os.sep)[-4:-1]
    if own != names:
        raise AttemptFailed(f'{night} is the plan of {" ".join(own)}, not of its folder')
    return own


def attempts_folder(out_root, lst, date, run_label, subband):
    """Where the attempts of one band-hour lie until the engine gate has judged them, each in a folder of its own."""
    return os.path.join(os.path.abspath(out_root), ATTEMPTS_DIR, lst, date, run_label, subband)


def refuse(archive, record, e, kind='gate'):
    """Writes REFUSED.json for the attempt; returns the exit status: refused, or failed when the record could not be written."""
    logger.error(f"{record['subband']}: REFUSED ({e.step}): {e}")
    _, failed = exclusions.write_refusal_record([archive], dict(record, status='refused', kind=kind, step=e.step, reason=str(e), time_utc=_now(),
                                                                exit_code=REFUSED_EXIT_CODE, previous=exclusions.previous_refusal([archive])))
    if failed:
        logger.error(f'refusal record not written: {failed}')
    return 1 if failed else REFUSED_EXIT_CODE


def production_root(out_root):
    """The production archive of Phase 1 if out_root is, holds or lies in it, else None: no place for the stand-in."""
    from exopipe.phase3.config import CFG
    real, prod = os.path.realpath(out_root), os.path.realpath(CFG.paths.PHASE1_ROOT)
    return prod if os.path.commonpath([real, prod]) in (real, prod) else None


def run_attempt(night, subband, out_root, work_root, attempt, gsi=None, ttcalx=None, standin_source=None, gpu_wait_s=0):
    """One attempt of a planned band-hour; returns its record (RUN_RECORD, written in the attempt's folder either way)."""
    from exopipe.phase3.core import front
    plan = night_plan.load_plan(night, subband)
    attempts = attempts_folder(out_root, *(plan[k] for k in ('lst', 'date', 'run_label', 'subband')))
    out = os.path.join(attempts, attempt)
    if (plan['engine']['name'] == 'standin') != bool(standin_source):
        raise AttemptFailed(f"the plan is for the engine {plan['engine']['name']}, --standin_source is {standin_source or 'not given'}")
    if standin_source:
        template, gpu = os.path.join(HERE, 'engine_standin'), contextlib.nullcontext(0)
        command = [sys.executable, os.path.join(template, 'standin.py'), standin_source]
    else:
        for path, key, what in ((gsi, 'gsi_commit', 'the GPU engine'), (ttcalx, 'ttcalx_commit', 'TTCalX')):
            if not path:
                raise AttemptFailed(f'no checkout of {what} named (--gsi, --ttcalx)')
            check_checkout(path, plan['engine'][key], what)
        command, template = ['bash', os.path.join(gsi, engine_settings.WORKER)], os.path.join(gsi, engine_settings.TEMPLATE)
        gpu = one_gpu(gpu_wait_s)
    check_settings(plan)
    night_plan.check_inputs(plan)
    record = {'attempt_id': attempt, 'engine': plan['engine']['name'], 'plan': os.path.abspath(night), 'subband': subband,
              'host': socket.gethostname(), 'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'sets': plan['sets']['count']}
    try:
        with own_folder(attempts, attempt, keep=True), own_folder(work_root, attempt) as work, own_folder(SHM_ROOT, attempt) as shm, \
                loading_turn() as pass_turn_on:
            def loaded():
                record['sets_read_utc'] = _now()
                pass_turn_on()
            wait, said = front.recorder_busy()                                   # again: the wait for the turn may have been long
            if wait:
                raise NodeBusy(f'heavy work must wait on this recording node: {said}')
            recorders = said is not None                 # elsewhere the kernel makes room when the engine needs it: no wait for memory
            place_tables(plan, work)
            prior = make_sky_prior(plan, work)
            manifest, config = os.path.join(out, 'manifest.txt'), os.path.join(out, 'config')
            if recorders:
                wait_for_memory()
            sets = stage_sets(plan, work)
            with open(manifest, 'w') as f:
                f.write('\n'.join(sets) + '\n')
            with gpu as index:
                if recorders:
                    wait_for_memory()                                            # again: the wait for the GPU may have been long
                write_config(plan, template, config, out, work, shm, index, ttcalx or '', prior)
                cmd = command + [str(index), config, subband.replace('MHz', ''), '0', manifest]
                record.update(gpu=index, command=cmd, started_utc=_now())
                logger.info(f'{subband}: engine started on GPU {index}: {" ".join(cmd)}')
                record['exit_status'] = run_engine(cmd, engine_env(out, *filter(None, (gsi, ttcalx))), os.path.join(out, 'engine.log'),
                                                   engine_settings.TIMEOUT_S, loaded, cwd=work)    # CASA writes a log where it is started
                record['ended_utc'] = _now()
            if record['exit_status']:
                raise AttemptFailed(f"the engine ended with status {record['exit_status']} (log {out}/engine.log)")
            if 'sets_read_utc' not in record:
                logger.warning(f'{subband}: "{engine_settings.LOADED}" is not in the log: no other job could load before the '
                               'engine ended')
            record['tables_after'] = check_placed(plan, work)
            night_plan.check_inputs(plan)
    except BaseException as e:                                               # SystemExit too: the batch system ended the job
        record['error'] = f'{type(e).__name__}: {e}'
        raise
    finally:
        with open(os.path.join(out, RUN_RECORD), 'w') as f:
            json.dump(record, f, indent=1)
    return record


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--night', required=True, type=os.path.abspath, help='night_plan.json of the LST hour')
    ap.add_argument('--subband', required=True)
    ap.add_argument('--out', required=True, type=os.path.abspath, help='the Phase 1 root')
    ap.add_argument('--work_root', required=True, type=os.path.abspath, help='a folder on the node\'s own disk')
    ap.add_argument('--gsi', type=os.path.abspath)
    ap.add_argument('--ttcalx', type=os.path.abspath)
    ap.add_argument('--standin_source', type=os.path.abspath)
    ap.add_argument('--gpu_wait_s', type=float, default=0.0)
    ap.add_argument('--gate', action='store_true', help='let the engine gate judge the attempt when the engine has ended')
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))                  # scancel: the folders are removed on the way out
    if a.standin_source and production_root(a.out):
        logger.error(f'the stand-in engine never writes into the production archive {production_root(a.out)}')
        return 1
    if a.gate and importlib.util.find_spec('casacore') is None:                 # before the card works half an hour for nothing
        logger.error(f'no attempt: {sys.executable} has no casacore, with which the gate opens the kept hour')
        return 1
    try:
        lst, date, run_label = night_labels(a.night)
    except (AttemptFailed, OSError, ValueError, KeyError) as e:
        logger.error(f'no attempt: {type(e).__name__}: {e}')
        return 1
    archive = os.path.join(a.out, lst, date, run_label, a.subband)
    record = {'attempt_id': exclusions.new_attempt_id(), 'subband': a.subband, 'stage': 'engine', 'run_label': run_label, 'lst': lst,
              'obs_date': date, 'host': socket.gethostname(), 'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'time_utc': _now()}
    _, failed = exclusions.write_refusal_record([archive], record, name=exclusions.ATTEMPT_RECORD)
    if failed:
        logger.error(f'attempt record not written, the attempt does not start: {failed}')
        return 1
    try:
        run_attempt(a.night, a.subband, a.out, a.work_root, record['attempt_id'], a.gsi, a.ttcalx, a.standin_source, a.gpu_wait_s)
    except SubbandRefusal as e:
        return refuse(archive, record, e)
    except NodeBusy as e:
        logger.warning(f'{a.subband}: {e}')
        return os.EX_TEMPFAIL
    except Exception:
        logger.exception(f'{a.subband}: the attempt failed')
        return 1
    logger.info(f"{a.subband}: the engine ended; attempt {record['attempt_id']} waits for the engine gate")
    if a.gate:
        from exopipe.phase1 import engine_gate
        return engine_gate.main(['--night', a.night, '--subband', a.subband, '--out', a.out])
    return 0


if __name__ == '__main__':
    sys.exit(main())
