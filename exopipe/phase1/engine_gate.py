#!/usr/bin/env python3
"""The engine gate of the GPU Phase 1: judges what the engine step (engine_step.py) left of one band-hour, and only when every
test passes makes it the archive's. Design: STEP5B_GPU_PHASE1_DESIGN_20261130.md R4, approved by Gregg 2026-12-27.

    engine_gate.py --night <plan root>/<LST>/<date>/<run label>/night_plan.json --subband 41MHz --out <Phase 1 root> [--dry_run]

- Images: every FITS file has the size its headers imply, opens, has the subband's grid, and is neither all zero nor all blank (a
  CLEAN model may be zero). Each hour image with its dirty image, PSF and residual is there exactly once, so are the six
  10-minute images of each Stokes, and every imaged set in Stokes I and V, with one DATE-OBS, within its own 10 s.
- Counts: the plan's sets = imaged + skipped + failed, each set in one of the three, and the engine's own counts agree. The rule
  for missing sets of the night plan is applied again, to the sets that were imaged.
- Records: provenance.json is the plan's: versions, tables, antennas, peel settings, parts that are off, AOFlagger's strategy and
  data column, the flags before the peel, the turned antennas left out of Stokes V: these are also on every Stokes V image (card
  VANTOUT), and on no Stokes I image. The tables that the engine used had the plan's checksums. The count of peeled sources
  must be there and goes into COMPLETED.json; no limit is set on it.
- Peeling solutions: one file for each pass that the plan saves, undamaged, and of the imaged sets, no more and no fewer.
- Not tested yet: the kept hour, which the engine does not write yet.

Passed: every image gets the header cards of the strategy and of the engine's versions, the paths of products in provenance.json
become those in the archive (hour.cmd stays the command that ran), and the attempt's folder takes the place of the archive's in one
rename, with ATTEMPT.json, COMPLETED.json and the attempt's configuration and log (engine/). An archive folder that held products
before is never written into: it goes, whole, into the quarantine Run Quarantine_superseded_<attempt id>_<run label> beside the run,
after the checksum of every file is in the manifest there (exclusions.supersede). Then the band-hour's attempts that have ended are
removed, only in <Phase 1 root>/_engine_attempts. --dry_run makes every test, says what would be moved and removed, and changes
nothing.

Exit status: 0 = passed; 3 (exclusions.REFUSED_EXIT_CODE) = refused, REFUSED.json written, the attempt kept for inspection (kind
'error' when only files are at fault, so that the band-hour is tried again; else 'gate'); 1 = no judgment, no attempt that ended."""
import argparse
import concurrent.futures
import contextlib
import fcntl
import json
import logging
import os
import re
import shutil
import socket
import sys
import zipfile
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from exopipe._safe_copy import checked_copy                                                        # noqa: E402
from exopipe.common import exclusions                                                              # noqa: E402
from exopipe.common.exclusions import REFUSED_EXIT_CODE, SubbandRefusal                            # noqa: E402
from exopipe.phase1 import aoflagger_step, engine_settings, engine_step, jupiter_flag_qa, night_plan   # noqa: E402
from exopipe.phase1.engine_step import AttemptFailed                                               # noqa: E402
from exopipe.phase1.image_grid import GRID                                                         # noqa: E402
from exopipe.phase3.core import inputs                                                             # noqa: E402
from exopipe.phase3.core.fitsio import fits_cut_short                                              # noqa: E402
from exopipe.phase3.core.record import atomic_write_json                                           # noqa: E402

STEP = 'engine gate'
THREADS = engine_step.COPY_THREADS                      # readers of Lustre on a node that may be recording
SET_SECONDS = 10.0
STAMP = r'(?P<stamp>\d{8}_\d{6})'
DEEP = [f'I-Deep-{taper}-Robust-{robust}' for taper in ('Taper', 'NoTaper') for robust in ('0', '0.75')]
KINDS = ('dirty', 'image', 'psf', 'residual')
TEN_MINUTE_IMAGES = 6
MOST_NAMED = 20                                         # problems written out in REFUSED.json
RECORDS = (exclusions.ATTEMPT_RECORD, exclusions.COMPLETED_RECORD, exclusions.REFUSAL_RECORD)
KEPT_OF_ATTEMPT = ('config', 'engine.log', engine_step.RUN_RECORD, 'manifest.txt')      # go into <subband>/engine
logger = logging.getLogger('engine_gate')


class Problems:
    """What the tests found: files that are missing or broken, and records that contradict the plan or one another."""
    def __init__(self):
        self.files, self.records = [], []

    def refuse(self):
        """The refusal of all of them together, and its kind; None when there is none."""
        found = self.records + self.files
        for p in found:
            logger.error(p)
        more = f'; and {len(found) - MOST_NAMED} more, in the log' if len(found) > MOST_NAMED else ''
        return found and (SubbandRefusal(f'{len(found)} problems: ' + '; '.join(found[:MOST_NAMED]) + more, step=STEP),
                          'gate' if self.records else 'error')


def some(things, n=3):
    things = sorted(things)
    return ' '.join(map(str, things[:n])) + (f' and {len(things) - n} more' if len(things) > n else '')


# ---- images --------------------------------------------------------------------------------------------------------------
def find_images(folder, sb, problems):
    """The band-hour's images by name: (every FITS file, {name: path} of the hour images, {Stokes: {stamp: path}} of the sets)."""
    every = sorted(os.path.join(d, n) for d, _, names in os.walk(folder) for n in names if re.search(r'\.fits(\.f[zs])?$', n))

    def named(where, pattern):
        """{stamp: path} of the files in the folder where whose whole name is the pattern"""
        hits = [(re.fullmatch(pattern, os.path.basename(p)), p) for p in every if os.path.dirname(p) == os.path.join(folder, where)]
        return {m['stamp']: p for m, p in hits if m}

    hour = {}
    for name, where, pattern in [(f'{p}-{k}', 'I/deep', f'{sb}-{re.escape(p)}-{k}-{STAMP}\\.fits') for p in DEEP for k in KINDS] + \
                                [('V-Taper-Deep-image', 'V/deep', f'{sb}-V-Taper-Deep-image-{STAMP}\\.fits')]:
        got = named(where, pattern)
        if len(got) == 1:
            hour[name] = next(iter(got.values()))
        else:
            problems.files.append(f'{len(got)} files {name} in {where}, not one')
    ten = {(s, k): named(f'{s}/10min', f'{sb}-{s}-Taper-10min-{STAMP}-{k}\\.fits')
           for s, kinds in (('I', KINDS), ('V', ('image',))) for k in kinds}
    blocks = set().union(*ten.values())
    if len(blocks) != TEN_MINUTE_IMAGES:
        problems.files.append(f'10-minute images at {len(blocks)} times, not {TEN_MINUTE_IMAGES}')
    problems.files += [f'no 10-minute {s} {k} file of {some(blocks - set(got))}' for (s, k), got in ten.items() if blocks - set(got)]
    sets = {s: named(where, f'{sb}-{what}-Snapshot-{STAMP}-image\\.fits(\\.fz)?')
            for s, where, what in (('I', 'snapshots_clean', 'Clean'), ('V', 'snapshots', 'Pilot'))}
    if set(sets['I']) != set(sets['V']):
        problems.files.append(f"sets imaged in one Stokes only: {some(set(sets['I']) ^ set(sets['V']))}")
    return every, hour, sets


def check_image(path, sb):
    """(what is wrong with the file or None, its DATE-OBS, the number of sets its header counts, the antennas left out of it)"""
    why = fits_cut_short(path)
    if why:
        return why, None, None, None
    try:
        data, header = jupiter_flag_qa.load_image(path)
    except Exception as e:                               # whatever a broken file makes astropy or funpack raise
        return f'does not open ({type(e).__name__}: {str(e)[:80]})', None, None, None
    npix, scale = GRID[sb]
    npix += npix % 2                                     # the imagers make an odd size even
    if data.shape != (npix, npix) or not np.isclose(header.get('CDELT2', 0), scale, rtol=1e-6, atol=0):
        why = f"grid {data.shape} at {header.get('CDELT2')} deg, not {npix} pixels at {scale} deg"
    elif not np.isfinite(data).any():
        why = 'all blank'
    elif not np.nan_to_num(data).any() and '-model' not in os.path.basename(path):
        why = 'all zero'
    return why, header.get('DATE-OBS'), header.get('NSNAP'), header.get('VANTOUT', '')


def check_images(folder, plan, problems):
    """All tests of the files; returns (every FITS file, the hour images, the sets' stamps, {hour image: sets its header counts})."""
    sb = plan['subband']
    every, hour, sets = find_images(folder, sb, problems)
    with concurrent.futures.ThreadPoolExecutor(THREADS) as pool:
        got = dict(zip(every, pool.map(lambda p: check_image(p, sb), every)))
    problems.files += [f'{os.path.relpath(p, folder)}: {why}' for p, (why, *_) in got.items() if why]
    without = ','.join(map(str, plan['stokes_v_without']['correlator_numbers']))
    wrong = [p for p, (why, _, _, cards) in got.items()
             if not why and cards != (without if os.path.relpath(p, folder).split(os.sep)[0] in ('V', 'snapshots') else '')]
    if wrong:
        problems.records.append(f"{len(wrong)} images do not leave out the plan's antennas ({without or 'none'}; Stokes V only), first "
                                f'{os.path.relpath(wrong[0], folder)}: {got[wrong[0]][3] or "none"}')
    for stamp in sorted(set(sets['I']) & set(sets['V'])):
        times = [got[sets[s][stamp]][1] for s in 'IV' if not got[sets[s][stamp]][0]]
        try:
            off = [abs((datetime.fromisoformat(t[:19]) - datetime.strptime(stamp, '%Y%m%d_%H%M%S')).total_seconds()) for t in times]
        except (TypeError, ValueError):
            off = [np.inf]
        if len(set(times)) > 1 or any(x >= SET_SECONDS for x in off):
            problems.files.append(f'set {stamp}: DATE-OBS {" and ".join(map(str, times))}')
    return every, hour, set(sets['I']) | set(sets['V']), {name: got[p][2] for name, p in hour.items() if not got[p][0]}


# ---- counts --------------------------------------------------------------------------------------------------------------
def check_counts(plan, prov, folder, imaged, in_header, problems):
    """The plan's sets against what became of them; returns the counts for COMPLETED.json."""
    planned, hour = {os.path.basename(f)[:15] for f in plan['sets']['files']}, prov.get('hour') or {}
    path, skipped = os.path.join(folder, 'QA', '.v3_skipped.jsonl'), {}
    if os.path.exists(path):
        with open(path) as f:
            skipped = {r['stamp'][:15]: r.get('reason') for r in map(json.loads, filter(str.strip, f))}
    failed = {k[:15]: v.get('reason') for k, v in (hour.get('failed_inputs') or {}).items()}
    for what, stamps in (('planned sets neither imaged nor skipped nor failed', planned - imaged - set(skipped) - set(failed)),
                         ('sets that are not in the plan', (imaged | set(skipped) | set(failed)) - planned),
                         ('images of sets that the engine skipped or gave up', imaged & (set(skipped) | set(failed))),
                         ('sets both skipped and failed', set(skipped) & set(failed))):
        if stamps:
            problems.records.append(f'{len(stamps)} {what}: {some(stamps)}')
    out_of_hour = (hour.get('qa') or {}).get('excluded_from_hour')
    n = len(imaged)
    for what, got, want in [('n_snapshots_clean', prov.get('n_snapshots_clean'), n), ('hour.n_records', hour.get('n_records'), n),
                            ('hour.n_skipped_inputs', hour.get('n_skipped_inputs'), len(skipped))] + \
                           [(f'NSNAP of {k}', v, n - (out_of_hour or 0)) for k, v in in_header.items()]:
        if got != want:
            problems.records.append(f'the engine counts {got} ({what}), its files and the plan give {want} of {len(planned)} planned sets')
    if out_of_hour is None:
        problems.records.append('no count of the sets left out of the hour images (hour.qa.excluded_from_hour)')
    least = plan['sets']['expected'] * (1 - engine_settings.MAX_MISSING_FRACTION)
    if not plan['sets']['archived'] and n < least:
        problems.records.append(f"{n} sets imaged of {plan['sets']['expected']} expected, fewer than {least:.0f}")
    return {'planned': len(planned), 'expected': plan['sets']['expected'], 'imaged': n, 'skipped': skipped, 'failed': failed,
            'left_out_of_hour_images': out_of_hour}


# ---- records -------------------------------------------------------------------------------------------------------------
def check_records(plan, prov, folder, run_record, imaged, problems):
    """provenance.json and the engine step's record against the plan; returns (AOFlagger's record, the count of peeled sources)."""
    def same(what, got, want):
        if got != want:
            problems.records.append(f'{what}: {got}, planned {want}')
    sb, eng, peel = plan['subband'], plan['engine'], prov.get('peel') or {}
    for key, want in (('subband', sb), ('obs_date', plan['date']), ('lst_label', plan['lst']), ('run_label', plan['run_label']),
                      ('pipeline_version', eng['gsi_commit']), ('ttcalx_version', eng['ttcalx_commit']),
                      ('bp_table', plan['tables']['bandpass']['path']), ('xy_table', plan['tables']['xy']['path']),
                      ('chanbin', plan['sets']['chanbin'])):
        same(key, prov.get(key), want)
    same('checksums of the tables after the run', run_record.get('tables_after'),
         {os.path.basename(t['path']): t['sha256'] for t in plan['tables'].values()})
    antennas = set(map(int, re.findall(r'\d+', str(prov.get('bad_antennas'))))) ^ set(plan['antennas']['bad_correlator_numbers'])
    if antennas:
        problems.records.append(f"bad antennas in the engine's list or the plan's only: {some(antennas)}")
    same('antennas left out of Stokes V', (prov.get('imaging') or {}).get('v_exclude_antennas') or [], plan['stokes_v_without']['correlator_numbers'])
    for key, want in dict(engine_settings.SWITCHED_OFF['peel'], **eng['peel']).items():
        same(f'peel.{key}', peel.get(key) or False, want or False)               # the engine leaves out what is off
    same('hour_v_own_mean', (prov.get('hour_v_own_mean') or {}).get('state'), 'off')
    before = prov.get('flags_before_peel') or {}
    for key, want in plan['flags_before_peel'].items():
        got, sha = before.get(key) or {}, want['list_sha256'] if isinstance(want, dict) else None
        if want and (got.get('list_sha256') != sha or not len(imaged) <= (got.get('sets') or 0) <= plan['sets']['count']):
            problems.records.append(f'flags before the peel, {key}: the engine records {got or "nothing"}, planned list {sha} on '
                                    f'{len(imaged)} to {plan["sets"]["count"]} sets')
    flagger, source, _ = inputs.phase1_strategy(os.path.dirname(folder), sb, expect={'obs_date': plan['date'], 'lst_label': plan['lst']})
    if flagger is None:
        problems.records.append(f'AOFlagger: {source}')
    else:
        same('AOFlagger strategy sha256', flagger['strategy_sha256'], eng['aoflagger_strategy']['sha256'])
        same('AOFlagger data column', flagger[inputs.PHASE1_AOF_COLUMN], aoflagger_step.DATA_COLUMN)
    peeled = (prov.get('peeled_sources') or {}).get('per_snapshot')
    if not peeled:
        problems.records.append('no count of the peeled sources (peeled_sources.per_snapshot)')
    return flagger, peeled


def check_solutions(plan, prov, folder, imaged, problems):
    """The peeling solutions of the passes that the plan saves; returns their paths. The engine only logs it when it cannot write them."""
    stem = f"{plan['subband']}_{plan['date']}_{plan['lst']}_"
    want = [f'{stem}{p.strip()}.npz' for p in plan['engine']['peel']['save_solutions'].split(',')]
    named = [os.path.basename(p) for p in prov.get('peeling_solutions') or []]
    if set(named) != set(want):
        why = (prov.get('hour') or {}).get('peel_solutions_error')
        problems.files.append(f'peeling solutions: the engine names {named or "none"}, not {want}' + (f' ({why})' if why else ''))
    paths = [os.path.join(folder, 'peeling_solutions', n) for n in want]
    for path in paths:
        name = os.path.basename(path)
        try:
            with zipfile.ZipFile(path) as z:
                damaged = z.testzip()
                if damaged:
                    raise ValueError(f'{damaged} is damaged')
            with np.load(path, allow_pickle=False) as z:
                solved = {str(n)[:15] for n in z['ms_names']}
        except Exception as e:                           # whatever a broken file makes zipfile or numpy raise
            problems.files.append(f'{name} does not open ({type(e).__name__}: {str(e)[:80]})')
            continue
        if solved != imaged:
            problems.records.append(f'{name} and the images differ in {len(solved ^ imaged)} sets: {some(solved ^ imaged)}')
    return paths


# ---- a passed attempt ----------------------------------------------------------------------------------------------------
def write_cards(paths, flagger, engine):
    """The cards of AOFlagger's strategy and of the engine's two versions, on every image; read again afterwards."""
    from astropy.io import fits
    cards = aoflagger_step.header_cards('; '.join(f'{k}={v}' for k, v in flagger.items())) + [
        ('GSIVER', engine['gsi_commit'] or engine['name'], 'commit of the engine'),
        ('TTCXVER', engine['ttcalx_commit'] or engine['name'], 'commit of TTCalX')]
    aoflagger_step.stamp(paths, cards, workers=THREADS)

    def wrong(path):
        with fits.open(path, memmap=False, disable_image_compression=True) as h:
            header = h[-1 if path.endswith(('.fz', '.fs')) else 0].header
            return fits_cut_short(path) or [k for k, v, _ in cards if header.get(k) != v]
    with aoflagger_step.compressed_as_tables(), concurrent.futures.ThreadPoolExecutor(THREADS) as pool:
        bad = [f'{os.path.basename(p)}: {why}' for p, why in zip(paths, pool.map(wrong, paths)) if why]
    if bad:
        raise AttemptFailed(f'{len(bad)} images do not hold their header cards: {some(bad)}')


def in_archive(record, made, archive):
    """The engine's record with the paths of its products, which lie in the folder made, as they are in the archive."""
    if isinstance(record, dict):
        return {k: v if k == 'cmd' else in_archive(v, made, archive) for k, v in record.items()}
    if isinstance(record, list):
        return [in_archive(v, made, archive) for v in record]
    return archive + record[len(made):] if isinstance(record, str) and record.startswith(made + os.sep) else record


def holds_products(archive):
    return not set(os.listdir(archive)) <= set(RECORDS)


def publish(attempt, made, archive):
    """The folder made takes the archive's place. What was there goes into a quarantine Run, or is removed if it was only records."""
    from exopipe.phase1.post_process_science import quarantine_run_dir           # names every quarantine Run; slow to import
    keep, name = os.path.join(made, 'engine'), os.path.basename(attempt)
    if os.path.exists(keep):                                                     # of a gate that was interrupted
        shutil.rmtree(keep)
    os.makedirs(keep)
    for n in KEPT_OF_ATTEMPT:
        checked_copy(os.path.join(attempt, n), os.path.join(keep, n))
    run_dir, rows = os.path.dirname(archive), []
    if not holds_products(archive):
        old = os.path.join(os.path.dirname(attempt), f'replaced_{name}')
        os.rename(archive, old)
    else:
        quarantine = quarantine_run_dir(run_dir, name)
        old = os.path.join(quarantine, os.path.basename(run_dir), os.path.basename(archive))
        rows = exclusions.supersede([archive], quarantine, f'replaced by the attempt {name}', root=os.path.dirname(run_dir))
        logger.info(f'the products that were in {archive} are in {old}, {len(rows)} files in its manifest')
    try:
        os.rename(made, archive)
    except OSError as e:
        os.rename(old, archive)
        if rows:
            exclusions._append_manifest(os.path.join(quarantine, exclusions.SUPERSEDED_MANIFEST),
                                        [dict(r, time_utc=engine_step._now(), status=f'FAILED: {e}; moved back') for r in rows])
        raise
    if not rows:
        shutil.rmtree(old)


@contextlib.contextmanager
def ended_attempt(folder):
    """Holds the attempt's folder while it is judged; it must have been left by an engine step that ended well."""
    with open(os.path.join(folder, engine_step.IN_USE)) as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise AttemptFailed(f'{folder} is in use: its engine runs, or another gate')
        with open(os.path.join(folder, engine_step.RUN_RECORD)) as g:
            record = json.load(g)
        if record.get('exit_status') != 0 or record.get('error') or record['attempt_id'] != os.path.basename(folder):
            raise AttemptFailed(f"{folder}: the engine did not end well (status {record.get('exit_status')}, {record.get('error')})")
        yield record


def judge(plan, out_root, archive, record, dry_run=False):
    """Tests the attempt that ATTEMPT.json names and, unless dry_run, publishes it. Returns (None, None) or a refusal and its kind."""
    labels = [plan[k] for k in ('lst', 'date', 'run_label', 'subband')]
    attempts, name = engine_step.attempts_folder(out_root, *labels), record['attempt_id']
    attempt = os.path.join(attempts, name)
    made, problems = os.path.join(attempt, *labels), Problems()
    with ended_attempt(attempt) as run_record:
        with open(os.path.join(attempt, 'config', 'plan.json')) as f:
            if json.load(f) != plan:
                raise AttemptFailed(f'{attempt} was made for another plan than the present one')
        with open(os.path.join(made, 'provenance.json')) as f:
            prov = json.load(f)
        every, hour, imaged, in_header = check_images(made, plan, problems)
        counts = check_counts(plan, prov, made, imaged, in_header, problems)
        flagger, peeled = check_records(plan, prov, made, run_record, imaged, problems)
        solutions = check_solutions(plan, prov, made, imaged, problems)
        if problems.refuse():
            return problems.refuse()
        logger.info(f"{plan['subband']}: passed: {len(every)} images, {counts['imaged']} of {counts['planned']} planned sets imaged, "
                    f"{len(counts['skipped'])} skipped, {len(counts['failed'])} failed")
        if dry_run and holds_products(archive):
            logger.info(f'the products that are in {archive} would go into a quarantine Run')
        if not dry_run:
            write_cards(every, flagger, plan['engine'])
            atomic_write_json(os.path.join(made, 'provenance.json'), in_archive(prov, made, archive))

            def checksums(paths):
                return {os.path.basename(p): {'bytes': os.path.getsize(p), 'sha256': jupiter_flag_qa.sha256(p)} for p in paths}
            passed = dict(record, stage='engine gate', host=socket.gethostname(), slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                          time_utc=engine_step._now(), engine=plan['engine'], sets=counts, aoflagger_flags=flagger, peeled_sources=peeled,
                          images={'files': len(every), 'bytes': sum(map(os.path.getsize, every))},
                          hour_images=checksums(p for k, p in hour.items() if k.endswith(('-dirty', '-psf'))),
                          peeling_solutions=checksums(solutions))
            for which, r in ((exclusions.ATTEMPT_RECORD, record), (exclusions.COMPLETED_RECORD, passed)):
                _, failed = exclusions.write_refusal_record([made], r, name=which)
                if failed:
                    raise AttemptFailed(f'{which} not written: {failed}')
            publish(attempt, made, archive)
    with engine_step.folder_gate(attempts):
        gone = engine_step.clear_folders(attempts, dry_run)
        if os.listdir(attempts) == ['.lock']:
            shutil.rmtree(attempts)
    logger.info(f"{plan['subband']}: {'would be' if dry_run else 'is'} in {archive}; attempts {'to remove' if dry_run else 'removed'}: "
                f'{some(gone)}')
    return None, None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--night', required=True, help='night_plan.json of the LST hour')
    ap.add_argument('--subband', required=True)
    ap.add_argument('--out', required=True, help='the Phase 1 root')
    ap.add_argument('--dry_run', action='store_true', help='make every test; move, write and remove nothing')
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    try:
        archive = os.path.join(os.path.abspath(a.out), *engine_step.night_labels(a.night), a.subband)
        plan = night_plan.load_plan(a.night, a.subband)
        if plan['engine']['name'] == 'standin' and engine_step.production_root(a.out):
            raise AttemptFailed(f'images of the stand-in engine never go into the production archive {a.out}')
        with open(os.path.join(archive, exclusions.ATTEMPT_RECORD)) as f:
            record = json.load(f)
        refusal, kind = judge(plan, a.out, archive, record, a.dry_run)
    except Exception:
        logger.exception(f'{a.subband}: no judgment')
        return 1
    if refusal and a.dry_run:
        logger.error(f'{a.subband}: would be REFUSED (kind {kind}): {refusal}')
        return REFUSED_EXIT_CODE
    return engine_step.refuse(archive, dict(record, stage='engine gate'), refusal, kind) if refusal else 0


if __name__ == '__main__':
    sys.exit(main())
