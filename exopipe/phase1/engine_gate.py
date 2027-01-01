#!/usr/bin/env python3
"""The engine gate of the GPU Phase 1: judges what the engine step (engine_step.py) left of one band-hour, and only when every
test passes makes it the archive's. Design: STEP5B_GPU_PHASE1_DESIGN_20261130.md R4, approved by Gregg 2026-12-27.

    engine_gate.py --night <plan root>/<LST>/<date>/<run label>/night_plan.json --subband 41MHz --out <Phase 1 root> [--dry_run]

- Images: every FITS file has the size its headers imply, opens, has the subband's grid, and is neither all zero nor all blank (a
  CLEAN model may be zero). Each hour image with its dirty image, PSF and residual is there exactly once, so are the six
  10-minute images of each Stokes, and every imaged set in Stokes I and V, with one DATE-OBS, within its own 10 s.
- The imager's recipe (plan: sky_prior): the second tapered pass, the untapered and the diffuse images and the compact model are there
  like the other hour images, except those that the recipe itself refused and names; the map it started from is the plan's.
- CLEANs: one that diverged, in the imager's record, on a header card (CLDIVERG) or measured here: a residual more than CLEAN_EXCESS
  times what the dirty image had at that place (untapered images: above 15 deg elevation). The imager has then tried three times. A CLEAN
  that stopped above its threshold or reached a limit is accepted; COMPLETED.json holds the record of every CLEAN, with the peak it left
  over the noise.
- An untapered or diffuse image whose large-scale step diverged is the one from before the step: accepted when the imager's measure of it
  is below CLEAN_EXCESS and its card LSUSED = F keeps it out of the co-adds.
- What a diverged CLEAN or large-scale step costs: of a first tapered pass, a 10-minute image or a set, the band-hour. Of a product of the
  recipe, that product and those made from its model (MADE_FROM): their files are removed, and COMPLETED.json names them with the reason,
  like those that the recipe itself refused (recipe_refused; gate_refused lists the gate's own). The searched images do not depend on them.
- Counts: the plan's sets = imaged + skipped + failed, each set in one of the three, and the engine's own counts agree. The rule
  for missing sets of the night plan is applied again, to the sets that were imaged.
- Records: provenance.json is the plan's: versions, tables, antennas, peel settings, parts that are off, AOFlagger's strategy and
  data column, the flags before the peel, the turned antennas left out of Stokes V: these are also on every Stokes V image (card
  VANTOUT), and on no Stokes I image. The tables that the engine used had the plan's checksums. The count of peeled sources
  must be there and goes into COMPLETED.json; no limit is set on it.
- Channels: the engine's counts of unflagged visibilities (QA/.v3_channels.jsonl), added up over the sets of the hour's and of each
  10-minute image, are the imager's own number of samples. No set has any in a channel that the bandpass table has no gain for.
- Peeling solutions: one file for each pass that the plan saves, undamaged, and of the imaged sets, no more and no fewer.
- The kept hour (kept_hour/<first set>_hour.ms, the calibrated and peeled visibilities): the files that the engine read back and recorded,
  with their sizes; it opens, has the four correlations and the channels of the images, and holds every imaged set and no set that is
  not in the plan; in every imaged set each channel has as many unflagged cross-correlations as the imager was given; the unflagged
  data of its first, middle and last set are numbers, none of them exactly zero.

Passed: every image gets the header cards of the strategy, of the engine's versions and of the X-Y calibration (XYCURVE: the curve
behind the X-Y phase table or 'fixed'; LEAKCOR: whether the leakage was corrected), and those of the frequencies that its data cover
(FREQLO, FREQHI, FREQEFF, NCHANUSE; its frequency axis stays the subband's). The paths of products in provenance.json
become those in the archive (hour.cmd stays the command that ran), the second tapered pass, the diffuse images and the compact model
go from I/deep into I/diffuse, and the attempt's folder takes the place of the archive's in one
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
from exopipe.common import exclusions, large_scale_step, measured_scale                                   # noqa: E402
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
TAPERED, UNTAPERED = ([f'I-Deep-{taper}-Robust-{robust}' for robust in ('0', '0.75')] for taper in ('Taper', 'NoTaper'))
DEEP = TAPERED + UNTAPERED
# The recipe's further products, by the imager's names (Robust-0.75 is robust -0.75, Robust+0.75 is +0.75); the compact model is what
# was taken out of the visibilities for the diffuse images. They are filed in I/diffuse: other programs look for DEEP in I/deep.
SECOND_PASS = [f'I-Deep-Taper2-Robust-{robust}' for robust in ('0', '0.75')]
DIFFUSE = [f'I-Deep-Diffuse-Robust{robust}' for robust in ('-0', '-0.75', '+0.75')]
COMPACT_MODEL = 'I-Deep-Diffuse-compact-model'
OF_THE_RECIPE = UNTAPERED + SECOND_PASS + DIFFUSE       # with the recipe the imager makes the untapered images with it, or not at all
# The products made from the model of another (the imager's recipe.py): without a sound model they are not sound either.
MADE_FROM = {'I-Deep-Taper2-Robust-0.75': UNTAPERED + DIFFUSE, 'I-Deep-NoTaper-Robust-0.75': UNTAPERED, 'I-Deep-Diffuse-Robust-0.75': DIFFUSE}
DIVERGED = 'its CLEAN diverged (card CLDIVERG)'
IN_DIFFUSE = re.compile(r'\d+MHz-I-Deep-(Taper2|Diffuse)-')
KINDS = ('dirty', 'image', 'psf', 'residual')
TEN_MINUTE_IMAGES = 6
CLEAN_EXCESS = 3.0                                      # the imager's own limit, above which it calls a CLEAN diverged
# It is measured above this elevation (deg). An untapered image has the model of the large-scale step subtracted, which rings at the edge
# of its area where the Galactic plane sets, and the residual holds the opposite pattern: a sound image at 46 MHz had 3.4 at 14 deg. Above
# 15 deg none of 98 has more than 1.3. Of a tapered image, 2 of 13 CLEANs that diverged are seen only below 15 deg.
LOWEST, LOWEST_UNTAPERED = 10.0, 15.0
CLEAN_RECORD = ('diverged', 'stopped', 'niter_reached', 'max_major_reached', 'local_excess', 'mgain', 'nmajor', 'nit')     # always there
CLEAN_MORE = ('nit_undone', 'residual_over_start', 'failed_at', 'repeats')
MOST_NAMED = 20                                         # problems written out in REFUSED.json
RECORDS = (exclusions.ATTEMPT_RECORD, exclusions.COMPLETED_RECORD, exclusions.REFUSAL_RECORD)
KEPT = 'kept_hour'                                       # folder of the hour's peeled visibilities
CORRELATIONS = [9, 10, 11, 12]                          # XX, XY, YX, YY in a Measurement Set
CHANNELS = '.v3_channels.jsonl'                         # in QA: of every set the unflagged cross-correlations per channel, as imaged
KEPT_OF_ATTEMPT = ('config', 'engine.log', engine_step.RUN_RECORD, 'manifest.txt')      # go into <subband>/engine
logger = logging.getLogger('engine_gate')


class Problems:
    """What the tests found: files that are missing or broken, records that contradict the plan or one another, and the products of the
    recipe that are refused alone ({product: why}). recipe: was the hour imaged with it?"""
    def __init__(self):
        self.files, self.records, self.products, self.recipe = [], [], {}, False
        self.images = []                                 # (product, what is wrong with it): no problem once the product is refused itself

    def diverged(self, product, why, kind=None):
        """Refuses a product of the recipe with those made from its model; for any other image a problem of the band-hour, of this kind"""
        if not (self.recipe and product in OF_THE_RECIPE):
            (self.records if kind is None else kind).append(why)
            return
        for p in [product] + MADE_FROM.get(product, []):
            self.products.setdefault(p, why if p == product else f'made from the model of {product}: {why}')

    def refuse(self):
        """The refusal of all of them together, and its kind; None when there is none."""
        records = self.records + [why for product, why in self.images if product not in self.products]
        found = records + self.files
        for p in found:
            logger.error(p)
        more = f'; and {len(found) - MOST_NAMED} more, in the log' if len(found) > MOST_NAMED else ''
        return found and (SubbandRefusal(f'{len(found)} problems: ' + '; '.join(found[:MOST_NAMED]) + more, step=STEP),
                          'gate' if records else 'error')


def some(things, n=3):
    things = sorted(things)
    return ' '.join(map(str, things[:n])) + (f' and {len(things) - n} more' if len(things) > n else '')


# ---- images --------------------------------------------------------------------------------------------------------------
def product_of(path):
    """The product that the file of an hour image belongs to; the compact model is one itself"""
    m = re.fullmatch(rf'\d+MHz-(?P<name>.+)-{STAMP}\.fits', os.path.basename(path))
    return m and (m['name'] if m['name'] == COMPACT_MODEL else m['name'].rpartition('-')[0])


def find_images(folder, sb, refused, problems):
    """The band-hour's images by name: (every FITS file, {name: path} of the hour images, {(Stokes, kind): {stamp: path}} of the 10-minute
    images, {Stokes: {stamp: path}} of the sets). refused: the products that the recipe refused; None: imaged without the recipe. Those
    that a gate before this one refused (problems.products) may be there or not: it was interrupted while it removed them."""
    every = sorted(os.path.join(d, n) for d, _, names in os.walk(folder) for n in names if re.search(r'\.fits(\.f[zs])?$', n))

    def named(where, pattern):
        """{stamp: path} of the files in the folder where whose whole name is the pattern"""
        hits = [(re.fullmatch(pattern, os.path.basename(p)), p) for p in every if os.path.dirname(p) == os.path.join(folder, where)]
        return {m['stamp']: p for m, p in hits if m}

    hour, none = {}, set(OF_THE_RECIPE) - set(DEEP) if refused is None else set(refused)
    made = {f'{p}-{k}': p not in none for p in DEEP + SECOND_PASS + DIFFUSE for k in KINDS}
    made[COMPACT_MODEL] = not none >= set(DIFFUSE)                                # made when any of them is: Robust 0 can be refused alone
    for name, is_made in list(made.items()) + [('V-Taper-Deep-image', True)]:
        where = f'{name[0]}/deep'
        got = named(where, f'{sb}-{re.escape(name)}-{STAMP}\\.fits')
        if IN_DIFFUSE.match(f'{sb}-{name}'):                                     # filed there already by a gate that was interrupted
            got.update(named('I/diffuse', f'{sb}-{re.escape(name)}-{STAMP}\\.fits'))
        if name.rpartition('-')[0] in problems.products or name == COMPACT_MODEL and without_diffuse(none, problems.products):
            continue
        if len(got) != is_made:
            problems.files.append(f'{len(got)} files {name} in {where}, not {"one" if is_made else "none"}')
        elif got:
            hour[name] = next(iter(got.values()))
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
    return every, hour, ten, sets


def without_diffuse(refused, by_gate):
    """Does the gate leave the hour without any diffuse image, and so without the compact model? (The recipe itself then makes none.)"""
    return not set(refused) >= set(DIFFUSE) and set(refused) | set(by_gate) >= set(DIFFUSE)


def check_image(path, sb):
    """(what is wrong with the file or None, its DATE-OBS, the number of sets its header counts, the antennas left out of it, its
    shortest baseline in meters or None: every baseline)"""
    why = fits_cut_short(path)
    if why:
        return why, None, None, None, None
    try:
        data, header = jupiter_flag_qa.load_image(path)
    except Exception as e:                               # whatever a broken file makes astropy or funpack raise
        return f'does not open ({type(e).__name__}: {str(e)[:80]})', None, None, None, None
    npix, scale = GRID[sb]
    npix += npix % 2                                     # the imagers make an odd size even
    if data.shape != (npix, npix) or not np.isclose(header.get('CDELT2', 0), scale, rtol=1e-6, atol=0):
        why = f"grid {data.shape} at {header.get('CDELT2')} deg, not {npix} pixels at {scale} deg"
    elif header.get('CLDIVERG'):                         # first: what a diverged CLEAN leaves may be blank
        why = DIVERGED
    elif not np.isfinite(data).any():
        why = 'all blank'
    elif not np.nan_to_num(data).any() and '-model' not in os.path.basename(path):
        why = 'all zero'
    return why, header.get('DATE-OBS'), header.get('NSNAP'), header.get('VANTOUT', ''), header.get('BLMIN')


def check_images(folder, plan, refused, problems):
    """All tests of the files; returns (every FITS file, the hour images, the 10-minute images, the sets' stamps, {hour image: sets its
    header counts})."""
    sb = plan['subband']
    every, hour, ten, sets = find_images(folder, sb, refused, problems)
    with concurrent.futures.ThreadPoolExecutor(THREADS) as pool:
        got = dict(zip(every, pool.map(lambda p: check_image(p, sb), every)))
    for p, (why, *_) in got.items():
        if why == DIVERGED:
            problems.diverged(product_of(p), f'{os.path.relpath(p, folder)}: {why}', problems.files)
        elif why:
            problems.files.append(f'{os.path.relpath(p, folder)}: {why}')
    without = ','.join(map(str, plan['stokes_v_without']['correlator_numbers']))
    wrong = [p for p, (why, _, _, cards, _) in got.items()
             if not why and cards != (without if os.path.relpath(p, folder).split(os.sep)[0] in ('V', 'snapshots') else '')]
    if wrong:
        problems.records.append(f"{len(wrong)} images do not leave out the plan's antennas ({without or 'none'}; Stokes V only), first "
                                f'{os.path.relpath(wrong[0], folder)}: {got[wrong[0]][3] or "none"}')
    shortest = engine_settings.MIN_BASELINE_M.get(sb)
    wrong = [p for p, (why, *_, m) in got.items() if not why and '-image' in os.path.basename(p) and m != shortest]
    if wrong:
        problems.records.append(f'{len(wrong)} images do not leave out the baselines shorter than the setting for {sb} (card BLMIN, not '
                                f'{shortest} m), first {os.path.relpath(wrong[0], folder)}: {got[wrong[0]][4]}')
    for stamp in sorted(set(sets['I']) & set(sets['V'])):
        times = [got[sets[s][stamp]][1] for s in 'IV' if not got[sets[s][stamp]][0]]
        try:
            off = [abs((datetime.fromisoformat(t[:19]) - datetime.strptime(stamp, '%Y%m%d_%H%M%S')).total_seconds()) for t in times]
        except (TypeError, ValueError):
            off = [np.inf]
        if len(set(times)) > 1 or any(x >= SET_SECONDS for x in off):
            problems.files.append(f'set {stamp}: DATE-OBS {" and ".join(map(str, times))}')
    return every, hour, ten, set(sets['I']) | set(sets['V']), {name: got[p][2] for name, p in hour.items() if not got[p][0]}


# ---- the imager's CLEANs and its recipe ----------------------------------------------------------------------------------
def imager_record(folder, plan, problems):
    """The imager's own record of the hour, QA/<subband>-summary.json, and the products that its recipe refused: {} when it refused
    none, None when the hour was imaged without the recipe, as the plan says."""
    path = os.path.join(folder, 'QA', f"{plan['subband']}-summary.json")
    try:
        with open(path) as f:
            summary = json.load(f)
        recipe = summary.get('recipe')
        if bool(recipe) != bool(plan['sky_prior']):
            problems.records.append(f"the hour was imaged {'with' if recipe else 'without'} the recipe, planned the other way")
        if not recipe:
            return summary, None
        used = {(f['path'], f['sha256']) for f in recipe['prior']['inputs']}
        want = {(f['path'], f['sha256']) for f in (plan['sky_prior'] or {'files': []})['files']}
        if used != want:
            problems.records.append(f'the recipe started from {some(p for p, _ in used)}, not from the files of the plan')
        refused, made = dict(recipe['refused']), set(recipe['products'])
        if made & set(refused) or made | set(refused) != set(OF_THE_RECIPE):
            problems.records.append(f'the recipe made {some(made, 9) or "nothing"} and refused {some(refused, 9) or "nothing"}: not each of its products once')
        return summary, refused
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        problems.records.append(f"the imager's record cannot be used: {type(e).__name__}: {e}")
        return {}, None


def clean_excess(dirty, residual, lowest=LOWEST):
    """The largest |residual| relative to the largest |dirty| within 1.5 beams, over the pixels above this elevation (deg) whose residual
    is above 20 times its noise (that of the sky above 10 deg); 0 without such a pixel. A CLEAN leaves less than there was, except where
    it diverges. The imager's own measure (ttcalx_imager/clean.py local_excess), made here from the files, but |dirty| counts as no less
    than the dirty image's own noise: at 13 to 23 MHz that is large-scale emission, more than 10 times the residual's, and a source on a negative
    part of it is almost canceled there (sound images reached 3.1 times without this, 1.8 with it; no diverged CLEAN of 785 measured
    images changed)."""
    from scipy.ndimage import maximum_filter
    (was, header), (left, _) = (jupiter_flag_qa.load_image(p) for p in (dirty, residual))
    scale, n = abs(header['CDELT2']), len(was)
    y, x = (a - n // 2 for a in np.ogrid[:n, :n])
    r = np.radians(scale) * np.hypot(y, x)
    near = r <= np.cos(np.radians(LOWEST))

    def noise(a):
        v = a[near & np.isfinite(a) & (a != 0)]
        return 1.4826 * np.median(np.abs(v - np.median(v))) if v.size else 0.0
    least = max(noise(was), 1e-30)
    high = (r <= np.cos(np.radians(lowest))) & (np.abs(np.nan_to_num(left)) > 20 * noise(left))
    left = np.abs(np.nan_to_num(left))
    if not high.any():
        return 0.0
    top = maximum_filter(np.abs(np.nan_to_num(was)), size=2 * int(round(1.5 * header['BMAJ'] / scale)) + 1)
    return float((left[high] / np.maximum(top[high], least)).max())


def check_large_scale(recipe, hour, problems):
    """The images whose large-scale step diverged: {the image with the step: [largest residual / dirty image after the step, before it]}.
    The imager then keeps the image from before the step. It is accepted when that one is sound, and only with the card that keeps it and
    the images of its kind out of the co-adds (common/large_scale_step.py)."""
    left_out = {}
    for tag, r in (recipe.get('large_scale') or {}).items():
        if r.get('used') is True:
            continue
        after, before = left_out[tag] = [r.get('local_excess'), r.get('local_excess_before')]
        if not (isinstance(before, (int, float)) and before < CLEAN_EXCESS):
            problems.diverged(tag, f'{tag}: its large-scale step diverged ({after}), and the image from before it has {before} times what the '
                                   f'dirty image had at one place (limit {CLEAN_EXCESS:g})')
        for name in UNTAPERED if tag in UNTAPERED else DIFFUSE:                           # they share the model
            path = hour.get(f'{name}-image')
            if path and not large_scale_step.without(path):
                problems.images.append((name, f'{name}: made without its large-scale step, and no card {large_scale_step.CARD} = F says so'))
    return left_out


def check_starting_map(recipe, problems):
    """The fit of the recipe's starting map to the hour: its scale times the map plus a constant sky. A constant larger than the scaled
    map's own mean brightness is a broken fit, and so is one that the imager did not record: the hour gets no untapered or diffuse image.
    (The 40 fits recorded until 2026-12-30, LST 04h, lie between -50 and +34 %; the images' zero level is not measured, so the constant
    itself is no fault, and a wrong one within the limit is not seen here.)"""
    made = [p for p in UNTAPERED + DIFFUSE if p in (recipe.get('products') or {})]
    if not made:
        return
    fit = recipe.get('prior_fit') or {}
    constant, scale, mean = numbers = fit.get('constant_K'), fit.get('scale'), (recipe.get('prior') or {}).get('mean_K')
    if not all(isinstance(x, (int, float)) for x in numbers):
        why = f'the fit of the starting map is not recorded: constant {constant} K, scale {scale}, mean of the map {mean} K'
    elif abs(constant) <= scale * mean:
        return
    else:
        why = f'the fit of the starting map added a constant sky of {constant:.0f} K, more than the scaled map itself has ({scale * mean:.0f} K)'
    for p in made:
        problems.diverged(p, why)


def large_scale_record(recipe):
    """For COMPLETED.json: the fit of the recipe's starting map to the hour (its scale, the constant, what the fit left) and the noise
    that each large-scale step was given; they decide how much of the large scales is measured and how much comes from the map."""
    return {'fit_of_the_starting_map': dict(recipe['prior_fit'], mean_K_of_the_map=(recipe.get('prior') or {}).get('mean_K')) if recipe.get('prior_fit') else None,
            'noise_of_the_step': {tag: r.get('sigma') for tag, r in (recipe.get('large_scale') or {}).items()}}


def check_cleans(plan, summary, hour, ten, problems):
    """Finds the CLEANs that diverged; returns the record of every CLEAN for COMPLETED.json. The diffuse images are not measured: their
    dirty image holds no compact sources, so what the subtraction of one left can be above it in a sound image."""
    def record(r):
        out = {k: r[k] for k in CLEAN_RECORD}
        last = r.get('last_cycle') or (r.get('majors') or [None])[-1]
        if last:
            out['peak_left_over_noise'] = round(last['peak'] / last['sigma'], 2) if last['sigma'] else None
        return dict(out, **{k: r[k] for k in CLEAN_MORE if r.get(k) not in (None, [], 0)})
    cleans, recipe = {}, summary.get('recipe') or {}
    try:
        products = summary.get('products') or {}
        for tag, n in [(p, 1) for p in (TAPERED if recipe else DEEP)] + [('I-Taper-10min', TEN_MINUTE_IMAGES)]:
            got = products.get(tag) or []
            if len(got) != n:
                problems.records.append(f'the imager records {len(got)} CLEANs of {tag}, not {n}')
            cleans.update({tag if n == 1 else f'{tag}-{k}': record(r) for k, r in enumerate(got)})
        steps = [dict(record(g), step=g['step'], ok=g['ok']) for g in recipe.get('gates') or [] if 'diverged' in g]
    except (KeyError, TypeError, AttributeError, IndexError) as e:
        problems.records.append(f"the imager's record of a CLEAN cannot be used: {type(e).__name__}: {e}")
        return {}
    problems.records += [f'the CLEAN of {tag} diverged ({len(r.get("repeats", []))} tries)' for tag, r in cleans.items() if r['diverged']]
    check_starting_map(recipe, problems)
    left_out = check_large_scale(recipe, hour, problems)
    pairs = {p: (hour.get(f'{p}-dirty'), hour.get(f'{p}-residual')) for p in TAPERED + UNTAPERED + SECOND_PASS}
    pairs.update({f'I-Taper-10min at {t}': (p, ten['I', 'residual'].get(t)) for t, p in ten['I', 'dirty'].items()})
    pairs = {k: p for k, p in pairs.items() if all(p)}

    def measure(name):
        try:
            return clean_excess(*pairs[name], LOWEST_UNTAPERED if name in UNTAPERED else LOWEST)
        except Exception as e:                           # whatever a broken file makes astropy or numpy raise
            return e
    with concurrent.futures.ThreadPoolExecutor(THREADS) as pool:
        excess = dict(zip(pairs, pool.map(measure, pairs)))
    for name, x in excess.items():
        if isinstance(x, Exception):
            if any(os.path.basename(p) in q for p in pairs[name] for q in problems.files):
                continue                                 # the file is broken, and named
            problems.files.append(f'{name}: dirty image and residual cannot be compared ({type(x).__name__}: {str(x)[:80]})')
        elif not x <= CLEAN_EXCESS:
            problems.diverged(name, f'{name}: the CLEAN left {x:.1f} times what the dirty image had at one place (limit {CLEAN_EXCESS:g}): it diverged')
    return {'images': cleans, 'recipe': steps, 'large_scale_step_left_out': left_out, **large_scale_record(recipe), 'excess_measured_here': {k: round(x, 3) for k, x in excess.items() if not isinstance(x, Exception)}}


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
            product = re.sub('^NSNAP of |-(dirty|image|model|psf|residual)$', '', what)
            problems.images.append((product, f'the engine counts {got} ({what}), its files and the plan give {want} of {len(planned)} planned sets'))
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
                      ('leakage_table', (plan['tables'].get('leakage') or {}).get('path')), ('unknown_gains', engine_settings.UNKNOWN_GAINS),
                      ('chanbin', plan['sets']['chanbin'])):
        same(key, prov.get(key), want)
    imager = ((prov.get('software') or {}).get('imager') or {}).get('source_git') or {}      # ttcalx_version is the peel's checkout
    same('imager', (imager.get('commit'), imager.get('uncommitted_files') or []), (eng['ttcalx_commit'], []))
    same('checksums of the tables after the run', run_record.get('tables_after'),
         {os.path.basename(t['path']): t['sha256'] for t in plan['tables'].values()})
    antennas = set(map(int, re.findall(r'\d+', str(prov.get('bad_antennas'))))) ^ set(plan['antennas']['bad_correlator_numbers'])
    if antennas:
        problems.records.append(f"bad antennas in the engine's list or the plan's only: {some(antennas)}")
    same('antennas left out of Stokes V', (prov.get('imaging') or {}).get('v_exclude_antennas') or [], plan['stokes_v_without']['correlator_numbers'])
    for key, want in dict(engine_settings.SWITCHED_OFF['peel'], **eng['peel']).items():
        same(f'peel.{key}', peel.get(key) or False, want or False)               # the engine leaves out what is off
    same('highest noise of a set in the hour images, times the median', ((prov.get('hour') or {}).get('qa') or {}).get('max_over_median'),
         engine_settings.MAX_NOISE_OVER_MEDIAN)
    # Two options of the engine and the imager that were tested and stay off: a weight by the number of raw channels in each averaged one,
    # and gridding that repeats bit for bit (a quarter more imaging time).
    same('sample_weights', prov.get('sample_weights') or 'row', 'row')
    same('TTCALX_NUFFT_EXACT', ((prov.get('imaging') or {}).get('gpu_env') or {}).get('TTCALX_NUFFT_EXACT'), None)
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


# ---- the frequencies of an image -------------------------------------------------------------------------------------------
def open_kept(ms, sets, lines, limit, short):
    """What is wrong with the visibilities of the Measurement Set ms: a list of texts. sets: {stamp: its record}, lines: {stamp: the
    engine's counts of an imaged set}. Baselines shorter than limit [m] are kept but not imaged: short gets {imaged set: its unflagged
    cross-correlations per channel on them}"""
    from casacore import tables as ct                                                    # ordinary reads: no file is mapped into memory
    found, stamps = [], sorted(sets)
    with ct.table(f'{ms}::POLARIZATION', ack=False) as t:
        corr = [int(c) for c in t.getcell('CORR_TYPE', 0)]
    with ct.table(f'{ms}::SPECTRAL_WINDOW', ack=False) as t:
        freqs = t.getcell('CHAN_FREQ', 0)
    with ct.table(f'{ms}::FIELD', ack=False) as t:
        fields = [name[:15] for name in t.getcol('NAME')]
    if corr != CORRELATIONS or fields != stamps:
        return [f'correlations {corr}, {len(fields)} fields of {len(stamps)} sets']
    other = [s for s, r in lines.items() if len(freqs) != len(r['freqs_hz']) or np.abs(freqs - r['freqs_hz']).max() > 1]
    if other:
        return [f'other channels than in the images of {some(other)}']
    wrong, no_data = [], []
    with ct.table(ms, ack=False) as t:
        if t.nrows() != sum(r['rows'] for r in sets.values()):
            return [f"{t.nrows()} rows, {sum(r['rows'] for r in sets.values())} in its record"]
        for i, stamp in enumerate(stamps):
            at, n = sets[stamp]['first_row'], sets[stamp]['rows']
            if not (t.getcol('FIELD_ID', at, n) == i).all():
                found.append(f'{stamp}: not in the rows of its record')
                continue
            if stamp not in lines and i not in (0, len(stamps) // 2, len(stamps) - 1):
                continue
            use = ~t.getcol('FLAG', at, n)
            cross = t.getcol('ANTENNA1', at, n) != t.getcol('ANTENNA2', at, n)
            both = use[:, :, 0] & use[:, :, 3]
            if stamp in lines:
                if np.count_nonzero(both[cross], axis=0).tolist() != lines[stamp]['unflagged']:
                    wrong.append(stamp)
                else:
                    short[stamp] = np.count_nonzero(both[cross & (np.linalg.norm(t.getcol('UVW', at, n), axis=1) < limit)], axis=0)
            if i in (0, len(stamps) // 2, len(stamps) - 1):
                data = t.getcol('DATA', at, n)[use]
                if not np.isfinite(data).all() or (data == 0).any():
                    no_data.append(stamp)
    return found + ([f'{len(wrong)} sets with other flags than their images: {some(wrong)}'] if wrong else []) + \
        ([f'unflagged data that are zero or no numbers in {some(no_data)}'] if no_data else [])


def check_kept(plan, prov, folder, imaged, short, problems):
    """The kept hour against its record, the plan and the images; returns its entry for COMPLETED.json. An hour whose kept visibilities
    are at fault is made again, like one with a broken image."""
    state = (prov.get('kept_hour') or {}).get('state')
    if state != 'stored':
        problems.records.append(f'the hour\'s visibilities were not kept ({state})')
        return None
    ms = os.path.join(folder, KEPT, str(prov['kept_hour'].get('ms')))
    try:
        with open(f'{ms[:-3]}.json') as f:
            record = json.load(f)
        want = {f['name']: f['bytes'] for f in record['files']}
        have = {os.path.relpath(os.path.join(d, n), ms): os.path.getsize(os.path.join(d, n)) for d, _, names in os.walk(ms) for n in names
                if n != 'table.lock'}                                                     # casacore's own, made where a table is opened
        if have != want:
            raise ValueError(f'{some({n for n, _ in have.items() ^ want.items()})}: not as the engine recorded its files')
        if sorted(os.listdir(os.path.dirname(ms))) != sorted([os.path.basename(ms), os.path.basename(ms)[:-3] + '.json']):
            raise ValueError(f'{some(os.listdir(os.path.dirname(ms)))}: more than one hour and its record')
        sets, planned = {r['stem'][:15]: r for r in record['sets']}, {os.path.basename(f)[:15] for f in plan['sets']['files']}
        for what, stamps in (('imaged sets are not in it', imaged - set(sets)), ('of its sets are not in the plan', set(sets) - planned)):
            if stamps:
                raise ValueError(f'{len(stamps)} {what}: {some(stamps)}')
        with open(os.path.join(folder, 'QA', CHANNELS)) as f:
            lines = {r['stem'][:15]: r for r in map(json.loads, filter(str.strip, f))}
        found = open_kept(ms, sets, {s: lines[s] for s in imaged}, engine_settings.MIN_BASELINE_M.get(plan['subband'], 0), short)
        if found:
            raise ValueError('; '.join(found))
        return {'ms': os.path.join(KEPT, os.path.basename(ms)), 'sets': len(sets), 'files': len(want), 'bytes': sum(want.values()),
                'sample_count': record['sample_count']}
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as e:                  # RuntimeError: casacore's
        problems.files.append(f'the kept hour: {type(e).__name__}: {e}')


def channel_cards(freqs, width, count):
    """The cards of the channels that an image has data in; count: its unflagged visibilities per channel"""
    used = freqs[count > 0]
    return [('FREQLO', round(used.min() - width / 2, 1), '[Hz] lower edge of the lowest channel with data'),
            ('FREQHI', round(used.max() + width / 2, 1), '[Hz] upper edge of the highest channel with data'),
            ('FREQEFF', round(float(np.average(freqs, weights=count)), 1), '[Hz] mean channel, weighted by unflagged data'),
            ('NCHANUSE', len(used), 'number of channels with data')]


def band_cards(plan, folder, summary, every, short, problems):
    """{image: its cards of the frequencies with data}, from the engine's counts of every set. The sets of a 10-minute image are the
    imager's: a sixth of the hour's sets in the order of time, less those that it left out of the hour's images. The antennas that stay
    out of Stokes V are counted in both Stokes. A set with data where the bandpass table has no gain is a fault. short: open_kept's counts
    on the baselines that the imager leaves out, which the engine counted too; None where the kept hour is at fault, which is a problem of
    its own."""
    try:
        with open(os.path.join(folder, 'QA', CHANNELS)) as f:
            sets = {r['stem'][:15]: r for r in map(json.loads, filter(str.strip, f))}                     # the last line of a set holds
        loaded, out = [r['stem'][:15] for r in summary['qa']], set(summary['rejected'])
        freqs, width = sets[loaded[0]]['freqs_hz'], sets[loaded[0]]['width_hz']
        if any((r['freqs_hz'], r['width_hz']) != (freqs, width) for r in sets.values()):
            raise ValueError('the sets have different channels')
        for s, left_out in (short or {}).items():
            sets[s]['unflagged'] = (np.array(sets[s]['unflagged']) - left_out).tolist()
        unknown = plan['subband'] in engine_settings.MIN_BASELINE_M and short is None
        lost, n = set(plan['tables']['bandpass']['channels_without_gain']), plan['sets']['chanbin']
        if len(freqs) * n != plan['sets']['channels']:
            raise ValueError(f"{len(freqs)} channels of {n} each, the sets of the plan have {plan['sets']['channels']}")
        empty = [c for c in range(len(freqs)) if lost.issuperset(range(c * n, c * n + n))]
        wrong = sorted(s for s, r in sets.items() if any(r['unflagged'][c] for c in empty))
        if wrong:
            problems.records.append(f'channels: {len(wrong)} sets have data in channels without a bandpass gain ({some(empty, 48)} of '
                                    f'{len(freqs)}): {some(wrong)}')
        ends = [k * len(loaded) // TEN_MINUTE_IMAGES for k in range(TEN_MINUTE_IMAGES + 1)]
        ten = [np.sum([sets[s]['unflagged'] for s in loaded[a:b] if loaded.index(s) not in out], axis=0) for a, b in zip(ends, ends[1:])]
        for what, count, r in [(f'10-minute image {k + 1}', ten[k], r) for k, r in enumerate(summary['products']['I-Taper-10min'])] + \
                              [('hour', sum(ten), r) for r in summary['products']['I-Deep-Taper-Robust-0']]:
            if count.sum() != r['npts'] and not unknown:
                problems.records.append(f"channels: {count.sum()} unflagged visibilities in the sets of the {what}, the imager took {r['npts']}")
        stamps, cards = [re.search(STAMP, os.path.basename(p))['stamp'] for p in every], {}
        where = [os.path.basename(os.path.dirname(p)) for p in every]
        times = sorted({s for s, w in zip(stamps, where) if w == '10min'})
        for path, stamp, w in zip(every, stamps, where):
            count = np.array(sets[stamp]['unflagged']) if w.startswith('snapshots') else ten[times.index(stamp)] if w == '10min' else sum(ten)
            cards[path] = channel_cards(np.array(freqs), width, count)
        return cards
    except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
        problems.records.append(f"the engine's counts per channel cannot be used: {type(e).__name__}: {e}")


def add_measured_scale(subband, recipe, hour, cards, problems):
    """Adds to the cards of the recipe's untapered and diffuse images the size up to which the hour's data measured them. An image from
    before a large-scale step that diverged does not get it."""
    sizes = engine_settings.MEASURED_SCALE_DEG
    if sizes is None or not cards or not recipe:
        return
    if subband not in sizes:
        return problems.records.append(f'{subband}: no size up to which its untapered and diffuse images are measured (MEASURED_SCALE_DEG)')
    for name in UNTAPERED + DIFFUSE:
        path = hour.get(f'{name}-image')
        if path and not large_scale_step.without(path):
            cards[path] = cards[path] + [(measured_scale.CARD, float(sizes[subband]), measured_scale.COMMENT)]


# ---- a passed attempt ----------------------------------------------------------------------------------------------------
def write_cards(paths, flagger, engine, xy, bands):
    """The cards of AOFlagger's strategy, of the engine's two versions, of the X-Y calibration and of the frequencies with data, on every
    image; read again afterwards. bands: {image: its cards of the frequencies}"""
    from astropy.io import fits
    cards = aoflagger_step.header_cards('; '.join(f'{k}={v}' for k, v in flagger.items())) + [
        ('GSIVER', engine['gsi_commit'] or engine['name'], 'commit of the engine'),
        ('TTCXVER', engine['ttcalx_commit'] or engine['name'], 'commit of TTCalX'),
        ('XYCURVE', xy['curve'], 'curve behind the X-Y phase table'),
        ('LEAKCOR', xy['leakage_corrected'], 'leakage into XY and YX corrected')]

    def one(path):
        """Writes the image's cards; returns what is wrong when they are read again"""
        aoflagger_step.stamp([path], cards + bands[path], workers=1)
        with fits.open(path, memmap=False, disable_image_compression=True) as h:
            header = h[-1 if path.endswith(('.fz', '.fs')) else 0].header
            return fits_cut_short(path) or [k for k, v, _ in cards + bands[path] if header.get(k) != v]
    with aoflagger_step.compressed_as_tables(), concurrent.futures.ThreadPoolExecutor(THREADS) as pool:
        bad = [f'{os.path.basename(p)}: {why}' for p, why in zip(paths, pool.map(one, paths)) if why]
    if bad:
        raise AttemptFailed(f'{len(bad)} images do not hold their header cards: {some(bad)}')


def file_diffuse(made):
    """Moves the second tapered pass, the diffuse images and the compact model from I/deep into I/diffuse; returns {path the engine gave
    it: its path now} of all that are there, also of those that an interrupted gate moved."""
    deep, diffuse = (os.path.join(made, 'I', d) for d in ('deep', 'diffuse'))
    for n in filter(IN_DIFFUSE.match, sorted(os.listdir(deep))):
        os.makedirs(diffuse, exist_ok=True)
        os.rename(os.path.join(deep, n), os.path.join(diffuse, n))
    return {os.path.join(deep, n): os.path.join(diffuse, n) for n in (os.listdir(diffuse) if os.path.isdir(diffuse) else [])}


def in_archive(record, made, archive, moved):
    """The engine's record with the paths of its products, which lie in the folder made, as they are in the archive."""
    if isinstance(record, dict):
        return {k: v if k == 'cmd' else in_archive(v, made, archive, moved) for k, v in record.items()}
    if isinstance(record, list):
        return [in_archive(v, made, archive, moved) for v in record]
    record = moved.get(record, record) if isinstance(record, str) else record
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


def refused_before(made):
    """The products that a gate refused which was interrupted before it published the attempt: its COMPLETED.json is there already"""
    try:
        with open(os.path.join(made, exclusions.COMPLETED_RECORD)) as f:
            return dict(json.load(f).get('gate_refused') or {})
    except FileNotFoundError:
        return {}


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
        summary, refused = imager_record(made, plan, problems)
        problems.recipe, problems.products = refused is not None, refused_before(made)
        every, hour, ten, imaged, in_header = check_images(made, plan, refused, problems)
        counts = check_counts(plan, prov, made, imaged, in_header, problems)
        flagger, peeled = check_records(plan, prov, made, run_record, imaged, problems)
        solutions = check_solutions(plan, prov, made, imaged, problems)
        cleans = check_cleans(plan, summary, hour, ten, problems)
        short = {}
        kept = check_kept(plan, prov, made, imaged, short, problems)
        bands = band_cards(plan, made, summary, every, None if kept is None else short, problems)
        add_measured_scale(plan['subband'], summary.get('recipe'), hour, bands, problems)
        if problems.refuse():
            return problems.refuse()
        out = set(problems.products) | ({COMPACT_MODEL} if without_diffuse(refused or {}, problems.products) else set())
        leave = [p for p in every if product_of(p) in out]
        every, hour = [p for p in every if p not in leave], {k: p for k, p in hour.items() if p not in leave}
        logger.info(f"{plan['subband']}: passed: {len(every)} images, {counts['imaged']} of {counts['planned']} planned sets imaged, "
                    f"{len(counts['skipped'])} skipped, {len(counts['failed'])} failed")
        for who, those in (("the imager's recipe", refused or {}), ('the gate', problems.products)):
            for p, why in those.items():
                logger.warning(f"{plan['subband']}: {who} refused {p}: {why}")
        if dry_run and holds_products(archive):
            logger.info(f'the products that are in {archive} would go into a quarantine Run')
        if not dry_run:
            moved = file_diffuse(made)
            every, hour = [moved.get(p, p) for p in every], {k: moved.get(p, p) for k, p in hour.items()}
            write_cards(every, flagger, plan['engine'], plan['xy_calibration'], {moved.get(p, p): c for p, c in bands.items()})
            atomic_write_json(os.path.join(made, 'provenance.json'), in_archive(prov, made, archive, moved))
            if plan['subband'] in engine_settings.MIN_BASELINE_M:               # for who images the kept hour again
                kept['not_imaged'] = {'baselines_shorter_than_m': engine_settings.MIN_BASELINE_M[plan['subband']],
                                      'unflagged_visibilities': int(sum(n.sum() for n in short.values()))}
                of_hour = f"{os.path.join(made, kept['ms'])[:-3]}.json"
                with open(of_hour) as f:
                    atomic_write_json(of_hour, dict(json.load(f), not_imaged=kept['not_imaged']))

            def checksums(paths):
                return {os.path.basename(p): {'bytes': os.path.getsize(p), 'sha256': jupiter_flag_qa.sha256(p)} for p in paths}
            passed = dict(record, stage='engine gate', host=socket.gethostname(), slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                          time_utc=engine_step._now(), engine=plan['engine'], xy_calibration=plan['xy_calibration'], sets=counts,
                          aoflagger_flags=flagger, peeled_sources=peeled,
                          images={'files': len(every), 'bytes': sum(map(os.path.getsize, every))}, cleans=cleans,
                          recipe_refused=dict(problems.products, **refused) if problems.recipe else None,
                          gate_refused=problems.products, kept_hour=kept,
                          hour_images=checksums(p for k, p in hour.items() if k.endswith(('-dirty', '-psf'))),
                          peeling_solutions=checksums(solutions))
            for which, r in ((exclusions.ATTEMPT_RECORD, record), (exclusions.COMPLETED_RECORD, passed)):
                _, failed = exclusions.write_refusal_record([made], r, name=which)
                if failed:
                    raise AttemptFailed(f'{which} not written: {failed}')
            for p in leave:                                  # after the record that names them: an interrupted gate can be run again
                os.remove(moved.get(p, p))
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
