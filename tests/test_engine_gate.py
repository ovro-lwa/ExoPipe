#!/usr/bin/env python3
"""The engine gate (exopipe/phase1/engine_gate.py; design STEP5B_GPU_PHASE1_DESIGN_20261130.md R4, approved 2026-12-27). No GPU
and no real engine: the stand-in engine delivers a small band-hour (12 sets, 16 x 16 pixels) under the engine's own names, then one
thing is broken at a time.

1. A sound attempt becomes the archive's band-hour: every image unchanged but for its header cards, both records, the attempt gone.
2. Files: cut, blank, zero, another grid, missing, twice, a wrong time, one Stokes only: refused by name, tried again (kind 'error').
3. Counts: a lost set, a set that was skipped and imaged, the engine's own numbers, too few sets: refused for good (kind 'gate').
4. Records: every value of provenance.json that the plan decides, each flag before the peel, the tables, the peel count.
5. No judgment (exit 1, nothing written): no attempt, one that runs, one that failed, one made for another plan.
6. Products of an earlier attempt go into a quarantine Run with a checksum manifest; only ended attempts of this band-hour are removed.
7. Peeling solutions: missing, damaged, not named by the engine, of other sets than the images.
8. The kept hour: broken files, another content than the images', or none at all: refused.
9. A dry run changes nothing. A gate that is interrupted can be run again. The stand-in's images never enter the production archive.
"""
import collections
import csv
import datetime
import fcntl
import glob
import hashlib
import json
import os
import re
import shutil
import sys

import casacore.tables as casacore
import numpy as np
import pytest
from astropy.io import fits
from astropy.io.fits.hdu import compressed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_engine_step import REFUSED, SB, Bench, tree                             # noqa: E402
from test_night_plan import DATE, LST, RUN                                       # noqa: E402
from exopipe.common import exclusions, xy_curve                                  # noqa: E402
from exopipe.phase1 import aoflagger_step, engine_gate as EG, engine_settings as ES, engine_step as EN, jupiter_flag_qa   # noqa: E402
from exopipe.phase1.engine_standin import standin                                # noqa: E402
from exopipe.phase3.config import CFG                                            # noqa: E402

N, SIDE, SCALE = 12, 16, 0.049
BAND = xy_curve.BAND_CARDS
COMMITS = {'GSIVER': 'standin', 'TTCXVER': 'standin', 'XYCURVE': 'fixed', 'LEAKCOR': False}


def write_image(path, date_obs, n=None, value=None, side=SIDE, scale=SCALE):
    data = np.random.default_rng(len(path)).normal(size=(side, side)).astype('f4') if value is None else np.full((side, side), value, 'f4')
    header = fits.Header({'CDELT2': scale, 'BMAJ': 2 * scale, 'DATE-OBS': date_obs})
    if n is not None:
        header['NSNAP'] = n
    if '-image' in os.path.basename(path) and ES.MIN_BASELINE_M.get(SB):
        header['BLMIN'] = float(ES.MIN_BASELINE_M[SB])                           # as the pinned imager with the setting in use
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if path.endswith('.fz'):
        whole = fits.PrimaryHDU(data, header).header                              # as fpack: the table of what was a primary image
        fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(data, whole)]).writeto(path, overwrite=True)
        with fits.open(path, mode='update', disable_image_compression=True) as h:
            h[1].header.set('ZSIMPLE', True)
    else:
        fits.writeto(path, data[None, None], header, overwrite=True)


def write_solutions(folder, stamps):
    """The merged file of the peel's pass, as the engine names it"""
    os.makedirs(folder, exist_ok=True)
    for stage in ('sky',):
        np.savez_compressed(f'{folder}/{SB}_{DATE}_{LST}_{stage}.npz', gains=np.random.default_rng(1).normal(size=(4, 8, len(stamps))),
                            ms_names=np.array([f'{s}_{SB}_avg.ms' for s in stamps]))


def edit_json(path, change):
    with open(path) as f:
        d = json.load(f)
    change(d)
    with open(path, 'w') as f:
        json.dump(d, f)


class GateBench(Bench):
    built = None

    def __init__(self, tmp_path, monkeypatch):
        super().__init__(tmp_path, monkeypatch)
        monkeypatch.setattr(ES, 'SETS_PER_HOUR', N)
        monkeypatch.setitem(EG.GRID, SB, (SIDE - 1, SCALE))
        if not jupiter_flag_qa._funpack():                                       # not on every machine; the gate itself needs it
            def load(path):
                with fits.open(path, memmap=False) as h:
                    return np.squeeze(h[-1].data), h[-1].header.copy()
            monkeypatch.setattr(jupiter_flag_qa, 'load_image', load)
        shutil.rmtree(self.source)
        self.files = self.sets(SB, N)
        times = [datetime.datetime.strptime(os.path.basename(f)[:15], '%Y%m%d_%H%M%S') for f in self.files]
        self.stamps, middle = [f'{t:%Y%m%d_%H%M%S}' for t in times], f'{times[N // 2]:%Y%m%d_%H%M%S}'
        if not GateBench.built:                                                  # the images are made once, then copied
            self.make_images(times, middle)
            GateBench.built = self.source
        else:
            shutil.copytree(GateBench.built, self.source)
        self.plan((SB,))

    def make_images(self, times, middle):
        for t, s in zip(times, self.stamps):
            for where, what in (('snapshots', 'Pilot'), ('snapshots_clean', 'Clean')):
                write_image(f'{self.source}/{where}/{SB}-{what}-Snapshot-{s}-image.fits.fz', f'{t:%Y-%m-%dT%H:%M:%S}.1')
        first = f'{times[0]:%Y-%m-%dT%H:%M:%S}.1'
        for kind in EG.KINDS + ('model',):
            value = 0.0 if kind == 'model' else None                             # a CLEAN that found nothing
            for p in EG.DEEP + EG.SECOND_PASS + EG.DIFFUSE:
                write_image(f'{self.source}/I/deep/{SB}-{p}-{kind}-{middle}.fits', first, N, value)
            for s in self.stamps[::2]:
                write_image(f'{self.source}/I/10min/{SB}-I-Taper-10min-{s}-{kind}.fits', first, 2, value)
        write_image(f'{self.source}/I/deep/{SB}-{EG.COMPACT_MODEL}-{middle}.fits', first, N)
        write_image(f'{self.source}/V/deep/{SB}-V-Taper-Deep-image-{middle}.fits', first, N)
        for s in self.stamps[::2]:
            write_image(f'{self.source}/V/10min/{SB}-V-Taper-10min-{s}-image.fits', first, 2)
        write_solutions(f'{self.source}/peeling_solutions', self.stamps)
        os.makedirs(f'{self.source}/QA')
        with open(f'{self.source}/QA/snapshot_qa.csv', 'w') as f:
            f.write('rms')

    def made(self):
        """The products' folder of the last attempt"""
        return os.path.join(self.attempt()[0], LST, DATE, RUN, SB)

    def there(self, name):
        got = glob.glob(os.path.join(self.made(), name))
        assert got, name
        return sorted(got)[0]

    def gate(self, *extra):
        return EG.main(['--night', self.night(), '--subband', SB, '--out', self.images] + list(extra))

    def attempts(self):
        folder = os.path.join(self.images, EN.ATTEMPTS_DIR, LST, DATE, RUN, SB)
        return sorted(set(os.listdir(folder)) - {'.lock'}) if os.path.isdir(folder) else []

    def provenance(self, change):
        edit_json(os.path.join(self.made(), 'provenance.json'), change)


@pytest.fixture
def bench(tmp_path, monkeypatch):
    b = GateBench(tmp_path, monkeypatch)
    assert b.run() == 0
    return b


def test_the_engine_step_calls_the_gate(bench):
    """--gate: one command from the plan to the archive, or to the gate's refusal; without an engine that ended well, no gate"""
    assert bench.run('--gate') == 0
    done = bench.archive('COMPLETED.json')
    assert done['attempt_id'] == bench.archive('ATTEMPT.json')['attempt_id'] and bench.attempts() == []
    bench.source = shutil.copytree(bench.source, os.path.join(bench.tmp, 'less', *bench.source.split(os.sep)[-4:]))
    os.remove(glob.glob(f'{bench.source}/V/deep/*')[0])
    assert bench.run('--gate') == REFUSED and bench.archive('REFUSED.json')['step'] == 'engine gate'
    bench.fake('sys.exit(1)')
    assert bench.run('--gate') == 1


def test_a_sound_attempt_becomes_the_archive_s(bench):
    bench.provenance(lambda p: p['peeled_sources']['per_snapshot'].update({'sky:Cas A': {'selected': 12, 'subtracted': 11}}))
    before, name = tree(bench.made()), os.path.basename(bench.attempt()[0])
    made = {k: v for k, v in before.items() if '.fits' in k}
    assert bench.gate() == 0
    archive = os.path.join(bench.images, LST, DATE, RUN, SB)
    got = tree(archive)
    hour = {k: got.pop(k) for k in list(got) if k.startswith('kept_hour/')}
    hour = {k: v for k, v in hour.items() if not k.endswith('/table.lock')}         # casacore's, made where a table is opened
    images = sorted(k for k in got if '.fits' in k)
    moved = {k.replace('/deep/', '/diffuse/') if EG.IN_DIFFUSE.match(os.path.basename(k)) else k: k for k in made}
    assert images == sorted(moved) and len(images) == 2 * N + 9 * 5 + 1 + 6 * 5 + 1 + 6 and sum('/diffuse/' in k for k in images) == 5 * 5 + 1
    assert set(got) - set(images) == {'ATTEMPT.json', 'COMPLETED.json', 'engine/config/cluster.yaml', 'engine/config/pipeline.yaml',
                                              'engine/config/plan.json', 'engine/config/subbands.yaml', 'engine/engine.log',
                                              'engine/engine_run.json', 'engine/manifest.txt', 'QA/snapshot_qa.csv', f'QA/{SB}-summary.json', 'QA/.v3_channels.jsonl',
                                              'provenance.json'} | {f'peeling_solutions/{SB}_{DATE}_{LST}_{p}.npz' for p in ('sky',)}
    want = dict(COMMITS, AOFSTRAT=os.path.basename(aoflagger_step.STRATEGY_FILE), AOFSHA=aoflagger_step.STRATEGY_SHA256,
                AOFVER='none (stand-in)', AOFCOL='CORRECTED_DATA')
    for k in images:
        with fits.open(os.path.join(archive, k), memmap=False, disable_image_compression=True) as h, \
                fits.open(os.path.join(bench.source, moved[k]), memmap=False, disable_image_compression=True) as old:
            i = -1 if k.endswith('.fz') else 0
            assert {c: h[i].header[c] for c in want} == want and len(got[k]) - len(made[moved[k]]) in (0, 2880)      # a full header gets a block
            assert h[i].data.tobytes() == old[i].data.tobytes()
            assert [str(c) for c in h[i].header.cards if c[0] not in want and c[0] not in BAND + ('MEASSCL',)] == [str(c) for c in old[i].header.cards]
    done = bench.archive('COMPLETED.json')
    assert hour == {k: v for k, v in before.items() if k.startswith('kept_hour/') and not k.endswith('/table.lock')}
    ms = f'kept_hour/{bench.stamps[0]}_{SB}_hour.ms'
    assert done['kept_hour'] == {'ms': ms, 'sets': N, 'files': len(hour) - 1, 'bytes': sum(len(v) for k, v in hour.items() if k.startswith(ms)),
                                 'sample_count': False}
    assert done['attempt_id'] == bench.archive('ATTEMPT.json')['attempt_id'] == name and done['stage'] == 'engine gate'
    assert done['sets'] == {'planned': N, 'expected': N, 'imaged': N, 'skipped': {}, 'failed': {}, 'left_out_of_hour_images': 0}
    assert done['peeled_sources']['sky:Cas A'] == {'selected': 12, 'subtracted': 11}
    assert len(done['hour_images']) == 18 and all('dirty' in k or 'psf' in k for k in done['hour_images'])
    for k, v in done['hour_images'].items():
        path = glob.glob(os.path.join(archive, 'I', 'd*', glob.escape(k)))[0]
        assert v == {'bytes': os.path.getsize(path), 'sha256': jupiter_flag_qa.sha256(path)}
    solutions = [os.path.join(archive, 'peeling_solutions', f'{SB}_{DATE}_{LST}_{p}.npz') for p in ('sky',)]
    assert done['peeling_solutions'] == {os.path.basename(p): {'bytes': os.path.getsize(p), 'sha256': jupiter_flag_qa.sha256(p)} for p in solutions}
    prov = bench.archive('provenance.json')                                      # its paths are the archive's; the command is as it ran
    assert prov['peeling_solutions'] == prov['hour']['peel_solutions'] == solutions
    assert sorted(prov['hour']['files']) == sorted(os.path.join(archive, k) for k in images if not k.startswith('snap'))
    assert done['recipe_refused'] == {} and len(done['cleans']['images']) == 8 and len(done['cleans']['excess_measured_here']) == 6 + 6
    assert prov['hour']['cmd'][-1].startswith(os.path.join(bench.images, EN.ATTEMPTS_DIR)) and prov['bp_table'].endswith('bp.tab')
    assert exclusions.phase1_incomplete_attempt(archive) is None and exclusions.phase1_refusal(archive) is None
    assert not os.path.exists(os.path.join(bench.images, EN.ATTEMPTS_DIR, LST, DATE, RUN, SB))


def summary(bench, change):
    edit_json(bench.there(f'QA/{SB}-summary.json'), change)


def refuse_products(bench, products, remove=True):
    """The recipe refused these products and made no file of them"""
    def change(d):
        for p in products:
            d['recipe']['products'].pop(p)
            d['recipe']['refused'][p] = 'CLEAN diverged with horizon masks of 10 and 15 deg'
    summary(bench, change)
    for p in products if remove else ():
        for f in glob.glob(os.path.join(bench.made(), 'I/deep', f'{SB}-{glob.escape(p)}-*')):
            os.remove(f)


@pytest.mark.parametrize('products', [EG.DIFFUSE, EG.OF_THE_RECIPE, ['I-Deep-Taper2-Robust-0'],
                                      ['I-Deep-NoTaper-Robust-0', 'I-Deep-Diffuse-Robust-0']])
def test_products_that_the_recipe_refused_may_be_missing(bench, products):
    refuse_products(bench, products)
    if set(EG.DIFFUSE) <= set(products):                                         # the compact model is made for the diffuse images only
        assert bench.gate() == REFUSED and f'1 files {EG.COMPACT_MODEL} in I/deep, not none' in bench.archive('REFUSED.json')['reason']
        os.remove(bench.there(f'I/deep/*{EG.COMPACT_MODEL}*'))
    assert bench.gate() == 0
    assert sorted(bench.archive('COMPLETED.json')['recipe_refused']) == sorted(products)


def test_every_product_of_the_recipe_is_made_or_refused(bench):
    """A file of a refused product, one that is missing without a word, and one that the record does not name"""
    refuse_products(bench, ['I-Deep-Taper2-Robust-0'], remove=False)
    os.remove(bench.there('I/deep/*Diffuse-Robust+0.75-image*'))
    summary(bench, lambda d: d['recipe']['products'].pop('I-Deep-NoTaper-Robust-0'))
    assert bench.gate() == REFUSED
    r = bench.archive('REFUSED.json')
    assert r['reason'].startswith('6 problems') and '1 files I-Deep-Taper2-Robust-0-image in I/deep, not none' in r['reason']
    assert '0 files I-Deep-Diffuse-Robust+0.75-image in I/deep, not one' in r['reason'] and 'not each of its products once' in r['reason']


def of(tag, k=0, **change):
    return lambda d: d['products'][tag][k].update(change)


@pytest.mark.parametrize('change, words', [
    (of('I-Deep-Taper-Robust-0.75', diverged=True, repeats=[{}, {}, {}]), 'the CLEAN of I-Deep-Taper-Robust-0.75 diverged (3 tries)'),
    (of('I-Taper-10min', 3, diverged=True), 'the CLEAN of I-Taper-10min-3 diverged'),
    (lambda d: d['products']['I-Taper-10min'].pop(), 'the imager records 5 CLEANs of I-Taper-10min, not 6'),
    (lambda d: d['products']['I-Deep-Taper-Robust-0'][0].pop('diverged'), "record of a CLEAN cannot be used: KeyError: 'diverged'"),
    (lambda d: d.pop('recipe'), 'the hour was imaged without the recipe, planned the other way'),
    (lambda d: d['recipe']['prior']['inputs'][0].update(sha256='0'), 'not from the files of the plan'),
    (lambda d: d['recipe']['prior']['inputs'].pop(), 'not from the files of the plan'),
    (lambda d: d['recipe'].pop('prior'), "the imager's record cannot be used: KeyError: 'prior'"),
    (lambda d: d['recipe'].pop('refused'), "the imager's record cannot be used: KeyError: 'refused'"),
])
def test_an_imager_s_record_that_refuses(bench, change, words):
    summary(bench, change)
    assert bench.gate() == REFUSED
    r = bench.archive('REFUSED.json')
    assert words in r['reason'] and r['kind'] == 'gate'


def test_no_record_of_the_imager(bench):
    os.remove(bench.there(f'QA/{SB}-summary.json'))
    assert bench.gate() == REFUSED and "the imager's record cannot be used: FileNotFoundError" in bench.archive('REFUSED.json')['reason']


def test_an_hour_imaged_with_a_recipe_that_was_not_planned(bench):
    bench.change_plan(lambda p: p.update(sky_prior=None))
    assert bench.run() == 0
    assert bench.gate() == REFUSED                                               # the source's images are those of a recipe
    assert '1 files I-Deep-Taper2-Robust-0-image in I/deep, not none' in bench.archive('REFUSED.json')['reason']
    for f in glob.glob(os.path.join(bench.made(), 'I/deep/*')):
        if EG.IN_DIFFUSE.match(os.path.basename(f)):
            os.remove(f)
    summary(bench, lambda d: d['products']['I-Deep-NoTaper-Robust-0'][0].update(diverged=True))      # without it, CLEANs of their own
    assert bench.gate() == REFUSED and 'the CLEAN of I-Deep-NoTaper-Robust-0 diverged' in bench.archive('REFUSED.json')['reason']
    summary(bench, lambda d: d['products']['I-Deep-NoTaper-Robust-0'][0].update(diverged=False))
    assert bench.gate() == 0 and bench.archive('COMPLETED.json')['recipe_refused'] is None


def test_cleans_that_stopped_or_reached_a_limit_are_accepted_and_recorded(bench):
    summary(bench, of('I-Taper-10min', 1, stopped=True, failed_at=[7, 9], local_excess=1.4, repeats=[{'mgain': 0.8}], residual_over_start=0.7,
                      nit_undone=5, majors=[{'phase': 1, 'peak': 9.0, 'sigma': 1.0}, {'phase': 2, 'peak': 0.44, 'sigma': 0.2}]))
    summary(bench, of('I-Deep-Taper-Robust-0', max_major_reached=True, niter_reached=True))
    first = dict(step='I-Deep-Taper-Robust-0.75, horizon mask 10 deg', ok=False, residual_over_dirty=2.5, diverged=True, stopped=False, niter_reached=False,
                 max_major_reached=False, local_excess=None, mgain=0.4, nmajor=3, nit=10, repeats=[], last_cycle={'phase': 2, 'peak': 3.0, 'sigma': 1.0})
    second = dict(first, step='I-Deep-Taper-Robust-0.75, horizon mask 15 deg', ok=True, diverged=False)
    summary(bench, lambda d: d['recipe']['gates'].extend([first, second, {'step': 'no CLEAN before it', 'ok': True}]))
    assert bench.gate() == 0
    cleans = bench.archive('COMPLETED.json')['cleans']
    assert cleans['images']['I-Taper-10min-1'] == {
        'diverged': False, 'stopped': True, 'niter_reached': False, 'max_major_reached': False, 'local_excess': 1.4, 'mgain': 0.8, 'nmajor': 1, 'nit': 0,
        'peak_left_over_noise': 2.2, 'nit_undone': 5, 'residual_over_start': 0.7, 'failed_at': [7, 9], 'repeats': [{'mgain': 0.8}]}
    assert cleans['images']['I-Deep-Taper-Robust-0']['max_major_reached'] is True
    assert [(s['ok'], s['diverged'], s['peak_left_over_noise']) for s in cleans['recipe']] == [(False, True, 3.0), (True, False, 3.0)]


def left_out(bench, tag, card=False, **record):
    """The large-scale step of tag diverged: the imager's record of it, and the card on the images that share its model"""
    summary(bench, lambda d: d['recipe'].update(large_scale={tag: dict({'local_excess': 6.5, 'used': False}, **record), 'I-Deep-NoTaper-Robust-0.75-x': {'used': True}}))
    for name in EG.DIFFUSE if 'Diffuse' in tag else EG.UNTAPERED:
        fits.setval(bench.there(f'I/deep/{SB}-{glob.escape(name)}-image*'), 'LSUSED', value=card)


@pytest.mark.parametrize('tag', ['I-Deep-NoTaper-Robust-0.75', 'I-Deep-Diffuse-Robust-0.75'])
def test_an_image_from_before_a_large_scale_step_that_diverged_is_accepted_and_recorded(bench, tag):
    left_out(bench, tag, local_excess_before=0.4)
    assert bench.gate() == 0
    assert bench.archive('COMPLETED.json')['cleans']['large_scale_step_left_out'] == {tag: [6.5, 0.4]}


@pytest.mark.parametrize('tag', ['I-Deep-NoTaper-Robust-0.75', 'I-Deep-Diffuse-Robust-0.75'])
@pytest.mark.parametrize('before', [3.0, 4.2, float('nan'), None])
def test_an_image_from_before_the_step_must_itself_be_sound(bench, tag, before):
    left_out(bench, tag, local_excess_before=before)
    family = EG.DIFFUSE if 'Diffuse' in tag else EG.UNTAPERED
    assert bench.gate() == 0 and gone(bench, family)
    why = bench.archive('COMPLETED.json')['recipe_refused']
    assert f'{tag}: its large-scale step diverged (6.5), and the image from before it has {before} times' in why[tag]
    assert all(why[p].startswith(f'made from the model of {tag}: ') for p in family if p != tag)


def gone(bench, products):
    """The archive holds every product of the recipe but these, which its record names; the compact model goes with the last diffuse image"""
    folder, done = os.path.join(bench.images, LST, DATE, RUN, SB), bench.archive('COMPLETED.json')
    there = {EG.product_of(p) for p in glob.glob(f'{folder}/I/d*/*.fits')}
    want = set(EG.TAPERED + EG.OF_THE_RECIPE) - set(products) | (set() if set(products) >= set(EG.DIFFUSE) else {EG.COMPACT_MODEL})
    files = sum(len(f) for d, _, f in os.walk(folder) if not d.endswith('peeling_solutions') for f in [[n for n in f if '.fits' in n]])
    return there == want and set(done['recipe_refused']) == set(done['gate_refused']) == set(products) and done['images']['files'] == files


@pytest.mark.parametrize('case, products', [
    ('I-Deep-Taper2-Robust-0.75', ['I-Deep-Taper2-Robust-0.75'] + EG.UNTAPERED + EG.DIFFUSE), ('I-Deep-Taper2-Robust-0', ['I-Deep-Taper2-Robust-0']),
    ('I-Deep-NoTaper-Robust-0.75', EG.UNTAPERED), ('I-Deep-NoTaper-Robust-0', ['I-Deep-NoTaper-Robust-0'])])
def test_a_diverged_product_of_the_recipe_goes_alone_with_those_made_from_its_model(bench, monkeypatch, case, products):
    """The searched images do not depend on them: the band-hour stays"""
    monkeypatch.setattr(EG, 'clean_excess', lambda d, r, lowest: 3.1 if f'-{case}-dirty' in d else 2.9)
    assert bench.gate('--dry_run') == 0 and len(glob.glob(os.path.join(bench.made(), f'I/deep/{SB}-{case}-*'))) == 5
    assert bench.gate() == 0 and gone(bench, products)
    assert f'{case}: the CLEAN left 3.1 times' in bench.archive('COMPLETED.json')['recipe_refused'][case]


@pytest.mark.parametrize('name', ['I-Deep-Taper-Robust-0', 'I-Deep-Taper-Robust-0.75'])
def test_a_diverged_first_pass_refuses_the_band_hour(bench, monkeypatch, name):
    monkeypatch.setattr(EG, 'clean_excess', lambda d, r, lowest: 3.1 if f'-{name}-dirty' in d else 2.9)
    assert bench.gate() == REFUSED and f'{name}: the CLEAN left 3.1 times' in bench.archive('REFUSED.json')['reason']


def test_without_the_recipe_a_diverged_untapered_image_refuses_the_band_hour(bench, monkeypatch):
    p = EG.Problems()
    p.diverged('I-Deep-NoTaper-Robust-0', 'x')
    assert p.records == ['x'] and not p.products


@pytest.mark.parametrize('cut_at', [0, 7])
def test_a_gate_interrupted_while_it_removed_a_product_can_be_run_again(bench, monkeypatch, cut_at):
    remove, n, left = os.remove, [], []

    def broken(path, *a, **k):
        if '-I-Deep-' in str(path):
            n.append(path)
            if len(n) > cut_at:
                raise OSError('no space')
        return remove(path, *a, **k)
    monkeypatch.setattr(EG, 'clean_excess', lambda d, r, lowest: 2.9)
    left_out(bench, 'I-Deep-Diffuse-Robust-0.75', local_excess_before=4.2)
    with monkeypatch.context() as m:
        m.setattr(os, 'remove', broken)
        assert bench.gate() == 1
    assert bench.gate() == 0 and gone(bench, EG.DIFFUSE) and len(n) == cut_at + 1


@pytest.mark.parametrize('constant, refused', [(-4499.0, []), (4501.0, EG.UNTAPERED + EG.DIFFUSE), (-4501.0, EG.UNTAPERED + EG.DIFFUSE), (float('nan'), EG.UNTAPERED + EG.DIFFUSE)])
def test_a_constant_sky_above_the_starting_map_takes_out_the_images_with_large_scales(bench, constant, refused):
    """The stand-in's map has 5000 K on average, its scale is 0.9"""
    summary(bench, lambda d: d['recipe']['prior_fit'].update(constant_K=constant))
    assert bench.gate() == 0 and gone(bench, refused)
    assert all('added a constant sky of' in why for why in bench.archive('COMPLETED.json')['recipe_refused'].values())


@pytest.mark.parametrize('change', [lambda r: r.pop('prior_fit'), lambda r: r['prior'].pop('mean_K')])
def test_a_fit_that_is_not_recorded_takes_out_the_images_with_large_scales(bench, change):
    summary(bench, lambda d: change(d['recipe']))
    assert bench.gate() == 0 and gone(bench, EG.UNTAPERED + EG.DIFFUSE)
    assert all('the fit of the starting map is not recorded' in why for why in bench.archive('COMPLETED.json')['gate_refused'].values())


def test_a_blank_image_of_a_diverged_clean_goes_alone(bench):
    path = bench.there(f'I/deep/{SB}-I-Deep-Diffuse-Robust-0-image*')
    with fits.open(path, mode='update') as h:
        h[0].data[...], h[0].header['CLDIVERG'] = np.nan, True
    assert bench.gate() == 0 and gone(bench, ['I-Deep-Diffuse-Robust-0'])


def test_without_an_image_with_large_scales_no_fit_is_expected(bench):
    refuse_products(bench, EG.UNTAPERED + EG.DIFFUSE)
    os.remove(bench.there(f'I/deep/{SB}-{EG.COMPACT_MODEL}-*'))
    summary(bench, lambda d: d['recipe'].pop('prior_fit'))
    assert bench.gate() == 0


@pytest.mark.parametrize('change, says', [(lambda d: d.update(sample_weights='count'), 'sample_weights'),
                                          (lambda d: d.setdefault('imaging', {}).setdefault('gpu_env', {}).update(TTCALX_NUFFT_EXACT='1'), 'TTCALX_NUFFT_EXACT')])
def test_an_option_that_stays_off_refuses_when_it_was_on(bench, change, says):
    bench.provenance(change)
    assert bench.gate() == REFUSED and says in bench.archive('REFUSED.json')['reason']


def test_the_record_holds_the_fit_of_the_starting_map_and_the_noise_of_the_step(bench):
    fit = {'scale': 0.88, 'constant_K': -1508.0}
    summary(bench, lambda d: d['recipe'].update(prior_fit=fit, large_scale={'I-Deep-NoTaper-Robust-0.75': {'used': True, 'sigma': 0.0287}}))
    assert bench.gate() == 0
    cleans = bench.archive('COMPLETED.json')['cleans']
    assert cleans['fit_of_the_starting_map'] == dict(fit, mean_K_of_the_map=5000.0) and cleans['noise_of_the_step'] == {'I-Deep-NoTaper-Robust-0.75': 0.0287}


def test_an_image_without_the_step_says_so_on_its_card(bench):
    left_out(bench, 'I-Deep-Diffuse-Robust-0.75', local_excess_before=0.4)
    fits.setval(bench.there(f'I/deep/{SB}-I-Deep-Diffuse-Robust+0.75-image*'), 'LSUSED', value=True)
    assert bench.gate() == REFUSED
    r = bench.archive('REFUSED.json')['reason']
    assert 'I-Deep-Diffuse-Robust+0.75: made without its large-scale step, and no card LSUSED = F says so' in r and 'Robust-0:' not in r


def test_the_limit_of_the_shortest_baselines_names_subbands():
    assert set(ES.MIN_BASELINE_M) <= set(EG.GRID)


def test_a_table_of_measured_sizes_names_every_subband_with_a_starting_map():
    assert ES.MEASURED_SCALE_DEG is None or set(ES.MEASURED_SCALE_DEG) == set(EG.GRID) - {'13MHz'}


@pytest.mark.parametrize('diverged', [False, True])
def test_the_size_up_to_which_an_image_is_measured(bench, monkeypatch, diverged):
    """On the untapered and diffuse images, and on no other; not on those from before a large-scale step that diverged"""
    monkeypatch.setattr(EG.engine_settings, 'MEASURED_SCALE_DEG', {SB: 10})
    if diverged:
        left_out(bench, 'I-Deep-Diffuse-Robust-0.75', local_excess_before=0.4)
    assert bench.gate() == 0
    archive = os.path.join(bench.images, LST, DATE, RUN, SB)
    sizes = {os.path.basename(p): fits.getheader(p).get('MEASSCL') for p in glob.glob(f'{archive}/I/*/*.fits') + glob.glob(f'{archive}/V/*/*.fits')}
    want = {f'{SB}-{p}-image-' for p in EG.UNTAPERED + (EG.DIFFUSE if not diverged else [])}
    assert {re.sub(r'\d{8}_\d{6}\.fits$', '', k) for k, v in sizes.items() if v is not None} == want and set(sizes.values()) == {None, 10.0}


def test_a_subband_without_a_measured_size_is_refused(bench, monkeypatch):
    monkeypatch.setattr(EG.engine_settings, 'MEASURED_SCALE_DEG', {'23MHz': 10})
    assert bench.gate() == REFUSED and 'no size up to which its untapered' in bench.archive('REFUSED.json')['reason']


IMAGES = {'10 s, I': 'snapshots_clean/*-image.fits.fz', '10 s, V': 'snapshots/*-image.fits.fz', '10 min, I': 'I/10min/*-image.fits',
          '10 min, V': 'V/10min/*-image.fits', '1 h, V': 'V/deep/*-image-*.fits', '1 h, tapered': f'I/deep/{SB}-I-Deep-Taper-Robust-0-image-*.fits',
          '1 h, untapered': f'I/deep/{SB}-I-Deep-NoTaper-Robust-0-image-*.fits'}


def card(path, meters):
    """BLMIN = meters on an image, None: no card"""
    ext = int(path.endswith('.fz'))
    with fits.open(path, mode='update') as h:
        h[ext].header.remove('BLMIN', ignore_missing=True)
        if meters:
            h[ext].header['BLMIN'] = float(meters)


@pytest.mark.parametrize('limit, other', [(None, 7), (7, None), (7, 6)])
def test_every_image_says_the_shortest_baseline_of_the_setting(bench, monkeypatch, limit, other):
    """One image of any kind, Stokes and duration with another limit, or without the card, refuses the band-hour"""
    monkeypatch.setattr(EG.engine_settings, 'MIN_BASELINE_M', {SB: limit} if limit else {'46MHz': 7})
    every = [p for p in glob.glob(f'{glob.escape(bench.source)}/**', recursive=True) if '-image' in os.path.basename(p)]
    for p in every:
        card(p, limit)
    with open(os.path.join(os.path.dirname(bench.night()), f'{SB}.json')) as f:
        plan = json.load(f)
    for what, pattern in IMAGES.items():
        one = sorted(glob.glob(os.path.join(glob.escape(bench.source), pattern)))[0]
        card(one, other)
        problems = EG.Problems()
        EG.check_images(bench.source, plan, {}, problems)
        says = [r for r in problems.records if 'BLMIN' in r]
        assert len(says) == 1 and says[0].startswith('1 images') and os.path.relpath(one, bench.source) in says[0], (what, problems.records)
        card(one, limit)
    problems = EG.Problems()
    EG.check_images(bench.source, plan, {}, problems)
    assert not [r for r in problems.records if 'BLMIN' in r]


def test_a_band_hour_with_the_wrong_shortest_baseline_is_refused(bench, monkeypatch):
    monkeypatch.setattr(EG.engine_settings, 'MIN_BASELINE_M', {SB: 5})
    assert bench.gate() == REFUSED and 'shorter than the setting for' in bench.archive('REFUSED.json')['reason']


@pytest.mark.parametrize('case', ['left out', 'imaged', 'imaged, a 10-second image missing', 'other flags'])
def test_the_samples_on_the_closest_antennas_are_counted_in_the_kept_hour(bench, monkeypatch, case):
    """The engine counts every baseline, the imager all but the one of 5 m, the kept hour has them all and says which are not in the images.
    Images made of every baseline are refused, whatever their cards say; a kept hour with other flags is one problem, not two."""
    monkeypatch.setattr(ES, 'MIN_BASELINE_M', {SB: 7})
    for path in glob.glob(f'{glob.escape(bench.source)}/**', recursive=True):
        if '-image' in os.path.basename(path):
            card(path, 7)
    assert bench.run() == 0
    every = [100 + i + c for i in range(N) for c in range(42)]                     # the stand-in's counts
    with open(bench.there(f'QA/{SB}-summary.json')) as f:
        assert json.load(f)['products']['I-Deep-Taper-Robust-0'][0]['npts'] == sum(every) - len(every)
    if case == 'imaged':
        summary(bench, lambda d: d['products']['I-Deep-Taper-Robust-0'][0].update(npts=sum(every)))
        assert bench.gate() == REFUSED
        reason = bench.archive('REFUSED.json')['reason']
        assert reason.startswith('1 problems: channels: ') and f'{sum(every) - len(every)} unflagged visibilities in the sets of the hour' in reason
        return
    if case == 'imaged, a 10-second image missing':                                # the count is compared with this fault, too
        stamp = re.search(EG.STAMP, os.path.basename(bench.there('snapshots/*')))['stamp']
        both = glob.glob(f'{glob.escape(bench.made())}/snapshots*/*{stamp}*')
        assert len(both) == 2
        for path in both:
            os.remove(path)
        summary(bench, lambda d: d['products']['I-Deep-Taper-Robust-0'][0].update(npts=sum(every)))
        assert bench.gate() == REFUSED and 'unflagged visibilities in the sets of the hour' in bench.archive('REFUSED.json')['reason']
        return
    if case == 'other flags':
        in_ms(bench, one((0, 7, 0), True), column='FLAG', row=5 * ROWS + 1)
        assert bench.gate() == REFUSED
        r = bench.archive('REFUSED.json')
        assert r['reason'].startswith('1 problems: the kept hour: ') and r['kind'] == 'error', r['reason']
        return
    assert bench.gate('--dry_run') == 0 and bench.gate() == 0, bench.archive('REFUSED.json')
    kept = bench.archive('COMPLETED.json')['kept_hour']
    assert kept['not_imaged'] == {'baselines_shorter_than_m': 7, 'unflagged_visibilities': len(every)}
    with open(os.path.join(bench.images, LST, DATE, RUN, SB, kept['ms'])[:-3] + '.json') as f:
        record = json.load(f)
    assert record['not_imaged'] == kept['not_imaged'] and len(record['sets']) == N


@pytest.mark.parametrize('name, products', [('NoTaper-Robust-0.75-model', EG.UNTAPERED), ('Diffuse-Robust-0-image', ['I-Deep-Diffuse-Robust-0'])])
def test_the_card_of_a_diverged_clean_of_the_recipe_refuses_its_product(bench, name, products):
    fits.setval(bench.there(f'I/deep/*{name}*'), 'CLDIVERG', value=True)
    assert bench.gate() == 0 and gone(bench, products)


@pytest.mark.parametrize('name', ['I/deep/*-Taper-Robust-0.75-model*', 'I/10min/*-residual.fits'])
def test_the_card_of_a_diverged_clean_refuses(bench, name):
    fits.setval(bench.there(name), 'CLDIVERG', value=True)
    assert bench.gate() == REFUSED and 'its CLEAN diverged (card CLDIVERG)' in bench.archive('REFUSED.json')['reason']


def excess_images(folder, factor, at=(260, 210), side=512, scale=0.3):
    """A dirty image with one source, and a residual with factor times its peak a beam away from it"""
    rng, y, x = np.random.default_rng(3), *np.mgrid[:side, :side]
    source = np.exp(-4 * np.log(2) * ((y - at[0]) ** 2 + (x - at[1]) ** 2) / 4.0 ** 2)
    paths = [os.path.join(folder, f'{n}.fits') for n in ('dirty', 'residual')]
    for path, peak, dx in zip(paths, (100.0, 100.0 * factor), (0, 4)):
        data = peak * np.roll(source, dx, 1) + rng.normal(size=(side, side))
        fits.writeto(path, data.astype('f4'), fits.Header({'CDELT2': scale, 'BMAJ': 4 * scale}), overwrite=True)
    return paths


FINE = {'side': 1024, 'scale': 0.15}


@pytest.mark.parametrize('factor, at, fine, want', [(0.1, (260, 210), {}, 0.0), (0.5, (260, 210), {}, 0.5), (3.2, (260, 210), {}, 3.2), (3.2, (256, 40), {}, 0.0),
                                                    (3.2, (512, 127), FINE, 0.0), (3.2, (512, 142), FINE, 3.2)])
def test_the_excess_of_a_clean(tmp_path, monkeypatch, factor, at, fine, want):
    """Below 20 times the noise nothing counts, nor beyond 80 deg from the center: 188 pixels, or 376 of the fine grid, whose
    horizon is at 382; the last two residuals are 381 and 366 pixels from its center"""
    monkeypatch.setattr(jupiter_flag_qa, 'load_image', lambda p: (fits.getdata(p, memmap=False), fits.getheader(p)))
    assert abs(EG.clean_excess(*excess_images(str(tmp_path), factor, at, **fine)) - want) < 0.05


@pytest.mark.parametrize('lowest, want', [(EG.LOWEST, 3.2), (EG.LOWEST_UNTAPERED, 0.0)])
def test_the_excess_counts_above_an_elevation(tmp_path, monkeypatch, lowest, want):
    """The residual is 374 pixels from the center, at 12 deg; 15 deg is at 369"""
    monkeypatch.setattr(jupiter_flag_qa, 'load_image', lambda p: (fits.getdata(p, memmap=False), fits.getheader(p)))
    assert abs(EG.clean_excess(*excess_images(str(tmp_path), 3.2, (512, 134), **FINE), lowest) - want) < 0.1


@pytest.mark.parametrize('structure, want', [(0.0, 60.0), (10.0, 60.0 / 14.8)])
def test_a_source_that_large_scale_emission_cancels_is_no_diverged_clean(tmp_path, monkeypatch, structure, want):
    """The dirty image has almost nothing where the residual has 60: compared with the emission (blocks of +-10, noise about 14.8) it is not much"""
    monkeypatch.setattr(jupiter_flag_qa, 'load_image', lambda p: (fits.getdata(p, memmap=False), fits.getheader(p)))
    paths = excess_images(str(tmp_path), 0.6)
    y, x = np.mgrid[:512, :512] // 32
    dirty = structure * np.where((y + x) % 2, 1.0, -1.0) + np.random.default_rng(4).normal(size=(512, 512)) * 0.01
    dirty[230:290, 180:245] = 1.0
    fits.writeto(paths[0], dirty.astype('f4'), fits.getheader(paths[0]), overwrite=True)
    assert abs(EG.clean_excess(*paths) / want - 1) < 0.15
    fits.writeto(paths[0], np.zeros((512, 512), 'f4'), fits.getheader(paths[0]), overwrite=True)
    assert EG.clean_excess(*paths) > 1e6                         # an empty dirty image excuses nothing


def test_a_residual_above_the_dirty_image_refuses(bench, monkeypatch):
    """Whatever the imager says of it; but not in a diffuse image"""
    asked = []
    monkeypatch.setattr(EG, 'clean_excess', lambda d, r, lowest: asked.append((d, r, lowest)) or (3.1 if '10min' in d and bench.stamps[2] in d else 2.9))
    assert bench.gate() == REFUSED
    assert f'I-Taper-10min at {bench.stamps[2]}: the CLEAN left 3.1 times what the dirty image had' in bench.archive('REFUSED.json')['reason']
    assert len(asked) == 12 and all(r == d.replace('-dirty', '-residual') and 'Diffuse' not in d and lowest == (15 if 'NoTaper' in d else 10)
                                   for d, r, lowest in asked)


def test_images_that_cannot_be_compared_are_no_sound_images(bench):
    fits.delval(bench.there('I/deep/*I-Deep-Taper-Robust-0-dirty*'), 'BMAJ')
    fits.setval(bench.there('I/deep/*I-Deep-Taper-Robust-0-residual*'), 'CDELT2', value=SCALE)
    path = bench.there('I/deep/*I-Deep-Taper-Robust-0-residual*')
    with fits.open(path, mode='update', memmap=False) as h:
        h[0].data[..., 8, 8] = 1e6
    assert bench.gate() == REFUSED and 'dirty image and residual cannot be compared' in bench.archive('REFUSED.json')['reason']


def test_images_without_the_turned_antennas(bench):
    """The stand-in engine puts the card on its Stokes V images; one image that says otherwise refuses the hour"""
    bench.change_plan(lambda p: p['stokes_v_without'].update(correlator_numbers=[22, 349]))
    assert bench.run() == 0
    for where, value, words in (('snapshots/*', '', ': none'), ('V/deep/*', '22', ': 22'), ('V/10min/*', '22,349,351', ': 22,349,351'),
                                ('I/deep/*NoTaper*image*', '22,349', ': 22,349'), ('snapshots_clean/*', '22,349', ': 22,349')):
        path = bench.there(where)
        shutil.copyfile(path, f'{bench.tmp}/kept')
        aoflagger_step.stamp([path], [('VANTOUT', value, '')])
        assert bench.gate() == REFUSED
        r = bench.archive('REFUSED.json')
        assert r['kind'] == 'gate' and r['reason'].startswith("1 problems: 1 images do not leave out the plan's antennas (22,349;"), r['reason']
        assert r['reason'].endswith(words), r['reason']
        shutil.copyfile(f'{bench.tmp}/kept', path)
    bench.provenance(lambda p: p['imaging'].update(v_exclude_antennas=[22]))
    assert bench.gate() == REFUSED and 'antennas left out of Stokes V: [22], planned [22, 349]' in bench.archive('REFUSED.json')['reason']
    bench.provenance(lambda p: p['imaging'].update(v_exclude_antennas=[22, 349]))
    assert bench.gate() == 0
    archive = os.path.join(bench.images, LST, DATE, RUN, SB)
    cards = {k: fits.getheader(os.path.join(archive, k), 1 if k.endswith('.fz') else 0).get('VANTOUT') for k in tree(archive) if '.fits' in k}
    assert {k.split('/')[0] for k, v in cards.items() if v == '22,349'} == {'V', 'snapshots'} and set(cards.values()) == {None, '22,349'}
    assert all(v for k, v in cards.items() if k.split('/')[0] in ('V', 'snapshots'))


def test_a_stokes_v_image_without_antennas_the_plan_keeps_is_refused(bench):
    aoflagger_step.stamp([bench.there('V/deep/*')], [('VANTOUT', '22', '')])
    assert bench.gate() == REFUSED
    r = bench.archive('REFUSED.json')
    assert r['kind'] == 'gate' and r['reason'].startswith("1 problems: 1 images do not leave out the plan's antennas"), r['reason']


def counts(bench, change):
    """Changes the engine's counts per channel, {stamp: line of the file}, and puts the sums into the imager's record"""
    path = bench.there('QA/.v3_channels.jsonl')
    with open(path) as f:
        lines = {r['stem'][:15]: r for r in map(json.loads, f)}
    change(lines)
    with open(path, 'w') as f:
        f.writelines(json.dumps(r) + '\n' for r in lines.values())
    if len(lines) == N:
        standin.keep_hour(bench.made())                                          # with the same flags
    return lines


def test_every_image_says_which_frequencies_its_data_cover(bench):
    """Set i has data in the channels i to 30, one visibility more in each following set; the fourth set is not in the images of the hour"""
    def change(lines):
        for i, s in enumerate(bench.stamps):
            lines[s]['unflagged'] = [i + 1 if i <= c <= 30 else 0 for c in range(48)]
    lines = counts(bench, change)
    left, short = [s for s in bench.stamps if s != bench.stamps[3]], SB in ES.MIN_BASELINE_M       # one visibility per channel is on a baseline of 5 m
    n = {s: sum(k - short for k in r['unflagged'] if k) if s in left else 0 for s, r in lines.items()}

    def record(d):
        d['rejected'] = [3]
        d['products']['I-Deep-Taper-Robust-0'][0]['npts'] = sum(n.values())
        for k, r in enumerate(d['products']['I-Taper-10min']):
            r['npts'] = n[bench.stamps[2 * k]] + n[bench.stamps[2 * k + 1]]
    summary(bench, record)
    bench.provenance(lambda p: p['hour']['qa'].update(excluded_from_hour=1))
    for path in glob.glob(os.path.join(bench.made(), '[IV]', 'deep', '*.fits')):
        fits.setval(path, 'NSNAP', value=N - 1)
    assert bench.gate() == 0, bench.archive('REFUSED.json')
    archive, seen = os.path.join(bench.images, LST, DATE, RUN, SB), collections.Counter()
    for path in glob.glob(f'{archive}/**/*.fits*', recursive=True):
        kind, stamp = os.path.basename(os.path.dirname(path)), re.search(r'\d{8}_\d{6}', os.path.basename(path))[0]
        i = bench.stamps.index(stamp)
        sets = [stamp] if kind.startswith('snapshots') else [s for s in bench.stamps[i:i + 2] if s in left] if kind == '10min' else left
        data = [(f, k) for s in sets for f, k in zip(lines[s]['freqs_hz'], [max(k - short, 0) for k in lines[s]['unflagged']]) if k]
        used = {f for f, _ in data}
        with fits.open(path, memmap=False, disable_image_compression=True) as h:
            header = h[-1 if path.endswith('.fz') else 0].header
            assert [header[k] for k in BAND[:2] + BAND[3:]] == [min(used) - 5e4, max(used) + 5e4, len(used)], path
            assert abs(header['FREQEFF'] - sum(f * k for f, k in data) / sum(k for _, k in data)) < 0.1, path
        seen[kind] += 1
    assert seen == {'snapshots': N, 'snapshots_clean': N, '10min': 6 * 6, 'deep': 4 * 5 + 1, 'diffuse': 5 * 5 + 1}


def replan(bench, change):
    """Changes the plan, as if the last attempt had been made for the changed one"""
    bench.change_plan(change)
    edit_json(os.path.join(bench.attempt()[0], 'config', 'plan.json'), change)


def without_gain(bench, channels):
    """These channels of the sets (192) have no gain"""
    replan(bench, lambda p: p['tables']['bandpass'].update(channels_without_gain=channels))


@pytest.mark.parametrize('channels, found', [([80, 81, 82, 83], [20]), ([0, 1, 2, 3], [0]), (list(range(164, 192)), [41]),
                                             ([3, 4, 5, 6, 7, 8, 80, 82, 83], [1])])
def test_data_without_a_gain_are_refused(bench, channels, found):
    """A hole inside the band, at the lower edge and at the upper one (no set has data from channel 42 of 48 on); an image channel that
    has a gain in part may have data. One set with data there is enough."""
    without_gain(bench, channels)

    def clear(lines, but=None):
        for s in set(lines) - {but}:
            for c in found:
                lines[s]['unflagged'][c] = 0
    counts(bench, lambda lines: clear(lines, bench.stamps[4]))
    assert bench.gate() == REFUSED
    reason = bench.archive('REFUSED.json')['reason']
    assert f'channels: 1 sets have data in channels without a bandpass gain ({found[0]}' in reason and bench.stamps[4] in reason, reason


def test_no_data_without_a_gain(bench):
    """The same holes and no data in them; then sets of other channels than the plan's"""
    without_gain(bench, list(range(168, 192)) + [3, 4])
    assert bench.gate() == 0
    assert bench.run() == 0
    replan(bench, lambda p: p['sets'].update(channels=48))
    assert bench.gate() == REFUSED and '48 channels of 4 each, the sets of the plan have 48' in bench.archive('REFUSED.json')['reason']


@pytest.mark.parametrize('case, why', [('no file', 'cannot be used: FileNotFoundError'), ('a set without its line', 'cannot be used: KeyError'),
                                       ('other channels in one set', 'the sets have different channels'),
                                       ('one visibility more', 'unflagged visibilities in the sets of the 10-minute image 2, the imager took'),
                                       ('an hour of other sets', 'unflagged visibilities in the sets of the hour, the imager took')])
def test_images_whose_frequencies_are_not_known_are_refused(bench, case, why):
    if case == 'no file':
        os.remove(bench.there('QA/.v3_channels.jsonl'))
    elif case == 'an hour of other sets':
        summary(bench, lambda d: d['products']['I-Deep-Taper-Robust-0'][0].update(npts=1))
    else:
        counts(bench, {'a set without its line': lambda lines: lines.pop(bench.stamps[2]),
                       'other channels in one set': lambda lines: lines[bench.stamps[2]]['freqs_hz'].reverse(),
                       'one visibility more': lambda lines: lines[bench.stamps[2]]['unflagged'].__setitem__(0, 1 + lines[bench.stamps[2]]['unflagged'][0])}[case])
    assert bench.gate() == REFUSED and why in bench.archive('REFUSED.json')['reason']


def add_pair(bench):
    """Gives the plan an X-Y phase and a leakage table made from a curve"""
    tables = {}
    for k, end in (('xy', 'Xf'), ('leakage', 'Df')):
        tables[k] = os.path.join(bench.tmp, f'pair.{end}')
        shutil.copytree(bench.tables['xy'], tables[k])
        with open(os.path.join(tables[k], 'table.dat'), 'a') as f:
            f.write(end)

    def change(plan):
        plan['tables'].update({k: dict(plan['tables']['xy'], path=p, sha256=EN.night_plan.table_sha256(p)) for k, p in tables.items()})
        plan['xy_calibration'] = {'curve': 'array-frame-2', 'curve_sha256': 'c' * 64, 'reason': None, 'leakage_corrected': True}
    bench.change_plan(change)
    return tables


@pytest.mark.parametrize('pair', [True, False])
def test_every_image_names_its_x_y_calibration(tmp_path, monkeypatch, pair):
    bench = GateBench(tmp_path, monkeypatch)
    tables = {'xy': bench.tables['xy'], 'leakage': None}
    if pair:
        monkeypatch.setattr(ES, 'XY_CURVE_TABLES', True)
        tables = add_pair(bench)
    assert bench.run() == 0
    assert set(bench.attempt()[1]['tables_after']) == ({'bp.tab', 'pair.Xf', 'pair.Df'} if pair else {'bp.tab', 'xy.tab'})
    assert bench.gate() == 0, bench.archive('REFUSED.json')
    prov, archive = bench.archive('provenance.json'), os.path.join(bench.images, LST, DATE, RUN, SB)
    assert (prov['xy_table'], prov['leakage_table']) == (tables['xy'], tables['leakage'])
    want = ('array-frame-2', True) if pair else ('fixed', False)
    assert (lambda x: (x['curve'], x['leakage_corrected']))(bench.archive('COMPLETED.json')['xy_calibration']) == want
    files = [p for end in ('fits', 'fits.fz') for p in glob.glob(f'{archive}/**/*.{end}', recursive=True)]
    assert len(files) > 10
    for path in files:
        with fits.open(path, memmap=False, disable_image_compression=True) as h:
            header = h[-1 if path.endswith('.fz') else 0].header
            assert (header['XYCURVE'], header['LEAKCOR']) == want, path


@pytest.mark.parametrize('case', ['a pair called fixed', 'the fixed table called a curve', 'an X-Y table without its leakage'])
def test_a_plan_whose_tables_are_not_those_of_its_curve_stops_the_engine(tmp_path, monkeypatch, case):
    """The images' cards are written from the plan's note"""
    bench = GateBench(tmp_path, monkeypatch)
    monkeypatch.setattr(ES, 'XY_CURVE_TABLES', True)
    if case != 'the fixed table called a curve':
        add_pair(bench)

    def change(plan):
        if case == 'an X-Y table without its leakage':
            del plan['tables']['leakage']
        else:
            plan['xy_calibration']['curve'] = 'fixed' if case == 'a pair called fixed' else 'array-frame-2'
    bench.change_plan(change)
    assert bench.run() == REFUSED
    assert 'are not those of the curve that it names' in bench.archive('REFUSED.json')['reason']


def test_a_leakage_not_corrected_is_said_on_the_images(tmp_path, monkeypatch):
    bench = GateBench(tmp_path, monkeypatch)
    monkeypatch.setattr(ES, 'XY_CURVE_TABLES', True)
    add_pair(bench)
    bench.change_plan(lambda plan: plan['xy_calibration'].update(leakage_corrected=False))
    assert bench.run() == 0 and bench.gate() == 0, bench.archive('REFUSED.json')
    path = glob.glob(f'{bench.images}/{LST}/{DATE}/{RUN}/{SB}/**/*image*.fits', recursive=True)[0]
    assert fits.getheader(path)['XYCURVE'] == 'array-frame-2' and fits.getheader(path)['LEAKCOR'] is False


def test_a_leakage_table_that_is_not_switched_on_stops_the_engine(tmp_path, monkeypatch):
    bench = GateBench(tmp_path, monkeypatch)
    monkeypatch.setattr(ES, 'XY_CURVE_TABLES', False)
    add_pair(bench)
    assert bench.run() == REFUSED
    assert 'has a leakage table, which is not switched on' in bench.archive('REFUSED.json')['reason']


def cut(path):
    with open(path, 'r+b') as f:
        f.truncate(os.path.getsize(path) - 2880)


def damage(path):
    with open(path, 'r+b') as f:
        f.seek(os.path.getsize(path) // 3)
        old = f.read(1)
        f.seek(-1, 1)
        f.write(bytes([old[0] ^ 255]))


def unreadable(path):
    """Whole in length, but compressed by a method that does not exist"""
    with fits.open(path, mode='update', disable_image_compression=True) as h:
        h[1].header['ZCMPTYPE'] = 'NOSUCH_1'


FILES = {
    'a cut snapshot': ('snapshots/*Pilot*', cut, 'imply'),
    'a cut hour image': ('I/deep/*NoTaper-Robust-0-residual*', cut, 'imply'),
    'an empty file': ('V/10min/*', lambda p: open(p, 'w').close(), 'no HDU'),
    'a file funpack cannot read': ('snapshots/*Pilot*', unreadable, 'does not open'),
    'all blank': ('snapshots_clean/*', lambda p: write_image(p[:-3], '2026-10-28T06:26:39.1', value=np.nan) or os.remove(p), 'all blank'),
    'all zero': ('V/deep/*', lambda p: write_image(p, '2026-10-28T06:26:39.1', N, 0.0), 'all zero'),
    'more pixels': ('I/deep/*Taper-Robust-0-psf*', lambda p: write_image(p, '2026-10-28T06:26:39.1', N, side=SIDE + 2), 'grid (18, 18)'),
    'another scale': ('I/10min/*-dirty*', lambda p: write_image(p, '2026-10-28T06:26:39.1', 2, scale=0.05), '0.05 deg'),
    'no dirty image': ('I/deep/*NoTaper-Robust-0.75-dirty*', os.remove, '0 files I-Deep-NoTaper-Robust-0.75-dirty'),
    'two PSFs': ('I/deep/*-Taper-Robust-0-psf*', lambda p: shutil.copy(p, p[:-7] + '59.fits'), '2 files I-Deep-Taper-Robust-0-psf'),
    'no hour image in V': ('V/deep/*', os.remove, '0 files V-Taper-Deep-image'),
    'a 10-minute image missing': ('I/10min/*-image*', os.remove, 'no 10-minute I image file of'),
    'a 10-minute PSF missing': ('I/10min/*-psf*', os.remove, 'no 10-minute I psf file of'),
    'a 10-minute V image missing': ('V/10min/*', os.remove, 'no 10-minute V image file of'),
    'a set in Stokes I only': ('snapshots/*Pilot*', os.remove, 'one Stokes only'),
    'no solutions of the sky': ('peeling_solutions/*_sky.npz', os.remove, 'sky.npz does not open (FileNotFoundError'),
    'cut solutions': ('peeling_solutions/*_sky.npz', lambda p: os.truncate(p, os.path.getsize(p) // 2), 'sky.npz does not open (BadZipFile'),
    'one damaged byte of the gains': ('peeling_solutions/*_sky.npz', lambda p: damage(p), 'sky.npz does not open'),
    'solutions that are no npz of the engine': ('peeling_solutions/*_sky.npz', lambda p: np.savez(p, gains=[1]), 'does not open (KeyError'),
    'another time in V': ('snapshots/*Pilot*', lambda p: write_image(p, '2026-10-28T06:26:40.1'), 'DATE-OBS'),
}


@pytest.mark.parametrize('case', FILES)
def test_a_broken_file_is_refused_and_tried_again(bench, case):
    where, change, words = FILES[case]
    path = bench.there(where)
    change(path)
    assert bench.gate() == REFUSED
    r = bench.archive('REFUSED.json')
    assert words in r['reason'] and (r['kind'], r['step'], r['stage']) == ('error', 'engine gate', 'engine gate'), r['reason']
    assert r['reason'].startswith('1 problems'), r['reason']
    assert bench.archive('COMPLETED.json') is None and os.path.exists(bench.made())
    assert exclusions.phase1_refusal(os.path.join(bench.images, LST, DATE, RUN, SB))


def test_a_whole_10_minute_block_missing_is_refused(bench):
    for p in glob.glob(f'{bench.made()}/*/10min/*{bench.stamps[2]}*'):
        os.remove(p)
    assert bench.gate() == REFUSED and '10-minute images at 5 times, not 6' in bench.archive('REFUSED.json')['reason']


def test_a_set_far_from_its_name_is_refused(bench):
    for folder in ('snapshots', 'snapshots_clean'):
        write_image(bench.there(f'{folder}/*'), '2026-10-28T06:26:50.1')           # the next set's data in both
    assert bench.gate() == REFUSED and 'DATE-OBS' in bench.archive('REFUSED.json')['reason']


def lose(bench, k=0, record=True):
    """The set k is gone from the images; the engine's counts know it (record) or not"""
    for p in glob.glob(f'{bench.made()}/snapshots*/*{bench.stamps[k]}*'):
        os.remove(p)
    if record:
        write_solutions(f'{bench.made()}/peeling_solutions', sorted({os.path.basename(p).split('-')[3] for p in glob.glob(f'{bench.made()}/snapshots/*')}))
        bench.provenance(lambda p: (p.update(n_snapshots_clean=p['n_snapshots_clean'] - 1), p['hour'].update(n_records=p['hour']['n_records'] - 1)))
        for path in glob.glob(f'{bench.made()}/*/deep/*'):
            with fits.open(path, mode='update', memmap=False) as h:
                h[0].header['NSNAP'] -= 1


def skip(bench, k=0):
    with open(f'{bench.made()}/QA/.v3_skipped.jsonl', 'a') as f:
        f.write(json.dumps({'stamp': f'{bench.stamps[k]}_{SB}', 'reason': 'no data'}) + '\n')
    bench.provenance(lambda p: p['hour'].update(n_skipped_inputs=p['hour']['n_skipped_inputs'] + 1))


def fail(bench, k=0):
    bench.provenance(lambda p: p['hour'].setdefault('failed_inputs', {}).update({f'{bench.stamps[k]}_{SB}': {'attempts': 3, 'reason': 'peel'}}))


def test_sets_that_are_accounted_for_pass(bench):
    lose(bench, 0), skip(bench, 0)
    lose(bench, 5), fail(bench, 5)
    bench.provenance(lambda p: p['hour']['qa'].update(excluded_from_hour=1))
    for path in glob.glob(f'{bench.made()}/*/deep/*'):
        with fits.open(path, mode='update', memmap=False) as h:
            h[0].header['NSNAP'] -= 1
    assert bench.gate() == 0
    assert bench.archive('COMPLETED.json')['sets'] == {'planned': N, 'expected': N, 'imaged': N - 2, 'skipped': {bench.stamps[0]: 'no data'},
                                                      'failed': {bench.stamps[5]: 'peel'}, 'left_out_of_hour_images': 1}


COUNTS = {
    'a set lost without a word': (lambda b: lose(b), 'neither imaged nor skipped nor failed'),
    'a set that is not in the plan': (lambda b: fail(b, 0) or b.provenance(lambda p: p['hour'].update(failed_inputs={'20261028_050000_41MHz': {}})),
                                      'not in the plan'),
    'skipped and imaged': (lambda b: skip(b), 'skipped or gave up'),
    'given up and imaged': (lambda b: fail(b), 'skipped or gave up'),
    'skipped and given up': (lambda b: (lose(b), skip(b), fail(b)), 'both skipped and failed'),
    'n_records': (lambda b: b.provenance(lambda p: p['hour'].update(n_records=11)), 'counts 11 (hour.n_records)'),
    'n_snapshots_clean': (lambda b: b.provenance(lambda p: p.update(n_snapshots_clean=13)), 'counts 13 (n_snapshots_clean)'),
    'n_skipped_inputs': (lambda b: b.provenance(lambda p: p['hour'].update(n_skipped_inputs=1)), 'counts 1 (hour.n_skipped_inputs)'),
    'sets in the hour image': (lambda b: fits.setval(b.there('V/deep/*'), 'NSNAP', value=11), 'counts 11 (NSNAP of V-Taper-Deep-image)'),
    'no count of rejected sets': (lambda b: b.provenance(lambda p: p['hour']['qa'].pop('excluded_from_hour')), 'no count of the sets left out'),
    'too few sets': (lambda b: [(lose(b, k), skip(b, k)) for k in range(5)], '7 sets imaged of 12 expected'),
}


@pytest.mark.parametrize('case', COUNTS)
def test_counts_that_do_not_agree_are_refused(bench, case):
    change, words = COUNTS[case]
    change(bench)
    assert bench.gate() == REFUSED
    r = bench.archive('REFUSED.json')
    assert words in r['reason'] and r['kind'] == 'gate' and r['reason'].startswith('1 problems'), r['reason']


def at(*path, value):
    """A change of one value of provenance.json (None: taken out)"""
    def change(p):
        for k in path[:-1]:
            p = p[k]
        p.pop(path[-1]) if value is None else p.update({path[-1]: value})
    return change


RECORDS = [(('subband',), '50MHz'), (('obs_date',), '2026-10-27'), (('lst_label',), '02h'), (('run_label',), 'Run_X'),
           (('pipeline_version',), 'b9afbed5'), (('ttcalx_version',), 'ff11c3bc'), (('bp_table',), '/other/bp.tab'), (('xy_table',), None), (('unknown_gains',), 'fill'), (('leakage_table',), '/other/x.Df'),
           (('chanbin',), 1), (('bad_antennas',), '10'), (('bad_antennas',), None), (('peel', 'maxiter'), 3), (('peel', 'residual_guard'), False),
           (('peel', 'guard_uvmask'), None), (('peel', 'flag_zero'), False), (('peel', 'flag_zero'), None),
           (('peel', 'peel_fast'), True), (('peel', 'save_solutions'), 'sky,rfi'), (('peel', 'rfi'), True),
           (('peel', 'ground_term_store'), '/store'), (('hour_v_own_mean', 'state'), 'applied'), (('hour_v_own_mean',), None),
           (('hour', 'qa', 'max_over_median'), None), (('hour', 'qa', 'max_over_median'), 1.5),
           (('aoflagger_flags',), None), (('aoflagger_flags', 'strategy_sha256'), 'a' * 64), (('aoflagger_flags', 'data_column'), 'DATA'),
           (('flags_before_peel',), None), (('flags_before_peel', 'line_channels'), None), (('flags_before_peel', 'known_bad_baselines'), None),
           (('flags_before_peel', 'line_channels', 'list_sha256'), 'b' * 64), (('flags_before_peel', 'known_bad_baselines', 'sets'), N - 1),
           (('flags_before_peel', 'line_channels', 'sets'), N + 1), (('peeled_sources',), None), (('peeled_sources', 'per_snapshot'), {})]


@pytest.mark.parametrize('path,value', RECORDS, ids=['.'.join(p) + f'={str(v)[:12]}' for p, v in RECORDS])
def test_a_record_that_is_not_the_plan_s_is_refused(bench, path, value):
    bench.provenance(at(*path, value=value))
    assert bench.gate() == REFUSED
    r = bench.archive('REFUSED.json')
    named = {'aoflagger_flags': 'AOFlagger', 'peeled_sources': 'peeled sources', 'bad_antennas': 'bad antennas',
             'flags_before_peel': 'flags before the peel', 'hour': 'highest noise of a set'}.get(path[0], '.'.join(path) if path[0] == 'peel' else path[0])
    assert r['kind'] == 'gate' and named in r['reason'], r['reason']


@pytest.mark.parametrize('imager', [None, {'commit': 'a' * 40}, {'commit': 'b' * 40, 'uncommitted_files': ['x.py']}, {'commit': 'b' * 40}],
                         ids=['not named', 'another', 'changed', 'right'])
def test_the_images_were_made_by_the_planned_imager(bench, imager):
    """The engine finds its imager by a path of its own, not by that of the peel, which ttcalx_version names"""
    def change(plan):
        plan['engine'].update(ttcalx_commit='b' * 40)
    bench.change_plan(change)
    edit_json(os.path.join(bench.attempt()[0], 'config', 'plan.json'), change)
    bench.provenance(lambda p: p.update(ttcalx_version='b' * 40, software={'imager': {'source_git': imager} if imager else {}}))
    good = imager == {'commit': 'b' * 40}
    assert bench.gate() == (0 if good else REFUSED)
    assert good or 'imager: (' in bench.archive('REFUSED.json')['reason'], bench.archive('REFUSED.json')


def test_what_the_engine_leaves_out_when_it_is_off_passes(bench):
    bench.provenance(lambda p: [p['peel'].pop(k) for k in ('peel_fast', 'ground_term_store')])
    assert bench.gate() == 0


def test_the_real_time_flags_of_archived_sets_are_required(bench):
    change = lambda p: (p['flags_before_peel'].update(realtime_flags=True), p['sets'].update(archived=True))   # noqa: E731
    bench.change_plan(change)
    edit_json(os.path.join(bench.attempt()[0], 'config', 'plan.json'), change)
    assert bench.gate() == REFUSED and 'before the peel, realtime_flags: the engine records nothing' in bench.archive('REFUSED.json')['reason']
    bench.provenance(lambda p: p['flags_before_peel'].update(realtime_flags={'list_sha256': None, 'sets': N}))
    assert bench.gate() == 0


@pytest.mark.parametrize('stamps,words', [(slice(1, None), 'differ in 1 sets'), (slice(0, 0), f'differ in {N} sets')], ids=['one set', 'none'])
def test_solutions_of_other_sets_than_the_images_are_refused(bench, stamps, words):
    write_solutions(f'{bench.made()}/peeling_solutions', bench.stamps[stamps])
    assert bench.gate() == REFUSED
    r = bench.archive('REFUSED.json')
    assert r['reason'].count(words) == 1 and r['kind'] == 'gate' and r['reason'].startswith('1 problems'), r['reason']


@pytest.mark.parametrize('named', [lambda s: [], lambda s: s + [s[0].replace('_sky', '_rfi')]], ids=['none', "the emitter's too"])
def test_solutions_that_the_engine_does_not_name_are_refused(bench, named):
    bench.provenance(lambda p: (p.update(peeling_solutions=named(p['peeling_solutions'])), p['hour'].update(peel_solutions_error='disk full')))
    assert bench.gate() == REFUSED
    r = bench.archive('REFUSED.json')
    assert 'peeling solutions: the engine names' in r['reason'] and '(disk full)' in r['reason'] and r['kind'] == 'error', r['reason']


def in_ms(bench, change, table='', column=None, row=0, n=1):
    """Changes rows of a column of the kept hour, or of one of its tables"""
    with casacore.table(bench.there('kept_hour/*.ms') + (table and f'::{table}'), readonly=False, ack=False) as t:
        t.putcol(column, change(t.getcol(column, row, n)), row, n)


def one(index, value):
    def change(a):
        a[index] = value
        return a
    return change


def blank(path):
    n = os.path.getsize(path)
    with open(path, 'wb') as f:
        f.write(bytes(n))


def of_record(bench, change):
    edit_json(bench.there('kept_hour/*.json'), change)


ROWS = 1 + 100 + N - 1 + 41                                                      # of a set in the stand-in's kept hour
KEPT = {
    'a file cut short': (lambda b: cut(b.there('kept_hour/*.ms/table.f*')), 'table.f0: not as the engine recorded its files'),
    'a file gone': (lambda b: os.remove(b.there('kept_hour/*.ms/table.info')), 'table.info: not as'),
    'a file more': (lambda b: open(b.there('kept_hour/*.ms') + '/core', 'w').close(), 'core: not as'),
    'part of a second hour': (lambda b: os.mkdir(b.made() + '/kept_hour/.x_hour.ms.part'), 'more than one hour and its record'),
    'no record': (lambda b: os.remove(b.there('kept_hour/*.json')), 'FileNotFoundError'),
    'an imaged set is not in it': (lambda b: of_record(b, lambda r: r['sets'].pop(4)), '1 imaged sets are not in it'),
    'a set of another hour': (lambda b: of_record(b, lambda r: r['sets'].append(dict(r['sets'][0], stem='20261028_050000_41MHz'))),
                              '1 of its sets are not in the plan: 20261028_050000'),
    'sets not in their rows': (lambda b: of_record(b, lambda r: [s.update(first_row=(s['first_row'] + 1) % (11 * ROWS)) for s in r['sets']]),
                               'not in the rows of its record'),
    'rows left over': (lambda b: of_record(b, lambda r: r['sets'][3].update(rows=ROWS - 1)), f'{N * ROWS} rows, {N * ROWS - 1} in its record'),
    'other flags in one sample': (lambda b: in_ms(b, one((0, 7, 0), True), column='FLAG', row=5 * ROWS + 1), '1 sets with other flags than their images'),
    'three correlations': (lambda b: in_ms(b, one((0, 1), 9), 'POLARIZATION', 'CORR_TYPE'), 'correlations [9, 9, 11, 12]'),
    'names of other sets': (lambda b: in_ms(b, lambda a: a[::-1], 'FIELD', 'NAME', n=N), f'{N} fields of {N} sets'),
    'other channels': (lambda b: in_ms(b, lambda a: a + 24e3, 'SPECTRAL_WINDOW', 'CHAN_FREQ'), 'other channels than in the images of'),
    'a zero that is not flagged': (lambda b: in_ms(b, one((0, 7, 1), 0), column='DATA', row=6 * ROWS + 1), 'zero or no numbers in'),
    'a table that does not open': (lambda b: blank(b.there('kept_hour/*.ms/table.dat')), 'RuntimeError'),
    'no number': (lambda b: in_ms(b, one((0, 7, 2), np.nan), column='DATA', row=11 * ROWS + 1), 'zero or no numbers in'),
}


@pytest.mark.parametrize('case', KEPT)
def test_a_kept_hour_at_fault_is_made_again(bench, case):
    change, words = KEPT[case]
    change(bench)
    assert bench.gate() == REFUSED
    r = bench.archive('REFUSED.json')
    assert r['reason'].startswith('1 problems: the kept hour: ') and words in r['reason'] and r['kind'] == 'error', r['reason']


@pytest.mark.parametrize('state', [None, {'state': 'off'}])
def test_an_hour_that_was_not_kept_is_refused(bench, state):
    bench.provenance(at('kept_hour', value=state))
    assert bench.gate() == REFUSED
    r = bench.archive('REFUSED.json')
    assert "1 problems: the hour's visibilities were not kept" in r['reason'] and r['kind'] == 'gate', r['reason']


def test_a_set_that_was_kept_and_not_imaged_passes(bench):
    """Its images failed after its visibilities were kept; what is wrong with the data of a set that is read is still found"""
    lose(bench, 0), fail(bench, 0)
    assert bench.gate('--dry_run') == 0
    in_ms(bench, one((0, 7, 1), 0), column='DATA', row=1)
    assert bench.gate() == REFUSED and f'no numbers in {bench.stamps[0]}' in bench.archive('REFUSED.json')['reason']


def test_tables_with_another_checksum_are_refused(bench):
    edit_json(os.path.join(bench.attempt()[0], EN.RUN_RECORD), lambda r: r['tables_after'].update({'bp.tab': 'c' * 64}))
    assert bench.gate() == REFUSED and 'checksums of the tables' in bench.archive('REFUSED.json')['reason']


def test_all_problems_are_named_at_once(bench):
    cut(bench.there('V/deep/*'))
    os.remove(bench.there('I/deep/*psf*'))
    bench.provenance(at('chanbin', value=1))
    for k in range(N):
        cut(glob.glob(f'{bench.made()}/snapshots/*{bench.stamps[k]}*')[0]), cut(glob.glob(f'{bench.made()}/snapshots_clean/*{bench.stamps[k]}*')[0])
    assert bench.gate() == REFUSED
    r = bench.archive('REFUSED.json')
    assert r['kind'] == 'gate' and r['reason'].startswith(f'{3 + 2 * N} problems: chanbin: 1') and 'and 7 more, in the log' in r['reason']


def test_no_judgment_without_an_attempt_that_ended(bench):
    before = tree(bench.images)
    out = bench.attempt()[0]
    run = os.path.join(out, EN.RUN_RECORD)
    with open(os.path.join(out, EN.IN_USE)) as f:                                 # the engine runs
        fcntl.flock(f, fcntl.LOCK_EX)
        assert bench.gate() == 1
    good = open(run).read()
    for change in ({'exit_status': 1}, {'error': 'x'}, {'attempt_id': 'x'}):
        with open(run, 'w') as f:
            json.dump(dict(json.loads(good), **change), f)
        assert bench.gate() == 1
    os.remove(run)                                                               # killed outright
    assert bench.gate() == 1
    with open(run, 'w') as f:
        f.write(good)
    assert tree(bench.images) == before
    bench.change_plan(lambda p: p['antennas'].update(bad_correlator_numbers=[10, 33, 34]))
    assert bench.gate() == 1 and tree(bench.images) == before                    # a plan written later
    os.remove(os.path.join(bench.images, LST, DATE, RUN, SB, 'ATTEMPT.json'))
    assert bench.gate() == 1


def quarantine(bench):
    """[the quarantine Runs beside the run], and the rows of the only manifest"""
    runs = glob.glob(os.path.join(bench.images, LST, DATE, 'Quarantine_superseded_*'))
    with open(os.path.join(runs[0], exclusions.SUPERSEDED_MANIFEST), newline='') as f:
        return runs, list(csv.DictReader(f))


def test_products_of_an_earlier_attempt_go_into_a_quarantine_run(bench, caplog):
    assert bench.gate() == 0
    archive = os.path.join(bench.images, LST, DATE, RUN, SB)
    assert bench.run() == 0                                                      # leaves its ATTEMPT.json in the archive's folder
    old, name = tree(archive), bench.archive('ATTEMPT.json')['attempt_id']
    caplog.set_level('INFO')
    assert bench.gate('--dry_run') == 0 and 'would go into a quarantine Run' in caplog.text and tree(archive) == old
    assert bench.gate() == 0 and bench.archive('COMPLETED.json')['attempt_id'] == name and bench.attempts() == []
    runs, rows = quarantine(bench)
    assert [os.path.basename(r) for r in runs] == [f'Quarantine_superseded_{name}_{RUN}']
    assert tree(os.path.join(runs[0], RUN, SB)) == old
    for status in ('moving', 'moved'):
        got = {os.path.relpath(r['path'], archive): (int(r['size_bytes']), r['sha256']) for r in rows if r['status'] == status}
        assert got == {k: (len(v), hashlib.sha256(v).hexdigest()) for k, v in old.items()} and len(rows) == 2 * len(old)
    assert all(r['moved_to'] == os.path.join(runs[0], RUN, SB, os.path.relpath(r['path'], archive)) and name in r['reason'] for r in rows)


def test_nothing_that_looks_for_runs_finds_the_quarantine(bench, monkeypatch):
    """The programs that look for Phase 1 runs of a night: Phase 2, the front end, the snapshot frames"""
    from exopipe.phase2 import phase2_controller
    from exopipe.phase3.core import front, inputs
    assert bench.gate() == 0 and bench.run() == 0 and bench.gate() == 0 and len(quarantine(bench)[0]) == 1
    archive, report = os.path.join(bench.images, LST, DATE, RUN, SB), {}
    where = {'phase1_root': bench.images, 'run_pins': os.path.join(bench.tmp, 'no pins')}
    monkeypatch.setattr(phase2_controller.cfg, 'CELERY_IMAGE_ROOT', bench.images)
    assert phase2_controller.discover_subbands(LST, DATE, quiet=True) == {SB: archive}
    assert front.external_run(bench.images, LST, DATE) == (RUN, None)
    frames = inputs.phase1_frames(LST, DATE, SB, report=report, **where)
    assert report['runs'] == {RUN: {'I': N, 'V': N}} and all(p.startswith(archive + os.sep) for f in frames.values() for _, p in f)
    os.rename(os.path.join(bench.images, LST, DATE, RUN), os.path.join(bench.tmp, 'away'))        # only the quarantine is left
    assert front.external_run(bench.images, LST, DATE)[0] is None
    with pytest.raises(SystemExit):
        phase2_controller.discover_subbands(LST, DATE, quiet=True)
    with pytest.raises(inputs.Refusal, match='no Phase 1 runs'):
        inputs.phase1_frames(LST, DATE, SB, **where)


def test_products_are_put_back_when_the_new_ones_cannot_take_their_place(bench, monkeypatch):
    assert bench.gate() == 0 and bench.run() == 0
    archive, made, rename = os.path.join(bench.images, LST, DATE, RUN, SB), bench.made(), os.rename
    old = tree(archive)

    def broken(a, b, **k):
        if a == made:
            raise OSError('no space')
        return rename(a, b, **k)
    with monkeypatch.context() as m:
        m.setattr(os, 'rename', broken)
        assert bench.gate() == 1
    assert tree(archive) == old
    runs, rows = quarantine(bench)
    assert [r['status'] for r in rows[-len(old):]] == ['FAILED: no space; moved back'] * len(old) and tree(os.path.join(runs[0], RUN)) == {}
    assert bench.gate() == 0 and tree(os.path.join(quarantine(bench)[0][0], RUN, SB)) == old


def test_only_ended_attempts_of_this_band_hour_are_removed(bench):
    ended = os.path.basename(bench.attempt()[0])
    bench.mp.setattr(EN, 'run_engine', lambda *a: 1)
    assert bench.run() == 1                                                      # one that failed
    failed = bench.archive('ATTEMPT.json')['attempt_id']
    bench.mp.undo()
    folder = os.path.dirname(bench.attempt()[0])
    os.makedirs(os.path.join(folder, 'running')), os.makedirs(os.path.join(folder, 'no_attempt'))
    other = os.path.join(os.path.dirname(folder), '50MHz', 'x')
    os.makedirs(other)
    for p in (os.path.join(folder, 'running'), other):
        open(os.path.join(p, EN.IN_USE), 'w').close()
    assert bench.attempts() == sorted([ended, failed, 'running', 'no_attempt'])
    with open(os.path.join(folder, 'running', EN.IN_USE)) as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        with EN.folder_gate(folder):
            assert EN.clear_folders(folder, dry_run=True) == sorted([ended, failed]) and len(bench.attempts()) == 4
            assert EN.clear_folders(folder) == sorted([ended, failed])
    assert bench.attempts() == ['no_attempt', 'running'] and os.path.exists(other)


def test_a_dry_run_changes_nothing(bench, caplog):
    caplog.set_level('INFO')
    before = tree(bench.images)
    assert bench.gate('--dry_run') == 0 and tree(bench.images) == before
    assert f'to remove: {os.path.basename(bench.attempt()[0])}' in caplog.text
    cut(bench.there('V/deep/*'))
    before = tree(bench.images)
    assert bench.gate('--dry_run') == REFUSED and tree(bench.images) == before


@pytest.mark.parametrize('when', ['records', 'rename', 'cards'])
def test_an_interrupted_gate_can_be_run_again(bench, monkeypatch, when):
    archive = os.path.join(bench.images, LST, DATE, RUN, SB)
    rename = os.rename

    def broken(*a):
        if when == 'records' or a[1] == archive and a[0] == bench.made():
            raise OSError('no space')
        return rename(*a)
    with monkeypatch.context() as m:
        if when == 'records':
            m.setattr(EG, 'checked_copy', broken)
        elif when == 'cards':                                                    # the diffuse images are in their folder already
            m.setattr(EG, 'write_cards', lambda *a: open('/no/such/file'))
        else:
            made = bench.made()
            bench.made = lambda: made
            m.setattr(os, 'rename', broken)
        assert bench.gate() == 1
    assert os.listdir(archive) == ['ATTEMPT.json']
    assert bench.gate() == 0 and bench.archive('COMPLETED.json') and bench.attempts() == []


def test_threads_that_write_cards_leave_compressed_images_readable(tmp_path):
    """Without compressed_as_tables, astropy read every later .fz as a table after each of 20 such calls"""
    paths = [f'{tmp_path}/{i}.fits.fz' for i in range(60)]
    for p in paths:
        write_image(p, '2026-10-28T06:26:39.1')
    old = [fits.getdata(p, 1) for p in paths]
    for _ in range(3):
        assert aoflagger_step.stamp(paths, [('GSIVER', 'x', '')], workers=4) == len(paths)
        assert compressed.COMPRESSION_ENABLED
    assert all(np.array_equal(fits.getdata(p, 1), o) and fits.getheader(p, 1)['GSIVER'] == 'x' for p, o in zip(paths, old))
    with aoflagger_step.compressed_as_tables():                                  # an open in any thread, with the option or not
        for how in ({}, {'disable_image_compression': True}, {}):
            with fits.open(paths[0], **how) as h:
                assert type(h[1]) is fits.BinTableHDU
    with pytest.raises(FileNotFoundError):
        aoflagger_step.stamp([f'{tmp_path}/none.fits.fz'], [('GSIVER', 'x', '')])
    assert compressed.COMPRESSION_ENABLED


def test_cards_that_are_not_written_fail_the_gate(bench, monkeypatch):
    monkeypatch.setattr(aoflagger_step, 'stamp', lambda paths, cards, workers: len(paths))
    assert bench.gate() == 1 and bench.archive('COMPLETED.json') is None


def test_the_stand_in_s_images_never_enter_the_production_archive(bench, monkeypatch):
    monkeypatch.setattr(CFG.paths, 'PHASE1_ROOT', bench.images, raising=False)
    before = tree(bench.images)
    assert bench.gate() == 1 and tree(bench.images) == before


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q'] + sys.argv[1:]))
