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
8. A dry run changes nothing. A gate that is interrupted can be run again. The stand-in's images never enter the production archive.
"""
import csv
import datetime
import fcntl
import glob
import hashlib
import json
import os
import shutil
import sys

import numpy as np
import pytest
from astropy.io import fits
from astropy.io.fits.hdu import compressed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_engine_step import REFUSED, SB, Bench, tree                             # noqa: E402
from test_night_plan import DATE, LST, RUN, TURNED, turned_list                                       # noqa: E402
from exopipe.common import exclusions                                            # noqa: E402
from exopipe.phase1 import aoflagger_step, engine_gate as EG, engine_settings as ES, engine_step as EN, jupiter_flag_qa   # noqa: E402
from exopipe.phase3.config import CFG                                            # noqa: E402

N, SIDE, SCALE = 12, 16, 0.049
COMMITS = {'GSIVER': 'standin', 'TTCXVER': 'standin'}


def write_image(path, date_obs, n=None, value=None, side=SIDE, scale=SCALE):
    data = np.random.default_rng(len(path)).normal(size=(side, side)).astype('f4') if value is None else np.full((side, side), value, 'f4')
    header = fits.Header({'CDELT2': scale, 'DATE-OBS': date_obs})
    if n is not None:
        header['NSNAP'] = n
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if path.endswith('.fz'):
        whole = fits.PrimaryHDU(data, header).header                              # as fpack: the table of what was a primary image
        fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(data, whole)]).writeto(path, overwrite=True)
        with fits.open(path, mode='update', disable_image_compression=True) as h:
            h[1].header.set('ZSIMPLE', True)
    else:
        fits.writeto(path, data[None, None], header, overwrite=True)


def write_solutions(folder, stamps):
    """The merged files of both passes of the peel, as the engine names them"""
    os.makedirs(folder, exist_ok=True)
    for stage in ('sky', 'rfi'):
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
            for p in EG.DEEP:
                write_image(f'{self.source}/I/deep/{SB}-{p}-{kind}-{middle}.fits', first, N, value)
            for s in self.stamps[::2]:
                write_image(f'{self.source}/I/10min/{SB}-I-Taper-10min-{s}-{kind}.fits', first, 2, value)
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
    made, name = {k: v for k, v in tree(bench.made()).items() if '.fits' in k}, os.path.basename(bench.attempt()[0])
    assert bench.gate() == 0
    archive = os.path.join(bench.images, LST, DATE, RUN, SB)
    got = tree(archive)
    images = sorted(k for k in got if '.fits' in k)
    assert images == sorted(made) and len(images) == 2 * N + 4 * 5 + 6 * 5 + 1 + 6
    assert set(got) - set(images) == {'ATTEMPT.json', 'COMPLETED.json', 'engine/config/cluster.yaml', 'engine/config/pipeline.yaml',
                                              'engine/config/plan.json', 'engine/config/subbands.yaml', 'engine/engine.log',
                                              'engine/engine_run.json', 'engine/manifest.txt', 'QA/snapshot_qa.csv',
                                              'provenance.json'} | {f'peeling_solutions/{SB}_{DATE}_{LST}_{p}.npz' for p in ('sky', 'rfi')}
    want = dict(COMMITS, AOFSTRAT=os.path.basename(aoflagger_step.STRATEGY_FILE), AOFSHA=aoflagger_step.STRATEGY_SHA256,
                AOFVER='none (stand-in)', AOFCOL='CORRECTED_DATA')
    for k in images:
        with fits.open(os.path.join(archive, k), memmap=False, disable_image_compression=True) as h, \
                fits.open(os.path.join(bench.source, k), memmap=False, disable_image_compression=True) as old:
            i = -1 if k.endswith('.fz') else 0
            assert {c: h[i].header[c] for c in want} == want and len(got[k]) - len(made[k]) in (0, 2880)      # a full header gets a block
            assert h[i].data.tobytes() == old[i].data.tobytes()
            assert [str(c) for c in h[i].header.cards if c[0] not in want] == [str(c) for c in old[i].header.cards]
    done = bench.archive('COMPLETED.json')
    assert done['attempt_id'] == bench.archive('ATTEMPT.json')['attempt_id'] == name and done['stage'] == 'engine gate'
    assert done['sets'] == {'planned': N, 'expected': N, 'imaged': N, 'skipped': {}, 'failed': {}, 'left_out_of_hour_images': 0}
    assert done['peeled_sources']['sky:Cas A'] == {'selected': 12, 'subtracted': 11}
    assert len(done['hour_images']) == 8 and all('dirty' in k or 'psf' in k for k in done['hour_images'])
    for k, v in done['hour_images'].items():
        path = os.path.join(archive, 'I', 'deep', k)
        assert v == {'bytes': os.path.getsize(path), 'sha256': jupiter_flag_qa.sha256(path)}
    solutions = [os.path.join(archive, 'peeling_solutions', f'{SB}_{DATE}_{LST}_{p}.npz') for p in ('rfi', 'sky')]
    assert done['peeling_solutions'] == {os.path.basename(p): {'bytes': os.path.getsize(p), 'sha256': jupiter_flag_qa.sha256(p)} for p in solutions}
    prov = bench.archive('provenance.json')                                      # its paths are the archive's; the command is as it ran
    assert prov['peeling_solutions'] == prov['hour']['peel_solutions'] == solutions
    assert prov['hour']['cmd'][-1].startswith(os.path.join(bench.images, EN.ATTEMPTS_DIR)) and prov['bp_table'].endswith('bp.tab')
    assert exclusions.phase1_incomplete_attempt(archive) is None and exclusions.phase1_refusal(archive) is None
    assert not os.path.exists(os.path.join(bench.images, EN.ATTEMPTS_DIR, LST, DATE, RUN, SB))


def test_images_without_the_turned_antennas(bench, monkeypatch, tmp_path):
    """The stand-in engine puts the card on its Stokes V images; one image that says otherwise refuses the hour"""
    bench.change_plan(lambda p: p['stokes_v_without'].update(correlator_numbers=[22, 349]))
    turned_list(monkeypatch, tmp_path, TURNED)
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
    'cut solutions': ('peeling_solutions/*_rfi.npz', lambda p: os.truncate(p, os.path.getsize(p) // 2), 'rfi.npz does not open (BadZipFile'),
    'one damaged byte of the gains': ('peeling_solutions/*_rfi.npz', lambda p: damage(p), 'rfi.npz does not open'),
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
    'no count of rejected sets': (lambda b: b.provenance(lambda p: p['hour'].pop('qa')), 'no count of the sets left out'),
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
           (('pipeline_version',), 'b9afbed5'), (('ttcalx_version',), 'ff11c3bc'), (('bp_table',), '/other/bp.tab'), (('xy_table',), None),
           (('chanbin',), 1), (('bad_antennas',), '10'), (('bad_antennas',), None), (('peel', 'maxiter'), 3), (('peel', 'residual_guard'), False),
           (('peel', 'guard_uvmask'), None), (('peel', 'flag_zero'), False), (('peel', 'flag_zero'), None),
           (('peel', 'peel_fast'), True), (('peel', 'save_solutions'), 'sky'),
           (('peel', 'ground_term_store'), '/store'), (('hour_v_own_mean', 'state'), 'applied'), (('hour_v_own_mean',), None),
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
             'flags_before_peel': 'flags before the peel'}.get(path[0], '.'.join(path) if path[0] == 'peel' else path[0])
    assert r['kind'] == 'gate' and named in r['reason'], r['reason']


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
    assert r['reason'].count(words) == 2 and r['kind'] == 'gate' and r['reason'].startswith('2 problems'), r['reason']


@pytest.mark.parametrize('left', [0, 1])
def test_solutions_that_the_engine_does_not_name_are_refused(bench, left):
    bench.provenance(lambda p: (p.update(peeling_solutions=p['peeling_solutions'][:left]), p['hour'].update(peel_solutions_error='disk full')))
    assert bench.gate() == REFUSED
    r = bench.archive('REFUSED.json')
    assert 'peeling solutions: the engine names' in r['reason'] and '(disk full)' in r['reason'] and r['kind'] == 'error', r['reason']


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


@pytest.mark.parametrize('when', ['records', 'rename'])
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
