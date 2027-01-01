#!/usr/bin/env python3
"""A stand-in for the GPU engine, for tests of the steps around it: no GPU, no calibration, no imaging. It is started as the
engine is, reads the same configuration, finds its tables in the same place, and puts the images of an existing band-hour of the
same LST hour, night and subband where the engine puts its own: written on the node's disk, then moved with shutil.move. Its
provenance.json has the engine's fields: what was asked for from the configuration, the counts from the images; it flagged nothing,
and left no antenna out of Stokes V: the images only get the card that says so. Its record of the imager calls every CLEAN sound; with the
recipe asked for, the products of it that the source does not have are called refused. Its counts of the visibilities per channel are
made up: no data in the uppermost eighth of the subband; its kept hour is a small Measurement Set with those counts and made-up data.

    standin.py <source: a subband folder of an archived run> <gpu> <config folder> <band> <batch> <manifest>"""
import glob
import hashlib
import json
import os
import re
import shutil
import sys

import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')))
from exopipe.phase1.aoflagger_step import stamp                                                    # noqa: E402

PRODUCTS = ('I', 'V', 'snapshots', 'snapshots_clean', 'QA', 'Movies', 'peeling_solutions')
RECIPE = [f'I-Deep-{p}-Robust{r}' for p, robusts in (('Taper2', ('-0', '-0.75')), ('NoTaper', ('-0', '-0.75')), ('Diffuse', ('-0', '-0.75', '+0.75')))
          for r in robusts]
SHORT_M = 5.0                                         # the one short baseline of the kept hour; the imager leaves it out where the limit is longer
SOUND = dict(diverged=False, stopped=False, niter_reached=False, max_major_reached=False, local_excess=0.0, mgain=0.8, nmajor=1, nit=0, repeats=[],
             majors=[{'phase': 2, 'peak': 0.0, 'sigma': 1.0}])


def channels(out, band, rejected, limit):
    """Writes the counts per channel of the sets that are there; returns what the imager's record says of them: the sets, those left out
    of the hour's images, and the samples in the hour's and in the 10-minute images, without those of baselines shorter than limit [m]"""
    stamps = sorted(re.search(r'\d{8}_\d{6}', n)[0] for n in os.listdir(os.path.join(out, 'snapshots_clean')))
    count = [[100 + i + c if c < 42 else 0 for c in range(48)] for i in range(len(stamps))]
    with open(os.path.join(out, 'QA', '.v3_channels.jsonl'), 'w') as f:
        for s, n in zip(stamps, count):
            f.write(json.dumps({'stem': f'{s}_{band}MHz', 'freqs_hz': [int(band) * 1e6 + 1e5 * c for c in range(48)], 'width_hz': 1e5, 'unflagged': n}) + '\n')
    n = [0 if i in rejected else sum(c) - sum(k > 0 for k in c) * (SHORT_M < limit) for i, c in enumerate(count)]
    ends = [k * len(n) // 6 for k in range(7)]
    return {'qa': [{'stem': f'{s}_{band}MHz'} for s in stamps], 'rejected': rejected}, sum(n), [sum(n[a:b]) for a, b in zip(ends, ends[1:])]


def keep_hour(out):
    """A Measurement Set in the place of the kept hour, of as many rows per set as its counts per channel need, the second one of a baseline
    of SHORT_M; its entry in provenance.json"""
    import numpy as np
    from casacore import tables as ct
    with open(os.path.join(out, 'QA', '.v3_channels.jsonl')) as f:
        sets = sorted(map(json.loads, f), key=lambda r: r['stem'])
    folder, name = os.path.join(out, 'kept_hour'), f"{sets[0]['stem']}_hour"
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    ms, nchan, rows = os.path.join(folder, f'{name}.ms'), len(sets[0]['freqs_hz']), 1 + max(max(r['unflagged']) for r in sets)
    column = ct.makearrcoldesc('DATA', 0j, valuetype='complex', ndim=2, shape=[nchan, 4])
    with ct.default_ms(ms, ct.maketabdesc([column])) as t:
        t.addrows(rows * len(sets))
        for i, r in enumerate(sets):
            t.putcol('ANTENNA2', np.arange(rows, dtype='i4'), i * rows, rows)                            # the first row: an antenna with itself
            t.putcol('FIELD_ID', np.full(rows, i, 'i4'), i * rows, rows)
            t.putcol('UVW', np.where(np.arange(rows) == 1, SHORT_M, 100. * np.arange(rows))[:, None] * [0.6, 0.8, 0.], i * rows, rows)
            use = np.arange(rows)[:, None] <= np.array(r['unflagged'])
            t.putcol('FLAG', np.repeat(~use[:, :, None], 4, axis=2), i * rows, rows)
            t.putcol('DATA', np.where(use[:, :, None], 1 + 1j, 0) * np.ones(4, 'c8'), i * rows, rows)
    with ct.table(f'{ms}::FIELD', readonly=False, ack=False) as t:
        t.addrows(len(sets))
        t.putcol('NAME', [r['stem'] for r in sets])
    with ct.table(f'{ms}::SPECTRAL_WINDOW', readonly=False, ack=False) as t:
        t.addrows(1)
        t.putcell('CHAN_FREQ', 0, np.array(sets[0]['freqs_hz']))
    with ct.table(f'{ms}::POLARIZATION', readonly=False, ack=False) as t:
        t.addrows(1)
        t.putcell('CORR_TYPE', 0, np.array([9, 10, 11, 12], 'i4'))
    files = [os.path.join(d, n) for d, _, names in os.walk(ms) for n in names if n != 'table.lock']
    record = {'format': 1, 'ms': f'{name}.ms', 'sets': [{'stem': r['stem'], 'first_row': i * rows, 'rows': rows} for i, r in enumerate(sets)],
              'files': [{'name': os.path.relpath(p, ms), 'bytes': os.path.getsize(p)} for p in sorted(files)], 'sample_count': False}
    with open(os.path.join(folder, f'{name}.json'), 'w') as f:
        json.dump(record, f)
    return {'state': 'stored', 'ms': f'{name}.ms', 'sets': len(sets)}


def imager_record(out, subband, prior, plan, rejected, limit):
    """The imager's record of the images that are there"""
    def there(folder, name):
        return len(glob.glob(os.path.join(out, 'I', folder, f'{subband}-{glob.escape(name)}-image*')))
    tags = [f'I-Deep-{t}-Robust-{r}' for t in ('Taper', 'NoTaper') for r in ('0', '0.75')]
    sets, hour, ten = channels(out, subband[:-3], rejected, limit)
    record = dict(sets, products={t: [dict(SOUND, npts=hour)] * there('deep', t) for t in tags})
    times = sorted(glob.glob(os.path.join(out, 'I', '10min', '*-image.fits')))
    record['products']['I-Taper-10min'] = [dict(SOUND, npts=n) for n, _ in zip(ten, times)]
    if prior:
        made = [p for p in RECIPE if there('deep', p) or there('diffuse', p)]
        record['recipe'] = {'products': {p: {} for p in made}, 'refused': {p: 'the source of the stand-in has none' for p in RECIPE if p not in made},
                            'gates': [], 'prior': {'inputs': plan['sky_prior']['files'], 'mean_K': 5000.0},
                            'prior_fit': {'scale': 0.9, 'constant_K': -1500.0}}
    return record


def main(source, gpu, config, band, batch, manifest):
    conf = {}
    for name in ('pipeline', 'cluster'):
        with open(os.path.join(config, f'{name}.yaml')) as f:
            conf[name] = yaml.safe_load(f)
    p, work = conf['pipeline'], conf['cluster']['defaults']['work_root']
    lst, subband = f"{p['lst_hours'][0]:02d}h", f'{band}MHz'
    have = os.path.abspath(source).split(os.sep)
    if [have[-4], have[-3], have[-1]] != [lst, p['date'], subband]:
        raise SystemExit(f'{source} is not {lst} {p["date"]} {subband}')
    with open(manifest) as f:
        sets = f.read().split()
    missing = [s for s in sets if not os.path.exists(s)]
    if missing:
        raise SystemExit(f'{len(missing)} sets of the manifest do not exist, first {missing[0]}')
    for table in (p['cal']['bp'], p['cal']['xy']):                       # the engine's own way: a copy that is there is used
        copy = os.path.join(work, '_calcache', os.path.basename(table))
        if not os.path.isdir(copy):
            shutil.copytree(table, copy)
    out = os.path.join(p['output_root'], lst, p['date'], p['run_label'], subband)
    local, moved = os.path.join(work, f'b{band}_{batch}'), 0
    without = ','.join(map(str, p['imaging'].get('v_exclude_antennas') or []))
    for kind in PRODUCTS:
        for folder, _, names in os.walk(os.path.join(source, kind)):
            rel = os.path.relpath(folder, source)
            for name in sorted(n for n in names if 'pbcorr' not in n):  # the engine makes no beam-corrected images
                os.makedirs(os.path.join(local, rel), exist_ok=True)
                os.makedirs(os.path.join(out, rel), exist_ok=True)
                shutil.copyfile(os.path.join(folder, name), os.path.join(local, rel, name))
                if without and kind in ('V', 'snapshots'):
                    stamp([os.path.join(local, rel, name)], [('VANTOUT', without, 'antennas left out of Stokes V')])
                shutil.move(os.path.join(local, rel, name), os.path.join(out, rel, name))
                moved += 1
    if not moved:
        raise SystemExit(f'{source} holds no product')
    with open(os.path.join(config, 'plan.json')) as f:
        plan = json.load(f)
    prior = p['hour_imaging']['extra_args']
    if prior and not (prior[0] == '--recipe-prior' and os.path.getsize(prior[1])):
        raise SystemExit(f'not a starting map for the recipe: {prior}')
    os.makedirs(os.path.join(out, 'QA'), exist_ok=True)
    n = len(os.listdir(os.path.join(out, 'snapshots_clean')))
    skips, rejected = os.path.join(out, 'QA', '.v3_skipped.jsonl'), os.path.join(out, 'QA', 'pilot_qa_rejected.txt')
    lines = {q: [x for x in open(q).read().split('\n') if x.strip() and x[0] != '#'] if os.path.exists(q) else [] for q in (skips, rejected)}
    with open(os.path.join(out, 'QA', f'{subband}-summary.json'), 'w') as f:
        json.dump(imager_record(out, subband, prior, plan, [int(x.split()[0]) for x in lines[rejected]],
                                float(p['hour_imaging']['env']['TTCALX_MIN_BASELINE_M'])), f)
    kept = keep_hour(out) if p['v3'].get('keep_hour') else {'state': 'off'}
    flags = {k: {'list_sha256': v['list_sha256'] if isinstance(v, dict) else None, 'sets': n}
             for k, v in p['cal']['flags_before_peel'].items() if v}
    solutions = os.path.join(out, 'peeling_solutions')
    solutions = [os.path.join(solutions, n) for n in sorted(os.listdir(solutions))] if os.path.isdir(solutions) else []
    strategy = p['cal']['aoflagger_strategy']
    with open(strategy, 'rb') as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    with open(os.path.join(out, 'provenance.json'), 'w') as f:
        json.dump({'pipeline': 'stand-in', 'standin_source': os.path.abspath(source), 'pipeline_version': plan['engine']['gsi_commit'],
                   'ttcalx_version': plan['engine']['ttcalx_commit'], 'subband': subband, 'obs_date': p['date'],
                   'lst_label': lst, 'run_label': p['run_label'], 'bp_table': p['cal']['bp'], 'xy_table': p['cal']['xy'], 'leakage_table': p['cal'].get('leakage'),
                   'unknown_gains': p['cal'].get('unknown_gains'),
                   'bad_antennas': p['cal']['badants'], 'chanbin': p['chanbin'], 'peel': p['peel'], 'gpu': int(gpu),
                   'imaging': p['imaging'], 'software': {'imager': {'source_git': {'commit': plan['engine']['ttcalx_commit']}}},
                   'n_snapshots_clean': n, 'flags_before_peel': flags, 'hour_v_own_mean': {'state': 'off'},
                   'kept_hour': kept,
                   'hour': {'n_records': n, 'n_skipped_inputs': len(lines[skips]), 'qa': {'excluded_from_hour': len(lines[rejected]),
                                                                                       'max_over_median': p['hour_imaging']['qa_max_over_median']},
                            'cmd': ['stand-in', os.path.join(out, 'I')], 'peel_solutions': solutions,
                            'files': sorted(glob.glob(os.path.join(out, '[IV]', '*', '*.fits')))},
                   'peeling_solutions': solutions,
                   'aoflagger_flags': {'strategy': os.path.basename(strategy), 'strategy_sha256': digest,
                                       'aoflagger_version': 'none (stand-in)', 'data_column': 'CORRECTED_DATA',
                                       'zero_visibilities': 0, 'zero_newly_flagged': 0, 'utc': ''},
                   'peeled_sources': {'per_snapshot': {'sky:none (stand-in)': {'selected': n, 'subtracted': n}}}}, f, indent=1)
    print(f'stand-in: {moved} files of {source} in {out}; phase=aoflag_pass1 ')     # the engine's word that all sets are read
    return 0


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:]))
