"""Content tests of the files `exopipe3 peelqa` writes (lib/peelqa/stages.py). Context keys are optional, so
`exopipe3 verify <class> <file>` runs them alone.

  every file of the tools   checksum          byte for byte the file recorded (sha256): what tells values that were changed since,
                                              scaled or swapped between antennas, that still look like values
  peelqa_diffscale_reduced  reduced_values    the tool reads it back; it is of the band-hour and the input file named; every
                                              source with a solved snapshot has phasors, and at least one source has some
  peelqa_antresp_reduced    reduced_values    the same: every source has values or a recorded reason, at least one has values
  peelqa_diffscale_record   record_values     its lst and date; one of the tool's statuses; a measured hour has positive
                                              scales, larger at each higher frequency (23, 46, 60, 73 MHz), and
                                              errors, any other has none
  peelqa_antresp_combined   combined_values   made from the reductions named (sha256); its values are finite
  peelqa_table              table_rows        the provenance line, then the columns, then rows of that many cells
  peelqa_plot               plot_pixels       a PNG that decodes and is not one color
  peelqa_hour_record        hour_record       one entry per subband; the counts and the file list agree with the entries; every
                                              file is there, byte for byte the one recorded, and reduced/ holds no other; the
                                              values it quotes are those in the tools' own files (stages.block_faults)
"""
import csv
import glob
import io
import json
import os

import numpy as np

from exopipe.phase1 import beam_response as br
from exopipe.phase1 import diffractive_scale as ds
from exopipe.phase3.core.validate import content_test
from exopipe.phase3.lib.peelqa import stages


def checksum(path, **ctx):
    now, was = stages._file(path)['sha256'], ctx.get('sha256')
    return was in (None, now), now, 'none recorded to compare with' if not was else (
        'the file recorded' if was == now else f'not the file recorded (sha256 {was})')


for _cls in ('peelqa_diffscale_reduced', 'peelqa_antresp_reduced', 'peelqa_diffscale_record', 'peelqa_antresp_combined',
             'peelqa_table', 'peelqa_plot'):
    content_test(_cls, 'checksum')(checksum)


RISING = sorted(ds.SCALES, key=ds.SCALES.get)                       # r_diff_23MHz, r_diff_46MHz, r_diff_60MHz, r_diff_73MHz


def _grows(values):
    """Whether the diffractive scales, given from the lowest frequency to the highest, are each larger than the one before."""
    return all(a < b for a, b in zip(values, values[1:]))


def _limit_fault(x):
    """What is wrong with a lower limit of the diffractive scale, '' = nothing.  It is empty at a frequency at which its own bound
    on D(1 km) exceeds 1 rad^2 (ds._limit_scales), and at no other."""
    d, lower = x.get('D1km_60MHz_vertical_upper_rad2'), [x.get(f'{q}_lower_m') for q in RISING]
    if d is None or not np.isfinite(d) or d <= 0 or not x.get('source'):
        return f'not a limit: {x}'
    if d > ds.LIMIT_MAX_BOUND_RAD2 or not (x.get('minutes_used') or 0) >= ds.LIMIT_MIN_MINUTES:
        return f'a limit outside the range it was tested in: {x}'
    there = [v for v in lower if v is not None]
    empty = [ds._limit_scales(d)[f'{q}_lower_m'] is None for q in RISING]
    if [v is None for v in lower] != empty or not all(np.isfinite(v) and v > 0 for v in there) or not _grows(there):
        return f'not a limit: {x}'
    return ''


def _other_cell(d, ctx):
    """What of the product differs from the band-hour and input it should be of ('' = nothing)."""
    return '; '.join(f'{k} {d.get(k)}, not {ctx[k]}' for k in ('band', 'date', 'lst', 'input_sha256')
                     if k in ctx and d.get(k) != ctx[k])


@content_test('peelqa_diffscale_reduced', 'reduced_values')
def diffscale_reduced(path, **ctx):
    d = ds.read_reduced(path)
    bad = _other_cell(dict(d, input_sha256=(d['prov'].get('input') or {}).get('sha256')), ctx)
    if bad:
        return False, None, bad
    a = d['arrays']
    used = a['n_valid'] > 0                                         # (source, antenna, snapshot)
    if not np.isfinite(a['phasor'][used]).all():
        return False, None, 'a phasor counted as valid is not finite'
    empty = [n for n, u, s in zip(d['names'], used, a['solved'].astype(bool)) if s.any() and not u.any()]
    if empty or not used.any():
        return False, int(used.sum()), f'solved, but without one phasor: {", ".join(empty)}' if empty else 'no phasor of any source'
    n = int(used.any(axis=(1, 2)).sum())
    return True, n, f'{n} of {len(d["names"])} sources with phasors'


@content_test('peelqa_antresp_reduced', 'reduced_values')
def antresp_reduced(path, **ctx):
    d = br.read_reduced(path)
    with np.load(path, allow_pickle=False) as z:                    # an ordinary read: an npz is never memory-mapped
        prov = json.loads(str(z['provenance_json']))
    bad = _other_cell(dict(d, input_sha256=prov['input']['sha256']), ctx)
    if bad:
        return False, None, bad
    has = np.isfinite(d['response']).any(axis=(1, 2, 3))
    why = prov.get('sources_without_values') or {}
    silent = [n for n, h in zip(d['source_names'], has) if not h and n not in why]
    if silent or not has.any():
        return False, int(has.sum()), (f'without values and without a reason: {", ".join(silent)}' if silent else
                                       f'no source has values: {why}')
    return True, int(has.sum()), f'{int(has.sum())} of {len(has)} sources with values'


@content_test('peelqa_diffscale_record')
def record_values(path, **ctx):
    with open(path) as f:
        r = json.load(f)
    if r.get('schema') != ds.RECORD_SCHEMA:
        return False, r.get('schema'), f'schema {r.get("schema")!r}, not {ds.RECORD_SCHEMA}'
    bad = [f'{k} {r.get(k)}, not {ctx[k]}' for k in ('lst', 'date') if k in ctx and r.get(k) != ctx[k]]
    h, st = r['headline'], r['status']
    if st not in ds.MEASURED_ALL + (ds.LOWER_LIMIT, ds.NO_MEASUREMENT, ds.NO_MEASUREMENT_DATA_PROBLEM):
        bad.append(f'status {st!r}')
    keys = ['D1km_60MHz_vertical_rad2'] + [f'{q}_m' for q in RISING]
    vals = [h.get(k) for k in keys]
    errs = {k: h.get(k) for k in ['D1km_60MHz_vertical_err_widened_jackknife_rad2'] + [f'{q}_err_widened_jackknife_m' for q in RISING]}
    if st in ds.MEASURED_ALL:
        if any(v is None or not np.isfinite(v) or v <= 0 for v in vals):
            bad.append(f'measured with {dict(zip(keys, vals))}')
        elif not _grows(vals[1:]):
            bad.append(f'the diffractive scale does not grow with frequency: {dict(zip(keys[1:], vals[1:]))}')
        if any(e is not None and not e >= 0 for e in errs.values()):
            bad.append(f'negative error in {errs}')
        if not h.get('sources'):
            bad.append('measured from no source')
        left = h.get('subbands_left_out') or {}
        why = {n: (h.get('left_out_reasons') or {}).get(n, {}) for n, b in left.items() if b}
        used = {n: len((h.get('subbands') or {}).get(n, [])) for n in why}
        if bool(why) != (st in ds.REFITS) or any(used[n] < ds.refit_minimum(w) for n, w in why.items()):
            bad.append(f'{st}: subbands used {h.get("subbands")}, left out {left}')
        if any(set(left[n]) != set(w) for n, w in why.items()):
            bad.append(f'subbands left out without a reason: {left}, {h.get("left_out_reasons")}')
        if st == ds.MEASURED_GOOD and any(len(ds.bad_subbands(w)) > ds.MAX_BAD_SUBBANDS for w in why.values()):
            bad.append(f'more than {ds.MAX_BAD_SUBBANDS} bad subbands left out: {why}')
    elif any(v is not None for v in vals):
        bad.append(f'{st}, with values {dict(zip(keys, vals))}')
    x, beside = h.get('lower_limit'), h.get('limit_beside_value')
    if (st == ds.LOWER_LIMIT) != bool(x):
        bad.append(f'{st}, with the limit {x}')
    needs = st in ds.MEASURED_ALL and h.get('r_diff_60MHz_m') is not None and ds.needs_limit_beside(h)
    if (beside and not needs) or (needs and not beside and not h.get('no_limit_reason')):
        bad.append(f'{st}, r_diff(60 MHz) {h["r_diff_60MHz_m"]} with the error {errs["r_diff_60MHz_err_widened_jackknife_m"]}, and beside '
                   f'it the limit {beside}')
    bad += [why for why in (_limit_fault(y) for y in (x, beside) if y) if why]
    return not bad, st, '; '.join(bad) or f'{st}: {len(r["subbands"])} subbands'


@content_test('peelqa_antresp_combined')
def combined_values(path, **ctx):
    with np.load(path, allow_pickle=False) as z:
        prov = json.loads(str(z['provenance_json']))
        values = {k: z[k] for k in z.files if k.endswith('__value')}
    if prov.get('schema') != br.COMBINED_SCHEMA:
        return False, prov.get('schema'), f'schema {prov.get("schema")!r}, not {br.COMBINED_SCHEMA}'
    made = sorted(i['sha256'] for i in prov['inputs'])
    if 'inputs_sha256' in ctx and made != sorted(ctx['inputs_sha256']):
        return False, len(made), 'made from other reductions than the hour record names'
    n = {k: int(np.isfinite(v).sum()) for k, v in values.items()}
    return any(n.values()), sum(n.values()), f'finite values: {n}'


@content_test('peelqa_table')
def table_rows(path, **ctx):
    with open(path, newline='') as f:
        first, rest = f.readline(), f.read()
    if not first.startswith('# provenance: '):
        return False, None, 'no provenance line'
    json.loads(first[len('# provenance: '):])
    rows = list(csv.reader(io.StringIO(rest)))
    if not rows or ('columns' in ctx and rows[0] != list(ctx['columns'])):
        return False, None, f'columns {rows[0] if rows else None}'
    bad = [i for i, r in enumerate(rows[1:], 1) if len(r) != len(rows[0])]
    return not bad and len(rows) > 1, len(rows) - 1, f'rows of another length: {bad[:5]}' if bad else f'{len(rows) - 1} rows'


@content_test('peelqa_plot')
def plot_pixels(path, **ctx):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import image
    a = image.imread(path, format='png')
    spread = float(a.max() - a.min())
    return a.size > 0 and spread > 0, spread, f'{a.shape[1]} x {a.shape[0]} pixels'


@content_test('peelqa_hour_record')
def hour_record(path, **ctx):
    r = stages.read_hour_record(path)
    if r is None:
        return False, None, f'not an hour record of schema {stages.SCHEMA}'
    d, ents, bad = os.path.dirname(os.path.abspath(path)), r['band_hours'], []
    if os.path.basename(path) != f'{stages.STEP}_{r["lst"]}_{r["date"]}.json':
        bad.append(f'it is of {r["lst"]} {r["date"]}')
    bands = [e['subband'] for e in ents]
    if len(set(bands)) != len(bands) or ('subbands' in ctx and bands != list(ctx['subbands'])):
        bad.append(f'subbands {bands}')
    if r['n_measurements'] != sum(1 for e in ents if set(e['reductions']) == set(stages.TOOLS)):
        bad.append(f'{r["n_measurements"]} measurements counted')
    for e in ents:
        if any(not r.get('input') for r in e['reductions'].values()) \
                or e['both_passed'] != (set(e['reductions']) == set(stages.TOOLS)):
            bad.append(f'{e["subband"]}: reductions {sorted(e["reductions"])}, both_passed {e["both_passed"]}')
        if e['status'] in (stages.BAND_NONE, stages.BAND_REFUSED) and not e['reason']:
            bad.append(f'{e["subband"]}: {e["status"]} without a reason')
        for x in e['reductions'].values():
            p = os.path.join(d, stages.REDUCED_DIR, x['file'])
            if not os.path.isfile(p) or stages._file(p) != {k: x[k] for k in ('file', 'sha256', 'size_bytes')}:
                bad.append(f'{x["file"]}: missing or not the file recorded')
    for tool in stages.HOUR_PRODUCTS:
        b = r[tool]
        if not b:
            continue
        if not b['products']:
            bad += [] if b.get('refused') or b.get('not_made') else [f'{tool}: no product and no reason']
            continue
        bad += stages.block_faults(tool, b, d)
        now = {e['subband']: e['reductions'][tool]['sha256'] for e in ents if tool in e['reductions']}
        if not b['kept'] and any(now.get(sb) != sha for sb, sha in b['input_sha256'].items()):
            bad.append(f'{tool}: not made from the reductions listed')
    products = [os.path.join(stages.REDUCED_DIR, x['file']) for e in ents for x in e['reductions'].values()] + [
        p['file'] for k in ('diffractive_scale', 'beam_response') for p in (r[k] or {}).get('products', [])]
    if r['files'] != sorted(products):
        bad.append(f'its file list is not that of its products: {sorted(set(r["files"]) ^ set(products))}')
    have = {os.path.join(stages.REDUCED_DIR, os.path.basename(p)) for p in glob.glob(os.path.join(d, stages.REDUCED_DIR, '*.npz'))}
    if have - set(r['files']):
        bad.append(f'not listed: {sorted(have - set(r["files"]))}')
    return not bad, r['n_measurements'], '; '.join(bad) or f'{r["status"]}: {r["n_measurements"]} of {len(ents)} subbands measured'
