"""The email's section on the ionosphere's diffractive scale, measured from the hour's sky peel solutions (steps/peelqa.py; design
PEEL_QA_IN_V2_DESIGN_20261217.md 3.2). Read from the hour record that step writes; nothing is measured here.

The section is never left out: it holds the values, or one line that says why there are none (not switched on, failed or killed,
no peel solutions saved, no record of this hour)."""
import glob
import json
import os

from exopipe.phase3.lib.notify.block import esc, num, table

TITLE = '<h4>Ionosphere from the peel solutions: diffractive scale</h4>\n'
NOTE = ('<p><small>The diffractive scale is the distance between two antennas over which the phase of the ionosphere differs by 1 '
        'radian rms, toward the zenith; the smaller it is, the more disturbed the ionosphere. D(1 km) is the phase structure '
        'function (the mean square of that difference) at 1 km and 60 MHz, and the slope is the power of the distance it grows '
        'with (5/3 = 1.67 for Kolmogorov turbulence). The scale is D(1 km) extrapolated with the slope, so an uncertain slope '
        'makes it uncertain without bound: the last row holds the slope at {beta} instead, and no error is computed for it. '
        'Errors are 1 sigma, from leaving out one 10-minute block at a time and widened as calibrated on synthetic hours. '
        'Percentile: among the processed hours measured this way, 0 = the calmest, 100 = the most disturbed{refits}.</small></p>\n')
# the three rows: the key in the population file, and its title
FITS = (('above_40MHz', 'subbands above 40 MHz'), ('all_subbands', 'all subbands'), ('fixed_slope', 'all subbands, slope held at {beta}'))


def _closing_entry(chain_record):
    """The hour's closing step 'peelqa' in the chain's item record, or None (no record, or a chain without it)."""
    try:
        with open(chain_record) as f:
            fin = json.load(f).get('finally') or []
    except (TypeError, OSError, ValueError, AttributeError):
        return None
    return next((e for e in reversed(fin) if e.get('name') == 'peelqa'), None)


def _why(entry, root, item, CFG):
    """Why the closing step ended without an hour record of its own: its units' reasons, else how the process ended."""
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.peelqa import stages
    said = []
    for unit in [f'{item}.{b}' for b in CFG.instrument.ALL_SUBBANDS] + [f'{item}.hour']:
        try:
            r = record.load_record(root, stages.STEP, unit) or {}
        except (OSError, ValueError):
            continue
        if r.get('status') in ('error', 'refused') and str(r.get('finished') or '') >= entry['started']:
            said.append(f'{unit.split(".", 1)[1]}: {r.get("reason")}')
    rc, st = entry.get('rc'), entry.get('status')
    if entry.get('reason'):
        how = entry['reason']
    elif st == 'running':
        how = 'it did not finish'
    elif st == 'interrupted':
        how = 'stopped before it finished (time limit of its job, or cancelled)'
    elif isinstance(rc, int) and (rc < 0 or rc in (137, 143)):
        n = -rc if rc < 0 else rc - 128
        how = f'killed by signal {n}' + (' (a process that needs more memory than its job has is ended this way)' if n == 9 else '')
    else:
        how = f'exit code {rc}'
    return '; '.join(said + [how])


def _scales(rec):
    """{fit: diffractive scale at 60 MHz in m, or None} of an hour record, and whether its fit above 40 MHz is a refit."""
    d = rec.get('diffractive_scale') or {}
    if not d or d.get('refused'):
        return {k: None for k, _t in FITS}, False
    return {'above_40MHz': d['headline'].get('r_diff_60MHz_m'), 'all_subbands': d['all_subbands'].get('r_diff_60MHz_m'),
            'fixed_slope': d['fixed_slope'].get('r_diff_60MHz_m')}, bool(d['refit'])


def _entry(rec):
    """An hour's line of the population: its scales, and what keeps it out of percentiles."""
    v, refit = _scales(rec)
    excl = (rec.get('diffractive_scale') or {}).get('exclusion') or {}
    return dict(v, refit=refit, excluded=bool(excl.get('hour_excluded_full')), injected=bool(rec.get('injected')))


def population(root, path):
    """{item: _entry} of every hour record under ``root``, brought up to date in the file ``path``: a record is read again only
    when its size or modification time changed."""
    from exopipe.phase3.lib.peelqa import stages
    try:
        with open(path) as f:
            old = json.load(f)
    except (OSError, ValueError):
        old = {}
    pop = {}
    for p in sorted(glob.glob(os.path.join(root, '[0-2][0-9]h', '*', f'{stages.STEP}_*.json'))):
        try:
            st = os.stat(p)
        except OSError:
            continue
        item, stamp = os.path.basename(p)[len(stages.STEP) + 1:-len('.json')], [st.st_size, st.st_mtime_ns]
        if (old.get(item) or {}).get('stamp') == stamp:
            pop[item] = old[item]
            continue
        rec = stages.read_hour_record(p)
        if rec is not None:
            pop[item] = dict(_entry(rec), stamp=stamp)
    if pop != old:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f'{path}.tmp{os.getpid()}'
        with open(tmp, 'w') as f:
            json.dump(pop, f, sort_keys=True)
        os.replace(tmp, path)
    return pop


def percentile(fit, own, pop, refits_count):
    """The table cell: where this hour's scale lies among the processed hours, or why it is not ranked."""
    from exopipe.phase3.lib.notify.qa import midrank
    def counts(e):
        return not e['excluded'] and not e['injected'] and (refits_count or not (e['refit'] and fit == 'above_40MHz'))
    if own[fit] is None:
        return '&ndash;'
    if not counts(own):
        return 'not ranked: ' + ('the hour is excluded' if own['excluded'] else 'a refit' if own['refit'] else 'injected data')
    vals = [-e[fit] for e in pop.values() if e[fit] is not None and counts(e)]
    p = midrank(-own[fit], vals)                                     # the larger the scale, the calmer the hour
    return '&ndash;' if p is None else f'{p:.0f} (among {len(vals):,} hours)'


def _pm(v, k, err, fmt):
    e = v.get(err)
    return num(v.get(k), fmt) + (f' &plusmn; {num(e, fmt)}' if e is not None else '')


def _values(rec, pop, CFG):
    """The section's text for an hour with a fit."""
    from exopipe.phase1 import diffractive_scale as ds
    d, own = rec['diffractive_scale'], _entry(rec)
    h, refits = d['headline'], CFG.peelqa.REFITS_IN_AVERAGES_AND_PERCENTILES
    out = []
    if d['refit']:
        left = '; '.join(f'{", ".join(b)} for {n}' for n, b in h['subbands_left_out'].items() if b)
        out.append(f'<b>This is a refit</b>: {esc(d["status"])}. The fit leaves out {esc(left)}.')
    else:
        out.append(f'Status: {esc(d["status_text"])}.')
    if not h['fit']:
        rec_file = next((p['file'] for p in d['products'] if p['class'] == 'peelqa_diffscale_record'), '')
        out.append(f'The reasons for each source are in <code>{esc(rec_file)}</code>.')
    a, x = d['all_subbands'], d['fixed_slope']
    if a['status'] != 'measured':
        out.append('The fit over all subbands gives no measurement.')
    rows = [('above_40MHz', h, h.get('sources')), ('all_subbands', a, a['sources']),
            ('fixed_slope', dict(x, beta=None), a['sources'])]
    titles = {k: t.format(beta=ds.FIXED_BETA) for k, t in FITS}
    if d['refit']:
        titles['above_40MHz'] += ' (refit without the highest)'
    tab = table([('fit', lambda r: esc(titles[r[0]])), ('sources', lambda r: esc(', '.join(r[2] or [])) or '&ndash;'),
                 ('diffractive scale, 60 MHz (m)', lambda r: _pm(r[1], 'r_diff_60MHz_m', 'r_diff_60MHz_err_widened_jackknife_m', ',.0f')),
                 ('diffractive scale, 150 MHz (m)', lambda r: _pm(r[1], 'r_diff_150MHz_m', 'r_diff_150MHz_err_widened_jackknife_m',
                                                                  ',.0f')),
                 ('slope', lambda r: _pm(r[1], 'beta', 'beta_err_widened_jackknife', '.2f')),
                 ('D(1 km, 60 MHz) (rad\u00b2)', lambda r: _pm(r[1], 'D1km_60MHz_vertical_rad2',
                                                              'D1km_60MHz_vertical_err_widened_jackknife_rad2', '.2g')),
                 ('percentile', lambda r: percentile(r[0], own, pop, refits))], rows)
    lb = d['low_band_excess']
    low = (f'Low-band excess: {num(lb["ratio"], ".1f")}, the phase structure of {esc(lb["source"])} below 40 MHz relative to that '
           f'above, both scaled to 60 MHz (about 1 = turbulence alone; larger = something else adds phase at low frequency). A '
           f'diagnostic: it removes nothing.' if lb.get('ratio') is not None else
           f'Low-band excess: not measured ({esc(lb.get("reason") or "no value")}).')
    ex = d.get('exclusion') or {}
    if ex.get('hour_excluded_full'):
        out.append('<b>This hour is excluded by data_decisions.csv</b>: measured, not ranked.')
    elif ex.get('excluded_subbands'):
        out.append(f'Excluded by data_decisions.csv: {esc(", ".join(ex["excluded_subbands"]))}.')
    return '<p>' + ' '.join(out) + '</p>\n' + tab + f'\n<p>{low}</p>\n' + NOTE.format(
        beta=ds.FIXED_BETA, refits='' if refits else '; a refit is not ranked and not counted')


def _bands(rec):
    """What the subbands without a full measurement are missing, each named."""
    out = []
    none = [e for e in rec['band_hours'] if e['status'] == 'no solutions']
    plain = [e['subband'] for e in none if e['reason'] == f'no peel solutions saved for {e["subband"]}']
    if plain:
        out.append(f'No peel solutions saved for {esc(", ".join(plain))}.')
    out += [f'{esc(e["reason"][:1].upper() + e["reason"][1:])}.' for e in none if e['subband'] not in plain]
    out += [f'Peel measurement of {esc(b)} failed: {esc(why)}.' for b, why in rec['refused_subbands'].items()]
    return out


def _section(item, CFG, chain_record, out_root):
    from exopipe.phase3 import cli
    from exopipe.phase3.lib.peelqa import stages
    from exopipe.phase3.steps import peelqa as mod
    root = CFG.paths.PEEL_QA_ROOT
    entry = _closing_entry(chain_record)
    if (entry is None or entry.get('status') == 'refused') and cli._guard_out(root, 'peelqa:epoch', mod) is not None:
        return ('<p>The measurement is not switched on yet (its allowance key <code>peelqa:epoch</code> is not entered).</p>\n')
    path = stages.hour_record_path(root, item)
    rec = stages.read_hour_record(path)
    if entry is not None and (entry.get('status') not in ('done', 'no-input', 'refused') or rec is None
                              or rec['run_utc'] < entry['started']):
        there = '' if rec is None else (
            f' {"An earlier measurement of this hour" if rec["run_utc"] < entry["started"] else "The record it wrote before it ended"}'
            f', of {esc(rec["run_utc"])}, is in <code>{esc(path)}</code>.')
        return f'<p><b>Peel measurement failed</b>: {esc(_why(entry, root, item, CFG))}.{there}</p>\n'
    if rec is None:
        return f'<p>No measurement of this hour is recorded (<code>{esc(path)}</code>).</p>\n'
    if rec['status'] == stages.HOUR_NONE:
        return '<p>No peel solutions saved for this hour, in any subband: nothing was measured.</p>\n'
    out = [f'<b>Peel measurement failed</b>: {esc(rec["reason"])}.'] if rec['status'] == stages.HOUR_REFUSED else []
    out.append(f'{rec["n_measurements"]} of {len(rec["band_hours"])} subbands measured.')
    out += _bands(rec)
    d = rec['diffractive_scale']
    if d and d.get('reused'):
        out.append(f'Already measured on {esc(d["made_utc"])} from the same solution files.')
    html = '<p>' + ' '.join(out) + '</p>\n'
    if d and not d['refused']:
        html += _values(rec, population(root, os.path.join(out_root, 'notify', CFG.peelqa.POPULATION)), CFG)
    return html


def report(item, CFG, chain_record, out_root):
    """The section's HTML. A section that cannot be built says so: it never costs the hour its email."""
    try:
        body = _section(item, CFG, chain_record, out_root)
    except Exception as e:      # noqa: BLE001 - any fault of this section is named in it, and the email goes out
        body = f'<p><b>Peel measurement</b>: this section could not be built ({esc(type(e).__name__)}: {esc(e)}).</p>\n'
    return TITLE + body
