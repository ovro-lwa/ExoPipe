"""The email's section on the ionosphere's diffractive scale, measured from the hour's sky peel solutions (steps/peelqa.py; design
PEEL_QA_IN_V2_DESIGN_20261217.md 3.2). Read from the hour record that step writes; nothing is measured here.

The section is never left out: it holds the values, or one line that says why there are none (not switched on, failed or killed,
no peel solutions saved, no record of this hour). It speaks of the diffractive scale only: the step's second measurement, of the
beam, is not reported in the email, so a reason that comes from it is put in neutral words (_quote)."""
import glob
import json
import os
import re

from exopipe.phase3.lib.notify.block import esc, num, table

TITLE = '<h4>Ionosphere from the peel solutions: diffractive scale</h4>\n'
NOTE = ('<p><small>The diffractive scale is the distance between two antennas over which the phase of the ionosphere differs by 1 '
        'radian rms, toward the zenith; the smaller it is, the more disturbed the ionosphere. D(1 km) is the phase structure '
        'function (the mean square of that difference) at 1 km and 60 MHz, and the slope is the power of the distance it grows '
        'with (5/3 = 1.67 for Kolmogorov turbulence). The scale is D(1 km) extrapolated with the slope, so an uncertain slope '
        'makes it uncertain without bound: the last row holds the slope at {beta} instead, and no error is computed for it. '
        'It is given at {freqs} MHz by the one fitted power law. At a frequency outside the subbands used, the value or limit is carried '
        'outside the band it was fitted in: always at 23 MHz for the fit above 40 MHz, and at 73 MHz where the subbands used end below it. '
        '&ldquo;Extrapolated&rdquo; marks a scale longer than the longest baselines ({array:.1f} km): the power law measured '
        'inside the array, carried beyond it. '
        'Errors are 1 sigma, from leaving out one 10-minute block at a time and widened as calibrated on synthetic hours. '
        'Percentile: by the scale at 60 MHz, among the processed hours measured this way, 0 = the calmest, 100 = the most disturbed{refits}; a lower '
        'limit is not a measurement, and is neither ranked nor counted.</small></p>\n')
OLDER_CELL = 'not given by the older version'         # a scale at a frequency that the fit's version of the tool did not quote
BY_HAND = 'To measure the hour by hand: <code>exopipe3 peelqa --epochs {item}</code>.'
POPULATION_FORMAT = 2       # of an hour's line in the population file (_entry): a line of another one is made again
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


def _quote(text):
    """A reason written by the step or its tools, for the email: escaped, and without the word beam."""
    text = re.sub(r'(?i)(antenna[ _-])?beam[ _-]?response', 'per-antenna amplitudes', str(text))
    return esc(re.sub(r'(?i)beam', 'antenna pattern', text))


def _run_reason(entry, root, item):
    """Why the step's run for this hour stopped outside every unit (too little free space for its products, for one), from the
    run's summary; None when no summary since the closing step began says it."""
    from exopipe.phase3.lib.peelqa import stages
    began, said = re.sub('[-:]', '', entry['started']), None
    for p in sorted(glob.glob(os.path.join(root, '_records', stages.STEP, '_runs', f'{stages.STEP}_*.json'))):
        if os.path.basename(p).split('_')[1] < began:                # <step>_<YYYYmmddTHHMMSSZ>_<host>_<pid>.json
            continue
        try:
            with open(p) as f:
                r = json.load(f)
        except (OSError, ValueError):
            continue
        if any(item in str(a) for a in r.get('argv') or []):
            said = r.get('reason') or said
    return said


def _why(entry, root, item, CFG):
    """Why the closing step ended without an hour record of its own: its units' reasons, else its run's, and how the process
    ended."""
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
    said = said or [x for x in [_run_reason(entry, root, item)] if x]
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
        how = None if said else f'exit code {rc}'                    # the code says less than the reason
    return '; '.join(said + [how] * bool(how))


def _scales(rec):
    """{fit: diffractive scale at 60 MHz in m, or None} of an hour record, and whether its fit above 40 MHz is a refit."""
    d = rec.get('diffractive_scale') or {}
    if not d.get('products'):
        return {k: None for k, _t in FITS}, False
    return {'above_40MHz': d['headline'].get('r_diff_60MHz_m'), 'all_subbands': d['all_subbands'].get('r_diff_60MHz_m'),
            'fixed_slope': d['fixed_slope'].get('r_diff_60MHz_m')}, bool(d['refit'])


def _entry(rec):
    """An hour's line of the population: its scales, what keeps it out of percentiles, and the subbands its fit holds. Whether
    it is excluded is not kept: data_decisions.csv is read when the ranking is made (_excluded)."""
    v, refit = _scales(rec)
    held = (rec.get('diffractive_scale') or {}).get('input_sha256') or {}
    return dict(v, refit=refit, injected=bool(rec.get('injected')), subbands=sorted(held))


def _excluded(item, subbands, now):
    """Whether the exclusion list ``now`` excludes the hour: as a whole (Full), or a subband that its fit holds."""
    lst, date = item.split('_', 1)
    return any(now.is_excluded(lst, scope, date) for scope in ['Full'] + list(subbands))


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
        item, stamp = os.path.basename(p)[len(stages.STEP) + 1:-len('.json')], [POPULATION_FORMAT, st.st_size, st.st_mtime_ns]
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
    """The table cell: where this hour's scale lies among the processed hours, or why it is not ranked. ``own`` and the lines of
    ``pop`` are _entry's with 'excluded' added; ``pop`` None = the exclusion list cannot be read: nothing is ranked."""
    from exopipe.phase3.lib.notify.qa import midrank
    def counts(e):
        return not e['excluded'] and not e['injected'] and (refits_count or not (e['refit'] and fit == 'above_40MHz'))
    if own[fit] is None:
        return '&ndash;'
    if pop is None:
        return 'not ranked: data_decisions.csv cannot be read'
    if not counts(own):
        return 'not ranked: ' + ('the hour is excluded' if own['excluded'] else 'a refit' if own['refit'] else 'injected data')
    vals = [-e[fit] for e in pop.values() if e[fit] is not None and counts(e)]
    p = midrank(-own[fit], vals)                                     # the larger the scale, the calmer the hour
    return '&ndash;' if p is None else f'{p:.0f} (among {len(vals):,} hours)'


def _pm(v, k, err, fmt):
    e = v.get(err)
    return num(v.get(k), fmt) + (f' &plusmn; {num(e, fmt)}' if e is not None else '')


def _scale(v, mhz, limit=None, beside=None):
    """A diffractive scale at ``mhz`` MHz: the value with its error, or the lower limit; marked where it is longer than the array.
    ``beside``: the lower limit that a value with a large error has beside it.  Where the bound on D(1 km) allows no limit at this
    frequency the cell says so, and it says so where the fit is of an older version that gives no value here."""
    from exopipe.phase1 import diffractive_scale as ds
    k = f'r_diff_{mhz}MHz'
    if (k + '_m' if limit is None else k + '_lower_m') not in (v if limit is None else limit):
        return OLDER_CELL
    m = v[k + '_m'] if limit is None else limit[k + '_lower_m']
    if limit and m is None:
        return 'no lower limit: may be below 1 km'
    cell = f'&ge; {num(m, ",.0f")}' if limit else _pm(v, k + '_m', k + '_err_widened_jackknife_m', ',.0f')
    return cell + (' (extrapolated)' if ds.extrapolated(m) else '') + (f'; {_scale(v, mhz, beside)}' if beside else '')


def _freqs():
    """The frequencies the diffractive scale is quoted at, in MHz: '23, 46 and 73'."""
    from exopipe.phase1 import diffractive_scale as ds
    *some, last = [f'{f / 1e6:.0f}' for f in ds.QUOTED_FREQS_HZ]
    return f'{", ".join(some)} and {last}'


def _limit_text(x, d):
    """The sentences on an hour whose headline is a lower limit.  The stated confidence belongs to this hour's own scale and to
    nothing else: of the bound on D(1 km) they say how often it held in the test."""
    from exopipe.phase1 import diffractive_scale as ds
    h, held, r60 = d['headline'], ds.LIMIT_CALIBRATION['held_expected_D1km'], x['r_diff_60MHz_lower_m']
    failing = '; '.join(f'{n}: {", ".join(b)}' for n, b in h['data_problem_subbands'].items() if b)
    left = x['sources_without_noise_value']
    return (f'<b>A lower limit, not a measurement</b>: toward {esc(x["source"])} (mean elevation {x["elevation_mean_deg"]:.0f} deg) '
            f'this hour\'s own diffractive scale at 60 MHz was at least {r60:,.0f} m ({x["r_diff_of_the_hour_confidence"]:.0%} confidence)'
            + (f', extrapolated beyond the longest baselines ({ds.BIN_MAX_M / 1e3:.1f} km)' if ds.extrapolated(r60) else '')
            + f'. It comes from the phase structure function D at {esc(x["subband"])}, {x["minutes_used"]:.0f} minutes of snapshots, '
            + ('read at 1 km' if x['read_at_m'] == ds.D_AT_M else
               f'read at {x["read_at_m"]:.0f} m, as the longer baselines are missing, and carried to 1 km with the steepest slope possible '
               f'({ds.LIMIT_SLOPE:g})')
            + ', with its noise left in. Noise can only make D larger than the ionosphere\'s own; the one exception is a constant '
            'contaminating signal as strong as the source, which holds the phase still and makes D smaller. The bound on D(1 km) in the '
            f'table does not have that confidence: in the test with the noise of real hours it held for the D(1 km) expected of the turbulence in '
            f'{held["all"]:.0%} of the hours ({held["at_0.1_to_0.5_rad2"]:.0%} at 0.1 to 0.5 rad\u00b2'
            + (f', {held["hours_of_30_minutes"]:.0%} with 30 minutes of an hour' if x['minutes_used'] < 50 else '') + '). '
            + (f'Not compared, as they have no XX - YY noise value: {esc(", ".join(left))}. ' if left else '')
            + f'Why there is no measured value: {_quote(h["no_value_status"])}' + (f' (failing: {_quote(failing)})' if failing else '') + '.')


def _exclusions(item, d, own, pop):
    """([the sentences on data_decisions.csv], the hour's line and the population, with each hour's exclusion as the list has it
    now, not as it was when the hour was measured, [the subbands that the fit holds and the list excludes now])."""
    from exopipe.phase3.core import exclusions
    try:
        now = exclusions.load()
    except Exception as e:      # noqa: BLE001 - without the list no hour is ranked; the hour's own values are still shown
        said = f'<b>data_decisions.csv cannot be read</b> ({_quote(e)}): the hour is not ranked.'
        return [said], dict(own, excluded=False), None, []
    lst, date = item.split('_', 1)
    own = dict(own, excluded=_excluded(item, own['subbands'], now))
    out = ['<b>This hour is excluded by data_decisions.csv</b>: measured, not ranked.'] if own['excluded'] else []
    left_out = d['subbands_excluded']
    if left_out:
        out.append(f'Left out of the fits, as excluded by data_decisions.csv: {esc(", ".join(left_out))}.')
    late = [b for b in own['subbands'] if now.is_excluded(lst, b, date)]
    back = [b for b in left_out if not now.is_excluded(lst, b, date)]
    if late:
        out.append(f'Excluded after the fit was made: {esc(", ".join(late))}. The fit still holds this data, so its values are not '
                   'shown.')
    if back:
        out.append(f'No longer excluded, and not in the fit: {esc(", ".join(back))}.')
    if late or back:
        out.append(f'To fit the hour again: <code>exopipe3 peelqa --epochs {esc(item)}</code>.')
    return out, own, {i: dict(e, excluded=_excluded(i, e['subbands'], now)) for i, e in pop.items()}, late


def _left_out(h, source, status):
    """The subbands that a refit leaves out; each with what is wrong with it where these are bad subbands."""
    from exopipe.phase1 import diffractive_scale as ds
    from exopipe.phase3.lib.peelqa import stages
    if status != ds.MEASURED_GOOD:
        return ', '.join(h['subbands_left_out'][source])
    return ', '.join(f'{", ".join(bands)} ({why})' for bands, why in stages.by_reason(h['left_out_reasons'][source]))


def _span(bands):
    return f'{bands[0][:-len("MHz")]}-{bands[-1][:-len("MHz")]} MHz'


def _limit_above_value(h, beside, x):
    """[the sentence on a value below the lower limit beside it], [] where the limit is not above the value: the source and mean
    elevation of each, and whether the error of the value covers the difference.  The hour's record holds the elevation of the
    limit's source and of the headline's first source (in ``x``, the low-band excess); of any other source it says so."""
    value, limit, err = h['r_diff_60MHz_m'], beside['r_diff_60MHz_lower_m'], h['r_diff_60MHz_err_widened_jackknife_m']
    if limit <= value:
        return []
    el = {beside['source']: beside['elevation_mean_deg'], x.get('source'): x.get('source_elevation_deg')}

    def seen(n):
        return esc(n) + (' (elevation not in the hour\'s record)' if el.get(n) is None else f' (mean elevation {el[n]:.0f} deg)')
    return [f'<b>The value lies below this limit</b>: at 60 MHz the value, {value:,.0f} m, is from {" and ".join(map(seen, h["sources"]))}, the limit, '
            f'{limit:,.0f} m, from {seen(beside["source"])}; the error of the value, {err:,.0f} m, '
            f'{"covers" if err >= limit - value else "does not cover"} the difference of {limit - value:,.0f} m.']


def _values(item, rec, pop, CFG):
    """The section's text for an hour with a fit."""
    from exopipe.phase1 import diffractive_scale as ds
    d = rec['diffractive_scale']
    h, refits = d['headline'], CFG.peelqa.REFITS_IN_AVERAGES_AND_PERCENTILES
    excluded, own, pop, late = _exclusions(item, d, _entry(rec), pop)
    if late:                                        # an excluded cell gives no number (data_decisions.csv is absolute)
        return '<p>' + ' '.join(excluded) + '</p>\n'
    titles = {k: t.format(beta=ds.FIXED_BETA) for k, t in FITS}
    out, x40 = [], h.get('lower_limit')                         # (a record of an older version of the tool has no such key)
    if x40:
        out.append(_limit_text(x40, d))
    elif d['refit']:
        left = '; '.join(f'{_left_out(h, n, d["status"])} for {n}' for n, b in h['subbands_left_out'].items() if b)
        out.append(f'<b>This is a refit</b>: {_quote(d["status"])}. The fit leaves out {_quote(left)}.')
    else:
        out.append(f'Status: {_quote(d["status_text"])}.')
    far = d.get('outer_antennas_missing')                       # (an older record has no such key)
    if far:
        out.append(f'The outer antennas are missing at {esc(", ".join(far))}: the longest baselines there are {max(far.values()):.0f} m.')
    beside = h.get('limit_beside_value')                        # (nor this one)
    if beside:
        out.append(f'The error of the diffractive scale at 60 MHz is more than {ds.LIMIT_BESIDE_ABOVE_ERROR:.0%} of its value, so the lower limit '
                   f'stands beside it: at 60 MHz at least {beside["r_diff_60MHz_lower_m"]:,.0f} m toward {esc(beside["source"])} '
                   f'({beside["r_diff_of_the_hour_confidence"]:.0%} confidence).')
        out += _limit_above_value(h, beside, d['low_band_excess'])
    if not h['fit']:
        rec_file = next((p['file'] for p in d['products'] if p['class'] == 'peelqa_diffscale_record'), '')
        out.append(f'The reasons for each source are in <code>{esc(rec_file)}</code>.')
    a, x = d['all_subbands'], d['fixed_slope']
    if not all(f'{q}_m' in h for q in ds.QUOTED_SCALES):
        out.append(f'<b>This fit is of an older version</b>, {_quote(d["version"])}, which does not give the diffractive scale at {_freqs()} MHz. '
                   f'At 60 MHz it is, in m: {titles["above_40MHz"]}, {_scale(h, 60, x40, beside)}; {titles["all_subbands"]}, {_scale(a, 60)}; '
                   f'{titles["fixed_slope"]}, {_scale(x, 60)}.')
    if a['status'] != 'measured':
        out.append('The fit over all subbands gives no measurement.')
    rows = [('above_40MHz', h, [x40['source']] if x40 else h.get('sources')), ('all_subbands', a, a['sources']),
            ('fixed_slope', dict(x, beta=None), a['sources'])]

    def lim(r):
        return x40 if r[0] == 'above_40MHz' else None
    if d['refit']:
        titles['above_40MHz'] += f' (refit without the {"bad" if d["status"] == ds.MEASURED_GOOD else "highest"})'
    tab = table([('fit', lambda r: esc(titles[r[0]])), ('sources', lambda r: esc(', '.join(r[2] or [])) or '&ndash;'),
                 *[(f'diffractive scale, {f / 1e6:.0f} MHz (m)', lambda r, mhz=f'{f / 1e6:.0f}':
                    _scale(r[1], mhz, lim(r), beside if r[0] == 'above_40MHz' else None)) for f in ds.QUOTED_FREQS_HZ],
                 ('slope', lambda r: _pm(r[1], 'beta', 'beta_err_widened_jackknife', '.2f')),
                 ('D(1 km, 60 MHz) (rad\u00b2)', lambda r: f'&le; {num(x40["D1km_60MHz_vertical_upper_rad2"], ".2g")}' if lim(r) else
                  _pm(r[1], 'D1km_60MHz_vertical_rad2', 'D1km_60MHz_vertical_err_widened_jackknife_rad2', '.2g')),
                 ('percentile', lambda r: 'not ranked: a lower limit' if lim(r) else percentile(r[0], own, pop, refits))], rows)
    lb = d['low_band_excess']
    low = (f'Low-band excess: {num(lb["ratio"], ".1f")}, the phase structure of {esc(lb["source"])} at '
           f'{_span(ds.LOW_BAND_EXCESS_LOW)} divided by that at {_span(ds.LOW_BAND_EXCESS_REFERENCE)}, at baselines near '
           f'{ds.LOW_BAND_EXCESS_AT_M:g} m, each scaled to 60 MHz (about 1 = turbulence alone; larger = something else adds phase '
           f'at low frequency). A diagnostic: it removes nothing.' if lb.get('ratio') is not None else
           f'Low-band excess: not measured ({_quote(lb.get("reason") or "no value")}).')
    out += excluded
    return '<p>' + ' '.join(out) + '</p>\n' + tab + f'\n<p>{low}</p>\n' + NOTE.format(
        beta=ds.FIXED_BETA, freqs=_freqs(), array=ds.BIN_MAX_M / 1e3, refits='' if refits else '; a refit is not ranked and not counted')


def _none(rec):
    """The subbands without peel solutions, those with the same reason in one sentence; last, where they were looked for."""
    from exopipe.phase3.lib.peelqa import stages
    none = {e['subband']: e['reason'].replace(e['subband'], '{}') for e in rec['band_hours'] if e['status'] == stages.BAND_NONE}
    out = []
    for bands, why in stages.by_reason(none):
        text = why.replace('{}', ', '.join(bands))
        out.append(f'{_quote(text[:1].upper() + text[1:])}.')
    if none:
        at, runs = rec['solutions'], rec['solutions']['phase1_runs']
        out.append(f'Searched: <code>{esc(at["searched"])}</code> ('
                   + (f'Phase 1 run{"s" if len(runs) > 1 else ""} {esc(", ".join(runs))}' if runs else
                      'no Phase 1 run of this hour there') + ').')
    return out


def _bands(rec):
    """What the subbands without a full measurement are missing, each named, and which measurements are earlier ones."""
    from exopipe.phase3.lib.peelqa import stages
    out = _none(rec)
    for bands, why in stages.by_reason(rec['refused_subbands']):
        if why not in rec['reason']:                # else the section's first sentence has said it (stages.measure_hour)
            out.append(f'Peel measurement of {esc(", ".join(bands))} failed: {_quote(why)}.')
    kept = {}
    for e in rec['band_hours']:
        for tool, r in e['reductions'].items():
            if r['kept']:
                kept.setdefault((tool, r['kept'], r['measured_utc'][:10]), []).append(e['subband'])
    out += [f'Kept from an earlier measurement of {esc(day)}, {_quote(stages.TOOLS[tool][1])} of {esc(", ".join(bands))}: '
            f'{_quote(why)}.' for (tool, why, day), bands in kept.items()]
    return out


def _section(item, CFG, chain_record, out_root):
    from exopipe.phase1 import diffractive_scale as ds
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
        return (f'<p><b>Peel measurement failed</b>: {_quote(_why(entry, root, item, CFG))}.{there} It is not repeated by itself. '
                f'{BY_HAND.format(item=esc(item))}</p>\n')
    if rec is None:
        return f'<p>No measurement of this hour is recorded (<code>{esc(path)}</code>).</p>\n'

    def earlier(verb):
        """The sentence for a record that this email's own closing steps did not write: a job submitted before the measurement was
        one of them, or an email sent by hand."""
        return [] if entry is not None else [f'{verb} in an earlier run, at {esc(rec["written_utc"])}.']
    if rec['status'] == stages.HOUR_NONE:
        plain = all(e['reason'] == f'no peel solutions saved for {e["subband"]}' for e in rec['band_hours'])
        said = _none(rec)
        if plain:                                   # one sentence for the hour, and where the solutions were looked for
            said = ['No peel solutions saved for this hour, in any subband: nothing was measured.', said[-1]]
        else:
            said = ['Nothing was measured.'] + said
        return '<p>' + ' '.join(earlier('Looked for') + said) + '</p>\n'
    out = earlier('Measured')
    if rec['status'] == stages.HOUR_REFUSED:
        out.append(f'<b>Peel measurement failed</b>: {_quote(rec["reason"])}.')
    out.append(f'{rec["n_measurements"]} of {len(rec["band_hours"])} subbands measured.')
    out += _bands(rec)
    d = rec['diffractive_scale'] or {}
    if d.get('not_made'):
        out.append(f'No fit: {_quote(d["not_made"])}.')
    elif d.get('kept'):
        older = '' if d['version'] == ds.STEP_VERSION else f', made by the older version {_quote(d["version"])}'
        out.append(f'<b>The values below are from the earlier fit</b>, of {esc(d["made_utc"])}{older}.')
    elif d.get('reused'):
        out.append(f'Already measured on {esc(d["made_utc"])} from the same solution files.')
    html = '<p>' + ' '.join(out) + '</p>\n'
    if d.get('products'):
        html += _values(item, rec, population(root, os.path.join(out_root, 'notify', CFG.peelqa.POPULATION)), CFG)
    return html


def report(item, CFG, chain_record, out_root):
    """The section's HTML. A section that cannot be built says so: it never costs the hour its email."""
    try:
        body = _section(item, CFG, chain_record, out_root)
    except Exception as e:      # noqa: BLE001 - any fault of this section is named in it, and the email goes out
        body = f'<p><b>Peel measurement</b>: this section could not be built ({_quote(type(e).__name__)}: {_quote(e)}).</p>\n'
    return TITLE + body
