"""The work of `exopipe3 peelqa`: which solution file each subband of the hour is measured from, the two reductions of each file
(one read), the hour's fit and beam summary, and the hour record the email reads.

Layout under --out:
  <LST>/<date>/reduced/       the two reductions of each band-hour (diffscaleReduced_*.npz, antrespReduced_*.npz)
  <LST>/<date>/               the hour's products of the two tools, and peelqa_<LST>_<date>.json, the hour record
  <LST>/<date>/superseded/    what a later run replaced, moved there and never deleted (<run id>/)
The tools read a folder and its reduced/ only, never deeper, so their own commands (`diffractive_scale refit`, `beam_response
combine`) work on this tree as it is and never see superseded/.
"""
import glob
import hashlib
import json
import os

from exopipe.phase1 import beam_response as br
from exopipe.phase1 import diffractive_scale as ds
from exopipe.phase3.core import injected, inputs, record, validate

STEP = 'peelqa'
SCHEMA = 1                                      # of the hour record
REDUCED_DIR = 'reduced'
SUPERSEDED_DIR = 'superseded'

# the two measurements of a band-hour: their name in the records, in words, and the product class of the reduction
TOOLS = {'diffractive_scale': (ds, 'the diffractive scale', 'peelqa_diffscale_reduced'),
         'beam_response': (br, 'the beam response', 'peelqa_antresp_reduced')}

# a band-hour's state in the hour record
BAND_MEASURED, BAND_ALREADY, BAND_NONE, BAND_REFUSED = 'measured', 'already measured', 'no solutions', 'refused'
# the hour's
HOUR_MEASURED, HOUR_NONE, HOUR_REFUSED = 'measured', 'no peel solutions saved', 'refused'


# =================================================================================================================================
# which file
# =================================================================================================================================
def solutions_root(CFG):
    return CFG.peelqa.SOLUTIONS_ROOT or CFG.paths.PHASE1_ROOT


def solution_name(band, date, lst):
    return f'{band}_{date}_{lst}_sky.npz'


def select_inputs(lst, date, CFG):
    """([one entry per subband of the hour], where): the solution file each subband is measured from.

    A subband can have several Phase 1 runs. The one used is the run the hour's images were made from: the run Phase 2 names for
    the subband in the log of the hour's latest Science directory (core/inputs.phase2_phase1_runs, the pipeline's one reader of
    it). Without such a log (Phase 2 has not run, or not on this tree) a subband with one run has no choice to make, and one with
    solutions in several runs is refused: nothing says which of them made the images.
    An entry is {subband, phase1_run, path, state, reason}: state None = the file is there; BAND_NONE = no solutions saved;
    BAND_REFUSED = there are some, but not one that can be told to be the hour's."""
    root = solutions_root(CFG)
    night = os.path.join(root, lst, date)
    runs = sorted(os.path.basename(d) for d in glob.glob(os.path.join(night, 'Run_*')) if os.path.isdir(d))
    sci = inputs.latest_science_dir(lst, date, CFG.paths.PHASE2_ROOT)
    named = inputs.phase2_phase1_runs(sci) if sci else {}
    where = {'solutions_root': root, 'phase1_runs': runs, 'phase2_run': sci, 'phase2_log_names_runs': bool(named),
             'rule': "the Phase 1 run that Phase 2's log names for the subband" if named else
                     'no Phase 2 log names the Phase 1 runs: the only run of the subband'}

    def path_of(run, sb):
        return os.path.join(night, run, sb, 'peeling_solutions', solution_name(sb, date, lst))
    out = []
    for sb in CFG.instrument.ALL_SUBBANDS:
        e = {'subband': sb, 'phase1_run': None, 'path': None, 'state': None, 'reason': ''}
        out.append(e)
        holders = [r for r in runs if os.path.isfile(path_of(r, sb))]
        none = f'no peel solutions saved for {sb}'
        if named:
            run = named.get(sb)
            if run:
                e.update(phase1_run=run, path=path_of(run, sb))
                if run not in holders:
                    e.update(state=BAND_NONE, reason=f"{none} in {run}, the Phase 1 run the hour's images are from"
                             + (f' ({", ".join(holders)} holds some)' if holders else ''))
            elif holders:
                e.update(state=BAND_REFUSED, reason=f"Phase 2's log names no Phase 1 run of {sb} ({', '.join(holders)} holds "
                                                    f'solutions); it is read for names of the form Run_YYYYMMDD_HHMMSS only')
            else:
                e.update(state=BAND_NONE, reason=none)
        elif len(holders) == 1:
            e.update(phase1_run=holders[0], path=path_of(holders[0], sb))
            others = [r for r in runs if r != holders[0] and os.path.isdir(os.path.join(night, r, sb))]
            if others:
                # another run of the subband without solutions may be the one the images are from
                e.update(state=BAND_REFUSED, reason=f'{sb} has Phase 1 runs {", ".join(sorted(others + holders))} and no Phase '
                                                    f"2 log says which of them made the hour's images")
        elif holders:
            e.update(state=BAND_REFUSED, reason=f'peel solutions of {sb} in {len(holders)} Phase 1 runs ({", ".join(holders)}) '
                                                f"and no Phase 2 log says which of them made the hour's images")
        else:
            e.update(state=BAND_NONE, reason=none)
    return out, where


# =================================================================================================================================
# one band-hour
# =================================================================================================================================
def _json(o):
    return json.loads(json.dumps(o, sort_keys=True, default=str))


def band_tools():
    """What makes two reductions of one file the same measurement: each tool's version and settings."""
    return _json({'diffractive_scale': {'version': ds.REDUCE_STEP_VERSION, 'settings': ds._settings(fit=False)},
                  'beam_response': {'version': br.STEP_VERSION, 'settings': br._settings()}})


def _outputs_pass(outputs):
    """Every file a record lists is there and passes its content tests now."""
    return bool(outputs) and all(
        os.path.isfile(o['path']) and all(t['passed'] for t in validate.run(o['class'], o['path'], **(o.get('ctx') or {})))
        for o in outputs)


def already_measured(run, unit, sel):
    """The done record of an earlier run that measured this band-hour from the same file, or None. The same file: the same path,
    size and modification time (a file removed since the measurement counts as the same: its products are what is left of it).
    The same measurement: both tools' versions and settings, and an injected run is never taken for a real one. The products must
    exist and pass their content tests again. This does not need --resume: a retried hour runs its closing steps again, and
    reading 9 GB a second time would change nothing. --fresh measures again."""
    if run.fresh:
        return None
    try:
        rec = record.load_record(run.out_root, STEP, unit)
    except (OSError, ValueError):
        return None
    m = ((rec or {}).get('meta') or {}).get('measurement') or {}
    if (rec or {}).get('status') != 'done' or not m.get('both_passed') or m.get('tools') != band_tools() \
            or bool(record.injected(rec)) != injected.active():
        return None
    path = m['input']['path']
    if sel['state'] is None:
        if path != sel['path'] or not record.same_fingerprint(m['input'], record.fingerprint(path, 0)):
            return None
    elif sel['state'] != BAND_NONE or os.path.exists(path) or (sel['path'] and sel['path'] != path):
        return None
    return rec if _outputs_pass(rec.get('outputs')) else None


def _move_aside(paths, hour_dir, run):
    """Move files into <hour_dir>/superseded/<run id>/ (never delete them)."""
    if not paths:
        return
    d = os.path.join(hour_dir, SUPERSEDED_DIR, run.run_id)
    os.makedirs(d, exist_ok=True)
    for p in paths:
        dst = os.path.join(d, os.path.basename(p))
        if os.path.lexists(dst):
            raise record.Refusal(f'{dst} exists: {p} is not moved over it')
        os.replace(p, dst)


def _file(path):
    with open(path, 'rb') as f:
        raw = f.read()
    return {'file': os.path.basename(path), 'sha256': hashlib.sha256(raw).hexdigest(), 'size_bytes': len(raw)}


def measure_band(run, item, sel, hour_dir, positions_cache):
    """One band-hour: read its file once, write both reductions. Returns its entry of the hour record. The unit's record says in
    meta 'measurement' that BOTH reductions passed their content tests, and of which file (path, sha256, size, modification time):
    what a later rule on removing solution files can rely on."""
    lst, date = item.split('_', 1)
    sb, path = sel['subband'], sel['path']
    unit = f'{item}.{sb}'
    entry = {'subband': sb, 'phase1_run': sel['phase1_run'], 'status': None, 'reason': '', 'input': None, 'reductions': {},
             'both_passed': False}
    meta = dict(lst=lst, date=date, subband=sb, phase1_run=sel['phase1_run'])
    old = already_measured(run, unit, sel)
    if old:
        m = old['meta']['measurement']
        gone = '' if sel['state'] is None else ' (the solution file has been removed since)'
        u = run.unit(unit, **meta)              # not opened: the done record of the measurement stays as it is
        u.status, u.reason = 'skipped-valid', f'already measured {old["finished"]}{gone}'
        entry.update(status=BAND_ALREADY, reason=u.reason, phase1_run=old['meta'].get('phase1_run'), input=m['input'],
                     reductions=m['reductions'], both_passed=True)
        return entry
    with run.unit(unit, **meta) as u:
        if sel['state'] == BAND_NONE:
            raise record.NoInput(sel['reason'])
        if sel['state'] == BAND_REFUSED:
            raise record.Refusal(sel['reason'])
        before = record.fingerprint(path, 0)
        entry['input'] = dict(before, path=path)            # said of a refused file too; the sha256 comes with the read
        try:
            pf = ds.read_peel_file(path)        # the one read (an ordinary one; never a memory map)
        except ds.DiffScaleRefusal as e:
            u.add_input(path)
            raise record.Refusal(f'the solution file is not usable: {e}')
        if not record.same_fingerprint(before, record.fingerprint(path, 0)):
            raise record.Refusal(f'{path} changed while it was read')
        entry['input']['sha256'] = pf['sha256']
        u.add_input(path, extra={'sha256': pf['sha256']})
        reduced_dir = os.path.join(hour_dir, REDUCED_DIR)
        made, failed = {}, {}
        for name, (tool, words, cls) in TOOLS.items():
            try:
                made[name] = tool.reduce_opened(pf, reduced_dir, positions_cache=positions_cache)[:2]
            except ds.DiffScaleRefusal as e:
                failed[name] = f'{words}: {e}'
        del pf
        _move_aside([d for d, _raw in made.values() if os.path.lexists(d)], hour_dir, run)
        if made:
            ds.place_together(dict(made.values()))
        for name, (dst, _raw) in made.items():
            u.add_output(dst, TOOLS[name][2], band=sb, date=date, lst=lst, input_sha256=entry['input']['sha256'])
            bad = [t for t in u.tests if not t['passed'] and t['path'] == os.path.abspath(dst)]
            if bad:
                failed[name] = f'{TOOLS[name][1]}: ' + '; '.join(f'{t["name"]}: {t["detail"]}' for t in bad)
            else:
                entry['reductions'][name] = _file(dst)
        entry['both_passed'] = not failed and set(entry['reductions']) == set(TOOLS)
        u.meta['measurement'] = {'input': entry['input'], 'reductions': entry['reductions'], 'tools': band_tools(),
                                 'both_passed': entry['both_passed']}
        if failed:
            raise record.Refusal('; '.join(failed.values()))
    entry.update(status={'done': BAND_MEASURED, 'no-input': BAND_NONE}.get(u.status, BAND_REFUSED), reason=u.reason)
    return entry


# =================================================================================================================================
# the hour
# =================================================================================================================================
def hour_record_path(out_root, item):
    lst, date = item.split('_', 1)
    return os.path.join(out_root, lst, date, f'{STEP}_{item}.json')


def read_hour_record(path):
    """The hour record, or None when there is none that can be read."""
    try:
        with open(path) as f:
            rec = json.load(f)
    except (OSError, ValueError):
        return None
    return rec if isinstance(rec, dict) and rec.get('schema') == SCHEMA else None


def fit_values(rec):
    """What the hour record keeps of the diffractive-scale record: the headline (the fit above 40 MHz), the all-subband fit, its
    value with the slope held fixed, and the low-band excess."""
    comb, h = rec['combined'], rec['headline']
    out = {'status': rec['status'], 'status_text': rec['status_text'], 'refit': rec['status'] == ds.MEASURED_CENSORED,
           'headline': h, 'no_measurement_reasons': rec.get('no_measurement_reasons'),
           'all_subbands': dict({k: comb.get(k) for k in ds.HEADLINE_VALUES}, status=rec['status_all_subbands'],
                                sources=comb.get('sources') or [],
                                no_measurement_reasons=rec.get('no_measurement_reasons_all_subbands')),
           'fixed_slope': {'beta': ds.FIXED_BETA, 'r_diff_60MHz_m': comb.get('r_diff_60MHz_fixed_beta_m'),
                           'r_diff_150MHz_m': comb.get('r_diff_150MHz_fixed_beta_m')},
           'low_band_excess': rec['low_band_excess'], 'exclusion': rec['exclusion'], 'subbands_missing': rec['subbands_missing']}
    return ds._clean(out)


def _block(before, key, products_dir, make):
    """One of the hour's two products: the earlier run's when it was made from the same (key) and its files pass their content
    tests, else ``make()`` -> {'products': [{'file', 'class', 'ctx'}], ...}; a refusal is kept as its reason."""
    if before and before.get('key') == key and _outputs_pass(
            [dict(p, path=os.path.join(products_dir, p['file'])) for p in before.get('products') or []]):
        return dict(before, reused=True)
    try:
        return dict(_json(make()), key=key, made_utc=record.utcnow(), reused=False, refused=None)
    except ds.DiffScaleRefusal as e:
        return {'key': key, 'products': [], 'refused': str(e), 'made_utc': record.utcnow(), 'reused': False}


def _digest(o):
    return hashlib.sha256(json.dumps(_json(o), sort_keys=True).encode()).hexdigest()


def _tidy(hour_dir, keep, run):
    """The hour's directory holds what its record lists: a product of an earlier run that this one did not keep is moved aside.
    Only files with the names of the two tools' products are touched (a file being written has another name)."""
    pats = [os.path.join(hour_dir, REDUCED_DIR, f'{t.TARGETS["reduced"]}_*.npz') for t in (ds, br)]
    pats += [os.path.join(hour_dir, f'{t}[_-]*.{ext}') for tool in (ds, br) for k, t in tool.TARGETS.items() if k != 'reduced'
             for ext in ('json', 'csv', 'png', 'npz')]
    old = sorted({p for pat in pats for p in glob.glob(pat)} - {os.path.join(hour_dir, k) for k in keep})
    _move_aside(old, hour_dir, run)
    return [os.path.relpath(p, hour_dir) for p in old]


def measure_hour(run, item, entries, where, hour_dir):
    """The hour's fit and beam summary from its reductions, and the hour record (rewritten by every run, so that the email can tell
    this run's outcome from an earlier one's). An hour without solutions is done, with zero measurements said in the record."""
    lst, date = item.split('_', 1)
    path = hour_record_path(run.out_root, item)
    with run.unit(f'{item}.hour', lst=lst, date=date) as u:
        before = {} if run.fresh else read_hour_record(path) or {}
        if bool(before.get('injected')) != injected.active():
            before = {}
        refused = [e for e in entries if e['status'] == BAND_REFUSED]
        rec = {'schema': SCHEMA, 'item': item, 'lst': lst, 'date': date, 'run_utc': run.started, 'run_id': run.run_id,
               'code': run.commit, 'injected': run.injected, 'solutions': where, 'band_hours': entries,
               'n_measurements': sum(1 for e in entries if e['both_passed']),
               'refused_subbands': {e['subband']: e['reason'] for e in refused},
               'subbands_without_solutions': [e['subband'] for e in entries if e['status'] == BAND_NONE],
               'diffractive_scale': None, 'beam_response': None}

        def reduced(tool):
            return [os.path.join(hour_dir, REDUCED_DIR, e['reductions'][tool]['file']) for e in entries if tool in e['reductions']]

        def shas(tool):
            return sorted(e['reductions'][tool]['sha256'] for e in entries if tool in e['reductions'])
        excl = ds.exclusion_status(lst, date, [e['subband'] for e in entries])
        excl_key = [excl['excluded_subbands'], excl['hour_excluded_full']]
        fails = []
        if reduced('diffractive_scale'):
            left_out = [{'band': e['subband'], 'input': (e['input'] or {}).get('path'), 'reason': e['reason']} for e in refused
                        if 'diffractive_scale' not in e['reductions']]

            def fit():
                r, dsts = ds.fit_hour(reduced('diffractive_scale'), hour_dir, refused_subbands=left_out)
                cls = {'record': 'peelqa_diffscale_record', 'plot': 'peelqa_plot'}
                return dict(fit_values(r), products=[
                    {'file': os.path.basename(p), 'class': cls.get(k, 'peelqa_table'),
                     'ctx': {'record': {'lst': lst, 'date': date}, 'sources': {'columns': ds.SOURCE_COLUMNS},
                             'dr': {'columns': ds.DR_COLUMNS}}.get(k, {})} for k, p in dsts.items()])
            rec['diffractive_scale'] = b = _block(before.get('diffractive_scale'), _digest(
                [shas('diffractive_scale'), left_out, excl_key, ds.STEP_VERSION, ds._settings(fit=True)]), hour_dir, fit)
            if b['refused']:
                fails.append(f'the fit of the diffractive scale: {b["refused"]}')
        if reduced('beam_response'):
            held = {e['subband'] for e in entries if 'beam_response' in e['reductions']}
            if held <= set(excl['excluded_subbands']):
                # no failure: an excluded band-hour is kept as its reduction and never enters a combination
                rec['beam_response'] = {'products': [], 'refused': None, 'key': None, 'reused': False, 'made_utc': None,
                                        'not_made': 'every measured subband of the hour is excluded by data_decisions.csv'}
            else:
                def beam():
                    files, summary = br.combine(reduced('beam_response'), hour_dir)
                    br._place(files, hour_dir)
                    cls = {'.npz': 'peelqa_antresp_combined', '.png': 'peelqa_plot'}
                    ctx = {'.npz': {'inputs_sha256': shas('beam_response')}, '.csv': {'columns': br.SUMMARY_COLUMNS}}
                    return dict(summary, products=[
                        {'file': os.path.basename(p), 'class': cls.get(p[-4:], 'peelqa_table'), 'ctx': ctx.get(p[-4:], {})}
                        for p in files])
                rec['beam_response'] = b = _block(before.get('beam_response'), _digest(
                    [shas('beam_response'), excl_key, br.STEP_VERSION, br._settings(), br.CORE_LEVEL_FACTOR]), hour_dir, beam)
                if b['refused']:
                    fails.append(f'the hour summary of the beam response: {b["refused"]}')
        if not reduced('diffractive_scale') and not reduced('beam_response') and refused:
            fails.append('no subband could be measured: ' + '; '.join(f'{e["subband"]}: {e["reason"]}' for e in refused))
        rec['status'] = HOUR_REFUSED if fails else HOUR_NONE if not any(e['reductions'] for e in entries) else HOUR_MEASURED
        rec['reason'] = '; '.join(fails)
        products = [p for b in (rec['diffractive_scale'], rec['beam_response']) if b for p in b['products']]
        rec['files'] = sorted([os.path.join(REDUCED_DIR, r['file']) for e in entries for r in e['reductions'].values()]
                              + [p['file'] for p in products])
        rec['written_utc'] = record.utcnow()
        os.makedirs(hour_dir, exist_ok=True)
        record.atomic_write_json(path, rec, durable=True, place=True)
        moved = _tidy(hour_dir, set(rec['files']), run)
        if moved:
            u.note(f'moved to {SUPERSEDED_DIR}/{run.run_id}/, no longer listed by the hour record: ' + ', '.join(moved))
        for p in products:
            u.add_output(os.path.join(hour_dir, p['file']), p['class'], **p['ctx'])
        u.add_output(path, 'peelqa_hour_record', subbands=[e['subband'] for e in entries])
        u.meta.update(status=rec['status'], n_measurements=rec['n_measurements'])
        if fails:
            raise record.Refusal('; '.join(fails))
    return rec, u
