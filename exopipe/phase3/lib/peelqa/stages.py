"""The work of `exopipe3 peelqa`: which solution file each subband of the hour is measured from, the two reductions of each file
(one read), the hour's fit and its summary of the per-antenna amplitudes, and the hour record the email reads.

Layout under --out:
  <LST>/<date>/reduced/       the two reductions of each band-hour (diffscaleReduced_*.npz, antrespReduced_*.npz)
  <LST>/<date>/               the hour's products of the two tools, and peelqa_<LST>_<date>.json, the hour record
  <LST>/<date>/superseded/    what a later run replaced, moved there and never deleted (<run id>/)
  <LST>/<date>/unproven/      a new product until it has passed its content tests (<run id>/); one that fails stays there
A result that is still valid is moved to superseded/ only when a new one has taken its place (_install), or when it is no longer
the hour's: of another Phase 1 run than the hour's images, or holding a subband that data_decisions.csv excludes now (_tidy).
The tools read a folder and its reduced/ only, never deeper, so their own commands (`diffractive_scale refit`, `beam_response
combine`) work on this tree as it is and never see superseded/.
"""
import contextlib
import glob
import hashlib
import json
import os

import numpy as np

from exopipe.phase1 import beam_response as br
from exopipe.phase1 import diffractive_scale as ds
from exopipe.phase3.core import injected, inputs, placement, record, validate

STEP = 'peelqa'
SCHEMA = 1                                      # of the hour record
REDUCED_DIR = 'reduced'
SUPERSEDED_DIR = 'superseded'
UNPROVEN_DIR = 'unproven'

# the two measurements of a band-hour: their name in the records, in words (these reach the hour's email, which does not speak of
# the second one's use, the beam), and the product class of the reduction
TOOLS = {'diffractive_scale': (ds, 'the diffractive scale', 'peelqa_diffscale_reduced'),
         'beam_response': (br, 'the per-antenna amplitudes', 'peelqa_antresp_reduced')}

# a band-hour's state in the hour record
BAND_MEASURED, BAND_ALREADY, BAND_NONE, BAND_REFUSED = 'measured', 'already measured', 'no solutions', 'refused'
NO_TREE = 'no tree of solutions'                # of a selection only (select_inputs): the band-hour is then refused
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
    BAND_REFUSED = there are some, but not one that can be told to be the hour's; NO_TREE = the whole tree is not there (not
    mounted, or a wrong path), which says nothing about what was saved."""
    root = solutions_root(CFG)
    night = os.path.join(root, lst, date)
    tree = os.path.isdir(root)
    runs = sorted(os.path.basename(d) for d in glob.glob(os.path.join(night, 'Run_*')) if os.path.isdir(d))
    sci = inputs.latest_science_dir(lst, date, CFG.paths.PHASE2_ROOT)
    named = inputs.phase2_phase1_runs(sci) if sci else {}
    where = {'solutions_root': root, 'solutions_root_exists': tree, 'searched': night, 'phase1_runs': runs, 'phase2_run': sci,
             'phase2_log_names_runs': bool(named),
             'rule': "the Phase 1 run that Phase 2's log names for the subband" if named else
                     'no Phase 2 log names the Phase 1 runs: the only run of the subband'}

    def path_of(run, sb):
        return os.path.join(night, run, sb, 'peeling_solutions', solution_name(sb, date, lst))
    out = []
    for sb in CFG.instrument.ALL_SUBBANDS:
        e = {'subband': sb, 'phase1_run': None, 'path': None, 'state': None, 'reason': ''}
        out.append(e)
        if not tree:
            e.update(state=NO_TREE, reason=f'the tree of peel solutions {root} does not exist')
            continue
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


def _tool_ids():
    """{measurement: what a reduction records of the tool that made it}."""
    return {n: {'version': t['version'], 'settings_sha256': _digest(t['settings'])} for n, t in band_tools().items()}


def _reduction_ctx(r, lst, date, sb):
    return dict(band=sb, date=date, lst=lst, input_sha256=r['input']['sha256'], sha256=r['sha256'])


def held_reductions(run, unit, sel):
    """{measurement: reduction} of this band-hour's earlier measurements that are still valid. Its unit record names them, that of
    a refused attempt too ('standing'). Valid: the file is byte for byte the one recorded; it passes its content tests again,
    when the tool is still the one that made it (another version may read another schema); it is of the Phase 1 run the hour's
    images are from, as far as that can be told now; and an injected run's is never taken for a real one."""
    try:
        rec = record.load_record(run.out_root, STEP, unit) or {}
    except (OSError, ValueError):
        return {}
    if bool(record.injected(rec)) != injected.active():
        return {}
    (lst, date), sb = unit.rsplit('.', 1)[0].split('_', 1), sel['subband']
    out, now = {}, _tool_ids()
    for name, r in ((rec.get('meta') or {}).get('standing') or {}).items():
        p = os.path.join(run.out_root, lst, date, REDUCED_DIR, r['file'])
        if sel['phase1_run'] not in (None, r['phase1_run']) or not os.path.isfile(p):
            continue
        tests = validate.run(TOOLS[name][2], p, **_reduction_ctx(r, lst, date, sb))
        if all(t['passed'] for t in tests if r['tool'] == now[name] or t['name'].endswith('.checksum')):
            out[name] = r
    return out


def already_measured(run, sel, held):
    """Whether the band-hour's earlier measurement (``held``) stands without a look at its solution file: it is of the same file
    (path, size and modification time) by the same version and settings of both tools. This does not need --resume: a retried
    hour runs its closing steps again, and reading 9 GB a second time would change nothing. --fresh measures again. Without a
    solution file there is nothing to measure from: what is held then stands, whatever version made it, --fresh or not."""
    if sel['state'] in (BAND_NONE, NO_TREE):
        return bool(held)
    if run.fresh or sel['state'] or set(held) != set(TOOLS):
        return False
    there, now = record.fingerprint(sel['path'], 0), _tool_ids()
    return all(r['tool'] == now[n] and r['input']['path'] == sel['path'] and record.same_fingerprint(r['input'], there)
               for n, r in held.items())


def measured_utc(held):
    return max(r['measured_utc'] for r in held.values())


def _keep(held, why='', gone=''):
    """Earlier reductions as an hour record lists them: 'kept' says why one stands that this version of its tool did not make
    (``gone``: why it is not made again), or that a new attempt did not replace (``why``); None: it is what a new measurement would
    give."""
    out, now = {}, _tool_ids()
    for n, r in held.items():
        was, is_ = r['tool'], now[n]
        old = '' if was == is_ else (f'made by the older version {was["version"]}, now {is_["version"]}'
                                     if was['version'] != is_['version'] else "made with other settings of the tool than today's")
        out[n] = dict(r, kept='; '.join(x for x in (why, old + gone if old else '') if x) or None)
    return out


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


def _file(path, raw=None):
    """A file's name, checksum and size; of ``raw``, the bytes it was made from, when they are given."""
    if raw is None:
        with open(path, 'rb') as f:
            raw = f.read()
    return {'file': os.path.basename(path), 'sha256': hashlib.sha256(raw).hexdigest(), 'size_bytes': len(raw)}


def _work_dir(hour_dir, run):
    return os.path.join(hour_dir, UNPROVEN_DIR, run.run_id)


def _install(names, d, hour_dir, run, replaced=()):
    """Bring tested products from the work directory to ``d``; what they replace (files of the same names, and ``replaced``) goes
    to superseded/ first."""
    work = _work_dir(hour_dir, run)
    os.makedirs(d, exist_ok=True)
    old = sorted({os.path.join(d, n) for n in list(names) + list(replaced)})
    _move_aside([p for p in old if os.path.lexists(p)], hour_dir, run)
    placement.replace_many([(os.path.join(work, n), os.path.join(d, n)) for n in names])
    for x in (work, os.path.dirname(work)):
        with contextlib.suppress(OSError):          # not empty: a product that failed its tests stays for a look
            os.rmdir(x)


def measure_band(run, item, sel, hour_dir, positions_cache):
    """One band-hour: read its file once, write both reductions. Returns its entry of the hour record. A reduction takes the place
    of an earlier one only after it has passed its content tests; when it is refused, the earlier one stays in the hour, marked.
    The unit's record says in meta 'measurement' that BOTH reductions of this file passed their content tests, and of which file
    (path, sha256, size, modification time): what a later rule on removing solution files can rely on."""
    lst, date = item.split('_', 1)
    sb, path = sel['subband'], sel['path']
    unit = f'{item}.{sb}'
    entry = {'subband': sb, 'phase1_run': sel['phase1_run'], 'status': None, 'reason': '', 'input': None, 'reductions': {},
             'both_passed': False}
    meta = dict(lst=lst, date=date, subband=sb, phase1_run=sel['phase1_run'])
    held = held_reductions(run, unit, sel)
    if already_measured(run, sel, held):
        gone = {None: '', BAND_NONE: ' (the solution file has been removed since)'}.get(sel['state'], f' ({sel["reason"]})')
        half = '' if set(held) == set(TOOLS) else f' ({", ".join(TOOLS[n][1] for n in held)} only)'
        u = run.unit(unit, **meta)              # not opened: the record of the measurement stays as it is
        u.status, u.reason = 'skipped-valid', f'already measured {measured_utc(held)}{half}{gone}'
        r = next(iter(held.values()))
        entry.update(status=BAND_ALREADY, reason=u.reason, phase1_run=r['phase1_run'], input=r['input'],
                     reductions=_keep(held, gone=gone), both_passed=not half)
        return entry
    with run.unit(unit, standing=held, **meta) as u:
        entry['reductions'] = _keep(held, 'a new measurement was refused')      # each until its new one is accepted
        entry['both_passed'] = set(held) == set(TOOLS)
        if sel['state'] == BAND_NONE:
            raise record.NoInput(sel['reason'])
        if sel['state']:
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
        work, reduced_dir = _work_dir(hour_dir, run), os.path.join(hour_dir, REDUCED_DIR)
        made, failed, new = {}, {}, {}
        for name, (tool, words, cls) in TOOLS.items():
            try:
                made[name] = tool.reduce_opened(pf, work, positions_cache=positions_cache)[:2]
            except ds.DiffScaleRefusal as e:
                failed[name] = f'{words}: {e}'
        del pf
        if made:
            ds.place_together(dict(made.values()))
        for name, (path_, raw) in made.items():
            r = dict(_file(path_, raw), tool=_tool_ids()[name], input=entry['input'], phase1_run=sel['phase1_run'],
                     measured_utc=record.utcnow())
            ctx = _reduction_ctx(r, lst, date, sb)
            bad = [t for t in validate.run(TOOLS[name][2], path_, **ctx) if not t['passed']]
            if bad:
                failed[name] = f'{TOOLS[name][1]}: ' + '; '.join(f'{t["name"]}: {t["detail"]}' for t in bad)
                continue
            _install([r['file']], reduced_dir, hour_dir, run)
            new[name] = u.meta['standing'][name] = r
            entry['reductions'][name] = dict(r, kept=None)
            u.add_output(os.path.join(reduced_dir, r['file']), TOOLS[name][2], **ctx)
        entry['both_passed'] = set(entry['reductions']) == set(TOOLS)
        u.meta['measurement'] = {'input': entry['input'], 'reductions': new, 'tools': band_tools(),
                                 'both_passed': set(new) == set(TOOLS)}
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
    value with the slope held fixed, and the low-band excess.  A record of an older version of the tool is read with its own
    frequencies (ds.scales_of), as the block kept from it was."""
    comb, h, scales = rec['combined'], rec['headline'], ds.scales_of(rec['settings'])
    out = {'status': rec['status'], 'status_text': rec['status_text'], 'refit': rec['status'] in ds.REFITS,
           'headline': h, 'no_measurement_reasons': rec.get('no_measurement_reasons'),
           'all_subbands': dict({k: comb.get(k) for k in ds.headline_values(scales)}, status=rec['status_all_subbands'],
                                sources=comb.get('sources') or [],
                                no_measurement_reasons=rec.get('no_measurement_reasons_all_subbands')),
           'fixed_slope': {'beta': ds.FIXED_BETA, **{f'{q}_m': comb.get(f'{q}_fixed_beta_m') for q in scales}},
           'low_band_excess': rec['low_band_excess'], 'exclusion': rec['exclusion'], 'subbands_missing': rec['subbands_missing'],
           'subbands_excluded': rec['subbands_excluded'], 'input_sha256': {b['band']: b['reduced_sha256'] for b in rec['subbands']}}
    if 'outer_antennas_missing' in rec:                     # since record schema 9: the block of an older record has no such key either
        out['outer_antennas_missing'] = rec['outer_antennas_missing']
    return ds._clean(out)


def combined_values(prov):
    """What the hour record keeps of the combined per-antenna amplitudes: of which reductions they are."""
    used = {i['band']: i['sha256'] for i in prov['inputs'] if not i['excluded']}
    return {'nights': prov['nights'], 'band_hours_used': len(used), 'band_hours_excluded': len(prov['inputs']) - len(used),
            'settings_groups': len(prov['settings_groups']), 'input_digest': prov['input_digest'], 'input_sha256': used}


def product_values(tool, path):
    """What the hour record quotes of the tool's hour product, read from the product itself."""
    if tool == 'diffractive_scale':
        with open(path) as f:
            return _json(fit_values(json.load(f)))
    with np.load(path, allow_pickle=False) as z:            # an ordinary read: an npz is never memory-mapped
        return _json(combined_values(json.loads(str(z['provenance_json']))))


# the hour's product of each tool: in words, and the class of the file that holds the values quoted
HOUR_PRODUCTS = {'diffractive_scale': ('the fit of the diffractive scale', 'peelqa_diffscale_record'),
                 'beam_response': ('the hour summary of the per-antenna amplitudes', 'peelqa_antresp_combined')}


def block_faults(tool, b, hour_dir):
    """What is wrong with the hour record's block of one tool, [] = nothing: every file is there, byte for byte the one recorded,
    and passes its content tests (of another version of the tool: the checksum alone, its schema may differ), and the values in
    the record are those in the tool's own file."""
    bad, own = [], None
    for p in b['products']:
        path = os.path.join(hour_dir, p['file'])
        if not os.path.isfile(path):
            bad.append(f'{p["file"]}: missing')
            continue
        bad += [f'{p["file"]}: {t["name"]}: {t["detail"]}' for t in validate.run(p['class'], path, sha256=p['sha256'], **p['ctx'])
                if not t['passed'] and (b['version'] == TOOLS[tool][0].STEP_VERSION or t['name'].endswith('.checksum'))]
        if p['class'] == HOUR_PRODUCTS[tool][1]:
            own = path
    if bad or not own:
        return bad or ['no file holds its values']
    try:
        values = product_values(tool, own)
    except (KeyError, TypeError, ValueError) as e:
        return [f'{os.path.basename(own)} cannot be read: {type(e).__name__}: {e}']
    return [f'{k} is not that of {os.path.basename(own)}' for k, v in values.items() if b.get(k) != v]


def by_reason(reasons):
    """[(subbands, reason)] of {subband: reason}: the subbands with the same reason together."""
    out = {}
    for sb, why in reasons.items():
        out.setdefault(why, []).append(sb)
    return [(sbs, why) for why, sbs in out.items()]


def _make_block(tool, make, before, hour_dir, run):
    """The block of a new hour product. ``make(directory)`` writes it there, in the work directory, and returns {path: (class,
    ctx)}; it takes the place of the earlier one (``before``) once its content tests pass; else a refusal."""
    work, products, values, bad = _work_dir(hour_dir, run), [], None, []
    for path, (cls, ctx) in make(work).items():
        p = dict(_file(path), **{'class': cls, 'ctx': _json(ctx)})
        bad += [f'{t["name"]}: {t["detail"]}' for t in validate.run(cls, path, sha256=p['sha256'], **p['ctx']) if not t['passed']]
        products.append(p)
        if cls == HOUR_PRODUCTS[tool][1] and not bad:
            values = product_values(tool, path)
    if bad:
        raise ds.DiffScaleRefusal('; '.join(bad))
    _install([p['file'] for p in products], hour_dir, hour_dir, run, replaced=[p['file'] for p in before.get('products') or []])
    return dict(values, products=products, version=TOOLS[tool][0].STEP_VERSION, made_utc=record.utcnow(), reused=False,
                refused=None, kept=None)


def _digest(o):
    return hashlib.sha256(json.dumps(_json(o), sort_keys=True).encode()).hexdigest()


def _tidy(hour_dir, keep, run):
    """The hour's directory holds what its record lists. A file of an earlier run that this one did not keep, because it is no
    longer valid (see the top of this module) or no record vouches for it, is moved aside. Only files with the names of the two
    tools' products are touched (a file being written has another name)."""
    pats = [os.path.join(hour_dir, REDUCED_DIR, f'{t.TARGETS["reduced"]}_*.npz') for t in (ds, br)]
    pats += [os.path.join(hour_dir, f'{t}[_-]*.{ext}') for tool in (ds, br) for k, t in tool.TARGETS.items() if k != 'reduced'
             for ext in ('json', 'csv', 'png', 'npz')]
    old = sorted({p for pat in pats for p in glob.glob(pat)} - {os.path.join(hour_dir, k) for k in keep})
    _move_aside(old, hour_dir, run)
    return [os.path.relpath(p, hour_dir) for p in old]


def measure_hour(run, item, entries, where, hour_dir):
    """The hour's fit and its summary of the per-antenna amplitudes from the reductions, and the hour record (rewritten by every
    run, so that the email can tell this run's outcome from an earlier one's). When a new fit or summary is refused, the earlier
    one stays, marked, if it is still valid. An hour without solutions is done, with zero measurements said in the record."""
    lst, date = item.split('_', 1)
    path = hour_record_path(run.out_root, item)
    with run.unit(f'{item}.hour', lst=lst, date=date) as u:
        before = read_hour_record(path) or {}
        listed = {p['file'] for t in HOUR_PRODUCTS for p in (before.get(t) or {}).get('products', ())}
        if bool(before.get('injected')) != injected.active() or listed != {
                f for f in before.get('files', ()) if not f.startswith(REDUCED_DIR + os.sep)}:
            before = {}                      # not a record of this kind of run, or one that lost a product
        refused = [e for e in entries if e['status'] == BAND_REFUSED]
        rec = {'schema': SCHEMA, 'item': item, 'lst': lst, 'date': date, 'run_utc': run.started, 'run_id': run.run_id,
               'code': run.commit, 'injected': run.injected, 'solutions': where, 'band_hours': entries,
               'n_measurements': sum(1 for e in entries if e['both_passed']),
               'refused_subbands': {e['subband']: e['reason'] for e in refused},
               'subbands_without_solutions': [e['subband'] for e in entries if e['status'] == BAND_NONE],
               'diffractive_scale': None, 'beam_response': None}

        excl = ds.exclusion_status(lst, date, [e['subband'] for e in entries])
        excl_key = [excl['excluded_subbands'], excl['hour_excluded_full']]
        runs, fails = {e['subband']: e['phase1_run'] for e in entries}, []
        left_out = [{'band': e['subband'], 'input': (e['input'] or {}).get('path'), 'reason': e['reason']} for e in refused
                    if 'diffractive_scale' not in e['reductions']]

        def reduced(tool):
            return [os.path.join(hour_dir, REDUCED_DIR, e['reductions'][tool]['file']) for e in entries if tool in e['reductions']]

        def fit(work):
            _r, dsts = ds.fit_hour(reduced('diffractive_scale'), work, refused_subbands=left_out)
            cls = {'record': 'peelqa_diffscale_record', 'plot': 'peelqa_plot'}
            ctx = {'record': {'lst': lst, 'date': date}, 'sources': {'columns': ds.SOURCE_COLUMNS},
                   'dr': {'columns': ds.DR_COLUMNS}}
            return {p: (cls.get(k, 'peelqa_table'), ctx.get(k, {})) for k, p in dsts.items()}

        def antennas(work):
            files, _summary = br.combine(reduced('beam_response'), work)
            br._place(files, work)
            cls = {'.npz': 'peelqa_antresp_combined', '.png': 'peelqa_plot'}
            ctx = {'.npz': {'inputs_sha256': sorted(e['reductions']['beam_response']['sha256'] for e in entries
                                                    if 'beam_response' in e['reductions'])},
                   '.csv': {'columns': br.SUMMARY_COLUMNS}}
            return {p: (cls.get(p[-4:], 'peelqa_table'), ctx.get(p[-4:], {})) for p in files}

        def block(tool, made_with, make):
            """The hour record's block of one tool; what is refused is added to ``fails``."""
            held = {e['subband']: e['reductions'][tool]['sha256'] for e in entries if tool in e['reductions']}
            used = {e['subband']: e['reductions'][tool]['phase1_run'] for e in entries
                    if tool in e['reductions'] and e['subband'] not in excl['excluded_subbands']}
            old = before.get(tool) or {}
            stands = bool(old.get('products')) and not block_faults(tool, old, hour_dir) and all(
                sb not in excl['excluded_subbands'] and runs.get(sb) in (None, r) for sb, r in old['phase1_runs'].items())
            if held and not used:
                # no failure: an excluded band-hour is kept as its reductions and never enters a fit or a combination
                return {'products': [], 'refused': None, 'key': None, 'reused': False, 'made_utc': None, 'kept': None,
                        'not_made': 'every measured subband of the hour is excluded by data_decisions.csv'}
            if not held and not stands:
                return None
            key = _digest([held, excl_key, made_with])
            if stands and old['key'] == key and not run.fresh:
                return dict(old, reused=True, kept=None)
            try:
                if not held:
                    raise ds.DiffScaleRefusal('no reduction of any subband is left')
                return dict(_make_block(tool, make, old, hour_dir, run), key=key, phase1_runs=used)
            except ds.DiffScaleRefusal as e:
                why = str(e)
            fails.append(f'{HOUR_PRODUCTS[tool][0]}: {why}')
            if stands:
                return dict(old, reused=True, kept=why)
            return {'products': [], 'refused': why, 'key': key, 'reused': False, 'made_utc': record.utcnow(), 'kept': None}
        rec['diffractive_scale'] = block('diffractive_scale', [left_out, ds.STEP_VERSION, ds._settings(fit=True)], fit)
        rec['beam_response'] = block('beam_response', [br.STEP_VERSION, br._settings(), br.CORE_LEVEL_FACTOR], antennas)
        nothing = not any(e['reductions'] for e in entries) and not rec['diffractive_scale'] and not rec['beam_response']
        if nothing and refused:
            why = by_reason(rec['refused_subbands'])
            fails.append('no subband could be measured: ' + '; '.join(
                w if len(sbs) == len(entries) else f'{", ".join(sbs)}: {w}' for sbs, w in why))
        rec['status'] = HOUR_REFUSED if fails else HOUR_NONE if nothing else HOUR_MEASURED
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
            u.add_output(os.path.join(hour_dir, p['file']), p['class'], sha256=p['sha256'], **p['ctx'])
        u.add_output(path, 'peelqa_hour_record', subbands=[e['subband'] for e in entries])
        u.meta.update(status=rec['status'], n_measurements=rec['n_measurements'])
        if fails:
            raise record.Refusal('; '.join(fails))
    return rec, u
