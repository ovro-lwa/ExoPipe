"""The plan of one snapshot cell for `exopipe3 curves` (spec curves.md sections 4-5).

``plan_cell`` decides, per subband, whether its (subband, Stokes) pairs are PLANNED:
- not searched: no ``admission_<sb>.csv`` under paths.SNAPSHOT_FLEET_OUT/<cell>/ (PLANNED_SUBBANDS = 'admission'; BF:29-30, :47) -
  outside the search universe, never planned (G15 when no subband of the cell has one);
- excluded: in data_decisions.csv (``ex``; G2; CLAUDE.md 2) or refused by Phase 2 (core.exclusions.Admission) - recorded, never
  extracted or published;
- flow-unregistered: ``runinfo_<sb>_I_median.json`` says ``flow_registered`` False (G3; ledger 1421, open) - recorded;
- planned otherwise (a night-refused subband keeps its admission table and is extracted as today, ledger 2302 / B-70: a
  table of all its frames, none admitted - with curves.SEARCH_FRAMES too: ``pair_plan``).
``search_done`` is gate G1, ``stage_problems`` gate G4 on a given stage root, ``catalog_path`` the Master catalogue of
gate G6, ``pair_plan`` how each pair is extracted (the plain call or --search-frames; G18 before extraction). ``inputs``
lists what the unit fingerprints (run record; --resume identity).
"""
import glob
import json
import os

STOKES_ALL = ('I', 'V')


def _paths():
    """config.paths: the shared roots SNAPSHOT_FLEET_OUT (search outputs), SNAPSHOT_FLOW_ROOT (flow fields), CLV15_ROOT
    (target samples) - refactor decision 3."""
    from exopipe.phase3.config import CFG
    return CFG.paths


def catalog_path(C, lst, sb):
    return os.path.join(C.MASTER_CATALOG_DIR, f'master_R075_{lst}_{sb}.gaul.csv')


def table_name(cell, sb, st):
    return f'{cell}_{sb}_{st}_lightcurves.fits'


def _read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _flow_counts(C, cell):
    """{subband: number of flow_<sb>_<ts>.npy files} under paths.SNAPSHOT_FLOW_ROOT/<cell>/ (one directory listing)."""
    d = os.path.join(_paths().SNAPSHOT_FLOW_ROOT, cell)
    counts = {}
    try:
        names = os.listdir(d)
    except FileNotFoundError:
        return counts
    for n in names:
        if n.startswith('flow_') and n.endswith('.npy'):
            sb = n[5:].split('_', 1)[0]
            counts[sb] = counts.get(sb, 0) + 1
    return counts


def plan_cell(cell, sbs, stokes, ex, C, all_subbands):
    """The plan of one cell: dict with lst, date, cell, stokes, subbands {sb: info}, planned [sb], search_dir."""
    from exopipe.phase3.core.exclusions import Admission
    lst, date = cell.split('_', 1)
    ex = Admission(ex)
    sdir = os.path.join(_paths().SNAPSHOT_FLEET_OUT, cell)
    flows = _flow_counts(C, cell)
    scope = list(all_subbands) if sbs is None else list(sbs)
    info = {}
    for sb in scope:
        adm = os.path.join(sdir, f'admission_{sb}.csv')
        runinfo = {st: os.path.join(sdir, f'runinfo_{sb}_{st}_median.json') for st in STOKES_ALL}
        nightref = {st: os.path.join(sdir, f'nightrefused_{sb}_{st}_median.json') for st in STOKES_ALL}
        i = {'admission': adm, 'runinfo': {st: p for st, p in runinfo.items() if os.path.exists(p)},
             'nightrefused': {st: p for st, p in nightref.items() if os.path.exists(p)},
             'catalog': catalog_path(C, lst, sb), 'flow_files': flows.get(sb, 0), 'reason': ''}
        i['catalog_exists'] = os.path.exists(i['catalog'])
        if C.PLANNED_SUBBANDS != 'admission':
            raise ValueError(f"curves.PLANNED_SUBBANDS = {C.PLANNED_SUBBANDS!r}: only 'admission' is implemented")
        if not os.path.exists(adm):
            i['status'], i['reason'] = 'not-searched', f'no admission table {adm}'
        elif ex.is_excluded(lst, sb, date):
            i['status'], i['reason'] = 'excluded', f'({lst}, {sb}, {date}): {ex.why(lst, sb, date)}'
        else:
            ri = _read_json(runinfo['I']) if 'I' in i['runinfo'] else None
            if C.SKIP_FLOW_UNREGISTERED and ri is not None and ri.get('flow_registered') is False:
                i['status'], i['reason'] = 'flow-unregistered', f"{runinfo['I']}: flow_registered False (ledger 1421)"
            else:
                i['status'] = 'planned'
                if ri is not None:
                    i['n_frames_search'] = ri.get('n_frames')
        info[sb] = i
    planned = [sb for sb in scope if info[sb]['status'] == 'planned']
    # G1 looks at EVERY searched subband of the cell, whatever --scopes selects (the fleet's completeness rule is per cell)
    unaccounted = []
    for sb in all_subbands:
        if os.path.exists(os.path.join(sdir, f'admission_{sb}.csv')):
            for st in STOKES_ALL:
                if not (os.path.exists(os.path.join(sdir, f'runinfo_{sb}_{st}_median.json'))
                        or os.path.exists(os.path.join(sdir, f'nightrefused_{sb}_{st}_median.json'))):
                    unaccounted.append(f'{sb}_{st}')
    return {'cell': cell, 'lst': lst, 'date': date, 'stokes': tuple(stokes), 'subbands': info, 'planned': planned,
            'search_dir': sdir, 'searched': [sb for sb in scope if info[sb]['status'] != 'not-searched'],
            'unaccounted': unaccounted}


def search_done(plan, C):
    """Gate G1 (R-SNAP-LIGHTCURVE-BACKFILL: 'every shipped, fleet-DONE cell'): (ok, detail).

    Every searched subband of the cell (admission table present; all subbands, not only the selected ones) must have, for
    each Stokes, a runinfo or a night-refusal record (the fleet's completeness rule, v9:215-229). Window evidence ('fleet-claim-done'): <FLEET_CLAIMS_ROOT>/<cell>/done (v9:380)
    replaces the grep of the fleet logs (BF:31-33). 'search-record': <SEARCH_RECORD_ROOT>/_records/search/<cell>.json with
    status done."""
    missing = plan['unaccounted']
    if missing:
        return False, (f'search incomplete: {len(missing)} searched (subband, Stokes) without a runinfo or night-refusal '
                       f'record: {" ".join(missing[:8])}' + (' ...' if len(missing) > 8 else ''))
    cell = plan['cell']
    if C.SEARCH_DONE_EVIDENCE == 'fleet-claim-done':
        p = os.path.join(C.FLEET_CLAIMS_ROOT, cell, 'done')
        if not os.path.exists(p):
            return False, f'the fleet has not finished the cell ({p} absent)'
        return True, f'fleet claim done ({p}); every searched (subband, Stokes) has a runinfo or night-refusal record'
    if C.SEARCH_DONE_EVIDENCE == 'search-record':
        if not C.SEARCH_RECORD_ROOT:
            return False, "curves.SEARCH_DONE_EVIDENCE = 'search-record' needs curves.SEARCH_RECORD_ROOT"
        p = os.path.join(C.SEARCH_RECORD_ROOT, '_records', 'search', f'{cell}.json')
        rec = _read_json(p)
        if rec is None:
            return False, f'no search record {p}'
        if rec.get('status') != 'done':
            return False, f"search record {p} status {rec.get('status')!r}"
        return True, f'search record done ({p})'
    return False, f'unknown curves.SEARCH_DONE_EVIDENCE {C.SEARCH_DONE_EVIDENCE!r}'


def pair_plan(plan, C, stokes, sbs):
    """How each (subband, Stokes) pair of the subbands ``sbs`` is extracted - the dry run and the step use this one plan, for
    the subbands that reach extraction (planned, with a Master catalogue, not G17):
    {(sb, st): ('extract', search_frames) | ('refused', gate, reason)}.
    - curves.SEARCH_FRAMES False (production's fleet and backfill call): every pair with the plain call (every discovered
      frame).
    - True (clv15 55469ba, the 2026-11-01 regeneration's opt-in): a pair whose search wrote its frame list
      (SEARCH_FRAME_LIST) with --search-frames; a night-refused pair (nightrefused_<sb>_<S>_median.json: the engine writes no
      list) with the plain call, as today (B-70: a table of all its frames, none admitted; light_curve.search_frames does not
      apply to it) - with --search-frames the extractor would open the missing list and raise FileNotFoundError; a pair
      with a runinfo and no list (never seen in production's search outputs) is refused before extraction (G18: the
      search's own list cannot be honored), and the V of such an I (G10: V carries the I scale)."""
    out = {}
    for sb in sbs:
        for st in stokes:
            if not C.SEARCH_FRAMES:
                out[(sb, st)] = ('extract', False)
                continue
            lp = os.path.join(plan['search_dir'], C.SEARCH_FRAME_LIST.format(sb=sb, st=st))
            if os.path.exists(lp):
                out[(sb, st)] = ('extract', True)
            elif st in plan['subbands'][sb]['nightrefused']:
                out[(sb, st)] = ('extract', False)
            else:
                out[(sb, st)] = ('refused', 'G18', f'curves.SEARCH_FRAMES: the search\'s frame list {lp} is missing and the '
                                                   f'search did not refuse the night (no night-refusal record)')
        if out.get((sb, 'I'), ('extract',))[0] == 'refused' and 'V' in stokes and out[(sb, 'V')][0] == 'extract':
            out[(sb, 'V')] = ('refused', 'G10', f'the Stokes I pair is refused before extraction ({out[(sb, "I")][1]}): V '
                                                f'carries the I scale')
    return out


def only_missing(out, cell, sbs, stokes):
    """--only-missing: the pair selection of production's LCBF_ONLY_MISSING (snapshot_lightcurve_backfill.sh:48-50, exopipe_ops
    bb801b7, 2026-11-01; CUTOVER_READINESS.md "a pair selection that extracts only the pairs without a published table"): only
    the (subband, Stokes) pairs of ``stokes`` without a published table <out>/<cell>/<table_name> (a path that exists, as
    production's `[ -e ]`) are planned; a published table is never extracted again for publishing, replaced or re-tested.
    Returns {'present': {(sb, st): path}, 'missing': [(sb, st)], 'extract': {sb: [Stokes]}, 'scale_only': {sb: published I},
    'refused': {(sb, st): (gate, reason)}} for the subbands ``sbs`` (in order):
    - every pair of ``stokes`` present: the subband is not extracted (production skips it before staging);
    - Stokes V missing, I present: I and V are extracted (the V child takes the I scale from the I table it finds in its own
      output directory, as production's run does); only V is published, and its scale is tested against the PUBLISHED I
      (flux_scale, sibling_i) before publishing - production extracts both and its `cp -n` keeps the published I untested;
    - Stokes I missing, V present (published, whether or not V is requested): the I pair is refused before extraction (G10) -
      V carries the scale of the I it was extracted with, and an I extracted now need not match it; production would ship the
      new I beside the old V. Replace both with --supersede;
    - otherwise the missing pairs are extracted and published."""
    present, missing, extract, scale_only, refused = {}, [], {}, {}, {}
    for sb in sbs:
        path = {st: os.path.join(out, cell, table_name(cell, sb, st)) for st in ('I', 'V')}
        have = {st for st in ('I', 'V') if os.path.exists(path[st])}
        for st in stokes:
            if st in have:
                present[(sb, st)] = path[st]
        miss = [st for st in stokes if st not in have]
        missing += [(sb, st) for st in miss]
        if not miss:
            continue
        if 'I' in miss and 'V' in have:
            refused[(sb, 'I')] = ('G10', f'--only-missing: the Stokes V table {path["V"]} is published without its Stokes I '
                                         f'table; V carries the scale of the I it was extracted with and an I extracted now '
                                         f'need not match it (replace both with --supersede)')
            continue
        if miss == ['V']:
            extract[sb] = ['I', 'V']
            scale_only[sb] = path['I']
        else:
            extract[sb] = miss
    return {'present': present, 'missing': missing, 'extract': extract, 'scale_only': scale_only, 'refused': refused}


def stage_problems(stage_root, plan):
    """Gate G4 on a staged cell: {subband: problem} for planned subbands whose staging is not complete: no directory, no
    decompressed frame, compressed or temporary leftovers (.fs/.fz/.tmp), or a staging list (.filelist, as the fleet and
    the backfill write it, v9:106-111) whose length differs from the staged frame count (v9:116-122, BF:59-64).
    ``*_flowed.fits`` siblings (written by the flow stage) are not frames."""
    out = {}
    for sb in plan['planned']:
        d = os.path.join(stage_root, sb)
        if not os.path.isdir(d):
            out[sb] = f'no staged directory {d}'
            continue
        names = os.listdir(d)
        frames = [n for n in names if n.endswith('-image.fits')]
        left = [n for n in names if n.endswith(('.fs', '.fz', '.tmp'))]
        if left:
            out[sb] = f'{len(left)} compressed/temporary leftovers in {d} (first {left[0]})'
        elif not frames:
            out[sb] = f'no decompressed *-image.fits frame in {d}'
        else:
            fl = os.path.join(d, '.filelist')
            if os.path.exists(fl):
                with open(fl) as f:
                    n_list = sum(1 for line in f if line.strip())
                if n_list != len(frames):
                    out[sb] = f'{len(frames)} staged frames != {n_list} listed in {fl}'
    return out


def frame_root(plan, phase1_root):
    """The frame root of the plan's cell, as production phase3_snapshot_search.frame_root (clv15 5c83ddc) resolves it for
    discover_frames: a root other than paths.PHASE1_ROOT wins for every cell (its run-wide P3_SNAP_PHASE1_ROOT override, which
    gate G13 refuses in the step; the synthetic tests' archive); otherwise the cell's own root (core/inputs.frame_root: the
    GPU pipeline's tree for a cell of paths.SNAPSHOT_GPU_FRAME_CELLS)."""
    from exopipe.phase3.core import inputs
    if os.path.realpath(phase1_root) != os.path.realpath(_paths().PHASE1_ROOT):
        return phase1_root
    return inputs.frame_root(plan['lst'], plan['date'])


def phase1_dirs(C, plan, sb, phase1_root):
    """Phase-1 frame directories of one subband (every Run_*) under the cell's frame root (frame_root): the archive the stage
    was copied from."""
    out = []
    for rd in sorted(glob.glob(os.path.join(frame_root(plan, phase1_root), plan['lst'], plan['date'], 'Run_*'))):
        for sub in ('snapshots', 'snapshots_clean'):
            d = os.path.join(rd, sb, sub)
            if os.path.isdir(d):
                out.append(d)
    return out


def inputs(plan, C, phase1_root, code_files):
    """[(path, extra or None)] the unit fingerprints: per searched subband its admission table and search records; per
    planned subband its Master catalogue, the search's frame lists of the planned Stokes (curves.SEARCH_FRAMES), flow-field
    directory and Phase-1 frame directories; the target samples, the PB
    library directory (its 90 files are a pinned 2026-07-04 product, identified by the directory), the fleet claim, and
    the worker code (the in-place clv15 modules and the shim, by sha1). An absent Master catalogue, sample file or
    (curves.SEARCH_FRAMES, a pair refused G18) frame list is identified by its directory (size + mtime: a file added later
    invalidates --resume); a missing input recorded as missing would make the unit never resumable
    (core/record.same_fingerprint). The price of the directory: ANY later write into it - for an absent frame list, any new
    file of the cell's search outputs - also invalidates --resume, so such a unit re-runs (its tables re-extracted, then
    skipped at publish when byte-identical: churn, never a changed product). A night-refused pair is identified by its
    night-refusal record, never by the directory."""
    out = []
    for sb in plan['searched']:
        i = plan['subbands'][sb]
        out.append((i['admission'], None))
        for p in list(i['runinfo'].values()) + list(i['nightrefused'].values()):
            out.append((p, None))
    flowdir = os.path.join(_paths().SNAPSHOT_FLOW_ROOT, plan['cell'])
    for sb in plan['planned']:
        i = plan['subbands'][sb]
        if os.path.exists(i['catalog']):
            out.append((i['catalog'], None))
        else:                                   # G6: the directory identifies the absence (its mtime changes on a new file)
            out.append((C.MASTER_CATALOG_DIR, {'absent': os.path.basename(i['catalog'])}))
        if C.SEARCH_FRAMES:                     # the search's own frame list the extractor samples (clv15 55469ba)
            for st in plan['stokes']:
                lp = os.path.join(plan['search_dir'], C.SEARCH_FRAME_LIST.format(sb=sb, st=st))
                if os.path.exists(lp):
                    out.append((lp, None))
                elif st not in i['nightrefused']:   # G18; a night-refused pair needs no list (its record is an input above)
                    out.append((plan['search_dir'], {'absent': os.path.basename(lp)}))
        for d in phase1_dirs(C, plan, sb, phase1_root):
            try:
                n = len(os.listdir(d))
            except OSError:
                n = None
            out.append((d, {'n_files': n}))
    if plan['planned']:
        out.append((flowdir, {'n_flow_files': {sb: plan['subbands'][sb]['flow_files'] for sb in plan['planned']}}))
        missing = []
        from exopipe.phase3.lib.curves import workers as W
        sdir = W.samples_dir(C, _paths())          # CHAIN_RUN_DIR's own set (cutover row 70), else paths.CLV15_ROOT
        for _tag, fn in C.SAMPLES:
            p = os.path.join(sdir, fn)
            if os.path.exists(p):
                out.append((p, None))
            else:
                missing.append(fn)
        if missing:                             # skipped as today (B-58); the directory identifies the absence
            out.append((sdir, {'absent': missing}))
        out.append((C.PB_LIBRARY, None))
        if C.SEARCH_DONE_EVIDENCE == 'fleet-claim-done':
            out.append((os.path.join(C.FLEET_CLAIMS_ROOT, plan['cell'], 'done'), None))
        for p in code_files:
            out.append((p, None))
    return out


def admitted(plan):
    """The admitted set of this unit (resume identity): '<date>/<sb>' for every planned subband."""
    return [f"{plan['date']}/{sb}" for sb in plan['planned']]
