"""D-ADMIT (a): the masters stages that admit a night newer than its cell's installed master (plan/wave2/DADMIT_DESIGN.md;
ruling R-GREGG-20261013-REFACTOR-SHEET-DADMIT-B01-B02-B03-B05-B30-B32). On demand, after the cell's population record exists
(`masters --stages build-stats`):
  admit-prep   (slice 2, CPU) the nights the cell admits (admit.nights_to_admit), the reference (the installed masters in
               native units, admit/ref/), and each night's flow input by the co-add's own per-night prep
               (coadd.prep_night): <cell>/admit/prep/<date>_scaled.fits + _scale.json [flow_prep_scaled]; the flow pairs in
               the unit's record for the flow step.
  (flow)       `exopipe3 flow --tier deep --stages admit` (slice 3, GPU): the pairs' flows into <cell>/admit/flow/.
  admit        (slice 4) the admitted night's products in the installed generation, its gates, admissions.csv.
Each writes into the cell tree it is given (--deep-installed-root, default paths.COADD_SB_ROOT): a production root refuses
while paths.PRODUCTION_WRITES is False, so until cutover a stage runs on a copy of the cell. --out holds the run records.
"""
import os
import sys

from exopipe.phase3.core import inputs as CI, placement
from exopipe.phase3.core import v_state as VS
from exopipe.phase3.core.record import NoInput, Refusal
from exopipe.phase3.lib.masters import provisional as PV


def _cfg():
    from exopipe.phase3.config import CFG
    return CFG


def cell_tree(args, cell):
    """The cell directory the admission stages read and write: <--deep-installed-root or paths.COADD_SB_ROOT>/<cell>."""
    return os.path.join(getattr(args, 'deep_installed_root', None) or _cfg().paths.COADD_SB_ROOT, cell)


def epochs_of(args, lst):
    """The nights --epochs names for this LST (None: no --epochs, every qualifying night; [] when --epochs names none of
    this LST's - then no night, never every night: 2026-10-15 review)."""
    from exopipe.phase3.core import cells as C
    if not getattr(args, 'epochs', None):
        return None
    return sorted({d for l, d in (C.parse_epoch(e) for e in C.expand_epochs(args.epochs)) if l == lst})


def nights(cell, args, co, held=()):
    """(take, why) for the cell tree the stage is given: admit.nights_to_admit over the co-add's Phase-2 nights of the cell,
    --epochs restricting - the stage's work list, its plan and its resume identity (the nights it admits now; ``held``: the
    unit's own nights, for a --resume check)."""
    import contextlib
    import io
    from exopipe.phase3.core import exclusions
    from exopipe.phase3.lib.masters import admit as A, deep_stages as DS
    lst, sc = cell.split('_', 1)
    with contextlib.redirect_stdout(io.StringIO()):          # the finders' failsafe notes: the build's, not ours
        entries = co.discover_dates(lst, DS._freq(sc))
    held = set(held) | set(v_owed(cell_tree(args, cell), sc, epochs_of(args, lst)))     # Stokes I admitted, Stokes V waited
    return A.nights_to_admit(lst, sc, cell_tree(args, cell), entries, exclusions.load(), co, nights=epochs_of(args, lst),
                             held=held)


def v_owed(cd, sc, only=None):
    """[night] (of ``only``, None: every one) admitted into the cell's Stokes I Master whose Stokes V waited (core/v_state.py;
    admissions.csv v_products) and whose V image has the calibration of the V Master and of the provisional one (v_provisional) installed
    now, or any other under masters_admit.V_OTHER_STATE 'none' (nothing is subtracted then): the stage admits its Stokes V alone. With a
    V Master or an image that cannot be read none is owed: Stokes I and other nights go on."""
    wait = {d: r for d, r in v_waiting(cd).items() if only is None or d in only}
    m_v = os.path.join(cd, 'coadd_final', f'V_deep_Taper_R0_{sc}.fits')
    if not wait or not os.path.exists(m_v):
        return []

    def state(p):
        try:
            return VS.of_file(p)
        except Refusal:
            return None
    now = {state(p) for p in (m_v, v_provisional(cd, sc)) if p}
    mine = {d: state(r['v_image']) for d, r in wait.items()}
    return [] if None in now else sorted(d for d, s in mine.items() if {s} == now or (s is not None and VS.takes_none()))


def v_provisional(cd, sc):
    """The cell's provisional V Master, or None: a night's stage-2 value (stage2_v_rms_mjy, which the search-tier gate judges) is its
    residual against this one, so that it must have the night's calibration as the V Master must."""
    p = os.path.join(cd, 'coadd_provisional', f'V_deep_Taper_R0_{sc}.fits')
    return p if os.path.exists(p) else None


def v_alone(co, m_i, m_v):
    """{night} that the V Master ``m_v`` (None or no such file: none) holds and the I Master ``m_i`` does not: a V Master installed on its own."""
    if not m_v or not os.path.exists(m_v):
        return set()
    from astropy.io import fits
    v, i = (set(co._constituent_dates(fits.getheader(p))) for p in (m_v, m_i))
    return v - i


def v_waiting(cd):
    """{night: admissions.csv row} admitted into the cell's Stokes I Master, its Stokes V waiting."""
    from exopipe.phase3.lib.masters import admit as A
    p = os.path.join(cd, 'coadd_final', A.ADMISSIONS)
    if not os.path.exists(p) or not any(VS.is_waiting(r.get('v_products')) for r in A._rows(p)):
        return {}
    return {d: r for d, r in A.admitted_rows(cd).items() if VS.is_waiting(r.get('v_products'))}


def v_wait(v_img, m_v, cell, date, members=(), prov=None):
    """The v_products entry of a night from whose Stokes V the V Master is not subtracted, else None. The V Master or the provisional one
    (``prov``: v_provisional) has another calibration: taken with nothing subtracted (VS.is_bare), or waiting under
    masters_admit.V_OTHER_STATE 'wait'. The V Master holds the night (``members``: v_alone): waiting - its V residual then comes from the
    batch steps, without the night itself (masters/v_waiting.py)."""
    a, b, what = VS.of_file(v_img), VS.of_file(m_v), 'the V Master ' + m_v
    if a == b and prov:
        b, what = VS.of_file(prov), 'the provisional V Master ' + prov
    if a == b and date not in members:
        return None
    if date not in members and VS.takes_none():
        return f'{VS.BARE} ({VS.bare_reason(*cell.split("_", 1), date, a, b, what)})'
    why = VS.reason(*cell.split('_', 1), date, a, b, what) if a != b else (
        f'{VS.CODE}: LST {cell.replace("_", ", ", 1)}, {date}: Stokes V waits for its residual without the night itself: the night is a '
        f'member of the V Master {m_v} (not of the I Master)')
    return f'{VS.WAITING} ({why})'


def prep_inputs(cell, args, co, held=()):
    """(take, why, inputs): the nights admit-prep takes now and every input its record holds for them, as the stage records
    them - the build's night record, the population record, the installed I and V masters, each night's survey image. Also
    the stage's --resume identity: another cell tree, a re-imaged night or a replaced record re-runs it (2026-10-15 review:
    comparing the nights alone skipped all three)."""
    from exopipe.phase3.lib.masters import admit as A, build_stats as BS, deep_stagein as DSI
    cd = cell_tree(args, cell)
    sc = cell.split('_', 1)[1]
    take, why = nights(cell, args, co, held=held)
    masters = [os.path.join(cd, 'coadd_final', f'{var}_{sc}.fits') for _st, var, _rob in DSI.REF_VARS]
    inputs = ([os.path.join(cd, A.BUILD_NIGHTS), os.path.join(cd, 'coadd_final', BS.FILE)] + masters
              + [img for _d, _sd, img in take])
    return take, why, list(dict.fromkeys(inputs))


def population_problem(cd, cell, co):
    """Why the cell cannot admit a night, judged by its population record, else None: the record missing, failing its content
    test (build_stats.recheck - also a record a failed --fresh left in place), or the cell's master holding a night excluded
    now (master_nights_excluded: an admission would extend a co-add holding it). A population night OUTSIDE the master
    excluded since the build stays in the statistics the night is judged by (R-GREGG-20261214-FROZEN-STATISTICS-KEEP-NIGHTS-EXCLUDED-SINCE-AS-BUILT; the build-stats stage's rule)."""
    from exopipe.phase3.lib.masters import build_stats as BS, deep_stages as DS
    p = os.path.join(cd, 'coadd_final', BS.FILE)
    if not os.path.exists(p):
        return (f'{p} missing: the admitted night is judged against the build\'s population - run `masters --tier deep '
                f'--stages build-stats` on the cell first')
    try:
        bad = BS.recheck(p, co)
    except (OSError, ValueError, KeyError) as e:
        bad = [f'unreadable ({type(e).__name__}: {e})']
    if bad:
        return f'{p} fails its content test ({bad[0][:300]}) - re-run `masters --tier deep --stages build-stats --fresh`'
    held = master_nights_excluded(cd, cell)
    if held:
        return (f'{cell}: night(s) {held} of the master (members, or admitted into it) are excluded in data_decisions.csv '
                f'now - an admission would extend a co-add holding an excluded night (exclusion is absolute; rebuild the '
                f'cell). Only a population night outside the master is kept as built (R-GREGG-20261214-FROZEN-STATISTICS-KEEP-NIGHTS-EXCLUDED-SINCE-AS-BUILT)')
    return provisional_problem(cd, cell)


def master_nights_excluded(cd, cell):
    """The nights of the cell's master - its members (coadd_final/weights.csv in_master 1) and the nights admitted into it
    (admit.admitted_rows) - that data_decisions.csv excludes now (core.exclusions, as build_stats_population reads it: the
    wideband rule and its 18 MHz carve-out included). Exclusion is absolute for what a night is part of: a master holding
    one is never extended by an admission. The frozen-statistics ruling (R-GREGG-20261214-FROZEN-STATISTICS-KEEP-NIGHTS-EXCLUDED-SINCE-AS-BUILT) keeps a night excluded since in the
    population's statistics only, never in a co-add."""
    import csv
    from exopipe.phase3.core import exclusions
    from exopipe.phase3.lib.masters import admit as A
    lst, sc = cell.split('_', 1)
    held = set()
    p = os.path.join(cd, 'coadd_final', 'weights.csv')
    if os.path.exists(p):
        with open(p, newline='') as f:
            held = {r['date'] for r in csv.DictReader(f) if r.get('in_master') == '1'}
    held |= set(A.admitted_rows(cd))
    ex = exclusions.load()
    return sorted(d for d in held if ex.is_excluded(lst, sc, d))


def provisional_problem(cd, cell):
    """Why the cell cannot measure an admitted night's stage-2 values, else None: the provisional master of a Stokes whose
    stage-2 values the build recorded (residuals_provisional.csv: I always, V when a member has one) is missing - the
    admitted night's value would be blank, the search-tier gate would find it unmeasured and, under the ruled B-30 policy,
    refuse the cell's whole search (eighth review: 41 installed cells keep no coadd_provisional/). A rebuild decides. Or a
    file is there that is not the one the recorded stage-2 values were measured against (provisional.problem: the cell's
    coadd_provisional/PROVENANCE.json missing, or not of the files and the stage-2 records on disk)."""
    import csv
    import math
    from exopipe.phase3.lib.masters import admit as A
    sc = cell.split('_', 1)[1]
    need = ['I']
    p = os.path.join(cd, A.BUILD_NIGHTS)
    if os.path.exists(p):
        with open(p, newline='') as f:
            for r in csv.DictReader(f):
                try:
                    if math.isfinite(float(r.get('v_rms_mjy'))):
                        need.append('V')
                        break
                except (TypeError, ValueError):
                    pass
    for st, v in PROV:
        pp = os.path.join(cd, 'coadd_provisional', f'{v}_{sc}.fits')
        if st in need and not os.path.exists(pp):
            return (f'{pp} missing: the provisional {st} master the build measured stage 2 against - an admitted night\'s '
                    f'stage-2 {st} value (the search-tier gate\'s) cannot be measured, and the search would refuse the cell '
                    f'for it; not admitted (a rebuild decides)')
    return PV.problem(cd)


def off_grid(d, img, target_shape, cutover):
    """B-03 (a) at admission: a post-cutover night whose survey image is not on the installed master's grid (shape, the
    co-add's test) - a Phase-2 wrong-grid night, kept out of a build until data_decisions.csv excludes it
    (input_resolver.wrong_grid_refusal), so never regridded into an admission. (shape) or None; 'unreadable' when the
    header cannot be read (the night is refused - nothing is assumed about its grid)."""
    from astropy.io import fits
    if d < cutover:
        return None
    try:
        h = fits.getheader(img)
        shape = (int(h['NAXIS2']), int(h['NAXIS1']))
    except Exception:                               # noqa: BLE001 - any unreadable header refuses the night
        return 'unreadable'
    return shape if shape != tuple(target_shape) else None


def move_aside(W, d, stamp):
    """A night's earlier prep files (<cell>/admit/prep/<d>_regrid.fits, _scaled.fits, _scale.json) moved to
    admit/prep/_superseded/<stamp>/ before it is prepared again - coadd.regrid_image reuses an existing regrid, so a re-run
    after a re-image would scale the old pixels (2026-10-15 review). Never deleted; ``stamp`` is unique per run (UTC and
    process id). Returns the names moved."""
    prep = os.path.join(W, 'prep')
    moved = []
    for f in (f'{d}_regrid.fits', f'{d}_scaled.fits', f'{d}_scale.json'):
        if os.path.exists(os.path.join(prep, f)):
            dest = os.path.join(prep, '_superseded', stamp)
            os.makedirs(dest, exist_ok=True)
            os.replace(os.path.join(prep, f), os.path.join(dest, f))
            moved.append(f)
    return moved


def reference_dict(co, path, ent):
    """The reference as coadd.prep_night takes it, from the written copy and its entry (installed_reference): data, WCS,
    beam in pixels and horizon mask as process_lst_freq derives them from its reference, the template grid of the copy."""
    import numpy as np
    from astropy.wcs import WCS
    tmpl_hdr, target_shape = co.build_template_header(path)
    data, hdr = co.load_image(path)
    cd = abs(hdr.get('CDELT1', hdr.get('CD1_1', 0.037)))
    return dict(img_path=path, data=data, wcs=WCS(hdr).celestial, beam_pix=hdr.get('BMAJ', 5 * cd) / cd,
                horizon_mask=~np.isfinite(data) | (data == 0), tmpl_hdr=tmpl_hdr, target_shape=target_shape)


def admit_prep(cell, args, run, out, ran_now):
    """Slice 2: the flow inputs of the nights the installed cell admits (module docstring). Refuses in a production tree
    before cutover, when the cell's population record (build_stats.json: the numbers the admitted night is judged by) is
    missing or fails its content test, or its master holds a night excluded now (population_problem), and when the installed reference
    does not resolve; no input when no night qualifies (each night's reason recorded). With --epochs only cells of the
    named LSTs are selected (deep_stages.select_cells). Per night: a post-cutover survey image off the installed master's
    grid (or unreadable) is refused as an item (B-03 a: off_grid); its earlier prep files are moved aside (move_aside) and
    it is prepared again - a pre-cutover night regridded from its own WCS (prep_night), one whose shape still differs
    refused as an item. A re-run therefore makes every taken night's flow input again, and the flow step re-solves the
    flows older than their inputs - the price of a re-run, kept for correctness (fifth review: a reuse rule could not be
    made to see every way a prepared file goes stale). Outputs: each night's scaled image and the reference copies
    (admit/ref/, content-tested). Each run's record holds the nights of that run: --epochs prepares, and hands to the flow
    step, those nights only. --resume identity: the nights the run decided (the unit's admitted set: those prepared and those
    refused by a verdict on their own image - off the grid, the shape after the regrid; a night refused by an error - an
    unreadable header, an exception caught or a fallback taken while it was prepared - is not, so --resume retries it), every
    input (prep_inputs),
    and the population gate passing now (deep_stages._resume_ok)."""
    from exopipe.phase3.core import record as R
    from exopipe.phase3.lib.masters import admit as A, deep_inplace as IP, deep_stages as DS
    lst, sc = cell.split('_', 1)
    cd = cell_tree(args, cell)
    W = os.path.join(cd, A.ADMIT_DIR)
    with run.unit(f'admit-prep_{cell}', tier='deep', stage='admit-prep', cell=cell) as u:
        DS.not_here(cd, 'the cell tree a night is admitted into', 'admit-prep')
        IP.refuse_production_write(W, 'admit-prep')
        mods, _ = DS.inplace(out)
        co = mods['coadd']
        why_pop = population_problem(cd, cell, co)
        u.check('admit_prep.population_record', why_pop is None, detail=why_pop or 'build_stats.json passes its content test')
        if why_pop:
            u.refuse(why_pop)
        take, why, inputs = prep_inputs(cell, args, co)
        u.set_admitted([d for d, _sd, _img in take])
        u.meta['not_admitted'] = why
        for p in inputs:
            u.add_input(p)
        if not take:
            raise NoInput(f'{cell}: no night to admit ({len(why)} night(s) do not qualify'
                          + (f', e.g. {sorted(why.items())[0]}' if why else '') + ')')
        ents = A.installed_reference(cell, cd)
        refs = A.write_reference(cd, sc, ents)
        for e in ents:
            if refs.get(e['stokes']):
                u.add_output(refs[e['stokes']], 'admit_reference', master=e['path'], factor=e['factor'])
        ref = reference_dict(co, refs['I'], ents[0])
        os.makedirs(os.path.join(W, 'prep'), exist_ok=True)
        os.makedirs(os.path.join(W, 'flow'), exist_ok=True)
        stamp = f'{R.utcnow().replace(":", "")}_{os.getpid()}'
        pairs, rows = [], []
        decided = []         # the nights this run decided (ninth review): prepared, or refused by a verdict on the night's own
        with IP.capture_stdout(DS._log(out, cell, 'admit-prep'), echo=False), ErrorWatch(co) as watch:   # image; an error
            for d, sd, img in take:                                                                     # is retried
                sp = u.plan(os.path.join(W, 'prep', f'{d}_scaled.fits'), 'flow_prep_scaled')
                bad = off_grid(d, img, ref['target_shape'], co.CUTOVER_DATE)
                if bad:
                    u.refuse_item(sp, (f'{d}: survey image header unreadable - its grid cannot be checked (B-03 a); an error, '
                                       f'not a verdict: retried at the next run (a --resume prepares the cell again)'
                                       if bad == 'unreadable' else
                                       f'{d}: survey image {bad[0]}x{bad[1]} is off the installed master\'s grid '
                                       f'{ref["target_shape"][0]}x{ref["target_shape"][1]} - a Phase-2 wrong-grid night, kept '
                                       f'out until data_decisions.csv excludes it (B-03 a; DECISIONS_PENDING item 3)'),
                                  gate='admit-prep.error' if bad == 'unreadable' else 'admit-prep.wrong_grid')
                    if bad != 'unreadable':                  # the image's own grid (a verdict); unreadable: an error
                        decided.append(d)
                    continue
                moved = move_aside(W, d, stamp)
                if moved:
                    u.note(f'{d}: earlier prep files moved aside to {A.ADMIT_DIR}/prep/_superseded/{stamp}/: {moved}')
                watch.start()
                one = co.prep_night(d, sd, img, ref, W, [True])
                if watch.errors:
                    u.refuse_item(sp, f'{d}: an error while it was prepared ({watch.errors[0]}) - not a verdict: retried at '
                                      f'the next run', gate='admit-prep.error')
                    continue
                if one is None:
                    u.refuse_item(sp, f'{d}: shape differs from the master\'s grid after the regrid', gate='admit-prep.grid')
                    decided.append(d)
                    continue
                entry, row = one
                pairs.append(entry)
                rows.append(row)
                decided.append(d)
                inp = os.path.join(W, 'prep', f'{d}_regrid.fits') if row['needs_regrid'] else img
                u.add_output(sp, 'flow_prep_scaled', input_image=inp)
        u.set_admitted(sorted(decided))
        u.meta['admit'] = dict(reference={e['stokes']: dict(path=refs.get(e['stokes']), source=e['path'], factor=e['factor'],
                                                            constdig=e['constdig'], mdwarp=e['mdwarp']) for e in ents},
                               pairs=pairs, dates=[dict(r, needs_regrid=bool(r['needs_regrid'])) for r in rows])
        u.note(f'{cell}: {len(rows)} night(s) prepared for admission ({", ".join(r["date"] for r in rows)}) against the '
               f'installed master / {ents[0]["factor"]:.6f} (MDWARP {ents[0]["mdwarp"]}); {len(why)} night(s) not admitted')


def plan_admit_prep(cell, args, out, planned):
    """Dry-run plan of admit-prep: the nights, the reference, the outputs; gates as the stage applies them."""
    from astropy.io import fits
    from exopipe.phase3.core.record import Refusal
    from exopipe.phase3.lib.masters import admit as A, deep_inplace as IP, deep_stages as DS
    cd = cell_tree(args, cell)
    lines, gates = [], []
    r = IP.is_production_path(os.path.join(cd, A.ADMIT_DIR))
    if r and not _cfg().run_writes_allowed(os.path.join(cd, A.ADMIT_DIR)):     # the flag, or the run's allowance key
        gates.append(f'{cd} is under the production root {r} (run on a copy of the cell: --deep-installed-root)')
    co = DS.inplace(out)[0]['coadd']
    why_pop = population_problem(cd, cell, co)
    if why_pop:
        gates.append(why_pop)
    try:
        take, why = nights(cell, args, co)
        ents = A.installed_reference(cell, cd, read_data=False)
    except Refusal as e:
        return lines, gates + [str(e)]
    h = fits.getheader(ents[0]['path'])
    shape = (int(h['NAXIS2']), int(h['NAXIS1']))
    lines.append(f'nights to admit: {[x[0] for x in take] or "none (no input)"}; not admitted: {len(why)}')
    lines.append(f'reference: {ents[0]["path"]} / {ents[0]["factor"]:.6f} -> {cd}/{A.ADMIT_DIR}/ref/ (MDWARP {ents[0]["mdwarp"]})')
    for d, _sd, img in take:
        bad = off_grid(d, img, shape, co.CUTOVER_DATE)
        lines.append(f'  {d}: {os.path.basename(img)} -> {A.ADMIT_DIR}/prep/{d}_scaled.fits [flow_prep_scaled]'
                     + ((' - REFUSED as an item: survey image header unreadable (B-03 a)' if bad == 'unreadable' else
                         f' - REFUSED as an item: survey image {bad[0]}x{bad[1]} off the master\'s grid (B-03 a)') if bad else ''))
    return lines, gates


# =====================================================================================================================
# slice 4 part 3: the admit stage
# =====================================================================================================================

ADMISSION_COLS = ('date', 'verdict', 'reason', 'image', 'image_sha1', 'v_image', 'v_image_sha1', 'v_products', 'flow',
                  'flow_sha1', 'reference_constdig', 'reference_md5', 'pixel_factor', 'dc1', 'dc2', 'dc2_nsrc', 'guard_median',
                  'guard_median_source', 'night_image', 'night_image_reason', 'epoch_gate', 'epoch_ratio', 'epoch_reason',
                  'qa3_scale', 'qa3_window', 'stage2_i_rms_mjy', 'stage2_i', 'stage2_v_rms_mjy', 'stage2_v', 'qa3_rms_mjy',
                  'beam_area', 'beam_gate', 'build_stats_sha1', 'screen_md5', 'commit', 'utc')
PRODUCTS = tuple((st, kind) for st in ('I', 'V') for kind in ('epoch', 'sub', 'clean'))
PROV = PV.PROV
LOCK = '.admit.lock'


def guard_median(cd):
    """(median, source) of the cell's second-pass DC for coadd.subtract_night's degeneracy guard: the build's own, recorded in
    coadd_final/scale2.csv (a build under masters_build.SCALE2_RECORD 'record'); for a cell whose build kept none (every
    cell built before), the ruled value masters_admit.DC2_MEDIAN_WITHOUT_RECORD (DECISIONS_PENDING item 10) - (None, None)
    while unset: the stage refuses, it never substitutes on its own. A record that fails its own checks refuses (a stale
    record is never read). (An admitted night's own second-pass DC is 1 by construction - it is measured against the master
    its first step scaled it to - so the median matters only for a night whose measurement fails.)"""
    from exopipe.phase3.lib.masters import admit as A
    probs, med, n = A.scale2_problems(cd)
    if probs:
        raise Refusal(f'the build\'s second-pass DC record: {"; ".join(probs[:2])}')
    if med is not None:
        return med, f'recorded: coadd_final/{A.SCALE2} ({n} night(s))'
    v = _cfg().masters_admit.DC2_MEDIAN_WITHOUT_RECORD
    return (None, None) if v is None else (float(v), 'ruled: masters_admit.DC2_MEDIAN_WITHOUT_RECORD')


def stage2_verdict(value, pop, s_hi, s_lo):
    """An admitted night's stage-2 verdict (mJy) against the recorded population (n, gate, median, MAD) with the sigmas in
    force - recorded, never refusing (an admitted night never joins the master)."""
    import math
    if value is None or not math.isfinite(value):
        return 'not measurable'
    if not pop.get('gate'):
        return f'no gate (population of {pop.get("n", 0)} below the minimum)'
    sig = 1.4826 * pop['mad']
    if value > pop['median'] + s_hi * sig:
        return 'outlier-high'
    if value < pop['median'] - s_lo * sig:
        return 'outlier-low'
    return 'pass'


def _sha1(p):
    import hashlib
    h = hashlib.sha1()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def cell_lock(W):
    """The cell's admission lock (<cell>/admit/.admit.lock, exclusive, never waited for): two admit runs on one cell never
    interleave their products or admissions.csv rows (sixth review). Returns the open file; closing it releases the lock."""
    import fcntl
    os.makedirs(W, exist_ok=True)
    p = os.path.join(W, LOCK)
    f = open(p, 'a')
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        raise Refusal(f'another admit run holds {p} - one admission run per cell at a time')
    except OSError as e:                         # any other flock error is said as it is (seventh review)
        f.close()
        raise Refusal(f'{p}: the admission lock cannot be taken ({type(e).__name__}: {e})')
    return f


def install_lease(cd, say):
    """The deep install lock (catalog.INSTALL_LOCK, exclusive, waited for) while the admit stage writes a PRODUCTION cell
    tree (its coadd_final/admissions.csv and subtracted/ products), as production's installs take it (ops/
    membership_rebuild_20261007/install_cell.sh:20) and a deep table pass holds it from its parent snapshot to the fork I
    content test (fork_serve_p3s5_20261008.sh:18-19, 38-39; lib/catalog/deep_chain.take_lock): nothing lands in a cell
    while a pass reads its parents and master. Not taken for a tree outside the production roots (a copy of the cell before
    cutover). Returns the open descriptor (os.close releases it) or None."""
    import fcntl
    from exopipe.phase3.lib.masters import deep_inplace as IP
    if not IP.is_production_path(cd):
        return None
    c = _cfg()
    p = c.catalog.INSTALL_LOCK.format(ops_root=c.paths.OPS_ROOT)
    # the lock is under paths.OPS_ROOT: an existing lock is only flocked (its content never changes); a missing one is
    # created only when this run may write it (the flag, or the run's per-hour allowance key naming it as an exact file of
    # paths.PRODUCTION_WRITES_ALLOWED_OPS_FILES; R-GREGG-20261214-PERHOUR-SIZE-RULE-EXTENSION-AND-PUBLISH-ALLOWANCE-APPROVED)
    if not os.path.exists(p) and not c.run_writes_allowed(p):
        raise Refusal(f'the install lock {p} does not exist and this run may not create it under paths.OPS_ROOT '
                      f'(paths.PRODUCTION_WRITES is False; allowance key {c.allow_key!r}) - production creates it')
    fd = os.open(p, os.O_RDWR | os.O_CREAT, 0o664)
    try:
        say(f'waiting for the install lock {p} (no admission while a deep table pass reads the parents)')
        fcntl.flock(fd, fcntl.LOCK_EX)
    except BaseException:
        os.close(fd)
        raise
    say(f'install lock {p} held')
    return fd


class ErrorWatch:
    """An admission never rests on an error (seventh to tenth reviews): its row is final (never admitted twice), and
    production's code on a night's path turns some exceptions into a value - a skipped source, a fallback fit, NaN, False,
    None, a FAIL - or into a counted B-30 fallback (the tenth review: a block of the striation model left out, the product
    published with it). So an I/O, IERS or memory error could refuse a night for good or admit a wrong product. While the
    night is measured, ``errors`` lists both: what the co-add's own try/excepts on the path caught (coadd._caught - every
    except clause on the path is pinned by tests/test_masters_admit6.py) and every fallback event recorded since (counted or
    refused - a refusal inside a broad except is still recorded). The night loop runs inside the watch, start() opens a
    night's, the loop's exit closes it. A night with an error is refused as an item (no row) and retried at the next run."""

    def __init__(self, co):
        self.co, self._fm = co, None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.co.CAUGHT, self._fm = None, None       # closed on every exit of the stage's night loop
        return False

    def start(self):
        from exopipe.phase3.core import fallback
        self.co.CAUGHT = []
        self._fm = fallback.mark()

    @property
    def errors(self):
        from exopipe.phase3.core import fallback
        out = list(self.co.CAUGHT or [])
        if self._fm is not None:
            refs, counts = fallback.since(self._fm)
            out += [f'{k}: {d}' for k, d in refs] + [f'{k}: a fallback taken ({n})' for k, n in sorted(counts.items())]
        return out


def prep_changed(prep):
    """The inputs of the admit-prep record whose content changed since it ran ([] = its preparation is current): a
    re-imaged or re-dewarped image, a master changed in place, another population record (sixth review)."""
    from exopipe.phase3.core import record as R
    return sorted(p for p, fp in (prep.get('inputs') or {}).items() if not R.same_fingerprint(fp, R.fingerprint(p)))


def v_status(co, sd, freq_str):
    """(V image to admit or None, what): the night's V image as the finder in force gives it; when it gives none although
    the night has one (core.inputs.stokes_v_image, the co-add's own choice), the same-state rule refused it - with its
    reason (core.inputs.state_mismatch) - and that refusal is the admission's to record (sixth review). Its X-Y
    calibration is not judged here: a night of another than the cell's Stokes V co-add waits (v_wait). One whose calibration
    cannot be read (an empty or cut file, a card that is no name) is refused in Stokes V alone."""
    cand = CI.stokes_v_image(sd, freq_str)
    try:
        curve = VS.of_file(cand).curve if cand else None
    except Refusal as e:
        return None, f'refused (B-03 same-state): {e}'
    with CI.v_nights_of(curve):
        v = co.find_stokes_v_deep_image(sd, freq_str)
        if v:
            return v, 'admitted'
        if cand is None:
            return None, 'no V image'
        why = CI.state_mismatch(sd, freq_str, cand, 'V') or 'the finder in force gives none'
    return None, f'refused (B-03 same-state): {why}'


def admit_inputs(cell, args, co, out, held=()):
    """(todo, inputs, admit-prep record, flow record) of the admit stage, as the stage records them - also its --resume
    identity: the nights admit-prep prepared that still qualify now, with every input (prep_inputs' records, masters and
    images; the admit-prep and flow records; each night's scaled input, flow, V image and beam-gate image; the reference
    copies; the provisional masters and their identity record; the scale and correction tables; a master-dewarped cell's
    screen record and screen, admit.screen_inputs). Refuses without a done admit-prep record or a done
    flow admit record made from it. ``held``: the unit's own nights, for a --resume check (prep_inputs)."""
    from exopipe.phase3.core import record as R
    from exopipe.phase3.lib.masters import admit as A, deep_stages as DS
    cd = cell_tree(args, cell)
    lst, sc = cell.split('_', 1)
    W = os.path.join(cd, A.ADMIT_DIR)
    prep = DS.done_record(out, 'admit-prep', cell)
    if not prep:
        raise Refusal(f'no done masters admit-prep record of {cell} under {out} - run `masters --tier deep --stages '
                      f'admit-prep` first')
    frec = R.load_record(out, 'flow', f'admit_{cell}')
    fmeta = ((frec or {}).get('meta') or {}).get('admit') or {}
    if not frec or frec.get('status') != 'done' or fmeta.get('admit_prep_record') != prep.get('run_id'):
        raise Refusal(f'no done flow admit record of {cell} made from admit-prep run {prep.get("run_id")} (found '
                      f'{(frec or {}).get("status", "none")}, from {fmeta.get("admit_prep_record")}) - run `flow --tier deep '
                      f'--stages admit` after admit-prep')
    take, _why, inputs = prep_inputs(cell, args, co, held=held)
    prepared = {r['date'] for r in ((prep.get('meta') or {}).get('admit') or {}).get('dates', [])}
    todo = [x for x in take if x[0] in prepared]
    fs = _cfg().masters_fluxscale
    inputs = list(inputs) + [R.record_path(out, 'masters', f'admit-prep_{cell}'), R.record_path(out, 'flow', f'admit_{cell}'),
                             fs.SCALE_TABLE, fs.FLUXCORR_TABLE]
    inputs += [os.path.join(W, 'ref', f'{v}_{sc}.fits') for _st, v in PROV]
    inputs += [p for p in (os.path.join(cd, 'coadd_provisional', f'{v}_{sc}.fits') for _st, v in PROV) if os.path.exists(p)]
    inputs += [p for p in (PV.path_of(cd),) if os.path.exists(p)]   # their identity record, which the stage's gate reads
    inputs += A.screen_inputs(cell, A.master_path(cd), _cfg().masters_verify.DEWARP_SCREEN_RECORD)   # item 7
    freq_str = DS._freq(sc)
    for d, sd, _img in todo:
        inputs += [os.path.join(W, 'prep', f'{d}_scaled.fits'), os.path.join(W, 'flow', f'{d}_scaled_flow.npy')]
        v_img, _w = v_status(co, sd, freq_str)
        bimg = co.beam_gate_image(lst, sc, d, sci=sd)
        inputs += [p for p in (v_img, bimg) if p]
        if co.HEADER_STANDARD == 'full':                 # WAVE2 OUTPUT: the V images the night's THERMNOI may be measured on
            from exopipe.phase3.lib.masters import thermnoi as TN
            inputs += TN.candidates(sd, sc)
    return todo, list(dict.fromkeys(inputs)), prep, frec


def move_aside_files(folder, names, stamp):
    """Earlier files of a night in ``folder`` moved to <folder>/_superseded/<stamp>/ before they are made again (the co-add
    reuses an existing regrid; every other file is made again) - never deleted. Returns the names moved."""
    moved = []
    for f in names:
        if os.path.exists(os.path.join(folder, f)):
            dest = os.path.join(folder, '_superseded', stamp)
            os.makedirs(dest, exist_ok=True)
            os.replace(os.path.join(folder, f), os.path.join(dest, f))
            moved.append(f)
    return moved


def admission_rows(cd):
    """{date: row} of <cell>/coadd_final/admissions.csv ({} when none)."""
    import csv
    from exopipe.phase3.lib.masters import admit as A
    p = os.path.join(cd, 'coadd_final', A.ADMISSIONS)
    return {r['date']: r for r in csv.DictReader(open(p, newline=''))} if os.path.exists(p) else {}


def note_thermnoi(u, co, label):
    """WAVE2 OUTPUT (writers step 1): each night coadd.night_standard_cards gave no THERMNOI since coadd.THERMNOI_RECORD was
    last cleared is named in a note on the unit record, with why; the record is cleared. (The V images a THERMNOI may be
    measured on are inputs already: thermnoi.candidates, in the stage's input set.)"""
    for sd, band, why in dict.fromkeys((sd, band, why) for sd, band, val, _v, why in co.THERMNOI_RECORD if val is None):
        u.note(f'{label}: no THERMNOI for {os.path.basename(sd)} {band}: {why}'[:600])   # once per night (B-05 passes repeat it)
    del co.THERMNOI_RECORD[:]


def alignment_refusal(nr):
    """(reason, admissions.csv columns) of a night coadd.final_night refused before it made an image: ``nr`` None (off the
    master's grid) or its dict with params None - a blank field (no gate row), or a flux scale that cannot be measured, which
    the build records as a FAIL of the night-image gate and the deep search refuses under that gate; so does this row."""
    gate = (nr or {}).get('gate') or {}
    reason = 'its survey image is off the master\'s grid' if nr is None else gate.get('reason') or 'blank field'
    cols = dict(verdict='refused', reason=f'alignment: {reason}',
                qa3_window='' if nr is None else ('inside' if nr['qa3_in'] else 'OUTSIDE'))
    if gate.get('verdict') == 'FAIL':
        cols.update(night_image='FAIL', night_image_reason=gate.get('reason', ''))
    return reason, cols


NO_STAGE2_V = 'not measurable (no V co-add of its calibration to subtract)'    # stage2_v of a night taken with nothing subtracted
V_COLS = ('v_image', 'v_image_sha1', 'v_products', 'stage2_v_rms_mjy', 'stage2_v')


def write_admissions(cd, rows, v_only=False):
    """Append ``rows`` to <cell>/coadd_final/admissions.csv (ADMISSION_COLS; written to a temporary name and renamed). The
    stage calls it under the cell lock, once per night as soon as the night's outcome is final. ``v_only``: a night whose
    Stokes V waited: its V_COLS alone are set, in its own row."""
    import csv
    from exopipe.phase3.lib.masters import admit as A
    p = os.path.join(cd, 'coadd_final', A.ADMISSIONS)
    old = list(csv.DictReader(open(p, newline=''))) if os.path.exists(p) else []
    if v_only:
        new = {r['date']: {k: r[k] for k in V_COLS} for r in rows}
        for r in old:
            r.update(new.pop(r['date'], {}))
        if new:
            raise RuntimeError(f'{p} has no row of {sorted(new)} to add the Stokes V of')
        rows = []
    # the existing file's group, mode and ACL, or the directory's rule for a new file (core/placement.atomic)
    with placement.atomic(p) as tmp, open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(ADMISSION_COLS), extrasaction='raise')
        w.writeheader()
        w.writerows(old + rows)
    return p


def admit_stage(cell, args, run, out, ran_now):
    """Slice 4 (plan/wave2/DADMIT_DESIGN.md "Slice 4 part 3"): the nights admit-prep prepared and the flow step aligned,
    admitted into the INSTALLED master's frame and scale with the build's own per-night functions - coadd.final_night
    against the installed master in native units (the admission reference), the V night as the build's V loop aligns it,
    coadd.measure_scale2 against the same master, coadd.subtract_night with the guard median, each product baked with
    shflux.bake (the pinned tables' factor = the installed one, checked), the epoch products stamped as the archive
    publish stamps a member's (coadd.epoch_standard_header), written to <cell>/subtracted/ with ADMITTED cards (the night's
    products placed together, core/placement.atomic_many: a refusal refuses the night by name, gate admit.placement, with no
    row), and each night's row appended to coadd_final/admissions.csv as soon as its outcome is final.
    Refuses before any night: a production tree before cutover; another admit run on the cell (its lock); the population
    gate; no done admit-prep / flow admit record (admit_inputs); admit-prep's inputs changed since it ran (prep_changed); a
    master-dewarped cell (DECISIONS_PENDING item 7); no guard median (item 10); no pinned flux scale or one that is not the
    installed factor. Per night - every product it would have refused by name when the night is: its products present but
    not an interrupted admission's (ADMITTED products without a row are moved aside and the night redone); its survey image
    not the one admit-prep prepared (re-imaged since); its flow not current (the build's freshness gate, newer than its
    scaled input, the flow record's own content test); refused at alignment, by the night-image check or by the epoch check
    (a 'refused' row, no product: a rebuild decides). V follows the build: no V image, or no V master, means no V product;
    a V image the same-state rule refuses is refused by name and recorded; one of another calibration than the V Masters is
    taken with nothing subtracted (v_wait; card VCOADD on its 'sub' and 'clean') and has no stage-2 value. Stage 2 (vs the
    provisional masters), the stage-3 window and the beam gate are recorded, never refusing. --resume identity: the nights (todo), every input
    (admit_inputs) and the population gate applied now."""
    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS
    from exopipe.phase3.core import record as R, validate
    from exopipe.phase3.lib.masters import (admit as A, build_stats as BS, deep_inplace as IP, deep_stages as DS,
                                            flux_correction as FC, shflux as SH)
    from exopipe.phase3.lib.dewarp import master_dewarp as MD
    lst, sc = cell.split('_', 1)
    fl, freq_str = sc, DS._freq(sc)
    cd = cell_tree(args, cell)
    W = os.path.join(cd, A.ADMIT_DIR)
    with run.unit(f'admit_{cell}', tier='deep', stage='admit', cell=cell) as u:
        DS.not_here(cd, 'the cell tree a night is admitted into', 'admit')
        for d_ in (W, os.path.join(cd, 'subtracted'), os.path.join(cd, 'coadd_final')):
            IP.refuse_production_write(d_, 'admit')
        lock = cell_lock(W)
        lease = None
        try:
            lease = install_lease(cd, u.note)
            mods, _ = DS.inplace(out)
            co = mods['coadd']
            why_pop = population_problem(cd, cell, co)
            u.check('admit.population_record', why_pop is None, detail=why_pop or 'build_stats.json passes its content test')
            if why_pop:
                u.refuse(why_pop)
            todo, inputs, prep, frec = admit_inputs(cell, args, co, out)
            u.set_admitted([x[0] for x in todo])
            for p in inputs:
                u.add_input(p)
            ents = A.installed_reference(cell, cd)

            def fail(gate, why):
                u.check(gate, False, detail=why[:400])
                u.refuse(why)
            refs, med, med_src, factor, scr = admit_gates(cell, cd, prep, frec, ents, fail, write=True)
            row = DS.scale_row(lst, sc)
            corr_t = FC.load_table(_cfg().masters_fluxscale.FLUXCORR_TABLE)
            if not todo:
                raise NoInput(f'{cell}: no night admit-prep prepared still qualifies')
            ref = reference_dict(co, refs['I'], ents[0])
            ref_hdr = fits.getheader(refs['I'])
            cdelt = abs(ref_hdr.get('CDELT1', ref_hdr.get('CD1_1', 0.037)))
            fref = dict(data=ref['data'], wcs=ref['wcs'], beam_pix=ref['beam_pix'], horizon_mask=ref['horizon_mask'],
                        cd=cdelt, tmpl_hdr=ref['tmpl_hdr'], target_shape=ref['target_shape'])
            fin_v = co.load_image(refs['V'])[0] if refs.get('V') else None
            final_wcs = WCS(ref['tmpl_hdr']).celestial
            coadd_mask = ~np.isfinite(ref['data']) | (ref['data'] == 0)
            m_inst = np.squeeze(fits.getdata(ents[0]['path'])).astype(np.float64)     # the installed (baked) I master
            prov_d = {}
            for st, v in PROV:
                pp = os.path.join(cd, 'coadd_provisional', f'{v}_{sc}.fits')
                prov_d[st] = co.load_image(pp)[0] if os.path.exists(pp) else None
                if scr and prov_d[st] is not None:             # the dewarp resampled coadd_final/ and subtracted/, not
                    w = MD.resample(prov_d[st], scr['sx'], scr['sy'])   # these: into the dewarped master's frame, as the
                    if w is None:                                       # members' products were resampled
                        raise RuntimeError(f'{pp}: shape {prov_d[st].shape} is not the screen\'s {scr["sx"].shape}')
                    prov_d[st] = np.nan_to_num(w, nan=0.0)     # load_image's convention
            bst = BS.read(cd)
            S = BS.settings_in_force(co, _cfg())
            prep_rows = {r['date']: r for r in ((prep.get('meta') or {}).get('admit') or {}).get('dates', [])}
            flow_outs = {o['path']: o for o in frec.get('outputs', [])}
            stale_rec = A.stale_admissions(cd)
            if stale_rec:                                              # rows of a master the cell no longer has (eighth review)
                u.note(f'coadd_final/{A.ADMISSIONS} holds admissions into another master - moved aside to {stale_rec}')
            prep_final, native, subd = os.path.join(W, 'prep_final'), os.path.join(W, 'sub_native'), os.path.join(cd, 'subtracted')
            for d_ in (prep_final, native, subd):                      # a copied tree may lack subtracted/
                os.makedirs(d_, exist_ok=True)
            stamp = f'{R.utcnow().replace(":", "")}_{os.getpid()}'
            commit = R.git_commit(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
            bs_sha1 = _sha1(os.path.join(cd, 'coadd_final', BS.FILE))
            ref_md5 = A.master_identity(cd)[1]                         # the master's pixels (its CONSTDIG names its nights only)
            m_i, m_v = (next((e['path'] for e in ents if e['stokes'] == s), None) for s in ('I', 'V'))
            v_members, prov_v = v_alone(co, m_i, m_v), v_provisional(cd, sc)
            owed = v_owed(cd, sc, [x[0] for x in todo])
            n_adm = n_ref = 0
            decided = []                                               # the nights given a row by this run (eighth review)
            with IP.capture_stdout(DS._log(out, cell, 'admit'), echo=False), ErrorWatch(co) as watch:
                for d, sd, img in todo:
                    rowd = dict.fromkeys(ADMISSION_COLS, '')
                    rowd.update(date=d, image=img, image_sha1=_sha1(img), reference_constdig=ents[0]['constdig'] or '',
                                reference_md5=ref_md5, screen_md5=scr['md5'] if scr else '',
                                pixel_factor=f'{factor:.9f}', guard_median=f'{med:.6f}', guard_median_source=med_src,
                                build_stats_sha1=bs_sha1, commit=commit, utc=R.utcnow())
                    dests = {k: os.path.join(subd, f'{d}_{k[0]}_{k[1]}_{fl}.fits') for k in PRODUCTS}
                    v_img, v_what = v_status(co, sd, freq_str)
                    if v_img and fin_v is None:
                        v_img, v_what = None, 'no V master in the cell'
                    late, v_kept = d in owed, v_img                    # late: its Stokes I is admitted, the V products alone
                    try:
                        wait = v_wait(v_img, m_v, cell, d, v_members, prov_v) if v_img else None
                    except Refusal as e:                               # a V Master's calibration cannot be read: V alone
                        v_img, v_what, wait = None, f'refused (B-03 same-state): {e}', None
                    bare = VS.is_bare(wait)                            # nothing is subtracted from its Stokes V
                    if late and (wait and not bare or not v_img):
                        for k in PRODUCTS:
                            if k[0] == 'V':
                                u.plan(dests[k], 'admitted_epoch')
                                u.refuse_item(dests[k], f'{d}: ' + (wait or f'its Stokes V waited and has no image to admit now ({v_what})'),
                                              gate='admit.v_state')
                        continue
                    if v_img and wait:                                 # another calibration than the V Master, or its member
                        v_img, v_what = v_img if bare else None, wait
                        u.note(wait)
                    want = [k for k in PRODUCTS if (k[0] == 'I' and not late) or (k[0] == 'V' and v_img)]
                    for k in want:
                        u.plan(dests[k], 'admitted_epoch')
                    if v_what.startswith('refused'):                  # the same-state rule refused the V image: by name
                        for k in PRODUCTS:
                            if k[0] == 'V':
                                u.plan(dests[k], 'admitted_epoch')
                                u.refuse_item(dests[k], f'{d}: V {v_what}', gate='admit.v_same_state')

                    def refuse_night(reason, gate):
                        for k in want:
                            u.refuse_item(dests[k], f'{d}: {reason}', gate=gate)
                    present = [p for k, p in dests.items() if os.path.exists(p) and not (late and k[0] == 'I')]
                    if present:
                        if all(fits.getheader(p).get('ADMITTED') is True for p in present):
                            moved = move_aside_files(subd, [os.path.basename(p) for p in present], stamp)
                            u.note(f'{d}: products of an interrupted admission (ADMITTED, no admissions.csv row) moved aside '
                                   f'to subtracted/_superseded/{stamp}/ and the night admitted again: {moved}')
                        else:
                            refuse_night('products already in subtracted/ that no admission made - nothing is replaced',
                                         'admit.exists')
                            continue
                    prow = prep_rows.get(d) or {}
                    if prow.get('align_img') != img:
                        refuse_night(f'its survey image {os.path.basename(img)} is not the one admit-prep prepared '
                                     f'({os.path.basename(str(prow.get("align_img")))}) - re-imaged since: run admit-prep '
                                     f'and the flow again', 'admit.reimaged')
                        continue
                    fp = os.path.join(W, 'flow', f'{d}_scaled_flow.npy')
                    sp = os.path.join(W, 'prep', f'{d}_scaled.fits')
                    stale = [r for _d, r in co._flow_freshness(W, [(d, sd, img)])]   # the build's gate (no flow / older)
                    if not stale and os.path.getmtime(fp) < os.path.getmtime(sp):
                        stale = ['flow older than its scaled input']
                    if not stale:
                        fo = flow_outs.get(os.path.abspath(fp))
                        if fo is None:
                            stale = ['not an output of the flow admit record']
                        else:
                            bad = [t for t in validate.run(fo['class'], fp, **(fo.get('ctx') or {})) if not t['passed']]
                            if bad:
                                stale = [f'its content test {bad[0]["name"]} ({str(bad[0].get("detail", ""))[:120]})']
                    if stale:
                        refuse_night(f'its flow is not current ({stale[0]}) - run `flow --tier deep --stages admit`',
                                     'admit.flow')
                        continue
                    rowd.update(flow=fp, flow_sha1=_sha1(fp), v_image=v_kept or '', v_image_sha1=_sha1(v_kept) if v_kept else '',
                                v_products=v_what)
                    move_aside_files(prep_final, [f'{d}_regrid.fits', f'{d}_scale_remeasure.fits', f'{d}_I.fits',
                                                  f'{d}_V.fits'], stamp)
                    move_aside_files(native, [f'{d}_{st}_{kind}_{fl}.fits' for st, kind in PRODUCTS], stamp)
                    watch.start()                                      # the night's whole measurement (ninth review)
                    nr = co.final_night(d, sd, img, fref, W, prep_final, [True], lst, fl, 'MASTER')
                    if watch.errors:                                   # an error, not a verdict: retried, no row
                        refuse_night(f'an error while it was aligned or checked ({watch.errors[0]}) - not a verdict: retried '
                                     f'at the next run', 'admit.error')
                        continue
                    if nr is None or nr['params'] is None:
                        reason, cols = alignment_refusal(nr)
                        rowd.update(cols)
                        refuse_night(f'refused at alignment: {reason}', 'admit.alignment')
                        if late:                                       # its row (Stokes I admitted, V waiting) stays
                            continue
                        write_admissions(cd, [rowd])
                        n_ref += 1
                        decided.append(d)
                        continue
                    pa = nr['params']
                    v_out = os.path.join(prep_final, f'{d}_V.fits')
                    if v_img:
                        v_ok = co.process_variant_image(v_img, pa['flow'], pa['scale_map'], fref['tmpl_hdr'],
                                                        fref['target_shape'], v_out, co._product_mapping(v_img, img, pa['regrid']))
                        if watch.errors or not (v_ok and os.path.exists(v_out)):   # tenth review: process_variant_image
                            why = (watch.errors or ['no aligned V image written'])[0]   # fails only through its except - an
                            refuse_night(f'an error while its V image was aligned ({why}) - not a verdict: retried at the '
                                         f'next run', 'admit.error')            # error of the night, not a V verdict
                            continue
                    coeffs2, n2 = co.measure_scale2(nr['i_out'], ref['data'], final_wcs, ref['beam_pix'], coadd_mask, ref_hdr)
                    del co.THERMNOI_RECORD[:]
                    with CI.v_nights_of(VS.of_file(v_img).curve if v_img else None):      # it looks the night's V image up again
                        co.subtract_night(d, sd, img, nr['i_out'], v_out, coeffs2, n2, med, ref['data'],
                                          np.zeros_like(fin_v) if bare else fin_v, final_wcs,
                                          coadd_mask, ref['beam_pix'], fref['tmpl_hdr'], fref['target_shape'], native, fl,
                                          freq_str, first_scale=pa['scale_map'])
                    note_thermnoi(u, co, d)                     # WAVE2 OUTPUT: a night without THERMNOI is named
                    baked = {}
                    for k in (want if not late else [x for x in PRODUCTS if x[0] == 'I'] + want):   # (the I pair: checked below)
                        src = os.path.join(native, f'{d}_{k[0]}_{k[1]}_{fl}.fits')
                        if not os.path.exists(src):
                            raise RuntimeError(f'{d}: coadd.subtract_night wrote no {os.path.basename(src)}')
                        with fits.open(src) as h:
                            dd, hd = SH.bake(h[0].data, h[0].header.copy(), sc, row, corr_t)
                        hd['ADMITTED'] = (True, 'admitted into the installed master after its build (D-ADMIT)')
                        hd['ADMITREF'] = (str(ents[0]['constdig'] or '')[:32], 'CONSTDIG of the installed master')
                        if bare and k[0] == 'V' and k[1] != 'epoch':
                            hd[VS.VCOADD] = VS.BARE_CARD
                        if scr:                                # the dewarped master's provenance, as its members' products
                            for kc, vc in scr['cards'].items():
                                hd[kc] = vc
                            hd['ADMWARP'] = ('flow', 'aligned to the dewarped master by its flow; no screen applied (D-ADMIT)')
                        baked[k] = (dests[k], dd, hd)
                    ng = nr['gate']
                    e_ok, e_why, e_med, _n = co._epoch_content_arrays(
                        np.squeeze(baked[('I', 'epoch')][1]).astype(np.float64), m_inst,
                        np.squeeze(baked[('I', 'sub')][1]).astype(np.float64), 'I')
                    rowd.update(dc1=pa.get('flux_dc', ''), dc2=f'{float(coeffs2[0]):.6f}', dc2_nsrc=n2,
                                night_image=ng['verdict'], night_image_reason=ng.get('reason', ''),
                                epoch_gate='pass' if e_ok else 'FAIL', epoch_ratio='' if e_med is None else f'{e_med:.4f}',
                                epoch_reason=e_why, qa3_scale=f'{pa["qa3_scale"]:.5f}', qa3_window=pa['qa3_window'],
                                qa3_rms_mjy=f'{1e3 * pa["qa3_rms"]:.2f}')
                    for st, margin, col in (('I', 0.15, 'stage2_i'), ('V', 0.25, 'stage2_v')):
                        ap = nr['i_out'] if st == 'I' else v_out
                        val = None
                        if prov_d[st] is not None and os.path.exists(ap) and (st == 'I' or v_img and not bare):
                            x = co.compute_residual_rms(co.load_image(ap)[0], prov_d[st], ref['horizon_mask'],
                                                        margin_frac=margin)
                            val = float(x) * 1000 if np.isfinite(x) else None
                        rowd[f'{col}_rms_mjy'] = '' if val is None else f'{val:.4f}'
                        rowd[col] = ('not measurable (no provisional master)' if prov_d[st] is None else
                                     'no V product' if st == 'V' and not v_img else
                                     NO_STAGE2_V if st == 'V' and bare else
                                     stage2_verdict(val, bst['stage2'][st], S['OUTLIER_SIGMA'], S['LOW_OUTLIER_SIGMA']))
                    bimg = co.beam_gate_image(lst, fl, d, sci=sd)
                    area = co.beam_area(bimg) if bimg else None
                    bg = bst['beam_gate']
                    rowd['beam_area'] = '' if area is None else f'{area:.6g}'
                    rowd['beam_gate'] = ('not measurable' if area is None else
                                         f'no gate (population of {bg.get("n", 0)})' if not bg.get('gate') else
                                         'outlier' if area > S['BEAM_GATE_RATIO'] * bg['median_area'] else 'pass')
                    if watch.errors:                                   # caught after the alignment: the V image, the second-
                        refuse_night(f'an error while it was measured ({watch.errors[0]}) - not a verdict: retried at the '
                                     f'next run', 'admit.error')       # pass scale, the products, the beam area
                        continue
                    if ng['verdict'] == 'FAIL' or not e_ok:
                        why = ('night-image check FAIL: ' + ng.get('reason', '') if ng['verdict'] == 'FAIL'
                               else 'epoch-image check FAIL: ' + e_why)
                        rowd.update(verdict='refused', reason=why)
                        refuse_night(why, 'admit.night_image' if ng['verdict'] == 'FAIL' else 'admit.epoch')
                        if late:
                            continue
                        write_admissions(cd, [rowd])                   # no product published (the epoch gate's rule)
                        n_ref += 1
                        decided.append(d)
                        continue
                    baked = {k: baked[k] for k in want}
                    # the night's products placed together (core/placement.atomic_many: a new product takes the
                    # directory's rule - an earlier one was moved aside or refused above). A placement refusal places none
                    # of them (a failed later rename leaves the earlier ones live, and the reason names them) and refuses
                    # the night by name with no admissions.csv row: the next run admits it again (ADMITTED products without
                    # a row are moved aside first). A killed earlier write's temporary files go first
                    placement.sweep([dests[k] for k in baked])
                    try:
                        with placement.atomic_many([dests[k] for k in baked]) as tmps:
                            for k, (dest, dd, hd) in baked.items():
                                fits.writeto(tmps[dest], dd, hd)
                                if k[1] == 'epoch':                    # the members' epoch stamp (the archive publish's)
                                    co.epoch_standard_header(tmps[dest], fl, k[0], lst,   # its own source: the
                                                             own_src=(img if k[0] == 'I' else v_img))   # night's image
                    except placement.PlacementRefusal as e:
                        refuse_night(f'its products were not placed ({e}) - no admissions.csv row: admitted again at the '
                                     f'next run', 'admit.placement')
                        continue
                    except co.EpochHeaderRefusal as e:         # the epoch stamp refused this night's epoch (no time block,
                        refuse_night(f'its epoch header was refused ({e}) - not a verdict, none of its products placed, no '
                                     f'admissions.csv row: retried at the next run', 'admit.epoch_header')
                        continue                               # no own-source RESTFRQ): the night by name, not the stage
                    rowd.update(verdict='admitted')
                    write_admissions(cd, [rowd], v_only=late)          # the row as soon as the products are in place
                    n_adm += 1
                    decided.append(d)
                    for k in baked:
                        u.add_output(dests[k], 'admitted_epoch', source=(img if k[0] == 'I' else v_img))
            u.set_admitted(sorted(decided))     # a night refused as an item (no row) is not finished: --resume retries it
            if n_adm or n_ref:
                u.add_output(os.path.join(cd, 'coadd_final', A.ADMISSIONS), 'admissions')
            u.meta['admit'] = dict(admitted=n_adm, refused=n_ref, guard_median=med, guard_median_source=med_src,
                                   factor=factor, admit_prep_record=prep.get('run_id'), flow_record=frec.get('run_id'))
            u.note(f'{cell}: {n_adm} night(s) admitted, {n_ref} refused by their checks (admissions.csv); guard median {med} '
                   f'({med_src})')
        finally:
            if lease is not None:
                os.close(lease)
            lock.close()


def admit_gates(cell, cd, prep, frec, ents, fail, write):
    """The admit stage's gates before any night, in its order - one definition for the stage and its dry-run plan (seventh
    review: the plan lacked three of them): the installed masters of the flux-scale version the bake writes on a night (none:
    'installed'; loo_link.scale_mix); admit-prep's inputs unchanged since it ran; a master-dewarped cell's screen
    (item 7: admit.mdwarp_screen; every Stokes master of the measurement, provisional masters un-warped on the screen's grid);
    the reference copies (write=True: written, or refused when an existing one differs; write=False: an existing copy compared,
    nothing written); the admit flows made against this reference (its MASTER:<COADDOP>:<CONSTDIG> signature - the installed
    master's cards, which the copy carries); a guard median (item 10); the pinned scale row x correction = each installed
    master's pixel factor. ``fail(gate, why)``: the stage refuses at the first, the plan lists each. Returns (reference
    copies or None, guard median, its source, bake factor, the screen or None)."""
    from astropy.io import fits
    from exopipe.phase3.lib.flow import steps_deep as FSD
    from exopipe.phase3.lib.masters import admit as A, deep_stages as DS
    lst, sc = cell.split('_', 1)
    from exopipe.phase3.lib.masters import loo_link
    for e in ents:                                             # shflux.bake writes no flux-scale version on a night: {}
        mix = loo_link.scale_mix(e['path'], None, [(f'an admitted {e["var"][0]} night of {cell} as shflux.bake writes it', {})])
        if mix:
            fail('admit.flux_version', mix)
    changed = prep_changed(prep)
    if changed:
        fail('admit.prep_inputs', f'admit-prep\'s inputs changed since it ran ({", ".join(os.path.basename(p) for p in changed[:4])}'
                                  f'{" ..." if len(changed) > 4 else ""}) - run admit-prep and the flow step again')
    scr = None
    if any(e['mdwarp'] for e in ents):         # item 7: the flow aligns to the dewarped master (the reference copy is the
        if not all(e['mdwarp'] for e in ents):  # installed master); the stage-2 number needs the provisional masters resampled
            fail('admit.mdwarp', f'{cell}: MDWARP on {[e["var"] for e in ents if e["mdwarp"]]} only - the cell\'s masters '
                                 f'are not of one dewarp')
        try:
            scr = A.mdwarp_screen(cell, ents[0]['path'], _cfg().masters_verify.DEWARP_SCREEN_RECORD)
        except Refusal as e:
            fail('admit.mdwarp', str(e))
        for e in ents:
            if scr and any(e['header'].get(k) != v[0] for k, v in scr['cards'].items()):
                fail('admit.mdwarp', f'{e["path"]}: its MDW* cards are not the {ents[0]["var"]} master\'s - the cell\'s '
                                     f'masters are not of one dewarp')
        for st, v in PROV:
            pp = os.path.join(cd, 'coadd_provisional', f'{v}_{sc}.fits')
            if scr and os.path.exists(pp):
                h = fits.getheader(pp)
                if h.get('MDWARP') or (h.get('NAXIS2'), h.get('NAXIS1')) != scr['sx'].shape:
                    fail('admit.mdwarp', f'{pp}: MDWARP {h.get("MDWARP")!r}, shape {(h.get("NAXIS2"), h.get("NAXIS1"))} - '
                                         f'not an un-warped provisional master on the screen\'s grid {scr["sx"].shape}')
    refs = None
    if write:
        refs = A.write_reference(cd, sc, ents)
    else:
        bad = A.reference_problems(cd, sc, ents)
        if bad:
            fail('admit.reference', f'{bad[0]} exists with other content: the installed master changed since the admission '
                                    f'reference was written - admit into the new master from a fresh <cell>/{A.ADMIT_DIR}/')
    sig = FSD.admit_signature(ents[0]['path'])
    if ((frec.get('meta') or {}).get('admit') or {}).get('reference_signature') != sig:
        fail('admit.flow_reference', f'the admit flows were made against another reference than {sig} - run admit-prep and '
                                     f'the flow again')
    try:
        med, med_src = guard_median(cd)
    except Refusal as e:                       # the build's record fails its own checks
        med, med_src, why_med = None, None, str(e)
    else:
        why_med = None if med is not None else (f'{cell}: no build records its median second-pass DC and '
                                                f'masters_admit.DC2_MEDIAN_WITHOUT_RECORD is unset - the degeneracy guard '
                                                f'needs one (DECISIONS_PENDING item 10; nothing is substituted)')
    if why_med:
        fail('admit.guard_median', why_med)
    factor, what = DS.bake_factor(lst, sc)                     # the pinned tables, as the fluxscale stage reads them
    if factor is None:
        fail('admit.bake_factor', f'{cell}: no flux scale to bake an admitted night with ({what})')
    else:
        for e in ents:
            if abs(factor - e['factor']) > 1e-9 * abs(e['factor']):
                fail('admit.bake_factor', f'the pinned scale row x correction {factor:.9f} is not the installed {e["var"]} '
                                          f'master\'s pixel factor {e["factor"]:.9f} - an admitted night would not be on '
                                          f'its scale')
    return refs, med, med_src, factor, scr


def plan_admit(cell, args, out, planned):
    """Dry-run plan of the admit stage: the gates as the stage applies them, the nights and their products."""
    from exopipe.phase3.core.record import Refusal as _Ref
    from exopipe.phase3.lib.masters import admit as A, deep_inplace as IP, deep_stages as DS
    cd = cell_tree(args, cell)
    lines, gates = [], []
    r = IP.is_production_path(os.path.join(cd, A.ADMIT_DIR))
    if r and not _cfg().run_writes_allowed(os.path.join(cd, A.ADMIT_DIR)):     # the flag, or the run's allowance key
        gates.append(f'{cd} is under the production root {r} (run on a copy of the cell: --deep-installed-root)')
    if r:
        c = _cfg()
        lines.append(f'install lock {c.catalog.INSTALL_LOCK.format(ops_root=c.paths.OPS_ROOT)} taken before the nights '
                     f'(waits while a deep table pass holds it)')
    co = DS.inplace(out)[0]['coadd']
    why_pop = population_problem(cd, cell, co)
    if why_pop:
        return lines, gates + [why_pop]
    try:
        todo, _inputs, prep, frec = admit_inputs(cell, args, co, out)
        ents = A.installed_reference(cell, cd)
    except _Ref as e:
        return lines, gates + [str(e)]
    _refs, med, med_src, _factor, _scr = admit_gates(cell, cd, prep, frec, ents, lambda g, why: gates.append(why),
                                                    write=False)
    lines.append(f'nights to admit: {[x[0] for x in todo] or "none (no input)"}; guard median {med} ({med_src})')
    sc = cell.split('_', 1)[1]
    has_v = any(e['stokes'] == 'V' and e['data'] is not None for e in ents)
    m_i, m_v = (next((e['path'] for e in ents if e['stokes'] == s), None) for s in ('I', 'V'))
    v_members, prov_v = v_alone(co, m_i, m_v), v_provisional(cd, sc)
    owed = v_owed(cd, sc, [x[0] for x in todo])
    for d, sd, _img in todo:
        v_img, v_what = v_status(co, sd, DS._freq(sc))
        if v_img and not has_v:
            v_img, v_what = None, 'no V master in the cell'
        try:
            wait = v_wait(v_img, m_v, cell, d, v_members, prov_v) if v_img else None
        except _Ref as e:
            v_img, v_what, wait = None, f'refused (B-03 same-state): {e}', None
        bare = VS.is_bare(wait)
        if d in owed and (wait and not bare or not v_img):
            gates.append(f'{d}: {wait or v_what}')
            continue
        if wait:
            v_img, v_what = v_img if bare else None, wait
        lines.append(f'  {d}: subtracted/{d}_{{{"V" if d in owed else "I,V" if v_img else "I"}}}_{{epoch,sub,clean}}_{sc}.fits [admitted_epoch]'
                     + ('' if v_img and not bare else f' (V: {v_what})') + f'; a row in coadd_final/{A.ADMISSIONS}')
    return lines, gates
