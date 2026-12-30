"""The frozen populations of the deep search's beam and V sanity gates - recorded by a whole-cell search, read by an append.

R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS (2), Gregg: "Frozen statistics from earlier nights judge a new night, everywhere"
- "Approved."; the deep tier's frozen state lives with the master's records and the published attempt
(R-GREGG-20261113-PER-HOUR-STATE-LOCATION-AND-REBUILD-TRIGGER: build_stats.json, admissions.csv, the published attempt's sigstack/
and frame_noise.csv).

WHERE. The beam gate (deep_search.run_deep_cell, "(1c) BEAM GATE") keys on the median fitted-beam area of the nights the gates
before it leave (data_decisions, night-image, epoch, the 10x sanity gate, input provenance), admitted nights excluded. That set
exists only at search time, so its record is written with the search's attempt - FILE in transients/Run_<label>/, next to
frame_noise.csv, carried by the copy an append starts from and by the publish - not in the master's build_stats.json (the
build's populations, whose content test fixes its keys; build_stats.KEYS).

WHAT. One row per (cell, gate) per whole-cell search: the population's nights and count, its median (the engine's upper-middle
element, repr - a FITS-free exact round trip), the threshold factor (P3_BEAM_GATE_RATIO) and the minimum count
(BEAM_GATE_MIN_NIGHTS) it ran with, and the outcome: 'applied'; 'below-minimum' (fewer nights than the minimum: the gate was
skipped and the skip counted - R-BEAM-GATE-FIVE-NIGHT-FLOOR-WAIVED-THIN-CELLS-SEARCHED, Gregg 2026-09-11 "Waive the floor. I want a
complete Masters set."); 'off' (P3_BEAM_GATE_OFF=1). A thin cell is therefore a recorded value, never an absence: a reader tells
"below the minimum, no gate" from "no record". basis 'search' = written by the search; 'backfill' = reconstructed for an attempt
published before this record existed (backfill_attempt), from its own refusal records and the cell's product headers, and
accepted only when the reconstruction reproduces the attempt's recorded beam-gate refusals exactly (10-minute attempts:
backfill_tenmin_attempt, every gate of the attempt).

READ. An append (deep_search incremental mode: per hour, --nights) judges every night with the base attempt's row (frozen_beam):
no row, two different rows, another factor or minimum, or a base searched with the gate off refuses the cell (a gate
refuses; it never falls back to recomputing). A population night data_decisions excludes since the record was made stays in
it, listed (the reader's 'excluded_since'): R-GREGG-20261214-FROZEN-STATISTICS-KEEP-NIGHTS-EXCLUDED-SINCE-AS-BUILT (Gregg 2026-12-14, "Keep all 72 cells' statistics as built. Those nights
are representative of conditions that we will see going forward."); the night itself is never searched or co-added. Whole-cell searches read
nothing (byte-identical gate; the row is an addition).

THE V SANITY GATE ('v_sanity'). A whole-cell search that runs a V search records the gate's population too: the nights with a
positive finite V frame rms (admitted nights excluded), its median (the engine's _vf[len // 2]) when the gate applied, the factor
(SANITY_I_X) and the minimum (SANITY_MIN_NIGHTS). Under the B-02 rules an append judges by the median its base recorded in
frame_noise.csv (removal_rules.base_vsanmed); when the base recorded none, this row tells why (frozen_v_sanity): 'below-minimum'
(the base skipped the gate - the append skips it, counted, fallbacks.SEARCH_GATE_SKIP_PERHOUR_FALLBACK) from no row or an 'applied' row
without a median, which refuse. Under the production rules an append recomputes the V median from its own frames, as before.
"""
import contextlib
import csv
import glob
import os
import re
import threading

FILE = 'gate_population.csv'
COLS = ['lst', 'scope', 'gate', 'n', 'median', 'factor', 'min_nights', 'outcome', 'nights', 'basis', 'attempt']
GATES = ('beam', 'v_sanity', 'search_tier_I', 'search_tier_V')     # the last two: the 10-minute cadence (end of the file)
OUTCOMES = ('applied', 'below-minimum', 'off')
BASES = ('search', 'backfill')
BACKFILL_STAGE = 'gate-backfill'
_KEY = ('n', 'median', 'factor', 'min_nights', 'outcome', 'nights')     # a row's content (the attempt tag aside)


def row(lst, scope, gate, nights, median, factor, min_nights, outcome, basis, attempt):
    """One FILE row (COLS)."""
    if gate not in GATES or outcome not in OUTCOMES or basis not in BASES:
        raise ValueError(f'gate_population row: gate {gate!r} / outcome {outcome!r} / basis {basis!r}')
    nights = sorted(nights)
    return [lst, scope, gate, len(nights), '' if median is None else repr(float(median)), repr(float(factor)), int(min_nights),
            outcome, ';'.join(nights), basis, attempt]


def append(run_dir, rows):
    """Append ``rows`` to ``run_dir``/FILE under an exclusive lock, the header written first (deep_search._append_locked's
    rule: rows are appended only under their own header - another header REFUSES). A new FILE is written aside and placed
    (core/placement.atomic), so it appears whole or not at all."""
    import fcntl
    from exopipe.phase3.core import placement
    p = os.path.join(run_dir, FILE)
    with open(p + '.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not os.path.exists(p):           # placed whole (core/placement.atomic: an exception removes the temporary file)
            with placement.atomic(p) as tmp, open(tmp, 'w', newline='') as fh:
                w = csv.writer(fh)
                w.writerow(COLS)
                w.writerows(rows)
            return
        with open(p, newline='') as fh:
            have = next(csv.reader(fh), None)
        if have is not None and have != COLS:
            raise RuntimeError(f'{p}: header {have} != {COLS} - REFUSING to append')
        with open(p, 'a', newline='') as fh:
            csv.writer(fh).writerows(rows)


def read(run_dir, lst, scope, gate):
    """The cell's row of ``gate`` in ``run_dir``/FILE as a dict (n, min_nights int; median float or None; factor float; nights
    list), or None when the file or the row is absent. RuntimeError (REFUSING) when the file's header is not COLS or the cell has
    rows of different content (an attempt holds one population per gate)."""
    p = os.path.join(run_dir, FILE)
    if not os.path.exists(p):
        return None
    with open(p, newline='') as fh:
        rd = csv.DictReader(fh)
        if rd.fieldnames != COLS:
            raise RuntimeError(f'{p}: header {rd.fieldnames} != {COLS} - REFUSING')
        rows = [r for r in rd if (r['lst'], r['scope'], r['gate']) == (lst, scope, gate)]
    if not rows:
        return None
    if len({tuple(r[k] for k in _KEY) for r in rows}) > 1:
        raise RuntimeError(f'{p}: {lst} {scope} {gate}: {len(rows)} rows of different content - one population per attempt; '
                           f'REFUSING')
    r = rows[0]
    return dict(n=int(r['n']), median=float(r['median']) if r['median'] else None, factor=float(r['factor']),
                min_nights=int(r['min_nights']), outcome=r['outcome'], nights=[x for x in r['nights'].split(';') if x],
                basis=r['basis'], attempt=r['attempt'], path=p)


def flux_medians(run_dir, lst, scope):
    """['<file>: <gate>'] of the attempt's recorded medians that are a flux: every gate's here but the beam's (an area), and the V
    sanity gate's in frame_noise.csv."""
    from exopipe.phase3.lib.search import removal_rules as RR
    return ([f'{FILE}: {g}' for g in GATES if g != 'beam' and (read(run_dir, lst, scope, g) or {}).get('median') is not None]
            + ([f'{RR.FRAME_NOISE}: v_sanity'] if RR.base_vsanmed(run_dir) is not None else []))


def whole_cell_remedy(lst, scope):
    """What a 10-minute append without a recorded population is told to do: the record is written by a whole-cell search, or
    reconstructed for an attempt published before it by the backfill (backfill_tenmin_attempt)."""
    return (f'backfill the published attempt (search --tier sublst --stages {BACKFILL_STAGE} --cells {lst}_{scope}) or search '
            f'the cell whole again (search --tier sublst --cells {lst}_{scope})')


def frozen_beam(run_dir, lst, scope, factor, min_nights, excluded, remedy=None):
    """The base attempt's beam-gate population an append is judged by (module docstring, READ), or RuntimeError naming why it
    cannot be: missing, another factor / minimum, a base searched with the gate off. Population nights ``excluded(date)`` now
    stay in it, listed in fz['excluded_since'] (R-GREGG-20261214-FROZEN-STATISTICS-KEEP-NIGHTS-EXCLUDED-SINCE-AS-BUILT).
    ``remedy``: what the refusal for a missing record tells the reader to do; None is the deep tier's (the backfill stage or a
    re-search), the 10-minute cadence passes whole_cell_remedy (its own backfill stage or a whole-cell search)."""
    fz = read(run_dir, lst, scope, 'beam')
    if fz is None:
        raise RuntimeError(f'{lst} {scope}: BEAM GATE of an append - the base attempt holds no frozen beam-gate population '
                           f'({os.path.join(run_dir, FILE)}): a new night is judged by the population the cell was searched '
                           f'with (R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS (2)), never a recomputed one - '
                           + (remedy or f'backfill the published attempt (search --tier deep --stages {BACKFILL_STAGE}) or '
                                        f're-search the cell') + '; REFUSING')
    if fz['outcome'] == 'off':
        raise RuntimeError(f'{lst} {scope}: BEAM GATE of an append - the base attempt was searched with the beam gate off '
                           f'(P3_BEAM_GATE_OFF=1); an append with it on would mix the rules in one attempt; REFUSING')
    if fz['factor'] != float(factor) or fz['min_nights'] != int(min_nights):
        raise RuntimeError(f'{lst} {scope}: BEAM GATE of an append - the base attempt ran it with factor {fz["factor"]:g} / '
                           f'minimum {fz["min_nights"]}, this run with {float(factor):g} / {int(min_nights)}; REFUSING')
    if fz['n'] != len(fz['nights']) or (fz['outcome'] == 'applied') != (fz['n'] >= fz['min_nights']) \
            or (fz['outcome'] == 'applied') != (fz['median'] is not None and fz['median'] > 0):
        raise RuntimeError(f'{fz["path"]}: {lst} {scope} beam row inconsistent (n {fz["n"]}, {len(fz["nights"])} nights, outcome '
                           f'{fz["outcome"]}, median {fz["median"]}); REFUSING')
    fz['excluded_since'] = sorted(d for d in fz['nights'] if excluded(d))
    return fz


def frozen_v_sanity(run_dir, lst, scope, factor, min_nights):
    """The V sanity row of the base attempt of an append whose base carries no V noise-rule median in frame_noise.csv (module
    docstring, THE V SANITY GATE): returned when it records 'below-minimum' (the base skipped the gate; the append skips it,
    counted); RuntimeError naming why otherwise - no row (thin cannot be told from missing), an 'applied' row (the base applied
    the gate, so its frame_noise.csv should carry the median), another factor or minimum, an inconsistent row."""
    fz = read(run_dir, lst, scope, 'v_sanity')
    if fz is None:
        raise RuntimeError(f'{lst} {scope}: V SANITY GATE of an append - the base attempt recorded no V noise-rule median '
                           f'(frame_noise.csv) and no V sanity population ({os.path.join(run_dir, FILE)}): a base below the '
                           f'minimum cannot be told from a missing value (R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS (2)); '
                           f're-search the cell; REFUSING')
    if fz['factor'] != float(factor) or fz['min_nights'] != int(min_nights):
        raise RuntimeError(f'{lst} {scope}: V SANITY GATE of an append - the base attempt ran it with factor {fz["factor"]:g} / '
                           f'minimum {fz["min_nights"]}, this run with {float(factor):g} / {int(min_nights)}; REFUSING')
    if fz['outcome'] != 'below-minimum' or fz['n'] != len(fz['nights']) or fz['n'] >= fz['min_nights'] \
            or fz['median'] is not None:
        raise RuntimeError(f'{fz["path"]}: {lst} {scope}: V SANITY GATE of an append - the base recorded the gate '
                           f'{fz["outcome"]} (n {fz["n"]}, {len(fz["nights"])} nights, minimum {fz["min_nights"]}, median '
                           f'{fz["median"]}) but its frame_noise.csv carries no V median - inconsistent records; REFUSING')
    return fz


def judge(fz, areas, dates):
    """The nights of ``dates`` the frozen population refuses: area > factor x median ('applied'); none otherwise. ``areas`` =
    {date: BMAJ x BMIN} as the engine reads them. The engine's own comparison, the median taken from the record."""
    if fz['outcome'] != 'applied':
        return []
    return [d for d in dates if areas.get(d, 0) > fz['factor'] * fz['median']]


# ---------------------------------------------------------------------------------------------------------------------
# backfill: the row of an attempt published before FILE existed
# ---------------------------------------------------------------------------------------------------------------------
_PRE = ('datadecisions', 'phase2', 'nightimage', 'epochgate', 'sanity', 'stale_input')   # remove a night before the beam gate
_KEPT = ('sanity_I', 'searchtier', 'wbmember', 'sanity_V', 'daytime')           # recorded, the night stays in the gate's set
_AFTER = ('extraction_I', 'extraction_V')      # refused after the gate, the night in its set; per run (a crash), tag column 5
_TAG = re.compile(r'^\d{8}T\d{6}$')


def _refusal_rows(rd, cell, gate):
    """The cell's rows of one gate's refusal file; a row cut short of its fourth field is returned too, whatever it names."""
    p = os.path.join(rd, 'refusals', f'{cell}_{gate}_excluded.csv')
    if not os.path.exists(p):
        return []
    with open(p, newline='') as fh:
        return [r for r in csv.reader(fh) if r and (len(r) < 4 or r[0] + '_' + r[1] == cell)]


def _by_tag(rows, admitted, col=-1):
    """{attempt tag: set of nights} of refusal rows (the tag in column ``col``: the last, or the extraction files' 'attempt'
    column 5 before their UTC time), admitted nights left out."""
    out = {}
    for r in rows:
        if len(r) <= (col if col >= 0 else -col - 1):
            continue
        out.setdefault(r[col], set())
        if r[2] not in admitted:
            out[r[col]].add(r[2])
    return out


def _utc(tag):
    import calendar
    import time
    return calendar.timegm(time.strptime(tag, '%Y%m%dT%H%M%S'))


# the kinds of a _backfill_one refusal that say a reading could not be tested; the others are the attempt's records against it
_UNTESTED = ('record', 'unplaced', 'changed-since', 'no-beam')


def _admitted_since(row, product, first):
    """True when a night was admitted into the master after the run tagged ``first``: the time of its admissions.csv ``row``
    (None: unknown) and the last change of its I ``product`` (_changed) are both later."""
    t = re.sub(r'[-:]|Z$', '', str((row or {}).get('utc') or ''))
    return bool(_TAG.match(t)) and _utc(t) > _utc(first) and _changed(os.stat(product)) > _utc(first)


def backfill_attempt(att, cell, stokes, cell_dir, factor, min_nights, beam_area, admitted, excluded):
    """(row, report) of _backfill_one under the reading of the admitted nights the attempt was searched with. The engine leaves
    the cell's admitted nights out of the beam population under masters_admit.ADMITTED_NIGHTS 'admitted' and keeps them under
    production's 'absent'; the attempt does not record which. With admitted nights now, both readings are reconstructed: both
    accepted with the same row - it; one accepted and the other contradicted by the attempt's records - the accepted one; both
    accepted with different rows, or the one that keeps them could not be tested (its refusal's kind is one of _UNTESTED: a
    missing or changed input, not a contradiction) while the other is accepted - REFUSED (the attempt's population cannot be
    told from its records; re-search the cell), the untestable reading's nights named. ``admitted`` = admitted.nights' {night:
    its admissions.csv row}, or the nights alone.
    A night the attempt never searched is in its population under neither reading: an admitted night with an I product, no
    record in the attempt, and admitted after the attempt's first run (_admitted_since) is left out of both and listed in
    report['admitted_never_searched']; without its admissions.csv row that cannot be shown, and it stays untestable. Records
    of the attempt that are missing, unreadable or cut short set no night aside: they refuse, or raise."""
    adm = set(admitted)
    one = lambda out: _backfill_one(att, cell, stokes, cell_dir, factor, min_nights, beam_area, out, excluded)
    r, rep = one(adm)
    if not adm:
        return r, rep
    r0, rep0 = one(set())
    never = sorted(d for d in rep0.get('unplaced', ()) if d in adm and _admitted_since(
        admitted[d] if isinstance(admitted, dict) else None,
        os.path.join(cell_dir, 'subtracted', f'{d}_I_sub_{cell.split("_", 1)[1]}.fits'), rep0['first_run']))
    if never:
        r0, rep0 = one(set(never))
        rep['admitted_never_searched'] = rep0['admitted_never_searched'] = never
    told = sorted(adm - set(never))
    if r is None and r0 is None:
        rep['admitted_reading'] = 'neither'
        return None, rep
    if r is not None and r0 is not None and r[3:9] == r0[3:9]:
        rep['admitted_reading'] = 'either (the same row)'
        return r, rep
    if r0 is None and rep0['kind'] in _UNTESTED:             # (what the other reading needs is a part of what this one needs)
        rep['admitted_reading'], rep['kind'] = 'untestable', 'ambiguous-population'
        rep['refused'] = (f'admitted night(s) {told}: the reading that keeps them in the beam population cannot be tested '
                          f'({rep0["refused"]}), so the population the attempt was searched with cannot be told - re-search '
                          f'the one cell')
        return None, rep
    if r0 is None:
        rep['admitted_reading'] = 'left out'
        return r, rep
    if r is None:
        rep0['admitted_reading'] = f'kept ({len(told)} admitted nights in the population: an engine without admissions)'
        return r0, rep0
    rep['admitted_reading'] = 'ambiguous'
    rep['kind'] = 'ambiguous-population'
    rep['refused'] = (f'both readings of the {len(told)} admitted night(s) reproduce the attempt\'s records with different '
                      f'populations (left out: n {r[3]}, median {r[4] or "-"}; kept: n {r0[3]}, median {r0[4] or "-"}): the '
                      f'population it was searched with cannot be told - re-search the one cell')
    return None, rep


def _backfill_one(att, cell, stokes, cell_dir, factor, min_nights, beam_area, admitted, excluded):
    """(row, report) for the published attempt ``att`` of (cell, Stokes): its beam-gate population reconstructed from its own
    records and the cell's products, or (None, report) with report['refused'] naming why. ``beam_area(date)`` = the engine's
    reader (wideband_admission.beam_area); ``admitted`` = the cell's admitted nights; ``excluded(date)`` = data_decisions now.
    The population = the nights the attempt searched in its Stokes (v_deep_images.csv) or refused at or after the beam gate
    while they stayed in its set (beam, the 3x I / V sanity, search tier, wideband member, daytime, source extraction - the
    last per run, not compared between runs), ``admitted`` nights and the nights a gate before the beam gate removed left
    out (a search-tier row does not place a night the later input-provenance gate removed). Accepted
    only when (a) every night with an I product in the cell now is placed - in the population, refused before the gate by the
    attempt (data_decisions, night-image, epoch, 10x sanity, input provenance), admitted, or excluded now; (b) every gate file's
    nights agree between the attempt's runs (a base and its appends re-apply the gates to the whole cell); (c) no population
    night's I product - nor, for Stokes V, a survivor's V product - changed after the attempt's first run (its mtime or its
    ctime: _changed, the 10-minute backfill's pinning; option B design (a) 3); (d) the attempt's archived residual frames of
    its Stokes (<att>/Run_<label>/<iresid|vresid>/<cell>/, deep_resid_nights) are exactly the beam gate's survivors - the
    population nights the gate did not refuse, with the admitted nights the attempt searched - those of Stokes V with a V
    product (the engine archives a frame for every night of its search loop; option B design (a) 2, the pinning the 10-minute
    review added on 2026-12-14); (e) the median of the population's areas reproduces the attempt's beam refusals exactly - the
    same nights, each ratio to two decimals and the factor. A refusal names its kind in report['kind']: 'record', 'unplaced',
    'changed-since', 'membership', 'no-beam', 'ambiguous-population' (the same nights refused, the ratios not reproduced: the
    search's median cannot be pinned - backfill_attempt's two readings likewise), 'population-mismatch' (other nights refused)
    or 'below-minimum-with-refusals'; the accepted report carries the population's areas (report['areas'], deg^2)."""
    lst, scope = cell.split('_', 1)
    runs = sorted(glob.glob(os.path.join(att, 'transients', 'Run_*')))
    rep = dict(attempt=att, cell=cell, stokes=stokes)
    if len(runs) != 1:
        rep['refused'], rep['kind'] = f'{len(runs)} transients/Run_* directories', 'record'
        return None, rep
    rd = runs[0]
    adm = set(admitted)
    tags, sets = set(), {}
    for g in _PRE + ('beam',) + _KEPT + _AFTER:
        rows = _refusal_rows(rd, cell, g)
        cut = [r for r in rows if len(r) < 4]
        if cut:                                              # it may be the one record of its night
            rep['refused'], rep['kind'] = f'{g} refusal row(s) cut short: {cut[:3]}', 'record'
            return None, rep
        bt = _by_tag(rows, adm, 5 if g in _AFTER else -1)
        tags |= set(bt)
        if g not in _AFTER and len({frozenset(v) for v in bt.values()}) > 1:
            rep['refused'], rep['kind'] = f'{g} refusals differ between the attempt\'s runs {sorted(bt)}', 'record'
            return None, rep
        sets[g] = set().union(*bt.values()) if bt else set()
        if g == 'beam':
            beam_rows = [r for r in rows if r[2] not in adm]
    bad_tags = sorted(t for t in tags if not _TAG.match(t))
    if bad_tags:
        rep['refused'], rep['kind'] = f'refusal rows without an attempt tag: {bad_tags[:3]}', 'record'
        return None, rep
    m = re.search(r'_(\d{8}T\d{6})$', os.path.basename(att.rstrip('/')))
    first = min(list(tags) + ([m.group(1)] if m else []), default=None)
    if first is None:
        rep['refused'], rep['kind'] = 'no attempt tag (directory name or refusal rows)', 'record'
        return None, rep
    img = os.path.join(rd, 'v_deep_images.csv')
    searched = set()
    if os.path.exists(img):
        with open(img, newline='') as fh:
            searched = {r['date'] for r in csv.DictReader(fh) if r.get('stokes') == stokes and r['lst'] + '_' + r['scope'] == cell}
    pre = set().union(*(sets[g] for g in _PRE))
    # a night a gate before the beam gate removed is not in its population, even with a search-tier row: the engine's search
    # tier (deep_search.py:2186) runs before its input-provenance gate (stale_input, :2295) and records a night that gate then
    # removes (as the 10-minute backfill: B = D - stale_input)
    pop = (searched | sets['beam'] | set().union(*(sets[g] for g in _KEPT + _AFTER))) - adm - pre
    have = set()
    for c in glob.glob(os.path.join(cell_dir, 'subtracted', f'*_I_sub_{scope}.fits')):
        mm = re.match(r'(\d{4}-\d\d-\d\d)_I_sub_', os.path.basename(c))
        if mm:
            have.add(mm.group(1))
    unplaced = sorted(d for d in have - adm - pop - pre if not excluded(d))
    gone = sorted(pop - have)
    rep.update(n=len(pop), searched=len(searched), refused_before=len(pre), admitted=len(adm & have),
               excluded_now_in_population=sorted(d for d in pop if excluded(d)), first_run=first)
    if unplaced or gone:
        rep['refused'] = ((f'night(s) {unplaced[:4]} with an I product the attempt\'s records do not place' if unplaced else '')
                          + ('; ' if unplaced and gone else '')
                          + (f'population night(s) {gone[:4]} without an I product now' if gone else ''))
        rep['kind'], rep['unplaced'] = 'unplaced', unplaced
        return None, rep
    surv = (pop - sets['beam']) | (adm & searched)          # the beam gate's survivors: the nights of the engine's search loop
    vsub = lambda d: os.path.join(cell_dir, 'subtracted', f'{d}_V_sub_{scope}.fits')
    pinned = [os.path.join(cell_dir, 'subtracted', f'{d}_I_sub_{scope}.fits') for d in sorted(pop)]
    if stokes == 'V':                                        # the V products the V residuals were built from
        pinned += [vsub(d) for d in sorted(surv) if os.path.exists(vsub(d))]
    newer = sorted(os.path.basename(p) for p in pinned if _changed(os.stat(p)) > _utc(first))
    if newer:
        rep['refused'] = (f'product(s) {newer[:4]} changed after the attempt\'s first run {first} (mtime or ctime: an input '
                          f'rebuilt, replaced or re-linked since the search)')
        rep['kind'] = 'changed-since'
        return None, rep
    want = {d for d in surv if stokes == 'I' or os.path.exists(vsub(d))}
    rdir, resid = deep_resid_nights(att, rd, cell, stokes)
    rep['resid'] = dict(dir=rdir, n=len(resid), survivors=len(surv))
    if set(resid) != want:
        rep['refused'] = (f'the archived {TENMIN_RESID[stokes]} residuals ({len(resid)}, {rdir}) are not the beam gate\'s '
                          f'survivors' + (' with a V product' if stokes == 'V' else '') + f' ({len(want)}): only archived '
                          f'{sorted(set(resid) - want)[:4]}, not archived {sorted(want - set(resid))[:4]} (a residual the '
                          f'engine did not build, or another population)')
        rep['kind'] = 'membership'
        return None, rep
    areas = {d: beam_area(d) for d in sorted(pop)}
    nob = sorted(d for d, a in areas.items() if a is None)
    if nob:
        rep['refused'], rep['kind'] = f'no readable beam for {nob[:4]}', 'no-beam'
        return None, rep
    n = len(pop)
    rep['areas'] = areas
    if n >= min_nights:
        fin = sorted(areas.values())
        med = fin[n // 2]
        want = {d for d in pop if areas[d] > factor * med}
        got = {r[2]: r for r in beam_rows}
        diff = sorted(want ^ set(got))
        badr = sorted(d for d, r in got.items() if d in want and (r[3] != f'{areas[d] / med:.2f}' or float(r[4]) != float(factor)))
        rep.update(median=med, refused_now=sorted(want))
        if diff or badr:
            rep['refused'] = (f'the reconstructed population does not reproduce the attempt\'s beam refusals (differ: {diff[:4]}; '
                              f'ratio or factor: {badr[:4]})')
            if not diff:                                     # the same nights refused, the recorded ratios not reproduced
                rep['kind'] = 'ambiguous-population'
                rep['refused'] += (': the median the search judged by cannot be pinned (an ambiguous population) - re-search '
                                   'the one cell')
            else:
                rep['kind'] = 'population-mismatch'
            return None, rep
        return row(lst, scope, 'beam', pop, med, factor, min_nights, 'applied', 'backfill', first), rep
    if beam_rows:
        rep['refused'] = f'{n} population nights (below the minimum {min_nights}) but {len(beam_rows)} beam refusal(s) recorded'
        rep['kind'] = 'below-minimum-with-refusals'
        return None, rep
    return row(lst, scope, 'beam', pop, None, factor, min_nights, 'below-minimum', 'backfill', first), rep


_DEEP_RESID_FILE = re.compile(r'^(\d{4}-\d\d-\d\d)_([IV])_redo_resid_(?!pbcorr_)(.+)\.fits$')


def deep_resid_nights(att, run_dir, cell, stokes):
    """(directory, {night: path}) of a deep attempt's archived residual frames of ``stokes``: <att>/<Run_label>/<iresid|vresid>/
    <cell>/<night>_<S>_redo_resid_<band>.fits (the pbcorr siblings aside; deep_search archives them there, P3_IRESID_ROOT /
    P3_VRESID_ROOT of deep_step.engine_env); an absent directory is an empty set. Names only (one directory listing)."""
    scope = cell.split('_', 1)[1]
    d = os.path.join(att, os.path.basename(run_dir), TENMIN_RESID[stokes], cell)
    out = {}
    if os.path.isdir(d):
        for e in os.scandir(d):
            m = _DEEP_RESID_FILE.match(e.name)
            if m and m.group(2) == stokes and m.group(3) == scope:
                out[m.group(1)] = e.path
    return d, out


# ---------------------------------------------------------------------------------------------------------------------
# the 10-minute cadence: the unit is the FRAME (a night's window, key <night>T<window>), one attempt per cell and Stokes
# ---------------------------------------------------------------------------------------------------------------------
# R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS (2), Gregg: "Approved." (frozen statistics judge a new night, everywhere) and
# (1), Gregg: "Agreed." (earlier verdicts stay). At 10 minutes three gates of deep_search.run_deep_cell take their population
# from the cell's frames at search time, so a whole-cell search records each in its attempt's FILE and a per-hour append
# (included_dates = one night's windows) reads it frozen:
#   search_tier_I / search_tier_V   the frames with a positive stage-1 residual rms of that Stokes; numpy median; factor
#                                   SEARCH_TIER_RATIO; minimum SEARCH_TIER_MIN (R-TENMIN-SEARCH-TIER-PER-FRAME). Every job
#                                   computes both Stokes, so every attempt holds both rows.
#   beam                            as at deep, per frame (frozen_beam).
#   v_sanity                        the frames with a positive finite V residual rms; the engine's _vf[len // 2]; factor
#                                   SANITY_I_X; minimum SANITY_MIN_NIGHTS. A 10-minute attempt has no frame_noise.csv, so the
#                                   median is read from the row itself (a job that searches V).
# An append reads the stage-1 rms of ITS OWN windows only and judges them with the row (frozen_frames, judge). The earlier
# frames keep the verdicts the attempt recorded: its search-tier refusal rows of the attempt's newest search are written again
# under the append's tag (carried_refusals), because the readers of the refusal record keep the rows of an attempt's newest
# tag (exopipe_ops/p3s3_merge.py _cur_refusals; a file whose newest rows held one night only would drop every earlier
# refusal). No row, another factor or minimum, an inconsistent row, or a population holding a night data_decisions excludes
# now REFUSES the cell: the record is written by a whole-cell search, or for an attempt published before it by the backfill
# (backfill_tenmin_attempt, below), so the answer is the backfill or a whole-cell search.
TIER_GATES = {'I': 'search_tier_I', 'V': 'search_tier_V'}


def frozen_frames(run_dir, lst, scope, gate, factor, min_frames, excluded, what):
    """10-minute cadence: the base attempt's population of ``gate`` (a TIER_GATES value or 'v_sanity') an append is judged
    by, or RuntimeError naming why it cannot be. ``what`` names the gate in the message; ``excluded(key)`` = data_decisions
    now for the frame's night: such frames stay in the population, listed in fz['excluded_since'] (R-GREGG-20261214-FROZEN-STATISTICS-KEEP-NIGHTS-EXCLUDED-SINCE-AS-BUILT)."""
    fz = read(run_dir, lst, scope, gate)
    if fz is None:
        raise RuntimeError(f'{lst} {scope}: {what} of an append - the base attempt holds no frozen population of it '
                           f'({os.path.join(run_dir, FILE)}, gate {gate}): a new night is judged by the population the cell '
                           f'was searched with (R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS (2)), never a recomputed one - '
                           f'{whole_cell_remedy(lst, scope)}; REFUSING')
    if fz['outcome'] not in ('applied', 'below-minimum'):
        raise RuntimeError(f'{fz["path"]}: {lst} {scope} {gate}: outcome {fz["outcome"]!r} (this gate is applied or below its '
                           f'minimum, never off); REFUSING')
    if fz['factor'] != float(factor) or fz['min_nights'] != int(min_frames):
        raise RuntimeError(f'{lst} {scope}: {what} of an append - the base attempt ran it with factor {fz["factor"]:g} / '
                           f'minimum {fz["min_nights"]}, this run with {float(factor):g} / {int(min_frames)}: an append with '
                           f'another rule would mix the rules in one attempt; REFUSING')
    applied = fz['outcome'] == 'applied'
    if fz['n'] != len(fz['nights']) or applied != (fz['n'] >= fz['min_nights']) \
            or applied != (fz['median'] is not None and fz['median'] > 0):
        raise RuntimeError(f'{fz["path"]}: {lst} {scope} {gate} row inconsistent (n {fz["n"]}, {len(fz["nights"])} frames, '
                           f'outcome {fz["outcome"]}, median {fz["median"]}); REFUSING')
    fz['excluded_since'] = sorted(d for d in fz['nights'] if excluded(d))
    return fz


def refusal_tag(gate, r):
    """A refusal row's attempt tag: the last field, except the source-extraction rows (lst, scope, date, Stokes, reason,
    attempt, UTC time), whose tag is the sixth - the rule of exopipe_ops/p3s3_merge.py (_rtag)."""
    return r[5] if gate.startswith('extraction') and len(r) >= 7 else r[-1]


def retagged(gate, r, tag):
    """The refusal row ``r`` with ``tag`` as its attempt tag and every other field unchanged (the tag's position: refusal_tag)."""
    return r[:5] + [tag] + r[6:] if gate.startswith('extraction') and len(r) >= 7 else r[:-1] + [tag]


def newest_search_tag(refdir, cell):
    """The newest attempt tag over every refusal file of ``cell`` in ``refdir`` (the rows a drop patch appended, tagged
    '<UTC>stdrop', aside), or None: the tag whose rows are the attempt's current refusals (p3s3_merge.py _cur_refusals)."""
    tags = []
    for p in glob.glob(os.path.join(refdir, f'{cell}_*_excluded.csv')):
        g = os.path.basename(p)[len(cell) + 1:-len('_excluded.csv')]
        with open(p, newline='') as fh:
            tags += [refusal_tag(g, r) for r in csv.reader(fh) if r and r[0] + '_' + r[1] == cell]
    tags = [t for t in tags if not t.endswith('stdrop')]
    return max(tags) if tags else None


# the refusal records whose rows an append writes again (deep_search.run_deep_cell; a test holds the two together): rows of any
# other kind ('phase2', 'sanity', 'beam', ...) stay in the file under their own tag and are never carried
CARRIED_GATES = ('searchtier', 'stale_input', 'sanity_V', 'daytime', 'extraction_I', 'extraction_V', 'wbmember')


def carried_refusals(refdir, cell, gate, keep, tag, base_tag=None):
    """The rows of ``refdir``/<cell>_<gate>_excluded.csv under the attempt's newest search tag whose frame ``keep(key)``
    accepts, each with ``tag`` as its attempt tag and every other field unchanged: the earlier frames' verdicts an append
    writes again under its own tag (the block comment above). ``base_tag``: that newest tag, read by the append before it
    wrote any row (newest_search_tag) - read here instead when None, which is right only before the append's first row.
    A source-extraction row keeps its UTC time (its tag is the sixth field, refusal_tag). RuntimeError when the newest tag
    is not older than ``tag`` (the rows of a later search, or this append's own, are not this append's to carry)."""
    p = os.path.join(refdir, f'{cell}_{gate}_excluded.csv')
    newest = newest_search_tag(refdir, cell) if base_tag is None else base_tag
    if newest is None or not os.path.exists(p):
        return []
    if not newest < tag:
        raise RuntimeError(f'{p}: the attempt\'s newest search tag {newest} is not older than this append\'s {tag} - REFUSING '
                           f'to carry its rows')
    with open(p, newline='') as fh:
        rows = [r for r in csv.reader(fh) if r and r[0] + '_' + r[1] == cell]
    return [retagged(gate, r, tag) for r in rows if refusal_tag(gate, r) == newest and keep(r[2])]


# ---------------------------------------------------------------------------------------------------------------------
# the 10-minute backfill: the rows of an attempt published before FILE existed
# ---------------------------------------------------------------------------------------------------------------------
# Every published 10-minute attempt was searched before the record existed, so an append refuses (frozen_frames). Its rows
# are reconstructed from the attempt's own records and the inputs its gates read, and accepted ONLY when the reconstruction
# reproduces the attempt's recorded refusals exactly (backfill_attempt's rule at deep); anything else REFUSES with the reason
# (search the cell whole again). What the engine read (production exopipe phase3_deep.run_deep_cell, cadence '10min', the
# code of the attempts from 2026-11-11 on, whose gate code v2's deep_search.run_deep_cell keeps):
#   frames D        the cell's Stokes I windows, <tree>/subtracted/<key>_I_sub_<band>.fits (links to the sub-LST window
#                   residuals), less the data_decisions drops (the job log's 'dropped' line: no refusal file) and the 10x
#                   sanity refusals ('sanity').
#   search tier S   core.residuals.inner_rms of <tree>/subtracted/<key>_<S>_sub_<band>.fits as read (the streaming chain's
#                   flows act on the stage-2 residual only, and the 10-minute chain runs with the refinement off); the
#                   population = D's frames with a positive finite value; numpy median; refused when the value > factor x
#                   median; rows 'searchtier' (value and threshold to 0.1, rule 'ratio<factor:g>xmedian').
#   beam            D less the input-provenance refusals ('stale_input'); BMAJ x BMIN of the I window's header; the upper-
#                   middle element; refused when the area > factor x median; rows 'beam' (ratio to 0.01, factor).
#   v_sanity        (a V job only: an I job builds no V residual) the beam gate's survivors with a V window: (the window,
#                   zapped, + the V master) - the V master, invalid pixels NaN then 0; search_v.get_uniform_rms with the
#                   horizon mask of the I master's header at the 10-minute elevation floor; the upper-middle element; refused
#                   when the value > factor x median; rows 'sanity_V' (value and median in mJy to 0.1).
# The refusal rows carry values to their printed precision only, so they pin the refused frame SET and little else (a gate
# that refused nothing pins nothing). The populations are pinned by the attempt's own archived residuals: the engine writes
# a search frame for every frame its loop builds (<attempt>/Run_<label>/iresid/<cell>/<key>_I_redo_resid_<band>.fits in an
# I job, vresid/ ... _V_ ... in a V job; the search-tier, sanity and extraction refusals skip only the search, never the
# frame), and the loop's frames are the beam gate's survivors (an I job: those whose I residual was built; a V job: those
# with a V window, whose V residual was built). So the archived set must equal the reconstruction's beam survivors (less
# the frames without a V window, a V job) exactly; with the beam and input-provenance refusals it fixes every gate's
# population (the search tier's frames are those survivors plus both refusal sets). A V job's V frame rms is measured again
# on each archived V residual (the engine's own pixels, float32) and must equal the reconstruction's within FLOAT32_RTOL.
# The values are recomputed from inputs proven unchanged since the attempt's first tag: every window link (lstat) and its
# target, both Masters, and the subtracted/ directory, by mtime AND ctime (a copy that keeps the mtime - rsync -a, cp -p,
# shutil.copy2 - has a new ctime); the archived frames' MSTRDIG equals the current Master's CONSTDIG. The job log must name
# the engine settings the reconstruction assumes (TENMIN_SETTINGS): the refinement off, the striation model off, the
# elevation floor.
TENMIN_GATE_FILES = ('searchtier', 'beam', 'sanity', 'sanity_I', 'sanity_V', 'stale_input', 'extraction_I', 'extraction_V')
TENMIN_RULE_CLAUSE = 'source extraction failed, image REFUSED and not searched'   # the completion line of the 10-minute
#                    extraction refusal (production exopipe fab3131a, 2026-11-08): its code holds the 2.0 x median rule (702dd68)
TENMIN_UNREADABLE = 'stage-1 rms unreadable'                       # the engine's log lines of a frame it left out of a
TENMIN_V_SANITY_FAILED = 'V sanity gate could not run'                # population, and of a V sanity gate that did not run
TENMIN_SETTINGS = ('P3_REFINE_OFF=1', 'striation model OFF', 'elevation floor {:.1f} deg')   # the job log's settings lines
TENMIN_RESID = {'I': 'iresid', 'V': 'vresid'}                       # the archived residuals of a job (Run_<label>/<dir>/<cell>/)
FLOAT32_RTOL = 1.0e-5          # a V frame rms on the archived (float32) residual vs the engine's float64 one
BACKFILL_MAX_READERS = 6       # windows read at once (at most 6 Lustre-heavy workers)
TENMIN_EXCLUSION_BEFORE_1113 = ('7b16553', '6aafd1c')   # engine code before production 36351ca6 (2026-11-13), which
#                    made the 10-minute search read the snapshot tiers' exclusion scope per night; recorded per attempt
_TENMIN_LOG_TAG = re.compile(r'STREAMING chain \(.*_(\d{8}T\d{6})/flow\)')
_TENMIN_DROPPED = re.compile(r'dropped \d+ data_decisions-excluded epoch\(s\): \[(.*)\]')
_TENMIN_TIER_SKIP = re.compile(r'SEARCH-TIER GATE \(([IV])\) SKIPPED - only (\d+) frames')
_TENMIN_BEAM_SKIP = re.compile(r'BEAM GATE SKIPPED - only (\d+) nights')
_TENMIN_SUMMARY = re.compile(r'^\s*(\d\dh) (\S+): (\d+) epochs -> (\d+) candidates', re.M)
_TENMIN_WINDOW = re.compile(r'^(\d{4}-\d\d-\d\dT\d\d)_([IV])_sub_(.+)\.fits$')
_TENMIN_RESID_FILE = re.compile(r'^(\d{4}-\d\d-\d\dT\d\d)_([IV])_redo_resid_(?!pbcorr_)(.+)\.fits$')


def _changed(st):
    """The later of a stat result's mtime and ctime: the time its content or its inode last changed."""
    return max(st.st_mtime, st.st_ctime)


def tenmin_tree_entries(tree, band):
    """{(key, Stokes): (entry changed, target path or None, target changed or None)} of ``tree``/subtracted and the directory's
    changed time (each the later of mtime and ctime; stat calls only: the entry's own lstat, its target's stat), or (None,
    None) when the directory is absent."""
    sd = os.path.join(tree, 'subtracted')
    if not os.path.isdir(sd):
        return None, None
    out = {}
    for e in os.scandir(sd):
        m = _TENMIN_WINDOW.match(e.name)
        if not m or m.group(3) != band:
            continue
        lc = _changed(os.lstat(e.path))
        try:
            tc = _changed(os.stat(e.path))
        except OSError:
            tc = None
        out[(m.group(1), m.group(2))] = (lc, os.path.realpath(e.path) if tc is not None else None, tc)
    return out, _changed(os.stat(sd))


def tenmin_resid_entries(att, run_dir, cell, stokes, band):
    """(directory, {key: (path, mtime)}) of the archived residuals of a job: <att>/<Run_label>/<iresid|vresid>/<cell>/
    <key>_<S>_redo_resid_<band>.fits (the pbcorr siblings aside); an absent directory is an empty set."""
    d = os.path.join(att, os.path.basename(run_dir), TENMIN_RESID[stokes], cell)
    out = {}
    if os.path.isdir(d):
        for e in os.scandir(d):
            m = _TENMIN_RESID_FILE.match(e.name)
            if m and m.group(2) == stokes and m.group(3) == band:
                out[m.group(1)] = (e.path, e.stat(follow_symlinks=False).st_mtime)
    return d, out


@contextlib.contextmanager
def _fits_open(path):
    """fits.open (memmap=False) of ``path`` opened unbuffered. Python's buffered reader reads st_blksize at a time - 4 MiB
    on Lustre - so astropy read about 8 MiB beyond each file's data (measured 2026-12-14 on a 9.1 MB window: 1.92 x its
    size for the pixels, 0.92 x for the header alone; unbuffered 1.00 x, pixels and header identical)."""
    from astropy.io import fits
    with open(path, 'rb', buffering=0) as fh, fits.open(fh, memmap=False) as h:
        yield h


def _header(path):
    """The primary header of a FITS file: its header blocks only, read unbuffered (see _fits_open; no data read)."""
    from astropy.io import fits
    with open(path, 'rb', buffering=0) as fh:
        return fits.Header.fromfile(fh)


def _retrying(fn, what, waits):
    """fn(), retried after each wait in ``waits`` (seconds) while it raises OSError (a transient node or filesystem error,
    never a refusal); the last OSError is raised again, naming ``what`` and the attempts."""
    import time
    for i, w in enumerate((0,) + tuple(waits)):
        if w:
            time.sleep(w)
        try:
            return fn()
        except OSError as e:
            last = e
    raise OSError(f'{what}: {len(waits) + 1} attempts failed, the last with {type(last).__name__}: {last}') from last


def _rule_name(factor):
    return f'ratio{float(factor):g}xmedian'


def backfill_tenmin_attempt(att, cell, stokes, tree, masters, measure, excluded, tier, beam, v_sanity, archived,
                            min_elevation=25.0, retry_wait=(5, 20, 60)):
    """(rows, report) for the published 10-minute attempt ``att`` of (cell, Stokes): the FILE rows a whole-cell search writes
    (search_tier_I, search_tier_V, beam, and v_sanity for a V job), basis 'backfill', reconstructed per the block comment
    above - or (None, report) with report['refused'] naming why. ``tree`` = the cell's frame tree (<tree root>/<cell>);
    ``masters`` = (I master, V master) paths; ``measure(keys, vkeys)`` = {key: {'I': stage-1 rms or None, 'V': ..., 'area':
    BMAJ x BMIN or None, 'vu': V frame rms (vkeys only)}} (tenmin_measure on real frames); ``archived(paths, vu)`` = {key:
    {'vu': V frame rms of the archived residual (vu only) or None, 'MSTRDIG': ..., 'GITTAG': ...}} for {key: path}
    (tenmin_archived); ``excluded(key)`` = data_decisions now (reported, never applied: frozen_frames keeps such a frame in the
    population and lists it); ``tier`` / ``beam`` / ``v_sanity`` = (factor, minimum) of each gate; ``min_elevation`` =
    the 10-minute elevation floor (deg). A reader's OSError is retried after each of ``retry_wait`` (seconds), then raised
    (an error of the unit, never a refusal); any other reader exception refuses. Accepted only when
    (a) the attempt is one whole-cell search (one Run directory, one attempt tag, no incremental line, the archived residuals
    of one code version), searched under the search-tier rule of ``tier`` (its rows' rule column, or with none the job log's
    10-minute extraction-refusal clause) with the engine settings of TENMIN_SETTINGS (job log lines);
    (b) the frames its records place (searched images, beam / input-provenance / extraction refusals) are exactly the tree's
    Stokes I windows now, less the logged data_decisions drops, the 10x sanity refusals and the windows of nights added
    after the attempt (entry and target both changed since its first tag, the night in no record of the attempt);
    (c) no window of the populations (its link or target), no Master and not the subtracted/ directory (unless a night was
    added) changed after the attempt's first tag (mtime and ctime), no frame lacks a V window in a tree changed since, and
    the archived frames' MSTRDIG equals the current Master's CONSTDIG;
    (d) the archived residuals are exactly the beam gate's survivors (less the frames without a V window, a V job), none
    older than the first tag, and an I job's count is the job log's epoch count; a V job's V frame rms of each archived
    residual equals the reconstruction's within FLOAT32_RTOL;
    (e) each gate reproduces the attempt's refusals exactly: the same frames, each recorded value and threshold equal at its
    printed precision, a gate below its minimum with no refusal and the job log's skip line naming the same count.
    report['pinned'] names what fixes each gate's population ('refusals', 'membership:<iresid|vresid>', 'values:vresid');
    a gate with nothing refuses."""
    import numpy as np
    lst, band = cell.split('_', 1)
    rep = dict(attempt=att, cell=cell, stokes=stokes)

    def no(why):
        rep['refused'] = why
        return None, rep
    runs = sorted(glob.glob(os.path.join(att, 'transients', 'Run_*')))
    if len(runs) != 1:
        return no(f'{len(runs)} transients/Run_* directories')
    rd = runs[0]
    if os.path.exists(os.path.join(rd, FILE)):
        return no(f'{os.path.join(rd, FILE)} exists: the attempt recorded its populations (nothing to backfill)')
    rows = {}
    for p in sorted(glob.glob(os.path.join(rd, 'refusals', f'{cell}_*_excluded.csv'))):
        g = os.path.basename(p)[len(cell) + 1:-len('_excluded.csv')]
        with open(p, newline='') as fh:
            rr = [r for r in csv.reader(fh) if r]
        if g not in TENMIN_GATE_FILES:
            return no(f'refusal file {os.path.basename(p)}: gate {g!r} is not one the 10-minute search wrote '
                      f'({", ".join(TENMIN_GATE_FILES)})')
        bad = [r for r in rr if len(r) < 4 or r[0] + '_' + r[1] != cell]
        if bad:
            return no(f'{os.path.basename(p)}: {len(bad)} row(s) of another cell or malformed, e.g. {bad[0][:4]}')
        rows[g] = rr
    got = lambda g: {r[2] for r in rows.get(g, [])}
    tags = {refusal_tag(g, r) for g, rr in rows.items() for r in rr}
    log = os.path.join(att, f'{cell}.log')
    if not os.path.exists(log):
        return no(f'no job log {log}')
    with open(log, errors='replace') as fh:
        text = fh.read()
    lt = _TENMIN_LOG_TAG.search(text)
    log_tag = lt.group(1) if lt else None
    bad_tags = sorted(t for t in tags if not _TAG.match(t))
    if bad_tags or len(tags) > 1:
        return no(f'refusal records under {len(tags)} attempt tag(s) {sorted(tags)[:3]}: not one whole-cell search')
    if 'INCREMENTAL' in text:
        return no('the job log records an incremental (appended) search')
    for line, why in ((TENMIN_UNREADABLE, 'a window whose stage-1 rms the engine could not read (left out of its population)'),
                      (TENMIN_V_SANITY_FAILED if stokes == 'V' else None, 'the V sanity gate did not run')):
        if line and line in text:
            return no(f'the job log records {why} ("{line}"): the population cannot be told')
    settings = [x.format(float(min_elevation)) for x in TENMIN_SETTINGS]
    unset = [x for x in settings if x not in text]
    if unset:
        return no(f'the job log does not name the engine setting(s) {unset}: the search the reconstruction assumes '
                  f'(refinement off, striation model off, elevation floor {float(min_elevation):.1f} deg) cannot be told')
    if not tags and not log_tag:
        return no('no attempt tag (refusal rows, job log)')
    tag = next(iter(tags)) if tags else log_tag
    first = min(t for t in (tag, log_tag) if t)
    rep.update(tag=tag, first=first)
    st_rows = rows.get('searchtier', [])
    rule = _rule_name(tier[0])
    old = [r for r in st_rows if len(r) != 8]
    if old:
        return no(f'{len(old)} search-tier refusal row(s) without the rule column: searched under the rule before 2026-10-30 '
                  f'(median + 5 x 1.4826 MAD, 4 before 2026-09-13); a frozen {rule} row would judge its appends by another '
                  f'rule - search the cell whole again')
    other = sorted({r[6] for r in st_rows} - {rule})
    if other:
        return no(f'search-tier rows under the rule(s) {other}, not {rule}')
    if not st_rows and TENMIN_RULE_CLAUSE not in text:
        return no(f'no search-tier refusal and a job log without the 10-minute extraction-refusal clause ("{TENMIN_RULE_CLAUSE}", '
                  f'code from 2026-11-08, after the {rule} rule of 2026-10-30): the rule it was searched under cannot be told')
    other_x = 'extraction_' + ('V' if stokes == 'I' else 'I')
    if rows.get(other_x) or (stokes == 'I' and rows.get('sanity_V')):
        return no(f'{other_x if rows.get(other_x) else "sanity_V"} refusals in a Stokes {stokes} job')
    img = os.path.join(rd, 'v_deep_images.csv')
    if not os.path.exists(img):
        return no(f'no image ledger {img}')
    with open(img, newline='') as fh:
        irows = [r for r in csv.DictReader(fh) if r['lst'] + '_' + r['scope'] == cell]
    images = {r['date'] for r in irows if r.get('stokes') == stokes}
    drops = set()
    for m in _TENMIN_DROPPED.finditer(text):
        drops |= set(re.findall(r"'([^']+)'", m.group(1)))
    tr, dir_changed = tenmin_tree_entries(tree, band)
    if tr is None:
        return no(f'no frame tree {tree}/subtracted')
    rdir, resid = tenmin_resid_entries(att, rd, cell, stokes, band)
    cut = _utc(first)
    recorded = {r[2] for rr in rows.values() for r in rr} | {r['date'] for r in irows} | set(resid) | drops
    nights = {k[:10] for k in recorded}
    treeI = {k for (k, s) in tr if s == 'I'}
    placed = images | got('beam') | got('stale_input') | got(f'extraction_{stokes}')
    pre = drops | got('sanity')
    newer = lambda k, s: (k, s) in tr and (tr[(k, s)][0] > cut or tr[(k, s)][2] is None or tr[(k, s)][2] > cut)
    added = {k for k in treeI - placed - pre if k not in recorded and k[:10] not in nights and tr[(k, 'I')][2] is not None
             and tr[(k, 'I')][2] > cut and tr[(k, 'I')][0] > cut}
    D = treeI - pre - added
    noV = sorted(k for k in D if (k, 'V') not in tr)
    if dir_changed > cut and not added:
        return no(f'{tree}/subtracted changed after the attempt\'s first tag {first} (mtime or ctime) and no night was added '
                  f'since: a window the engine read may have been removed or replaced')
    if noV and dir_changed > cut:
        return no(f'frame(s) {noV[:4]} without a V window now, in a tree changed since the attempt: whether they had one '
                  f'cannot be told')
    if stokes == 'V':
        placed |= set(noV) - got('beam') - got('stale_input')     # a frame without a V window has no V image row
    gone, unplaced = sorted(placed - treeI), sorted(D - placed)
    rep.update(frames=len(D), images=len(images), dropped=len(drops), sanity10x=len(got('sanity')), added_after=len(added),
               without_V=len(noV))
    if gone or unplaced:
        late = [k for k in unplaced if newer(k, 'I')]
        return no((f'frame(s) {unplaced[:4]} in the tree the attempt\'s records do not place' if unplaced else '')
                  + (f' ({len(late)} changed after its first tag, of a night it recorded: a window rebuilt since, possibly '
                     f'one the engine read)' if late else '')
                  + ('; ' if unplaced and gone else '') + (f'recorded frame(s) {gone[:4]} without a window now' if gone else ''))
    stale = sorted(f'{k} {s}' + (' (target gone)' if tr[(k, s)][2] is None else '') for k in D for s in 'IV' if newer(k, s))
    if stale:
        return no(f'{len(stale)} window(s) changed after the attempt\'s first tag {first} (entry or target, mtime or ctime), '
                  f'e.g. {stale[:3]}')
    for p in masters:
        if not os.path.exists(p):
            return no(f'master {p} missing')
        if _changed(os.stat(p)) > cut:
            return no(f'master {p} changed after the attempt\'s first tag {first} (mtime or ctime)')
    B = D - got('stale_input')
    S = B - got('beam')                                                         # the beam gate's survivors: the loop's frames
    want = (S - set(noV)) if stokes == 'V' else S
    rep['resid'] = dict(dir=rdir, n=len(resid))
    if set(resid) != want:
        return no(f'the archived {TENMIN_RESID[stokes]} residuals ({len(resid)}, {rdir}) are not the beam gate\'s survivors'
                  + (' with a V window' if stokes == 'V' else '') + f' ({len(want)}): only archived {sorted(set(resid) - want)[:4]}, '
                  f'not archived {sorted(want - set(resid))[:4]} (a residual the engine did not build, or another population)')
    early = sorted(k for k, (_, mt) in resid.items() if mt < cut)
    if early:
        return no(f'{len(early)} archived residual(s) older than the attempt\'s first tag {first}, e.g. {early[:3]}: written by '
                  f'another search')
    sm = _TENMIN_SUMMARY.findall(text)
    if not sm or int(sm[-1][2]) != len(S):
        return no(f'the job log\'s summary counts {sm[-1][2] if sm else "no"} epochs, the reconstruction {len(S)} searched '
                  f'frames' + (f' ({len(resid)} archived I residuals)' if stokes == 'I' else ''))
    vkeys = sorted(k for k in S if (k, 'V') in tr) if stokes == 'V' else []
    try:
        vals = _retrying(lambda: measure(sorted(D), vkeys), f'{cell} {stokes}: reading the windows', retry_wait)
        arc = _retrying(lambda: archived({k: p for k, (p, _) in resid.items()}, stokes == 'V'),
                        f'{cell} {stokes}: reading the archived residuals', retry_wait)
    except OSError:
        raise
    except Exception as e:
        return no(f'a frame could not be measured: {type(e).__name__}: {e}')
    git = sorted({str(x.get('GITTAG')) for x in arc.values() if x.get('GITTAG')})
    rep['gittag'] = git
    if len(git) > 1:
        return no(f'archived residuals of {len(git)} code versions {git}: not one search')
    rep['exclusion_test_before_20261113'] = bool(git) and git[0] in TENMIN_EXCLUSION_BEFORE_1113
    mh = _header(masters[0 if stokes == 'I' else 1])
    cd = str(mh.get('CONSTDIG', 'legacy-no-digest'))[:32]
    dg = {str(x.get('MSTRDIG')) for x in arc.values() if x.get('MSTRDIG') is not None}
    rep['mstrdig'] = 'equal' if dg == {cd} else ('absent' if not dg else sorted(dg))
    if dg and dg != {cd}:
        return no(f'the archived residuals\' MSTRDIG {sorted(dg)[:2]} is not the current {stokes} Master\'s CONSTDIG {cd}: the '
                  f'Master changed since the attempt')
    from exopipe.phase3.lib.masters import loo_link as LL                      # MSTRDIG names the nights, not the flux scale
    ver, av = LL.scale_version(mh), {str(x.get('MSTRHRV') or '').strip() for x in arc.values()}
    if arc and av != {ver}:
        return no(f'the archived residuals\' MSTRHRV {sorted(av)[:2]} is not the current {stokes} Master\'s HRSCVER {ver!r}: '
                  f'another flux scale')
    out = []
    for s in ('I', 'V'):                                                       # the search tier, per Stokes
        rm = {k: vals[k].get(s) for k in D if vals[k].get(s) is not None}
        pop = sorted(k for k, x in rm.items() if np.isfinite(x) and x > 0)
        rec = {r[2]: r for r in st_rows if r[3] == s}
        info = dict(n=len(pop), refused=len(rec))
        if len(pop) >= tier[1]:
            med = float(np.median(np.array(sorted(rm[k] for k in pop))))
            thr = tier[0] * med
            wnt = {k for k in D if rm.get(k, 0) > thr}
            diff = sorted(wnt ^ set(rec))
            badv = sorted(k for k in wnt & set(rec) if rec[k][4] != f'{rm[k]:.1f}' or rec[k][5] != f'{thr:.1f}')
            info.update(median=med, threshold=thr)
            rep[f'search_tier_{s}'] = info
            if diff or badv:
                return no(f'search tier ({s}): the reconstruction does not reproduce the attempt\'s refusals (frames differ: '
                          f'{diff[:4]}; value or threshold: {badv[:4]}; median {med:.6g})')
            out.append(row(lst, band, TIER_GATES[s], pop, med, tier[0], tier[1], 'applied', 'backfill', tag))
        else:
            sk = [int(n) for st, n in _TENMIN_TIER_SKIP.findall(text) if st == s]
            rep[f'search_tier_{s}'] = info
            if rec or sk != [len(pop)]:
                return no(f'search tier ({s}): {len(pop)} frames (below the minimum {tier[1]}) but {len(rec)} refusal(s) '
                          f'recorded and the job log\'s skip line(s) count {sk}')
            out.append(row(lst, band, TIER_GATES[s], pop, None, tier[0], tier[1], 'below-minimum', 'backfill', tag))
    areas = {k: vals[k].get('area') for k in B}                                # the beam gate
    nob = sorted(k for k, a in areas.items() if not a)
    if nob:
        return no(f'beam: no beam area for {nob[:4]} (the engine refused such a cell)')
    rec = {r[2]: r for r in rows.get('beam', [])}
    rep['beam'] = dict(n=len(B), refused=len(rec))
    if len(B) >= beam[1]:
        med = sorted(areas.values())[len(B) // 2]
        wnt = {k for k in B if areas[k] > beam[0] * med}
        diff = sorted(wnt ^ set(rec))
        badv = sorted(k for k in wnt & set(rec) if len(rec[k]) < 6 or rec[k][3] != f'{areas[k] / med:.2f}'
                      or float(rec[k][4]) != float(beam[0]))
        rep['beam']['median'] = med
        if diff or badv:
            return no(f'beam: the reconstruction does not reproduce the attempt\'s refusals (frames differ: {diff[:4]}; ratio '
                      f'or factor: {badv[:4]})')
        out.append(row(lst, band, 'beam', B, med, beam[0], beam[1], 'applied', 'backfill', tag))
    else:
        sk = [int(n) for n in _TENMIN_BEAM_SKIP.findall(text)]
        if rec or sk != [len(B)]:
            return no(f'beam: {len(B)} frames (below the minimum {beam[1]}) but {len(rec)} refusal(s) recorded and the job log\'s '
                      f'skip line(s) count {sk}')
        out.append(row(lst, band, 'beam', B, None, beam[0], beam[1], 'below-minimum', 'backfill', tag))
    if stokes == 'V':                                                          # the V sanity gate (a V job)
        vr = {k: vals[k].get('vu') for k in vkeys}
        fin = lambda x: x is not None and np.isfinite(x) and x > 0
        va = {k: arc[k].get('vu') for k in vkeys}
        off = sorted(k for k in vkeys if fin(vr[k]) != fin(va[k])
                     or (fin(vr[k]) and abs(va[k] - vr[k]) > FLOAT32_RTOL * abs(vr[k])))
        rel = [abs(va[k] - vr[k]) / vr[k] for k in vkeys if fin(vr[k]) and fin(va[k])]
        rep['vresid_vu_max_rel_diff'] = max(rel) if rel else None
        if off:
            return no(f'V sanity: the V frame rms of {len(off)} archived V residual(s) differs from the reconstruction\'s by '
                      f'more than {FLOAT32_RTOL:g} (relative), e.g. {[(k, va[k], vr[k]) for k in off[:2]]}')
        pop = sorted(k for k, x in vr.items() if fin(x))
        vf = sorted(vr[k] for k in pop)
        rec = {r[2]: r for r in rows.get('sanity_V', [])}
        rep['v_sanity'] = dict(n=len(pop), refused=len(rec))
        if len(vf) >= v_sanity[1]:
            med = vf[len(vf) // 2]
            vfa = sorted(va[k] for k in pop)
            if abs(vfa[len(vfa) // 2] - med) > FLOAT32_RTOL * med:
                return no(f'V sanity: the median of the archived V residuals {vfa[len(vfa) // 2]!r} is not the '
                          f'reconstruction\'s {med!r}')
            wnt = {k for k, x in vr.items() if x is not None and x > v_sanity[0] * med}
            diff = sorted(wnt ^ set(rec))
            badv = sorted(k for k in wnt & set(rec) if len(rec[k]) < 6 or rec[k][3] != f'{vr[k] * 1e3:.1f}'
                          or rec[k][4] != f'{med * 1e3:.1f}')
            rep['v_sanity']['median'] = med
            if diff or badv:
                return no(f'V sanity: the reconstruction does not reproduce the attempt\'s refusals (frames differ: {diff[:4]}; '
                          f'value or median: {badv[:4]}; median {med * 1e3:.4f} mJy)')
            out.append(row(lst, band, 'v_sanity', pop, med, v_sanity[0], v_sanity[1], 'applied', 'backfill', tag))
        else:
            if rec:
                return no(f'V sanity: {len(pop)} frames (below the minimum {v_sanity[1]}) but {len(rec)} refusal(s) recorded')
            out.append(row(lst, band, 'v_sanity', pop, None, v_sanity[0], v_sanity[1], 'below-minimum', 'backfill', tag))
    member = f'membership:{TENMIN_RESID[stokes]}'
    recs = {TIER_GATES['I']: [r for r in st_rows if r[3] == 'I'], TIER_GATES['V']: [r for r in st_rows if r[3] == 'V'],
            'beam': rows.get('beam', []), 'v_sanity': rows.get('sanity_V', [])}
    rep['pinned'] = {r[2]: (['refusals'] if recs[r[2]] else []) + [member] + (['values:vresid'] if r[2] == 'v_sanity' else [])
                     for r in out}
    rep['unpinned'] = sorted(g for g, p in rep['pinned'].items() if not p)
    if rep['unpinned']:
        return no(f'gate(s) {rep["unpinned"]} with nothing that pins the population')
    rep['excluded_now_in_population'] = sorted({k for r in out for k in r[8].split(';') if k and excluded(k)})
    return out, rep


_MASKS = {}
_MASK_LOCK = threading.Lock()


def _tenmin_hmask(master_i, shape, min_elevation):
    """The V sanity gate's horizon mask (search_v.make_masks of the I Master's header at the 10-minute elevation floor, the
    A-team mask off, as deep_search.run_deep_cell sets them for a 10-minute run), kept per (Master, shape, floor). The
    caller holds _MASK_LOCK (make_masks reads a module setting and an environment variable)."""
    from exopipe.phase3.lib.search import search_v as SV
    key = (master_i, tuple(shape), float(min_elevation))
    if key not in _MASKS:
        hdr0 = _header(master_i)
        old = SV.CONFIG['MIN_ELEVATION'], os.environ.get('P3_ATEAM_MASK_OFF')
        try:
            SV.CONFIG['MIN_ELEVATION'] = float(min_elevation)
            os.environ['P3_ATEAM_MASK_OFF'] = '1'
            _MASKS.clear()
            _MASKS[key] = SV.make_masks(hdr0, tuple(shape))[0]
        finally:
            SV.CONFIG['MIN_ELEVATION'] = old[0]
            if old[1] is None:
                os.environ.pop('P3_ATEAM_MASK_OFF', None)
            else:
                os.environ['P3_ATEAM_MASK_OFF'] = old[1]
    return _MASKS[key]


def _readers(threads):
    return max(1, min(int(threads), BACKFILL_MAX_READERS))


def tenmin_measure(tree, band, master_i, master_v, min_elevation, threads=4, cache=None, vu_all=False):
    """The reader backfill_tenmin_attempt takes, on real frames: measure(keys, vkeys) -> {key: {'I', 'V', 'area', 'vu'}} with
    the engine's expressions (block comment above): the stage-1 rms core.residuals.inner_rms of the window as read; the beam
    area from the I window's header; for ``vkeys`` the V frame rms of the residual against the V master (deep_search._load's
    zap, the streaming chain's _residual with the refinement and the striation model off). Every FITS read is memmap=False;
    ``threads`` windows are read at once (at most BACKFILL_MAX_READERS). ``cache`` (a dict, one per cell): values measured
    for the cell's other Stokes job are taken from it and new ones added, so the I and V jobs of a cell read each window
    once. ``vu_all``: the V frame rms of every window read (not ``vkeys`` only) when both Masters exist - for the cache, so a
    cell's V job after its I job reads nothing again."""
    def measure(keys, vkeys):
        import numpy as np
        from concurrent.futures import ThreadPoolExecutor
        from exopipe.phase3.core.residuals import inner_rms
        from exopipe.phase3.lib.search import search_v as SV
        vset, mv, hmask = set(vkeys), None, None
        todo = [k for k in keys if (k in vset or vu_all) and 'vu' not in ((cache or {}).get(k) or {})]
        if todo and (vset or (master_v and master_i and os.path.exists(master_v) and os.path.exists(master_i))):
            with _fits_open(master_v) as h:
                mv = _zapped(np.squeeze(h[0].data).astype(float))
            with _MASK_LOCK:
                hmask = _tenmin_hmask(master_i, mv.shape, min_elevation)

        def one(k):
            r = dict(cache.get(k, {})) if cache is not None else {}
            for s in ('I', 'V'):
                if s in r and (s == 'I' or k not in vset or 'vu' in r):
                    continue                   # measured by the cell's other job (the V frame rms too, when this job needs it)
                r[s] = None
                if s == 'I':
                    r['area'] = None
                p = os.path.join(tree, 'subtracted', f'{k}_{s}_sub_{band}.fits')
                if not os.path.exists(p):
                    continue
                with _fits_open(p) as h:
                    a = np.squeeze(h[0].data).astype(float)
                    hd = h[0].header
                r[s] = float(inner_rms(a))
                if s == 'I' and hd.get('BMAJ') and hd.get('BMIN'):
                    r['area'] = float(hd['BMAJ']) * float(hd['BMIN'])
                if s == 'V' and mv is not None:
                    ep = _zapped(a) + mv
                    bad = (ep == 0) | (mv == 0) | ~np.isfinite(ep)
                    rv = np.where(bad, np.nan, ep - mv)
                    r['vu'] = float(SV.get_uniform_rms(np.nan_to_num(rv, nan=0.0), hmask))
            if cache is not None:
                cache[k] = r
            return k, r
        with ThreadPoolExecutor(_readers(threads)) as ex:
            return dict(ex.map(one, keys))
    return measure


def tenmin_archived(master_i, min_elevation, threads=4):
    """The archived-residual reader backfill_tenmin_attempt takes: archived({key: path}, vu) -> {key: {'MSTRDIG', 'GITTAG',
    'vu'}}: the header cards of each archived residual (memmap=False; the header only unless ``vu``) and, with ``vu``, its V
    frame rms as the engine's V sanity gate measured it (search_v.get_uniform_rms of the pixels, NaN as 0, with the gate's
    horizon mask: _tenmin_hmask). ``threads`` files are read at once (at most BACKFILL_MAX_READERS)."""
    def archived(paths, vu):
        import numpy as np
        from concurrent.futures import ThreadPoolExecutor
        from exopipe.phase3.lib.search import search_v as SV

        def one(item):
            k, p = item
            if vu:
                with _fits_open(p) as h:
                    hd, a = h[0].header, np.squeeze(h[0].data).astype(float)
            else:
                hd = _header(p)                    # an I job: the header cards only
            r = dict(MSTRDIG=hd.get('MSTRDIG'), MSTRHRV=hd.get('MSTRHRV'), GITTAG=hd.get('GITTAG'), vu=None)
            if vu:
                with _MASK_LOCK:
                    hmask = _tenmin_hmask(master_i, a.shape, min_elevation)
                r['vu'] = float(SV.get_uniform_rms(np.nan_to_num(a, nan=0.0), hmask))
            return k, r
        with ThreadPoolExecutor(_readers(threads)) as ex:
            return dict(ex.map(one, sorted(paths.items())))
    return archived


def _zapped(a):
    """deep_search._zap's pixels (non-finite and |value| > 1e6 set to 0), on a copy."""
    import numpy as np
    a = a.copy()
    a[~np.isfinite(a)] = 0.0
    a[np.abs(a) > 1.0e6] = 0.0
    return a
