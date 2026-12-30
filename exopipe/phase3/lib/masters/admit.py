"""D-ADMIT (a): admitting a night newer than its cell's installed master (ruling R-GREGG-20261013-REFACTOR-SHEET-DADMIT-B01-B02-
B03-B05-B30-B32: "admit stage into the INSTALLED master's frame and scale, gates against the build's recorded statistics,
admission record beside weights.csv, E15 accepts admitted nights, membership.verify reports 'admitted, rebuild pending'; the
master rebuild is NOT triggered automatically"). Design: plan/wave2/DADMIT_DESIGN.md (slices 2-4).

This module: which nights an installed cell admits (nights_to_admit) and the reference they are admitted against
(installed_reference: the INSTALLED master divided by its pixel factor - native flux units, in the installed frame, so in a
dewarped cell the night's flow aligns it to the dewarped master directly and no screen is applied afterwards). Everything
it reads is the cell tree it is given; nothing here writes outside <cell>/admit/.
"""
import csv
import os
import time

from exopipe.phase3.core import placement
from exopipe.phase3.core.record import Refusal

ADMIT_DIR = 'admit'                      # <cell>/admit/: reference copies, scaled flow inputs, flows, native products
ADMISSIONS = 'admissions.csv'            # <cell>/coadd_final/admissions.csv: one row per admitted (or refused) night
BUILD_NIGHTS = 'residuals_provisional.csv'   # every night the installed build measured (member or refused)
# every record of the installed cell that names a night the build saw - measured, refused before measuring, or refused as an
# input (2026-10-15 second review: of the 37 nights in no residuals_provisional.csv, 29 are in night_image_gate.csv, 3 in
# refusals_grid.csv) - (path relative to the cell, date column)
SCALE2 = 'scale2.csv'                    # <cell>/coadd_final/scale2.csv: the build's second-pass DCs and its guard median
SCALE2_COLS = ('date', 'dc2', 'n2', 'in_median')
BUILD_RECORDS = ((BUILD_NIGHTS, 'date'), ('coadd_final/weights.csv', 'date'), ('coadd_final/night_image_gate.csv', 'date'),
                 ('coadd_final/epoch_gate.csv', 'date'), ('sanity_excluded.csv', None), ('refusals_grid.csv', None),
                 ('refusals_input.csv', 'date'))


def _rows(p):
    with open(p, newline='') as f:
        return list(csv.DictReader(f))


def build_record(cell_dir):
    """(path, mtime, {nights}) of the installed build's night record - the nights it measured; its mtime is when the build
    fixed its night set. Refuses without it (a cell with no build record has no population to admit into)."""
    p = os.path.join(cell_dir, BUILD_NIGHTS)
    if not os.path.exists(p):
        raise Refusal(f'{p} missing: the installed build\'s night record (no population to admit a night into)')
    return p, os.path.getmtime(p), {r['date'] for r in _rows(p)}


def build_time(cell_dir):
    """(path, time) when the installed build fixed its night set: the write time of its final stage's record
    coadd_final/weights.csv - the final stage discovers the cell's nights again and records every night it measures. Not
    residuals_provisional.csv, which later passes rewrite (in 315 of 456 cells it is 32-60 h newer than weights.csv; fourth
    review). Refuses without it."""
    p = os.path.join(cell_dir, 'coadd_final', 'weights.csv')
    if not os.path.exists(p):
        raise Refusal(f'{p} missing: the installed build\'s final record (no time the build fixed its nights)')
    return p, os.path.getmtime(p)


def seen_nights(cell_dir):
    """{date: [records that name it]} over BUILD_RECORDS: the nights the installed build recorded. A record with a header
    is read by its date column - a header without that column refuses (a record this rule cannot read is never skipped);
    one without a header (refusals_grid.csv, sanity_excluded.csv: lst,scope,date,...) by its third column."""
    import re
    out = {}
    for rel, col in BUILD_RECORDS:
        p = os.path.join(cell_dir, rel)
        if not os.path.exists(p):
            continue
        with open(p, newline='', encoding='utf-8-sig') as f:
            rows = list(csv.reader(f))
        if col:
            if not rows or col not in rows[0]:
                raise Refusal(f'{p}: no {col!r} column in its first row ({(rows or [[]])[0][:6]}) - the build record cannot '
                              f'be read, so no night of the cell can be shown new')
            i, body = rows[0].index(col), rows[1:]
        else:
            i, body = 2, rows
        for r in body:
            if len(r) > i and re.match(r'^\d{4}-\d\d-\d\d$', r[i].strip()):
                names = out.setdefault(r[i].strip(), [])
                if rel not in names:
                    names.append(rel)
    return out


SCIENCE_DIR = r'^Science_(\d{8})_(\d{6})$'       # Phase 2's Science dir: the UTC time it was made, in its name


def science_dirs_before(sci_dir, t, lst, freq_str, date, co):
    """The night's Phase-2 Science dirs (the siblings of ``sci_dir``) named before ``t`` that hold the cell's survey image by
    the co-add's own finder: where a build that fixed its night set at ``t`` could have seen the night. A Science dir whose
    name carries no time counts as before (it cannot be dated). Re-dewarped or restored images keep their dir's name, so
    file times play no part (2026-10-15 review: 6,463 of 11,191 survey images were rewritten more than a day after their
    Science dir was made; every Science dir an installed build used is named before that build's night record)."""
    import calendar
    import contextlib
    import io
    import re
    import time as _time
    night = os.path.dirname(sci_dir)
    out = []
    for name in sorted(os.listdir(night)) if os.path.isdir(night) else []:
        if not name.startswith('Science_'):
            continue
        m = re.match(SCIENCE_DIR, name)
        when = calendar.timegm(_time.strptime(m.group(1) + m.group(2), '%Y%m%d%H%M%S')) if m else None
        if when is not None and when >= t:
            continue
        sd = os.path.join(night, name)
        with contextlib.redirect_stdout(io.StringIO()):          # the finders' failsafe notes
            img = (co.find_subband_alignment_image(sd, int(freq_str)) if co.is_subband(freq_str)
                   else co.find_wideband_alignment_image(sd, freq_str, lst, date))
        if img:
            out.append(name)
    return out


def admitted_nights(cell_dir):
    """Nights coadd_final/admissions.csv holds (admitted or refused there) for the installed master - never admitted
    twice into it. A row made into another master counts for nothing (eighth review: a record left beside a new master by an
    interrupted install would otherwise block the night for good; the admit stage moves such a record aside)."""
    p = os.path.join(cell_dir, 'coadd_final', ADMISSIONS)
    if not os.path.exists(p):
        return set()
    rows = _rows(p)
    ident = master_identity(cell_dir) if rows else ('', '')
    return {r['date'] for r in rows if (r.get('reference_constdig'), r.get('reference_md5')) == ident}


def stale_admissions(cell_dir):
    """Move coadd_final/admissions.csv aside (to admissions.superseded_<UTC>.csv beside it, never deleted) when it holds a
    row made into another master than the installed one; returns the new path, else None."""
    import time as _time
    p = os.path.join(cell_dir, 'coadd_final', ADMISSIONS)
    if not os.path.exists(p):
        return None
    rows = _rows(p)
    ident = master_identity(cell_dir) if rows else ('', '')
    if all((r.get('reference_constdig'), r.get('reference_md5')) == ident for r in rows):
        return None
    dst = os.path.join(cell_dir, 'coadd_final',
                       f'admissions.superseded_{_time.strftime("%Y%m%dT%H%M%SZ", _time.gmtime())}_{os.getpid()}.csv')
    os.replace(p, dst)
    return dst


def scale2_problems(cell_dir):
    """([problems], record median or None, its count) of <cell>/coadd_final/scale2.csv (none: ([], None, None)): the
    columns; each night once and a night of the build's weights.csv (a record of another generation is stale); the
    median row equal to the median of the in-median nights' DCs (n >= 8) and its count to theirs, or 1.0 over none (the
    co-add's guard)."""
    import numpy as np
    p = os.path.join(cell_dir, 'coadd_final', SCALE2)
    if not os.path.exists(p):
        return [], None, None
    with open(p, newline='') as f:
        rd = csv.DictReader(f)
        cols, rows = tuple(rd.fieldnames or ()), list(rd)
    if cols != SCALE2_COLS:
        return [f'{p}: columns {cols}, not {SCALE2_COLS}'], None, None
    med = [r for r in rows if r['date'] == 'median']
    nights = [r for r in rows if r['date'] != 'median']
    probs = []
    if len(med) != 1:
        return [f'{p}: {len(med)} median rows'], None, None
    wp = os.path.join(cell_dir, 'coadd_final', 'weights.csv')
    wd = {r['date'] for r in _rows(wp)} if os.path.exists(wp) else set()
    seen = set()
    for r in nights:
        if r['date'] in seen:
            probs.append(f'{r["date"]} twice')
        seen.add(r['date'])
        if r['date'] not in wd:
            probs.append(f'{r["date"]} is not a night of coadd_final/weights.csv (a record of another build)')
    try:
        dcs = [float(r['dc2']) for r in nights if int(r['n2']) >= 8]
        want = float(np.median(dcs)) if dcs else 1.0
        got, n = float(med[0]['dc2']), int(med[0]['n2'])
    except (TypeError, ValueError) as e:
        return probs + [f'{p}: unreadable ({e})'], None, None
    if got != want or n != len(dcs):
        probs.append(f'{p}: median {got} over {n} night(s), but its in-median nights give {want} over {len(dcs)}')
    return probs, got, n


def nights_to_admit(lst, scope, cell_dir, entries, ex, co, nights=None, held=()):
    """The nights of an installed cell to admit, and why each other night is not admitted.

    entries: the cell's Phase-2 nights as the co-add discovers them, [(date, science dir, survey image)]; ex: the exclusions
    (core.exclusions); co: the co-add module (its finders). A night is admitted when data_decisions.csv does not exclude it,
    Phase 2 did not refuse it (exclusions.Admission), admissions.csv does not hold it, no record of the installed build names it
    (seen_nights: measured, refused before measuring, refused as an input) and Phase 2 first had it after the build fixed its
    night set (build_time: the final stage's weights.csv): no Science dir of the night named before that time holds the cell's survey image
    (science_dirs_before) - so a night the build saw stays out however it was refused, recorded or not, and whatever was
    rewritten since (a rebuild decides). nights: when given (dates; the stage converts --epochs; [] = none), only those; a
    named night that does not qualify is reported with its reason. held: nights whose admissions.csv rows do not count here
    - a --resume check passes the unit's own nights, which its own rows would otherwise drop from its identity (seventh
    review); a run passes none.
    Returns ([(date, sci_dir, img)], {date: reason})."""
    import time as _time
    from exopipe.phase3.core.exclusions import Admission
    from exopipe.phase3.lib.masters import deep_stages as DS
    ex = Admission(ex)
    build_record(cell_dir)                                   # the night record must exist
    t_path, t_build = build_time(cell_dir)
    seen = seen_nights(cell_dir)
    done = admitted_nights(cell_dir) - set(held)
    want = set(nights) if nights is not None else None
    freq_str = DS._freq(scope)
    take, why = [], {}
    for d, sd, img in entries:
        if want is not None and d not in want:
            continue
        if ex.is_excluded(lst, scope, d):
            why[d] = ex.why(lst, scope, d)
        elif d in done:
            why[d] = f'already in coadd_final/{ADMISSIONS}'
        elif d in seen:
            why[d] = (f'the installed build recorded it ({", ".join(seen[d])}): a member or a night it refused - a rebuild '
                      f'decides')
        elif not img or not os.path.exists(img):
            why[d] = 'no survey image'
        else:
            before = science_dirs_before(sd, t_build, lst, freq_str, d, co)
            # the wideband admission rules (coadd.admit_night, 2026-10-17), last: they decide only nights every rule above
            # admits; [] for a subband scope. Only the night's own 18 MHz exclusion matters to them, asked of ex itself
            found = [] if before else co.wideband_admission_findings(
                lst, scope, sd, d, {(lst, '18', d)} if ex.is_excluded(lst, '18MHz', d) else set())
            if before:
                why[d] = (f'Phase 2 had it before the build fixed its night set (coadd_final/weights.csv written '
                          f'{_time.strftime("%Y-%m-%dT%H:%MZ", _time.gmtime(t_build))}; {", ".join(before)} hold its survey '
                          f'image): the build saw this night - a rebuild decides')
            elif found:
                why[d] = 'wideband admission rule (coadd.admit_night): ' + '; '.join(
                    f'{name} {text}' if kind == 'incomplete' else f'18 MHz excluded but {name} {text}' for kind, name, text in found)
            else:                                            # the Sun limits (Gregg 2026-12-27); times that cannot be read raise
                sun = sun_refusal(img)
                if sun:
                    why[d] = sun
                else:
                    take.append((d, sd, img))
    if want is not None:
        for d in sorted(want - {x[0] for x in entries}):
            why[d] = ex.refusal(lst, scope, d) or 'no Phase-2 night of this cell'
    return take, why


def installed_reference(cell, cell_dir, read_data=True):
    """The reference a night is admitted against, per Stokes (I survey master, V master): the INSTALLED master divided by
    its pixel factor (SHSCALE x FLUXCORR when baked) - the installed master's frame and, in native units, its scale. Not
    the pre-dewarp master: of the 166 dewarped cells' masters only the Stokes I input of the dewarp survives (node-local
    copies, no V), so admission aligns the night to the installed frame itself and bakes at the end. Refuses when a master
    is missing or its pixel factor is outside masters_stagein's range. Each Stokes keeps its own constituents (the V
    master may hold fewer nights: per-Stokes sets, R-LOO-PER-STOKES-RATIFIED - 6 installed cells, 2026-10-15). Returns one
    dict per Stokes: stokes, var, path, factor, constdig, mdwarp, data (float32), header (SH*/FLUX* cards stripped as
    stage-in strips them), history."""
    from astropy.io import fits
    import numpy as np
    from exopipe.phase3.lib.masters import deep_stagein as DS, flux_correction as FC
    sc = cell.split('_', 1)[1]
    out = []
    for st, var, _rob in DS.REF_VARS:
        p = os.path.join(cell_dir, 'coadd_final', f'{var}_{sc}.fits')
        if not os.path.exists(p):
            raise Refusal(f'{cell}: installed master {p} missing - nothing to admit a night into')
        h = fits.getheader(p)
        f = FC.pixel_factor(h)
        if f is None:                       # stage-in refuses an unscaled current master too (deep_stagein, pixel factor)
            raise Refusal(f'{cell}: installed master {p} carries no flux scale (SHSCALE) - not an installed generation')
        if not DS._factor_ok(f):
            raise Refusal(f'{cell}: pixel factor {f} of {p} outside masters_stagein.REF_PIXEL_FACTOR_RANGE')
        e = dict(stokes=st, var=var, path=p, factor=f, constdig=h.get('CONSTDIG'), mdwarp=bool(h.get('MDWARP')),
                 data=None, header=None,
                 history=f'ADMIT reference: installed {var} {p} / pixel factor {f:.6f} (CONSTDIG {h.get("CONSTDIG")}; '
                         f'MDWARP {bool(h.get("MDWARP"))})')
        if read_data:
            with fits.open(p) as hd:
                e['data'] = (hd[0].data.astype(np.float64) / f).astype(np.float32)
                hh = hd[0].header.copy()
            DS._strip(hh)
            e['header'] = hh
        out.append(e)
    return out


SCREEN_CARDS = ('MDWARP', 'MDWMETH', 'MDWINTP', 'MDWREF', 'MDWNANC', 'MDWCV', 'MDWMED0', 'MDWMED1', 'MDWP50', 'MDWP95',
                'MDWDATE', 'MDWSTAT')    # the master dewarp's cards on every product it resampled (lib/dewarp/master_dewarp._apply)


def mdwarp_screen(cell, master_path, record):
    """A master-dewarped cell's screen (DECISIONS_PENDING item 7), or None when the installed master carries no MDWARP.

    The night's flow aligns it to the dewarped master directly, so no screen touches the night's own products. Its stage-2
    number, though, is measured against the build's provisional masters (coadd_provisional/), which the dewarp did not
    resample (it resampled coadd_final/ and subtracted/): they are resampled with the cell's screen first, as the dewarp
    resampled the members' products. Returns dict(path, md5, sx, sy, cards): the screen of the archived screen record
    ``record`` (masters_verify.DEWARP_SCREEN_RECORD) and the master's MDW* cards. Refuses when the record has no applied row of
    the cell, the screen file is missing or its md5 is not the row's, its anchor count is not the row's and the master's
    (MDWNANC), or the master's MDWDATE is not the row's measured_at (another measurement's screen)."""
    import hashlib
    import numpy as np
    from astropy.io import fits
    h = fits.getheader(master_path)
    if not h.get('MDWARP'):
        return None
    lst, sc = cell.split('_', 1)
    rows = [r for r in (_rows(record) if os.path.exists(record) else []) if r.get('lst') == lst and r.get('scope') == sc]
    if not rows or rows[-1].get('applied') != '1':
        raise Refusal(f'{cell}: the installed master carries MDWARP, the screen record {record} has no applied row of the cell')
    r = rows[-1]
    p = os.path.join(os.path.dirname(record), r.get('screen_file') or '')
    if not r.get('screen_file') or not os.path.isfile(p):
        raise Refusal(f'{cell}: the screen record names screen {r.get("screen_file")!r}, not in {os.path.dirname(record)}')
    with open(p, 'rb') as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    if md5 != r.get('screen_md5'):
        raise Refusal(f'{p}: md5 {md5}, the screen record says {r.get("screen_md5")} - not the screen the master was dewarped with')
    with fits.open(p, memmap=False) as hs:
        sx = hs['SCREEN_X'].data.astype(np.float64)
        sy = hs['SCREEN_Y'].data.astype(np.float64)
        nanc = hs['SCREEN_X'].header.get('NANCHOR')
    if not str(nanc) == str(r.get('n_anchors')) == str(h.get('MDWNANC')):
        raise Refusal(f'{cell}: screen {p} has {nanc} anchors, the record {r.get("n_anchors")}, the master MDWNANC '
                      f'{h.get("MDWNANC")} - not one measurement')
    if h.get('MDWDATE') != r.get('measured_at'):
        raise Refusal(f'{cell}: the master was dewarped by the measurement of {h.get("MDWDATE")}, the screen record\'s row is '
                      f'of {r.get("measured_at")} - not the master\'s screen')
    return dict(path=p, md5=md5, sx=sx, sy=sy, cards={k: (h[k], h.comments[k]) for k in SCREEN_CARDS if k in h})


def screen_inputs(cell, master_path, record):
    """The files a master-dewarped cell's admission reads for its screen: the screen record ``record`` and the screen file
    its last row of the cell names, those that exist (mdwarp_screen verifies them); [] when the master carries no MDWARP.
    Part of the admit stage's --resume identity (admit_stages.admit_inputs), so declared with its other inputs."""
    from astropy.io import fits
    if not os.path.exists(master_path) or not fits.getheader(master_path).get('MDWARP'):
        return []
    lst, sc = cell.split('_', 1)
    rows = [r for r in (_rows(record) if os.path.exists(record) else []) if r.get('lst') == lst and r.get('scope') == sc]
    f = rows[-1].get('screen_file') if rows else ''
    return [p for p in (record, os.path.join(os.path.dirname(record), f) if f else '') if p and os.path.isfile(p)]


def header_differences(a, b):
    """The keys whose value differs between headers ``a`` and ``b``: every card of either but HISTORY, COMMENT, blank
    cards (the reference copy carries its own HISTORY line) and the structure cards the FITS writer sets (SIMPLE, BITPIX,
    NAXIS*, EXTEND) - so a header-only change of the master (WCS, beam) is seen (fifth review)."""
    skip = ('HISTORY', 'COMMENT', '', 'SIMPLE', 'BITPIX', 'EXTEND')
    keys = {k for k in list(a.keys()) + list(b.keys()) if k not in skip and not k.startswith('NAXIS')}
    return sorted(k for k in keys if a.get(k) != b.get(k))


def _copy_differs(p, data, hh):
    """True when the reference copy ``p`` differs from the master's data or any header card (header_differences)."""
    from astropy.io import fits
    import numpy as np
    with fits.open(p) as h:
        old, oh = h[0].data, h[0].header
        return not (old.shape == data.shape and np.array_equal(old, data, equal_nan=True) and not header_differences(oh, hh))


def _new_v_calibration(p, hh, stokes):
    """True when the Stokes V reference copy ``p`` and the installed V Master (header ``hh``) are of different Stokes V calibrations
    (core/v_state.py): the V Master was replaced so that the nights that waited for it can be searched, and the copy follows."""
    from exopipe.phase3.core import v_state as VS
    return stokes == 'V' and VS.of_file(p) != VS.of_cards(hh, 'the installed V Master')


def reference_problems(cell_dir, scope, ents):
    """The existing reference copies that write_reference would refuse to replace (read only; the dry-run plan's view of
    it). ``ents`` with their data (installed_reference)."""
    out = []
    for e in ents:
        if e['data'] is None:
            continue
        p = os.path.join(cell_dir, ADMIT_DIR, 'ref', f'{e["var"]}_{scope}.fits')
        hh = e['header'].copy()
        hh['HISTORY'] = e['history']
        if os.path.exists(p) and _copy_differs(p, e['data'], hh) and not _new_v_calibration(p, hh, e['stokes']):
            out.append(p)
    return out


def write_reference(cell_dir, scope, ents):
    """The reference copies under <cell>/admit/ref/<var>_<scope>.fits (the canonical names), each with its resolution in
    HISTORY, written to a temporary name and renamed (never a partial copy). Returns {stokes: path}; refuses to overwrite
    an existing copy whose data or any header card differ (header_differences: CONSTDIG, MDWARP, the WCS, the beam ...),
    except the V copy of another Stokes V calibration (_new_v_calibration), which moves to ref/_superseded/<UTC>/."""
    from astropy.io import fits
    import numpy as np
    d = os.path.join(cell_dir, ADMIT_DIR, 'ref')
    os.makedirs(d, exist_ok=True)
    out = {}
    for e in ents:
        if e['data'] is None:
            continue
        p = os.path.join(d, f'{e["var"]}_{scope}.fits')
        hh = e['header'].copy()
        hh['HISTORY'] = e['history']
        if os.path.exists(p) and _new_v_calibration(p, hh, e['stokes']):
            old = os.path.join(d, '_superseded', time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()))
            os.makedirs(old, exist_ok=True)
            os.replace(p, os.path.join(old, os.path.basename(p)))
        if os.path.exists(p):
            if _copy_differs(p, e['data'], hh):
                raise Refusal(f'{p} exists with other content: the installed master changed since the admission reference '
                              f'was written - admit into the new master from a fresh <cell>/{ADMIT_DIR}/')
        else:
            # the existing file's group, mode and ACL, or the directory's rule for a new file (core/placement.atomic)
            with placement.atomic(p) as tmp:
                fits.writeto(tmp, e['data'], hh)
        out[e['stokes']] = p
    return out


# ── admitted nights in every check that reads a cell (slices 5 and 6; plan/wave2/DADMIT_DESIGN.md "Slices 5 and 6 as they will
# be written"). One switch for every step, masters_admit.ADMITTED_NIGHTS: 'admitted' (the ruling) or 'absent' (production: an
# admitted night is what production calls a non-excluded night absent from the co-add record).
ADMITTED_NIGHTS = ('admitted', 'absent')


def admitted_policy(value=None):
    """masters_admit.ADMITTED_NIGHTS, or ``value`` checked; an unknown value refuses (a typo never selects either reading)."""
    if value is None:
        from exopipe.phase3.config import CFG
        value = CFG.masters_admit.ADMITTED_NIGHTS
    if value not in ADMITTED_NIGHTS:
        raise Refusal(f'masters_admit.ADMITTED_NIGHTS = {value!r} is not one of {ADMITTED_NIGHTS}')
    return value


SCALE2_RECORDS = ('record', 'none')       # masters_build.SCALE2_RECORD: the final stage writes coadd_final/scale2.csv, or not


def scale2_record_policy(value=None):
    """masters_build.SCALE2_RECORD, or ``value`` checked; an unknown value refuses (ninth review: the co-add tests only for
    'record', so any other spelling would silently build cells without the record, and their admissions would fall back on
    the ruled guard median)."""
    if value is None:
        from exopipe.phase3.config import CFG
        value = CFG.masters_build.SCALE2_RECORD
    if value not in SCALE2_RECORDS:
        raise Refusal(f'masters_build.SCALE2_RECORD = {value!r} is not one of {SCALE2_RECORDS}')
    return value


def master_path(cell_dir):
    sc = os.path.basename(cell_dir.rstrip('/')).split('_', 1)[1]
    return os.path.join(cell_dir, 'coadd_final', f'I_deep_Taper_R075_{sc}.fits')


def master_identity(cell_dir):
    """(CONSTDIG, md5 of the float32 data) of the cell's I master, read as installed_reference and the epoch gate read them
    (('', '') without a master). CONSTDIG is the digest of the constituent dates only - a re-dewarped or re-baked master keeps
    it - so an admission records both."""
    from astropy.io import fits
    from exopipe.phase3.lib.masters import epoch_gate as EG
    p = master_path(cell_dir)
    if not os.path.exists(p):
        return '', ''
    return str(fits.getheader(p).get('CONSTDIG') or ''), EG.master_md5(p)


def admitted_rows(cell_dir):
    """{date: admissions.csv row} of the nights admitted into the cell's installed master: verdict 'admitted', made into this
    master (reference_constdig and reference_md5 its CONSTDIG and data md5 - an admission into another master counts for
    nothing). {} without the record."""
    p = os.path.join(cell_dir, 'coadd_final', ADMISSIONS)
    if not os.path.exists(p):
        return {}
    rows = [r for r in _rows(p) if r.get('verdict') == 'admitted']
    if not rows:
        return {}
    cdg, md5 = master_identity(cell_dir)
    return {r['date']: r for r in rows
            if cdg and r.get('reference_constdig') == cdg and r.get('reference_md5') == md5}


def refused_rows(cell_dir):
    """{date: admissions.csv row} of the nights whose admission into the cell's installed master was refused (verdict
    'refused' and no 'admitted' row), the master identified as admitted_rows identifies it: a refusal made against another
    master counts for nothing. {} without the record."""
    p = os.path.join(cell_dir, 'coadd_final', ADMISSIONS)
    if not os.path.exists(p):
        return {}
    rows = [r for r in _rows(p) if r.get('verdict') == 'refused']
    if not rows:
        return {}
    cdg, md5 = master_identity(cell_dir)
    adm = admitted_rows(cell_dir)
    return {r['date']: r for r in rows if cdg and r['date'] not in adm
            and r.get('reference_constdig') == cdg and r.get('reference_md5') == md5}


def absent_violation(lst, band, date):
    """membership.verify's sentence for a non-excluded night with a Stokes I residual in the cell but no weights.csv row -
    production's text (membership.py, the 2026-10-11 absent-night rule), pinned by tests/test_masters_admit7.py against
    membership.verify's own output: if production rewords it, the violation stays a violation."""
    return (f'{lst} {band} {date}: has a Stokes I residual in the cell but is ABSENT from the co-add record (weights.csv) '
            f'- never tested against the membership rulings; the master must be rebuilt')


LEFT_OUT = ': LEFT OUT of the master but passes every membership ruling'      # membership.verify's text, as absent_violation's


def sun_refusal(image):
    """THE SUN LIMITS (Gregg 2026-12-27, "Absolutely.  The only reason I would have approved any deviation from that is to avoid a
    rebuild of the Masters."): '' when the night's one-hour image ``image`` lies within -12 deg (Sun rising) / -18 deg (setting;
    exopipe/common/sun_limits.py), else the words of its refusal: such a night enters no co-add and no installed cell, in any band,
    whether or not the solar audit has a row for it, nor one of which only a part lies within them (that such images stay, Gregg
    2026-12-30, is said of what exists). A Master already built keeps its nights: no member is a violation for this.
    Raises when the header has no readable times: a gate never admits what it cannot judge."""
    from exopipe.common import sun_limits
    from exopipe.phase3.lib.search.removal_rules import product_times
    t = product_times(image)
    if t is None:
        raise RuntimeError(f'{image}: no readable DATE-OBS / DATE-END - the Sun limits cannot be applied, REFUSING')
    return sun_limits.refusals([t[0]], [t[1]], 'refuse')[0]


def left_out_for_sun(cell_dir, violations):
    """(violations, reports): a night that membership.verify names as left out of the master although every ruling it knows passes, and
    whose image (weights.csv: sci_dir) lies outside the Sun limits (sun_refusal), is rightly out: reported, not a violation. A night
    whose image is gone or cannot be read stays one."""
    keep, reports, rows = [], [], None
    for v in violations:
        if v.endswith(LEFT_OUT):
            if rows is None:
                from exopipe.phase3.lib.masters import coadd
                rows = {r['date']: r for r in _rows(os.path.join(cell_dir, 'coadd_final', 'weights.csv'))}
            lst, band, d = v[:-len(LEFT_OUT)].split(' ')
            fs, sd = band.replace('MHz', ''), rows[d].get('sci_dir')
            img = (coadd.find_subband_alignment_image(sd, int(fs)) if coadd.is_subband(fs)
                   else coadd.find_wideband_alignment_image(sd, fs, lst, d)) if sd else None
            try:
                why = sun_refusal(img) if img else ''
            except RuntimeError:
                why = ''
            if why:
                reports.append(f'{lst} {band} {d}: left out of the master for the Sun limits ({why})')
                continue
        keep.append(v)
    return keep, reports


def membership(cell_dir, violations, policy=None):
    """(violations, reports) of a cell from membership.verify's ``violations`` (this process's or a child's), read with the Sun
    limits (left_out_for_sun), with what Phase 2 refused (refused_by_phase2) and with the cell's admitted nights: under 'admitted'
    each admitted night's absent-night violation leaves the violations and is reported as '<lst> <band> <date>: admitted <utc>
    into the installed master, rebuild pending'. Every other violation stays; under 'absent' nothing changes."""
    viol, reports = left_out_for_sun(cell_dir, violations)
    viol, p2 = refused_by_phase2(viol)
    reports += p2
    if admitted_policy(policy) != 'admitted' or not viol:
        return viol, reports
    rows = admitted_rows(cell_dir)
    if not rows:
        return viol, reports
    from exopipe.phase3.lib.masters.membership import cell_band
    lst, band = cell_band(cell_dir)
    which = {absent_violation(lst, band, d): d for d in rows}
    keep = []
    for v in viol:
        d = which.get(v)
        if d is None:
            keep.append(v)
        else:
            reports.append(f'{lst} {band} {d}: admitted {rows[d].get("utc", "")} into the installed master, rebuild pending')
    return keep, reports


HELD_18 = 'wideband admission: 18 MHz excluded but '      # membership.verify's text for a Red / Full night holding its excluded 18 MHz
IN_MASTER = ': IN the master but '


def keep_held_18(violations):
    """(violations, reports): a master night whose ONLY finding is that its Red / Full image holds the night's excluded 18 MHz is kept
    until the master's next rebuild - reported, not a violation (Gregg 2026-10-17 "enforce going forward, no rebuild now",
    IMPL-R-GREGG-20261017-18MHZ-ENFORCE-GOING-FORWARD; 2026-10-23 "No! The one exception to the exclusion rule is 18 MHz"). With other
    findings the violation stays, without the 18 MHz one. Only for masters built before the enforcement: every co-add since refuses
    such a night (coadd.admit_night), so a master the branch builds and installs is verified without this (verify keep_18=False)."""
    keep, reports = [], []
    for v in violations:
        if IN_MASTER not in v or HELD_18 not in v:
            keep.append(v)
            continue
        head, why = v.split(IN_MASTER, 1)
        rest = [w for w in why.split('; ') if not w.startswith(HELD_18)]
        reports.append(head + ': holds its excluded 18 MHz in the Red / Full image - kept until the master\'s next rebuild '
                       '(18 MHz exception; "enforce going forward, no rebuild now")')
        if rest:
            keep.append(head + IN_MASTER + '; '.join(rest))
    return keep, reports


def refused_by_phase2(violations):
    """(violations, reports): a night that membership.verify names as absent from the co-add record and whose subband Phase 2 refused
    (a band: a member; core.exclusions.Admission) never enters a rebuilt record (coadd.discover_dates): its old residual may remain,
    so it is reported, not a violation."""
    import re
    from exopipe.phase3.core.exclusions import Admission
    keep, reports, p2 = [], [], Admission()
    for v in violations:
        m = re.match(r'(\S+) (\S+) (\S+): ', v)
        why = p2.refusal(*m.groups()) if m and v == absent_violation(*m.groups()) else ''
        if why:
            reports.append(f'{m.group(0)}not in the co-add record: {why}')
        else:
            keep.append(v)
    return keep, reports


def verify(cell_dir, exclusions=None, policy=None, mb=None, keep_18=False):
    """membership.verify of the cell read with its admitted nights - (violations, reports), see membership(). The one entry
    point of every branch step that verifies a cell (``mb``: the membership module a caller loaded, default the branch's);
    membership.py stays production's text (S-G6). keep_18: an EXISTING master's nights holding their excluded 18 MHz are reported,
    not violations (keep_held_18) - the search of the installed masters, and the install of a master built before the 18 MHz
    enforcement (build_time; lib/install/steps_common.keep_held_18); installs of new builds verify strictly."""
    if mb is None:
        from exopipe.phase3.lib.masters import membership as mb
    viol = mb.verify(cell_dir, exclusions)
    rep18 = []
    if keep_18:
        viol, rep18 = keep_held_18(viol)
    viol, rep = membership(cell_dir, viol, policy)
    return viol, rep18 + rep
