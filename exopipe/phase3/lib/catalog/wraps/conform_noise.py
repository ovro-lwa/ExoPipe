"""The production conformance module (exopipe_ops p3s2_conform.py) IN PLACE, with the ONE population statistic of its
bright-parent table step RECORDED where it is computed, or READ FROZEN (per-hour 10-minute catalog; rulings Gregg 2026-11-12,
R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS (1) "Agreed." and (2) "Approved.": a new night is judged by statistics frozen
from earlier nights, and earlier verdicts stay; DECISION-20261113-FROZEN-POPULATIONS-RECORDED-WHERE-COMPUTED-NO-STATE-STEP:
a frozen statistic is recorded by the step that computes it), and with the ROWS its pulsar step reads from other nights
recorded and read back the same way (THE PULSAR EVIDENCE, below).

    python conform_noise.py <p3s2_conform.py> <run dir>      (env EXOPIPE3_CONFORM_NOISE_*)

THE STATISTIC: the table's noise - per (LST, band, Stokes), the median over the catalog rows the module reads of
|peak flux / global S/N| (Jy; p3s2_conform.py `_RMS`). The table step hands it to the bright-parent table as the noise its
thresholds are scaled by. It is a statistic of the POPULATION of rows: a run over one night's rows alone would take the
median of that night's handful of rows, so a night judged alone and the same night judged in an LST-wide run would be cut
differently. (At the 10-minute cadence the module's two frame-noise gates never act - design section 2.2a, verified
2026-11-13 - so this is its only population statistic there besides the pulsar groups, which read rows, not a statistic.)

THE PULSAR EVIDENCE: the module's pulsar step (Gregg 2026-09-28: "the multi-integration sources that are inconsistent with
the pulsar position are likely to be background and can be removed. Keep the real ones!") groups the detections within one
frame beam of an ATNF pulsar ACROSS NIGHTS and keeps a detection the bright-parent table would remove when its group's
combined position agrees with the pulsar. A run over one night's rows has no other night to group with, so it would
remove a pulsar's detection that the LST-wide run keeps (measured 2026-11-13, LST 17h, night 2025-05-08: 1 of 740
verdicts, PSR J2008+2513). So the LST-wide run RECORDS, after its pulsar step, every row of its catalog that lies within
its own frame beam of an ATNF pulsar - identity, position, S/N, the frame beam, the daytime verdict of its frame, and the
position error the pulsar step uses (from the window-tie table as it stood, which later stages rewrite) - and the name of
the pulsar its table note names. The frozen run appends the OTHER nights' recorded rows to the module's rows for the
pulsar step only: they join a pulsar's group when the module's own tests admit them (within their recorded frame beam of
that pulsar, their frame not daytime, their cell not excluded NOW - exclusion is tested live, never read from the
record), they receive no verdict (ruling (1): earlier verdicts stay), and they are taken out again before the module
applies its verdicts, so no later line and no output file holds them.

SELF-CONTAINED (stdlib only): the child's `exopipe` package can be production's, so this file imports nothing from the
branch. It reads the module's source, applies the PATCHES below - each an exact text that must occur EXACTLY ONCE, with the
census of the names they touch (a new use of `_RMS`, a second assignment, or a second reader of the pulsar step's rows
would bypass the records; counted in the module's code, its comments left out) - and runs the patched source as the module's own __main__ (its file name, its directory first on sys.path, its argv), so every other line of
production's module runs unchanged.

EXOPIPE3_CONFORM_NOISE_MODE:
  passthrough  the hook returns production's own values: the patched module must write byte-identical files (the check
               that the patching and the __main__ harness change nothing)
  record       production's own values, and the record EXOPIPE3_CONFORM_NOISE_RECORD is written when the module has ended
               (one row per LST, band, Stokes: the number of finite values, the median as repr(float), the module's
               path-normalized sha1; a module that exits early leaves the record of the last run that ended), with the
               pulsar evidence EXOPIPE3_CONFORM_NOISE_EVIDENCE (one row per detection within its frame beam of an ATNF
               pulsar, or named by a table note with one). An LST-wide run.
  frozen       the values of the record, whole (every recorded key, so a look-up of a key this run has no row of answers
               as it did LST-wide). REFUSES: no record; a record of another module version; a module version outside
               EXOPIPE3_CONFORM_NOISE_SHA1 (the path-normalized sha1s the frozen mode was checked for - another version
               may hold a second population statistic, which this run would compute over one night's rows); a recorded
               key whose value is no finite positive number. A (LST, band, Stokes) of this run's rows that the record
               does not hold (no earlier night gives its noise, or none with a finite value) takes the night's OWN
               median, as an LST-wide pass would compute it (Gregg 2026-11-14 "Fine."; line 'CONFORM-NOISE own ...'),
               and refuses only when the night's own rows give no finite positive median either. The medians of this
               run's own rows are printed beside the frozen ones and not used. The run is ONE NIGHT's (EXOPIPE3_CONFORM_NOISE_NIGHT; a row of another night refuses)
               and reads the pulsar evidence EXOPIPE3_CONFORM_NOISE_EVIDENCE of the same LST-wide run (no evidence
               record, one of another module version, or an evidence row a group needs that holds no position error:
               refusals).
  frozen-lst   the same frozen values for a WHOLE LST: an all-nights REBUILD of an LST whose noise values are on record is
               judged by them, never by values recomputed from its own rows, so that the bright-parent table is applied
               with one noise value per (LST, band, Stokes) in the rebuild and in every later night (the
               refactor chat 2026-12-22, one rule for both cases under ruling (2) above: the recorded values judge until a
               ruling or the audit pass replaces them; found on LST 19h, where recomputed medians removed 11 served
               detections though neither the detection nor the Master image had changed). Through the frozen mode's own
               reader and its tests of the module version and of the record, and in addition: the record's md5 must be
               EXOPIPE3_CONFORM_NOISE_MD5 (config catalog_conform.REBUILD_NOISE_MD5); a (LST, band, Stokes) of this
               run's rows that the record does not hold REFUSES (no own median, no other fall-back); a night
               (EXOPIPE3_CONFORM_NOISE_NIGHT) refuses. When the module has ended the record is carried byte for byte to
               EXOPIPE3_CONFORM_NOISE_COPY, the rebuilt catalog's own record, which later nights read frozen. The
               pulsar evidence - rows, not a statistic, and this run holds every night's - is recorded as in the record
               mode.
The records are written and read at the 10-minute cadence only (P3_CADENCE=10min; the pulsar step's frame beam and position
error are that cadence's); another cadence refuses in the record and frozen modes.

THE TABLE'S ELEVATION BAND KEY (P6; clv15 fix_ledger AMEND-20261222-ELEVATION-CONVENTIONS-A5-TENMIN-CONFORM-BRIGHT-SOURCE-
TABLE-BAND-KEY-CLAMPED, with A4 under DECISION-20261218-ELEVATION-FIX-CONVENTIONS): the 10-minute floor is the EXACT AltAz
elevation at the window's own mid-time, but the module's 10-minute table step picks each row's bright-parent table by the
nominal-LST FORMULA elevation it computes inline (p3s2_conform.py:285-293; the input the tables were derived with, which
the conventions keep). A row the exact floor admitted whose formula elevation is below the tables' lowest edge (25 deg) got
no band and took the all-elevation table with the note '[all-elevation]' - which the TABLE-NOTES test (S-G13) refuses,
since that table is the ruled fallback only where the band table is not installed (Gregg 2026-09-27). In every mode, when
the module computes elevations (P3_TABLE_ELEV=1) and EXOPIPE3_TABLE_KEY_CLAMP='<min_deg>,<floor_deg>' is set (config
catalog_sublst.PERTIE_FALLBACK_CLAMP_MIN_DEG, ELEV_FLOOR_DEG - the one value A4 uses), the hook runs production's own
parent_curve_table.removals with the elevations that choose the band changed for these rows only:
  - min_deg <= formula < the lowest edge (which must equal the floor): the lowest band (el25-35) - its table when
    installed, its note '[el25-35]'; when it is not installed production's own fallback applies unchanged (the
    all-elevation table, its note, and S-G13 refuses);
  - formula < min_deg: REFUSES (an inconsistency with the exact floor: exact minus formula is at most about 1.4 deg -
    a window mid-time at most 5 min from the formula's bin center, at most 1.00 deg of elevation, plus J2000 to date,
    about 0.38 deg in 2026 growing 0.01 deg per year; the derivation is the config comment of
    catalog_sublst.PERTIE_FALLBACK_CLAMP_MIN_DEG);
  - every other row (NaN included) keeps production's band.
Only the band choice changes: removals' per-band calls receive each row's OWN formula elevation again (the pulsar
must-be-the-parent test's systematic, parent_curve_table M16), checked row by row against production's split, refused on any
other call structure. Lines 'CONFORM-KEY-CLAMP: ...' (the first 50 rows) and 'CONFORM-KEY-CLAMP done: <n> row(s) ...'.
At the 10-minute cadence with P3_TABLE_ELEV=1 the env is required (refused when absent or malformed).

THE EXCLUSION TEST (P7; clv15 fix_ledger FINDING-20261222-EXCLUSION-TEST-NEVER-MATCHES-10-MINUTE-WINDOW-DATES): the module
removes a row whose (LST, band, date) data_decisions.csv excludes, and a pulsar's group takes no such neighbor. The list is
by night and a 10-minute row's date is a window ('2025-09-13T02'), so production's co-add module, which the module imports,
matched no 10-minute row. In every mode the test is asked for the window's night; any other form of date REFUSES. A row on
a night excluded after its search is removed as 'excluded epoch ...', in the module's own row loop; the other nights' rows
stay (config catalog_sublst.NIGHT_EXCLUDED_AFTER_SEARCH). The table's noise (P1) is taken before that loop, over every row
read, so such a night stays in the statistic (R-GREGG-20261214-FROZEN-STATISTICS-KEEP-NIGHTS-EXCLUDED-SINCE-AS-BUILT).

THE SUN LIMITS (P8; R-GREGG-20261227-PHASE-3-SUN-LIMITS-BACK-TO-MINUS-12-MINUS-18): the module refuses a window in daytime, and
one in twilight only in a band the solar audit marks QUARANTINE. In every mode, at the 10-minute cadence, a window it admits is
refused also when it lies outside the limits of exopipe/common/sun_limits.py, whatever the band (one partly outside stays:
PARTLY_OUTSIDE, the value of catalog_conform.SUN_PARTLY_OUTSIDE, which this child does not read); the
module's own row loop removes its rows with those words, and the pulsar step leaves them out of every group. A pulsar-evidence
record written before 2026-12-27 holds the verdicts of its own run until an LST-wide run writes it again.
Machine lines (stdout): 'CONFORM-NOISE start ...', 'CONFORM-NOISE done ...', 'CONFORM-NOISE REFUSING: ...' (exit 2).
"""
import csv
import hashlib
import io
import math
import os
import re
import sys
import tokenize
import types

MODES = ('passthrough', 'record', 'frozen', 'frozen-lst')
COLS = ['lst', 'band', 'stokes', 'n', 'median_jy', 'module_sha1']
FILE = 'conform_table_noise.csv'            # the record's name in the catalog directory of an LST-wide run
# the pulsar evidence: the catalog's own strings (cand_id ... snr), the frame beam (deg, repr(float); '' = the module's
# beam look-up refused the frame), the frame's daytime verdict ('' = admitted, as the module's `_DAY`), the position error
# the pulsar step uses (arcsec, repr(float); '' = no window tie of the row), the pulsar its table note names ('' = none)
EVIDENCE_COLS = ['cand_id', 'lst', 'band', 'stokes', 'date', 'ra', 'dec', 'snr', 'beam_deg', 'day', 'sig_arcsec',
                 'note_pulsar', 'module_sha1']
EVIDENCE_FILE = 'conform_pulsar_evidence.csv'
MARK = '__conform_noise_evidence__'         # the key an evidence row carries among the module's rows: (beam deg, error arcsec)
CADENCE = '10min'
CLAMP_ENV = 'EXOPIPE3_TABLE_KEY_CLAMP'      # '<min_deg>,<floor_deg>' (P6)
CLAMP_RULE = 'AMEND-20261222-ELEVATION-CONVENTIONS-A5-TENMIN-CONFORM-BRIGHT-SOURCE-TABLE-BAND-KEY-CLAMPED'
SHOW = 50                                   # clamped rows printed one per line; the done line counts them all

# (name, old text, new text): the old text must occur EXACTLY ONCE in the module
PATCHES = [
    ('P1-table-noise',
     "_RMS = {k: float(np.nanmedian(v)) for k, v in _RMS.items()}\n",
     "_RMS = __CONFORM_NOISE__.medians(_RMS, np)   # EXOPIPE3 CONFORM-NOISE P1: the table's noise, recorded or frozen\n"),
    # the pulsar step. P2: before its loop over the pulsars (the rows' unit vectors are built, so the module's own search
    # never returns an appended row) the other nights' recorded rows join the rows, and the loop also visits the pulsars
    # only their table notes name. P3: a pulsar's detections of this night are joined by its recorded ones. P4: an
    # evidence row's position error is the recorded one. P5: the appended rows leave before the verdicts are applied;
    # the LST-wide run takes its record here.
    ('P2-pulsar-loop',
     "for _pn, _idx0 in _psr_rows.items():\n",
     "__CONFORM_NOISE__.evidence(raw)   # EXOPIPE3 CONFORM-NOISE P2: other nights' recorded detections near pulsars\n"
     "for _pn, _idx0 in __CONFORM_NOISE__.pulsars(_psr_rows).items():\n"),
    ('P3-pulsar-near',
     "    if len(near) < 2: continue\n",
     "    near = __CONFORM_NOISE__.near(_pn, near, raw, globals())   # EXOPIPE3 CONFORM-NOISE P3\n"
     "    if len(near) < 2: continue\n"),
    ('P4-pulsar-error',
     "sig=_sig_row(raw[i])",
     "sig=__CONFORM_NOISE__.sig(raw[i], _sig_row)"),
    ('P5-pulsar-release',
     "for i, _vs in _PSR_VERDICTS.items():\n",
     "__CONFORM_NOISE__.release(raw, globals())   # EXOPIPE3 CONFORM-NOISE P5: evidence rows out; the LST-wide record\n"
     "for i, _vs in _PSR_VERDICTS.items():\n"),
    # P6: the 10-minute table step's call (its target beam is the window's, _G.target_beam; the deep step's is
    # _G.deep_target_beam): the elevation band key clamped (A5)
    ('P6-table-elev-key',
     "_c, _n = _PCT.removals(_s, _b, _G.parents(_l, _b), _RMS.get((_l, _b, _sp), 0.0), _G.target_beam(_l, _b, _gk[3], _sp), "
     "_ra, _de, elev=_el,",
     "_c, _n = __CONFORM_NOISE__.removals(_PCT, _s, _b, _G.parents(_l, _b), _RMS.get((_l, _b, _sp), 0.0), "
     "_G.target_beam(_l, _b, _gk[3], _sp), _ra, _de, elev=_el,"),
    # P7: the exclusion test of the 10-minute cadence, wrapped where it is made: its two uses (a row's removal, a pulsar's
    # neighbors) and P3's ask it by night
    ('P7-exclusion-by-night',
     "    _is_excl = snapshot_exclusion_test()\n",
     "    _is_excl = __CONFORM_NOISE__.by_night(snapshot_exclusion_test())   # EXOPIPE3 CONFORM-NOISE P7: a window's night\n"),
    # P8: after the module's own daytime gate, the last branch of its loop over the windows
    ('P8-sun-limits',
     "        else:\n            _DAY[_k] = ''\n",
     "        else:\n            _DAY[_k] = ''\n"
     "    __CONFORM_NOISE__.sun_limits(_DAY, _FT)   # EXOPIPE3 CONFORM-NOISE P8: twilight in every band\n"),
]
# how often the name occurs in the module the patch was written for (exopipe_ops p3s2_conform.py, sha1 48f69a39...,
# 2026-11-13): its initialization, the per-row append, the median (twice on that line), three look-ups by the table step;
# two assignments (the initialization and the median)
# the pulsar step (sha1 6b3fe52d..., 2026-11-13): `_psr_rows` - its initialization, the append, the reset at another cadence,
# the loop, the summary line; `_PSR_VERDICTS` - its initialization, the append, the loop that applies them; `_sig_row(` - its
# definition and its one call
# the table step (sha1 of 2026-12-22): `_PCT.removals(` - the 10-minute, deep and master-beam calls (a second 10-minute call
# would bypass P6); `.removals` - those three only
# the exclusion test: `_is_excl = ` - the 10-minute cadence's (P7) and the deep one's; `_is_excl(` - the pulsar step's neighbor
# test and the row removal; `snapshot_exclusion_test` - its import and that one call
# the daytime gate: `_DAY[_k] = ` - its three branches (P8 judges what the last one admits)
CENSUS = {'_RMS': {7}, '_RMS = ': {2}, '_RMS.get(': {3}, '_psr_rows': {5}, '_PSR_VERDICTS': {3}, '_sig_row(': {2},
          '_PCT.removals(': {3}, '.removals': {3}, '_is_excl = ': {2}, '_is_excl(': {2}, 'snapshot_exclusion_test': {2},
          '_DAY[_k] = ': {3}}

NIGHT_RE = re.compile('([0-9]{4}-[0-9]{2}-[0-9]{2})(?:T[0-9]{2})?')   # P7: a night, or a 10-minute window of it
PARTLY_OUTSIDE = 'admit'                    # P8 (Gregg 2026-12-30: "If they are already there,  then don't bother.")
LIVE_ROOT = '/lustre/gh/main'               # the live code root a frozen tree's rewrites point away from


class Refused(RuntimeError):
    pass


def _sun_limits():
    """exopipe/common/sun_limits.py of this tree, from its file: the child's `exopipe` can be production's."""
    import importlib.util
    p = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 4, 'common', 'sun_limits.py'))
    spec = importlib.util.spec_from_file_location('exopipe3_sun_limits', p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def night_of(date):
    """The night 'YYYY-MM-DD' of a night or of a 10-minute window 'YYYY-MM-DDTkk'; any other form refuses. The same rule as
    core.exclusions.night_of (a copy: this file runs in a child whose `exopipe` can be production's)."""
    m = NIGHT_RE.fullmatch(date) if isinstance(date, str) else None
    if m is None:
        raise Refused(f'an exclusion was asked for the date {date!r}: the list is by night, and only YYYY-MM-DD or a 10-minute '
                      f'window YYYY-MM-DDTkk names one - REFUSING')
    return m.group(1)


def normalized_sha1(module, src):
    """sha1 of the module's source with its own code root (a frozen tree's <root>/) replaced by the live root - the same
    module version gives the same value in every frozen tree (as wraps/builder_grouping.normalized_sha1)."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(module)))
    if root != LIVE_ROOT:
        src = src.replace(root + '/', LIVE_ROOT + '/')
    return hashlib.sha1(src.encode()).hexdigest()


def code_text(src):
    """The source with every comment taken out (by the tokenizer: a `#` inside a string is no comment). The census counts
    in it, so a comment that mentions one of the names is not taken for a use of it and does not stop the LST-wide
    conformance. REFUSES a source that does not tokenize."""
    lines = io.StringIO(src).readlines()
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT:
                row, col = tok.start
                ln = lines[row - 1]
                lines[row - 1] = ln[:col] + ('\n' if ln.endswith('\n') else '')
    except (tokenize.TokenError, SyntaxError) as e:          # IndentationError is a SyntaxError
        raise Refused(f'the conformance module does not tokenize ({e}) - REFUSING')
    return ''.join(lines)


def patch(src):
    """(patched source, [names]) - REFUSES unless the patch's text occurs exactly once and the census holds (the census
    is counted in the module's code, comments left out)."""
    bad = []
    for name, old, _new in PATCHES:
        n = src.count(old)
        if n != 1:
            bad.append(f'{name}: its text occurs {n} times (1 expected)')
    code = code_text(src)
    for tok, want in CENSUS.items():
        n = code.count(tok)
        if n not in want:
            bad.append(f'census {tok!r}: {n} occurrences ({sorted(want)} expected)')
    if bad:
        raise Refused('the conformance module is not the one the table-noise patches were written for - ' + '; '.join(bad)
                      + ' - re-port lib/catalog/wraps/conform_noise.py - REFUSING')
    out = src
    for name, old, new in PATCHES:
        out = out.replace(old, new)
    return out, [p[0] for p in PATCHES]


def read_record(path):
    """{(lst, band, stokes): (n, median_jy)}, the set of module sha1s of the record's rows. REFUSES a missing, empty,
    malformed or duplicated record. It reads back every row write_record can write (n = the number of finite values; the
    median is production's nanmedian: nan or infinite over no finite value, and over finite values a number that can
    be 0.0 or infinite); whether a recorded noise can judge a night is `Hook.medians`' question, asked for the keys of
    the night's rows only."""
    if not path or not os.path.isfile(path):
        raise Refused(f'no table-noise record {path!r}: the LST-wide conformance writes it where it computes the noise '
                      f'(`exopipe3 catalog --tier sublst --stages conform`) - REFUSING')
    with open(path, 'rb') as f:
        data = f.read()
    rows = list(csv.DictReader(io.StringIO(data.decode('utf-8'), newline='')))
    if not rows or list(rows[0].keys()) != COLS:
        raise Refused(f'{path}: not a table-noise record (columns {COLS}, at least one row) - REFUSING')
    out, shas = {}, set()
    for r in rows:
        k = (r['lst'], r['band'], r['stokes'])
        try:
            n, med = int(r['n']), float(r['median_jy'])
        except (TypeError, ValueError):
            raise Refused(f'{path}: row {k} is not readable (n {r["n"]!r}, median {r["median_jy"]!r}) - REFUSING')
        if k in out:
            raise Refused(f'{path}: {k} twice - REFUSING')
        if n < 0 or (n == 0 and math.isfinite(med)) or (n > 0 and math.isnan(med)):
            raise Refused(f'{path}: row {k} is inconsistent (n {n}, median {med!r}: a finite median needs a finite '
                          f'value, and a median over finite values is a number) - REFUSING')
        out[k] = (n, med)
        shas.add(r['module_sha1'])
    return out, shas, hashlib.sha1(data).hexdigest()


def record_bytes(record, md5, sha1):
    """The bytes of the table-noise record - REFUSES unless their md5 is the stated one (``md5``) and their sha1 that of the
    values read (``sha1``, read_record's): what is used is what was stated, read and hashed."""
    with open(record, 'rb') as f:
        data = f.read()
    got = hashlib.md5(data).hexdigest()
    if not md5 or got != md5 or hashlib.sha1(data).hexdigest() != sha1:
        raise Refused(f'{record}: md5 {got}, the stated one is {md5 or "not set"} (EXOPIPE3_CONFORM_NOISE_MD5; '
                      f'config catalog_conform.REBUILD_NOISE_MD5): these are not the recorded noise values this LST is '
                      f'judged by - REFUSING')
    return data


def row_medians(lists, np):
    """({key: median}, {key: number of finite values}) of the rows' |peak flux / global S/N|: production's own expression."""
    own = {k: float(np.nanmedian(v)) for k, v in lists.items()}        # same order
    return own, {k: int(sum(1 for x in v if isinstance(x, float) and math.isfinite(x))) for k, v in lists.items()}


def unrecorded(frozen, keys):
    """The ``keys`` the record ``frozen`` holds no median of (no row of it, or none with a finite value)."""
    return sorted(k for k in keys if k not in frozen or frozen[k][0] == 0)


def refuse_unrecorded(record, missing, own, counts):
    k = missing[0]
    raise Refused(f'{record}: no recorded noise for {len(missing)} (LST, band, Stokes) of this run\'s rows: '
                  f'{", ".join(" ".join(x) for x in missing)} (this run\'s own {counts[k]} rows of the first give '
                  f'{own[k]!r} Jy, not used) - a rebuild is judged by recorded values only; a ruling or the audit '
                  f'pass records the missing ones - REFUSING')


def refuse_unusable(record, frozen, keys):
    """REFUSES when the recorded median of one of ``keys`` is no noise: the LST-wide run computed it and the record reads
    back, but it is not a finite positive number."""
    unusable = sorted(k for k in keys if not (math.isfinite(frozen[k][1]) and frozen[k][1] > 0))
    if unusable:
        k = unusable[0]
        raise Refused(f'{record}: the recorded noise of {len(unusable)} (LST, band, Stokes) of this run\'s rows is '
                      f'not a finite positive number, e.g. {k}: {frozen[k][1]!r} Jy over {frozen[k][0]} rows - '
                      f'the bright-parent table cannot judge a night by it; look at the peak fluxes and global S/N of '
                      f'the LST-wide catalog\'s rows of that key - REFUSING')


def write_record(path, values, counts, module_sha1):
    """The record, atomically: one row per key in sorted order, the median as repr(float) (it reads back to the same
    float)."""
    tmp = f'{path}.tmp.{os.getpid()}'
    with open(tmp, 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(COLS)
        for k in sorted(values):
            w.writerow([k[0], k[1], k[2], counts[k], repr(values[k]), module_sha1])
    os.replace(tmp, path)


def _num(x):
    """float(x) if it is a finite positive number, else None."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v > 0 else None


def read_evidence(path):
    """[row dict], the set of module sha1s of the rows, the file's sha1. A record with no row is a valid one (an LST with no
    detection near a pulsar). REFUSES a missing or malformed record, a row without a cand_id, an unreadable beam or error.
    A cand_id MAY occur twice: the record holds the module's rows as its pulsar step saw them, and the module takes out
    the rows of a cell executed twice only after that step - the LST-wide run grouped both, so the night's run does
    (measured 2026-11-13 on 17 catalog directories - 15 published or superseded 10-minute catalogs and two proof runs:
    no row removed as such a duplicate and no repeated cand_id among 352,866 rows)."""
    if not path or not os.path.isfile(path):
        raise Refused(f'no pulsar-evidence record {path!r}: the LST-wide conformance writes it after its pulsar step '
                      f'(`exopipe3 catalog --tier sublst --stages conform`) - REFUSING')
    with open(path, 'rb') as f:
        data = f.read()
    rd = csv.DictReader(io.StringIO(data.decode('utf-8'), newline=''))
    rows = list(rd)
    if rd.fieldnames != EVIDENCE_COLS:
        raise Refused(f'{path}: not a pulsar-evidence record (columns {EVIDENCE_COLS}) - REFUSING')
    shas = set()
    for n, r in enumerate(rows, 2):
        if not r['cand_id']:
            raise Refused(f'{path}: line {n} holds no cand_id - REFUSING')
        for c in ('beam_deg', 'sig_arcsec'):
            if r[c] != '' and _num(r[c]) is None:
                raise Refused(f'{path}: {r["cand_id"]}: {c} {r[c]!r} is not a finite positive number - REFUSING')
        if not r['date'] or len(r['date']) < 10:
            raise Refused(f'{path}: {r["cand_id"]}: date {r["date"]!r} names no night - REFUSING')
        shas.add(r['module_sha1'])
    return rows, shas, hashlib.sha1(data).hexdigest()


def write_evidence(path, rows, module_sha1):
    """The pulsar-evidence record, atomically, in the order of the module's rows."""
    tmp = f'{path}.tmp.{os.getpid()}'
    with open(tmp, 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(EVIDENCE_COLS)
        for r in rows:
            w.writerow(list(r) + [module_sha1])
    os.replace(tmp, path)


def clamp_limits(raw):
    """(min_deg, floor_deg) of the env value ``raw``; Refused unless two finite numbers with min_deg < floor_deg."""
    try:
        lo, fl = (float(x) for x in str(raw).split(','))
    except ValueError:
        raise Refused(f'{CLAMP_ENV} is {raw!r}, not "<min_deg>,<floor_deg>" (config catalog_sublst.'
                      f'PERTIE_FALLBACK_CLAMP_MIN_DEG, ELEV_FLOOR_DEG) - REFUSING')
    if not (math.isfinite(lo) and math.isfinite(fl) and lo < fl):
        raise Refused(f'{CLAMP_ENV} is {raw!r}: the clamp limit must be finite and below the floor - REFUSING')
    return lo, fl


def lowest_edge(bands, floor):
    """The tables' lowest edge (parent_curve_table.ELEV_BANDS[0][0]) - Refused unless the bands are (lo, hi) pairs, the
    first lower edge is the smallest, and it equals ``floor``."""
    try:
        los = [float(lo) for lo, _hi in bands]
    except (TypeError, ValueError):
        raise Refused(f'parent_curve_table.ELEV_BANDS is {bands!r}, not (lo, hi) pairs - REFUSING')
    if not los or los[0] != min(los) or los[0] != floor:
        raise Refused(f'parent_curve_table.ELEV_BANDS lowest edge is {los[:1]}, not the first band\'s, or not the floor '
                      f'{floor:g} deg - REFUSING')
    return los[0]


def _same(a, b):
    """Two float arrays equal element by element (NaN equal to NaN)."""
    import numpy as np
    a, b = np.atleast_1d(np.asarray(a, float)), np.atleast_1d(np.asarray(b, float))
    return a.shape == b.shape and bool(((a == b) | (np.isnan(a) & np.isnan(b))).all())


class Hook:
    """__CONFORM_NOISE__ in the module's namespace."""

    def __init__(self, mode, record=None, module_sha1='', norm_sha1='', accepted=(), evidence=None, night=None, clamp=None,
                 md5=None, copy=None):
        if mode not in MODES:
            raise Refused(f'EXOPIPE3_CONFORM_NOISE_MODE={mode!r} is not one of {MODES} - REFUSING')
        self.clamp, self.clamped, self.key_calls = None, [], 0
        if clamp not in (None, ''):
            self.clamp = clamp_limits(clamp)
        elif os.environ.get('P3_CADENCE', 'deep') == CADENCE and os.environ.get('P3_TABLE_ELEV') == '1':
            raise Refused(f'{CLAMP_ENV} is not set: the 10-minute table step with elevation bands needs the band key\'s '
                          f'clamp (config catalog_sublst.PERTIE_FALLBACK_CLAMP_MIN_DEG, ELEV_FLOOR_DEG; {CLAMP_RULE}) - '
                          f'REFUSING')
        self.mode, self.record, self.module_sha1, self.norm_sha1 = mode, record, module_sha1, norm_sha1
        self.called = 0
        self.frozen, self.record_sha1, self.summary, self.pending = None, '', '', None
        # the pulsar evidence: steps counts the calls of P2 and P5; n0 is the number of the module's own rows; ev_rows the
        # other nights' recorded rows (frozen); ev_pending the rows to record (record); ev_used the recorded rows that joined
        self.evidence_path, self.night = evidence, night
        self.steps, self.n0 = {'evidence': 0, 'release': 0}, None
        self.ev_rows, self.ev_sha1, self.ev_pending, self.ev_used, self.ev_lookups, self.ev_named = [], '', None, set(), 0, 0
        self.md5, self.copy, self.data = md5, copy, None    # frozen-lst: the record's stated md5, where it is carried, its bytes
        if mode == 'record' and not record:
            raise Refused('EXOPIPE3_CONFORM_NOISE_RECORD is not set: the record mode needs the path it writes - REFUSING')
        if mode in ('record', 'frozen', 'frozen-lst'):
            if not evidence:
                raise Refused(f'EXOPIPE3_CONFORM_NOISE_EVIDENCE is not set: the {mode} mode needs the pulsar-evidence record '
                              f'it {"reads" if mode == "frozen" else "writes"} - REFUSING')
            cad = os.environ.get('P3_CADENCE', 'deep')
            if cad != CADENCE:
                raise Refused(f'P3_CADENCE={cad!r}: the table-noise and pulsar-evidence records are written and read at the '
                              f'{CADENCE} cadence only - REFUSING')
        if mode in ('frozen', 'frozen-lst'):
            accepted = [a for a in accepted if a]
            if not accepted:
                raise Refused('EXOPIPE3_CONFORM_NOISE_SHA1 is empty: the module versions the frozen mode was checked for '
                              'must be named (config catalog_conform.NOISE_MODULE_SHA1) - REFUSING')
            if norm_sha1 not in accepted:
                raise Refused(f'the conformance module (path-normalized sha1 {norm_sha1}) is not one the frozen mode was '
                              f'checked for ({len(accepted)} accepted, config catalog_conform.NOISE_MODULE_SHA1): another '
                              f'version may hold a second statistic of the population of rows - check it and re-port '
                              f'lib/catalog/wraps/conform_noise.py - REFUSING')
            self.frozen, shas, self.record_sha1 = read_record(record)
            if shas != {norm_sha1}:
                raise Refused(f'{record}: written by module version(s) {sorted(shas)}, this run is {norm_sha1}: the noise '
                              + ('was computed by other code - run the LST-wide conformance again - REFUSING' if mode == 'frozen'
                                 else 'was computed by other code; a rebuild does not replace recorded values - a ruling or '
                                      'the audit pass does - REFUSING'))
        if mode == 'frozen-lst':
            self._whole_lst()
        if mode == 'frozen':
            if not night or len(night) != 10 or night[4] != '-' or night[7] != '-':
                raise Refused(f'EXOPIPE3_CONFORM_NOISE_NIGHT={night!r} is not a night YYYY-MM-DD: the frozen mode judges one '
                              f'night\'s rows - REFUSING')
            rows, shas, self.ev_sha1 = read_evidence(evidence)
            if shas - {norm_sha1}:
                raise Refused(f'{evidence}: written by module version(s) {sorted(shas)}, this run is {norm_sha1}: the pulsar '
                              f'evidence was recorded by other code - run the LST-wide conformance again - REFUSING')
            for r in rows:
                if r['date'][:10] != night:                 # the night's own recorded rows are this run's rows again
                    e = dict(r)
                    e[MARK] = (_num(r['beam_deg']), _num(r['sig_arcsec']))
                    self.ev_rows.append(e)

    def _whole_lst(self):
        """The further tests of the mode frozen-lst: no night, a path to carry the record to that is not the record itself, and
        the record's md5 the stated one. Its bytes are kept: what is carried is what was read, hashed and used."""
        if self.night:
            raise Refused(f'EXOPIPE3_CONFORM_NOISE_NIGHT={self.night!r}: the frozen-lst mode judges every night of an LST; one '
                          f'night is the frozen mode\'s - REFUSING')
        if not self.copy or os.path.realpath(self.copy) == os.path.realpath(self.record):
            raise Refused(f'EXOPIPE3_CONFORM_NOISE_COPY={self.copy!r}: the frozen-lst mode needs the path the record is carried '
                          f'to, not the record {self.record} itself - REFUSING')
        self.data = record_bytes(self.record, self.md5, self.record_sha1)

    def by_night(self, fn):
        """P7: the module's exclusion test f(lst, band, date), asked for the NIGHT of the date (module docstring, THE
        EXCLUSION TEST)."""
        return lambda lst, band, date: fn(lst, band, night_of(date))

    def sun_limits(self, day, times):
        """P8: ``day`` {frame key: refusal words, or '' when admitted} with the words of the windows outside the Sun limits set;
        ``times`` {frame key: (DATE-OBS, DATE-END)}. A window partly outside is refused like one entirely outside: it was stacked
        from images that are outside."""
        if os.environ.get('P3_CADENCE', 'deep') != CADENCE:
            return
        keys = [k for k, v in day.items() if not v]
        words = _sun_limits().refusals([times[k][0] for k in keys], [times[k][1] for k in keys], PARTLY_OUTSIDE) if keys else []
        day.update({k: w for k, w in zip(keys, words) if w})
        print(f'CONFORM-SUN-LIMITS: {sum(map(bool, words))} of {len(keys)} window image(s) the daytime gate admits lie outside the '
              f'Sun limits - refused', flush=True)

    def removals(self, pct, stokes, band, parents, rms, beam, ra, dec, elev=None, **kw):
        """P6: production's pct.removals for one (LST, band, Stokes, window) group of the 10-minute table step, with the
        elevation band key clamped (module docstring, THE TABLE'S ELEVATION BAND KEY)."""
        import numpy as np
        self.key_calls += 1
        if elev is None or self.clamp is None or os.environ.get('P3_TABLE_ELEV', '1') != '1':
            return pct.removals(stokes, band, parents, rms, beam, ra, dec, elev=elev, **kw)
        lo, fl = self.clamp
        edge = lowest_edge(pct.ELEV_BANDS, fl)
        el = np.atleast_1d(np.asarray(elev, float))
        fin = np.isfinite(el)
        low = fin & (el < lo)
        if low.any():
            raise Refused(f'{int(low.sum())} row(s) of ({stokes}, {band}) with a formula elevation below {lo:g} deg (lowest '
                          f'{float(el[low].min()):.3f} deg) passed the exact {fl:g} deg floor: an inconsistency - exact '
                          f'minus formula is at most about 1.4 deg (a window mid-time at most 5 min from the formula\'s bin '
                          f'center is at most 1.00 deg of elevation, J2000 to date at most about 0.38 deg in 2026, growing '
                          f'about 0.01 deg per year; config catalog_sublst.PERTIE_FALLBACK_CLAMP_MIN_DEG; {CLAMP_RULE}) - '
                          f'REFUSING')
        m = fin & (el < edge)
        if not m.any():
            return pct.removals(stokes, band, parents, rms, beam, ra, dec, elev=elev, **kw)
        key = np.where(m, edge, el)
        ra_a = np.atleast_1d(np.asarray(ra, float))
        dec_a = np.atleast_1d(np.asarray(dec, float))
        # production's split of the rows by band (parent_curve_table.removals), recomputed on the clamped key, to give each
        # per-band call back its rows' own elevations
        lab = np.array(['all'] * len(key), dtype=object)
        for a_, b_ in pct.ELEV_BANDS:
            lab[(key >= a_) & (key < b_)] = 'el%g-%g' % (a_, b_)
        order = [np.where(lab == L)[0] for L in sorted(set(lab))]
        real, seen = pct.removals, []

        def per_band(*a, **k):
            i = len(seen)
            if k.get('_tab') is None or i >= len(order) or len(a) < 7 or 'elev' not in k:
                raise Refused(f'parent_curve_table.removals made a call the band-key clamp does not know (call {i + 1} of '
                              f'{len(order)}, _tab {"set" if k.get("_tab") is not None else "absent"}): re-port P6 of '
                              f'lib/catalog/wraps/conform_noise.py - REFUSING')
            idx = order[i]
            if not (_same(a[5], ra_a[idx]) and _same(a[6], dec_a[idx]) and _same(k['elev'], key[idx])):
                raise Refused(f'parent_curve_table.removals call {i + 1}: its rows are not production\'s band split of '
                              f'the clamped key: re-port P6 of lib/catalog/wraps/conform_noise.py - REFUSING')
            seen.append(idx)
            k['elev'] = el[idx]             # each row's own formula elevation (the pulsar test's systematic)
            out = real(*a, **k)
            if hasattr(per_band, 'n_nonfinite_parents'):
                real.n_nonfinite_parents = per_band.n_nonfinite_parents
            return out
        pct.removals = per_band
        try:
            cut, note = real(stokes, band, parents, rms, beam, ra, dec, elev=key, **kw)
        finally:
            pct.removals = real
        if len(seen) != len(order):
            raise Refused(f'parent_curve_table.removals made {len(seen)} per-band call(s), the band split has '
                          f'{len(order)}: re-port P6 of lib/catalog/wraps/conform_noise.py - REFUSING')
        for j in np.where(m)[0]:
            n = len(self.clamped)
            self.clamped.append(float(el[j]))
            if n < SHOW:
                print(f'CONFORM-KEY-CLAMP: {stokes} {band} RA {ra_a[j]:.4f} Dec {dec_a[j]:.4f}: formula elevation '
                      f'{el[j]:.3f} deg keyed as {edge:g} deg (band {lab[j]}); note {str(note[j])[:60]!r}', flush=True)
        return cut, note

    def clamp_summary(self):
        if self.clamp is None:
            return 'no band-key clamp (P3_TABLE_ELEV not 1 at the 10-minute cadence, or another cadence)'
        lo, fl = self.clamp
        c = self.clamped
        return (f'{len(c)} row(s) of {self.key_calls} 10-minute table call(s) keyed at the lowest band ([{lo:g}, {fl:g}) deg '
                f'formula elevation' + (f', {min(c):.3f}-{max(c):.3f} deg' if c else '') + f'; {CLAMP_RULE})')

    def medians(self, lists, np):
        """The module's `_RMS` after its own line: {key: float(np.nanmedian(values))} of ``lists`` (production's own
        expression), or the record's values (frozen)."""
        self.called += 1
        if self.called != 1:
            raise Refused('the table noise was computed twice in one run - REFUSING')
        own, counts = row_medians(lists, np)
        if self.mode == 'passthrough':
            self.summary = f'{len(own)} (LST, band, Stokes) computed; nothing recorded'
            return own
        if self.mode == 'record':
            self.pending = (own, counts)        # written by run() when the module has ended: a refused conformance leaves
            return own                          # the record of the last one that ended
        # A key the record lacks (no earlier night has a row of it, or none with a finite value) takes the night's OWN
        # median, which is what an LST-wide pass over this night would compute for it (Gregg 2026-11-14 "Fine.", ledger
        # R-GREGG-20261114-SPEEDUP-SIX-ANSWERS-OWN-MEDIAN-TENMIN-ROWS-PATCH-STOKESI-TESTSEND-PR59-PR60-PR68 item 1).
        missing = unrecorded(self.frozen, own)
        if missing and self.mode == 'frozen-lst':           # an all-nights rebuild: no fall-back to its own rows
            refuse_unrecorded(self.record, missing, own, counts)
        no_own = [k for k in missing if not (counts[k] > 0 and math.isfinite(own[k]) and own[k] > 0)]
        if no_own:
            raise Refused(f'{self.record}: no recorded noise for {len(no_own)} (LST, band, Stokes) of this run\'s rows, '
                          f'e.g. {no_own[:4]}, and the night\'s own rows give no finite positive median for it either '
                          f'(e.g. {own[no_own[0]]!r} Jy over {counts[no_own[0]]} finite rows) - the bright-parent table '
                          f'cannot judge the night by it - REFUSING')
        refuse_unusable(self.record, self.frozen, [k for k in own if k not in missing])
        for k in sorted(own):
            if k in missing:
                rn = self.frozen[k][0] if k in self.frozen else 0
                print(f'CONFORM-NOISE own {k[0]} {k[1]} {k[2]}: no recorded median ({rn} recorded rows); this run\'s '
                      f'own {counts[k]} rows give {own[k]!r} Jy (used)', flush=True)
                continue
            n, med = self.frozen[k]
            print(f'CONFORM-NOISE frozen {k[0]} {k[1]} {k[2]}: recorded median {med!r} Jy over {n} rows (used); this '
                  f'run\'s own {counts[k]} rows give {own[k]!r} Jy (not used)', flush=True)
        if self.mode == 'frozen-lst':
            idle = sorted(k for k in self.frozen if k not in own)
            self.summary = (f'{len(own)} (LST, band, Stokes) of this run, every night, read frozen from {self.record} (md5 '
                            f'{self.md5}; sha1 {self.record_sha1}; {len(self.frozen)} recorded'
                            + (f', no row of this run: {", ".join(" ".join(k) for k in idle)}' if idle else '')
                            + '), none computed from this run\'s rows')
            return {k: v[1] for k, v in self.frozen.items()}
        self.summary = (f'{len(own) - len(missing)} (LST, band, Stokes) of this run read frozen from {self.record} (sha1 '
                        f'{self.record_sha1}; {len(self.frozen)} recorded), {len(missing)} from the night\'s own rows'
                        + (f' ({", ".join(" ".join(k) for k in missing)}: none recorded)' if missing else ''))
        out = {k: v[1] for k, v in self.frozen.items()}     # every recorded key, as the LST-wide run held them
        out.update({k: own[k] for k in missing})            # and the night's own median where none was recorded
        return out

    # ---- the pulsar evidence (patches P2 - P5) ----------------------------------------------------------------------
    def _step(self, name):
        self.steps[name] += 1
        if self.steps[name] != 1 or (name == 'release' and self.steps['evidence'] != 1):
            raise Refused(f'the pulsar step ran out of order ({self.steps}): one loop over the pulsars, then the verdicts, '
                          f'is what the patches were written for - REFUSING')

    @staticmethod
    def _names(g, *names):
        miss = [n for n in names if n not in g]
        if miss:
            raise Refused(f'the conformance module holds no {", ".join(miss)} at its pulsar step - re-port lib/catalog/wraps/'
                          f'conform_noise.py - REFUSING')
        return [g[n] for n in names]

    def evidence(self, raw):
        """P2, before the module's loop over the pulsars. Frozen: every row of this run is the night's (else REFUSES), and
        the other nights' recorded rows are appended to the module's rows - after its unit vectors of the rows were built,
        so its own search for rows near a pulsar never returns one; `near` adds them, `release` removes them."""
        self._step('evidence')
        self.n0 = len(raw)
        if self.mode != 'frozen':
            return
        other = sorted({str(r.get('date', ''))[:10] for r in raw} - {self.night})
        if other:
            raise Refused(f'this run holds rows of {len(other)} other night(s), e.g. {other[:3]}: the frozen mode judges the '
                          f'rows of {self.night} alone (the night view of the search jobs) - REFUSING')
        ids = {r.get('cand_id') for r in raw}
        both = sorted(e['cand_id'] for e in self.ev_rows if e['cand_id'] in ids)
        if both:
            raise Refused(f'{self.evidence_path}: {len(both)} recorded row(s) of other nights carry a cand_id of this run, '
                          f'e.g. {both[:3]} - REFUSING')
        raw.extend(self.ev_rows)

    def pulsars(self, psr_rows):
        """P2, the loop's pulsars: the module's own (the pulsars this run's table notes name), and in the frozen mode also
        the pulsars only the other nights' notes name - the LST-wide run visits those too, and a detection of this night
        in the beam of one takes a verdict from it. The module's own dictionary is not changed."""
        if self.mode != 'frozen':
            return psr_rows
        out = dict(psr_rows)
        for name in sorted({e['note_pulsar'] for e in self.ev_rows if e['note_pulsar']} - set(out)):
            out[name] = []
        self.ev_named = len(out) - len(psr_rows)
        return out

    def near(self, pn, near, raw, g):
        """P3, a pulsar's detections as the module found them among this run's rows; frozen: joined by the other nights'
        recorded rows that pass the module's own tests (within their frame beam of this pulsar - separation by the module's
        own expression - their frame not daytime, their cell not excluded now). A pulsar with no detection of this night
        is left alone: its group would hold no row that takes a verdict."""
        if self.mode != 'frozen' or not len(near) or not self.ev_rows:
            return near
        psr, unit, np, f, is_excl = self._names(g, '_PSR_POS', '_unit', 'np', 'f', '_is_excl')
        pra, pdec = psr[pn]
        pu = unit(pra, pdec)
        cos15 = math.cos(math.radians(1.5))                 # the module's own first cut (every frame beam is < 1.5 deg)
        add = []
        for j in range(self.n0, len(raw)):
            e = raw[j]
            beam = e[MARK][0]
            if beam is None:
                continue                                    # the module's beam look-up refused the frame: never a neighbor
            dot = float(np.dot(pu, unit(f(e['ra']), f(e['dec']))))
            if not dot > cos15:
                continue
            if math.degrees(math.acos(max(-1.0, min(1.0, dot)))) > beam:
                continue
            if is_excl(e['lst'], e['band'], e['date']) or e['day']:
                continue
            add.append(j)
        if add:
            self.ev_lookups += 1
            self.ev_used.update(raw[j]['cand_id'] for j in add)
            print(f'CONFORM-NOISE evidence {pn}: {len(near)} detection(s) of {self.night} joined by {len(add)} recorded '
                  f'detection(s) of other nights', flush=True)
        return list(near) + add

    def sig(self, r, fn):
        """P4, the position error of a row of a pulsar's group: the module's own function, or an evidence row's recorded
        value. REFUSES an evidence row without one (the module refuses a row missing from its window-tie table)."""
        ev = r.get(MARK) if isinstance(r, dict) else None
        if ev is None:
            return fn(r)
        if ev[1] is None:
            raise Refused(f'{self.evidence_path}: {r["cand_id"]} joins a pulsar\'s group and holds no recorded position '
                          f'error (it had no window tie in the LST-wide run) - REFUSING')
        return ev[1]

    def release(self, raw, g):
        """P5, after the loop over the pulsars and before the verdicts are applied. Frozen: the appended rows leave (they
        hold no verdict: the module gives one only to a row its table step decided). Record: the rows to record are taken
        here, where the module's quantities stand (written by run() when the module has ended)."""
        self._step('release')
        if self.mode == 'frozen':
            del raw[self.n0:]
            return
        if len(raw) != self.n0:
            raise Refused(f'the module\'s rows changed inside the pulsar step ({self.n0} -> {len(raw)}) - REFUSING')
        if self.mode not in ('record', 'frozen-lst'):
            return
        psr, rawu, unit, np, f, gi, day, sig_row, psr_rows = self._names(
            g, '_PSR_POS', '_RAWU', '_unit', 'np', 'f', '_G', '_DAY', '_sig_row', '_psr_rows')
        if len(rawu) != len(raw):
            raise Refused(f'the module\'s unit vectors ({len(rawu)}) are not its rows\' ({len(raw)}) - REFUSING')
        cos15 = math.cos(math.radians(1.5))
        beams, inbeam = {}, set()

        def beam_of(i):
            if i not in beams:
                r = raw[i]
                try:
                    beams[i] = _num(gi.target_beam(r['lst'], r['band'], r['date'], r['stokes']))
                except Exception:                           # noqa: BLE001  (the module skips such a row the same way)
                    beams[i] = None
            return beams[i]
        for pn in psr:                                      # the module's own search, for EVERY pulsar: a later night's
            pra, pdec = psr[pn]                             # notes may name a pulsar this run's notes do not
            pu = unit(pra, pdec)
            for i in np.where(rawu @ pu > cos15)[0]:
                i = int(i)
                if i in inbeam:
                    continue
                bm = beam_of(i)
                if bm is None:
                    continue
                sep = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(pu, unit(f(raw[i]['ra']), f(raw[i]['dec']))))))))
                if sep <= bm:
                    inbeam.add(i)
        named = {}
        for name, idx in psr_rows.items():
            for i in idx:
                named.setdefault(int(i), name)
        rows = []
        for i in sorted(inbeam | set(named)):
            r = raw[i]
            bm = beam_of(i)
            sg = ''
            if i in inbeam:
                try:
                    v = _num(sig_row(r))
                    sg = repr(v) if v is not None else ''
                except Exception:                           # noqa: BLE001  (no window tie of the row: the module would refuse
                    sg = ''                                 # only if a group needed it; the frozen run refuses the same)
            rows.append([r['cand_id'], r['lst'], r['band'], r['stokes'], r['date'], r['ra'], r['dec'], r['snr'],
                         repr(bm) if bm is not None else '', day.get((r['stokes'], r['lst'], r['band'], r['date']), 'x'),
                         sg, named.get(i, '')])
        self.ev_pending = rows


def write_bytes(path, data):
    """``data`` as the file ``path``, atomically."""
    tmp = f'{path}.tmp.{os.getpid()}'
    with open(tmp, 'wb') as f:
        f.write(data)
    os.replace(tmp, path)


def run(module, args, mode, record=None, accepted=(), evidence=None, night=None, clamp=None, md5=None, copy=None):
    """Run the patched module as __main__ (its file name, its directory first on sys.path, sys.argv = [module] + args)."""
    module = os.path.abspath(module)
    with open(module) as f:
        src = f.read()
    sha1 = hashlib.sha1(src.encode()).hexdigest()
    norm = normalized_sha1(module, src)
    patched, names = patch(src)
    hook = Hook(mode, record, sha1, norm, accepted, evidence, night, clamp=clamp, md5=md5, copy=copy)
    mod = types.ModuleType('__main__')
    mod.__file__ = module
    mod.__dict__['__CONFORM_NOISE__'] = hook
    mod.__dict__['__builtins__'] = __builtins__
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [os.path.dirname(module)] + [p for p in sys.path if os.path.abspath(p or '.') != here]
    sys.argv = [module] + list(args)
    sys.modules['__main__'] = mod
    print(f'CONFORM-NOISE start: module {module} sha1 {sha1} (path-normalized {norm}); patch {",".join(names)}; mode '
          f'{mode}; record {record or "-"}; pulsar evidence {evidence or "-"}' + (f'; night {night}' if night else ''), flush=True)
    exec(compile(patched, module, 'exec'), mod.__dict__)
    if hook.called != 1:
        raise Refused(f'the module ended without computing the table noise ({hook.called} calls of the patched line): '
                      f'nothing was recorded or frozen - REFUSING')
    if hook.steps != {'evidence': 1, 'release': 1}:
        raise Refused(f'the module ended without its pulsar step ({hook.steps} calls of the patched lines): no evidence '
                      f'was recorded or read - REFUSING')
    if hook.pending is not None:
        if hook.ev_pending is None:
            raise Refused('the module ended without the rows of the pulsar-evidence record - REFUSING')
        write_evidence(evidence, hook.ev_pending, norm)
        write_record(record, hook.pending[0], hook.pending[1], norm)
        hook.summary = (f'{len(hook.pending[0])} (LST, band, Stokes) recorded in {record}; {len(hook.ev_pending)} detection(s) '
                        f'near ATNF pulsars recorded in {evidence}')
    if mode == 'frozen-lst':
        if hook.ev_pending is None or hook.data is None:
            raise Refused('the module ended without the rows of the pulsar-evidence record or without the recorded noise - '
                          'REFUSING')
        write_evidence(evidence, hook.ev_pending, norm)
        write_bytes(copy, hook.data)
        hook.summary += (f'; the record carried byte for byte to {copy}; pulsar evidence: {len(hook.ev_pending)} detection(s) '
                         f'near ATNF pulsars recorded in {evidence}')
    if mode == 'frozen':
        hook.summary += (f'; pulsar evidence: {len(hook.ev_rows)} recorded detection(s) of other nights in {evidence} (sha1 '
                         f'{hook.ev_sha1}), {len(hook.ev_used)} joined a group of {night} in {hook.ev_lookups} pulsar '
                         f'look-up(s); {hook.ev_named} pulsar(s) named only by other nights\' table notes')
    print(f'CONFORM-KEY-CLAMP done: {hook.clamp_summary()}', flush=True)
    print(f'CONFORM-NOISE done: module sha1 {sha1}; mode {mode}; {hook.summary}', flush=True)


def main(argv):
    if len(argv) < 3:
        sys.exit('usage: conform_noise.py <p3s2_conform.py> <run dir>  (env EXOPIPE3_CONFORM_NOISE_*)')
    try:
        run(argv[1], argv[2:], os.environ.get('EXOPIPE3_CONFORM_NOISE_MODE', ''),
            os.environ.get('EXOPIPE3_CONFORM_NOISE_RECORD') or None,
            accepted=os.environ.get('EXOPIPE3_CONFORM_NOISE_SHA1', '').split(','),
            evidence=os.environ.get('EXOPIPE3_CONFORM_NOISE_EVIDENCE') or None,
            night=os.environ.get('EXOPIPE3_CONFORM_NOISE_NIGHT') or None, clamp=os.environ.get(CLAMP_ENV),
            md5=os.environ.get('EXOPIPE3_CONFORM_NOISE_MD5') or None, copy=os.environ.get('EXOPIPE3_CONFORM_NOISE_COPY') or None)
    except Refused as e:
        print(f'CONFORM-NOISE REFUSING: {e}', flush=True)
        sys.exit(2)


if __name__ == '__main__':
    main(sys.argv)
