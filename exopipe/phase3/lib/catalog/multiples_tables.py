"""The deep tier's separate bright-source tables for sources detected more than once (catalog_grouping.MULTIPLES_TABLES).

The tables 'deep_<S>-multi_<band>[_el<lo>-<hi>]' of parent_curve_tables.json were measured on detections repeated in the same
band (Gregg 2026-09-06; installed 2026-10-08, "approved.", elevation bands "2. yes") and stay in force (Gregg 2026-12-25: "I
don't want them overturned without clear well defined rationale"). One catalog, no second chain:

  a detection the singles' table keeps stays;
  a detection the singles' table ALONE removes stays when (1) the multiples' table of its band, Stokes and elevation band keeps
  it and (2) its group of the grouping's multiples level holds MULTIPLE_MIN (LST hour, night) cells in ITS OWN band - the kind of
  repeat the tables were measured on; every other detection the singles' table removes stays removed.

Every other gate holds for such a detection: |S/N| >= catalog_fork.SNR_MIN (the Stokes I members at 5-7 sigma stay dropped,
Gregg 2026-10-27), the frame-level gates, the elevation floor, Jupiter's track, the row line (it comes first), the size / axis
rule (in Stokes V the limits of 2026-12-25, on an attempt searched before them as well), the pulsar stage's
verdicts. A detection the multiples' table keeps only by its pulsar exemption is not taken back: the pulsar stage has judged the
detections near pulsars, by groups, and left it removed.

Two steps, because the verdict needs the frames and the group needs the whole catalog:
  Pool     in the conform check (conform_check.check), where the frames, noise, parents and elevations of every detection are
           at hand: every detection the singles' table alone removes is judged by the multiples' table; those it keeps are
           written to POOL, as catalog rows (their own ID when the catalog held them, else <S>T_<lst>_<date>_<band>_<pixel>).
  settle   in the deep stage 'multiples' (deep_chain.st_multiples): the pool's rows with a partner in the same band, in
           another (LST hour, night) cell, within catalog_fork.MATCH_BEAMS beams (production's order: the partner first), are
           fitted, grouped with the catalog, and those whose group does not hold the repeat leave, until none leaves.
A night pass (one LST hour of one night) looks for the partner among its own detections and those that the catalogs of the
all-nights pass and of the nights appended before HOLD. It does not look among the detections those passes left out: two
detections of one source that the singles' table both removes, on two nights appended one after the other, find no partner and
WAIT for the next all-nights pass, which has both in its pool. The stage counts them (waiting) and the night's log prints it.
The catalog's column TABLE_COL names the table that judged each row, and RECORD lists every pool row with what became of it."""
import collections
import csv
import math
import os

import numpy as np

POOL = 'multiples_table_pool.csv'                 # the conform check's: the detections the multiples' table keeps
RECORD = 'multiples_table_record.csv'             # the stage's: every row of the pool, its outcome and words
TAG = 'T'                                         # <S>T_...: the ID of a detection the search's table removed
TIERS = ('deep',)                                 # the tiers that have multiples tables
POOL_COLS = ['singles_note', 'multiples_table', 'pool_source', 'pix_x', 'pix_y']
RECORD_COLS = ['cand_id', 'stokes', 'lst', 'date', 'band', 'ra', 'dec', 'snr', 'pool_source', 'multiples_table',
               'singles_note', 'outcome', 'round']
TABLE_COL = 'bright_table'                        # the catalog's column: SINGLES, or the multiples' table that kept the row
SINGLES = 'singles'
READMITTED = 'readmitted'                         # RECORD's outcomes
NO_PARTNER = 'no partner'
NO_REPEAT = 'no repeat in its group'


class TablesRefused(RuntimeError):
    """The multiples' tables cannot be applied as ruled."""


def _cfg():
    from exopipe.phase3.config import CFG
    return CFG


def active(cfg=None):
    """True when the deep tier's multiples are judged by their own tables: MULTIPLES_TABLES names 'deep' under the one rule
    (production's own fork applies them itself). REFUSES a tier without such tables."""
    g = (cfg or _cfg()).catalog_grouping
    t = tuple(g.MULTIPLES_TABLES)
    bad = [x for x in t if x not in TIERS]
    if bad:
        raise TablesRefused(f'catalog_grouping.MULTIPLES_TABLES names {bad}: only {TIERS} has bright-source tables for sources '
                            f'detected more than once - REFUSING')
    return 'deep' in t and g.MULTIPLES_RULE == 'one-rule'


def stokes_key(stokes):
    """The Stokes field of the multiples' table keys ('I-multi', 'V-multi')."""
    return f'{stokes}-multi'


def table_key(PCT, stokes, band, band_elev):
    """The key of the table parent_curve_table.removals judges a multiple by: its elevation band's, else the all-elevation one.
    REFUSES a band without one: a missing table removes nothing, and would keep every detection."""
    base = f'deep_{stokes_key(stokes)}_{band}'
    lab = PCT._bands([band_elev], 1)[0]
    if lab != 'all' and f'{base}_{lab}' in PCT.tables():
        return f'{base}_{lab}'
    if base not in PCT.tables():
        raise TablesRefused(f'no bright-source table {base} for sources detected more than once (parent_curve_tables.json): a '
                            f'missing table would keep every detection - REFUSING')
    return base


class Pool:
    """The detections the singles' table alone removes and the multiples' table keeps (module docstring)."""
    def __init__(self):
        self.items = []                           # (ledger row, its position, the singles' note, the multiples' table)
        self.n = collections.Counter()

    def judge(self, cand, singles, decide, key, pos, PCT, szr, vlim=None):
        """The ledger rows ``cand`` of one attempt, removed by the singles' table alone (``singles`` {id(row): (cut, note)}):
        ``decide``(rows) gives the multiples' decisions, ``key`` {id(row): the elevation of its table band}, ``pos`` {id(row):
        its sky position}, ``szr`` the attempts' size / axis rule, ``vlim`` the Stokes V limits when the check judges the attempt
        again by them (conform_check.check, rule 'size'). REFUSES a row those limits cannot judge."""
        from exopipe.phase3.lib.search import size_rule as SZ
        smin = _cfg().catalog_fork.SNR_MIN
        self.n['removed by the singles table'] += len(cand)
        rs = []
        for r in cand:
            if not abs(float(r['snr'])) >= smin[r['stokes']]:
                self.n['below the S/N minimum'] += 1
            elif _oversize(SZ, SZ.record_of(szr, r['stokes']), r) or (vlim is not None and _over_limits(SZ, vlim, r)):
                self.n['size or axis rule'] += 1
            else:
                rs.append(r)
        dec = decide(rs)
        for r in rs:
            if id(r) not in dec:                  # its frame or noise is missing: the check reports the row itself
                self.n['not judged'] += 1
                continue
            k = table_key(PCT, r['stokes'], r['scope'], key[id(r)])
            cut, note = dec[id(r)]
            if cut:
                self.n['removed by the multiples table'] += 1
            elif note:                            # inside a zone, exempted as a pulsar's: the pulsar stage has judged it
                self.n['kept only by a pulsar exemption'] += 1
            else:
                self.items.append((r, pos[id(r)], singles[id(r)][1], k))

    def rows(self, raw, backs, judged, cols, build):
        """The pool as catalog rows, in the catalog's columns plus POOL_COLS: the catalog row a final backs (``backs`` {id(ledger
        row): index of ``raw``}; one another rule removes too, by the judge-again's report ``judged``, is left out), else a row
        ``build``(ledger row, position) makes of the gate ledger."""
        rules = collections.defaultdict(set)
        for x in judged:
            rules[x['cand_id']].add(x['rule'])
        have = {_place(r, r['band']) for r in raw}
        out, seen = [], set()
        for led, pos, note, k in self.items:
            if led['final'] == '1':
                i = backs.get(id(led))
                if i is None:                     # a final without its catalog row: a finding of the check
                    continue
                r, src = dict(raw[i]), 'judge-again'
                if rules[r['cand_id']] != {'table'}:
                    self.n['removed by another rule too'] += 1
                    continue
            else:
                r, src = build(led, pos), 'search'
                if _place(r, r['band']) in have:
                    self.n['in the catalog already'] += 1
                    continue
            if r['cand_id'] in seen:              # a cell executed twice: one detection
                continue
            seen.add(r['cand_id'])
            r.update(singles_note=note, multiples_table=k, pool_source=src, pix_x=led['pix_x'], pix_y=led['pix_y'],
                     conform_note=f"detected more than once: kept by the bright-source table {k} (the singles' table: {note})")
            out.append(r)
        return out

    def words(self, rows):
        """The printed line of the pool."""
        n = collections.Counter(r['stokes'] for r in rows)
        return (f'the tables of sources detected more than once judged {self.n["removed by the singles table"]} detections only '
                f"the singles' table removes: they keep {len(rows)} (Stokes I {n['I']}, V {n['V']}) in {POOL}; left out: "
                + (', '.join(f'{k} {v}' for k, v in sorted(self.n.items()) if k != 'removed by the singles table') or 'none'))


def _oversize(SZ, rec, r):
    """The words of the size / axis rule ``rec`` against a ledger row by its own recorded verdict (the check's test of a final:
    size_rule.final_findings); [] under production's fixed steps (removal_rules.size_axis applies them to the pool's rows)."""
    return SZ.final_findings([dict(r, final='1')], full_band=rec['full_band_size']) if rec['rule'] == 'envelope' else []


def _over_limits(SZ, vlim, r):
    """True when a ledger row is over the configured Stokes V limits ``vlim`` by the values its search recorded, as the check
    judges a final of the same attempt (size_rule.judge_recorded)."""
    try:
        return bool(SZ.judge_recorded(vlim, r)['verdict'])
    except SZ.RuleRefusal as e:
        raise TablesRefused(f'{r["stokes"]} {r["lst"]} {r["scope"]} {r["date"]} pixel {r["pix_x"]}, {r["pix_y"]}, removed by the '
                            f"singles' table: {e}") from None


def _place(r, band):
    return (r['lst'], band, r['stokes'], r['date'], round(float(r['ra']), 4), round(float(r['dec']), 4))


# ---------------------------------------------------------------------------------------------------------------------
# the stage: the partner, then the group
# ---------------------------------------------------------------------------------------------------------------------

def _unit(ra, dec):
    ra, dec = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float))
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], -1)


def _peak(r):
    """The detection's peak position: peak_ra / peak_dec of a fitted row, else its catalog position."""
    return (float(r['peak_ra']), float(r['peak_dec'])) if r.get('peak_ra') and r.get('peak_dec') else (float(r['ra']), float(r['dec']))


def cell(r):
    """The (LST hour, night) cell of a detection: the unit MULTIPLE_MIN counts on the deep tier."""
    return r['lst'][:3], r['date'][:10]


def band_beams(paths):
    """{(Stokes, band): the median BMAJ (deg) of its search frames} of frame_beam_bmaj.csv files."""
    d = collections.defaultdict(list)
    for p in paths:
        for r in _read(p)[1]:
            if r['bmaj_deg'] not in ('', 'nan'):
                d[(r['stokes'], r['band'])].append(float(r['bmaj_deg']))
    return {k: float(np.median(v)) for k, v in d.items()}


def partnered(pool, catalog, beams, match_beams, own=True):
    """The IDs of the ``pool`` rows with another detection (of ``catalog`` or, with ``own``, the pool) of the same Stokes and
    band, in another (LST hour, night) cell, within ``match_beams`` x the band's beam ``beams`` {(Stokes, band): deg} - peak
    positions, either sign of Stokes V. REFUSES a band without a beam."""
    from scipy.spatial import cKDTree
    by = collections.defaultdict(list)
    for r in catalog:
        by[(r['stokes'], r['band'])].append(r)
    mine = collections.defaultdict(list)
    for r in pool:
        mine[(r['stokes'], r['band'])].append(r)
    out = set()
    for k, rs in mine.items():
        if k not in beams:
            raise TablesRefused(f'no beam of {k} in frame_beam_bmaj.csv - REFUSING')
        every = by[k] + (rs if own else [])
        if not every:
            continue
        tree = cKDTree(_unit(*zip(*[_peak(r) for r in every])))
        chord = 2 * math.sin(math.radians(match_beams * beams[k]) / 2)
        for r, near in zip(rs, tree.query_ball_point(_unit(*zip(*[_peak(r) for r in rs])), chord)):
            if any(cell(every[j]) != cell(r) for j in near):
                out.add(r['cand_id'])
    return out


def waiting(left, rows, earlier, beams, match_beams):
    """What a night pass cannot settle, as counts {Stokes: detections}: (of ``left``, this night's pool rows that stay out, those
    with a partner among the rows that the passes before left out; of those earlier rows, the ones with a partner in this
    night's rows ``rows`` or ``left``), or None when a catalog of ``earlier`` [(catalog, frame beams)] has no RECORD beside it.
    Only an all-nights pass judges the two together."""
    paths = [os.path.join(os.path.dirname(c), RECORD) for c, _b in earlier]
    if not all(os.path.exists(p) for p in paths):
        return None
    out = [r for p in paths for r in _read(p)[1] if r['outcome'] != READMITTED]
    ids = partnered(left, out, beams, match_beams, own=False), partnered(out, rows + left, beams, match_beams, own=False)
    return tuple(collections.Counter(r['stokes'] for r in rs if r['cand_id'] in x) for rs, x in zip((left, out), ids))


def repeats(table_rows, ids, minimum):
    """Of the detections ``ids``, those whose multiples-level group holds ``minimum`` or more cells in their own band
    (``table_rows``: the grouping's detections.csv rows)."""
    cells = collections.defaultdict(set)
    for r in table_rows:
        cells[(r['multiples_id'], r['band'])].add(cell(r))
    return {r['cand_id'] for r in table_rows if r['cand_id'] in ids and len(cells[(r['multiples_id'], r['band'])]) >= minimum}


def settle(catalog, pool, group, minimum):
    """(the pool rows that stay, {cand_id: the round it left in}, the rounds): ``pool`` joins ``catalog`` (rows of one Stokes);
    ``group``(rows) gives the grouping's rows of them; the pool rows whose group does not hold the repeat leave together, and
    the rest is grouped again, until none leaves (each round but the last removes a row, so it ends). The catalog's rows are
    never touched."""
    keep, left, n = list(pool), {}, 0
    while keep:
        n += 1
        ok = repeats(group(catalog + keep), {r['cand_id'] for r in keep}, minimum)
        gone = [r['cand_id'] for r in keep if r['cand_id'] not in ok]
        if not gone:
            break
        left.update(dict.fromkeys(gone, n))
        keep = [r for r in keep if r['cand_id'] in ok]
    return keep, left, n


def table_minimum(cfg=None):
    """The number of (LST hour, night) cells that make a deep multiple (MULTIPLE_MIN['deep']); REFUSES another unit."""
    unit, n = (cfg or _cfg()).catalog_grouping.MULTIPLE_MIN['deep']
    if unit != 'cells':
        raise TablesRefused(f"catalog_grouping.MULTIPLE_MIN['deep'] counts {unit!r}: the multiples' tables judge detections "
                            f"repeated in two or more (LST hour, night) cells ('cells') - REFUSING")
    return int(n)


def _read(path):
    with open(path, newline='') as fh:
        rd = csv.DictReader(fh)
        rows = list(rd)
        return list(rd.fieldnames or []), rows


def _write(path, cols, rows):
    from exopipe.phase3.core import placement
    with placement.atomic(path) as tmp, open(tmp, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(cols), extrasaction='ignore', restval='')
        w.writeheader()
        w.writerows(rows)
    return path


def grouping_of(stokes, beams_csv, scratch, state_dir, run_label, group_mode=None, new_state=False):
    """group(rows) for settle: design B of one Stokes on the state saved in ``state_dir`` - the grouping the group stage makes
    of the same rows - in memory: neither the state nor a product is written (``scratch``: the file the rows pass through)."""
    from exopipe.phase3.lib.catalog import grouping as G, grouping_stage as GS

    def group(rows):
        cols = list(dict.fromkeys(c for r in (rows[0], rows[-1]) for c in r))
        _write(scratch, cols, rows)
        try:
            st = G.GroupingState.load(state_dir, 'deep', stokes, new=new_state)
            det = GS.load_det('deep', stokes, scratch, beams_csv)
            res = G.group_catalog(det, 'deep', stokes, state=st, run_label=run_label, mode=group_mode)
        except (G.GroupingRefused, GS.StageRefusal) as e:
            raise TablesRefused(f'the grouping of Stokes {stokes}: {e}') from None
        return GS.tables(det, res, 'deep', stokes)[0]
    return group


def run_stage(src, pool_csv, beams_csv, out_dir, state_dir, fit, earlier=(), run_label='', group_mode=None, new_state=False,
              cfg=None, group_of=None):
    """The stage: the fitted catalog ``src`` and the pool's rows that belong -> <out_dir>/master_catalog.csv (the rows of
    ``src`` as they are, then those of the pool by ID; TABLE_COL names each row's table) and RECORD. ``fit``(in, out) writes
    the fitted positions of a table of rows; ``earlier`` [(catalog, frame beams)]: a night pass's all-nights catalog and the
    nights appended before (partners and group members; none of their rows is judged, and what they left out is only counted:
    waiting). Returns the counts."""
    cfg = cfg or _cfg()
    minimum = table_minimum(cfg)
    cols, rows = _read(src)
    if TABLE_COL in cols:
        raise TablesRefused(f'{src} carries {TABLE_COL} already: the stage reads the fitted catalog - REFUSING')
    pcols, pool = _read(pool_csv)
    miss = [c for c in cols if c not in pcols and not c.startswith('pos_') and c not in ('peak_ra', 'peak_dec')]
    if miss or [c for c in POOL_COLS if c not in pcols]:
        raise TablesRefused(f'{pool_csv} has other columns than the catalog {src} ({miss[:5]}) - REFUSING')
    seen = {r['cand_id'] for r in rows}
    twice = [r['cand_id'] for r in pool if r['cand_id'] in seen]
    if twice or len({r['cand_id'] for r in pool}) != len(pool):
        raise TablesRefused(f'{len(twice)} row(s) of {pool_csv} are in the catalog, or it names a row twice (e.g. {twice[:3]}) - '
                            f'REFUSING')
    before = [r for c, _b in earlier for r in _read(c)[1]]
    every_beam = [beams_csv] + [b for _c, b in earlier]
    beams = band_beams(every_beam)
    near = partnered(pool, before + rows, beams, cfg.catalog_fork.MATCH_BEAMS)
    cand = [r for r in pool if r['cand_id'] in near]
    outcome = {r['cand_id']: (NO_PARTNER, '') for r in pool if r['cand_id'] not in near}
    ccsv, fcsv = os.path.join(out_dir, 'candidates.csv'), os.path.join(out_dir, 'candidates_fitted.csv')
    _write(ccsv, pcols, cand)
    fitted = []
    if cand:
        fit(ccsv, fcsv)
        fitted = _read(fcsv)[1]
        if [r['cand_id'] for r in fitted] != [r['cand_id'] for r in cand]:
            raise TablesRefused(f'{fcsv} does not hold the rows of {ccsv} - REFUSING')
    scratch, allbeams = os.path.join(out_dir, 'group_input.csv'), os.path.join(out_dir, 'group_beams.csv')
    keep, rounds = [], {}
    if fitted:
        bcols, brows = _read(beams_csv)
        have = {(r['stokes'], r['lst'], r['band'], r['date']) for r in brows}
        for b in every_beam[1:]:                  # the frames of the earlier catalogs; this run's own row of a frame stands
            for r in _read(b)[1]:
                k = (r['stokes'], r['lst'], r['band'], r['date'])
                if k not in have:
                    have.add(k)
                    brows.append(r)
        _write(allbeams, bcols, brows)
    for S in sorted({r['stokes'] for r in fitted}):
        group = (group_of or grouping_of)(S, allbeams, scratch, state_dir, run_label, group_mode, new_state)
        stay, left, rounds[S] = settle([r for r in before + rows if r['stokes'] == S], [r for r in fitted if r['stokes'] == S],
                                       group, minimum)
        keep += stay
        outcome.update({c: (NO_REPEAT, n) for c, n in left.items()})
    outcome.update({r['cand_id']: (READMITTED, '') for r in keep})
    for p in (scratch, allbeams):
        if os.path.exists(p):
            os.remove(p)
    for r in rows:
        r[TABLE_COL] = SINGLES
    for r in keep:
        r[TABLE_COL] = r['multiples_table']
    _write(os.path.join(out_dir, 'master_catalog.csv'), cols + [TABLE_COL], rows + sorted(keep, key=lambda r: r['cand_id']))
    _write(os.path.join(out_dir, RECORD), RECORD_COLS,
           [dict(r, outcome=outcome[r['cand_id']][0], round=outcome[r['cand_id']][1]) for r in pool])
    n = {}
    for S in ('I', 'V'):
        x = collections.Counter(outcome[r['cand_id']][0] for r in pool if r['stokes'] == S)
        n[S] = dict(pool=sum(x.values()), no_partner=x[NO_PARTNER], no_repeat=x[NO_REPEAT], readmitted=x[READMITTED],
                    rounds=rounds.get(S, 0))
    if earlier:
        w = waiting([r for r in pool if outcome[r['cand_id']][0] != READMITTED], rows + keep, earlier, beams,
                    cfg.catalog_fork.MATCH_BEAMS)
        for S in n:
            n[S]['waiting'], n[S]['waiting_earlier'] = (None, None) if w is None else (x[S] for x in w)
    return n


def stage_words(n):
    """The printed line of the stage's counts."""
    return '; '.join(f"Stokes {S}: of {x['pool']} detections the multiples' tables keep, {x['readmitted']} joined the catalog, "
                     f"{x['no_partner']} have no partner, {x['no_repeat']} no repeat in their group ({x['rounds']} grouping(s))"
                     + ('' if 'waiting' not in x else
                        f'; how many wait for the next all-nights pass is not known (a catalog before has no {RECORD})'
                        if x['waiting'] is None else
                        f"; {x['waiting']} of this night's detections left out and {x['waiting_earlier']} left out before lie within a "
                        f"beam of each other or of this night's catalog and wait for the next all-nights pass")
                     for S, x in sorted(n.items()))


def failures(table, catalog, stokes, cfg=None):
    """[words] for the rows of ``catalog`` (one Stokes) the multiples' table keeps whose group in the grouping's detections
    table ``table`` does not hold the repeat: the group stage refuses them."""
    cols, rows = _read(catalog)
    if TABLE_COL not in cols:
        return []
    mine = {r['cand_id'] for r in rows if r['stokes'] == stokes and r[TABLE_COL] != SINGLES}
    if not mine:
        return []
    bad = sorted(mine - repeats(_read(table)[1], mine, table_minimum(cfg)))
    return [f"{len(bad)} detection(s) only the multiples' bright-source tables keep are in no group with their repeat, e.g. "
            f'{bad[:3]}'] if bad else []


def record_failures(path, src, pool_csv):
    """The content test of the stage's catalog ``path``, RECORD beside it, against its inputs: [words]."""
    cols, rows = _read(path)
    scols, srows = _read(src)
    pool = {r['cand_id']: r for r in _read(pool_csv)[1]}
    rec = _read(os.path.join(os.path.dirname(os.path.abspath(path)), RECORD))[1]
    msgs = []
    if cols != scols + [TABLE_COL]:
        return [f'the columns are not those of the fitted catalog and {TABLE_COL}']
    head, more = rows[:len(srows)], rows[len(srows):]
    if [{k: r[k] for k in scols} for r in head] != srows:
        msgs.append('the rows of the fitted catalog are not all there, unchanged and in their order')
    wrong = [r['cand_id'] for r in head if r[TABLE_COL] != SINGLES]
    if wrong:
        msgs.append(f"{len(wrong)} rows of the fitted catalog are not marked as the singles' table's, e.g. {wrong[:3]}")
    out = {r['cand_id']: r['outcome'] for r in rec}
    if set(out) != set(pool) or len(rec) != len(pool) or set(out.values()) - {READMITTED, NO_PARTNER, NO_REPEAT}:
        msgs.append(f'{RECORD} does not give each of the {len(pool)} pool rows one outcome')
    if sorted(r['cand_id'] for r in more) != sorted(c for c, o in out.items() if o == READMITTED):
        msgs.append(f'the {len(more)} rows that joined are not those {RECORD} names')
    smin = _cfg().catalog_fork.SNR_MIN
    for r in more:
        p = pool.get(r['cand_id'])
        if p is None:
            continue
        if r[TABLE_COL] != p['multiples_table'] or not r[TABLE_COL].startswith(f"deep_{stokes_key(r['stokes'])}_{r['band']}"):
            msgs.append(f"{r['cand_id']}: judged by {r[TABLE_COL]!r}, not by the multiples' table of its Stokes and band")
        if not abs(float(r['snr'])) >= smin[r['stokes']]:
            msgs.append(f"{r['cand_id']}: S/N {r['snr']} below the multiples' minimum {smin[r['stokes']]}")
        if not r.get('pos_kind') or abs(float(r['peak_ra']) - float(p['ra'])) > 5e-6 \
                or abs(float(r['peak_dec']) - float(p['dec'])) > 5e-6:
            msgs.append(f"{r['cand_id']}: no fitted position of the pool's detection")
    return msgs
