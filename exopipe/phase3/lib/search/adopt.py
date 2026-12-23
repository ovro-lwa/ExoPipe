"""Option B step 2, the adopt stage's reconstruction (R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED; plan/designs/
OPTION_B_DEEP_ADOPT_DESIGN_DRAFT_20261214.md (a), (b) and (d) step 2): the adoption overlay of a published deep attempt
searched under production's rules, rebuilt from the attempt's own records and the cell's products and accepted only when
the rebuild reproduces what the attempt recorded. The stage (deep_step.adopt_stage, `search --tier deep --stages adopt`)
writes it report only under --out, or at search_run.ADOPT_ROOT/<attempt name> under the allowance key ALLOW_KEY; the
content test `adoption` (lib/search/tests.py) recomputes every comparison from the archived attempt and the overlay.

WHAT THE OVERLAY HOLDS (design (b); deep_step.overlay_allowed lists the paths):
  search_rules.json  {"rules": "adopted", "version": "b02-3d"} (removal_rules.attempt_rules);
  adoption.json      the provenance (removal_rules.read_adoption): the archived attempt and its record files' sha1s, the
                     overlay (ADOPT_ROOT/<name>, also in a report-only copy, so the report is the overlay's bytes) and its
                     files' sha1s, the adopted nights (the archived frames' nights), the code's commit, a summary;
  reproduction.json  every comparison below with its counts, each population's median as searched and as recorded, the
                     nights of each population data_decisions excludes now (excluded_now: kept in it, listed), the beam
                     areas, and the nights data_decisions excludes now that still have a frame or catalog row (the
                     judge-again removes those rows: exclusion is absolute);
  transients/Run_<label>/frame_noise.csv     one row per archived frame (removal_rules.FRAME_NOISE_COLS): noise_jy = the
                     frame's IMGRMS; admitted = an image-ledger row of a night the search did not refuse from its Stokes'
                     search (skipped_nights); population = admitted, with a harvested gate-ledger
                     row, not admitted by the masters, recorded (recorded_nights); tblnoise_jy = the derivation statistic
                     over the population (an admitted night outside it: with its own rows, removal_rules.table_noise);
                     vsanmed_jy / vsanity_x on V rows when the V noise rule applied; attempt = the archived attempt's name;
  transients/Run_<label>/gate_population.csv the beam row (gate_population.backfill_attempt, recorded) and, for Stokes V,
                     the v_sanity row, basis 'backfill', attempt the archived attempt's first tag;
  transients/Run_<label>/table_pulsar_decisions.csv  the table decisions naming a pulsar over the gate-ledger finals, at
                     the recorded table noise, the frame's BMAJ, the pixel's sky position on the frame and its frame-mid
                     elevation (the engine's B-02 inputs) - written only with a decision, as the engine writes it;
  transients/Run_<label>/refusals/<cell>_datadecisions_excluded.csv  the cell's nights with an I product that data_decisions
                     excludes now and of which the attempt has no frame (lst, scope, date, attempt; deep_search's B-02
                     record), each row tagged with the archive's newest search tag, else its directory's tag
                     (refusal_row_tag; deep_step.lay_overlay checks it) - written only with a night.

THE REPRODUCTION GATE (design (a), "What the reproduction gate compares"; any miss refuses with its kind, KINDS):
  1 frames      every archived residual frame of the Stokes has one row; noise_jy = its IMGRMS card (header only, read
                unbuffered: never a memory map); the search_table_record.csv frame_rms_jy of its night within FRAME_RMS_TOL_JY
                of it (the record's 5 decimals);
  2 admission   admitted exactly when v_deep_images.csv has the night's row, each with a frame, and the search did not refuse
                the night from its Stokes' search (skipped_nights: such a row counts no candidate); the archived residual set is
                the beam gate's survivors (gate_population.backfill_attempt, 'membership');
  3 beam        backfill_attempt accepts: every night with an I product placed (one admitted after the search and never
                searched: set aside, listed), the inputs unchanged since the search (mtime and ctime), the residuals the
                survivors, the beam refusals reproduced (nights, ratios to 2 decimals, factor);
                its refusal kinds are kept (KINDS: 'ambiguous-population' - the way on is a one-cell re-search);
  4 V rule      (Stokes V) the V median rebuilt from the V frames' IMGRMS (positive finite, the masters' admitted nights
                left out; the engine's upper middle _vf[len // 2], none below SANITY_MIN_NIGHTS) reproduces every row of
                refusals/<cell>_sanity_V_excluded.csv - the same nights, each rms and median within V_SANITY_TOL_MJY (the
                rows' 0.1 mJy);
  5 table       the bright-source table at each search_table_record.csv row's recorded frame_rms_jy and beam_deg (the
                mid-hour elevation, gate_inputs' parents and phase centre: production's call) gives its verdict and note
                (at the recorded position, else within its 5-decimal rounding: table_verdict_misses),
                every row applied 0 (record only under production's rules; the engine writes the file only with rows -
                deep_search._append_locked - so an absent one is no verdict); the table noise is then computed, not
                reproduced (production never recorded it) and must be usable (removal_rules.table_noise_usable);
  6 archive     the sha1 of every archived record file (removal_rules.archived_records) is the same before and after.

THE POPULATION RULE (Gregg 2026-12-14, R-GREGG-20261214-FROZEN-STATISTICS-KEEP-NIGHTS-EXCLUDED-SINCE-AS-BUILT):
ADOPT_POPULATION_DROPS_EXCLUDED and recorded_nights, below.
"""
import csv
import io
import json
import os
import re

ALLOW_KEY = 'search:deep:adopt'       # the adopt stage's allowance key (cli.PERHOUR_BACKFILLS; config.writes_allowed).
                                      # Entered in paths.PRODUCTION_WRITES_ALLOWED (search_run.ADOPT_ROOT only) by option B
                                      # step 3 after its check (design (d))
STAGE = 'adopt'                       # --stages adopt (deep_step.run; runs alone)
FRAME_RMS_TOL_JY = 5e-6               # comparison 1: search_table_record.csv frame_rms_jy vs IMGRMS, "to that record's 5 decimals"
V_SANITY_TOL_MJY = 0.05 + 1e-9        # comparison 4: a sanity_V row writes the rms and the median to 0.1 mJy ('%.1f')
FRAME_THREADS = 4                     # parallel header reads of the archived frames (Lustre-bound; at most 6 heavy workers)
KINDS = ('record', 'frames', 'admission', 'unplaced', 'changed-since', 'membership', 'no-beam', 'ambiguous-population',
         'population-mismatch', 'below-minimum-with-refusals', 'population-thinned', 'v-noise-rule', 'table', 'table-noise',
         'archive-changed', 'content-test', 'written-once', 'allowance', 'jupiter-track')

# THE POPULATION AN OVERLAY RECORDS - ruled by Gregg 2026-12-14, ledger R-GREGG-20261214-FROZEN-STATISTICS-KEEP-NIGHTS-
# EXCLUDED-SINCE-AS-BUILT (design (d) "Step 0 result" and (e)). Verbatim: "2. Keep all 72 cells' statistics as built. Those
# nights are representative of conditions that we will see going forward." 78 units (39 cells x I, V) hold 2025-10-15 in
# the beam population their search judged by, and data_decisions excludes that night now. The overlay records each
# population AS SEARCHED (gate_population.csv, the V noise rule's median, the frame_noise.csv population), the nights
# excluded now included and listed in reproduction.json (excluded_now); such a night never enters a co-add, a search or a
# served product (the judge-again removes its frame and catalog rows). The reproduction gate compares against the
# populations as searched (always). True would leave the nights excluded now out and take each median again over the rest
# (reproduction.json keeps both medians either way).
ADOPT_POPULATION_DROPS_EXCLUDED = False


class Refused(RuntimeError):
    """The reconstruction refuses: ``kind`` (one of KINDS) and the words; ``report`` = what it had found."""
    def __init__(self, kind, why, report=None):
        super().__init__(why)
        self.kind, self.report = kind, dict(report or {})


def recorded_nights(nights, excluded):
    """The nights of a population as searched that the overlay records (ADOPT_POPULATION_DROPS_EXCLUDED; the one place the
    population rule is applied - beam, V noise rule and table populations alike). ``excluded(date)`` = data_decisions now."""
    if ADOPT_POPULATION_DROPS_EXCLUDED:
        return sorted(d for d in nights if not excluded(d))
    return sorted(nights)


def upper_middle(values):
    """The engine's median of a gate population: the upper middle element of the sorted values (deep_search _fin[len // 2],
    _vf[len // 2]); None without one."""
    v = sorted(values)
    return v[len(v) // 2] if v else None


def attempt_dir_tag(att):
    """The tag of an attempt directory <cell>_<S>_<YYYYmmddTHHMMSS>, or None."""
    m = re.search(r'_(\d{8}T\d{6})$', os.path.basename(att.rstrip('/')))
    return m.group(1) if m else None


def refusal_row_tag(refdir, cell, att):
    """The attempt tag an overlay refusal row carries: the archived attempt's newest search tag over its refusal files
    (gate_population.newest_search_tag - an append reads it as its base's tag and carries that tag's rows), else, with no
    refusal row in the archive, the archived directory's own tag (deep_step.lay_overlay checks exactly this)."""
    from exopipe.phase3.lib.search import gate_population as GP
    return GP.newest_search_tag(refdir, cell) or attempt_dir_tag(att)


class FrameSet:
    """The archived frames of one attempt and Stokes, by night: IMGRMS, BMAJ, the time block (DATE-OBS, DATE-END) and the
    celestial WCS (shared by frames with the same WCS cards) - each header read unbuffered, header blocks only
    (gate_population._header: never a memory map), in FRAME_THREADS threads. get(stokes, lst, scope, date) gives the
    record conform_check.table_decisions / sky / elevation read (or {'error'})."""
    def __init__(self, paths, threads=FRAME_THREADS):
        from concurrent.futures import ThreadPoolExecutor
        self.paths, self._w, self.f = dict(paths), {}, {}
        with ThreadPoolExecutor(max(1, int(threads))) as ex:
            for d, rec in ex.map(self._read, sorted(self.paths.items())):
                self.f[d] = rec

    def _read(self, item):
        from exopipe.phase3.lib.catalog import conform_check as CC
        from exopipe.phase3.lib.search import gate_population as GP
        d, p = item
        try:
            h = GP._header(p)
            rec = dict(path=p, imgrms=float(h['IMGRMS']) if h.get('IMGRMS') is not None else None, bmaj=float(h['BMAJ']),
                       times=(str(h['DATE-OBS']), str(h['DATE-END'])), cards=tuple((c, h.get(c)) for c in CC._WCS_CARDS))
            rec['_h'] = h
            return d, rec
        except Exception as e:                      # noqa: BLE001 - the frame's error, refused by the caller
            return d, dict(path=p, error=f'{type(e).__name__}: {e}')

    def wcs(self, d):
        rec = self.f[d]
        if 'wcs' not in rec and 'error' not in rec:
            try:
                if rec['cards'] not in self._w:
                    from astropy.wcs import WCS
                    w = WCS(rec['_h']).celestial
                    if w.naxis != 2:
                        raise ValueError(f'the celestial WCS has {w.naxis} axes')
                    self._w[rec['cards']] = w
                rec['wcs'] = self._w[rec['cards']]
            except Exception as e:                  # noqa: BLE001
                rec['error'] = f'WCS: {type(e).__name__}: {e}'
        return rec

    def get(self, stokes, lst, scope, date):
        return self.wcs(date) if date in self.f else dict(error='no archived frame')


def _rows(path):
    if not os.path.exists(path):
        return None
    with open(path, newline='') as fh:
        return list(csv.DictReader(fh))


def _headerless(path):
    if not os.path.exists(path):
        return []
    with open(path, newline='') as fh:
        return [r for r in csv.reader(fh) if r]


# The refusal records of the gates by which the engine skips a frame's search in one Stokes (deep_search.py skip_I_dates /
# skip_V_dates: the Stokes sanity gate, the per-Stokes search tier, the wideband member admission, the daytime gate); the frame
# is still made and still gets a v_deep_images.csv row - all counts 0 (deep_search.py, the 'if d in skip_*_dates' rows) - so an
# image-ledger row alone does not say a night was searched. (gate, the column holding the Stokes, or None: the file's Stokes)
SKIP_GATES = (('sanity_{s}', None), ('searchtier', 3), ('wbmember', 3), ('daytime', 3))


def skipped_nights(refdir, cell, stokes):
    """{night: [gate, ...]} of the nights the archived search refused from its ``stokes`` search (SKIP_GATES), from the rows of
    refdir/<cell>_<gate>_excluded.csv under the archive's newest search tag (gate_population.newest_search_tag: the
    attempt's current refusals); {} without a refusal row."""
    from exopipe.phase3.lib.search import gate_population as GP
    tag = GP.newest_search_tag(refdir, cell)
    out = {}
    for g, col in SKIP_GATES:
        g = g.format(s=stokes)
        for r in _headerless(os.path.join(refdir, f'{cell}_{g}_excluded.csv')):
            if r[0] + '_' + r[1] == cell and GP.refusal_tag(g, r) == tag and (col is None or r[col] == stokes):
                out.setdefault(r[2], []).append(g)
    return out


def _csv_bytes(cols, rows):
    s = io.StringIO()
    w = csv.writer(s)
    if cols:
        w.writerow(cols)
    w.writerows(rows)
    return s.getvalue().encode()


def archive_sha1(att):
    """{path relative to the attempt: sha1} of its record files (removal_rules.archived_records: what adoption.json checksums)."""
    from exopipe.phase3.lib.search import removal_rules as RR
    return {k: RR.file_sha1(p) for k, p in sorted(RR.archived_records(att).items())}


def i_product_nights(cell_dir, scope):
    """The nights of the cell's subtracted Stokes I products (<cell>/subtracted/<night>_I_sub_<scope>.fits) - the nights the
    engine starts its search from (deep_search: dates)."""
    sub = os.path.join(cell_dir, 'subtracted')
    rx = re.compile(r'^(\d{4}-\d\d-\d\d)_I_sub_' + re.escape(scope) + r'\.fits$')
    out = set()
    if os.path.isdir(sub):
        for e in os.scandir(sub):
            m = rx.match(e.name)
            if m:
                out.add(m.group(1))
    return out


def table_inputs():
    """(gate_inputs, parent_curve_table): production's parents and phase centre, and the bright-source table (the legacy
    path set first, as the catalog check's _deps)."""
    from exopipe.phase3.core import env as ENV
    ENV.legacy()
    import gate_inputs as G
    from exopipe.phase3.lib.search import parent_curve_table as PCT
    return G, PCT


POSITION_HALF_UNIT_DEG = 0.5e-5      # search_table_record.csv writes ra / dec to 5 decimals (deg)


def table_verdict_misses(str_rows, lst, scope, G, PCT, within=None):
    """Comparison 5: the rows of search_table_record.csv whose verdict or note the table does not give again at the row's
    recorded frame_rms_jy and beam_deg (mid-hour elevation, gate_inputs' parents and phase centre - production's deep call),
    as [(date, ra, dec, recorded verdict, verdict now, recorded note, note now)], one call per (night, noise, beam). The record
    rounds ra / dec to 5 decimals, so a row the recorded position misses is called again at the 8 corners and edges of its
    rounding cell (+-POSITION_HALF_UNIT_DEG; the elevation follows the position): it is reproduced when one of them gives its
    verdict AND note exactly (the separation in the note is written to 0.01 beam). ``within``: a list that receives each row
    reproduced only that way, (date, ra, dec, recorded note)."""
    import collections
    from exopipe.phase3.lib.search import removal_rules as RR
    groups = collections.defaultdict(list)
    for r in str_rows:
        groups[(r['stokes'], r['date'], r['frame_rms_jy'], r['beam_deg'])].append(r)
    out = []
    for (st, d, rms, beam), rs in sorted(groups.items()):
        ra = [float(r['ra']) for r in rs]
        de = [float(r['dec']) for r in rs]
        cut, note = PCT.removals(st, scope, G.parents(lst, scope), float(rms), float(beam), ra, de,
                                 elev=RR.mid_hour_elevations(lst, ra, de), phase_centre=G.phase_centre(lst, scope))
        for r, x, n in zip(rs, cut, note):
            v = str(int(bool(x)))
            if v == r['verdict'] and (n or '') == r['note']:
                continue
            h = POSITION_HALF_UNIT_DEG
            cra = [float(r['ra']) + a for a in (-h, 0.0, h) for b in (-h, 0.0, h) if a or b]
            cde = [float(r['dec']) + b for a in (-h, 0.0, h) for b in (-h, 0.0, h) if a or b]
            c2, n2 = PCT.removals(st, scope, G.parents(lst, scope), float(rms), float(beam), cra, cde,
                                  elev=RR.mid_hour_elevations(lst, cra, cde), phase_centre=G.phase_centre(lst, scope))
            if any(str(int(bool(x2))) == r['verdict'] and (m2 or '') == r['note'] for x2, m2 in zip(c2, n2)):
                if within is not None:
                    within.append((d, r['ra'], r['dec'], r['note'][:80]))
                continue
            out.append((d, r['ra'], r['dec'], r['verdict'], v, r['note'][:80], (n or '')[:80]))
    return out


def pulsar_decisions(finals, frames, noise, lst, scope, stokes, G, PCT, epoch, jtrack, function='formula'):
    """(rows, prefiltered). ``rows``: TABLE_PULSAR rows (removal_rules.TABLE_PULSAR_COLS) of the gate-ledger finals ``finals``
    (dict rows of one Stokes) that pass the engine's two B-02 prefilters - the table's decision for each at the engine's B-02
    inputs: the night's table noise (``noise`` {night: Jy}), the frame's BMAJ, the pixel's sky position on the frame to 5
    decimals (conform_check.sky), its band elevation at the frame's mid-time under ``epoch`` (conform_check.band_elevation, the
    formula) - kept when
    the note names an ATNF pulsar (removal_rules.names_pulsar), in the ledger's order; the table's band is the engine's
    (removal_rules.deep_table_key under ``epoch`` and ``function``). ``prefiltered``: [[night, pix_x, pix_y,
    reason]] of the finals the prefilters remove, in the ledger's order. The prefilters are the engine's, in its order
    (deep_search.py, Stokes I and V alike, before the table): the elevation floor at the frame's own mid-time
    (conform_check.elevation under ``function``, 'formula' or 'exact-altaz' - the overlay's recorded version key;
    removal_rules.elevation_reason: reason 'elevation'), then the master's Jupiter track ``jtrack``
    (removal_rules.jupiter_track_hit: reason 'jupiter-track:<night>'). A final either removes gets no table decision under
    b02. The archived attempts were searched under 'production' rules, where neither ran, so their finals hold rows below
    the floor (review of PR 242: 09h 32 MHz I 2025-01-01 at 24.68 deg and 23h 32 MHz I 2025-09-03 at 24.74 deg, both
    naming a pulsar). RuntimeError when a final's frame cannot give a position; removal_rules.TableKeyRefused (a RuntimeError)
    when a kept final's formula elevation is below what the lowest band takes."""
    from exopipe.phase3.lib.catalog import conform_check as CC
    from exopipe.phase3.lib.search import removal_rules as RR
    pos, el, floor, kept, pre = {}, {}, {}, [], []
    for r in finals:
        fr = frames.get(stokes, lst, scope, r['date'])
        if 'error' in fr:
            raise RuntimeError(f'{stokes} {r["date"]}: the frame gives no position ({fr["error"]})')
        pos[id(r)] = CC.sky(fr, r)
        elw = CC.elevation(lst, pos[id(r)][0], pos[id(r)][1], fr, epoch, function=function)   # the floor: (deg, words)
        floor[id(r)] = elw[0]
        el[id(r)] = CC.band_elevation(lst, pos[id(r)][0], pos[id(r)][1], fr, epoch)   # what keys the table's band: the formula
        px, py = int(float(r['pix_x'])), int(float(r['pix_y']))
        if RR.elevation_reason(*elw):
            pre.append([r['date'], px, py, 'elevation'])
            continue
        jth = RR.jupiter_track_hit(pos[id(r)][0], pos[id(r)][1], scope, jtrack) if jtrack else None
        if jth:
            pre.append([r['date'], px, py, f'jupiter-track:{jth}'])
            continue
        kept.append(r)
    keys = RR.deep_table_key([el[id(r)] for r in kept], [floor[id(r)] for r in kept], epoch, function)
    dec = CC.table_decisions(kept, frames, {(stokes, lst, scope, d): v for d, v in noise.items()}, pos, el, G, PCT,
                             key={id(r): k for r, k in zip(kept, keys)})
    out = []
    for r in kept:
        if id(r) not in dec:
            raise RuntimeError(f'{stokes} {r["date"]}: no table decision (no noise for the night)')
        cut, note = dec[id(r)]
        if RR.names_pulsar(note):
            out.append([lst, scope, stokes, r['date'], *pos[id(r)], int(float(r['pix_x'])), int(float(r['pix_y'])), int(bool(cut)),
                        note])
    return out, pre


def master_jupiter_track(lst, cell_dir):
    """(track, skipped): removal_rules.jupiter_track of the cell's master (<cell_dir>/coadd_final/weights.csv, its in_master
    nights), as the engine builds it; ``skipped`` = the nights (or 'every night') it has no position for."""
    from exopipe.phase3.lib.search import removal_rules as RR
    skipped = []
    return RR.jupiter_track(lst, os.path.join(cell_dir, 'coadd_final', 'weights.csv'), skipped=skipped), skipped


def reconstruct(att, cell, stokes, cell_dir, admitted, excluded, beam_area, adopt_root, code_commit, factor, min_nights,
                sanity_x, sanity_min, elev_epoch, G=None, PCT=None, elev_function='formula'):
    """The adoption overlay of the archived attempt ``att`` of (cell, Stokes): ({path relative to the overlay: bytes}, report)
    - every file of design (b), adoption.json last - or Refused(kind, why, report) on any miss of the reproduction gate (the
    module docstring). ``cell_dir`` = the cell's products (roots.csv); ``admitted`` = the masters' admitted nights of the cell
    (admitted.nights: {night: its admissions.csv row});
    ``excluded(date)`` = data_decisions now; ``beam_area(date)`` = wideband_admission.beam_area of the cell; ``adopt_root`` =
    search_run.ADOPT_ROOT (adoption.json records the overlay there); factor / min_nights = the beam gate's, sanity_x /
    sanity_min = the V noise rule's; ``elev_epoch`` = catalog_conform.DEEP_ELEV_EPOCH (the pulsar decisions' elevation),
    ``elev_function`` = catalog_conform.DEEP_ELEV_FUNCTION (the prefilter's floor function, recorded as
    reproduction.json pulsar_decisions.elevation - an overlay without it was prefiltered with the formula).
    The archived attempt is only read."""
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.search import deep_step as D, gate_population as GP, removal_rules as RR
    from exopipe.phase3.lib.search import tests as ST
    att = os.path.abspath(att)
    name = os.path.basename(att.rstrip('/'))
    lst, scope = cell.split('_', 1)
    rep = dict(archived_attempt=att, cell=cell, stokes=stokes, overlay=os.path.join(adopt_root, name),
               rules=dict(rules='adopted', version=RR.ADOPTED_VERSION),
               population_drops_excluded=ADOPT_POPULATION_DROPS_EXCLUDED,
               population_rule='R-GREGG-20261214-FROZEN-STATISTICS-KEEP-NIGHTS-EXCLUDED-SINCE-AS-BUILT '
                               '(adopt.ADOPT_POPULATION_DROPS_EXCLUDED): the nights data_decisions excludes now '
                               'are ' + ('left out of' if ADOPT_POPULATION_DROPS_EXCLUDED else 'kept in')
                               + ' the populations the overlay records; the reproduction compares the populations as searched')

    def no(kind, why):
        raise Refused(kind, f'{cell} {stokes}: {name}: {why}', rep)

    # (6, before) the archive's record files, and the attempt is a production one with nothing of an overlay in it
    runs = sorted(os.path.join(att, 'transients', x) for x in os.listdir(os.path.join(att, 'transients'))
                  if x.startswith('Run_')) if os.path.isdir(os.path.join(att, 'transients')) else []
    if len(runs) != 1:
        no('record', f'{len(runs)} transients/Run_* directories')
    rd = runs[0]
    label = os.path.basename(rd)[4:]
    rep['label'] = label
    try:
        have = RR.attempt_rules(att)
    except RuntimeError as e:
        no('record', str(e))
    if have != {'rules': 'production', 'version': None}:
        no('record', f'its own rules record {have} - an overlay adopts an archived production attempt only')
    there = sorted(r for r in D.overlay_allowed(label, cell) if os.path.lexists(os.path.join(att, r)))
    if there:
        no('record', f'the archived attempt already holds {there[:3]} of an overlay\'s files (a production attempt has none)')
    sha_before = archive_sha1(att)
    if not os.path.exists(os.path.join(rd, 'v_deep_images.csv')):         # a row for every frame the search made
        no('record', 'no v_deep_images.csv (the comparisons read it)')
    # v_deep_ledger.csv and search_table_record.csv are written only with rows (deep_search._append_locked): absent = none

    # (1) frames
    rdir, resid = GP.deep_resid_nights(att, rd, cell, stokes)
    if not resid:
        no('frames', f'no archived {GP.TENMIN_RESID[stokes]} frame in {rdir}: nothing to adopt')
    frames = FrameSet(resid)
    bad = sorted(f'{d}: {x["error"]}' for d, x in frames.f.items() if 'error' in x)
    bad += sorted(f'{d}: no IMGRMS card' for d, x in frames.f.items() if 'error' not in x and x['imgrms'] is None)
    if bad:
        no('frames', f'{len(bad)} archived frame(s) without a readable IMGRMS / BMAJ / time block: {bad[:3]}')
    noise = {d: x['imgrms'] for d, x in frames.f.items()}
    strp = os.path.join(rd, 'search_table_record.csv')
    cols, str_rows = ST._rows(strp) if os.path.exists(strp) else (list(ST.STR_COLS), [])
    if cols != ST.STR_COLS:
        no('record', f'search_table_record.csv: header {cols[:6]}... != STR_COLS')
    other = sorted({(r['lst'], r['scope'], r['stokes']) for r in str_rows} - {(lst, scope, stokes)})
    if other:
        no('record', f'search_table_record.csv holds rows of {other[:3]} (an attempt is one cell and Stokes)')
    noframe = sorted({r['date'] for r in str_rows} - set(resid))
    if noframe:
        no('frames', f'search_table_record.csv rows of night(s) {noframe[:4]} without an archived frame')
    dif = {}
    for r in str_rows:
        dif[r['date']] = max(dif.get(r['date'], 0.0), abs(float(r['frame_rms_jy']) - noise[r['date']]))
    far = sorted((d, x) for d, x in dif.items() if not x <= FRAME_RMS_TOL_JY)
    if far:
        no('frames', f'{len(far)} night(s) whose recorded table frame_rms_jy is not the frame\'s IMGRMS within '
                     f'{FRAME_RMS_TOL_JY:g} Jy: {[(d, round(x, 9)) for d, x in far[:3]]}')
    rep['frames'] = dict(n=len(resid), dir=rdir, table_record_nights=len(dif), table_record_rows=len(str_rows),
                         max_abs_frame_rms_minus_imgrms_jy=max(dif.values()) if dif else None)

    # (2) admission (membership: backfill_attempt, in (3))
    img = [r for r in _rows(os.path.join(rd, 'v_deep_images.csv'))
           if r['lst'] + '_' + r['scope'] == cell and r.get('stokes') == stokes]
    skip = skipped_nights(os.path.join(rd, 'refusals'), cell, stokes)
    zero = lambda r: all(r.get(c) in ('0', '') for c in ('n_ident5', 'n_after_morph', 'n_final', 'n_raw_floor'))
    adm_img = {r['date'] for r in img if r['date'] not in skip}             # the image-ledger nights the search searched
    nofr = sorted({r['date'] for r in img} - set(resid))
    if nofr:
        no('admission', f'image-ledger night(s) {nofr[:4]} without an archived frame')
    nz = sorted(r['date'] for r in img if r['date'] in skip and not zero(r))
    if nz:
        no('admission', f'night(s) {nz[:4]} refused from the {stokes} search ({[skip[d] for d in nz[:4]]}) with an image-ledger '
                        f'row that counts candidates (a skipped frame\'s row counts none)')
    led = [r for r in RR.read_ledger(rd) if r.get('lst') == lst and r.get('scope') == scope and r.get('stokes') == stokes]
    lnofr = sorted({r['date'] for r in led} - adm_img)
    if lnofr:
        no('admission', f'gate-ledger rows of night(s) {lnofr[:4]} without an image-ledger row of a searched night')
    by = RR.ledger_rms(led, lst, scope).get(stokes, {})
    madm = set(admitted)
    pop_s = sorted(d for d in adm_img if d not in madm and by.get(d))       # design (a) 2: admitted, with a harvested row
    pop_r = recorded_nights(pop_s, excluded)
    rep['admission'] = dict(admitted=len(adm_img), skipped={d: skip[d] for d in sorted(skip) if d in resid},
                            masters_admitted=sorted(madm & set(resid)),
                            harvested_rows=sum(len(v) for v in by.values()), population_as_searched=len(pop_s),
                            population_recorded=len(pop_r), dropped=sorted(set(pop_s) - set(pop_r)),
                            excluded_now=sorted(d for d in pop_s if excluded(d)))

    # (3) the beam gate: backfill_attempt (membership and change-time pinning included)
    r, brep = GP.backfill_attempt(att, cell, stokes, cell_dir, factor, min_nights, beam_area, admitted, excluded)
    rep['backfill'] = {k: v for k, v in brep.items() if k not in ('areas',)}
    if r is None:
        no(brep.get('kind') or 'population-mismatch', brep.get('refused', 'the backfill refused'))
    areas = {d: float(a) for d, a in brep['areas'].items()}
    bn = [x for x in r[8].split(';') if x]
    brn = recorded_nights(bn, excluded)
    bmed = upper_middle(areas[d] for d in brn) if len(brn) >= min_nights else None
    bout = 'applied' if bmed is not None else 'below-minimum'
    rep['beam'] = dict(n_as_searched=len(bn), median_as_searched=float(r[4]) if r[4] else None, outcome_as_searched=r[7],
                       n_recorded=len(brn), median_recorded=bmed, outcome_recorded=bout, dropped=sorted(set(bn) - set(brn)),
                       excluded_now=sorted(d for d in bn if excluded(d)),
                       refusals=sorted(brep.get('refused_now', [])), first_run=r[10], areas_deg2=areas)
    if bout != r[7]:
        no('population-thinned', f'the beam population recorded ({len(brn)} nights, the nights excluded now left out) gives '
                                 f'the outcome {bout}, the search\'s was {r[7]} ({len(bn)} nights)')
    rows_gp = [GP.row(lst, scope, 'beam', brn, bmed, factor, min_nights, bout, 'backfill', r[10])]

    # (4) the V noise rule
    vsanmed = None
    if stokes == 'V':
        vv = {d: v for d, v in noise.items() if v == v and v > 0 and d not in madm}
        vmed = upper_middle(vv.values()) if len(vv) >= sanity_min else None
        want = {d for d, v in noise.items() if vmed is not None and v > sanity_x * vmed}
        vrows = [x for x in _headerless(os.path.join(rd, 'refusals', f'{cell}_sanity_V_excluded.csv'))
                 if x[0] + '_' + x[1] == cell]
        got = {x[2] for x in vrows}
        off = [x[2] for x in vrows if x[2] in want and not (abs(float(x[3]) - noise[x[2]] * 1e3) <= V_SANITY_TOL_MJY
                                                             and abs(float(x[4]) - vmed * 1e3) <= V_SANITY_TOL_MJY)]
        rep['v_sanity'] = dict(n_as_searched=len(vv), median_as_searched=vmed, refusals_recorded=sorted(got),
                               refusals_rebuilt=sorted(want))
        if got != want or off:
            no('v-noise-rule', f'the V median rebuilt from the V frames\' IMGRMS ({len(vv)} nights, median '
                               f'{"-" if vmed is None else f"{vmed * 1e3:.1f} mJy"}) does not reproduce '
                               f'refusals/{cell}_sanity_V_excluded.csv (refused now {sorted(want)[:4]}, recorded '
                               f'{sorted(got)[:4]}; rms or median off by more than {V_SANITY_TOL_MJY:.2f} mJy: {off[:4]})')
        vrn = recorded_nights(vv, excluded)
        vsanmed = upper_middle(vv[d] for d in vrn) if len(vrn) >= sanity_min else None
        vout = 'applied' if vsanmed is not None else 'below-minimum'
        rep['v_sanity'].update(n_recorded=len(vrn), median_recorded=vsanmed, outcome_recorded=vout,
                               dropped=sorted(set(vv) - set(vrn)), excluded_now=sorted(d for d in vv if excluded(d)))
        if (vsanmed is None) != (vmed is None):
            no('population-thinned', f'the V noise rule\'s population recorded ({len(vrn)} nights) gives the outcome {vout}, '
                                     f'the search\'s was {"applied" if vmed is not None else "below-minimum"} ({len(vv)})')
        high = sorted(d for d in adm_img if vsanmed is not None and noise[d] > sanity_x * vsanmed)
        if high:
            no('population-thinned', f'admitted V frame(s) {high[:4]} above {sanity_x:g} x the recorded V median '
                                     f'{vsanmed * 1e3:.1f} mJy (the median as searched admitted them)')
        rows_gp.append(GP.row(lst, scope, 'v_sanity', vrn, vsanmed, sanity_x, sanity_min, vout, 'backfill', r[10]))

    # (5) the table: the recorded verdicts reproduced; the table noise computed
    if G is None or PCT is None:
        G, PCT = table_inputs()
    applied = sorted({r_['applied'] for r_ in str_rows} - {'0'})
    if applied:
        no('table', f'search_table_record.csv rows applied {applied} (production\'s deep table is record only: 0)')
    rnd = []
    miss = table_verdict_misses(str_rows, lst, scope, G, PCT, within=rnd)
    rep['table'] = dict(rows=len(str_rows), verdicts_reproduced=len(str_rows) - len(miss), cut=sum(x['verdict'] == '1'
                                                                                                    for x in str_rows),
                        reproduced_within_position_rounding=[list(x) for x in rnd])
    if miss:
        no('table', f'{len(miss)} of {len(str_rows)} search_table_record.csv rows whose verdict or note the table does not '
                    f'give again at their recorded inputs: {miss[:2]}')
    pv_s = [x for d in pop_s for x in by.get(d, ())]
    pv_r = [x for d in pop_r for x in by.get(d, ())]
    m_s, m_r = RR.median_rms(pv_s), RR.median_rms(pv_r)
    tbl = {d: (RR.median_rms(pv_r + list(by.get(d, ()))) if (d in adm_img and d not in pop_r) else m_r) for d in resid}
    rep['table'].update(tblnoise_as_searched_jy=m_s, rows_as_searched=len(pv_s), tblnoise_recorded_jy=m_r,
                        rows_recorded=len(pv_r))
    unus = sorted(d for d, x in tbl.items() if not RR.table_noise_usable(x))
    if unus:
        no('table-noise', f'no usable table noise (the derivation statistic over {len(pv_r)} harvested ledger rows of '
                          f'{len(pop_r)} population nights) for {len(unus)} frame(s), e.g. {unus[:3]}')
    fn_rows = RR.frame_noise_rows(lst, scope, sorted(resid), {stokes: noise}, {stokes: adm_img},
                                  {stokes: {'population': pop_r, 'night': tbl}}, vsanmed, name,
                                  sanity_x=sanity_x if vsanmed is not None else None)
    finals = [x for x in led if x.get('final') == '1']
    jtrack, jskip = master_jupiter_track(lst, cell_dir) if finals else ([], [])
    if jskip:
        no('jupiter-track', f'the master\'s Jupiter track has no position for {len(jskip)} co-added night(s): {jskip[:3]} - the '
                            f'B-02 prefilter of the pulsar decisions needs every one')
    try:
        tpd, tpre = pulsar_decisions(finals, frames, tbl, lst, scope, stokes, G, PCT, elev_epoch, jtrack, function=elev_function)
    except RR.TableKeyRefused as e:
        no('table', str(e))
    except RuntimeError as e:
        no('frames', str(e))
    rep['pulsar_decisions'] = dict(finals=len(finals), named=len(tpd), cut=sum(x[8] for x in tpd), elev_epoch=elev_epoch,
                                   prefiltered=tpre, jupiter_track_points=len(jtrack))
    if elev_function != 'formula':      # the version key: absent = the formula (every overlay written before 2026-12-19)
        rep['pulsar_decisions']['elevation'] = elev_function
        # the lowest formula elevation the 25-35 deg table judged for a row below it (removal_rules.deep_table_key; absent: none)
        rep['pulsar_decisions']['table_clamp_min_deg'] = CFG.catalog_conform.DEEP_TABLE_CLAMP_MIN_DEG

    # the datadecisions record, and the nights excluded now that still have a frame or catalog row
    refdir = os.path.join(rd, 'refusals')
    tag = refusal_row_tag(refdir, cell, att)
    ip = i_product_nights(cell_dir, scope)
    ddx = sorted(d for d in ip if excluded(d) and d not in resid)
    if ddx and not tag:
        no('record', f'no attempt tag for the datadecisions rows of {ddx[:3]} (no refusal row, no directory tag)')
    cat = _rows(os.path.join(rd, 'master_catalog.csv')) or []
    rep['datadecisions'] = dict(rows=len(ddx), nights=ddx, tag=tag, i_product_nights=len(ip))
    rep['excluded_now_with_rows'] = dict(
        frames=sorted(d for d in resid if excluded(d)),
        catalog=sorted({x['date'][:10] for x in cat if x.get('stokes') == stokes and excluded(x['date'][:10])}))

    # the files (adoption.json last: it lists the others' sha1s)
    rdr = os.path.join('transients', f'Run_{label}')
    files = {RR.RULES_RECORD: json.dumps(dict(rules='adopted', version=RR.ADOPTED_VERSION)).encode(),
             os.path.join(rdr, RR.FRAME_NOISE): _csv_bytes(RR.FRAME_NOISE_COLS, fn_rows),
             os.path.join(rdr, GP.FILE): _csv_bytes(GP.COLS, rows_gp)}
    if tpd:
        files[os.path.join(rdr, RR.TABLE_PULSAR)] = _csv_bytes(RR.TABLE_PULSAR_COLS, tpd)
    if ddx:
        files[os.path.join(rdr, 'refusals', f'{cell}_datadecisions_excluded.csv')] = _csv_bytes(
            None, [[lst, scope, d, tag] for d in ddx])

    # (6, after) the archive untouched
    sha_after = archive_sha1(att)
    if sha_after != sha_before:
        chg = sorted(k for k in set(sha_before) | set(sha_after) if sha_before.get(k) != sha_after.get(k))
        no('archive-changed', f'{len(chg)} archived record file(s) changed during the adoption: {chg[:3]}')
    rep['archive'] = dict(record_files=len(sha_before), unchanged=True)
    files[RR.REPRODUCTION_RECORD] = (json.dumps(rep, indent=1, sort_keys=True) + '\n').encode()
    import hashlib
    summary = dict(frames=len(resid), admitted=len(adm_img), population=len(pop_r), beam=bout, beam_median=bmed,
                   v_sanity=(rep['v_sanity']['outcome_recorded'] if stokes == 'V' else None), vsanmed_jy=vsanmed,
                   tblnoise_jy=m_r, table_rows=len(str_rows), pulsar_decisions=len(tpd), datadecisions=len(ddx),
                   population_drops_excluded=ADOPT_POPULATION_DROPS_EXCLUDED,
                   excluded_now_in_population=sorted(set().union(*(rep[k]['excluded_now'] for k in ('admission', 'beam', 'v_sanity')
                                                                   if k in rep))))
    files[RR.ADOPTION_RECORD] = (json.dumps(dict(
        archived_attempt=att, archived_sha1=sha_before, overlay=os.path.join(adopt_root, name),
        overlay_sha1={k: hashlib.sha1(v).hexdigest() for k, v in sorted(files.items())},
        adopted_nights={stokes: sorted(resid)}, code_commit=code_commit, reproduction=summary),
        indent=1, sort_keys=True) + '\n').encode()
    return files, rep


def write_files(root, files):
    """Write the overlay ``files`` ({relative path: bytes}) under the new directory ``root`` (it must not exist), each
    directory by placement.make_dirs and each file by placement.atomic (the group, mode and ACL its directory gives a
    product; the caller renames ``root`` into place whole, which keeps them)."""
    from exopipe.phase3.core import placement
    if os.path.lexists(root):
        raise FileExistsError(f'{root} exists (an overlay is written to a new temporary directory)')
    placement.make_dirs(root)
    for rel, b in sorted(files.items()):
        p = os.path.join(root, rel)
        placement.make_dirs(os.path.dirname(p))
        with placement.atomic(p) as tmp:
            with open(tmp, 'wb') as fh:
                fh.write(b)
