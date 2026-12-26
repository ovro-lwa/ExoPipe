"""The catalog step's GROUPING (refactor item F.3): design B (lib/catalog/grouping.py) wired into `exopipe3 catalog` before
every multiplicity-dependent gate, with ONE multiples rule on every tier.

RULINGS
  Gregg 2026-10-26, R-GREGG-20261026-GROUPING-DESIGN-B-APPROVED-IDENTITY-097-MULTIPLES-085-DEEPV-IDENTITY-ONLY-PREVIEW-THEN-REFACTOR
  (verbatim: "All three grouping decisions are recommended according to your recommendations."); the decision page he approved:
  design B "runs once on all detections (all bands, nights and LSTs), before every gate that depends on multiplicity";
  "Identities (one row per source on the pages) use the strict level, P >= 0.97"; "The multiples level decides which detections
  count as repeats and skip the singles gates"; "Multiples skip three gates: the sigma-stack singleton gate, the 7-8 sigma size
  gate for unpromoted singles, and the 7 sigma floor for unpromoted sources. Singles keep every gate."; "Your labels. They carry
  to the new identities by member detections, through the existing carry mechanism. Conflicts are flagged, never resolved
  silently."
  Gregg 2026-10-27, R-GREGG-20261027-HUB-BOTH-LISTENERS-MULTIPLES-CHAIN-FORCED-EVERY-TIER, verbatim: "Which ever approach is taken
  (e.g. dropping <7-sigma is fine), let's be consistent." - ONE multiples chain on the 10-minute and deep tiers.

CONFIG (catalog_grouping; production's values in parity/production_20261013.cfg, the code sites marked WAVE2 GROUPING)
  GROUPING        'design-b' | 'production'      MULTIPLES_RULE  'one-rule' | 'production'   (the two must agree: mode())
  REPEAT_RUNGS    'multiples-level' | 'production' (under the one rule: whether the builder's repeat rungs RPT / REP / XREP may
                  promote a single-window identity; ruled reading of the decision page: no - the multiples level decides repeats)

WHERE IT RUNS
  deep       stage 'group' of the deep chain (after 'select'; one unit '<label>.group.<S>' per Stokes): every detection of the
             fitted conformant catalogue (the select stage's input master_catalog.csv) of that Stokes, with the frames' beams
             (frame_beam_bmaj.csv); the state (stable IDs) at <run>/<STATE_SUBDIR>/. Then 'associate' runs the builder with the
             grouping (lib/catalog/wraps/builder_grouping.py) and 'fork' (production's multiples_fork.py) ends no-input.
  10-minute  `exopipe3 catalog --tier sublst --stages group --group-omission O [--lsts ...]` (one unit '<label>.group'):
             ONE tier-wide grouping of every LST (the state is the tier's, per Stokes - not one per LST): every detection of
             the published LST runs (their master_catalog.csv + pertie_detections.csv, concatenated) AFTER the deep
             omission, per Stokes, into catalog_grouping.SUBLST_DIR (or --out; the state beside it); --group-input DIR groups
             DIR/master_catalog.csv + DIR/pertie_detections.csv instead (e.g. a frozen cumulative), with the same omission.
             THE OMISSION (production's order, sublst_cumulative.sh:99-107: the decision table (:99), the merge with its drop
             (:101, sublst_cumulative.py + sublst_deep_omission_drop.filter_rows), then the master identity (:103-107), whose
             test M1, sublst_master_identity.py:19, requires the grouping to hold exactly the build's master_catalog.csv
             after the drop): O is the 10-minute omit stage's output (`exopipe3 catalog --tier sublst --stages omit --lsts
             ... --out O`, its deep_omission.csv; a file path names the table itself); every row in an OMIT (LST, band,
             night, Stokes) cell leaves the input exactly as production's drop removes it from master_catalog.csv and
             pertie_detections.csv (wraps/builder_grouping.Omission). The table's coverage record (deep_omission_cells.csv,
             written by the omit stage beside it: every cell the table decides) must hold the cell of every row grouped: a
             row of another cell (a night newer than the table, or detections other than the ones the table was computed
             on - the omit stage rates the detections grouped, --omit-lst-dir) REFUSES, naming the cells. The re-judging
             removals (tenmin_rejudge) take
             sources, member rows and pages only: production keeps their detections in the detection tables
             (sublst_deep_omission_drop.py:22-30, :180-183), so the grouping keeps them too. A missing, unreadable or
             incomplete table or coverage record, or a row of a cell the record does not hold, REFUSES (S-G28); the run
             records the table and its coverage record (paths and sha256, meta 'omission') and the rows dropped
             (grouping_input/omission_dropped.csv). Every LST's build stage
             then reads the grouping and DROPS the rows of the same OMIT cells from its builder input (the grouping does not
             hold them; wraps/builder_grouping.py, DEEP OMISSION) - any other selected row the grouping does not hold
             refuses (S-G18). THE ORDER for the all-nights pass: every LST's chain --until veto, the omit stage over all
             LSTs with --omit-lst-dir <LST>=<its catalog directory>, the group stage with --group-omission and --group-lst-dir
             <LST>=<its catalog directory> for every LST,
             then every LST's chain --from build (lib/catalog/incremental_sublst.FIRST_RUN). KNOWN LIMIT: a regroup can
             rename or merge identities of LSTs built before it; their published catalogs still carry the old names (the
             runner's start line records the grouping table's sha1) - the cumulative build does not yet refuse a mix of
             tables (report: what remains).
PRODUCTS (per Stokes S, directory grouping_<S>/ of the stage's output)
  detections.csv   one row per detection of the input (DET_COLS): its catalog fingerprint, identity and multiples-level IDs and
                   display names, the multiples group's multiplicity (10-minute windows / deep images) and multiple flag
  identities.csv   one row per identity (IDENT_COLS): its multiples-level link, counts, bands, best detection, name position
  multiples.csv    one row per multiples-level group (MULT_COLS): its identities, counts, multiplicity, multiple flag
  summary.json     the module's run summary + the inputs and the mode;   events.jsonl  this run's events (grouping.append_events)
  the state        <state dir>/grouping_<tier>_<S>_state.json (GroupingState; saved only after the products pass their content
                   tests) and <state dir>/grouping_<tier>_<S>_events.jsonl (every run's events, appended)
  Content tests (lib/catalog/tests_grouping.py): class grouping_table (detections.csv + its siblings) and grouping_state.
  THE KNOWN SOURCES (lib/catalog/known_source_windows.py; config catalog_grouping.KNOWN_SOURCES): run_group, whoever calls it, refuses
  a grouping that has the detections of a listed source in one window in two groups; summary.json 'known_sources' holds the record.
LABELS (carry_judgements): a journal of Gregg's judgements keyed by the OLD page ids is carried to the new identities by member
  detections: a new identity whose old judged pages all agree on (confidence, reason, reason 2) takes that judgement UNCHANGED
  (carried_* fields record from where); disagreement is a CONFLICT - reported, never carried; an old judgement that reaches no
  detection is reported. Output: judgements.jsonl (refuses to write over a non-empty journal) + carry_report.csv - the
  preview's mechanism (grouping_20261026/preview/build_preview.py carry_labels), generalised. A judgement under an id that is
  no page row of the old version (rows renamed since) is first placed on a page row of it (rows_at): the one that holds the
  detections of the row it was given on, else the one at its stored position.
"""
import collections
import csv
import glob
import hashlib
import json
import math
import os
import re
import shutil
import time

from exopipe.phase3.core import placement
from exopipe.phase3.lib.catalog import grouping as G

STAGE = 'group'
GROUPINGS = ('design-b', 'production')
RULES = ('one-rule', 'production')
RUNGS = ('multiples-level', 'production')
DETECTIONS, IDENTITIES, MULTIPLES, SUMMARY, EVENTS = ('detections.csv', 'identities.csv', 'multiples.csv', 'summary.json',
                                                      'events.jsonl')
DET_COLS = ('cand_id', 'stokes', 'band', 'lst', 'date', 'key', 'night', 'ra', 'dec', 'snr', 'identity_id', 'identity_name',
            'multiples_id', 'multiples_name', 'multiplicity', 'multiple')
IDENT_COLS = ('identity_id', 'identity_name', 'multiples_id', 'multiples_name', 'multiple', 'n_det', 'n_windows', 'n_nights',
              'n_lsts', 'bands', 'best_cand_id', 'best_snr', 'name_ra', 'name_dec')
MULT_COLS = ('multiples_id', 'multiples_name', 'multiple', 'multiplicity', 'n_identities', 'identity_ids', 'identity_names',
             'n_det', 'n_windows', 'n_nights', 'n_lsts')
# the builder's extra source columns under design B (lib/catalog/wraps/builder_grouping.py writes them; tests read them)
SOURCE_COLS = ('group_identity_id', 'multiples_id', 'multiples_name', 'multiple', 'multiples_multiplicity',
               'multiples_n_identities', 'multiples_identities')
# production's carry report (deep_carry_judgements.py) + the stable identity ID + how a judgement was placed (rows_at)
CARRY_COLS = ('new_source', 'new_identity_id', 'n_detections', 'old_sources', 'outcome', 'verdicts', 'position_row',
              'position_band', 'sep_arcmin', 'offset_sigma', 'offset_percentile', 'p_one_source', 'p_chance', 'row_detections',
              'position_test')
REAL_VERDICTS = ('real', 'probably-real', 'lean-real')         # Gregg's labels that a rebuild must not drop
# of a carried line of an in-place deep pass (serve/journals._corrections): the line of its own journal that it repeats or ends, from 1
COPIED_LINE = 'carried_from_line'
PARKED = '{} (no page row, line {})'  # the id of a label that has no page row while its own id names another source's row
SAME_DEG = 1.5e-5              # two stored coordinates (5 decimals of a degree) this near are one and the same
TIER_OF = {'deep': 'deep', 'sublst': '10min', '10min': '10min'}
csv.field_size_limit(1 << 30)


class StageRefusal(RuntimeError):
    """A grouping-stage gate refused (its text names the gate)."""


def _cfg():
    from exopipe.phase3.config import CFG
    return CFG


# =====================================================================================================================
# the mode (config)
# =====================================================================================================================

class Mode:
    def __init__(self, grouping, rule, rungs):
        self.grouping, self.rule, self.rungs = grouping, rule, rungs
        self.design_b = grouping == 'design-b'

    def as_dict(self):
        return dict(grouping=self.grouping, multiples_rule=self.rule, repeat_rungs=self.rungs)

    def __repr__(self):
        return f'Mode({self.grouping}, {self.rule}, {self.rungs})'


def mode(cfg=None):
    """The configured grouping mode; REFUSES an unknown value or a GROUPING / MULTIPLES_RULE pair that does not agree (design B's
    multiples level IS the one rule's multiplicity, and production's two chains have no meaning on design B's identities)."""
    g = (cfg or _cfg()).catalog_grouping
    grouping, rule, rungs = g.GROUPING, g.MULTIPLES_RULE, g.REPEAT_RUNGS
    if grouping not in GROUPINGS:
        raise StageRefusal(f'catalog_grouping.GROUPING = {grouping!r} is not one of {GROUPINGS} - REFUSING')
    if rule not in RULES:
        raise StageRefusal(f'catalog_grouping.MULTIPLES_RULE = {rule!r} is not one of {RULES} - REFUSING')
    if rungs not in RUNGS:
        raise StageRefusal(f'catalog_grouping.REPEAT_RUNGS = {rungs!r} is not one of {RUNGS} - REFUSING')
    if (grouping == 'production') != (rule == 'production'):
        raise StageRefusal(f'catalog_grouping.GROUPING = {grouping!r} with MULTIPLES_RULE = {rule!r}: the two must agree - the '
                           f"one rule's multiplicity IS design B's multiples level, and production's two multiples chains act on "
                           f"production's sources (set both to 'production', as the parity file does, or neither) - REFUSING")
    return Mode(grouping, rule, rungs)


def design_b(cfg=None):
    return mode(cfg).design_b


def group_dir(out, stokes):
    return os.path.join(out, f'grouping_{stokes}')


def sublst_dir(cfg=None):
    """catalog_grouping.SUBLST_DIR with {transients_root} = paths.TRANSIENTS_ROOT."""
    cfg = cfg or _cfg()
    return cfg.catalog_grouping.SUBLST_DIR.format(transients_root=cfg.paths.TRANSIENTS_ROOT)


# =====================================================================================================================
# inputs
# =====================================================================================================================

def load_det(tier, stokes, master_catalog, side):
    """det of one tier and Stokes (lib/catalog/grouping_inputs): 10-minute master_catalog.csv + pertie_detections.csv; deep
    master_catalog.csv + frame_beam_bmaj.csv. A missing input REFUSES."""
    from exopipe.phase3.lib.catalog import grouping_inputs as GI
    for p in (master_catalog, side):
        if not p or not os.path.exists(p):
            raise StageRefusal(f'grouping input {p} is missing - REFUSING')
    if tier == '10min':
        return GI.load_tenmin(master_catalog, side, stokes)
    if tier == 'deep':
        return GI.load_deep(master_catalog, side, stokes)
    raise StageRefusal(f'grouping: tier {tier!r} is not 10min or deep - REFUSING')


def stokes_rows(master_catalog, stokes):
    """[(cand_id, row)] of the Stokes' rows of a catalogue, in file order (the content test's independent read)."""
    with open(master_catalog, newline='') as f:
        return [(r['cand_id'], r) for r in csv.DictReader(f) if r.get('stokes') == stokes]


# =====================================================================================================================
# the products
# =====================================================================================================================

def _write_csv(path, cols, rows):
    # the directory's group and ACL, or the replaced file's (core/placement.py)
    with placement.atomic(path) as tmp, open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(cols))
        w.writeheader()
        w.writerows(rows)
    return path


def _date_of(key):
    return key.split('|', 1)[1] if '|' in key else ''


def tables(det, res, tier, stokes):
    """(detections rows, identities rows, multiples rows) of a GroupingResult res on det."""
    import numpy as np
    n = len(res.cand_id)
    snr = np.asarray(det['snr'], float)
    ra = det['ra_raw'] if 'ra_raw' in det else det['ra']
    de = det['dec_raw'] if 'dec_raw' in det else det['dec']
    keys = [str(k) for k in det['key']]
    nights = [str(x) for x in det['night']]
    lsts = [str(x) for x in det['lst']]
    bands = [str(x) for x in det['band']]
    ident = [str(x) for x in res.identity_id]
    mult = [str(x) for x in res.multiples_id]
    rows = []
    for j in range(n):
        rows.append(dict(cand_id=str(res.cand_id[j]), stokes=stokes, band=bands[j], lst=lsts[j], date=_date_of(keys[j]),
                         key=keys[j], night=nights[j], ra=repr(float(ra[j])), dec=repr(float(de[j])), snr=repr(float(snr[j])),
                         identity_id=ident[j], identity_name=res.names[ident[j]], multiples_id=mult[j],
                         multiples_name=res.names[mult[j]], multiplicity=int(res.multiplicity[j]), multiple=int(res.multiple[j])))
    mem = collections.defaultdict(list)
    for j, i in enumerate(ident):
        mem[i].append(j)
    mmem = collections.defaultdict(list)
    for j, m in enumerate(mult):
        mmem[m].append(j)
    seq = G._seq_of
    irows = []
    for i in sorted(mem, key=seq):
        js = mem[i]
        b = max(js, key=lambda j: (abs(snr[j]), -j))
        pr, pd = G.mean_position(det['ra'][js], det['dec'][js], det['C'][js], snr[js])
        m = mult[js[0]]
        irows.append(dict(identity_id=i, identity_name=res.names[i], multiples_id=m, multiples_name=res.names[m],
                          multiple=int(res.multiple[js[0]]), n_det=len(js), n_windows=len({keys[j] for j in js}),
                          n_nights=len({nights[j] for j in js}), n_lsts=len({lsts[j][:3] for j in js}),
                          bands='+'.join(sorted({bands[j] for j in js})), best_cand_id=str(res.cand_id[b]),
                          best_snr=repr(float(snr[b])), name_ra=repr(pr), name_dec=repr(pd)))
    mrows = []
    for m in sorted(mmem, key=seq):
        js = mmem[m]
        ids = sorted({ident[j] for j in js}, key=seq)
        mrows.append(dict(multiples_id=m, multiples_name=res.names[m], multiple=int(res.multiple[js[0]]),
                          multiplicity=int(res.multiplicity[js[0]]), n_identities=len(ids), identity_ids=';'.join(ids),
                          identity_names=';'.join(res.names[i] for i in ids), n_det=len(js),
                          n_windows=len({keys[j] for j in js}), n_nights=len({nights[j] for j in js}),
                          n_lsts=len({lsts[j][:3] for j in js})))
    return rows, irows, mrows


def write_products(det, res, tier, stokes, out_dir, inputs, mode_, d=None, known=None):
    """Write the products into directory d (default grouping_<S>/ under out_dir; run_group writes a temporary directory and
    renames it into place only after the content tests pass): the three tables, summary.json and this run's events. known: the
    record of the known-source test (known_source_windows.measure). Returns ({name: path}, summary)."""
    d = d or group_dir(out_dir, stokes)
    os.makedirs(d, exist_ok=True)
    rows, irows, mrows = tables(det, res, tier, stokes)
    paths = dict(detections=_write_csv(os.path.join(d, DETECTIONS), DET_COLS, rows),
                 identities=_write_csv(os.path.join(d, IDENTITIES), IDENT_COLS, irows),
                 multiples=_write_csv(os.path.join(d, MULTIPLES), MULT_COLS, mrows))
    ev = os.path.join(d, EVENTS)
    if os.path.exists(ev):
        os.remove(ev)
    G.append_events(ev, res)
    paths['events'] = ev
    summ = dict(res.summary, tier=tier, stokes=stokes, inputs=inputs, mode=mode_.as_dict(),
                counts=dict(detections=len(rows), identities=len(irows), multiples_groups=len(mrows),
                            multiples=sum(1 for r in mrows if r['multiple']),
                            identities_in_multiples=sum(1 for r in irows if r['multiple']),
                            detections_in_multiples=sum(1 for r in rows if r['multiple'])))
    if known is not None:
        summ['known_sources'] = known
        summ['counts']['known_source_windows'] = known['windows']
    p = os.path.join(d, SUMMARY)
    with placement.atomic(p) as tmp, open(tmp, 'w') as f:
        json.dump(summ, f, indent=1, sort_keys=True, default=str)
    paths['summary'] = p
    return paths, summ


def state_path(state_dir, tier, stokes):
    return G.GroupingState(tier, stokes).path(state_dir)


def history_path(state_dir, tier, stokes):
    return os.path.join(state_dir, f'grouping_{tier}_{stokes}_events.jsonl')


def _utc():
    return time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())


class _Lock:
    """An exclusive flock on ``path`` held for a with-block: a second holder REFUSES (StageRefusal, naming the holder written
    into the file) - two grouping runs never share a state (review 2026-11-04, F2). ``wait_s`` > 0: poll for up to that many
    seconds first (the per-hour 10-minute items, lib/catalog/incremental_sublst.night_lock); default 0, refuse at once.
    ``shared``: a shared flock (several holders at once, none beside an exclusive one: incremental_sublst.lst_lock)."""

    def __init__(self, path, what, wait_s=0, shared=False):
        self.path, self.what, self.fd, self.wait_s, self.shared = path, what, None, float(wait_s or 0), shared

    def __enter__(self):
        import fcntl
        import time
        os.makedirs(os.path.dirname(self.path) or '.', exist_ok=True)
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o664)
        t_end = time.time() + max(0.0, self.wait_s)
        while True:
            try:
                fcntl.flock(self.fd, (fcntl.LOCK_SH if self.shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
                break
            except (BlockingIOError, PermissionError):
                if time.time() < t_end:
                    time.sleep(min(10.0, max(0.1, t_end - time.time())))
                    continue
                try:
                    holder = os.pread(self.fd, 400, 0).decode('utf-8', 'replace').strip()
                except OSError:
                    holder = '?'
                os.close(self.fd)
                self.fd = None
                raise StageRefusal(f'{self.what}: the lock {self.path} is held by another grouping run ({holder or "holder unknown"})'
                                   + (f' after {self.wait_s:.0f} s of waiting' if self.wait_s else '')
                                   + ' - two runs never group one state at once - REFUSING') from None
        os.ftruncate(self.fd, 0)
        os.pwrite(self.fd, f'pid {os.getpid()} host {os.uname()[1]} since {_utc()}\n'.encode(), 0)
        return self

    def __exit__(self, *a):
        import fcntl
        if self.fd is not None:
            fcntl.flock(self.fd, fcntl.LOCK_UN)
            os.close(self.fd)
            self.fd = None


def state_lock_path(state_dir, tier, stokes):
    return os.path.join(state_dir, f'.grouping_{tier}_{stokes}.lock')


def run_group(det, tier, stokes, out_dir, state_dir, run_label, inputs, group_mode=None, new_state=False, check=None,
              reserved_names=None, partition=None):
    """Group det (one tier and Stokes) against the saved state and replace grouping_<S>/ only when every check passed
    (review 2026-11-04, F2): the products are written into a TEMPORARY directory beside it; ``check`` (a callable (paths) ->
    [failures]: the content tests) runs there, after the test on the known sources (known_source_windows; on every run); on a
    failure the directory is renamed grouping_<S>.refused_<UTC> (kept for inspection, never at the path the builds read) and
    nothing else changes; on a pass the state is saved (atomic) with its event history, then the previous grouping_<S>/ is
    moved to grouping_<S>.superseded_<UTC> and the new one renamed into place. The whole run holds an exclusive lock on the
    state (<state dir>/.grouping_<tier>_<S>.lock; a second run refuses).
    reserved_names: the display names no identity here may take (default: those of the tier's other Stokes in out_dir now,
    present_names; the cross-Stokes link, lib/catalog/stokes_link.py). A run that groups both Stokes passes naming_order's
    (THE NAMING RULE).
    partition: with group_mode 'audit', the directory whose saved state of this tier and Stokes gives the partition (the audit
    pass's replayed grouping, grouping.group_catalog); this directory's state still gives the IDs.
    Returns (paths, summary, result) with the final paths and the table's sha1 (paths['detections_sha1'])."""
    m = mode()
    if not m.design_b:
        raise StageRefusal('grouping stage under catalog_grouping.GROUPING = production - nothing to do (the caller ends no-input)')
    from exopipe.phase3.lib.catalog import known_source_windows as KW
    final = group_dir(out_dir, stokes)
    with _Lock(state_lock_path(state_dir, tier, stokes), f'grouping {tier} {stokes}'):
        try:
            st = G.GroupingState.load(state_dir, tier, stokes, new=new_state)
            part = G.GroupingState.load(partition, tier, stokes) if partition else None
        except G.GroupingRefused as e:
            raise StageRefusal(str(e)) from None
        try:
            res = G.group_catalog(det, tier, stokes, state=st, run_label=run_label, mode=group_mode,
                                  reserved_names=present_names(out_dir, other_stokes(stokes)) if reserved_names is None
                                  else reserved_names, partition=part)
            known = KW.measure(det, res.multiples_id, tier, stokes, res.summary['mode'], earlier={a[2][0] for a in st.assign.values()})
        except G.GroupingRefused as e:
            raise StageRefusal(str(e)) from None
        tmp = f'{final}.tmp.{os.getpid()}'
        if os.path.exists(tmp):
            shutil.rmtree(tmp)
        paths, summ = write_products(det, res, tier, stokes, out_dir, inputs, m, d=tmp, known=known)
        # the state this run hands on, written BESIDE the products first (the content test reads it), then saved
        paths['state_next'] = res.state.save(os.path.join(tmp, 'state_next'))
        prev = state_path(state_dir, tier, stokes)
        if os.path.exists(prev):
            os.makedirs(os.path.join(tmp, 'state_previous'), exist_ok=True)
            paths['state_previous'] = shutil.copy2(prev, os.path.join(tmp, 'state_previous'))
        bad = KW.failures(known) + (check(paths) if check is not None else [])
        if bad:
            kept = f'{final}.refused_{_utc()}'
            os.rename(tmp, kept)
            raise StageRefusal('grouping products failed their content tests: ' + '; '.join(bad[:6]) + f' - the state is '
                               f'NOT advanced and {final} is unchanged (the refused products: {kept}) - REFUSING')
        state_file = res.state.save(state_dir)
        hp = history_path(state_dir, tier, stokes)
        G.append_events(hp, res)
        if os.path.exists(final):
            os.rename(final, f'{final}.superseded_{_utc()}')
        os.rename(tmp, final)
    paths = {k: (final + v[len(tmp):] if isinstance(v, str) and v.startswith(tmp) else v) for k, v in paths.items()}
    paths.update(state=state_file, history=hp, detections_sha1=table_digest(paths['detections']))
    return paths, summ, res


def other_stokes(stokes):
    return {'I': 'V', 'V': 'I'}[stokes]


def naming_order(stokes):
    """(the Stokes in grouping order, {S: reserved_names for run_group}) of a run that groups ``stokes`` - THE NAMING RULE
    (a display name names one (Stokes, identity) of the tier; the cross-Stokes link, lib/catalog/stokes_link.py):
      both Stokes in one run   the names are decided from this run's groupings only: I is grouped first and reserves nothing
                               (I keeps its short names), then V reserves I's NEW names (run_group's default, present_names,
                               read after I's table is in place), so V takes the long form on a collision. Deterministic: an
                               unchanged dataset gives unchanged names run after run, in whatever order the Stokes were asked.
      one Stokes               it reserves the other Stokes' present names (run_group's default): after a run of both on the
                               same data that gives the same names, and a name is never held in both Stokes."""
    if {'I', 'V'} <= set(stokes):
        return sorted(stokes, key=lambda S: S != 'I'), {'I': frozenset()}
    return list(stokes), {}


def present_names(out_dir, stokes):
    """the identity display names of Stokes `stokes` in grouping_<S>/ under out_dir now (identities.csv; none: empty) - what
    the other Stokes' grouping must not reuse (display_names reserved)"""
    p = os.path.join(group_dir(out_dir, stokes), IDENTITIES)
    if not os.path.exists(p):
        return frozenset()
    with open(p, newline='') as f:
        return frozenset(r['identity_name'] for r in csv.DictReader(f))


def read_detections(path):
    """{cand_id: row} of a detections.csv (a refusal names a duplicate cand_id)."""
    out = {}
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            if r['cand_id'] in out:
                raise StageRefusal(f'{path}: cand_id {r["cand_id"]} twice - REFUSING')
            out[r['cand_id']] = r
    return out


def table_digest(path):
    import hashlib
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


# =====================================================================================================================
# the builder with the grouping (lib/catalog/wraps/builder_grouping.py): what a stage hands it
# =====================================================================================================================

WRAP_ENV = ('EXOPIPE3_GROUPING_MODE', 'EXOPIPE3_GROUPING_TABLE', 'EXOPIPE3_GROUPING_TIER', 'EXOPIPE3_GROUPING_RUNGS')


def builder_runner():
    """Path of the builder runner (self-contained: loaded by path in the child, whose `exopipe` can be production's)."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wraps', 'builder_grouping.py')


UNIT_LOCK = '.grouping.lock'              # the 10-minute unit's lock in its output (the shared state's) directory
AUDIT_SWITCH = '.audit_switch.json'       # stands while an audit pass replaces the grouping (audit_sublst._Audit.switch)


def refuse_in_audit_switch(grouping_dir):
    """Refuses while an audit pass's marker stands in the 10-minute grouping: the audit was cut off while it replaced it, so its
    tables, states and records may not belong together. The same audit command puts the grouping back first."""
    p = os.path.join(grouping_dir, AUDIT_SWITCH)
    if not os.path.exists(p):
        return
    with open(p) as f:
        m = json.load(f)
    raise StageRefusal(f'the audit {m["audit"]} was cut off while it replaced the grouping {grouping_dir} ({p}, {m["written"]}): '
                       f'run its command again first (with --until compare it only puts the grouping back)')


def _latest_group_record(grouping_dir, stokes):
    """(finished, record path, record) of the LATEST group unit record of grouping_dir that grouped Stokes ``stokes``."""
    recs = []
    for p in sorted(glob.glob(os.path.join(grouping_dir, '_records', 'catalog', '*.json'))):
        try:
            with open(p) as f:
                r = json.load(f)
        except (OSError, ValueError):
            continue
        meta = r.get('meta') or {}
        if meta.get('stage') == STAGE and stokes in (meta.get('stokes') or ()):
            recs.append((r.get('finished') or '', p, r))
    if not recs:
        raise StageRefusal(f'no record of a 10-minute grouping run of Stokes {stokes} under {grouping_dir}/_records/catalog - '
                           f'run `exopipe3 catalog --tier sublst --stages group` - REFUSING')
    return max(recs, key=lambda x: (x[0], x[1]))


def recorded_inputs(grouping_dir, stokes, with_table=False):
    """({LST: all-nights catalog directory}, [(LST, night catalog directory), ...]) the grouping the builds read was assembled
    from: the record recorded_table reads (same refusals: the latest run must be done and its table unchanged). A night's delta
    build (lib/catalog/tier_sublst._build_delta) takes its appended nights from here, so the builder is never handed other
    nights than the grouping was. with_table: also recorded_table's (table, sha1), from the SAME record (one read: a grouping
    run finishing in between cannot give the table of one run and the nights of another)."""
    rec = _latest_group_record(grouping_dir, stokes)
    tab = recorded_table(grouping_dir, stokes, _rec=rec)
    meta = rec[2].get('meta') or {}
    inp = meta.get('input')
    out = (dict(inp) if isinstance(inp, dict) else {}), [(L, D) for L, D in (meta.get('input_nights') or [])]
    return out + (tab,) if with_table else out


def recorded_table(grouping_dir, stokes, _rec=None):
    """(table path, sha1) of the 10-minute grouping the LST builds read (review 2026-11-04, F2): the group unit records of
    grouping_dir (<dir>/_records/catalog/*.json of stage 'group') that grouped Stokes ``stokes`` - the LATEST must be done and
    have recorded this table (grouping_<S>/detections.csv) with the sha1 it has now. A refused latest run, a table its run did
    not record, or a table changed since REFUSES (StageRefusal) - a build never reads a grouping no successful run made."""
    table = os.path.join(os.path.abspath(grouping_dir), f'grouping_{stokes}', DETECTIONS)
    fin, p, r = _rec or _latest_group_record(grouping_dir, stokes)   # _rec: recorded_inputs' one read of the record
    if r.get('status') != 'done':
        raise StageRefusal(f'the latest 10-minute grouping run of Stokes {stokes} ({os.path.basename(p)}, {fin}) ended '
                           f'{r.get("status")}: {(r.get("reason") or "")[:200]} - group again before building - REFUSING')
    t = ((r.get('meta') or {}).get('tables') or {}).get(stokes)
    if not t or os.path.abspath(t.get('path', '')) != table:
        raise StageRefusal(f'the latest grouping run ({os.path.basename(p)}) recorded no table of Stokes {stokes} at {table} - '
                           f'REFUSING')
    if not os.path.exists(table):
        raise StageRefusal(f'{table} is missing although {os.path.basename(p)} recorded it - REFUSING')
    sha = table_digest(table)
    if sha != t.get('sha1'):
        raise StageRefusal(f'{table} changed since its grouping run recorded it (sha1 {sha[:12]} vs {str(t.get("sha1"))[:12]}) - '
                           f'REFUSING')
    return table, sha


FROZEN_MODES = ('', 'record', 'delta', 'passthrough')     # the runner's EXOPIPE3_FROZEN_MODE (its FROZEN STATISTICS text)


def builder_env(table, tier, mode_=None, sha1=None, cfg=None, frozen='', frozen_record=None, frozen_touch='', removed_dirs=(),
                omission=None, size_rule=None, held=None):
    """The environment of the runner: the grouping table of the key's Stokes and its expected sha1 (the runner refuses a table
    that changed after the stage checked it), the tier, the repeat rungs, and the accepted builders (catalog_grouping.
    BUILDER_SHA1: path-normalized sha1s of the builders the patches were written for; review 2026-11-04, F7).
    frozen: the frozen-statistics mode of the per-hour delta build - '' (none), 'record' (an all-nights build writes
    builder_frozen.json), 'delta' (a night's build on the record ``frozen_record``), 'passthrough' (the check of the hooks).
    removed_dirs: the run directories whose removal tables (selection / ephemeris) the build's record reads
    (wraps/builder_grouping.removed_before_builder); empty = the directory of the build's input. The frozen names and
    EXOPIPE3_REMOVED_DIRS are ALWAYS set, so a value inherited from the caller's environment never reaches a build.
    omission: the Omission of the deep-omission decision table the grouping recorded (recorded_omission / grouping_omission;
    the 10-minute tier: the runner drops its OMIT cells from the builder input and refuses a 10-minute build without one) -
    its path, its sha256 and its coverage record's sha256; the three names are ALWAYS set, empty for none.
    size_rule: the size / axis rule record the attempts were searched under (size_rule.run_record; a record or delta build pins
    its rule, md5, version and Full-band test). held: a delta build's file of the earlier per-hour deltas' unserved detections
    (wraps/builder_grouping.HELD_ENV; ruling (1)). The sigma-stack threshold's source (catalog_incremental.SSTACK_SOURCE) is
    ALWAYS named: a record or delta build refuses a builder threshold that is not that file's (no fallback)."""
    if frozen not in FROZEN_MODES:
        raise StageRefusal(f'builder_env: frozen={frozen!r} is not one of {FROZEN_MODES} - REFUSING')
    if (frozen == 'delta') != bool(frozen_record):
        raise StageRefusal(f'builder_env: frozen={frozen!r} with frozen_record={frozen_record!r}: a delta build names the '
                           f'all-nights build\'s record, no other build does - REFUSING')
    m = mode_ or mode(cfg)
    g = (cfg or _cfg()).catalog_grouping
    env = {'EXOPIPE3_GROUPING_MODE': 'design-b', 'EXOPIPE3_GROUPING_TABLE': os.path.abspath(table),
           'EXOPIPE3_GROUPING_TIER': TIER_OF.get(tier, tier), 'EXOPIPE3_GROUPING_RUNGS': m.rungs,
           'EXOPIPE3_GROUPING_BUILDER_SHA1': ','.join(g.BUILDER_SHA1),
           'EXOPIPE3_GROUPING_PROVENANCE': '1',     # grouping_table.json beside the catalogues (the cumulative's one-table gate)
           'EXOPIPE3_FROZEN_MODE': frozen, 'EXOPIPE3_FROZEN_RECORD': os.path.abspath(frozen_record) if frozen_record else '',
           'EXOPIPE3_FROZEN_TOUCH': frozen_touch or '',
           'EXOPIPE3_FROZEN_BUILDER_SHA1': ','.join(g.FROZEN_BUILDER_SHA1),
           'EXOPIPE3_REMOVED_DIRS': os.pathsep.join(os.path.abspath(d) for d in removed_dirs),
           'EXOPIPE3_GROUPING_OMISSION': omission.path if omission is not None else '',
           'EXOPIPE3_GROUPING_OMISSION_SHA256': omission.sha256 if omission is not None else '',
           'EXOPIPE3_GROUPING_OMISSION_CELLS_SHA256': omission.cells_sha256 if omission is not None else '',
           'EXOPIPE3_SSTACK_SOURCE': (cfg or _cfg()).catalog_incremental.SSTACK_SOURCE,
           'EXOPIPE3_FROZEN_SIZE_RULE': (json.dumps({k: size_rule.get(k) for k in ('rule', 'md5', 'version', 'full_band_size')},
                                                    sort_keys=True) if size_rule else ''),
           'EXOPIPE3_FROZEN_HELD': os.path.abspath(held) if held else ''}
    if sha1:
        env['EXOPIPE3_GROUPING_TABLE_SHA1'] = sha1
    return env


def builder_line(text):
    """The runner's machine line ('GROUPING-BUILDER ...') from a log tail, or ''."""
    for ln in reversed((text or '').splitlines() if isinstance(text, str) else list(text or ())):
        if ln.startswith('GROUPING-BUILDER '):
            return ln
    return ''


def covers(table_path, selected_csv, omission=None):
    """[problems]: rows of the builder's input (a selected_<K>.csv) the grouping table does not hold, or holds with another
    fingerprint (band, LST, date, catalog ra / dec / S/N) - a stale grouping (the builder runner refuses the same).
    omission (an Omission, read once by the stage: recorded_omission / grouping_omission): rows of its OMIT cells are not
    problems - the runner drops them from the builder input (the grouping holds none of them); rows of cells the table does not
    decide are (S-G28, the cells named)."""
    T = read_detections(table_path)
    om = omission
    bad, unc = [], set()
    with open(selected_csv, newline='') as f:
        for r in csv.DictReader(f):
            if om is not None:
                try:
                    if om.omitted(r['cand_id'], r.get('stokes'), r.get('lst', '')):
                        continue
                except _bg().Uncovered as e:
                    unc.add(e.cell)
                    continue
                except _bg().Refused as e:
                    bad.append(f'S-G28 {e}')
                    break
            e = T.get(r['cand_id'])
            if e is None:
                bad.append(f'{r["cand_id"]}: not in the grouping')
            elif (e['band'], e['lst'], e['date']) != (r['band'], r['lst'], r['date']) or any(
                    float(e[k]) != float(r[k]) for k in ('ra', 'dec', 'snr')):
                bad.append(f'{r["cand_id"]}: grouped with another fingerprint')
            if len(bad) >= 20:
                break
    if unc:
        bad.insert(0, f'S-G28 {om.uncovered(unc, selected_csv)}')
    return bad


def omitted_in(selected_csv, cands, omission):
    """{cand_id}: the detections of ``cands`` whose row of the builder's input ``selected_csv`` lies in an OMIT cell of
    ``omission`` (the Omission the stage read once; the same test as covers: Omission.omitted on the row's cand_id, Stokes and
    LST) - the rows the runner drops from the builder input, which no catalog of the build can hold. A detection of ``cands``
    without a row in the input is not counted (the delta content test then finds it in no source); no omission: none. A row
    of ``cands`` whose cell the table does not decide, or whose cand_id names no cell, REFUSES (StageRefusal, S-G28)."""
    if omission is None:
        return set()
    want, out, unc = set(cands), set(), set()
    with open(selected_csv, newline='') as f:
        for r in csv.DictReader(f):
            if r['cand_id'] not in want:
                continue
            try:
                if omission.omitted(r['cand_id'], r.get('stokes'), r.get('lst', '')):
                    out.add(r['cand_id'])
            except _bg().Uncovered as e:
                unc.add(e.cell)
            except _bg().Refused as e:
                raise StageRefusal(f'S-G28 {e}')
    if unc:
        raise StageRefusal(f'S-G28 {omission.uncovered(unc, selected_csv)}')
    return out


# =====================================================================================================================
# the deep identity stage under design B (lib/catalog/deep_chain.st_identity, WAVE2 GROUPING)
# =====================================================================================================================
# Production's identity stage (exopipe_ops p3s3_identity.py) re-groups the per-tier survivors by single linkage across tiers AND
# Stokes and rewrites identity_id in place: under design B it would replace the ruled identities (the pages group their rows by
# identity_id - one review entry per identity - and the serve's deep judgement carry keys the new sources by it). Under design B
# the stage writes the same four columns from design B's grouping instead, per Stokes (design B groups every band, wideband and
# subband, of one Stokes): identity_id = the identity's display name (as the builder wrote it), identity_bands / identity_tiers /
# identity_n over the identity's survivors rows of the Stokes' tiers. No identity spans two Stokes (design B is per Stokes; the
# one-name-across-Stokes rule of R-CROSS-TIER-SINGLE-IDENTITY has no design-B counterpart yet - an open question; the pages'
# cross-tier / polarization links, by position, still show an I and a V identity of one source).

def _stokes_of_dir(d):
    k = os.path.basename(d).replace('source_catalogs_', '')
    return k.split('_')[0] if k[:1] in ('I', 'V') and '_' in k else None


def identity_writeback(tier_files, union_files, tables):
    """Write identity_id / identity_bands / identity_tiers / identity_n from design B into every per-tier survivors file
    (tier_files: source_catalogs_<S>_<t>/*_sources_survivors.csv) and the union copies (union_files: source_catalogs/, rows
    keyed by (stokes, source_id, band)). tables: {Stokes: grouping detections.csv}. A row whose identity_id is not the
    grouping's identity of its best detection, or a tier file of a Stokes without a table, REFUSES (the builds were not made
    with this grouping). Returns counts."""
    T = {S: read_detections(p) for S, p in tables.items()}
    per = collections.defaultdict(list)         # (S, identity name) -> [(tier, band)]
    rows_of, bad = {}, []
    for f in sorted(tier_files):
        d = os.path.dirname(f)
        S = _stokes_of_dir(d)
        if S not in T:
            raise StageRefusal(f'{f}: no design-B grouping of Stokes {S} - REFUSING')
        tier = os.path.basename(d).replace('source_catalogs_', '')
        cols, rr = None, []
        with open(f, newline='') as fh:
            rd = csv.DictReader(fh)
            cols, rr = list(rd.fieldnames or []), list(rd)
        rows_of[f] = (cols, rr, S, tier)
        for r in rr:
            e = T[S].get(r.get('best_cand_id', ''))
            if e is None or r.get('identity_id') != e['identity_name'] or r.get('source_id') != e['identity_name']:
                bad.append(f'{os.path.basename(d)}/{os.path.basename(f)} {r.get("source_id")}: identity_id '
                           f'{r.get("identity_id")!r}, the grouping names its best detection {r.get("best_cand_id")} '
                           f'{e["identity_name"] if e else "(not grouped)"!r}')
                continue
            per[(S, e['identity_name'])].append((tier, r['band']))
    if bad:
        raise StageRefusal(f'{len(bad)} survivors row(s) are not named by their design-B identity, e.g. {bad[:2]} - the builds '
                           f'were not made with this grouping - REFUSING')
    val = {k: ('+'.join(sorted({b for _, b in v})), '+'.join(sorted({t for t, _ in v})), str(len(v))) for k, v in per.items()}
    n_rows = 0
    for f, (cols, rr, S, tier) in rows_of.items():
        for c in ('identity_tiers', 'identity_n'):
            if c not in cols:
                cols.append(c)
        for r in rr:
            b_, t_, n_ = val[(S, r['identity_id'])]
            r.update(identity_bands=b_, identity_tiers=t_, identity_n=n_)
        if rr:
            _write_csv(f, cols, rr)
        n_rows += len(rr)
    n_union = 0
    for f in sorted(union_files):
        with open(f, newline='') as fh:
            rd = csv.DictReader(fh)
            cols, rr = list(rd.fieldnames or []), list(rd)
        if not rr:
            continue
        for c in ('identity_tiers', 'identity_n'):
            if c not in cols:
                cols.append(c)
        for r in rr:
            k = (r.get('stokes'), r.get('identity_id') or r.get('source_id'))
            if k not in val:
                raise StageRefusal(f'{f}: union row {r.get("stokes")} {r.get("source_id")} {r.get("band")} has no design-B '
                                   f'identity among the tier survivors - REFUSING')
            r.update(identity_bands=val[k][0], identity_tiers=val[k][1], identity_n=val[k][2])
        _write_csv(f, cols, rr)
        n_union += len(rr)
    return dict(tier_rows=n_rows, union_rows=n_union, identities={S: sum(1 for k in val if k[0] == S) for S in T},
                cross_tier={S: sum(1 for k, v in val.items() if k[0] == S and '+' in v[1]) for S in T})


def identity_failures(path, tables):
    """[failures] of a survivors file (per-tier or union) against design B: identity_id = the grouping's identity name of the
    row's best detection (and = source_id), identity_n >= 1, and every row of one identity with the same bands / tiers / n."""
    T = {S: read_detections(p) for S, p in tables.items()}
    d = os.path.dirname(os.path.abspath(path))
    union = os.path.basename(d) == 'source_catalogs'
    with open(path, newline='') as fh:
        rr = list(csv.DictReader(fh))
    bad, seen = [], {}
    for r in rr:
        S = r.get('stokes') if union else _stokes_of_dir(d)
        e = T.get(S, {}).get(r.get('best_cand_id', ''))
        if e is None or r.get('identity_id') != e['identity_name'] or r.get('source_id') != e['identity_name']:
            bad.append(f'{r.get("source_id")} {r.get("band")}: identity_id {r.get("identity_id")!r} is not the design-B identity')
            continue
        try:
            n = int(r.get('identity_n') or 0)
        except ValueError:
            n = 0
        if n < 1:
            bad.append(f'{r.get("source_id")}: identity_n {r.get("identity_n")!r}')
        k = (S, r['identity_id'])
        v = (r.get('identity_bands'), r.get('identity_tiers'), r.get('identity_n'))
        if seen.setdefault(k, v) != v:
            bad.append(f'{r.get("source_id")}: identity columns differ between its rows ({v} vs {seen[k]})')
    return bad


# =====================================================================================================================
# the one rule against today's outcome (a record: which detections the rule serves, rescues and drops)
# =====================================================================================================================

def builder_outcomes(cat_dirs, selected):
    """{cand_id: (outcome, source key, promotion)} of every row of the builder inputs ``selected`` (selected_<K>.csv paths),
    read from the builder's own files in ``cat_dirs`` (source_catalogs_<K>/): <band>_sigma_stack_singleton_removed.csv,
    <band>_source_members.csv (every source), <band>_sources_master.csv (|best| >= 5), <band>_sources_removed_gate78.csv.
    outcome: 'survivor' | 'sigma-stack singleton' | '7-8 sigma size/axis (source)' | 'source below 7 sigma, unpromoted' |
    'unaccounted'. The source key is (source_id, band, lst_cells) - one per build (a 10-minute cumulative concatenates LSTs)."""
    thr = 7.0
    rem, mem, master, g78 = set(), {}, {}, set()
    for d in cat_dirs:
        for p in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            fp = os.path.join(d, p)
            if p.endswith('_sigma_stack_singleton_removed.csv'):
                with open(fp, newline='') as f:
                    rem.update(r['cand_id'] for r in csv.DictReader(f))
            elif p.endswith('_source_members.csv'):
                with open(fp, newline='') as f:
                    for r in csv.DictReader(f):
                        lst = r['cand_id'].split('_')[1] if r['cand_id'].count('_') >= 3 else ''
                        mem[r['cand_id']] = (r['source_id'], r['band'], lst)
            elif p.endswith('_sources_master.csv'):
                with open(fp, newline='') as f:
                    for r in csv.DictReader(f):
                        for L in (r.get('lst_cells') or '').split('+'):
                            master[(r['source_id'], r['band'], L[:3])] = r
            elif p.endswith('_sources_removed_gate78.csv'):
                with open(fp, newline='') as f:
                    for r in csv.DictReader(f):
                        for L in (r.get('lst_cells') or '').split('+'):
                            g78.add((r['source_id'], r['band'], L[:3]))
    out = {}
    for sp in selected:
        with open(sp, newline='') as f:
            for r in csv.DictReader(f):
                c = r['cand_id']
                if c in rem:
                    out[c] = ('sigma-stack singleton', None, '')
                    continue
                k = mem.get(c)
                if k is None:
                    out[c] = ('unaccounted', None, '')
                    continue
                k = (k[0], k[1], (k[2] or r.get('lst', ''))[:3])
                if k in g78:
                    out[c] = ('7-8 sigma size/axis (source)', k, '')
                    continue
                s = master.get(k)
                if s is None:
                    out[c] = ('unaccounted', k, '')
                    continue
                prom = s.get('promotion', '') or ''
                ok = abs(float(s['best_snr'])) >= thr or bool(prom)
                out[c] = ('survivor' if ok else f'source below {thr:g} sigma, unpromoted', k, prom)
    return out


REPEAT_RUNG_NAMES = ('RPT', 'REP', 'XREP')


def one_rule_outcome(row, sel, outcome, prom, sstack_thr, stokes, rungs):
    """The one rule's verdict of one detection: (served 0/1, reason). row: its detections.csv row; sel: its builder-input row or
    None (removed before the builder); outcome / prom: production's builder outcome and its source's promotion."""
    if sel is None:
        return 0, 'not in the builder input (removed before the builder: selection / ephemeris)'
    if int(row['multiple']):
        if outcome == 'unaccounted':
            return 0, 'unaccounted by the builder'
        return 1, 'member of a multiple (the three multiplicity gates skipped)'
    if stokes == 'I' and sstack_thr is not None:
        try:
            ss = float(sel.get('sstack') or '')
        except ValueError:
            ss = None
        if ss is not None and abs(float(sel['snr'])) < sstack_thr * max(ss, 1.0):
            return 0, 'single: sigma-stack singleton test fails'
    if outcome == '7-8 sigma size/axis (source)':
        return 0, 'single: 7-8 sigma size/axis gate (its source)'
    if outcome == 'unaccounted':
        return 0, 'unaccounted by the builder'
    if outcome in ('survivor', 'sigma-stack singleton') or outcome.startswith('source below'):
        lab = [x for x in (prom or '').split('+') if x]
        if rungs == 'multiples-level':
            lab = [x for x in lab if x.split(':')[0] not in REPEAT_RUNG_NAMES]
        return None, '+'.join(lab)          # the floor is judged per identity by the caller
    return 0, outcome


def one_rule_record(table_path, cat_dirs, selected, stokes, sstack_thr=7.0, rungs='multiples-level', thr=7.0):
    """A RECORD of the one rule against TODAY'S builder outcome (production's grouping and gates), per detection of the
    grouping: rows (cand_id, identity, multiples, multiple, today's outcome, the rule's verdict) and counts - served today and
    under the rule, rescued (in a multiple, removed today by a multiplicity gate), dropped (served today, a single the rule
    removes: the sigma-stack test, the identity floor with the repeat rungs following the multiples level). The single-window
    identity's floor: its best |S/N| among its members that pass the sigma-stack test >= thr, or a non-repeat rung of a member's
    source. An estimate on production's sources (the builder with the grouping forms identity rows; this table compares
    outcomes, it is not the catalogue)."""
    T = read_detections(table_path)
    sel = {}
    for sp in selected:
        with open(sp, newline='') as f:
            for r in csv.DictReader(f):
                sel[r['cand_id']] = r
    out = builder_outcomes(cat_dirs, selected)
    pending = collections.defaultdict(list)
    verdict = {}
    for c, r in T.items():
        o, _, prom = out.get(c, ('not in the builder input', None, ''))
        s = sel.get(c)
        v, why = one_rule_outcome(r, s, o, prom, sstack_thr, stokes, rungs)
        if v is None:
            pending[r['identity_id']].append((c, why))
        else:
            verdict[c] = (v, why)
    for i, items in pending.items():
        best = max(abs(float(sel[c]['snr'])) for c, _ in items)
        rungs_ = sorted({x for _, w in items for x in w.split('+') if x})
        ok = best >= thr or bool(rungs_)
        for c, _ in items:
            verdict[c] = (1, f'single: identity floor passes ({"|S/N| %.2f" % best if best >= thr else "+".join(rungs_)})') if ok \
                else (0, f'single: identity below {thr:g} sigma, unpromoted (repeat rungs follow the multiples level)'
                      if rungs == 'multiples-level' else f'single: identity below {thr:g} sigma, unpromoted')
    rows, cnt = [], collections.Counter()
    for c, r in T.items():
        o = out.get(c, ('not in the builder input', None, ''))[0]
        today = int(o == 'survivor')
        v, why = verdict[c]
        rows.append(dict(cand_id=c, identity_id=r['identity_id'], identity_name=r['identity_name'],
                         multiples_id=r['multiples_id'], multiple=r['multiple'], today=o, served_today=today, served_rule=v,
                         rule=why))
        cnt['served_today'] += today
        cnt['served_rule'] += v
        if v and not today:
            cnt['rescued'] += 1
            cnt[f'rescued: {o}'] += 1
        if today and not v:
            cnt['dropped'] += 1
            cnt[f'dropped: {why}'] += 1
    ids_today = {r['identity_id'] for r in rows if r['served_today']}
    ids_rule = {r['identity_id'] for r in rows if r['served_rule']}
    mult_rule = {r['multiples_id'] for r in rows if r['served_rule'] and int(r['multiple'])}
    cnt['identities_with_a_served_detection_today'] = len(ids_today)
    cnt['identities_with_a_served_detection_rule'] = len(ids_rule)
    cnt['multiples_with_a_served_detection_rule'] = len(mult_rule)
    return rows, dict(cnt)


# =====================================================================================================================
# labels: carry Gregg's judgements to the new identities by member detections
# =====================================================================================================================

def read_journal(path, lines=None):
    """{source_id: the latest 'classify' record of scope 'source'} of a judgements.jsonl (a 'retract' removes it) - the
    journal's semantics (the review server's; serve/journals.latest_carry); ``lines`` (a list of text lines) instead of the
    file."""
    J = {}
    for line in (lines if lines is not None else open(path)):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get('action') == 'retract':
            J.pop(r.get('source_id'), None)
        elif r.get('scope', 'source') == 'source' and r.get('action') == 'classify':
            J[r['source_id']] = r
    return J


def _lst_of(cand_id):
    """the LST of a production cand_id ('<S><n>_<LST>_<date>_<band>_<seq>'), else ''"""
    parts = str(cand_id).split('_')
    return parts[1] if len(parts) >= 4 and len(parts[1]) == 3 and parts[1].endswith('h') else ''


def _survivor_rows(d):
    """{(source_id, band): row} of the survivors files of a catalogue directory"""
    rows = {}
    for p in sorted(os.listdir(d)) if os.path.isdir(d) else ():
        if p.endswith('_sources_survivors.csv') and not p.startswith('ALL_'):
            with open(os.path.join(d, p), newline='') as f:
                for r in csv.DictReader(f):
                    rows[(r['source_id'], r['band'])] = r
    return rows


def _page_id(r):
    """the page row of a survivors row: its identity_id, else its source_id"""
    return (r.get('identity_id') or '').strip() or r['source_id']


def _member_dets(d, with_identity=False):
    """[(page id, detection)] of a catalogue directory: every member of a survivors row (page id = identity_id, else
    source_id); a detection = dict(cand_id, band, lst, date, ra, dec) (+ name, id: the row's source_id and group_identity_id)"""
    if not os.path.isdir(d):
        return []
    rows = _survivor_rows(d)
    out = []
    for p in sorted(os.listdir(d)):
        if p.endswith('_source_members.csv'):
            with open(os.path.join(d, p), newline='') as f:
                for m in csv.DictReader(f):
                    r = rows.get((m['source_id'], m.get('band') or p.split('_')[0]))
                    if r is None:
                        continue
                    det = dict(cand_id=m['cand_id'], band=m.get('band') or r['band'], lst=_lst_of(m['cand_id']),
                               date=m.get('det_date', ''), ra=float(m['det_ra']), dec=float(m['det_dec']))
                    if with_identity:
                        det.update(name=r['source_id'], id=r.get('group_identity_id', ''))
                    out.append((_page_id(r), det))
    return out


def page_members(cat_dirs):
    """{page id: [detection, ...]} of the pages a set of catalogue directories serves - page id = the survivors row's
    identity_id, else its source_id (the review page groups rows so: classify_transients.py) - with every member detection of
    the row's (source_id, band) (dicts: cand_id, band, lst, date, ra, dec). The membership the judgements were made on."""
    out = collections.defaultdict(list)
    seen = set()
    for d in cat_dirs:
        for pg, det in _member_dets(d):
            if (pg, det['cand_id']) not in seen:
                seen.add((pg, det['cand_id']))
                out[pg].append(det)
    return dict(out)


def rows_at(labels, cat_dirs, P=None, given=None):
    """The page rows of the catalogue directories that judgements belong to: {id: (rows, nearest)} for ``labels`` {id: record
    with src_ra, src_dec (deg)}. ``rows``: the page rows the label may belong to, [] = none, two or more = ambiguous; each a
    dict of CARRY_COLS' position fields.
    (1) BY DETECTIONS, for an id of ``given`` {id: the detections of the page row it was given on, in the version it was given
    on (dicts as page_members')}: the page row that holds the most of them now (_Matcher; ``row_detections`` 'held/all'); a tie
    is ambiguous. (2) BY POSITION, for any other id and for one whose detections no page row holds. The stored position is a
    copy of the coordinate of ONE band row of the page (its largest S/N), not a measurement of its own, so the grouping's test
    of one source, which weighs two measurements against the density of rows, is not enough: at zero offset it fails where rows
    are dense. A page row, compared band row by band row, belongs to the label when the offset is at most the grouping's U_CAP (4
    sigma: in a sparse field a chance row is improbable also where the offset says that it is another source) and one of two
    tests passes: the probability that an unrelated page row lies as near (core/astrometry.p_chance_ellipse, against the density
    of the other page rows there, stokes_link.background) is at most serve.LABEL_CHANCE_MAX, or the grouping's own test of one
    source does (its probability at least P_IDENTITY, 0.97: the rule before 2026-12-25). ``position_test`` says which: 'same
    coordinate', 'chance', 'one source', 'chance and one source'; '' for the nearest row that passes neither and for a row
    found by its detections. The record holds no position error:
    the label takes the error of the band row it is compared with. The page row whose band row lies nearest is always among
    the candidates; a row whose coordinate IS the stored one (to SAME_DEG, the digits stored) is the only one.
    Each row carries the offset, the probability of one source and that of a chance coincidence, whichever way it was found.
    ``nearest``: the fields of the nearest page row (for the report), {} without one within the search radius."""
    import numpy as np
    from scipy.spatial import cKDTree
    from exopipe.phase3.core import astrometry as A
    from exopipe.phase3.lib.catalog import stokes_link
    P, limit = P or G.Params(), _cfg().serve.LABEL_CHANCE_MAX
    seen, held = {}, {}
    for d in cat_dirs:
        for k, r in _survivor_rows(d).items():
            seen.setdefault(k, r)
    rr = list(seen.values())
    if given:
        match = _Matcher([dict(d, page=pg) for pg, dets in page_members(cat_dirs).items() for d in dets])
        for s0, dets in given.items():
            n = collections.Counter(pg for d in dets for pg in {x['page'] for x in match(d)})
            held[s0] = {pg: '%d/%d' % (k, len(dets)) for pg, k in n.items() if k == max(n.values())}
    try:
        ra, dec, err, snr = (np.array([float(r[k]) for r in rr]) for k in ('ra', 'dec', 'pos_err_arcsec', 'best_snr'))
        at = {s0: (float(j['src_ra']), float(j['src_dec'])) for s0, j in labels.items()
              if not {j.get('src_ra'), j.get('src_dec')} & {None, ''}}
    except (KeyError, ValueError) as e:
        raise StageRefusal(f'carry: a page row or a judgement without a usable position ({type(e).__name__}: {e}) - '
                           f'REFUSING') from None
    blank = dict.fromkeys(CARRY_COLS[CARRY_COLS.index('position_row'):], '')
    out = {s0: ([dict(blank, position_row=pg, row_detections=n) for pg, n in sorted(held.get(s0, {}).items())], {})
           for s0 in labels}
    if not rr or not at:
        return out
    pages = np.array([_page_id(r) for r in rr])
    cov = (err ** 2)[:, None, None] * np.eye(2)[None]
    other = A.identity_means(ra, dec, cov, np.abs(snr), np.unique(pages, return_inverse=True)[1])
    band, lst = np.array([r['band'] for r in rr]), np.array([_lst_of(r['best_cand_id']) for r in rr])
    tree = cKDTree(G._unit(ra, dec))
    for s0, (ra0, de0) in at.items():
        k = np.array(sorted(tree.query_ball_point(G._unit(np.array([ra0]), np.array([de0]))[0], G._chord(P.rnb))), int)
        if not len(k):
            continue
        rho = stokes_link.background(dict(ids=pages[k], ra=ra[k], dec=dec[k], lst=lst[k], band=band[k]), other, P)
        a = A.identity_association(ra[k], dec[k], cov[k], np.full(len(k), ra0), np.full(len(k), de0), cov[k], rho, P.prof_ws,
                                   P.floor, P.p_thr, P.u_cap)

        chance = np.array([A.p_chance_ellipse(rho[i], a['u'][i], a['detS'][i]) for i in range(len(k))])

        def fields(i, n=''):
            return dict(position_row=str(pages[k[i]]), position_band=str(band[k[i]]),
                        sep_arcmin='%.3f' % (a['offset_arcsec'][i] / 60.0), offset_sigma='%.3f' % a['u'][i],
                        offset_percentile='%.2f' % A.offset_pct_profile(a['u'][i], P.prof_ws), p_one_source='%.6f' % a['p'][i],
                        p_chance='%.3g' % chance[i], row_detections=n, position_test='')
        own, near_ = a['offset_arcsec'] <= SAME_DEG * 3600.0, a['u'] <= P.u_cap
        by_chance, by_one = near_ & (chance <= limit), near_ & (a['p'] >= P.p_thr)
        order = np.lexsort((a['offset_arcsec'], chance, ~(by_chance | by_one)))
        best = {}                                        # page row -> its band row: of those that pass, else of all, the one
        for i in order:                                  # least likely there by chance
            best.setdefault(str(pages[k[i]]), i)
        near = int(np.argmin(a['offset_arcsec']))
        rows = held.get(s0)
        if rows:
            out[s0] = ([fields(best[pg], rows[pg]) if pg in best else x for x in out[s0][0] for pg in [x['position_row']]],
                       fields(near))
            continue
        some = {str(pages[k[i]]) for i in np.flatnonzero(own if own.any() else by_chance | by_one)}
        if some:
            some.add(str(pages[k[near]]))
        out[s0] = ([dict(fields(best[pg]), position_test='same coordinate' if own[best[pg]] else ' and '.join(
            t for t, ok in (('chance', by_chance), ('one source', by_one)) if ok[best[pg]])) for pg in sorted(some)], fields(near))
    return out


def identities_of_catalogs(cat_dirs):
    """[detection with name / id] of design-B catalogue directories: every member detection of a survivors row, named by its
    identity (the builder with the grouping names every source by it; group_identity_id holds the stable ID)."""
    out, seen = [], set()
    for d in cat_dirs:
        for _pg, det in _member_dets(d, with_identity=True):
            if det['cand_id'] not in seen:
                seen.add(det['cand_id'])
                out.append(det)
    return out


def table_detections(table):
    """[detection with name / id] of a grouping detections.csv"""
    return [dict(cand_id=c, band=r['band'], lst=r['lst'], date=r['date'], ra=float(r['ra']), dec=float(r['dec']),
                 name=r['identity_name'], id=r['identity_id']) for c, r in read_detections(table).items()]


def half_beam_arcsec(band, cfg=None):
    """half the nominal beam of a band's class (catalog_conform.NOMINAL_BEAM_ARCSEC; a subband takes its class from
    catalog.BAND_CLASS): the carry's match radius (production's deep carry: half the cell master's beam)"""
    cfg = cfg or _cfg()
    beams = cfg.catalog_conform.NOMINAL_BEAM_ARCSEC
    if band in beams:
        return 0.5 * float(beams[band])
    for cls, members in cfg.catalog.BAND_CLASS.items():
        if band in members:
            return 0.5 * float(beams[cls])
    raise StageRefusal(f'carry: band {band!r} has no class and no nominal beam - REFUSING')


class _Matcher:
    """old detection -> the new detections it is: same band, LST and date (the 10-minute date carries its window bin; a deep
    date is the night) and within half the band's nominal beam - the deep carry's rule (deep_carry_judgements.py: night and
    position within half a beam), robust to a re-search that re-numbers candidates; every new detection within the radius is
    reached, as there"""

    def __init__(self, new):
        self.by_key = collections.defaultdict(list)
        for d in new:
            self.by_key[(d['band'], d['lst'][:3], d['date'])].append(d)
        self.tol = {}

    def __call__(self, d):
        if isinstance(d, str):
            raise StageRefusal('carry: an old member without its fingerprint (band, LST, date, position) - REFUSING')
        b = d['band']
        if b not in self.tol:
            self.tol[b] = half_beam_arcsec(b)
        out = []
        for n in self.by_key.get((b, d['lst'][:3], d['date']), ()):
            dra = ((n['ra'] - d['ra'] + 180.0) % 360.0 - 180.0) * math.cos(math.radians(d['dec']))
            if math.hypot(dra, n['dec'] - d['dec']) * 3600.0 <= self.tol[b]:
                out.append(n)
        return out


_VERDICT_KEYS = ('judge_confidence', 'judge_fp_reason', 'judge_fp_reason_2')
MERGE_CONFLICTS = 'merge_conflicts.jsonl'      # = lib/serve/label_identity.MERGE_CONFLICTS
LOST_CONFLICT = 'old merge conflict reached no new detection'


def _verdict(r):
    return (r.get('judge_confidence'), r.get('judge_fp_reason', ''), r.get('judge_fp_reason_2', ''))


def _vnorm(r):
    return tuple(r.get(k) or '' for k in _VERDICT_KEYS)


def human_note(note):
    """Gregg's own note under any legacy 'CARRIED from ... | original note: ' chain ('' when the chain holds none). A carried
    record's judge_note is this and nothing else (Gregg 2026-12-02 "please get rid of these"; production
    snapshot_carry_judgements.human_note and deep_carry_judgements.py, exopipe_ops e75433c8 / 1fdb7af6): the provenance lives in
    the carried_from_* fields."""
    note = note or ''
    while note.startswith('CARRIED from '):
        i = note.find(' | original note: ')
        note = note[i + len(' | original note: '):] if i >= 0 else ''
    return note


def _conflict_key(rec):
    """a merge-conflict record's identity: its page, stable ID and the verdicts it lists (time aside)"""
    return (rec.get('source_id'), rec.get('group_identity_id'),
            frozenset(_vnorm(v) + (v.get('source', ''), v.get('identity', ''), str(v.get('ts', '')))
                      for v in rec.get('verdicts', [])))


def _open_conflicts(journal, J):
    """{old page id: its newest merge-conflict record} of the labels directory of ``journal`` (merge_conflicts.jsonl, written
    by the carry and by the two-port server; lib/serve/label_identity.py) that the page's final verdict J does not settle
    (label_identity.conflict_settled); {} without the file"""
    p = os.path.join(os.path.dirname(journal), MERGE_CONFLICTS) if journal else None
    if not p or not os.path.exists(p):
        return {}
    from exopipe.phase3.lib.serve.label_identity import conflict_settled
    last = {}
    with open(p) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r.get('source_id'):
                    last[r['source_id']] = r
    return {s0: r for s0, r in last.items() if not conflict_settled(r, [J[s0]] if s0 in J else [])}


def _placed_conflicts(old_conf, row_of):
    """The unsettled merge-conflict records of _open_conflicts by page row: one kept under a former id goes to the row that the
    judgements of the same id were placed on (row_of, _placed_judgements), so that a judgement never leaves its conflict. The
    record of a row that several reach lists the verdicts of all."""
    out = {}
    for s0, r in sorted(old_conf.items()):
        row = row_of.get(s0, s0)
        out[row] = dict(r, verdicts=(out[row]['verdicts'] if row in out else []) + r.get('verdicts', []))
    return out


def _latest_state(path):
    """{source_id: its latest source-scope record} of a journal file (classify sets, retract clears; any writer, carried or not)
    - the state the review server shows"""
    st = {}
    if not os.path.exists(path):
        return st
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get('action') == 'retract':
                st.pop(r.get('source_id'), None)
            elif r.get('scope', 'source') == 'source' and r.get('action') == 'classify':
                st[r['source_id']] = r
    return st


def is_parked(s0):
    """whether ``s0`` is an id of the form PARKED"""
    return bool(re.fullmatch(re.escape(PARKED).replace(r'\{\}', '.*'), str(s0)))


def label_lines(raw):
    """Where the present labels of a journal (its lines ``raw``) stand, lines numbered from 0: {id: (the line the label was given on,
    the line that says it now)}. The two differ for a label repeated with its note corrected (``note_correction_ts``): that does not
    give it anew, unless it was retracted in between. A carried copy (serve/journals.moved_labels) stands for the line it names."""
    at, first = {}, {}
    for i, ln in enumerate(raw):
        r = json.loads(ln) if ln.strip() else {}
        s0 = r.get('source_id')
        if r.get('action') == 'retract':
            at.pop(s0, None)
        elif r.get('action') == 'classify' and r.get('scope', 'source') == 'source':
            k = r[COPIED_LINE] - 1 if COPIED_LINE in r and not r.get('note_correction_ts') else i
            first.setdefault(k, at[s0][0] if r.get('note_correction_ts') and s0 in at else k)
            at[s0] = first[k], k
    return at


def _placed_judgements(raw, J, old_members, cat_dirs, given_on=None, parked=False):
    """The judgements J of a journal (its lines ``raw``) with every one whose id is no page row of the old version moved to the
    page row it belongs to (rows_at; ``given_on``: a function {id: record} -> {id: the detections of the row it was given on},
    where they are known): (J, at, row_of, newest) - ``at`` rows_at's answer for each such id, ``row_of``
    {id: its one page row} (also for an id whose judgement was retracted), ``newest`` {page row: the id whose judgement it now
    holds}: of the row's own and the moved ones the last given (label_lines: the journal's lines are in order of time). A label under
    a PARKED id stays there without ``parked``: it was found to have no page row."""
    line_no, given = label_lines(raw), {}
    for ln in raw:
        r = json.loads(ln) if ln.strip() else {}
        if (r.get('action') == 'classify' and r.get('scope', 'source') == 'source' and r['source_id'] not in old_members
                and (parked or not is_parked(r['source_id']))):
            given[r['source_id']] = r
    at = rows_at(given, cat_dirs, given=given_on(given) if given_on else None) if given else {}
    row_of = {s0: rows[0]['position_row'] for s0, (rows, _near) in at.items() if len(rows) == 1}
    ids = collections.defaultdict(list)
    for s0 in J:
        ids[row_of.get(s0, s0)].append(s0)
    newest = {row: max(ids[row], key=line_no.get) for row in set(row_of.values()) if row in ids}
    out = {s0: r for s0, r in J.items() if s0 not in row_of}
    out.update({row: J[s0] for row, s0 in newest.items()})
    return out, at, row_of, newest


WAYS_OUT = ('The ways out for each, on Gregg\'s word: APPROVE that it goes (an entry (run label, key, ruling ID) of catalog_conform.'
            'APPROVED_SERVED_REMOVALS), RETRACT it (append to that journal a line with action "retract", scope '
            '"source" and the id above as source_id; the page itself has no such button), or MOVE it (label the page row it '
            'belongs to on the served page, then retract this one). Then run the step again')
WAYS_OUT_CONFLICT = ('. A merge conflict is kept in %s beside that journal: to RETRACT it, append there a line with the id above as '
                     'source_id and an empty list as "verdicts"; to MOVE it, append its line under the id of the page row it '
                     'belongs to first' % MERGE_CONFLICTS)


def carry_judgements(journal, old_members, new, out_dir, run_id, queue_name='', carried_from_run='', on_page=None,
                     lines=None, append=False, since=0, old_catalogs=None, check=False, explain=None, given_on=None, approved=()):
    """Carry the judgements of ``journal`` (judgements.jsonl, keyed by the OLD page ids) to the NEW identities by member
    detections - the existing carry rule (exopipe_ops deep_carry_judgements.py; the preview's carry_labels): ``old_members`` =
    {old page id: [detection dicts: cand_id, band, lst, date, ra, dec]} (the membership the judgements were made on, e.g.
    page_members); ``new`` = the new detections named by identity (a grouping detections.csv path, or identities_of_catalogs);
    an old detection reaches every new detection of the same band, LST and date within half the band's nominal beam. Each old
    page's judgement is its FINAL state in the journal (the lines in order: a classify sets it, a retract clears it). A new
    identity reached by judged old pages that all agree on (judge_confidence, judge_fp_reason, judge_fp_reason_2) takes the
    judgement UNCHANGED (source_id = its display name; carried_from_run / carried_from_source / shared_detections /
    new_source_detections / group_identity_id; judge_note = Gregg's own note only, human_note); a disagreement is a
    CONFLICT - reported, NOT carried, and kept with every verdict in
    out_dir/merge_conflicts.jsonl, which the served page shows at its top marked AMBIGUOUS (lib/serve/label_identity.py
    ambiguous_html; R-GREGG-20261124-CROSS-STOKES-LINK-TEST-APPROVED: "When the merged identities carry conflicting verdicts,
    show both and mark the source ambiguous; never pick one"); an old judgement whose detections reach no new detection is
    reported. An UNSETTLED merge conflict of the old labels directory (<dirname(journal)>/merge_conflicts.jsonl, the newest
    record of an old page; label_identity.conflict_settled against that page's final verdict) is carried like a judgement:
    its verdicts join those of the old pages reaching the same new identity, so the new identity is a CONFLICT again, its
    record listing every verdict - the ambiguity lasts until a reviewer judges the page, never dropped by a rebuild. With
    ``old_catalogs`` (below) it follows the judgements of its id to their page row, and one that lists the verdict "real" and
    reaches no new detection refuses as such a judgement does.
    Writes out_dir/judgements.jsonl and out_dir/carry_report.csv (production's columns + new_identity_id).
    append=False: the SEED carry - it REFUSES a non-empty journal (the carry only seeds).
    append=True (review 2026-11-04, F1): ``lines`` is the FULL old journal and ``since`` the number of its lines the seed carry
    read. Every new identity an old page of the lines after ``since`` reaches is RE-DERIVED from the whole journal - the final
    state of EVERY judged old page reaching it, seed pages included - and compared with what the new journal shows now:
    one verdict -> a carried classify (unless it already holds exactly that verdict, those old pages and that note); a disagreement -> a CONFLICT row and, when the
    identity holds a carried judgement, a retract (never an override: the outcome does not depend on when a label was made);
    no judged page left (all retracted) -> a retract of its carried judgement. An identity judged directly on the new page (a
    record without carried_from_run) is never overridden ('not carried: judged on the new page'). Returns the counts.
    ``old_catalogs`` (the catalogue directories of the old pages): a judgement whose id is no key of old_members - the page
    renamed its rows after it was given - counts as one of the page row that holds the detections it was given on
    (``given_on``, a function {id: record} -> {id: [detection]}), else of the one at its stored position (rows_at), and goes on from
    there by that row's detections; of a row's own and the so placed judgements the newest line of the journal is carried
    (carried_by_position names the id it was given under), the report names the others. One that fits no page row or more
    than one is not carried: reported with the row(s) and the numbers. And no judgement "real" is dropped without Gregg's word
    (``approved``: the ids, a page row's where it has one, that an approval lets go): the seed carry REFUSES, nothing written,
    when one reaches no new detection for any reason. An append does so
    with ``check``: it writes nothing at all, and the switch runs it before it switches (serve.journals.sublst_carry_between);
    without it, after the switch, the append reports and counts it (real_unmatched). The refusal names the id the judgement
    was given under, its page row, why each of the row's detections left - ``explain``, a function [cand_id] -> {cand_id: why}
    - and the ways out."""
    newdets = table_detections(new) if isinstance(new, str) else list(new)
    match = _Matcher(newdets)
    raw = lines if lines is not None else open(journal).read().splitlines()
    J = read_journal(None, lines=raw)
    old_conf = _open_conflicts(journal, J)               # old page -> its unsettled merge-conflict record
    J0, at, row_of, newest, placed_conf = J, {}, {}, {}, []
    if old_catalogs is not None:
        J, at, row_of, newest = _placed_judgements(raw, J, old_members, old_catalogs, given_on)
        placed_conf = sorted(set(old_conf) & set(row_of))
        old_conf = _placed_conflicts(old_conf, row_of)
    touched_pages = set()
    if append:
        for ln in raw[since:]:
            if ln.strip():
                sid = json.loads(ln).get('source_id')
                if sid:
                    touched_pages.add(sid)
        touched_pages |= {row_of[s0] for s0 in touched_pages if s0 in row_of}
        touched_pages |= set(old_conf)                   # re-derived each time (an identical record is not written twice)
    reach = {}                                           # old page -> {(name, id): shared detections}
    for s0 in sorted(set(J) | touched_pages | set(old_conf)):
        cnt = collections.Counter()
        for d in old_members.get(s0, []):
            for n in {(x['name'], x['id']) for x in match(d)}:
                cnt[n] += 1
        reach[s0] = cnt
    owner = collections.defaultdict(set)                 # new identity -> the judged old pages (final state) reaching it
    for s0 in sorted(set(J) | set(old_conf)):
        for n in reach[s0]:
            owner[n].add(s0)
    ndet = collections.Counter((d['name'], d['id']) for d in newdets)
    now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())

    def carried_record(name, iid, olds, share, shared):
        s0 = max(sorted(o for o in olds if o in J), key=lambda s: share[s])
        r = dict(J[s0])
        # presentation p1, as production's carry tools write it (deep_carry_judgements.py:106, snapshot_carry_judgements.py:158):
        # the review server keys a page's state by (source_id, presentation_id), and the new queue presents a carried identity
        # first as p1 - so the carried judgement shows there, and a retract (which names no presentation: p1) clears it
        r.update(source_id=name, run_id=run_id, presentation_id='p1', ts=now, carried_from_run=carried_from_run,
                 carried_from_source=';'.join(sorted(olds)), shared_detections=shared,
                 new_source_detections=ndet[(name, iid)], group_identity_id=iid,
                 judge_note=human_note(J[s0].get('judge_note', '')))
        if queue_name:
            r['queue_name'] = queue_name
        for k in ('src_ra', 'src_dec', 'carried_by_position', COPIED_LINE, 'carried_ts', 'last_page'):
            r.pop(k, None)
        by = [newest[o] for o in sorted(olds) if newest.get(o, o) != o]
        if by:
            r['carried_by_position'] = ';'.join(by)
        return r

    def retract_record(name, iid, why):
        return dict(action='retract', scope='source', source_id=name, presentation_id='p1', run_id=run_id, ts=now,
                    group_identity_id=iid, retract_carried_from_run=carried_from_run, retract_reason=why)

    recs, rows, conflicts = [], [], []
    if not check:
        os.makedirs(out_dir, exist_ok=True)
    jp, rp = os.path.join(out_dir, 'judgements.jsonl'), os.path.join(out_dir, 'carry_report.csv')
    cnt = collections.Counter()
    if not append:
        if os.path.exists(jp) and os.path.getsize(jp) > 0:
            raise StageRefusal(f'{jp} exists and is not empty - the carry only seeds an empty journal - REFUSING')
        targets = sorted(owner)
        unmatched = [s0 for s0 in sorted(J) if not reach[s0]]
        cur = {}
    else:
        targets = sorted({n for p in touched_pages for n in reach.get(p, ())})
        cur = _latest_state(jp)
        done = set()
        if os.path.exists(rp) and not check:             # one listed as another verdict's can be a real-type one now
            with open(rp, newline='') as f:
                done = {r['old_sources'] for r in csv.DictReader(f) if r['outcome'].startswith('old judgement')}
        unmatched = [s0 for s0 in sorted(touched_pages) if s0 in J and not reach[s0] and s0 not in done]
    real_unmatched = [s0 for s0 in unmatched if J[s0].get('judge_confidence') == 'real' and s0 not in approved]
    lost_conf = [s0 for s0 in sorted(old_conf) if not reach[s0]]
    real_conf = [s0 for s0 in lost_conf if s0 not in real_unmatched and s0 not in approved
                 and any(v.get('judge_confidence') == 'real' for v in old_conf[s0].get('verdicts', []))]

    def why_unmatched(s0):
        rows_, near = at.get(s0, ([], {}))
        if s0 in real_conf:
            return LOST_CONFLICT, [{}]
        if s0 in old_members:
            return 'old judgement reached no new detection', [{}]
        if len(rows_) > 1:
            return 'old judgement AMBIGUOUS: %d page rows %s - not carried' % (len(rows_), 'hold as many of its detections (%s)' % (
                rows_[0]['row_detections'],) if rows_[0]['row_detections'] else 'at its stored position'), rows_
        return 'old judgement reached no new detection' + (
            ': no page row at its stored position' if near else ': no page row has its id, none lies near a stored position'
            if s0 in at else ''), [near]
    if (real_unmatched or real_conf) and old_catalogs is not None and (check or not append):
        dets = {s0: [d['cand_id'] for d in old_members.get(s0, [])] for s0 in real_unmatched + real_conf}
        left = explain(sorted(set(sum(dets.values(), [])))) if explain and any(dets.values()) else {}
        raise StageRefusal('%d judgement(s) "real" of %s would be dropped, nothing written - REFUSING: %s. %s' % (
            len(dets), journal, '; '.join('%s (%s; the key of an approval %s:%s): %s%s%s' % (
                newest.get(s0, s0), '|'.join(v.get('judge_confidence') or '' for v in old_conf[s0]['verdicts'])
                if s0 in real_conf else J[s0]['judge_confidence'], os.path.basename(os.path.dirname(journal)), s0,
                why_unmatched(s0)[0], ''.join(
                    ' [%s %s: %s arcmin, %s sigma, probability of one source %s, of a chance coincidence %s]' % tuple(
                        c[k] for k in ('position_row', 'position_band', 'sep_arcmin', 'offset_sigma', 'p_one_source', 'p_chance'))
                    for c in why_unmatched(s0)[1] if c),
                ' - page row %s: %s' % (s0, ', '.join('%s %s' % (c, left.get(c, 'reason not read')) for c in dets[s0]))
                if dets[s0] else '') for s0 in dets),
            WAYS_OUT + (WAYS_OUT_CONFLICT if real_conf else '')))
    if check:
        return {}
    have_conf = set()
    if append and os.path.exists(os.path.join(out_dir, MERGE_CONFLICTS)):
        with open(os.path.join(out_dir, MERGE_CONFLICTS)) as f:
            have_conf = {_conflict_key(json.loads(x)) for x in f if x.strip()}
    for (name, iid) in targets:
        olds = owner.get((name, iid), set())
        share = {s0: reach[s0][(name, iid)] for s0 in olds}
        shared = ';'.join('%s:%d/%d' % (s0, k, len(old_members.get(s0, []))) for s0, k in sorted(share.items()))
        verdicts = {_verdict(J[s]) for s in olds if s in J}
        prior = [v for s in sorted(olds) if s in old_conf for v in old_conf[s].get('verdicts', [])]
        kinds = {_vnorm(J[s]) for s in olds if s in J} | {_vnorm(v) for v in prior}
        base = dict(new_source=name, new_identity_id=iid, n_detections=ndet[(name, iid)], old_sources=shared)
        now_rec = cur.get(name)
        if now_rec is not None and 'carried_from_run' not in now_rec:     # judged on the new page: never overridden
            rows.append(dict(base, outcome='not carried: judged on the new page', verdicts='/'.join(
                str(x) for x in _verdict(now_rec))))
            cnt['own'] += 1
            continue
        if len(verdicts) > 1 or (prior and len(kinds) > 1):
            rows.append(dict(base, outcome='CONFLICT - not carried',
                             verdicts='|'.join('/'.join(str(x) for x in v) for v in sorted(kinds if prior else verdicts,
                                                                                               key=str))))
            vs, seen = [], set()
            for v in [dict({k: J[s0].get(k, '') or '' for k in _VERDICT_KEYS + ('judge_note',)}, source=newest.get(s0, s0),
                           identity=J[s0].get('group_identity_id', ''), ts=J[s0].get('ts', '')) for s0 in sorted(olds)
                      if s0 in J] + [dict(v) for v in prior]:
                k = _vnorm(v) + (v.get('source', ''), v.get('identity', ''), str(v.get('ts', '')))
                if k not in seen:
                    seen.add(k)
                    vs.append(v)
            rec = dict(ts=now, origin='carry', source_id=name, group_identity_id=iid, run_id=run_id,
                       carried_from_run=carried_from_run, verdicts=vs)
            if prior:
                rec['carried_conflict_from'] = ';'.join(sorted(s0 for s0 in olds if s0 in old_conf))
            if _conflict_key(rec) not in have_conf:
                conflicts.append(rec)
                have_conf.add(_conflict_key(rec))
            if now_rec is not None:                     # a carried judgement the old pages no longer agree on
                recs.append(retract_record(name, iid, 'CONFLICT: the old pages reaching this identity now disagree'))
                cnt['retracted'] += 1
            cnt['conflicts'] += 1
            continue
        if not verdicts:                                 # every judged old page reaching it was retracted
            if now_rec is not None:
                recs.append(retract_record(name, iid, 'the old pages reaching this identity retracted their judgements'))
                rows.append(dict(base, outcome='retracted: its old pages retracted their judgements', verdicts=''))
                cnt['retracted'] += 1
            continue
        r = carried_record(name, iid, olds, share, shared)
        # 'unchanged' compares the note too (F1 residual, CUTOVER_READINESS 2026-11-04: "a changed note with an unchanged
        # verdict between carry and swap is dropped"): the carried note is the old page's note, so a note edited in the
        # window re-carries the identity. The provenance fields the former 'CARRIED from' note text quoted (run, shared
        # detections, identity, detection count) are compared directly, so a record is written exactly when it was before.
        if now_rec is not None and _verdict(now_rec) == _verdict(r) and \
                all(now_rec.get(k) == r.get(k) for k in ('carried_from_run', 'carried_from_source', 'shared_detections',
                                                         'group_identity_id', 'new_source_detections',
                                                         'carried_by_position')) and \
                now_rec.get('judge_note', '') == r.get('judge_note', ''):
            cnt['unchanged'] += 1
            continue
        recs.append(r)
        rows.append(dict(base, outcome='carried', verdicts='/'.join(str(x) for x in _verdict(r))))
        cnt['carried'] += 1
    for s0 in unmatched:
        outcome, cands = why_unmatched(s0)
        for c in cands:
            rows.append(dict(c, new_source='', new_identity_id='', n_detections=0, old_sources=s0, outcome=outcome,
                             verdicts=J[s0].get('judge_confidence', '')))
    by_position = [s0 for s0 in sorted(J0) if s0 in row_of and (not append or {s0, row_of[s0]} & touched_pages)]

    def placed_by(s0):
        n = at[s0][0][0]['row_detections']
        return f'its detections ({n})' if n else f'its position ({at[s0][0][0]["position_test"]})'

    def newer(s0, row):               # why the judgement s0 of page row ``row`` is not carried; a real-type one is named
        won, was = newest[row], J0[s0].get('judge_confidence', '')
        return 'not carried: the row has a newer judgement' + (
            f' - a REAL-TYPE label replaced: {was} by {J0[won].get("judge_confidence", "")} of {won}' if was in REAL_VERDICTS
            else '')
    for s0 in by_position:
        rows.append(dict(at[s0][0][0], new_source='', new_identity_id='', n_detections=0, old_sources=s0,
                         outcome='placed on page row %s by %s' % (row_of[s0], placed_by(s0)) + (
                             '' if newest[row_of[s0]] == s0 else ', ' + newer(s0, row_of[s0])),
                         verdicts=J0[s0].get('judge_confidence', '')))
    # a page row's own judgement that a newer one, placed on the row, replaces: every one, by name
    own_lost = [row for row, s0 in sorted(newest.items()) if s0 != row and row in J0 and (not append or row in touched_pages)]
    for row in own_lost:
        rows.append(dict(new_source='', new_identity_id='', n_detections=0, old_sources=row, outcome=newer(row, row),
                         verdicts=J0[row].get('judge_confidence', '')))
    real_replaced = sum(1 for s0 in by_position + own_lost if newest[row_of.get(s0, s0)] != s0
                        and J0[s0].get('judge_confidence') in REAL_VERDICTS)
    for s0 in placed_conf if not append else ():
        rows.append(dict(at[s0][0][0], new_source='', new_identity_id='', n_detections=0, old_sources=s0,
                         outcome='old merge conflict placed on page row %s by %s' % (row_of[s0], placed_by(s0)), verdicts=''))
    for s0 in lost_conf:
        rows.append(dict(new_source='', new_identity_id='', n_detections=0, old_sources=s0, outcome=LOST_CONFLICT,
                         verdicts='|'.join('/'.join(_vnorm(v)) for v in old_conf[s0].get('verdicts', []))))
    with open(jp, 'a' if append else 'w') as f:
        for r in recs:
            f.write(json.dumps(r) + '\n')
    if conflicts or not append:
        with open(os.path.join(out_dir, MERGE_CONFLICTS), 'a' if append else 'w') as f:
            for r in conflicts:
                f.write(json.dumps(r, sort_keys=True) + '\n')
    if append and os.path.exists(rp):
        with open(rp, 'a', newline='') as f:
            csv.DictWriter(f, fieldnames=list(CARRY_COLS)).writerows(rows)
    else:
        _write_csv(rp, CARRY_COLS, rows)
    return dict(judged_old=len(J0), carried=cnt['carried'], conflicts=cnt['conflicts'], unmatched=len(unmatched),
                real_unmatched=len(real_unmatched), placed_by_position=len(by_position), real_replaced=real_replaced,
                new_identities_touched=len(targets), retracted=cnt['retracted'], unchanged=cnt['unchanged'],
                judged_on_new_page=cnt['own'], lines=len(raw), between_lines=(len(raw) - since) if append else 0,
                ambiguous_kept=len(conflicts), conflicts_carried=sum(1 for r in conflicts if r.get('carried_conflict_from')),
                conflicts_lost=len(lost_conf),
                carried_on_page=(sum(1 for r in recs if r.get('action') != 'retract' and r['source_id'] in on_page)
                                 if on_page is not None else None))


# =====================================================================================================================
# `exopipe3 catalog --tier sublst --stages group` (the 10-minute cumulative's grouping)
# =====================================================================================================================

def add_arguments(p):
    p.add_argument('--group-input', metavar='DIR',
                   help='--stages group, tier sublst: group DIR/master_catalog.csv + DIR/pertie_detections.csv (e.g. a frozen '
                        'cumulative) instead of the published LST runs of --lsts')
    p.add_argument('--group-new-state', action='store_true',
                   help='the first grouping run of a tier and Stokes: start the stable IDs (refused where a state exists; '
                        'without it a missing state refuses - IDs never restart at 1 silently)')
    p.add_argument('--group-mode', choices=('batch', 'incremental', 'regroup', 'audit'),
                   help="grouping.group_catalog mode: default 'batch' for a new state, else 'incremental' (pure appends; a "
                        "re-searched window refuses, naming 'regroup'); 'regroup' recomputes the partition and carries the IDs; "
                        "'audit' takes the partition of --group-partition and carries the IDs (the audit pass, --audit)")
    p.add_argument('--group-partition', metavar='DIR',
                   help="--group-mode audit: the grouping directory whose saved state gives the partition (the audit pass's "
                        'replayed grouping; it must hold exactly the detections grouped here)')
    p.add_argument('--group-omission', metavar='DIR|CSV',
                   help='tier sublst (required): the deep-omission decision table the grouping input is filtered by - the '
                        '10-minute omit stage\'s --out (`--tier sublst --stages omit --lsts <every grouped LST> --out DIR`: '
                        'DIR/deep_omission.csv) or the table itself; production\'s order, decision table then drop then '
                        'identities (sublst_cumulative.sh:99-107)')
    p.add_argument('--group-stokes', default='I,V', metavar='I,V', help='Stokes to group (default both)')
    p.add_argument('--group-lst-dir', action='append', default=[], metavar='LST=DIR',
                   help='tier sublst: take this LST\'s detections from its CATALOGUE directory DIR (master_catalog.csv, '
                        'pertie/pertie_detections.csv) instead of its published run - the LST being catalogued, grouped '
                        'before its build stage (repeatable)')
    p.add_argument('--group-night-dir', action='append', default=[], metavar='LST=DIR',
                   help='tier sublst, the per-hour catalog build: ALSO take the detections of a night appended to this LST '
                        'since its all-nights build, from the night\'s catalog directory DIR (master_catalog.csv, pertie/'
                        'pertie_detections.csv); repeatable, in the order the nights were appended (the newest last)')


def wants(args):
    st = getattr(args, 'stages', None)
    return (bool(st) and [s.strip() for s in str(st).split(',') if s.strip()] == [STAGE]
            and getattr(args, 'tier', None) == 'sublst')


def default_out(args):
    return sublst_dir()


def lst_run(lst, cfg=None):
    """The published LST run of the cumulative (catalog_omission.TENMIN_RUN under paths.TRANSIENTS_ROOT, the served arm)."""
    cfg = cfg or _cfg()
    return os.path.join(cfg.paths.TRANSIENTS_ROOT, cfg.catalog_omission.TENMIN_RUN.format(hh=lst[:2], arm=cfg.catalog_sublst.ARM))


def _pertie_of(d):
    for p in (os.path.join(d, 'pertie_detections.csv'), os.path.join(d, 'pertie', 'pertie_detections.csv')):
        if os.path.exists(p):
            return p
    return os.path.join(d, 'pertie_detections.csv')


def assemble_tenmin_input(lsts, out_dir, cfg=None, lst_dirs=None, night_dirs=None, omission=None):
    """The 10-minute grouping input: the master_catalog.csv and pertie_detections.csv rows of every published LST run of
    ``lsts`` (header union, LST order, the run's row order) AFTER the deep omission ``omission`` (an Omission, omission_of):
    the rows of its OMIT cells are dropped per LST before the concatenation, as production's merge drops them before its
    identities (sublst_cumulative.sh:99-107; the build drops the same rows from its input). Writes
    out_dir/grouping_input/{master_catalog,pertie_detections}.csv and the dropped rows' record omission_dropped.csv; returns
    (their paths, {lst: run dir}); omission.dropped counts the rows dropped per file. No omission, a run without either
    file, a row of a cell the table does not decide (its coverage record; all such cells named), or a cand_id in two runs,
    REFUSES.
    night_dirs (the per-hour catalog build): [(LST, directory)], the catalog directories of the nights appended since the LSTs'
    last all-nights builds - each one's rows follow its LST's run, in the order given, so the earlier nights' rows keep their
    places and the grouping's incremental mode sees only the newest night's detections as new. A night row whose cand_id
    the LST's run (or an earlier night) already holds with the same content is the same detection (kept once); with another
    content it REFUSES, as two runs do."""
    if omission is None:
        raise StageRefusal('S-G28 no deep-omission decision table: the 10-minute grouping holds the detections left after the '
                           'deep omission (--group-omission <the omit stage\'s --out>) - REFUSING, never "no omission"')
    d = os.path.join(out_dir, 'grouping_input')
    os.makedirs(d, exist_ok=True)
    lst_dirs = dict(lst_dirs or {})
    bad = sorted(set(lst_dirs) - set(lsts))
    if bad:
        raise StageRefusal(f'--group-lst-dir names LST(s) {bad} outside --lsts {lsts} - REFUSING')
    nights = [(L, os.path.abspath(D)) for L, D in (night_dirs or [])]
    bad = sorted({L for L, _ in nights} - set(lsts))
    if bad:
        raise StageRefusal(f'--group-night-dir names LST(s) {bad} outside --lsts {lsts} - REFUSING')
    if len(set(nights)) != len(nights):
        raise StageRefusal('--group-night-dir names a night directory twice - REFUSING')
    runs = {L: lst_dirs.get(L) or lst_run(L, cfg) for L in lsts}
    srcs = [x for L, R in runs.items() for x in [(L, R, L)] + [(L2, D, f'{L2} night directory {D}') for L2, D in nights if L2 == L]]
    out, gone, unc = [], [], set()
    for name in ('master_catalog.csv', 'pertie_detections.csv'):
        hdr, rows, seen = [], [], {}
        for L, R, what in srcs:
            p = os.path.join(R, name) if name == 'master_catalog.csv' else _pertie_of(R)
            if not os.path.exists(p):
                raise StageRefusal(f'{what}: no {p} - ' + ('publish the LST before grouping the cumulative' if what == L else
                                                           'a night directory holds the night\'s catalog and window-tie rows'))
            with open(p, newline='') as f:
                rd = csv.DictReader(f)
                hdr += [k for k in (rd.fieldnames or []) if k not in hdr]
                for r in rd:
                    c = r.get('cand_id')
                    k = _omitted(omission, c, r.get('stokes'), L, unc)
                    if k is False:                # a cell the table does not decide: named below
                        continue
                    if k:                         # production's filter_rows: the run's rows of an OMIT cell go
                        gone.append(dict(file=name, source=p, cand_id=c, lst=k[0], band=k[1], night=k[2], stokes=k[3]))
                        continue
                    if c in seen:
                        if seen[c] != (L, r):
                            raise StageRefusal(f'{name}: cand_id {c} in {seen[c][0]} and {what} - REFUSING')
                        continue
                    seen[c] = (L, r)
                    rows.append(r)
        out.append(_write_csv(os.path.join(d, name), hdr, rows))
    if unc:
        raise StageRefusal(f'S-G28 {omission.uncovered(unc, "the grouping input")}')
    _record_dropped(d, gone, omission)
    return out[0], out[1], runs


OMISSION_DROPPED = 'omission_dropped.csv'      # grouping_input/: the rows the deep omission dropped from the grouping input
OMISSION_DROPPED_COLS = ['file', 'source', 'cand_id', 'lst', 'band', 'night', 'stokes']


def _omitted(omission, cand_id, stokes, lst, unc):
    """The OMIT cell of a row, None (kept), or False when its cell is not one the table decides (added to ``unc``)."""
    try:
        return omission.omitted(cand_id, stokes, lst)
    except _bg().Uncovered as e:
        unc.add(e.cell)
        return False
    except _bg().Refused as e:
        raise StageRefusal(f'S-G28 {e}')


def _record_dropped(d, gone, omission):
    _write_csv(os.path.join(d, OMISSION_DROPPED), OMISSION_DROPPED_COLS, gone)
    omission.dropped = dict(collections.Counter(g['file'] for g in gone))
    return omission.dropped


def _bg():
    """wraps/builder_grouping (stdlib only): the ONE reading of the deep-omission decision table (Omission), the builder's
    and the grouping's."""
    from exopipe.phase3.lib.catalog.wraps import builder_grouping
    return builder_grouping


def omission_of(path):
    """The 10-minute deep-omission decision table named by --group-omission (the omit stage's --out directory: its
    deep_omission.csv; or the table's own path) as an Omission (one read of the table and of its coverage record: sha256 and
    content from the same bytes). A missing or unreadable table or coverage record, a table without the columns lst, band,
    night, stokes, verdict or without a row, or a coverage record that does not match it, REFUSES (S-G28)."""
    if not path:
        raise StageRefusal('S-G28 no deep-omission decision table: the 10-minute grouping needs --group-omission <the omit '
                           'stage\'s --out> (`exopipe3 catalog --tier sublst --stages omit --lsts <every grouped LST> --out '
                           'DIR`) - REFUSING, never "no omission"')
    p = os.path.abspath(path)
    if os.path.isdir(p):
        p = os.path.join(p, OMISSION_TABLE)
    try:
        return _bg().Omission(p)
    except _bg().Refused as e:
        raise StageRefusal(f'S-G28 {e}')


OMISSION_TABLE = 'deep_omission.csv'           # the omit stage's decision table in its --out (deep_omission.run_tenmin)


def filter_input(src, out_dir, omission):
    """--group-input DIR under the deep omission: DIR's master_catalog.csv and pertie_detections.csv without the rows of
    the OMIT cells into out_dir/grouping_input/; returns their paths. A row of a cell the table does not decide (its coverage
    record) REFUSES, all such cells named (S-G28)."""
    d = os.path.join(out_dir, 'grouping_input')
    os.makedirs(d, exist_ok=True)
    out, gone, unc = [], [], set()
    for name in ('master_catalog.csv', 'pertie_detections.csv'):
        p = os.path.join(src, name)
        if not os.path.exists(p):
            raise StageRefusal(f'--group-input {src}: no {name} - REFUSING')
        with open(p, newline='') as f:
            rd = csv.DictReader(f)
            hdr, rows = list(rd.fieldnames or []), []
            for r in rd:
                k = _omitted(omission, r.get('cand_id'), r.get('stokes'), r.get('lst') or '', unc)
                if k is False:
                    continue
                if k:
                    gone.append(dict(file=name, source=p, cand_id=r.get('cand_id'), lst=k[0], band=k[1], night=k[2],
                                     stokes=k[3]))
                else:
                    rows.append(r)
        out.append(_write_csv(os.path.join(d, name), hdr, rows))
    if unc:
        raise StageRefusal(f'S-G28 {omission.uncovered(unc, "--group-input " + src)}')
    _record_dropped(d, gone, omission)
    return out[0], out[1]


def recorded_omission_ref(grouping_dir, stokes, _rec=None):
    """{path, sha256, cells_path, cells_sha256} the LATEST 10-minute grouping run of Stokes ``stokes`` in grouping_dir recorded
    (meta 'omission'), read from the record only (no file hashed). A latest run that is not done, or one that recorded no
    table or coverage record (grouped before the grouping followed the omission, or before the coverage record), REFUSES."""
    fin, p, r = _rec or _latest_group_record(grouping_dir, stokes)
    if r.get('status') != 'done':
        raise StageRefusal(f'the latest 10-minute grouping run of Stokes {stokes} ({os.path.basename(p)}, {fin}) ended '
                           f'{r.get("status")} - group again before building - REFUSING')
    om = (r.get('meta') or {}).get('omission') or {}
    if not all(om.get(k) for k in ('path', 'sha256', 'cells_sha256')):
        raise StageRefusal(f'S-G28 the latest grouping run of Stokes {stokes} ({os.path.basename(p)}) recorded no deep-omission '
                           f'decision table with its coverage record (it grouped before the grouping followed the omission or '
                           f'its coverage): group again with --group-omission - REFUSING')
    return dict(path=om['path'], sha256=om['sha256'], cells_path=om.get('cells_path') or _bg().cells_path(om['path']),
                cells_sha256=om['cells_sha256'])


def recorded_omission(grouping_dir, stokes, _rec=None):
    """The deep-omission decision table the LATEST 10-minute grouping run of Stokes ``stokes`` recorded, as an Omission read
    ONCE and checked against the recorded sha256 of the table and of its coverage record: what every build of that grouping
    drops. recorded_omission_ref's refusals, and a table or coverage record missing or changed since, REFUSE (StageRefusal) -
    a build never drops by another table than its grouping's, and never drops nothing for want of one."""
    ref = recorded_omission_ref(grouping_dir, stokes, _rec)
    try:
        return _bg().Omission(ref['path'], ref['sha256'], ref['cells_sha256'])
    except _bg().Refused as e:
        raise StageRefusal(f'S-G28 the table the latest grouping run of Stokes {stokes} recorded: {e}')


def grouping_omission(grouping_dir, stokes=('I', 'V')):
    """THE deep-omission decision table of a 10-minute grouping: the one Omission the latest runs of every Stokes in ``stokes``
    recorded (read once). Stokes groupings filtered by different tables (path or sha256 of the table or of its coverage record)
    REFUSE - one cumulative stands on one omission (recorded_omission's refusals apply)."""
    refs = {S: recorded_omission_ref(grouping_dir, S) for S in stokes}
    first = refs[stokes[0]]
    bad = [S for S in stokes if refs[S] != first]
    if bad:
        raise StageRefusal('S-G28 the 10-minute groupings in ' + grouping_dir + ' were filtered by different deep-omission '
                           'decision tables: ' + '; '.join(f'{S}: {refs[S]["path"]} sha256 {refs[S]["sha256"][:12]} coverage '
                                                           f'{refs[S]["cells_sha256"][:12]}' for S in stokes)
                           + ' - group every Stokes again in one run - REFUSING')
    try:
        return _bg().Omission(first['path'], first['sha256'], first['cells_sha256'])
    except _bg().Refused as e:
        raise StageRefusal(f'S-G28 the table the grouping {grouping_dir} recorded: {e}')


def present_floor_list(grouping_dir, stokes):
    """The sha256 of the below-floor list (wraps/builder_grouping, module text) of the table the latest 10-minute grouping run of
    any Stokes in ``stokes`` was made with, or was refused for not having (its record's meta 'floor_list'); '' without one, or
    without a grouping. From the records only."""
    for S in stokes:
        try:
            sha = (_latest_group_record(grouping_dir, S)[2].get('meta') or {}).get('floor_list')
        except StageRefusal:                      # no grouping of this Stokes yet
            continue
        if sha:
            return sha
    return ''


def nights_left_out(grouping_dir):
    """[(LST, night directory)] that the switch's regroup left out of the 10-minute grouping (switch_nights) and that no later run
    has taken in: the latest run's meta 'nights_left_out', kept from run to run as the below-floor list is. [] without any."""
    out = []
    for S in ('I', 'V'):
        try:
            m = _latest_group_record(grouping_dir, S)[2].get('meta') or {}
        except StageRefusal:                      # no grouping of this Stokes yet
            continue
        out += [(L, os.path.abspath(D)) for L, D in m.get('nights_left_out') or []]
    return sorted(set(out))


def switch_nights(present, cfg=None):
    """([(LST, night directory)] the switch's regroup takes in, [(LST, night directory)] it leaves out) of the present grouping's
    record ``present``: its night directories in their order, without those of search_sublst.SWITCH_NIGHTS_LEFT_OUT."""
    skip = {(L, n) for L, ns in (cfg or _cfg()).search_sublst.SWITCH_NIGHTS_LEFT_OUT.items() for n in ns}
    m = present.get('meta') or {}
    nd = [(L, os.path.abspath(D)) for L, D in m.get('input_nights') or []]
    before = [(L, os.path.abspath(D)) for L, D in m.get('nights_left_out') or []]
    off = [x for x in nd if (x[0], os.path.basename(x[1])) in skip]
    return [x for x in nd if x not in off], sorted(set(before + off))


# ---- THE 10-MINUTE SWITCH'S REGROUP (docs/specs/tenmin_switch.md, route R1) --------------------------------------------
# After the promotion of the re-searched cells, the all-nights rebuild of the re-searched LSTs and the re-rate (the splice,
# lib/catalog/deep_omission.splice_tenmin), the tier-wide grouping is recomputed once in regroup mode over every LST's
# catalog directory and the present grouping's night directories, filtered by the splice table. Under its key the run
# regroups EXACTLY those inputs (regroup_key_refusal) while holding the per-hour items' lock; a run that does not end done
# leaves the grouping standing on the record it replaced (incremental_sublst._keep_last_done, as a per-hour item does).
REGROUP_KEY = 'catalog:sublst:regroup'        # its allowance key (cli.PERHOUR_BACKFILLS)
REGROUP_REPLACED = 'replaced'                 # _records/catalog/<this>/: the present record the regroup replaced, kept


def regroup_present(out):
    """(record path, its bytes, the record) of the present 10-minute grouping in ``out``, as the switch's regroup replaces
    it: the LATEST group record of Stokes I and of Stokes V must be ONE record (one run grouped both), done, with both tables
    as it recorded them (recorded_table). StageRefusal otherwise."""
    ri, rv = _latest_group_record(out, 'I'), _latest_group_record(out, 'V')
    if ri[1] != rv[1]:
        raise StageRefusal(f'the latest Stokes I and V groupings in {out} are different records ({os.path.basename(ri[1])}, '
                           f'{os.path.basename(rv[1])}): the regroup replaces one grouping of both Stokes')
    for S in ('I', 'V'):
        recorded_table(out, S, _rec=ri)
    with open(ri[1], 'rb') as f:
        data = f.read()
    rec = json.loads(data.decode('utf-8'))
    if rec != ri[2]:
        raise StageRefusal(f'{ri[1]} changed while it was read')
    return ri[1], data, rec


def _kv_dirs(vals, what):
    out = []
    for x in vals or []:
        if '=' not in x:
            raise StageRefusal(f'{what} {x!r}: LST=DIR')
        from exopipe.phase3.core import cells
        k, v = x.split('=', 1)
        out.append((cells.parse_lst(k), os.path.abspath(v)))
    return out


def regroup_key_refusal(args, out, lsts, stokes, present, cfg=None):
    """Under the switch's regroup key (REGROUP_KEY): None when this run regroups exactly the present grouping's inputs on
    the switch's splice table, else the reason. ``present``: regroup_present's record.
    (1) --out is the 10-minute grouping directory (sublst_dir); every LST (no --lsts) and both Stokes are grouped;
    (2) --group-lst-dir names every LST once, each its catalog directory (lib/catalog/tier_sublst.lst_catalog_dir);
    (3) --group-night-dir is the present record's night directories exactly, in their order, without the nights the switch leaves
        out (switch_nights); none of those has rows in its LST's catalog directory;
    (4) --group-omission is the splice table (<paths.TRANSIENTS_ROOT>/deep_omission.SPLICE_DIR/deep_omission.csv) as its
        splice record (deep_omission.SPLICE_RECORD) names it, the record's parent is the table the present grouping
        recorded, its content test passes (deep_omission.splice_check), and each re-rated LST's --group-lst-dir is the
        directory the splice rated, holding the finished all-nights rebuild (tier_sublst.allnights_built_refusal);
    (5) O1: no (LST, night) of a night directory has rows in that LST's catalog directory (the night would be grouped twice);
    (6) every cell of those directories holds exactly the detections the splice table's coverage record lists for it, and
        every covered cell with detections is among them - the table rated exactly what is grouped (it keeps the verdicts of
        the nights left out: their cells are the only ones it may hold beyond it);
    (7) the splice table's below-floor list was made for exactly those directories, from their tables as they are now
        (deep_omission.floor_refusal): no detection below the elevation floor is grouped, whichever directory it is in."""
    from exopipe.phase3.core import cells
    from exopipe.phase3.lib.catalog import deep_omission as DO
    from exopipe.phase3.lib.catalog import tier_sublst as TS
    cfg = cfg or _cfg()
    if os.path.abspath(out) != os.path.abspath(sublst_dir(cfg)):
        return f'--out {out} is not the 10-minute grouping directory {sublst_dir(cfg)}'
    if list(lsts) != list(cells.LSTS) or list(stokes) != ['I', 'V']:
        return f'the regroup groups every LST and both Stokes (LSTs {",".join(lsts)}; Stokes {",".join(stokes)})'
    ld = _kv_dirs(getattr(args, 'group_lst_dir', None), '--group-lst-dir')
    arm = cfg.catalog_sublst.ARM
    want = [(L, os.path.abspath(TS.lst_catalog_dir(L, arm))) for L in cells.LSTS]
    if sorted(ld) != want:
        bad = sorted(set(ld) ^ set(want))
        return ('--group-lst-dir must name every LST once, each its catalog directory: ' +
                '; '.join(f'{L}={D}' + (' (not given)' if (L, D) in want else ' (not its catalog directory)')
                          for L, D in bad[:6]))
    ld = dict(ld)
    nd = _kv_dirs(getattr(args, 'group_night_dir', None), '--group-night-dir')
    pn, left = switch_nights(present, cfg)
    if nd != pn:
        return (f'--group-night-dir must be the present grouping\'s {len(pn)} night director(ies) exactly, in order'
                + (f', without the {len(left)} the switch leaves out ({", ".join(f"{L} {os.path.basename(D)}" for L, D in left)})'
                   if left else '') + f' (given {len(nd)}; first difference: ' + next((f'#{i + 1} {a} vs {b}' for i, (a, b) in
                                                                 enumerate(zip(nd + [None] * len(pn), pn + [None] * len(nd)))
                                                                 if a != b), '?') + ')')
    om = omission_of(getattr(args, 'group_omission', None))
    sdir = os.path.join(cfg.paths.TRANSIENTS_ROOT, DO.SPLICE_DIR)
    if om.path != os.path.join(sdir, OMISSION_TABLE):
        return f'--group-omission {om.path} is not the switch\'s splice table {os.path.join(sdir, OMISSION_TABLE)}'
    rp = os.path.join(sdir, DO.SPLICE_RECORD)
    try:
        with open(rp) as f:
            srec = json.load(f)
    except (OSError, ValueError) as e:
        return f'the splice record {rp}: {type(e).__name__}: {e}'
    if srec.get('table') != om.ref():
        return f'the splice record {rp} names another table than {om.path} as it is now (path or sha256)'
    keys = ('path', 'sha256', 'cells_path', 'cells_sha256')
    pref = {k: ((present.get('meta') or {}).get('omission') or {}).get(k) for k in keys}
    if {k: (srec.get('parent') or {}).get(k) for k in keys} != pref:
        return (f'the splice was made from {(srec.get("parent") or {}).get("path")} (sha256 '
                f'{str((srec.get("parent") or {}).get("sha256"))[:12]}), not from the table the present grouping recorded '
                f'({pref["path"]}, sha256 {str(pref["sha256"])[:12]}): splice again from the present table')
    msgs, _n, _d = DO.splice_check(rp)
    if msgs:
        return f'the splice\'s content test fails: {"; ".join(msgs[:3])}'
    for L in srec.get('lsts') or []:
        sd = os.path.abspath((srec.get('lst_dirs') or {}).get(L) or '')
        if sd != ld.get(L):
            return f'{L}: the splice rated {sd or "no directory"}, the regroup is given {ld.get(L)}'
        why = TS.allnights_built_refusal(sd)
        if why:
            return f'{L}: {why}'
    reader, have, mine = DO.Reader(), collections.Counter(), {}
    for L, D in sorted(ld.items()) + nd:
        n, bad = DO.dir_cells(D, reader)
        if bad:
            return f'{D}: {len(bad)} detection(s) whose cand_id names no cell, e.g. {bad[0]}'
        mine[(L, D)] = n
        for k, v in n.items():
            have[k] += v
    twice = sorted({(L, k[2]) for L, D in nd for k in mine[(L, D)] if any(c[2] == k[2] for c in mine[(L, ld[L])])})
    if twice:
        return ('O1: night(s) of a --group-night-dir with rows in the LST\'s catalog directory (they would be grouped twice): '
                + ', '.join(f'{L} {n}' for L, n in twice[:8]))
    off = {(L, os.path.basename(D)) for L, D in left}
    kept = sorted({(k[0], k[2]) for k in have} & off)
    if kept:
        return ('night(s) the switch leaves out with rows in the LST\'s catalog directory: '
                + ', '.join(f'{L} {n}' for L, n in kept))
    cov = {k: int(v or 0) for k, v in om.detections.items() if (k[0], k[2]) not in off}
    diff = sorted(k for k in set(have) | {k for k, v in cov.items() if v} if have.get(k, 0) != cov.get(k, 0))
    if diff:
        return (f'{len(diff)} cell(s) whose detections in the grouped directories differ from the splice table\'s coverage '
                f'record (the table did not rate what is grouped): ' + ', '.join(
                    f'{"_".join(k)} {have.get(k, 0)} vs {cov.get(k, "not covered")}' for k in diff[:6]))
    return DO.floor_refusal(srec, ld, nd)


def _regroup_checked(args, out, lsts, stokes, held):
    """The switch's regroup under its key, before its unit: the items' lock ``held`` (incremental_sublst.night_lock, no
    wait) taken, the present record read (regroup_present) and the run checked (regroup_key_refusal). Refuses
    (record.Refusal, no unit record) otherwise. Returns regroup_present's (path, bytes, record)."""
    from exopipe.phase3.core.record import Refusal
    why = None
    if os.path.abspath(out) != os.path.abspath(sublst_dir()):
        why = f'--out {out} is not the 10-minute grouping directory {sublst_dir()}'
    else:
        try:
            if held is not None:
                held.__enter__()
            present = regroup_present(out)
            why = regroup_key_refusal(args, out, lsts, stokes, present[2])
        except StageRefusal as e:
            why = str(e)
    if why:
        why = why[:-len(' - REFUSING')] if why.endswith(' - REFUSING') else why
        raise Refusal(f'the 10-minute switch\'s regroup under its key {REGROUP_KEY!r}: {why} - REFUSING')
    return present


def run(args, run):
    """`exopipe3 catalog --tier sublst --stages group`: one unit '<label>.group' grouping each Stokes of the cumulative - the
    published LST runs of --lsts (default: every LST), or --group-input DIR."""
    m = mode()
    label = getattr(args, 'run_label', None) or 'Run_SLSTB'
    out = os.path.abspath(run.out_root)
    src = getattr(args, 'group_input', None)
    stokes = [s.strip() for s in (getattr(args, 'group_stokes', None) or 'I,V').split(',') if s.strip()]
    from exopipe.phase3.core import cells
    raw = getattr(args, 'lsts', None)
    lsts = [cells.parse_lst(x) for x in cells.expand(raw or ','.join(cells.LSTS), universe=cells.LSTS, kind='LST')]
    key = getattr(_cfg(), 'allow_key', None) == REGROUP_KEY
    if run.dry_run:
        if key:                               # the key's checks read only: the dry run refuses as the run would
            _regroup_checked(args, out, lsts, stokes, None)
        print(f'[{label}.{STAGE}] tier sublst: grouping {m!r}; input '
              + (src if src else f'the published LST runs {lsts[0]}..{lsts[-1]} ({len(lsts)})')
              + f' after the deep omission {getattr(args, "group_omission", None) or "(none named: the unit refuses, S-G28)"}'
              + f'; out {out} (state in the same directory); Stokes {",".join(stokes)}'
              + (f'; the switch\'s regroup ({REGROUP_KEY!r}): its checks pass now' if key else ''))
        return 0
    from exopipe.phase3.core.record import NoInput
    held = present = u = None
    if key:
        from exopipe.phase3.lib.catalog import incremental_sublst as IS
        held = IS.night_lock(out, 0, "the 10-minute switch's regroup")
    try:
        if key:
            present = _regroup_checked(args, out, lsts, stokes, held)
            kept = os.path.join(os.path.dirname(present[0]), REGROUP_REPLACED,
                                f'{os.path.basename(present[0])[:-5]}.{time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())}.json')
            placement.make_dirs(os.path.dirname(kept))
            with placement.atomic(kept) as tmp, open(tmp, 'wb') as f:
                f.write(present[1])
        with run.unit(f'{label}.{STAGE}', tier='sublst', stage=STAGE) as u:
            u.meta['mode'] = m.as_dict()
            u.meta['stokes'] = stokes
            if key:                           # what the regroup replaced (the content test of the switch reads it)
                u.meta['switch_regroup'] = dict(replaced=present[0], replaced_sha256=hashlib.sha256(present[1]).hexdigest(),
                                                replaced_kept=kept, replaced_omission=present[2]['meta']['omission']['path'],
                                                replaced_omission_sha256=present[2]['meta']['omission']['sha256'])
                u.meta['nights_left_out'] = [list(x) for x in switch_nights(present[2])[1]]
            if not m.design_b:
                raise NoInput("catalog_grouping.GROUPING = 'production': production groups per LST in the builder and joins "
                              "LSTs by J-name (the parity file) - no grouping stage")
            lock = _Lock(os.path.join(out, UNIT_LOCK), 'the 10-minute grouping')
            try:
                if getattr(args, 'group_mode', None) != 'audit':
                    refuse_in_audit_switch(out)
                lock.__enter__()              # the whole unit: one grouping of the shared 10-minute state at a time (F2)
            except StageRefusal as e:
                u.refuse(str(e))
            try:
                _run_tenmin_unit(args, u, m, label, out, src, stokes, lsts, cells)
            finally:
                lock.__exit__()
    finally:
        if key and present is not None and (u is None or u.status != 'done'):
            from exopipe.phase3.lib.catalog import incremental_sublst as IS
            moved = IS._keep_last_done(out, u, present[:2])
            print(f'the switch\'s regroup ended {u.status if u is not None else "before its unit"}: its record moved to '
                  f'{moved}; the grouping stands on {present[0]} as it was', flush=True)
        if held is not None:
            held.__exit__()
    return None


def _run_tenmin_unit(args, u, m, label, out, src, stokes, lsts, cells):
    """the body of the 10-minute group unit (run holds the unit lock)"""
    try:
        off = [tuple(x) for x in u.meta.get('nights_left_out') or nights_left_out(out)]
        if off:
            u.meta['nights_left_out'] = [list(x) for x in off]      # as the list: kept in the record of a refused run too
        had = present_floor_list(out, ('I', 'V'))
        if had:
            u.meta['floor_list'] = had            # kept in the record of a refused run too
        omission = omission_of(getattr(args, 'group_omission', None))
        if omission.floor_sha256:
            u.meta['floor_list'] = omission.floor_sha256
        elif had:
            raise StageRefusal(f'S-G28 {omission.path} has no below-floor list, the table of the present grouping has one (sha256 '
                               f'{had[:12]}): the detections below the elevation floor it drops would come back - run the omit '
                               f'stage again - REFUSING')
        for p in omission.files():
            u.add_input(p)
        if src:
            for n in ('master_catalog.csv', 'pertie_detections.csv'):
                u.add_input(os.path.join(src, n))
            mc, pt = filter_input(src, out, omission)
            u.meta['input'] = src
        else:
            ld = {}
            for x in getattr(args, 'group_lst_dir', None) or []:
                if '=' not in x:
                    raise StageRefusal(f'--group-lst-dir {x!r}: LST=DIR - REFUSING')
                k, v = x.split('=', 1)
                ld[cells.parse_lst(k)] = os.path.abspath(v)
            nd = []
            for x in getattr(args, 'group_night_dir', None) or []:
                if '=' not in x:
                    raise StageRefusal(f'--group-night-dir {x!r}: LST=DIR - REFUSING')
                k, v = x.split('=', 1)
                nd.append((cells.parse_lst(k), os.path.abspath(v)))
            mc, pt, runs = assemble_tenmin_input(lsts, out, lst_dirs=ld, night_dirs=nd, omission=omission)
            u.meta['input'] = {L: R for L, R in runs.items()}
            if nd:
                u.meta['input_nights'] = [[L, D] for L, D in nd]
            left = [list(x) for x in off if x not in nd]
            if left:                              # until a run takes them in
                u.meta['nights_left_out'] = left
                u.note('nights left out of the grouping since the 10-minute switch: ' + ', '.join(f'{L} {D}' for L, D in left))
            else:
                u.meta.pop('nights_left_out', None)
            for R in list(runs.values()) + [D for _, D in nd]:
                u.add_input(os.path.join(R, 'master_catalog.csv'))
                u.add_input(_pertie_of(R))
    except StageRefusal as e:
        u.refuse(str(e))
    # what every build of this grouping drops (recorded_omission): the decision table, read once above
    u.meta['omission'] = dict(omission.ref(), decisions=omission.decisions, omit_keys=len(omission.keys),
                              cells=len(omission.cells), lsts=omission.lsts, dropped=omission.dropped,
                              record=os.path.join(out, 'grouping_input', OMISSION_DROPPED))
    u.note(f'deep omission: {omission.path} (sha256 {omission.sha256[:16]}; {len(omission.keys)} OMIT keys of '
           f'{omission.decisions} decisions): dropped ' + (', '.join(f'{n} {k}' for k, n in sorted(omission.dropped.items()))
                                                          or 'no row'))
    for p in (mc, pt):
        if not os.path.exists(p):
            u.refuse(f'grouping input {p} is missing')
        u.add_input(p)
    grouped = {}
    for S in stokes:
        if S not in ('I', 'V'):
            u.refuse(f'--group-stokes {S}: I and/or V')
    order, reserved = naming_order(stokes)
    for S in order:
        from exopipe.phase3.lib.catalog import known_source_windows as KW, tests_grouping as TG
        try:
            det = grouped[S] = load_det('10min', S, mc, pt)
            paths, summ, _res = run_group(det, '10min', S, out, out, f'{label}.{STAGE}', dict(master_catalog=mc, pertie=pt),
                                          group_mode=getattr(args, 'group_mode', None),
                                          new_state=bool(getattr(args, 'group_new_state', False)),
                                          check=lambda pp, S=S: TG.failures(pp, tier='10min', stokes=S, input=mc),
                                          reserved_names=reserved.get(S),
                                          partition=getattr(args, 'group_partition', None))
        except (StageRefusal, G.GroupingRefused) as e:
            u.refuse(f'{S}: {e}')
        u.meta.setdefault('summary', {})[S] = summ['counts']
        u.add_output(paths['detections'], 'grouping_table', tier='10min', stokes=S, input=mc)
        u.add_output(paths['state'], 'grouping_state', tier='10min', stokes=S, table=paths['detections'])
        # what the LST builds check (recorded_table): this run's table and its sha1, recorded only on success
        u.meta.setdefault('tables', {})[S] = dict(path=paths['detections'], sha1=paths['detections_sha1'])
        u.note(f"{S}: {summ['counts']['detections']} detections -> {summ['counts']['identities']} identities, "
               f"{summ['counts']['multiples']} multiples ({summ['counts']['identities_in_multiples']} identities); "
               f"table sha1 {paths['detections_sha1'][:12]}; {KW.words(summ['known_sources'])}")
    link_unit(u, out, '10min', grouped)


def link_unit(u, out, tier, have=None):
    """the cross-Stokes link of the groupings under out (lib/catalog/stokes_link.py; R-GREGG-20261124-CROSS-STOKES-LINK-TEST-
    APPROVED), after any grouping run: both Stokes' present tables (the one grouped now and the other as it stands) -> out/
    stokes_link/; a refusal refuses the unit with gate S-G27 (the readers merge on the link: a stale link must not stand
    beside a new table; a shared display name, a broken merge chain, a missing state or table). have: {S: det} the unit just
    grouped (the very detections; the other Stokes' are loaded from its grouping summary's inputs). With one Stokes grouped
    there is nothing to link: (None, None), noted (the readers ask for a link only when both are)."""
    from exopipe.phase3.lib.catalog import stokes_link as SL
    one = SL.grouped_stokes(out) | set(have or ())
    if one != {'I', 'V'}:                       # one Stokes grouped so far: nothing to link (the readers need no link then)
        u.meta['stokes_link'] = None
        u.note(f'cross-Stokes link: only Stokes {sorted(one)} grouped under {out} - nothing to link until the other is grouped')
        return None, None
    try:
        paths, counts = SL.run_link(SL.dets_of_tables(out, tier, have), out, tier)
    except SL.LinkRefused as e:
        u.refuse(f'S-G27 cross-Stokes link: {e}')
    u.meta['stokes_link'] = counts
    u.add_output(paths['links'], 'stokes_link', tier=tier)
    u.note(f"cross-Stokes link: {counts['linked_pairs']} linked I/V pairs in {counts['components']} components "
           f"({counts['ambiguous_components']} ambiguous: one-to-many) of {counts['identities_I']} I and "
           f"{counts['identities_V']} V identities")
    return paths, counts
