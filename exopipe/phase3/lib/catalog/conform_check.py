"""B-02 steps 2 and 4 (plan/wave2/B02_DESIGN.md "Steps 2 and 4"; R-GREGG-20261013-REFACTOR-SHEET-DADMIT-B01-B02-B03-B05-B30-B32
B-02 (a), R-GREGG-20261014-REFACTOR-DECISIONS-LIST-RECOMMENDATIONS item 5): with every removal rule run once, in the search
(search_detect.REMOVAL_RULES 'once-in-search'), the deep main chain's publish conformance only checks (catalog_conform.MODE
'check'), and the cross-cell pulsar groups are a stage of their own between the merge and the check. Under 'remove'
(production; the parity file) deep_chain.st_conform runs p3s2_conform.py as today and neither function here runs.

Both read the attempts the merge MERGED - the harvest manifest less the attempts the merge refused as stale (deep_chain
writes that list, MERGED_ATTEMPTS, and refuses 'check' when the merge skipped an unharvested attempt).

pulsars(U, manifest, label): the pulsar stage. The merged catalog and, per merged attempt, the search's table decisions that
name a pulsar (table_pulsar_decisions.csv: kept as the pulsar's parent, or cut although it lies within a beam) and the
gate-ledger rows of the cut ones (a cut on a row line left out: production's line removed it before its table, Gregg
2026-12-18, option (d)); the groups are production's (removal_rules.pulsar_consistency): a group consistent with
its pulsar gets its cut detections back - rows built from their ledger rows, as the v110 re-admission builds one, the ID
<S>R_<lst>_<date>_<band>_<pixel> in the catalog's shape (the VM_ rows' fields: downstream reads the LST from field 2) - and an
inconsistent one loses its pulsar-exempted detections. Writes <U>/master_catalog.csv (the merged rows, changed only so, in the
merged columns - deep_chain.ensure_master gives every stage its predecessor's recorded catalog), PULSAR_RECORD (every row it
changed, with its words - the check puts them in the restored rows' conform_note), PULSAR_REMOVED (the rows it removed, with
their reason) and PULSAR_GROUPS (every group: pulsar, members, separation, 99 % radius, consistent).
Option B: on an adopted night of an attempt (its adoption.json; the judge-again below) production's search kept, as
a final, a detection today's table cuts - its decision has no 'table' ledger row; its catalog row joins the groups IN
PLACE as a table-cut detection: a consistent group keeps it (PULSAR_RECORD action 'kept': the check then makes no
table finding of it, its words the row's conform_note), else it stays for the check, whose judge-again removes it by
the table.

check(U, manifest, label, merged): the check. It refuses, before reading a row, a run with an attempt neither searched
under 'once-in-search' at the current RULES_VERSION nor adopted at it (option B,
R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED: an archived attempt with its adoption overlay, or an attempt appended
to one - adoption(); an archived attempt's records production's search did not write are read from its overlay, _rec).
Then every removal rule is re-evaluated, from what the run recorded and
today's inputs, in both directions: (a) every catalog row, final detection and searched frame passes every rule; (b) every
detection or frame the search removed by one of them is still removed, and every night it left out as excluded by
data_decisions (its record, refusals/<cell>_datadecisions_excluded.csv) is excluded still or has a frame in the attempt
(an append took it up) - else a lifted exclusion is a night never searched. A ledger row is evaluated where the search
evaluated it: its pixel's sky position on its frame's grid (5 decimals - the catalog's position), the frame's own time
block and BMAJ, the noise the search recorded for the frame (frame_noise.csv), the rules in the search's order (elevation
floor, Jupiter track, bright-source table, row line - the row line counted in production's order, before those three rules,
their removals included (line_members: Gregg 2026-12-18, option (d)); the pulsar stage restores no table cut on a line). The
search's own gates are not re-run (size above 8 sigma among
them: the ledger holds its inputs rounded, and production's deep conformance runs no size step); the axis ratio is checked
at the search's limit on the finals and production's own computation on the catalog rows. Under the size / axis rule at
every S/N (R-GREGG-20261022-ALL-APPROVED-SIZE-GATE-READMISSION-SUBAGENTS; lib/search/size_rule) the attempts must share the
configured rule (their size_rule.json, its deep Full-band size test included; refused before any row otherwise), a final must
carry the rule's own passing verdict (its recorded excesses, size_rule.final_findings - in the deep Full band under
search_detect.FULL_BAND_SIZE 'off' its axis alone, R-REFACTOR-20261104-AXIS-RULE-ALONE-FULLBAND-SIZE-OFF-FROM-PULSARS),
production's fixed size limit on the catalog rows only flags, and production's fixed AXIS step (axis ratio > 2.0 x beam above
8 sigma: the 2.0 value of R-AXIS-RATIO-REMOVAL-ABOVE-8SIGMA, superseded by R-SIZE-AXIS-GATE-1.5-RATIFIED, kept in production's
code) follows catalog_conform.CONFORM_AXIS_UNDER_RULE: 'replace' (ruled, the same 2026-11-04 decision: the rule alone) - kept
and flagged; 'second_gate' - production's behavior (the parity file): the step stands as a second gate, as in every production
conformance of the tier (the multiples fork, 10-minute S-G13): this check REMOVES the catalog rows it removes, in its words,
into master_catalog_removed.csv (counted in the printed line).
The judge-again (option B; OPTB_CATALOG_PLAN 2b, J1 - a behavior of MODE 'check', keyed by adoption.json): an
adopted attempt's adopted nights were searched under production's rules, so a rule's direction-(a) finding dated on
one of the attempt's adopted nights of its Stokes is not a finding but a REMOVAL - at the frame level (daytime,
excluded, noise) every catalog row of the frame (the pulsar stage's restored rows included), at the final level
(elevation floor, Jupiter track, table, row line) the catalog row the final backs (match), at the catalog level
(duplicate, excluded) that row - into master_catalog_removed.csv with production's words for the first rule in
production's order (JUDGE_AGAIN_ORDER; removal_reason: the declared templates of tests_per_instant), each decision
listed in JUDGE_AGAIN_REPORT (level, rule, cell, night, Stokes, cand_id, position, the check's words, the attempt,
and the row's SERVED STATE: in the served run's catalog or removed rows, its selections, its sources and their
survivors - SERVED_COLS; the served run is the version the deep run's pointer names when the chain writes its work
directory, served_run; none, and the words why, for a run written in place or a scratch pass).
A row removed so leaves its 'unbacked' finding too (production's backing test comes after its rules). Every other
finding stays one and refuses: direction (b) (a lifted exclusion among them), 'record', the size / axis rule's and
production's fixed steps (the adopted nights' search applied the rule itself), 'frame', 'unbacked', 'unpublished',
and any finding on an appended night or of an attempt searched under 'once-in-search'.
The Sun limits (rules 'sun limits' and 'sun limits (part of the image)'; Gregg 2026-12-27: results already found in twilight go,
R-GREGG-20261227-MINUS-12-MINUS-18-ALSO-REMOVES-RESULTS-ALREADY-FOUND-IN-TWILIGHT): a searched frame outside them is no
finding, on any night and of any attempt - its catalog rows are REMOVED the same way, and nothing is searched again for it.
The Stokes V size limits judged again (rule 'size', the last of JUDGE_AGAIN_ORDER; Gregg 2026-12-25, answer 6:
R-GREGG-20261225-THIRTEEN-ANSWERS-SWITCHES-SIZE-LIMITS-CHECKS-MULTIPLES-TABLES-STAND-DIFFRACTIVE-SCALE-FROM-SOURCE-MOTION): a
Stokes V attempt searched under a superseded product (search_detect.SIZE_ENVELOPE_V_JUDGED_AGAIN) is not searched again. Every
detection of it that passes the other rules - each night, adopted or appended, and the pulsar stage's restored and kept rows -
is judged by the configured product from the size, axis ratio and S/N its ledger row records (size_rule.judge_recorded), and one
over the limits is REMOVED the same way; one without those values refuses. Not judged here: a detection the old product
removed and the configured one would keep, since the search's later gates never measured it, and a row line or pulsar group that
counted a row removed here. Both wait for a FULL search of the cell (`search --tier deep --cells <cell> --fresh`); the per-hour
chain's append does not bring them in (docs/specs/deep_size_limits.md). The first are counted: v_size_limits 'waiting', printed.
Any finding: CHECK_REPORT written, REFUSED
(nothing published; an earlier pass's JUDGE_AGAIN_REPORT removed). Else production's outputs with nothing removed
but the judge-again's and the second gate's rows - master_catalog_asrun.csv (a copy of ``merged``, the merge's
output), master_catalog.csv with the conform columns, master_catalog_removed.csv (the pulsar stage's removals, then the
judge-again's, then the second gate's), JUDGE_AGAIN_REPORT (a header alone when it removed nothing) - and the frame
caches, as p3s2_conform.py writes them; so conformant + removed = as-run + the restored rows, as production's
conformant + removed = as-run + the re-admitted VM_ rows.
Under catalog_grouping.MULTIPLES_TABLES the pass also writes the POOL (multiples_tables.Pool, multiples_table_pool.csv): the
detections the singles' bright-source table alone removes and the table of sources detected more than once keeps, for the
stage 'multiples'. They stay removed here: the pool changes none of the outputs above. The Stokes V size limits judged again
hold for the pool's rows as for the finals.
Not seen: a lifted exclusion of a night the search never had - one the masters build left out as excluded, so the cell
has no residual of it (at most 2,272 of today's excluded cell-nights, in 435 cells: the 2,355 without a residual less 83
with no Phase 2 image of the cell at all; the record covers the 145 with a residual). The master then lacks a night
admissible now, as it lacks a night of new data: the masters' coverage (`status --stale master_coverage`), not the
search's removals (B02_DESIGN.md "Step 3c, first review").

The pulsar stage also RECORDS its evidence, PULSAR_EVIDENCE (the rows within their frame beam of an ATNF pulsar, with the
beam, daytime verdict and position error it used); the per-hour deep night pass (lib/catalog/incremental_deep.py) reads the
all-nights pass's record as FROZEN evidence: the other nights' rows join the groups and take no verdict (ruling (1) of
R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS: "no for earlier verdicts"; exclusion is tested live on them).

python -m exopipe.phase3.lib.catalog.conform_check pulsars <U> <merged attempts> <label> [<frozen evidence> <night>]
python -m exopipe.phase3.lib.catalog.conform_check check <U> <merged attempts> <label> <merged catalogue> [<pulsar record>
    <pulsar removed>]   (deep_chain passes the pulsar stage's recorded copies)
The chain hands its config overrides to the child in OVERRIDES_ENV (applied as forwarded overrides the step authorized).
"""
import collections
import csv
import json
import math
import os
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from exopipe.common import sun_limits
from exopipe.phase3.config import CFG
from exopipe.phase3.core import placement
from exopipe.phase3.lib.catalog import multiples_tables as MT
from exopipe.phase3.lib.search import removal_rules as RR
from exopipe.phase3.lib.search import size_rule as SZ

MODES = ('check', 'remove')                       # catalog_conform.MODE
CHECK_REPORT = 'conform_check.csv'                # every finding of a refused check
CHECK_COLS = ['direction', 'rule', 'lst', 'scope', 'stokes', 'date', 'pix_x', 'pix_y', 'ra', 'dec', 'cand_id', 'words']
JUDGE_AGAIN_REPORT = 'conform_judged_again.csv'   # option B: every removal a passing check made on an adopted night
# the SERVED STATE of each removal (OPTB_CATALOG_PLAN 2b and item 4, T3): the run the pass replaces, as served - its
# version's directory (served_run), or 'none (<why>)'; the row's place in it: a row of master_catalog.csv ('catalog'),
# of master_catalog_removed.csv ('removed', with its served_removal_reason), or neither ('absent'); the selections
# holding it (selected_<key>.csv, SERVED_SELECTED); the sources it is a member of (<catalog>/<band>:<source_id>, from
# each SERVED_SOURCE_DIRS directory's <band>_source_members.csv) and those of them that survive (<band>_sources_
# survivors.csv; <catalog>/<band>:<source_id>=<identity_id>). Read by served_state; a judgment with no row:
# served_run only.
SERVED_COLS = ['served_run', 'served_row', 'served_removal_reason', 'served_selected', 'served_sources',
               'served_survivors']
SERVED_SELECTED = ('all', 'V_sb', 'V_wb', 'I_sb', 'I_wb')                  # selected_<key>.csv; 'all' required
# (catalog, directory, required): the main catalogs (the sb and wb pages' sources), the multiples views, and the forced
# sets the served deep pages show (pages.PAGE_SETS['deep'])
SERVED_SOURCE_DIRS = (('V', 'source_catalogs_V', True), ('I', 'source_catalogs_I', True),
                      ('V_multi', 'views/source_catalogs_V_multi', False),
                      ('I_multi', 'views/source_catalogs_I_multi', False),
                      ('V_fsb', 'source_catalogs_V_fsb', False), ('V_fwb', 'source_catalogs_V_fwb', False),
                      ('I_fsb', 'source_catalogs_I_fsb', False), ('I_fwb', 'source_catalogs_I_fwb', False))
JUDGE_AGAIN_COLS = ['level', 'rule', 'lst', 'scope', 'stokes', 'date', 'cand_id', 'ra', 'dec', 'removal_reason',
                    'words', 'attempt'] + SERVED_COLS
PULSAR_RECORD = 'pulsar_stage.csv'                # every catalog row the pulsar stage restored or removed
PULSAR_RECORD_COLS = ['action', 'lst', 'scope', 'stokes', 'date', 'pix_x', 'pix_y', 'ra', 'dec', 'cand_id', 'words']
PULSAR_GROUPS = 'pulsar_groups.csv'               # every group the stage judged
PULSAR_GROUP_COLS = ['pulsar', 'n', 'members', 'sep_arcsec', 'r99_arcsec', 'consistent', 'grouping']   # grouping: across-epoch (may rescue) / per-epoch (alone may remove)
PULSAR_REMOVED = 'master_catalog_pulsar_removed.csv'   # the rows the pulsar stage removed, each with its removal_reason
# THE PULSAR EVIDENCE (per-hour deep catalog, plan/designs/ROW64_DEEP_PER_HOUR_CATALOG_DESIGN_20261126.md option A, steps 3 and 5;
# the 10-minute tier's wraps/conform_noise.py EVIDENCE_* in the deep stage's terms): every row the stage judged that lies within
# its frame beam of an ATNF pulsar, or that a table note names a pulsar for - its catalog strings, the frame beam (deg,
# repr(float); '' = the beam look-up refused the frame), the frame's daytime verdict ('' = admitted; 'x' = no frame time), the
# position error the groups use (arcsec, repr(float); '' = not computable), the pulsar its table note names, and the removal
# rules version it was judged under. Written by every pass (record); a night pass reads the all-nights pass's (frozen).
PULSAR_EVIDENCE = 'pulsar_evidence.csv'
EVIDENCE_COLS = ['cand_id', 'lst', 'band', 'stokes', 'date', 'ra', 'dec', 'snr', 'beam_deg', 'day', 'sig_arcsec', 'note_pulsar',
                 'rules_version']
MERGED_ATTEMPTS = 'merged_attempts.csv'           # the attempts the merge merged (deep_chain writes it in the pulsars stage)
# THE LEFT-OUT ATTEMPTS of a night pass (option B, OPTB_CATALOG_PLAN 2e): the published attempts of the hour its night
# view left out (no frame of the night, night_view.build_deep), each with the night; the check judges their refusal
# rows of the night as it judges a viewed attempt's (deep_chain writes it in the conform stage of a night pass)
LEFT_OUT_ATTEMPTS = 'conform_left_out_attempts.csv'
LEFT_OUT_COLS = ['cell', 'stokes', 'node', 'att', 'dir', 'night']
RESTORED_TAG = 'R'                                # <S>R_<lst>_<date>_<band>_<n>: a restored row (VM_: a v110 re-admission)
OVERRIDES_ENV = 'EXOPIPE3_CONFORM_CHECK_OVERRIDES'   # the chain's config overrides, for the module child
B02_VETOES = ('elevation', 'jupiter-track', 'table', 'row-line')   # the search's removal rules a ledger row names
FRAME_THREADS = 8                                 # parallel header reads (Lustre-bound)


def conform_mode(value=None):
    """catalog_conform.MODE (``value`` checked); an unknown value REFUSES - a typo never selects either."""
    value = CFG.catalog_conform.MODE if value is None else value
    if value not in MODES:
        raise RuntimeError(f'catalog_conform.MODE = {value!r} is not one of {MODES} - REFUSING')
    return value


def is_restored(cand_id):
    """A row the pulsar stage restored (its ID: <S>R_...)."""
    return len(cand_id) > 3 and cand_id[0] in 'IV' and cand_id[1:3] == f'{RESTORED_TAG}_'


class Refused(SystemExit):
    """A refusal of the stage: exit status 2 with the reason (core.legacy.run maps it to a refused unit)."""
    def __init__(self, msg, quiet=False):
        self.reason = msg
        if not quiet:
            print(f'REFUSED: {msg}', flush=True)
        super().__init__(2)


def _deps():
    """The modules and the exclusion test the rules read (production's: gate_inputs, source_localization, the bright-source
    table, data_decisions) - one function, so the tests can give synthetic ones."""
    import gate_inputs as G
    import source_localization as LOC
    from exopipe.phase3.lib.masters.coadd import load_exclusions, is_excluded
    from exopipe.phase3.lib.search import parent_curve_table as PCT
    EXCL = load_exclusions()
    return dict(G=G, LOC=LOC, PCT=PCT, excluded=lambda l, b, d: is_excluded(l, b, d, EXCL))


def literal(v):
    """``v`` as Python literal text that ast.literal_eval gives back as the same value and type: repr, recursively, with an
    infinity written 1e999 / -1e999 (repr's 'inf' is no literal). A NaN has no literal: refused."""
    if isinstance(v, float) and not isinstance(v, bool):
        if math.isnan(v):
            raise RuntimeError('a NaN config value cannot be forwarded to the module child - REFUSING')
        return ('1e999' if v > 0 else '-1e999') if math.isinf(v) else repr(v)
    if isinstance(v, tuple):
        return '(' + ', '.join(literal(x) for x in v) + (',)' if len(v) == 1 else ')')
    if isinstance(v, list):
        return '[' + ', '.join(literal(x) for x in v) + ']'
    if isinstance(v, dict):
        return '{' + ', '.join(f'{literal(k)}: {literal(x)}' for k, x in v.items()) + '}'
    return repr(v)


def forward_overrides(cfg):
    """The run's config overrides - each key with its final value as literal text (literal()), which the child parses back as
    a --set value is parsed (tuples, tuple keys, str types and infinities survive) - and its parity-replay flag, as the JSON
    the chain hands the module child in OVERRIDES_ENV, so the child judges with the config the unit records."""
    return json.dumps({'parity': bool(getattr(cfg, 'parity_replay', False)),
                       'overrides': [[o[0], literal(o[2])] for o in cfg.overrides]})


def apply_forwarded(text):
    """In the child: the chain's overrides (forward_overrides), each set as an override the step already authorized."""
    if not text:
        return 0
    d = json.loads(text)
    CFG.authorize(mode='forward')
    if d.get('parity'):
        CFG.parity_replay = True
    for k, v in d['overrides']:
        CFG.set(k, v, source='forwarded by the catalog chain unit')
    return len(d['overrides'])


def _rows(p):
    if not os.path.exists(p):
        return []
    with open(p, newline='') as fh:
        return list(csv.DictReader(fh))


def _headerless(p):
    if not os.path.exists(p):
        return []
    with open(p, newline='') as fh:
        return [r for r in csv.reader(fh) if r]


def _column(path, names):
    """{name: [values]} of the columns ``names`` of a CSV file, read row by row (the served catalogs hold some 150,000
    rows of 60 columns: only the columns asked for are kept). REFUSES a file without one of them."""
    with open(path, newline='') as fh:
        rd = csv.reader(fh)
        hdr = next(rd, [])
        miss = [n for n in names if n not in hdr]
        if miss:
            raise Refused(f'served state: {path} has no column {miss} (columns {hdr[:6]}...)')
        ix = [hdr.index(n) for n in names]
        out = {n: [] for n in names}
        for r in rd:
            for n, i in zip(names, ix):
                out[n].append(r[i] if i < len(r) else '')
    return out


def served_state(served, cand_ids):
    """{cand_id: the SERVED_COLS values but served_run} of ``cand_ids`` in the served run directory ``served``
    (SERVED_COLS' comment). REFUSES a served run without master_catalog.csv, master_catalog_removed.csv or
    selected_all.csv, without a <band>_source_members.csv in a required SERVED_SOURCE_DIRS directory, or with a members
    file whose survivors file is missing - but for a band of which the view of one Stokes serves no source: that view
    then holds no survivors file (lib/serve/views.deep_stokes_view), and the union's file has no row of the Stokes. An optional directory absent is no source of it."""
    import glob
    want = set(cand_ids)
    for name in ('master_catalog.csv', 'master_catalog_removed.csv', 'selected_all.csv'):
        if not os.path.isfile(os.path.join(served, name)):
            raise Refused(f'served state: the served run {served} holds no {name}')
    kept = want & set(_column(os.path.join(served, 'master_catalog.csv'), ['cand_id'])['cand_id'])
    r = _column(os.path.join(served, 'master_catalog_removed.csv'), ['cand_id', 'removal_reason'])
    gone = {}
    for c, why in zip(r['cand_id'], r['removal_reason']):
        if c in want:
            gone.setdefault(c, []).append(why)
    sel = collections.defaultdict(list)
    for k in SERVED_SELECTED:
        p = os.path.join(served, f'selected_{k}.csv')
        if os.path.isfile(p):
            for c in want & set(_column(p, ['cand_id'])['cand_id']):
                sel[c].append(k)
    src, surv = collections.defaultdict(list), collections.defaultdict(list)
    for cat, sub, required in SERVED_SOURCE_DIRS:
        members = sorted(glob.glob(os.path.join(served, sub, '*_source_members.csv')))
        if not members and required:
            raise Refused(f'served state: the served run {served} holds no {sub}/<band>_source_members.csv')
        for m in members:
            band = os.path.basename(m)[:-len('_source_members.csv')]
            sp = os.path.join(served, sub, f'{band}_sources_survivors.csv')
            y = dict(source_id=[], identity_id=[])
            if os.path.isfile(sp):
                y = _column(sp, ['source_id', 'identity_id'])
            else:
                union = os.path.join(served, 'source_catalogs', f'{band}_sources_survivors.csv')
                if not required or not os.path.isfile(union) or cat in _column(union, ['stokes'])['stokes']:
                    raise Refused(f'served state: {m} has no survivors file {sp}')
            x = _column(m, ['source_id', 'cand_id'])
            ident = dict(zip(y['source_id'], y['identity_id']))
            for sid, c in zip(x['source_id'], x['cand_id']):
                if c in want:
                    src[c].append(f'{cat}/{band}:{sid}')
                    if sid in ident:
                        surv[c].append(f'{cat}/{band}:{sid}={ident[sid]}')
    def place(c):
        return '+'.join((['catalog'] if c in kept else []) + (['removed'] if c in gone else [])) or 'absent'
    return {c: dict(served_row=place(c), served_removal_reason=' | '.join(gone.get(c, [])),
                    served_selected=';'.join(sel.get(c, [])), served_sources=';'.join(sorted(set(src.get(c, [])))),
                    served_survivors=';'.join(sorted(set(surv.get(c, []))))) for c in sorted(want)}


def with_served(rows, served=None, why='no served run given'):
    """The JUDGE_AGAIN_REPORT ``rows`` with their SERVED_COLS: from the served run directory ``served`` (served_state),
    or, with none, served_run 'none (<why>)' and the other columns empty. No rows: none (the served run not read)."""
    if not rows:
        return []
    if served is None:
        return [dict(r, served_run=f'none ({why})', **dict.fromkeys(SERVED_COLS[1:], '')) for r in rows]
    st = served_state(served, {r['cand_id'] for r in rows if r['cand_id']})
    return [dict(r, served_run=served, **(st[r['cand_id']] if r['cand_id'] else dict.fromkeys(SERVED_COLS[1:], '')))
            for r in rows]


def served_mismatch(report, served):
    """The words why the JUDGE_AGAIN_REPORT ``report`` is not of the served run ``served`` (the chain's: the directory
    it held, or 'none (<why>)'): a line with another served_run, or a report without the column; None when every line
    is."""
    rows = _rows(report)
    other = sorted({str(x.get('served_run')) for x in rows} - {served})
    if other:
        return f'{report}: the served state of {other[:3]}, not of the served run {served}'
    return None


def served_run(U, label, cfg=None):
    """(the served run directory, None) or (None, why) of the deep run a chain at ``U`` writes: the version the deep
    run's pointer paths.TRANSIENTS_ROOT/Run_<label> names (versions.served) when U is that pointer's work directory (the
    pass writes the work directory, its served version stays sealed; the chain reads it under versions.hold) or the
    directory of a night appended to it (<work directory>/_nights/<LST>/<date>: `catalog --tier deep --incremental`); None
    otherwise - a run written in place (its served state is the run the pass rewrites) or any other directory (a
    scratch pass)."""
    from exopipe.phase3.lib.serve import versions as V
    cfg = cfg or CFG
    P = os.path.join(cfg.paths.TRANSIENTS_ROOT, f'Run_{label}')
    if V.is_pointer(P):
        W, real = os.path.realpath(V.work_path(P)), os.path.realpath(U)
        if real == W or os.path.dirname(os.path.dirname(real)) == os.path.join(W, '_nights'):
            return V.served(P).run, None
        return None, f'{U} is not the work directory {V.work_path(P)} of the served run {P}'
    if os.path.lexists(P) and os.path.realpath(P) == os.path.realpath(U):
        return None, f'{P} is not a versioned run: written in place, its served state is the run this pass rewrites'
    return None, f'{U} is not the served deep run {P} or its work directory'


def unserved_refusal(label, why, cfg=None):
    """The words of the refusal of a check pass with no served version (``why``: served_run's or the command line's)
    once the deep run paths.TRANSIENTS_ROOT/Run_<label> is a versioned run (a pointer: after the convert); None while it
    is not. 'none (<why>)' is accepted only before the convert: a run written in place, a scratch pass. After it, a pass
    writes the pointer's work directory and reads the version it serves (served_run). The chain refuses before the
    check; the check refuses it too (its command line given 'none: <why>')."""
    from exopipe.phase3.lib.serve import versions as V
    cfg = cfg or CFG
    P = os.path.join(cfg.paths.TRANSIENTS_ROOT, f'Run_{label}')
    if V.is_pointer(P):
        return (f'{P} is a versioned run: a check pass with no served version is refused ({why}); a pass writes its '
                f'work directory {V.work_path(P)} and reads the version the pointer serves')
    return None


def _write(path, cols, rows):
    """A CSV written whole and moved into place (a reader never sees half of it)."""
    # the directory's group and ACL, or the replaced file's (core/placement.py)
    with placement.atomic(path) as tmp, open(tmp, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def _adopt_stage():
    from exopipe.phase3.lib.search import deep_step as DS
    return DS.ADOPT_STAGE


def _veto(r):
    """A ledger row's B-02 rule ('elevation', 'jupiter-track', 'table', 'row-line') or ''."""
    v = r.get('veto_reason') or ''
    v = 'jupiter-track' if v.startswith('jupiter-track:') else v
    return v if v in B02_VETOES else ''


# ---------------------------------------------------------------------------------------------------------------------
# the merged attempts and what each recorded
# ---------------------------------------------------------------------------------------------------------------------

def attempts(manifest, label):
    """[{cell, lst, scope, stokes, dir, rd, ov, ovnames, adopted, why}] of a manifest in the harvest manifest's columns
    (cell, stokes, node, att, dir, ...; the chain passes MERGED_ATTEMPTS); rd = the attempt's run directory
    <dir>/transients/Run_<label>. Option B (adoption(), read once per attempt and call, ADOPTION_THREADS at a time):
    ov = an archived attempt's adoption overlay run directory <overlay>/transients/Run_<label> and ovnames the records
    it may hold there (deep_step.overlay_allowed; _rec reads them there), else None and (); adopted = the attempt's
    adopted nights for its Stokes, {date} (adoption.json: an archived attempt's overlay's, an appended attempt's carried
    copy), else None; why = adoption()'s words, or _stokes_why's (an adoption with no night of the attempt's Stokes),
    None for an attempt both accept (rules_findings reports them)."""
    from exopipe.phase3.lib.search import deep_step as DS
    rows = _rows(manifest)
    with ThreadPoolExecutor(ADOPTION_THREADS) as ex:
        found = list(ex.map(lambda r: adoption(r['dir']), rows))
    rd = os.path.join('transients', f'Run_{label}')
    out = []
    for r, (_own, ovtop, adopted, why) in zip(rows, found):
        why = why or _stokes_why(adopted, r['stokes'])
        lst, scope = r['cell'].split('_', 1)
        ovnames = tuple(sorted(os.path.relpath(p, rd) for p in DS.overlay_allowed(label, r['cell'])
                               if p.startswith(rd + os.sep))) if ovtop else ()
        out.append(dict(cell=r['cell'], lst=lst, scope=scope, stokes=r['stokes'], dir=r['dir'],
                        rd=os.path.join(r['dir'], rd), ov=os.path.join(ovtop, rd) if ovtop else None, ovtop=ovtop or None,
                        ovnames=ovnames,
                        adopted=None if adopted is None else set(adopted.get(r['stokes'], ())), why=why))
    return out


def _stokes_why(adopted, stokes):
    """Option B: the words refusing an adopted attempt whose adoption.json adopts no night of its Stokes (adopted:
    adoption()'s {Stokes: {date}}, None for an attempt that is not adopted; removal_rules.adopted_of) - never passed as
    adopted with nothing adopted; else None."""
    if adopted is None:
        return None
    try:
        RR.adopted_of(adopted, stokes)
    except RuntimeError as e:
        return str(e)
    return None


ADOPTION_THREADS = 6    # adoption() of the attempts at a time (the Lustre-heavy worker limit; the read is mostly file
#                         metadata on Lustre)


def adoption(attempt_dir):
    """Option B (R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED): (record, overlay, adopted, words) of an attempt
    directory, read at every call (the sha1s of the overlay and of the archived records compared again, so an archive
    changed after its adoption refuses).
      record   its own rules record (removal_rules.attempt_rules), None when that refuses;
      overlay  an archived attempt's (own record 'production') adoption overlay directory - deep_step.adopt_overlay: the
               overlay as adopted and the archived records as adopted (their sha1s) - whose own record is 'adopted' at
               the current RULES_VERSION, the archived attempt holding none of the paths an overlay may hold
               (_overlay_paths_held: such a file is outside the sha1s and _rec would read it before the overlay's;
               deep_step.lay_overlay refuses the same state); else None;
      adopted  {Stokes: {date}} of its adopted nights (removal_rules.adopted_dates of adoption.json: the overlay's for
               an archived attempt, its own carried copy for an attempt appended to one), else None;
      words    None when the attempt was searched under 'once-in-search' at the current RULES_VERSION, is an appended
               attempt adopted at it, or an archived attempt with such an overlay; else why not (rules_findings)."""
    from exopipe.phase3.lib.search import deep_step as DS
    d = attempt_dir
    want = RR.rules_record('once-in-search')
    try:
        rec = RR.attempt_rules(d)
    except RuntimeError as e:
        return None, None, None, str(e)
    if rec == want:
        return rec, None, None, None
    if rec['rules'] == 'adopted':           # appended to an adopted attempt: its adoption.json carried (read there)
        if rec['version'] != want['version']:
            return rec, None, None, (f"adopted at rules version {rec['version']}, not {want['version']} - a "
                                     f"rules-version bump needs a new adoption design or a whole-cell re-search "
                                     f"(--fresh)")
        try:
            return rec, None, RR.adopted_dates(RR.read_adoption(d)), None
        except RuntimeError as e:
            return rec, None, None, str(e)
    if rec['rules'] == 'production':
        ov, why = DS.adopt_overlay(d)
        if ov is None:
            return rec, None, None, why or (
                f"searched under 'production' and no adoption overlay at "
                f"{os.path.join(CFG.search_run.ADOPT_ROOT, os.path.basename(d.rstrip('/')))} - adopt it "
                f"({DS.ADOPT_STAGE}), or re-search the cell (--fresh) when its adoption refuses")
        try:
            orec, ad = RR.attempt_rules(ov), RR.read_adoption(ov)
        except RuntimeError as e:
            return rec, None, None, str(e)
        if orec != {'rules': 'adopted', 'version': want['version']}:
            return rec, None, None, (f"its adoption overlay {ov} records {orec['rules']!r} (rules version "
                                     f"{orec['version']}), not 'adopted' at {want['version']}")
        held = _overlay_paths_held(d)
        if held:
            return rec, None, None, (f"the archived attempt holds {held[:3]}, among the paths its adoption overlay "
                                     f"{ov} may hold - files outside its adoption's sha1s, which the check would read "
                                     f"before the overlay's (an overlay never replaces a record of the archived "
                                     f"attempt, deep_step.lay_overlay)")
        return rec, ov, RR.adopted_dates(ad), None
    return rec, None, None, (f"searched under {rec['rules']!r} (rules version {rec['version']}), not 'once-in-search' "
                             f"at {want['version']}")


def _overlay_paths_held(d):
    """The paths (relative to the attempt directory ``d``) among those an adoption overlay may hold
    (deep_step.overlay_allowed: adoption.json and reproduction.json at the top; frame_noise.csv, gate_population.csv,
    table_pulsar_decisions.csv and refusals/*_datadecisions_excluded.csv in each transients/Run_<label>/) that the
    archived attempt itself holds; production's search wrote none of them."""
    import glob
    from exopipe.phase3.lib.search import gate_population as GP
    out = [n for n in (RR.ADOPTION_RECORD, RR.REPRODUCTION_RECORD) if os.path.lexists(os.path.join(d, n))]
    for rd in sorted(glob.glob(os.path.join(d, 'transients', 'Run_*'))):
        out += [os.path.relpath(p, d) for p in [os.path.join(rd, n) for n in (RR.FRAME_NOISE, GP.FILE, RR.TABLE_PULSAR)]
                + sorted(glob.glob(os.path.join(rd, 'refusals', '*_datadecisions_excluded.csv'))) if os.path.lexists(p)]
    return out


def write_left_out(path, atts, night):
    """Write LEFT_OUT_ATTEMPTS at ``path``: each attempt {cell, stokes, node, att, dir} with ``night``."""
    _write(path, LEFT_OUT_COLS, [dict(cell=a['cell'], stokes=a['stokes'], node=a['node'], att=a['att'], dir=a['dir'],
                                      night=night) for a in atts])


def read_left_out(path, label):
    """(attempts() of LEFT_OUT_ATTEMPTS at ``path``, the night); REFUSES a file without the columns, a row without a
    night of the form YYYY-MM-DD or rows of two nights. An empty file: ([], None)."""
    try:
        with open(path, newline='') as fh:
            rd = csv.DictReader(fh)
            rows, cols = list(rd), rd.fieldnames or []
    except OSError as e:
        raise Refused(f'conform check: the left-out attempts {path} are unreadable ({e})')
    if set(LEFT_OUT_COLS) - set(cols):
        raise Refused(f'conform check: the left-out attempts {path} lack the columns '
                      f'{sorted(set(LEFT_OUT_COLS) - set(cols))}')
    nights = {r['night'] for r in rows}
    if len(nights) > 1 or not all(re.match(r'^\d{4}-\d\d-\d\d$', n) for n in nights):
        raise Refused(f'conform check: the left-out attempts {path} name the nights {sorted(nights)[:3]}: one night '
                      f'pass, one night')
    return attempts(path, label), (nights.pop() if nights else None)


def rules_findings(atts):
    """The attempts neither searched under 'once-in-search' at the current RULES_VERSION nor adopted at it (option B: an
    archived attempt with its adoption overlay, or an attempt appended to one - adoption), with the words why (an
    unreadable record, a missing or refused overlay included). ``atts``: dicts with cell, stokes and dir (attempts()'
    dicts carry adoption()'s words already: not read again)."""
    todo = [a for a in atts if 'why' not in a]          # attempts() read them already

    def _why(a):
        _own, _ov, adopted, why = adoption(a['dir'])
        return why or _stokes_why(adopted, a['stokes'])
    with ThreadPoolExecutor(ADOPTION_THREADS) as ex:
        read = dict(zip(map(id, todo), ex.map(_why, todo)))
    bad = []
    for a in atts:
        why = a['why'] if 'why' in a else read[id(a)]
        if why:
            bad.append(f"{a['cell']} {a['stokes']}: {why}")
    return bad


def _rec(a, name):
    """The path of the record ``name`` (relative to the attempt's run directory) the pulsar stage and the check read:
    the attempt's own when it holds it; else, for an archived attempt, its adoption overlay's when the overlay may hold
    it (a['ovnames'], deep_step.overlay_allowed: FRAME_NOISE, gate_population, TABLE_PULSAR and
    refusals/<cell>_datadecisions_excluded.csv - the records production's search did not write; the adopt stage writes
    TABLE_PULSAR and the data_decisions refusals only with a row, and an overlay never replaces a record of the archived
    attempt, deep_step.lay_overlay). Every other record (the catalog, ledgers, production's refusal files,
    size_rule.json) is the attempt's own."""
    own = os.path.join(a['rd'], name)
    if a.get('ov') and name in a.get('ovnames', ()) and not os.path.lexists(own):
        return os.path.join(a['ov'], name)
    return own


def pulsar_records(a):
    """(recorded, prefiltered) of the attempt ``a``: {(Stokes, night, pix_x, pix_y)} of its recorded table decisions naming a
    pulsar (TABLE_PULSAR; an adopted attempt's from its overlay, _rec) and {(Stokes, night, pix_x, pix_y): reason} of the finals
    its overlay's prefilter left without a table decision (reproduction.json pulsar_decisions.prefiltered; {} without an
    overlay). The pulsar stage groups recorded decisions only."""
    rec = {(t['stokes'], t['date'], int(float(t['pix_x'])), int(float(t['pix_y']))) for t in _rows(_rec(a, RR.TABLE_PULSAR))}
    pre = {}
    rp = os.path.join(a['ovtop'], RR.REPRODUCTION_RECORD) if a.get('ovtop') else ''   # the overlay's top (adopt.py)
    if rp and os.path.exists(rp):
        with open(rp) as fh:
            for night, px, py, why in (json.load(fh).get('pulsar_decisions') or {}).get('prefiltered') or ():
                pre[(a['stokes'], night, int(px), int(py))] = why
    return rec, pre


PULSAR_UNDECIDED = ('an adopted night\'s final whose table note names a pulsar today ({note}) has no recorded table decision: '
                    'the overlay\'s prefilter left it without one ({why}) and today\'s rules before the table keep it '
                    '(the elevation floor {el:.2f} deg {words}, catalog_conform.DEEP_ELEV_FUNCTION {fn}) - the pulsar stage '
                    'never judged it; the way on is a re-search of the whole cell (--fresh)')


def _judged(a, date, level, target, reason):
    """The judge-again's judgment of a rule's direction-'a' finding (option B, R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-
    APPROVED; OPTB_CATALOG_PLAN 2b, J1 - a behavior of MODE 'check', keyed by adoption.json): (attempt, level, target,
    removal reason) when ``date`` is among the attempt ``a``'s adopted nights of its Stokes (attempts()), else None -
    the finding stays a finding (an appended night, an attempt searched under 'once-in-search', a row of no single
    attempt). level 'frame' (target: the frame's (lst, band, Stokes, night) - every catalog row of it), 'final' (the
    final's ledger row - the catalog row it backs) or 'catalog' (the catalog row's index). ``reason``: production's
    words for the rule (the per-instant content test's declared templates, tests_per_instant.reason_templates)."""
    if a is None or not a.get('adopted') or str(date)[:10] not in a['adopted']:
        return None
    return a, level, target, reason


def _final_reason(rule, words, pos, band, track):
    """Production's removal_reason for a final's rule: the elevation floor's and the table's are the check's words
    already (removal_rules.elevation_reason, table_reason); the Jupiter track's and the row line's are removal_rules'
    own (jupiter_track_reason - the check's words name the night, not production's radius - and rowline_reason, whose
    members only gate its words: the final is one of them)."""
    if rule == 'jupiter-track':
        return RR.jupiter_track_reason(pos[0], pos[1], band, track)
    if rule == 'row-line':
        return RR.rowline_reason(pos[0], pos[1], [pos])
    return words


# production's conformance's order of its removal rules (ops/p3s2_conform.py:570-616): a row two rules remove carries
# the first one's words; its backing test comes after them all (a row a rule removes never reaches it)
# ('size', last: the Stokes V size limits, no rule of production's - judged on the rows every other rule keeps; the two cases of
# the Sun limits stand with the daytime gate, whose function finds them)
JUDGE_AGAIN_ORDER = ('duplicate', 'excluded', 'elevation', 'daytime', sun_limits.RULE, sun_limits.RULE_PART, 'jupiter-track',
                     'table', 'noise', 'row-line', 'size')


def _judge_again(find, raw, backs):
    """The judge-again: every finding carrying a judgment (_judged) leaves ``find`` and removes its catalog rows - a
    frame's every row of ``raw`` (the pulsar stage's restored rows of it included), the row a final backs (``backs``:
    id(ledger row) -> row index; a final backing none stays a finding, beside its 'unpublished' one), a catalog row.
    A row removed so leaves its 'unbacked' finding too (production's backing test comes after its removal rules).
    Returns ({row index: removal reason, the first rule's in production's order JUDGE_AGAIN_ORDER}, the
    JUDGE_AGAIN_REPORT rows: one per judgment and row removed, one with no cand_id for a frame judgment that removes no
    row)."""
    rows_of = collections.defaultdict(list)
    for i, r in enumerate(raw):
        rows_of[(r['lst'], r['band'], r['stokes'], r['date'])].append(i)
    removal, rank, rep, left = {}, {}, [], []
    for x in find:
        j = x.pop('judge', None)
        idx = None
        if j is not None:
            a, level, target, reason = j
            if level == 'frame':
                idx = rows_of.get(target, [])
            elif level == 'catalog':
                idx = [target]
            elif id(target) in backs:           # a final: the row it backs; one backing no row stays a finding (with
                idx = [backs[id(target)]]       # its 'unpublished' one): the check refuses, its report written
        if idx is None:
            left.append(x)
            continue
        base = dict(level=level, rule=x['rule'], lst=x['lst'], scope=x['scope'], stokes=x['stokes'], date=x['date'],
                    removal_reason=reason, words=x['words'], attempt=a['dir'])
        k = JUDGE_AGAIN_ORDER.index(x['rule'])
        for i in idx:
            if k < rank.get(i, len(JUDGE_AGAIN_ORDER)):
                removal[i], rank[i] = reason, k
            rep.append(dict(base, cand_id=raw[i]['cand_id'], ra=raw[i]['ra'], dec=raw[i]['dec']))
        if not idx:
            rep.append(dict(base, cand_id='', ra='', dec=''))
    find[:] = [x for x in left if not (x['rule'] == 'unbacked' and x.get('row') in removal)]
    return removal, rep


_WCS_CARDS = ('CTYPE1', 'CTYPE2', 'CRVAL1', 'CRVAL2', 'CRPIX1', 'CRPIX2', 'CDELT1', 'CDELT2', 'CUNIT1', 'CUNIT2', 'PC1_1', 'PC1_2',
              'PC2_1', 'PC2_2', 'CD1_1', 'CD1_2', 'CD2_1', 'CD2_2', 'LONPOLE', 'LATPOLE', 'RADESYS', 'EQUINOX')


class Frames:
    """The archived search frames of the attempts (<dir>/Run_<label>/{iresid,vresid}/<cell>/<date>_<S>_redo_resid_<band>.fits):
    per frame its time block and BMAJ, and its celestial WCS - shared by every frame whose WCS cards are the same (a cell's
    frames are on its master's grid) - read once each, in parallel (prefetch); or the error that stopped the read."""
    def __init__(self, atts, label):
        self.dir = {(a['cell'], a['stokes']): a['dir'] for a in atts}
        self.label = label
        self._f, self._w = {}, {}

    def path(self, stokes, lst, scope, date):
        d = self.dir.get((f'{lst}_{scope}', stokes))
        sub = 'iresid' if stokes == 'I' else 'vresid'
        return os.path.join(d, f'Run_{self.label}', sub, f'{lst}_{scope}', f'{date}_{stokes}_redo_resid_{scope}.fits') if d else None

    def _read(self, k):
        from astropy.io import fits
        p = self.path(*k)
        try:
            h = fits.getheader(p, memmap=False)
            cards = tuple((c, h.get(c)) for c in _WCS_CARDS)
            return k, dict(path=p, times=(str(h['DATE-OBS']), str(h['DATE-END'])), bmaj=float(h['BMAJ']), cards=cards,
                           _h=h)
        except Exception as e:
            return k, dict(path=p, error=f'{type(e).__name__}: {e}')

    def prefetch(self, keys):
        todo = [k for k in set(keys) if k not in self._f]
        if todo:
            with ThreadPoolExecutor(FRAME_THREADS) as ex:
                for k, rec in ex.map(self._read, todo):
                    self._store(k, rec)

    def _store(self, k, rec):
        h = rec.pop('_h', None)
        if 'error' not in rec:
            try:
                if rec['cards'] not in self._w:
                    from astropy.wcs import WCS
                    w = WCS(h).celestial
                    if w.naxis != 2:        # parses, but no sky axes (no CTYPE cards): no position can be read
                        raise ValueError(f'the celestial WCS has {w.naxis} axes')
                    self._w[rec['cards']] = w
                rec['wcs'] = self._w[rec['cards']]
            except Exception as e:          # a header that reads but whose WCS does not give a sky position: the frame's
                rec = dict(path=rec['path'], error=f'WCS: {type(e).__name__}: {e}')   # error
        self._f[k] = rec

    def get(self, stokes, lst, scope, date):
        k = (stokes, lst, scope, date)
        if k not in self._f:
            self._store(*self._read(k))
        return self._f[k]


class LazyDay:
    """The daytime verdict of a frame (removal_rules.daytime_verdicts), computed when a pulsar group asks for it (production's
    conform computes it for every merged frame; the group rule reads only the frames of the rows near a named pulsar). An
    unreadable frame has no verdict: get() gives the default, as the conform's dict does."""
    def __init__(self, frames):
        self.frames, self.quar, self._v = frames, RR.solar_quarantine(CFG.catalog.SOLAR_AUDIT), {}

    def get(self, key, default=None):
        if key not in self._v:
            fr = self.frames.get(*key)
            self._v[key] = None if 'error' in fr else RR.daytime_verdicts({key: fr['times']}, self.quar).get(key)
        v = self._v[key]
        return default if v is None else v


def match(crows, frows, cap=None):
    """(matched catalogue indices, matched final indices) of one key: catalogue rows [(i, RA, Dec)] and finals [(j, RA, Dec)]
    paired one-to-one by nearest position within ``cap`` deg (RA-wrapped) - the merge gate's rule (removal_rules.backed_rows)."""
    pairs = paired(crows, frows, cap)
    return set(pairs.values()), set(pairs)


def paired(crows, frows, cap=None):
    """{final index j: catalogue index i} of match()'s one-to-one pairs (the catalogue row each final backs)."""
    cap = CFG.catalog_merge.BACKING_CAP_DEG if cap is None else cap
    pairs = []
    for i, ra, dec in crows:
        for j, fra, fdec in frows:
            dra = (fra - ra + 180.0) % 360.0 - 180.0
            d = float(np.sqrt(dra ** 2 * np.cos(np.radians(dec)) ** 2 + (fdec - dec) ** 2))
            if d < cap:
                pairs.append((d, i, j))
    pairs.sort()
    uc, out = set(), {}
    for d, i, j in pairs:
        if i in uc or j in out:
            continue
        uc.add(i)
        out[j] = i
    return out


def rowline(ys, min_n):
    """The indices the search's row-line veto counts as on a line among one epoch's detections (pixel rows ``ys``): every
    detection within +/-1 row of a row holding ``min_n`` or more (deep_search.rowline_drop, both Stokes; the caller passes
    every detection the search counts - line_members - and removes only those today's rules keep)."""
    ys = np.asarray(ys, int)
    drop = set()
    if len(ys) >= min_n:
        for y in set(ys.tolist()):
            m = np.where(np.abs(ys - y) <= 1)[0]
            if len(m) >= min_n:
                drop.update(m.tolist())
    return drop


def line_members(rows):
    """{(stokes, date): [rows]}: the rows of one attempt's gate ledger (one cell and Stokes) its search's row line counts, in
    PRODUCTION'S ORDER (Gregg 2026-12-18, option (d), "All approved.": "as production did", archived and new nights sharing one
    count; deep_search.rowline_drop). Production's search ran its line after its own gates and before the rules the v2 search
    runs inside it that production ran later, so the count is every final and every row the row line, the bright-source
    table, the elevation floor or the Jupiter track removed - a Stokes V row of the last two only when v110 keeps it (the
    search records its verdict on the row) or has no verdict on it (a search before that record: counted, so the check
    refuses rather than misses a line). A row a gate before production's line removed (morphology, mstruct, size, the
    Jupiter / Moon / A-team vetoes, v110) is not counted. One rule for every night: on an adopted night (production's search)
    the ledger holds finals and 'row-line' rows only, which is the set its line counted."""
    removes = set(CFG.search_fpgate.REMOVES)
    out = collections.defaultdict(list)
    for r in rows:
        v = _veto(r)
        if r['final'] == '1' or v in ('row-line', 'table') or (
                v in ('elevation', 'jupiter-track') and (r['stokes'] == 'I' or (r.get('fp_prediction') or '') not in removes)):
            out[(r['stokes'], r['date'])].append(r)
    return out


def on_line(rows, min_n=None):
    """{id(row)}: the rows of one attempt's gate ledger on a row line of their epoch, counted among line_members (``min_n``
    the search's ROWLINE_MIN by default)."""
    min_n = CFG.search_detect.ROWLINE_MIN if min_n is None else min_n
    ids = set()
    for rs in line_members(rows).values():
        ids.update(id(rs[i]) for i in rowline([int(float(r['pix_y'])) for r in rs], min_n))
    return ids


def sky(fr, r):
    """A ledger row's sky position as the search evaluated it: its pixel's, on its frame's grid, to 5 decimals."""
    s = fr['wcs'].pixel_to_world(int(float(r['pix_x'])), int(float(r['pix_y'])))
    return round(float(s.ra.deg), 5), round(float(s.dec.deg), 5)


def elevation(lst, ra, dec, fr, epoch, function=None):
    """removal_rules.frame_elevation of a row on its frame (the same function, from the frame's own DATE-OBS / DATE-END): the
    FLOOR's (deg, the words naming the time), under catalog_conform.DEEP_ELEV_FUNCTION unless ``function`` is given."""
    return RR.deep_elevation(lst, ra, dec, epoch=epoch, frame_time=fr['times'], function=function)


def band_elevation(lst, ra, dec, fr, epoch):
    """removal_rules.frame_band_elevation of a row on its frame: the table band's key (the formula, at the floor's time)."""
    return RR.deep_band_elevation(lst, ra, dec, epoch=epoch, frame_time=fr['times'])


def floor_elevations(rows, pos, frs, lst, epoch, function=None):
    """{id(row): (deg, the words naming the time)} of the FLOOR for ``rows`` at their positions ``pos`` {id: (ra, dec)} on their
    frames ``frs`` {id: frame}: elevation's values, in one batch (removal_rules.deep_elevations: one exact AltAz evaluation per
    frame, not per row)."""
    rows = [r for r in rows if id(r) in pos]
    if not rows:
        return {}
    el = RR.deep_elevations(lst, [pos[id(r)][0] for r in rows], [pos[id(r)][1] for r in rows],
                            [frs[id(r)]['times'] for r in rows], epoch=epoch, function=function)
    words = 'at mid-hour' if (epoch or CFG.catalog_conform.DEEP_ELEV_EPOCH) == 'mid-hour' else 'at the frame mid-time'
    return {id(r): (float(e), words) for r, e in zip(rows, el)}


# ---------------------------------------------------------------------------------------------------------------------
# the search's rules, as the search applies them (deep_search.py under 'once-in-search')
# ---------------------------------------------------------------------------------------------------------------------

def cell_base(cell, roots_csv=None):
    """The cell's coadd root directory, as the search reads it (roots.csv: cell,,root -> <root>/<cell>)."""
    for l in open(roots_csv or CFG.catalog.DEEP_ROOTS_CSV):
        q = l.strip().split(',')
        if q and q[0] == cell and len(q) > 2:
            return os.path.join(q[2], cell)
    return None


def i_noise_refused(base, scope, x=None, min_n=None):
    """The nights the search's Stokes I noise rule refuses (deep_search's sanity gate): qa3_rms_mjy above x times the upper
    middle of the cell's finite positive weights.csv values (none with fewer than min_n), an admitted night judged by its own
    admission value (lib/search/admitted.values); {night: (value, median)}, or None when the gate does not run."""
    from exopipe.phase3.lib.search import admitted as ADS
    x = CFG.search_detect.SANITY_X if x is None else x
    min_n = CFG.search_detect.SANITY_MIN_NIGHTS if min_n is None else min_n
    wr = {}
    for r in _rows(os.path.join(base, 'coadd_final', 'weights.csv')):
        try:
            wr[r['date']] = float(r['qa3_rms_mjy'])
        except (TypeError, ValueError, KeyError):
            pass
    fin = sorted(v for v in wr.values() if np.isfinite(v) and v > 0)
    if len(fin) < min_n:
        return None
    med = fin[len(fin) // 2]
    adm, _bad = ADS.nights(base, scope, 'deep')
    wr = {**wr, **ADS.values(adm, 'qa3_rms_mjy')}
    return {d: (v, med) for d, v in wr.items() if v > x * med}


def table_decisions(rows, frames, noise, pos, el, G, PCT, key=None, multiples=False):
    """{id(row): (cut, note)} of the bright-source table for ledger rows, one call per frame: the search's inputs - TBLNOISE
    from the attempt's frame_noise.csv (``noise`` {(Stokes, lst, scope, date): Jy}), the frame's BMAJ, the pixel's sky
    position (``pos``), its frame-mid elevation (``el``) and the elevation that chooses its band (``key``, {id(row): deg} of
    removal_rules.deep_table_key; None: ``el``) - against today's tables and parents; ``multiples``: against the tables of
    sources detected more than once (multiples_tables), the inputs the same. Rows whose frame or noise is missing are left
    out (the caller reports them)."""
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r['stokes'], r['lst'], r['scope'], r['date'])].append(r)
    out = {}
    for (st, l, b, d), rs in groups.items():
        fr = frames.get(st, l, b, d)
        nz = noise.get((st, l, b, d))
        if 'error' in fr or nz is None:
            continue
        cuts, notes = PCT.removals(MT.stokes_key(st) if multiples else st, b, G.parents(l, b), nz, fr['bmaj'], [pos[id(r)][0] for r in rs],
                                   [pos[id(r)][1] for r in rs], elev=[el[id(r)] for r in rs], phase_centre=G.phase_centre(l, b),
                                   band_elev=None if key is None else [key[id(r)] for r in rs])
        for r, x, n in zip(rs, cuts, notes):
            out[id(r)] = (bool(x), n)
    return out


def _ledger(a):
    """The attempt's gate-ledger rows of its own cell and Stokes, exact duplicate rows collapsed (a cell executed twice)."""
    seen, out = set(), []
    for r in _rows(os.path.join(a['rd'], 'v_deep_ledger.csv')):
        k = tuple(r.values())
        if k in seen or r['stokes'] != a['stokes'] or r['lst'] != a['lst'] or r['scope'] != a['scope']:
            continue
        seen.add(k)
        out.append(r)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# the pulsar stage (step 4)
# ---------------------------------------------------------------------------------------------------------------------

def restored_row(cols, led, tpd, tag=RESTORED_TAG):
    """A catalog row for a table-cut detection the pulsar stage gives back, in the merged catalogue's columns: those its ledger
    row holds (as the v110 re-admission builds one) and the position the search judged it at (the pixel's); its ID
    <S>R_<lst>_<date>_<band>_<pix_x:04d><pix_y:04d> - field 2 the LST, as every catalog ID (downstream parses it), and the
    pixel as its number, so a detection keeps its ID from pass to pass (one detection per pixel and frame). ``tag`` the ID's
    letter: 'R', or multiples_tables.TAG for a detection the multiples' table may keep."""
    r = dict.fromkeys(cols, '')
    n = f"{int(float(tpd['pix_x'])):04d}{int(float(tpd['pix_y'])):04d}"
    r.update(cand_id=f"{tpd['stokes']}{tag}_{tpd['lst']}_{tpd['date']}_{tpd['scope']}_{n}", lst=tpd['lst'],
             date=tpd['date'], band=tpd['scope'], stokes=tpd['stokes'], cadence='deep', ra=tpd['ra'], dec=tpd['dec'])
    for k in ('peak_jy', 'snr', 'mstruct', 'mstruct_raw', 'sstack', 'jupiter_deg', 'n_v_epoch', 'global_snr', 'size_beams',
              'size_flag', 'nearest_ateam', 'moon_deg', 'axis_norm', 'fp_prediction'):
        if k in r:
            r[k] = led.get(k, '')
    return r


def _num_or_none(x, what, path, cid, quiet=False):
    if x == '':
        return None
    try:
        v = float(x)
    except ValueError:
        v = float('nan')
    if not (math.isfinite(v) and v > 0):
        raise Refused(f'{path}: {cid}: {what} {x!r} is not a finite positive number - REFUSING', quiet)
    return v


def read_evidence(path, quiet=False):
    """The pulsar evidence of an all-nights pass (PULSAR_EVIDENCE) as rows for removal_rules.pulsar_consistency(evidence=):
    beam_deg and sig_arcsec as floats (None for ''). REFUSES a missing or malformed record, a row without a cand_id or a night,
    and a row judged under another removal rules version (RR.RULES_VERSION: the evidence was recorded by other rules). ``quiet``:
    the refusal is not printed (a caller that records it, incremental_deep's gate)."""
    if not path or not os.path.isfile(path):
        raise Refused(f'no pulsar-evidence record {path!r}: the all-nights deep pass writes it at its pulsar stage '
                      f'(`exopipe3 catalog --tier deep --run <label>` under catalog_conform.MODE check) - REFUSING', quiet)
    with open(path, newline='') as f:
        rd = csv.DictReader(f)
        rows = list(rd)
        if rd.fieldnames != EVIDENCE_COLS:
            raise Refused(f'{path}: not a pulsar-evidence record (columns {EVIDENCE_COLS}) - REFUSING', quiet)
    out = []
    for n, r in enumerate(rows, 2):
        if not r['cand_id'] or len(r['date'] or '') < 10:
            raise Refused(f'{path}: line {n} holds no cand_id or no night - REFUSING', quiet)
        if r['rules_version'] != RR.RULES_VERSION:
            raise Refused(f'{path}: {r["cand_id"]} was judged under removal rules version {r["rules_version"]!r}, this code is '
                          f'{RR.RULES_VERSION!r}: the evidence was recorded by other rules - a new all-nights pass records it '
                          f'again - REFUSING', quiet)
        out.append(dict(r, beam_deg=_num_or_none(r['beam_deg'], 'beam_deg', path, r['cand_id'], quiet),
                        sig_arcsec=_num_or_none(r['sig_arcsec'], 'sig_arcsec', path, r['cand_id'], quiet)))
    return out


def evidence_rows(rows, cut, day, G, LOC, psr_pos):
    """The PULSAR_EVIDENCE rows of the stage's rows (``rows``: the merged catalog plus the cut candidates it judged; ``cut``
    its table decisions naming a pulsar): every row within its frame beam of an ATNF pulsar (after the stage's own first cut,
    catalog_conform.PULSAR_PRECUT_DEG), or whose table note names a pulsar. The values are the ones pulsar_consistency uses."""
    c = CFG.catalog_conform
    P = np.array([RR._unit(pra, pdec) for _pn, (pra, pdec) in sorted(psr_pos.items())]).reshape(-1, 3)
    cosc = math.cos(math.radians(c.PULSAR_PRECUT_DEG))
    out = []
    for i, r in enumerate(rows):
        m = RR._PSR_NOTE.search((cut.get(i) or (None, ''))[1] or '')
        note = m.group(1).strip() if m else ''
        ru = RR._unit(RR.f(r['ra']), RR.f(r['dec']))
        dots = P @ ru if len(P) and np.all(np.isfinite(ru)) else np.zeros(0)
        close = dots[dots > cosc]
        if not len(close) and not note:
            continue
        try:
            beam = float(G.deep_target_beam(r['lst'], r['band'], r['date'][:10], r['stokes']))
        except Exception:
            beam = None
        if not note:                        # the nearest pulsar within the row's own frame beam (the stage's own test)
            if beam is None or math.degrees(math.acos(max(-1.0, min(1.0, float(close.max()))))) > beam:
                continue
        v = day.get((r['stokes'], r['lst'], r['band'], r['date']), 'x')
        try:
            sig = float(RR._model_error(r, LOC))
        except Exception:
            sig = None
        out.append(dict(cand_id=r['cand_id'], lst=r['lst'], band=r['band'], stokes=r['stokes'], date=r['date'], ra=r['ra'],
                        dec=r['dec'], snr=r['snr'], beam_deg=repr(beam) if beam is not None else '',
                        day=str(v) if v else '', sig_arcsec=repr(sig) if sig is not None and math.isfinite(sig) else '',
                        note_pulsar=note, rules_version=RR.RULES_VERSION))
    return out


def pulsars(U, manifest, label, catalog_dir=None, out=print, evidence=None, night=None):
    """The pulsar stage (module docstring). Returns its counts. Every pass writes PULSAR_EVIDENCE (record). ``evidence`` and
    ``night`` (the per-hour deep night pass, lib/catalog/incremental_deep.py): the run holds the rows of ``night`` alone (else
    REFUSES), and the all-nights pass's evidence ``evidence`` (read_evidence) joins the pulsars' groups - its rows take no
    verdict (removal_rules.pulsar_consistency; ruling (1) of R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS)."""
    D = _deps()
    CD = catalog_dir or U
    if bool(evidence) != bool(night):
        raise Refused(f'pulsar stage: evidence={evidence!r} with night={night!r}: a night pass names both, no other pass either')
    atts = attempts(manifest, label)
    if not atts:
        raise Refused(f'pulsar stage: no attempt in {manifest}')
    bad = rules_findings(atts)
    if bad:
        raise Refused(f'pulsar stage: {len(bad)} attempt(s) neither searched under the once-in-search rules nor '
                      f'adopted (an archived attempt is adopted by {_adopt_stage()}): {bad[:3]}')
    src = os.path.join(CD, 'master_catalog.csv')
    raw = _rows(src)
    if not raw:
        raise Refused(f'pulsar stage: {src} has no rows')
    cols = list(raw[0].keys())
    ev = []
    if night:
        other = sorted({r['date'][:10] for r in raw} - {night})
        if other:
            raise Refused(f'pulsar stage: the night pass of {night} holds rows of {len(other)} other night(s), e.g. {other[:3]} '
                          f'(its merge reads the night view of the attempts) - REFUSING')
        ev = read_evidence(evidence)
        mine = [e['cand_id'] for e in ev if e['date'][:10] == night]
        if mine:
            raise Refused(f'pulsar stage: the evidence {evidence} holds {len(mine)} row(s) of the night {night} itself, e.g. '
                          f'{mine[:3]}: the all-nights pass already holds the night - REFUSING')
        ids = {r['cand_id'] for r in raw}
        both = sorted(e['cand_id'] for e in ev if e['cand_id'] in ids)
        if both:
            raise Refused(f'pulsar stage: {len(both)} evidence row(s) carry a cand_id of this run, e.g. {both[:3]} - REFUSING')
    frames = Frames(atts, label)
    index = {(r['lst'], r['band'], r['stokes'], r['date'], round(RR.f(r['ra']), 5), round(RR.f(r['dec']), 5)): i
             for i, r in enumerate(raw)}
    rows = list(raw)
    cut, cand, inplace, missing, n_line = {}, {}, {}, [], 0
    for a in atts:
        led = None
        seen = set()
        for t in _rows(_rec(a, RR.TABLE_PULSAR)):
            k = tuple(t.values())
            if k in seen:                   # an exact duplicate decision (a cell executed twice): once
                continue
            seen.add(k)
            if led is None:
                led = collections.defaultdict(list)
                lrows = _ledger(a)
                online = on_line(lrows)     # the rows on a row line, counted in production's order (line_members)
                for r in lrows:
                    led[(r['stokes'], r['date'], int(float(r['pix_x'])), int(float(r['pix_y'])))].append(r)
            px = (t['stokes'], t['date'], int(float(t['pix_x'])), int(float(t['pix_y'])))
            pos = (round(RR.f(t['ra']), 5), round(RR.f(t['dec']), 5))
            if t['cut'] == '0':
                i = index.get((t['lst'], t['scope'], t['stokes'], t['date']) + pos)
                if i is None:               # a kept decision the row line removed after the table - its ledger row says so
                    if not any(x.get('veto_reason') == 'row-line' for x in led.get(px, ())):
                        missing.append(f"kept {t['stokes']} {t['lst']}_{t['scope']} {t['date']} pixel ({t['pix_x']}, "
                                       f"{t['pix_y']}): neither a catalog row nor a 'row-line' ledger row")
                    continue
                cut[i] = (False, t['note'])
            else:
                lr = next((x for x in led.get(px, ()) if x.get('veto_reason') == 'table'), None)
                i = index.get((t['lst'], t['scope'], t['stokes'], t['date']) + pos)
                if lr is None and i is not None and a.get('adopted') and t['date'][:10] in a['adopted'] \
                        and any(x.get('final') == '1' for x in led.get(px, ())):
                    cut[i] = (True, t['note'])  # option B: an adopted night's detection production's search kept (its
                    inplace[i] = t              # final, its catalog row) and today's table cuts - judged in place
                    continue
                if lr is None:
                    missing.append(f"cut {t['stokes']} {t['lst']}_{t['scope']} {t['date']} pixel ({t['pix_x']}, {t['pix_y']}): "
                                   f"no 'table' ledger row")
                    continue
                if id(lr) in online:        # production's order (Gregg 2026-12-18, option (d)): its row line removed the
                    n_line += 1             # detection before the table and the pulsar stage - no pulsar decision, not grouped
                    continue
                rows.append(restored_row(cols, lr, t))
                i = len(rows) - 1
                cut[i] = (True, t['note'])
                cand[i] = (lr, t)
    if missing:
        raise Refused(f'pulsar stage: {len(missing)} table decision(s) naming a pulsar do not join the catalog and the gate '
                      f'ledger, e.g. {missing[:3]}')
    before = dict(cut)
    members = []
    day, psr_pos = LazyDay(frames), RR.pulsar_positions()
    if not cut and not any(e['note_pulsar'] for e in ev):   # no table decision names a pulsar: no group to judge
        n_keep = n_drop = n_psr = 0
        plog = []
    else:
        n_keep, n_drop, plog, n_psr = RR.pulsar_consistency(rows, cut, day,
                                                            lambda r: D['excluded'](r['lst'], r['band'], r['date']),
                                                            D['G'], D['LOC'], psr_pos, groups_out=members, evidence=ev)
    evid = evidence_rows(rows, before, day, D['G'], D['LOC'], psr_pos)   # this pass's own record (a night pass: its night's)
    restored, removed, rec = [], set(), []
    for i, (x, words) in cut.items():
        if i in cand and not x:             # a cut detection of a consistent group: given back
            r = rows[i]
            restored.append(i)
            rec.append(dict(action='restored', lst=r['lst'], scope=r['band'], stokes=r['stokes'], date=r['date'],
                            pix_x=cand[i][1]['pix_x'], pix_y=cand[i][1]['pix_y'], ra=r['ra'], dec=r['dec'], cand_id=r['cand_id'],
                            words=words))
        elif i in inplace and not x:       # option B: kept in place by a consistent group (the check reads it)
            r = rows[i]
            rec.append(dict(action='kept', lst=r['lst'], scope=r['band'], stokes=r['stokes'], date=r['date'],
                            pix_x=inplace[i]['pix_x'], pix_y=inplace[i]['pix_y'], ra=r['ra'], dec=r['dec'],
                            cand_id=r['cand_id'], words=words))
        elif i not in cand and x and not before[i][0]:   # a pulsar-exempted detection of an inconsistent group: removed
            r = rows[i]
            removed.add(i)
            rec.append(dict(action='removed', lst=r['lst'], scope=r['band'], stokes=r['stokes'], date=r['date'], pix_x='',
                            pix_y='', ra=r['ra'], dec=r['dec'], cand_id=r['cand_id'], words=words))
    kept = [r for i, r in enumerate(rows) if i < len(raw) and i not in removed] + [rows[i] for i in sorted(restored)]
    _write(src, cols, kept)
    _write(os.path.join(CD, PULSAR_RECORD), PULSAR_RECORD_COLS, rec)
    _write(os.path.join(CD, PULSAR_REMOVED), cols + ['removal_reason'],
           [dict(rows[i], removal_reason=cut[i][1]) for i in sorted(removed)])
    nr = len(rows)
    _write(os.path.join(CD, PULSAR_GROUPS), PULSAR_GROUP_COLS,
           [dict(pulsar=pn, n=n, members='|'.join(rows[i]['cand_id'] if i < nr else f'evidence:{ev[i - nr]["cand_id"]}'
                                                  for i in mem), sep_arcsec=sep, r99_arcsec=r99,
                 consistent=int(ok), grouping='across-epoch' if kind == 'all' else 'per-epoch')
            for (pn, n, sep, r99, kind), (_pn, mem, ok, _k) in zip(plog, members)])
    _write(os.path.join(CD, PULSAR_EVIDENCE), EVIDENCE_COLS, evid)
    used = sorted({ev[i - nr]['cand_id'] for _pn, mem, _ok, _k in members for i in mem if i >= nr})
    n_inp = sum(1 for x in rec if x['action'] == 'kept')
    out(f'pulsar stage: {n_psr} pulsars in table decisions, {len(plog)} groups; restored {len(restored)} table-cut detections '
        f'of pulsar-consistent sources, removed {len(removed)} pulsar-exempted detections of inconsistent sources; '
        f'{n_line} table cut(s) on a row line left out (production\'s order: the line removed them first); '
        + (f'kept in place {n_inp} of the {len(inplace)} table-cut detections of adopted nights (option B); '
           if inplace else '') +
        f'{len(raw)} merged rows -> {len(kept)}; evidence recorded: {len(evid)} rows'
        + (f'; night {night}: {len(used)} of {len(ev)} frozen evidence rows joined a group' if night else ''), flush=True)
    return dict(raw=len(raw), kept=len(kept), restored=len(restored), removed=len(removed), groups=len(plog), evidence=len(evid),
                evidence_used=len(used), kept_in_place=n_inp, judged_in_place=len(inplace), on_line=n_line)


# ---------------------------------------------------------------------------------------------------------------------
# the check (step 2)
# ---------------------------------------------------------------------------------------------------------------------

def check(U, manifest, label, merged=None, catalog_dir=None, out=print, pulsar_record=None, pulsar_removed=None,
          left_out=None, served=None, served_why='no served run given', night=None):
    """The check (module docstring). Returns its counts; REFUSES (exit 2) on any finding. ``pulsar_record`` /
    ``pulsar_removed``: the pulsar stage's recorded copies (the chain passes them; default <catalog dir>/PULSAR_*).
    ``left_out``: a night pass's LEFT_OUT_ATTEMPTS (read_left_out) - every published attempt of the hour is judged,
    viewed or left out: a left-out attempt's refusal rows of the night as a viewed attempt's (judge_refusals; its rules
    record as every attempt's). ``served``: the served run directory whose state JUDGE_AGAIN_REPORT gives each removal
    (with_served; the chain's served_run), or None with ``served_why``. ``night``: the date of a night pass, whose frame beam
    tables hold that night's frames alone (the grouping refuses a frame that the frozen pass's tables hold)."""
    D = _deps()
    G, PCT, excluded = D['G'], D['PCT'], D['excluded']
    c, sd = CFG.catalog_conform, CFG.search_detect
    epoch = c.DEEP_ELEV_EPOCH
    CD = catalog_dir or U
    atts = attempts(manifest, label)
    if not atts:
        raise Refused(f'conform check: no attempt in {manifest}')
    left, left_night = read_left_out(left_out, label) if left_out else ([], None)
    bad = rules_findings(atts + left)
    if bad:
        raise Refused(f'conform check: {len(bad)} attempt(s) neither searched under the once-in-search rules nor '
                      f'adopted (adopt an archived attempt: {_adopt_stage()}; or publish with '
                      f'catalog_conform.MODE=remove under the ruling ID): {bad[:3]}')
    try:                                    # the size / axis rule (R-GREGG-20261022-ALL-APPROVED-SIZE-GATE-READMISSION-SUBAGENTS):
        szr = SZ.one_rule_of('deep', [(a['stokes'], a['rd']) for a in atts])            # one rule, the configured one
    except RuntimeError as e:
        raise Refused(f'conform check: {e}')
    src = os.path.join(CD, 'master_catalog.csv')
    raw = _rows(src)
    if not raw:
        raise Refused(f'conform check: {src} has no rows')
    cols = list(raw[0].keys())
    pulsar_record = pulsar_record or os.path.join(CD, PULSAR_RECORD)
    pulsar_removed = pulsar_removed or os.path.join(CD, PULSAR_REMOVED)
    if not os.path.exists(pulsar_record):
        raise Refused(f'conform check: no {pulsar_record} - the pulsar stage runs before the check')
    prec = _rows(pulsar_record)
    p_restored = {(p['lst'], p['scope'], p['stokes'], p['date'], round(RR.f(p['ra']), 5), round(RR.f(p['dec']), 5)): p['words']
                  for p in prec if p['action'] == 'restored'}
    p_removed = {(p['lst'], p['scope'], p['stokes'], p['date'], round(RR.f(p['ra']), 5), round(RR.f(p['dec']), 5)) for p in prec
                 if p['action'] == 'removed'}
    # option B: an adopted night's table cut that a consistent group kept in place (pulsars(), action 'kept')
    p_kept = {(p['lst'], p['scope'], p['stokes'], p['date'], round(RR.f(p['ra']), 5), round(RR.f(p['dec']), 5)):
              p['words'] for p in prec if p['action'] == 'kept'}
    quar = RR.solar_quarantine(CFG.catalog.SOLAR_AUDIT)
    find = []
    vlim = SZ.product_envelope('deep', 'V') if SZ.record_of(szr, 'V').get('judged_again') else None     # the configured limits,
    n_vlim = collections.Counter()          # judged by the values the search recorded: {'rows', 'over', 'edge'}; 'waiting':
                                            # removed by the superseded limits, within the configured ones
    at_restored = {}                        # a restored row's place in the catalog: its ledger row is no final
    for i, r in enumerate(raw) if vlim else ():
        at_restored[(r['lst'], r['band'], r['stokes'], r['date'], round(RR.f(r['ra']), 5), round(RR.f(r['dec']), 5))] = i

    def finding(direction, rule, r, words, pos=None, judge=None):
        """A finding; ``judge`` (_judged: a rule's direction-'a' finding on an adopted night) makes it the judge-again's
        removal instead, resolved to its catalog rows after the backing (option B)."""
        ra, dec = pos if pos else (r.get('ra', ''), r.get('dec', ''))
        find.append(dict(direction=direction, rule=rule, lst=r.get('lst', ''), scope=r.get('scope', r.get('band', '')),
                         stokes=r.get('stokes', ''), date=r.get('date', ''), pix_x=r.get('pix_x', ''), pix_y=r.get('pix_y', ''),
                         ra=ra, dec=dec, cand_id=r.get('cand_id', ''), words=words, judge=judge))

    def record(rule, l, b, st, words, date=''):
        find.append(dict(dict.fromkeys(CHECK_COLS, ''), direction='record', rule=rule, lst=l, scope=b, stokes=st, date=date,
                         words=words))

    def v_size_limits(a, r, pos, level, target):
        """The configured Stokes V size limits on a detection of an attempt searched under a superseded product: the
        judge-again's removal when it is over them (module docstring). A row without its recorded values is a finding."""
        try:
            j = SZ.judge_recorded(vlim, r)
        except SZ.RuleRefusal as e:
            return finding('a', 'size', r, str(e), pos)
        n_vlim.update(rows=1, over=bool(j['verdict']), edge=j['edge'])
        if j['verdict']:
            why = RR.size_limit_reason(j['verdict'], j['value'], j['limit'], j['snr'])
            finding('a', 'size', r, why, pos, judge=None if target is None else (a, level, target, why))

    finals, notes, n_ledger, bases, inoise, tracks = collections.defaultdict(list), {}, 0, {}, {}, {}
    try:                                    # the multiples' own bright-source tables (multiples_tables): the pool of
        pool = MT.Pool() if MT.active(CFG) else None     # detections they keep and the singles' table alone removes
    except MT.TablesRefused as e:
        raise Refused(f'conform check: {e}')
    n_clamped = 0                           # the rows whose table band is the lowest by the clamp (deep_table_key)

    def cell_of(a):                         # the attempt's coadd root and its I noise verdicts, once per cell
        l, b, st = a['lst'], a['scope'], a['stokes']
        base = bases[a['cell']] = bases[a['cell']] if a['cell'] in bases else cell_base(a['cell'])
        if base is None:
            record('roots', l, b, st, f'{a["cell"]} is not in {CFG.catalog.DEEP_ROOTS_CSV}: its weights.csv cannot be read')
        if base not in inoise:
            inoise[base] = i_noise_refused(base, b) if base else None
        return base

    def frame_times(a, frames, dates):      # {(S, lst, scope, date): frame times} of the attempt's frames of ``dates``
        ft = {}
        for d in dates:
            fr = frames.get(a['stokes'], a['lst'], a['scope'], d)
            if 'error' in fr:
                record('frame', a['lst'], a['scope'], a['stokes'],
                       f'search frame {fr["path"]} unreadable: {fr["error"]}', d)
            else:
                ft[(a['stokes'], a['lst'], a['scope'], d)] = fr['times']
        return ft

    def day_refused(a):                     # {date: words} of the attempt's daytime refusal rows of its Stokes
        p = os.path.join(a['rd'], 'refusals', f'{a["lst"]}_{a["scope"]}_daytime_excluded.csv')
        return {r[2]: r[4] for r in _headerless(p) if len(r) > 4 and r[3] == a['stokes']}

    def judge_refusals(a, fn, day_ref, ft, day, base, night=None):
        """Direction b on the attempt's refusal rows (of ``night`` alone when given: a night pass's left-out attempt,
        whose ``day_ref`` the caller cuts to the night, its frames read for it alone): each refusal the daytime gate,
        data_decisions or a noise rule made that it does not make today."""
        l, b, st = a['lst'], a['scope'], a['stokes']
        ref = os.path.join(a['rd'], 'refusals')
        mine = (lambda d: d == night) if night else (lambda d: True)
        for d, why in sorted(day_ref.items()):
            k = (st, l, b, d)
            if k in ft and not day.get(k):
                finding('b', 'daytime', dict(lst=l, scope=b, stokes=st, date=d),
                        f'refused as {why!r}; today the daytime gate admits the frame')
        taken = {r['date'] for r in fn}     # nights the attempt built a frame of, whatever a per-Stokes gate decided
        ddx = _rec(a, os.path.join('refusals', f'{l}_{b}_datadecisions_excluded.csv'))
        for d in sorted({r[2] for r in _headerless(ddx) if len(r) > 2}):
            if mine(d) and not excluded(l, b, d) and d not in taken:   # left out as excluded, admitted now, no frame
                finding('b', 'excluded', dict(lst=l, scope=b, stokes=st, date=d),
                        'left out by the search as excluded by data_decisions; data_decisions admits it now and the '
                        'attempt holds no frame of it - an append to the attempt takes it up (an archived attempt is '
                        f'adopted first: {_adopt_stage()}), or a re-search of the cell (--fresh) when its adoption '
                        'refuses (when the master holds no record of the night, the '
                        "master membership gate refuses the cell's whole search, every night and both Stokes, as "
                        "ABSENT until the cell's masters are rebuilt)")
        for r in _headerless(os.path.join(ref, f'{l}_{b}_sanity_V_excluded.csv')) if st == 'V' else ():
            if not mine(r[2]):
                continue
            fnr = next((x for x in fn if x['date'] == r[2]), None)
            if fnr is None or not fnr['vsanmed_jy'] or not (float(fnr['noise_jy'] or 0)
                                                           > float(fnr['vsanity_x']) * float(fnr['vsanmed_jy'])):
                finding('b', 'noise', dict(lst=l, scope=b, stokes='V', date=r[2]),
                        'refused by the V noise rule; its recorded noise and median do not refuse it')
        for r in _headerless(os.path.join(ref, f'{l}_{b}_sanity_I_excluded.csv')) if st == 'I' else ():
            if mine(r[2]) and not (inoise.get(base) and r[2] in inoise[base]):
                finding('b', 'noise', dict(lst=l, scope=b, stokes='I', date=r[2]),
                        'refused by the I noise rule; today\'s qa3 values do not refuse it')

    for a in atts:                          # one attempt at a time: its frames, then its ledger rows
        l, b, st = a['lst'], a['scope'], a['stokes']
        again = vlim is not None and bool(SZ.superseded('deep', st, SZ.read_run_record(a['rd'])))
        frames = Frames([a], label)
        base = cell_of(a)
        if (l, b) not in tracks:
            skipped = []
            tracks[(l, b)] = RR.jupiter_track(l, os.path.join(base, 'coadd_final', 'weights.csv') if base else None,
                                              skipped=skipped)
            if skipped:                     # the search refuses a track that leaves a night out (B-30, ruled 'refuse')
                record('jupiter-track', l, b, '', f'the Jupiter track has no position for {len(skipped)} co-added night(s): '
                                                  f'{skipped[:3]}')
        # ---- frame level: daytime, exclusions and the noise rules on every frame the attempt searched
        fnp = _rec(a, RR.FRAME_NOISE)
        fn = [r for r in _rows(fnp) if r['stokes'] == st and r['lst'] == l and r['scope'] == b]
        if not fn:
            record('frame noise', l, b, st, f'{fnp}: no {st} row - the search recorded no frame')
        ref = os.path.join(a['rd'], 'refusals')
        day_ref = day_refused(a)
        xref = {r[2] for r in _headerless(os.path.join(ref, f'{l}_{b}_extraction_{st}_excluded.csv')) if len(r) > 2}
        searched = [r for r in fn if r['admitted'] == '1' and r['date'] not in xref]   # extraction refused: not searched
        every = _ledger(a)
        ledger = [r for r in every if r['final'] == '1' or _veto(r) or r.get('veto_reason') == 'v110:marginal']
        n_vlim.update(waiting=0) if again else None
        for r in every if again else ():
            if r.get('veto_reason') in SZ.REMOVING:
                try:
                    n_vlim['waiting'] += not SZ.judge_recorded(vlim, r)['verdict']
                except SZ.RuleRefusal as e:
                    record('size', l, b, st, f'a detection the size product removed: {e}', r['date'])
        n_ledger += len(ledger)
        frames.prefetch({(st, l, b, r['date']) for r in searched} | {(st, l, b, d) for d in day_ref}
                        | {(st, l, b, r['date']) for r in ledger})
        ft = frame_times(a, frames, {r['date'] for r in searched} | set(day_ref))
        day = RR.daytime_verdicts(ft, quar)
        n_find = len(find)
        noise = {}
        for r in fn:
            if r['tblnoise_jy'] != '':
                noise[(st, l, b, r['date'])] = float(r['tblnoise_jy'])
        for r in searched:
            k = (st, l, b, r['date'])
            row = dict(lst=l, scope=b, stokes=st, date=r['date'])
            fk = (l, b, st, r['date'])          # the frame's catalog rows: a judge-again removal takes all of them
            if day.get(k):
                limit = sun_limits.rule(day[k])            # Gregg 2026-12-27: what was found outside the Sun limits leaves, whatever
                finding('a', limit or 'daytime', row, f'searched frame: {day[k]}',      # rules the attempt was searched with
                        judge=(a, 'frame', fk, day[k]) if limit else _judged(a, r['date'], 'frame', fk, day[k]))
            if excluded(l, b, r['date']):
                finding('a', 'excluded', row, RR.EXCLUDED, judge=_judged(a, r['date'], 'frame', fk, RR.EXCLUDED))
            if st == 'V' and r['vsanmed_jy'] and float(r['noise_jy'] or 0) > float(r['vsanity_x']) * float(r['vsanmed_jy']):
                finding('a', 'noise', row, f'searched V frame noise {r["noise_jy"]} > {r["vsanity_x"]} x the V median '
                                           f'{r["vsanmed_jy"]} it was judged with',
                        judge=_judged(a, r['date'], 'frame', fk, RR.noise_reason('V')))
            if st == 'I' and inoise.get(base) and r['date'] in inoise[base]:
                v, m = inoise[base][r['date']]
                finding('a', 'noise', row, f'searched I frame: qa3 rms {v:.1f} mJy > {sd.SANITY_X:g} x the cell '
                                           f'median {m:.1f}',
                        judge=_judged(a, r['date'], 'frame', fk, RR.noise_reason('I')))
        frames_out = {x['date'] for x in find[n_find:]}        # the frames a frame-level rule removes today
        judge_refusals(a, fn, day_ref, ft, day, base)
        # ---- candidate level: each ledger row through the search's rules in its order
        today, P, E = {}, {}, {}
        frs = {}                                # the floor's elevation of every row, one batch (floor_elevations)
        for r in ledger:
            if r.get('veto_reason') != 'v110:marginal':
                fr = frs[id(r)] = frames.get(st, l, b, r['date'])
                if 'error' not in fr:
                    P[id(r)] = sky(fr, r)
        FL = floor_elevations(ledger, P, frs, l, epoch)
        for r in ledger:
            if r.get('veto_reason') == 'v110:marginal':
                finding('b', 'v110', r, 'a v110 marginal detection removed (marginal is kept and labelled, Gregg 2026-09-04)')
                continue
            fr = frs[id(r)]
            if 'error' in fr:
                finding('a' if r['final'] == '1' else 'b', 'frame', r, f'search frame unreadable: {fr["error"]}')
                if r['final'] == '1':           # its catalogue row is still backed by it (the ledger's position): one
                    finals[(l, b, st, r['date'])].append((r, (RR.f(r['ra']), RR.f(r['dec']))))   # finding per defect
                continue
            pos = P[id(r)]
            el, words = FL[id(r)]               # the floor: exact AltAz at the frame mid-time (DEEP_ELEV_FUNCTION)
            E[id(r)] = band_elevation(l, *pos, fr, epoch)   # what keys the table's band: the formula (the tables' derivation)
            why = RR.elevation_reason(el, words)
            if why:
                today[id(r)] = ('elevation', why)
                continue
            hit = RR.jupiter_track_hit(*pos, b, tracks[(l, b)])
            if hit:
                today[id(r)] = ('jupiter-track', f'within the track of Jupiter on co-added night {hit}')
                continue
            today[id(r)] = ('', '')
        tab_rows = [r for r in ledger if today.get(id(r)) == ('', '') and _veto(r) not in ('elevation', 'jupiter-track')]
        try:                                    # the band's key, one batch: a row the exact floor keeps below every band
            keys = RR.deep_table_key([E[id(r)] for r in tab_rows], [FL[id(r)][0] for r in tab_rows], epoch)
        except RR.TableKeyRefused as e:         # takes the lowest band, as in the search
            raise Refused(f'conform check: {a["cell"]} {st} {os.path.basename(a["dir"])}: {e}')
        clamped = {id(r): (f' - its table band today is the clamp\'s: formula elevation {E[id(r)]:.2f} deg, below the lowest band, '
                           f'judged by the band at {k:g} deg (removal_rules.deep_table_key; a night searched without the clamp: '
                           f'its chain is rebased, search --tier deep --rebase-adopted)')
                   for r, k in zip(tab_rows, keys) if k != E[id(r)]}
        n_clamped += len(clamped)
        tab = table_decisions(tab_rows, frames, noise, P, E, G, PCT, key={id(r): k for r, k in zip(tab_rows, keys)})
        # an adopted night's final the table judges with a note naming a pulsar must have its recorded decision, which the
        # pulsar stage groups: an overlay whose prefilter judged another elevation floor (the formula: pulsar_decisions without
        # 'elevation') left none for a final it put below the floor that today's floor keeps - REFUSED, never judged by the
        # table alone (design 2026-12-19, section 3)
        psr_rec, psr_pre = pulsar_records(a) if a.get('adopted') else (set(), {})
        for r in tab_rows:
            k_ = (st, r['date'], int(float(r['pix_x'])), int(float(r['pix_y'])))
            if r['final'] == '1' and id(r) in tab and RR.names_pulsar(tab[id(r)][1]) and k_ not in psr_rec \
                    and _judged(a, r['date'], 'final', r, ''):
                finding('record', 'pulsar', r, PULSAR_UNDECIDED.format(
                    note=tab[id(r)][1], why=f'prefiltered as {psr_pre[k_]!r}' if k_ in psr_pre else 'not prefiltered',
                    el=FL[id(r)][0], words=FL[id(r)][1], fn=CFG.catalog_conform.DEEP_ELEV_FUNCTION), P[id(r)])
        for r in tab_rows:
            if id(r) not in tab:
                finding('a' if r['final'] == '1' else 'b', 'table', r, 'no frame noise recorded for the frame (frame_noise.csv)')
                today[id(r)] = ('?', '')
            elif tab[id(r)][0]:
                today[id(r)] = ('table', RR.table_reason(tab[id(r)][1]))
        # the row line, in PRODUCTION'S ORDER (Gregg 2026-12-18, option (d); deep_search.rowline_drop): counted among the
        # rows the night's search counted (line_members: the table's, the elevation floor's and the Jupiter track's removals
        # included), every night alike; only a row today's rules keep is removed by the line - an earlier rule's removal
        # keeps its rule
        online = on_line(ledger, sd.ROWLINE_MIN)
        for r in ledger:
            if id(r) in online and today.get(id(r)) == ('', ''):
                today[id(r)] = ('row-line', f'row-line: >= {sd.ROWLINE_MIN} detections of this epoch on one pixel row +/-1')
        for r in ledger:
            if id(r) not in today:
                continue
            rule, words = today[id(r)]
            key6 = (l, b, st, r['date'])
            pos = P[id(r)]
            if r['final'] == '1':
                if (key6 + pos) in p_removed:
                    continue                # the pulsar stage removed it (its record)
                finals[key6].append((r, pos))   # its catalogue row is backed by it whatever a rule says today
                if rule == '?':
                    continue                # its table could not be judged: reported above
                kept_psr = rule == 'table' and (key6 + pos) in p_kept and _judged(a, r['date'], 'final', r, '')
                if rule and not kept_psr:   # on an adopted night: the judge-again removes the row this final backs (no remedy)
                    jd = _judged(a, r['date'], 'final', r, _final_reason(rule, words, pos, b, tracks[(l, b)]))
                    finding('a', rule, r, words + (clamped.get(id(r), '') if rule == 'table' and not jd else ''), pos, judge=jd)
                    continue
                notes[key6 + pos] = p_kept[key6 + pos] if kept_psr else tab.get(id(r), (False, ''))[1]
                if szr['rule'] == 'envelope':   # the size / axis rule: the final passes by its own recorded verdict
                    own_ = SZ.final_findings([r], full_band=szr['full_band_size'])
                    for _r, rule_, words in own_:
                        finding('a', rule_, r, words, pos)
                    if again and not own_:
                        v_size_limits(a, r, pos, 'final', r)
                    continue
                an = RR.f(r.get('axis_norm'))   # the search's axis limit (rounded recorded values cannot exceed it when kept)
                if abs(RR.f(r['snr'])) > sd.SIZE_SNR_GATE and np.isfinite(an) and an > sd.AXIS_REMOVE:
                    finding('a', 'axis', r, f'axis ratio {an} x beam > {sd.AXIS_REMOVE} above {sd.SIZE_SNR_GATE:g} sigma', pos)
            elif rule != '?':
                if (key6 + pos) in p_restored:
                    if rule != 'table':
                        finding('b', 'pulsar', r, f'restored by the pulsar stage as a table cut; today: {rule or "kept"}', pos)
                    elif id(r) in online:   # production's order: the line removed it before the table and the pulsar stage
                        finding('a', 'row-line', r, 'restored by the pulsar stage as a table cut, on a row line: production\'s '
                                                    'order removes it by the line before the table', pos)
                    elif again:
                        v_size_limits(a, r, pos, 'catalog', at_restored.get(key6 + pos))
                    continue
                if not rule:
                    finding('b', _veto(r), r, f'removed by {r["veto_reason"]!r}; today that rule and the ones before it keep '
                                              f'it (it would reach the search\'s later gates)'
                            + (f' - the floor today: {FL[id(r)][0]:.2f} deg {FL[id(r)][1]} under catalog_conform.'
                               f'DEEP_ELEV_FUNCTION {CFG.catalog_conform.DEEP_ELEV_FUNCTION} (a night searched under '
                               f'another function: its chain is rebased, search --tier deep --rebase-adopted)'
                               if _veto(r) == 'elevation' else clamped.get(id(r), '') if _veto(r) == 'table' else ''), pos)
        if pool is not None:                # the detections the singles' table alone removes, against the multiples' table
            cand = [r for r in tab_rows if today[id(r)][0] == 'table' and id(r) not in online and r['date'] not in frames_out
                    and (r['final'] == '1' or _veto(r) == 'table')
                    and not any((l, b, st, r['date']) + P[id(r)] in s for s in (p_removed, p_restored, p_kept))]
            try:
                pool.judge(cand, tab, lambda rs: table_decisions(rs, frames, noise, P, E, G, PCT, multiples=True,
                                                                 key={id(r): k for r, k in zip(tab_rows, keys)}),
                           {id(r): k for r, k in zip(tab_rows, keys)}, P, PCT, szr, vlim=vlim if again else None)
            except MT.TablesRefused as e:
                raise Refused(f'conform check: {e}')

    for a in left:                          # a night pass's left-out attempts: their refusal rows of the night, judged
        base = cell_of(a)                   # as a viewed attempt's (the frames of those rows from their own directory)
        fn = [r for r in _rows(_rec(a, RR.FRAME_NOISE)) if r['stokes'] == a['stokes'] and r['lst'] == a['lst']
              and r['scope'] == a['scope']]
        day_ref = {d: w for d, w in day_refused(a).items() if d == left_night}
        ft = frame_times(a, Frames([a], label), set(day_ref))
        judge_refusals(a, fn, day_ref, ft, RR.daytime_verdicts(ft, quar), base, night=left_night)

    # ---- catalog level: duplicates, exclusions, backing (one catalog row per final, the pulsar stage's record apart)
    seen, groups = set(), collections.defaultdict(list)
    owner = collections.defaultdict(list)       # (lst, band, Stokes) -> the attempts of it (one, in a merged set)
    for a in atts:
        owner[(a['lst'], a['scope'], a['stokes'])].append(a)
    for i, r in enumerate(raw):
        k6 = (r['lst'], r['band'], r['stokes'], r['date'], round(RR.f(r['ra']), 5), round(RR.f(r['dec']), 5))
        dk = k6[:4] + (round(RR.f(r['ra']), 4), round(RR.f(r['dec']), 4))
        own = owner.get(k6[:3], [])
        own = own[0] if len(own) == 1 else None     # a row of no attempt, or of two: never judged again
        if dk in seen:
            finding('a', 'duplicate', r, RR.DUPLICATE, judge=_judged(own, r['date'], 'catalog', i, RR.DUPLICATE))
        seen.add(dk)
        if excluded(r['lst'], r['band'], r['date']):
            finding('a', 'excluded', r, RR.EXCLUDED, judge=_judged(own, r['date'], 'catalog', i, RR.EXCLUDED))
        if k6 in p_restored:
            continue
        groups[k6[:4]].append((i, RR.f(r['ra']), RR.f(r['dec'])))
    backs = {}                                  # id(final ledger row) -> the catalog row it backs
    for k in set(groups) | set(finals):
        cr = groups.get(k, [])
        fl = finals.get(k, [])
        pairs = paired(cr, [(j, p[0], p[1]) for j, (_r, p) in enumerate(fl)])
        uc = set(pairs.values())
        backs.update((id(fl[j][0]), i) for j, i in pairs.items())
        for i, _ra, _de in cr:
            if i not in uc:
                finding('a', 'unbacked', raw[i], RR.UNBACKED)
                find[-1]['row'] = i         # the judge-again's removal of the row takes this finding with it
        for j, (r, pos) in enumerate(fl):
            if j not in pairs:
                finding('b', 'unpublished', r, 'a final detection without its catalog row', pos)

    # ---- the judge-again (option B; J1 of OPTB_CATALOG_PLAN 2b): a rule's direction-'a' finding on an adopted night
    removal, judged_rep = _judge_again(find, raw, backs)

    vlab = RR.v110_labels(U)
    fkeys = {(r['stokes'], r['lst'], r['band'], r['date']) for r in raw}
    back = [] if pool is None else pool.rows(raw, backs, judged_rep, cols,
                                             lambda led, pos: restored_row(cols, led, dict(led, ra=pos[0], dec=pos[1]), MT.TAG))
    fkeys |= {(r['stokes'], r['lst'], r['band'], r['date']) for r in back}
    RR.frame_times(U, fkeys)
    BR, BM = RR.frame_beam_ratios(U, night), RR.frame_bmaj(U, night)
    kept, second, judged = [], [], []
    for i, r in enumerate(raw):
        if i in removal:                        # the judge-again's: production's words for its first rule in its order
            judged.append({**r, 'removal_reason': removal[i]})
            continue
        r = dict(r)
        k6 = (r['lst'], r['band'], r['stokes'], r['date'], round(RR.f(r['ra']), 5), round(RR.f(r['dec']), 5))
        fk = (r['stokes'], r['lst'], r['band'], r['date'])
        v = vlab.get((r['lst'], r['band'], r['date'], round(RR.f(r['ra']), 2), round(RR.f(r['dec']), 2)), '')
        r['fp_prediction'] = r.get('fp_prediction') or ((v if v else 'in-chain pass (verdict file not found)')
                                                        if r['stokes'] == 'V' else '')
        r['conform_note'] = p_restored[k6] if k6 in p_restored else (notes.get(k6, '') or '')
        cols_, why = RR.size_axis(r, BM.get(fk), BR.get(fk), rule=szr['rule'])   # production's columns and flags; a removal
        r.update(cols_)                                           # it would make (a row the search left without its own axis
        if why and szr['rule'] == 'envelope' and why.startswith(SZ.AXIS_STEP_REASON):   # measure) is a finding, not a silent
            second.append({**r, 'removal_reason': why})          # keep - but the conformance's axis step on the rule's
            continue                                              # attempts: the second gate ('second_gate'), removed here
        if why:
            finding('a', 'size' if why.startswith('gaussfit') else 'axis', r, why)
        kept.append(r)
    pooled = []                                 # the pool's rows as conformed rows: the same columns, the same second gate
    for r in back:
        fk = (r['stokes'], r['lst'], r['band'], r['date'])
        cols_, why = RR.size_axis(r, BM.get(fk), BR.get(fk), rule=SZ.record_of(szr, r['stokes'])['rule'])
        if why:
            pool.n['size or axis rule'] += 1
            continue
        pooled.append({**r, **cols_, 'fp_prediction': r.get('fp_prediction') or ('in-chain pass (verdict file not found)'
                                                                                if r['stokes'] == 'V' else '')})

    jp = os.path.join(CD, JUDGE_AGAIN_REPORT)
    if find:
        _write(os.path.join(CD, CHECK_REPORT), CHECK_COLS, find)
        if os.path.exists(jp):
            os.remove(jp)                       # a refused check removes nothing: no earlier pass's removals reported
        n = collections.Counter((x['direction'], x['rule']) for x in find)
        raise Refused(f'conform check: {len(find)} finding(s) - ' + ', '.join(f'{d}:{r} {v}' for (d, r), v in sorted(n.items()))
                      + f' (direction a: a published row or searched frame a rule removes; b: a removal no rule makes today) '
                      f'- {CHECK_REPORT} written, nothing published (the judge-again would have removed {len(judged)} '
                      f'row(s)); an archived attempt is adopted by '
                      f'{_adopt_stage()}, a cell re-searched (--fresh) when its adoption refuses')

    # ---- passed: production's outputs, nothing removed
    removed = _rows(pulsar_removed)
    if len(removed) != len(p_removed):
        raise Refused(f'conform check: {pulsar_removed} holds {len(removed)} rows, the pulsar stage\'s record {len(p_removed)}')
    try:                                # before any output: a served run it cannot read refuses, nothing published;
        if served is None:              # so does none once the deep run is a versioned run (unserved_refusal)
            bad = unserved_refusal(label, served_why)
            if bad:
                raise Refused(f'conform check: {bad}')
        judged_rep = with_served(judged_rep, served, served_why)
    except Refused:
        if os.path.exists(jp):
            os.remove(jp)               # no earlier pass's removals reported
        raise
    shutil.copy(merged or src, os.path.join(CD, 'master_catalog_asrun.csv'))
    ocols = cols + ['fp_prediction', 'size_beams', 'size_flag', 'axis_norm', 'axis_flag', 'conform_note']
    _write(src, ocols, kept)
    _write(os.path.join(CD, 'master_catalog_removed.csv'), ocols + ['removal_reason'], removed + judged + second)
    _write(jp, JUDGE_AGAIN_COLS, judged_rep)  # every pass (a header alone: nothing judged again removed)
    if pool is not None:                      # every pass: what the stage 'multiples' may give back (a header alone: nothing)
        _write(os.path.join(CD, MT.POOL), ocols + MT.POOL_COLS, pooled)
        out(f'conform check: {pool.words(pooled)}', flush=True)
    elif os.path.exists(os.path.join(CD, MT.POOL)):
        os.remove(os.path.join(CD, MT.POOL))  # no pool of an earlier pass under other settings
    if os.path.exists(os.path.join(CD, CHECK_REPORT)):
        os.remove(os.path.join(CD, CHECK_REPORT))       # a passing check leaves no report of an earlier refusal
    sg = (f'; the size / axis rule\'s attempts: production\'s axis step (2.0 x beam above 8 sigma; production\'s behavior, '
          f'CONFORM_AXIS_UNDER_RULE=second_gate) as the second gate removed {len(second)}'
          if szr['rule'] == 'envelope' and SZ.conform_axis_step(szr) else '')
    ja = (f'; the judge-again removed {len(judged)} on adopted nights'
          + (' and by the Stokes V size limits' if n_vlim['over'] else '') + f' ({len(judged_rep)} decisions in '
          f'{JUDGE_AGAIN_REPORT}, their served state from {judged_rep[0]["served_run"]})' if judged_rep else '')
    by = [w for w, n in (('the judge-again', judged_rep), ('the second gate', second)) if n]
    out(f'conform check: {len(raw)} rows, every removal rule re-evaluated in both directions ({n_ledger} ledger rows, '
        f'{len(atts)} attempts' + (f'; the refusal rows of the night of {len(left)} left-out attempts' if left else '')
        + '): ' + ('nothing missed, nothing removed but by ' + ' and '.join(by) if by else
                   'nothing removed, nothing missed')
        + f' -> {len(kept)} conformant (the pulsar stage restored {len(p_restored)}, removed {len(p_removed)}{sg}{ja})',
        flush=True)
    if vlim is not None:
        old = SZ.record_of(szr, 'V')['judged_again']
        out(f'conform check: the Stokes V size limits ({vlim.label()}) judged {n_vlim["rows"]} detection(s) of '
            f'{sum(old.values())} attempt(s) searched under a superseded product ({", ".join(m[:12] for m in old)}) from their '
            f'recorded values: {n_vlim["over"]} over the limits; {n_vlim["edge"]} within the recorded values\' rounding of a limit '
            f'(judged at the recorded S/N). WAITING: {n_vlim["waiting"]} detection(s) the superseded limits removed are within '
            f'the present ones and are not in this catalog: the later gates never measured them. Each enters, or is removed by '
            f'those gates, with a full search of its cell (search --tier deep --cells <cell> --fresh), not with an appended night '
            f'(docs/specs/deep_size_limits.md)', flush=True)
    if n_clamped:
        out(f'conform check: {n_clamped} ledger row(s) the exact elevation floor keeps have a formula elevation below the lowest '
            f'band of the bright-source table: judged by that band (catalog_conform.DEEP_TABLE_CLAMP_MIN_DEG '
            f'{c.DEEP_TABLE_CLAMP_MIN_DEG:g} deg)', flush=True)
    return dict(raw=len(raw), kept=len(kept), ledger=n_ledger, attempts=len(atts), second_gate=len(second),
                judged_again=len(judged), left_out=len(left), v_size_limits=dict(n_vlim), multiples_pool=len(pooled),
                served_run=served if served is not None else f'none ({served_why})')


def served_arg(sv):
    """(served run directory, None) or (None, why) of the check's command-line served argument: an existing absolute
    directory, or 'none: <why>' (the chain's, CC.served_run). REFUSES (exit) anything else."""
    if sv.startswith('none:'):
        return None, sv[len('none:'):].strip()
    if not (os.path.isabs(sv) and os.path.isdir(sv)):
        raise SystemExit(f'conform_check check: the served run {sv!r} is not an existing absolute directory or '
                         f'"none: <why>"')
    return sv, None


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    opt = [a for a in argv if a.startswith('--left-out=')]
    of = [a[len('--night='):] for a in argv if a.startswith('--night=')]
    argv = [a for a in argv if not a.startswith(('--left-out=', '--night='))]
    if not ((len(argv) in (4, 6) and argv[0] == 'pulsars' and not opt + of)
            or (len(argv) in (5, 7, 8) and argv[0] == 'check' and len(opt) <= 1 and len(of) <= 1)):
        raise SystemExit('usage: conform_check pulsars <run dir> <merged attempts> <label> [<frozen evidence> <night>] | '
                         'check <run dir> <merged attempts> <label> <merged catalogue> [<pulsar record> '
                         '<pulsar removed> [<served run directory> | "none: <why>"]] '
                         '[--left-out=<a night pass\'s LEFT_OUT_ATTEMPTS>] [--night=<its date>]')
    from exopipe.phase3.core import env
    env.legacy()
    n = apply_forwarded(os.environ.get(OVERRIDES_ENV, ''))
    if n:
        print(f'conform_check: {n} config override(s) forwarded by the chain', flush=True)
    if argv[0] == 'pulsars':
        pulsars(argv[1], argv[2], argv[3], evidence=argv[4] if len(argv) == 6 else None, night=argv[5] if len(argv) == 6 else None)
    else:
        served, why = served_arg(argv[7] if len(argv) == 8 else 'none: not given')
        check(argv[1], argv[2], argv[3], merged=argv[4], pulsar_record=argv[5] if len(argv) >= 7 else None,
              pulsar_removed=argv[6] if len(argv) >= 7 else None,
              left_out=opt[0][len('--left-out='):] if opt else None, served=served, served_why=why,
              night=of[0] if of else None)


if __name__ == '__main__':
    main()
