"""Shared pieces of `exopipe3 dewarp` (steps/dewarp.py): the roots of one run, the ONE acceptance function, the measurement
table reader, routing (gate G-D2), the window gates (G-W, G-D0, G-D1, G-D3) and the in-place consistency checks.

Light at import (stdlib only): the in-place modules (phase3_master_dewarp -> cascade_dewarp -> PyBDSF, pb_apply -> reproject)
are imported inside the functions that need them.
"""
import ast
import csv
import hashlib
import os
import re

STAGES = ('stage', 'measure', 'apply', 'verify', 'record')
# Section keys read IN PLACE during the window (their values live in the production modules' own constants); every one is
# in dewarp.PROTECTED_KEYS (no override can reach the in-place code) and gate_in_place compares the values.
IN_PLACE = ('ANCHOR_SUBBAND', 'ANCHOR_FALLBACK', 'ANCHOR_FREQ_MHZ', 'ANCHOR_MATCH_RADIUS_ARCMIN', 'ANCHOR_FLUX_RATIO',
            'CASCADE_MATCH_RADIUS_BASE_ARCMIN', 'CASCADE_MATCH_RADIUS_EXPONENT', 'CASCADE_FLUX_RATIO', 'CASCADE_FLUX_CENTER',
            'MAX_CONSECUTIVE_FAILURES', 'MIN_WARP_ANCHORS', 'OUTLIER_CLIP_SIGMA', 'OUTLIER_CLIP_ITERS', 'WARP_RBF_KERNEL',
            'WARP_RBF_SMOOTHING', 'WARP_RBF_EPSILON', 'WARP_RBF_SNR_WEIGHTING', 'ANCHOR_MIN_ELEVATION_DEG',
            'ANCHOR_EAST_MIN_ELEVATION_DEG', 'ANCHOR_MAX_ISLAND_BEAM_AREAS', 'MIN_ANCHORS', 'HELDOUT_MIN_GAIN_AS', 'CV_FOLDS',
            'CV_SEED', 'VLSSR_BORDER_FRACTION', 'VLSSR_PEAK_FILTER_PX', 'VLSSR_N_PEAKS', 'VLSSR_CENTROID_BOX_PX',
            'VLSSR_MAX_SEP_ARCMIN', 'VLSSR_TAIL_PERCENTILE', 'SCREEN_STATS_BORDER_FRACTION', 'RESAMPLE_METHOD',
            'RESAMPLE_ORDER', 'PB_FLOOR', 'D5_DECIMALS', 'D5_SRC_TOL_ARCMIN', 'D5_MIN_COMMON_PEAKS', 'D6_POOL_RANGE',
            'D6_PROD_TOL', 'D6_PROD_SE_MULT', 'D6_MIN_SOURCES', 'D6_PEAK_RMS_MULT', 'D6_PEAK_FILTER_PX', 'D6_INNER_FRACTION',
            'D6_MIN_INNER_PIXELS', 'D6_BOX_HALF_PX', 'D6_BOOTSTRAP_N', 'D6_BOOTSTRAP_SEED', 'D6_EXEMPT_NAME_PARTS',
            'D4_MIN_SIBLINGS')
# The modules check_mdewarp_gen.py imports in its child (from the production repository it inserts at sys.path[0]: core.legacy
# runs it exactly as production does) and their branch counterparts the step measures and applies with in process. D3 of the
# content test compares the step's apply with the CHILD's resample, so they must be the same code (gate_child_modules).
CHILD_MODULES = (('exopipe/phase3/phase3_master_dewarp.py', 'exopipe/phase3/lib/dewarp/master_dewarp.py'),
                 ('exopipe/phase3/pb_apply.py', 'exopipe/phase3/lib/masters/pb_apply.py'),
                 ('exopipe/phase2/cascade_dewarp.py', 'exopipe/phase2/cascade_dewarp.py'),
                 ('exopipe/phase2/extractor_pb_75.py', 'exopipe/phase2/extractor_pb_75.py'),
                 ('exopipe/common/phase2_config.py', 'exopipe/common/phase2_config.py'),
                 ('exopipe/common/pipeline_config.py', 'exopipe/common/pipeline_config.py'))
# the one permitted difference: the import line rewritten by the move commit (6bc74ca; master_dewarp.py:294)
CHILD_PERMITTED_LINE_DIFFS = {'exopipe/phase3/lib/dewarp/master_dewarp.py':
                              (('    from exopipe.phase3.lib.masters import pb_apply as PB',
                                '    from exopipe.phase3 import pb_apply as PB'),),
                              # the PB-map product name (R-GREGG-20261117-PB-PRODNAME-AND-PBDIFFUSE-SH-CARDS-GO): the branch's
                              # build_name / parse_name are core.products, production's exopipe.common.phase3_products
                              'exopipe/phase3/lib/masters/pb_apply.py':
                              (('    from exopipe.phase3.core.products import build_name, parse_name',
                                '    from exopipe.common.phase3_products import build_name, parse_name'),)}
# module functions a B-30 site's test may call (core.fallback.site_lines): pb_apply's path helper
CHILD_PURE_CALLS = ('_deep_path',)
# THE CI PIN of each branch module above: the sha256 of its production-equivalent text (child_production_text: the permitted
# lines rewritten, the B-30 site lines removed - the text G-D0b compares with production). tests/test_dewarp_child_pins.py
# (CI, data-free) refuses a branch file whose text no longer hashes to its pin; tests/test_dewarp.py (node) checks that each pin
# is the sha256 of production's module. A change to one of these files re-runs G-D0b against production on a node and updates
# its pin in the same pull request.
# measured 2026-11-25 on lwacalim07: each equals the sha256 of production's module at exopipe 4c7098c (G-D0b passes)
# except pb_apply.py and master_dewarp.py, changed on 2026-12-29 (empirical beam, off without its table): G-D0b refuses the Master dewarp step
# until production's copy is changed too; the per-hour chain does not use that step
CHILD_PINS = {
    'exopipe/phase3/lib/dewarp/master_dewarp.py': '26746af53dba3e6bb9d0fa994b73d8aae208414cd9b77527a330db4c33a62c93',
    'exopipe/phase3/lib/masters/pb_apply.py': '6206bed446ebddd9387d0b1b33fce45a359c0ec1369cf41415879208cd0291eb',
    'exopipe/phase2/cascade_dewarp.py': 'c213471afd2f62c0dccd5e0568555d31ea0357b1b027f14230494d4e1b68a0bd',
    'exopipe/phase2/extractor_pb_75.py': '50a0f0cb61cabb3c91bef8e6e163b0df80dc252d83c492bbbe03f5bcbb16c156',
    'exopipe/common/phase2_config.py': '97995cf23641bf7c421953aa4ce6f6e381e15f564dd0a99c1f9ba5876e4a7c58',
    'exopipe/common/pipeline_config.py': '97799ba3449c11e03f8238c08852886b46211337a200ba385566475e0866f39a'}
CELL_STAGES = ('apply', 'verify', 'record')
THREAD_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')
CONTENT_OK = 'INSTALL_CONTENT_OK'        # sidecars written by check_mdewarp_gen beside the generation (CMG:166, :177)
APPLIED_SCREEN = 'APPLIED_SCREEN.json'
REBUILD_OK = 'REBUILD_CONTENT_OK'        # <REBUILD_CHECK_ROOT>/<cell>/ (chain_cell.sh:23; phase3_install.py:224)
# SCREENS KEYED BY CONTENT (FOLD_IN 2026-10-26, the deep chat's 'STALE SCREENS' finding: screen files exist for 04h 18 MHz and
# 21h 41 MHz, whose masters were rebuilt without the master dewarp): the measure stage writes, beside the LST's table, the md5
# of every screen it saved and of the two files that screen was measured on (dewarp.MEASURE_FILES of the scope, as staged -
# the staged copy is md5-verified against its source). The apply stage applies a keyed screen only to those exact bytes (gate
# G-A12): a screen whose content changed since it was measured, or a master that is not the one it was measured on, REFUSES
# and is never applied; nothing is matched by name or time. Since 2026-11-25 a measured scope without a saved screen has a
# row too (screen, screen_md5 and n_anchors empty): the md5 of its measured files, the identity the record stage's G-R4
# needs. Class 'dewarp_screen_key' (lib/dewarp/tests.py). A measurement without keys (made before they existed: every
# production measurement) is applied as production applies it, with the note NO_KEY_NOTE - unless
# dewarp.SCREEN_KEY_REQUIRED, which refuses it.
SCREEN_KEYS = 'screen_keys_{lst}.csv'    # <measure dir>/tables/
KEY_COLUMNS = ['lst', 'scope', 'screen', 'screen_md5', 'n_anchors', 'master', 'master_md5', 'pbcorr', 'pbcorr_md5',
               'measured_at', 'keyed_utc']
NO_KEY_NOTE = 'no screen key: measurement predates keying'


def cfg():
    from exopipe.phase3.config import CFG
    return CFG


def C():
    return cfg().dewarp


def branch_root():
    """The repository root this package runs from (…/exopipe_refactor): lib/dewarp/ -> lib -> phase3 -> exopipe -> root."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))


def md_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'master_dewarp.py')


def refusal(msg):
    from exopipe.phase3.core.record import Refusal
    return Refusal(msg)


# ---------------------------------------------------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------------------------------------------------

def parse_stages(spec):
    """'--stages a,b' -> the stages in pipeline order. 'stage' is part of 'measure' (it never runs alone)."""
    if not spec:
        return list(STAGES)
    want = [s.strip() for s in spec.split(',') if s.strip()]
    bad = [s for s in want if s not in STAGES]
    if bad:
        raise ValueError(f'unknown stage(s) {bad}; stages: {",".join(STAGES)}')
    if 'stage' in want and 'measure' not in want:
        raise ValueError("stage 'stage' only runs with 'measure' (it stages the measured masters to node-local scratch)")
    if 'measure' in want and 'stage' not in want:
        want.append('stage')              # spec 1.3: staging is part of the measurement (skipped when STAGE_INPUTS False)
    return [s for s in STAGES if s in want]


# ---------------------------------------------------------------------------------------------------------------------
# acceptance (ONE function: dewarp_lst.sh:44-49 = phase3_master_dewarp.py:416 = check_mdewarp_gen.py:82, :88)
# ---------------------------------------------------------------------------------------------------------------------

def accepted(row, min_gain_as):
    """(a)+(b') on the cell's FINAL table row (R-MASTER-DEWARP-ACCEPTANCE-A-AND-B-PRIME): status 'OK' and
    float(anchor_off_med_as) - float(cv_resid_med_as) >= min_gain_as arcsec on the WRITTEN values; a missing row or an
    unparsable value is not accepted (dewarp_lst.sh:44-49 = phase3_master_dewarp.py:416)."""
    try:
        return bool(row) and row['status'] == 'OK' and \
            float(row['anchor_off_med_as']) - float(row['cv_resid_med_as']) >= min_gain_as
    except (KeyError, TypeError, ValueError):
        return False


def read_table(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def final_rows(path, lst=None):
    """{(lst, scope): the LAST row} of a measurement table (rows are appended per attempt, phase3_master_dewarp.py:342-348;
    the final row decides: dewarp_lst.sh:41, check_mdewarp_gen.py:80-81)."""
    out = {}
    for r in read_table(path):
        if lst is None or r.get('lst') == lst:
            out[(r.get('lst'), r.get('scope'))] = r
    return out


class Measurement:
    """One LST's measurement in MD's layout: <dir>/tables/table_<LST>.csv and <dir>/<LST>/maps/<scope>_warp_screen.fits."""

    def __init__(self, mdir, lst):
        self.dir = os.path.abspath(mdir)
        self.lst = lst
        self.table = os.path.join(self.dir, 'tables', f'table_{lst}.csv')

    def screen(self, scope):
        return os.path.join(self.dir, self.lst, 'maps', f'{scope}_warp_screen.fits')

    def screens(self):
        import glob
        return sorted(glob.glob(os.path.join(self.dir, self.lst, 'maps', '*_warp_screen.fits')))

    def exists(self):
        return os.path.isfile(self.table)

    def final_row(self, scope):
        return final_rows(self.table, self.lst).get((self.lst, scope))

    def keys(self):
        """<dir>/tables/screen_keys_<LST>.csv: the content key of every screen of the LST (SCREEN_KEYS)."""
        return os.path.join(self.dir, 'tables', SCREEN_KEYS.format(lst=self.lst))

    def screen_key(self, scope):
        """The content key of the scope's screen (its row of keys()); {} when the measurement keyed its screens but not this
        one; None when it keyed none (no keys file: a measurement made before the keys existed, or by production)."""
        if not os.path.isfile(self.keys()):
            return None
        rows = [r for r in read_table(self.keys()) if (r.get('lst'), r.get('scope')) == (self.lst, scope)]
        return rows[-1] if rows else {}


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def md5_without_card(path, keyword):
    """md5 of the file as it was before the card ``keyword`` was appended to its primary header within the header's padding
    (the record stage's own MDWSTAT stamp: Header.set appends a new card, and stamp_mdwstat refuses a write that changes
    the file size): the primary header blocks are read with ordinary reads (no memory map), the card removed, the header
    re-serialized to the same length, and the rest of the file streamed after it. None when the card is absent, the
    header has no END card, or the header without the card has another length."""
    import warnings
    from astropy.io import fits
    end = b'END' + b' ' * 77
    with open(path, 'rb') as f:
        raw = b''
        while True:
            blk = f.read(2880)
            if len(blk) < 2880:
                return None
            raw += blk
            if any(blk[i:i + 80] == end for i in range(0, 2880, 80)):
                break
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            hdr = fits.Header.fromstring(raw.decode('ascii', 'replace'))
            if keyword not in hdr:
                return None
            del hdr[keyword]
            bare = hdr.tostring().encode('ascii')
        if len(bare) != len(raw):
            return None
        h = hashlib.md5(bare)
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def sha1(path):
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------------------
# screens keyed by content (SCREEN_KEYS; gate G-A12)
# ---------------------------------------------------------------------------------------------------------------------

def measured_files(cell_dir_final, scope):
    """(plain, pbcorr): the two files a scope's screen is measured on (dewarp.MEASURE_FILES) in a coadd_final directory."""
    return tuple(os.path.join(cell_dir_final, n.format(scope=scope)) for n in C().MEASURE_FILES)


def screen_key_rows(meas, measured, keyed_utc):
    """One SCREEN_KEYS row per scope the measurement measured for its LST. ``measured``: {scope: ((plain path, md5), (pbcorr
    path, md5))} of the files each scope was measured on (the staged copies' sources and their md5, verified equal at
    staging). A scope with a saved screen gets the screen's path, md5 and NANCHOR; a measured scope without one (a refusal
    before or at the screen, NOT ATTEMPTED, no wideband master) gets empty screen, screen_md5 and n_anchors and still the md5
    of its two measured files: the identity of the measured master that the record stage's gate G-R4 compares with the
    master it stamps (2026-11-25, PR 173 follow-up; before, such a scope had no row and G-R4 only noted it). A screen of a
    scope that was not measured refuses."""
    from astropy.io import fits
    finals = final_rows(meas.table, meas.lst) if meas.exists() else {}
    screens = {}
    for scr in meas.screens():
        scope = os.path.basename(scr)[:-len('_warp_screen.fits')]
        if scope not in measured:
            raise refusal(f'G-D6: {scr} is a screen of {meas.lst} {scope}, which this measurement did not measure')
        screens[scope] = scr
    rows = []
    for scope, ((plain, pmd5), (pbc, bmd5)) in measured.items():
        row = finals.get((meas.lst, scope)) or {}
        scr = screens.get(scope)
        rows.append(dict(lst=meas.lst, scope=scope, screen=os.path.relpath(scr, meas.dir) if scr else '',
                         screen_md5=md5(scr) if scr else '',
                         n_anchors=fits.getheader(scr, 'SCREEN_X').get('NANCHOR', '') if scr else '', master=plain,
                         master_md5=pmd5, pbcorr=pbc, pbcorr_md5=bmd5, measured_at=row.get('measured_at', ''),
                         keyed_utc=keyed_utc))
    return rows


def write_screen_keys(meas, rows):
    """Write <measure dir>/tables/screen_keys_<LST>.csv once (a key file is never appended to or overwritten), placed
    (core/placement.atomic: the directory's rule for the new file; a refusal - PlacementRefusal, a record.Refusal: the
    measurement unit records it as refused - leaves no key file and no temporary file). A killed earlier write's temporary
    file is removed first (placement.sweep). Returns it."""
    from exopipe.phase3.core import placement        # here: this module is light at import
    p = meas.keys()
    if os.path.exists(p):
        raise refusal(f'{p} already exists - a measurement keys its screens once')
    os.makedirs(os.path.dirname(p), exist_ok=True)
    placement.sweep([p])
    with placement.atomic(p) as tmp, open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=KEY_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return p


def screen_key_problems(key, screen, plain, pbcorr):
    """[] when the screen and the two files a dewarp would start from are, byte for byte (md5), the ones the key was made
    for; else one line per difference (gate G-A12; never matched by name or time)."""
    out = []
    for what, path, want, was in (('screen', screen, key.get('screen_md5'), os.path.join('<measurement>', key.get('screen') or '')),
                                  ('master', plain, key.get('master_md5'), key.get('master')),
                                  ('pbcorr sibling', pbcorr, key.get('pbcorr_md5'), key.get('pbcorr'))):
        if what == 'screen' and not key.get('screen_md5'):
            out.append(f'the measurement saved no screen for {key.get("scope")} (its key row records only the md5 of the '
                       f'measured master and pbcorr sibling): there is no keyed screen to apply')
            continue
        if not os.path.isfile(path):
            out.append(f'{what} {path} missing')
            continue
        got = md5(path)
        if got != want:
            out.append(f'{what} {path} md5 {got} != the key {want} (measured: {was})')
    return out


def measured_master_identity(meas, roots, cell):
    """G-R4 (the record stage's own gate; the coordinator's decision of 2026-11-25 on PR 173): a not-accepted cell's masters
    are stamped only with a status measured on THOSE masters. The measurement's screen key (SCREEN_KEYS) names the md5 of
    the two files the scope was measured on (dewarp.MEASURE_FILES); the same two files of the promoted rebuild must have
    that md5 - or, when they carry an MDWSTAT card (this stage's own earlier stamp, on a rerun), that md5 with the card
    removed (md5_without_card). Nothing is matched by name or time. Returns (identity, problems):
      identity None - the measurement records no identity of the master it measured for the scope (no key file: made
          before the keys existed, or by production; or no key row: keyed before 2026-11-25, when only scopes with a saved
          screen got a row); then only G-A11's time check applies. Since 2026-11-25 the measure stage keys every measured
          scope (screen_key_rows), so a v2 measurement always records the identity;
      problems [] - both files are the measured bytes; else one line per file naming the measured file and md5 and the
          promoted file and md5."""
    scope = cell.split('_', 1)[1]
    key = meas.screen_key(scope) if meas is not None else None
    if not key:
        return None, []
    plain, pbc = measured_files(os.path.join(roots.rebuild, cell, 'coadd_final'), scope)
    ident, probs = {}, []
    for what, path, want, was in (('master', plain, key.get('master_md5'), key.get('master')),
                                  ('pbcorr sibling', pbc, key.get('pbcorr_md5'), key.get('pbcorr'))):
        if not os.path.isfile(path):
            probs.append(f'the measured {what} {was} (md5 {want}) has no promoted copy: {path} missing')
            continue
        got, how = md5(path), 'md5'
        if got != want:
            bare = md5_without_card(path, 'MDWSTAT')
            if bare != want:
                probs.append(f'the measured {what} {was} has md5 {want}, the promoted {path} md5 {got}'
                             + (f' ({bare} with its MDWSTAT card removed)' if bare else ''))
                continue
            how = 'md5 with its MDWSTAT card removed'
        ident[what] = {'path': path, 'md5': want, 'matched_by': how, 'measured': was}
    return ident, probs


# ---------------------------------------------------------------------------------------------------------------------
# roots of one run (spec 4.2: --out re-roots measure/, gen/ and archive/)
# ---------------------------------------------------------------------------------------------------------------------

class Roots:
    def __init__(self, args, run):
        c, CFG = C(), cfg()
        self.rerooted = getattr(args, 'out', None) is not None
        self.out = os.path.abspath(run.out_root)
        self.working = CFG.paths.COADD_SB_ROOT          # the deep working tree (shared root, decision 3)
        self.rebuild = c.REBUILD_ROOT
        self.check = c.REBUILD_CHECK_ROOT
        if self.rerooted:
            self.gen = os.path.join(self.out, 'gen')
            self.measure_base = os.path.join(self.out, 'measure')
            self.archive = os.path.join(self.out, 'archive')
        else:
            self.gen = c.GEN_ROOT
            self.measure_base = c.MEASURE_ROOT
            self.archive = CFG.paths.PHASE3_ARCHIVE_ROOT
        self.measure_dir = os.path.join(self.measure_base, run.run_id)
        self.archive_run = CFG.paths.ARCHIVE_RUN
        self.record_dir = os.path.join(self.archive, c.SCREEN_RECORD_DIR, self.archive_run)
        self.record_csv = os.path.join(self.record_dir, c.SCREEN_RECORD_FILE)
        self.production_record = os.path.join(CFG.paths.PHASE3_ARCHIVE_ROOT, c.SCREEN_RECORD_DIR, self.archive_run,
                                              c.SCREEN_RECORD_FILE)
        self.work = getattr(args, 'work', None)
        self.records = os.path.join(self.out, '_records', 'dewarp')

    def gen_of(self, cell):
        return os.path.join(self.gen, cell, C().GEN_DIR)

    def promoted_master(self, cell):
        lst, scope = cell.split('_', 1)
        return os.path.join(self.rebuild, cell, 'coadd_final', C().MEASURE_FILES[0].format(scope=scope))

    def rebuild_ok(self, cell):
        return os.path.join(self.check, cell, REBUILD_OK)

    def source_dir(self, lst, scope):
        """Staging source of one scope: the first of (REBUILD_ROOT, paths.COADD_SB_ROOT) whose <cell>/coadd_final holds the plain
        measured file - decided per FILE, as dewarp_lst.sh:24-26."""
        plain = C().MEASURE_FILES[0].format(scope=scope)
        for r in (self.rebuild, self.working):
            d = os.path.join(r, f'{lst}_{scope}', 'coadd_final')
            if os.path.isfile(os.path.join(d, plain)):
                return d
        return None

    def write_roots(self, stages, stamp=False):
        """The roots this run writes under, by stage (gate G-W). ``stamp``: a not-accepted cell's MDWSTAT card will be written
        (steps_cell.stamp_mdwstat), on the promoted rebuild, which --out does not re-root."""
        out = [('records', self.records)]
        if 'measure' in stages:
            out.append(('measure dir', self.measure_dir))
        if 'apply' in stages or 'verify' in stages:
            out.append(('generation root', self.gen))
        if 'record' in stages:
            out.append(('archive record dir', self.record_dir))
            if stamp:
                out.append((STAMP_ROOT, self.rebuild))
        return out


def scratch_root(work):
    """The node-local scratch root (core/fitsio rules): --work, else the site file's SCRATCH_ROOT for this host."""
    from exopipe.phase3.core import fitsio
    return fitsio.scratch_root(work)


# ---------------------------------------------------------------------------------------------------------------------
# routing (G-D2)
# ---------------------------------------------------------------------------------------------------------------------

def routed_scopes(roots):
    """{(lst, scope)} routed to the LST dewarp. ROUTE_SOURCE 'screen_record' (production since exopipe_ops e16201c,
    2026-10-13 04:57 UTC, chain_cell.sh:38-44; ledger IMPL-D1-COADD-BEAM-GATE-READS-COADD-IMAGE-AND-REBUILD-ROUND-20261013
    'CHAIN FIX') = the cells whose LATEST row of the archived screen record this run uses says applied=1 (production's
    `{(lst, scope): applied}` dict - the last row wins); 'accepted_list' = the 2026-10-07 round's hand list
    accepted_rebuilt.csv (production until e16201c; dewarp_driver.sh:5 still reads it to choose the LSTs it waits for)."""
    c = C()
    if c.ROUTE_SOURCE == 'accepted_list':
        path = route_list_path()
        if not os.path.isfile(path):
            raise refusal(f'G-D2: routing list {path} not found')
        rows = read_table(path)
        if rows and not {'lst', 'scope'} <= set(rows[0]):
            raise refusal(f'G-D2: routing list {path} lacks the columns lst,scope')
        return {(r['lst'].strip(), r['scope'].strip()) for r in rows}, path
    if c.ROUTE_SOURCE == 'screen_record':
        path = roots.record_csv
        if not os.path.isfile(path):
            raise refusal(f'G-D2: ROUTE_SOURCE screen_record but {path} does not exist (a re-rooted run needs a copy of '
                          f'the production record under --out: {roots.production_record})')
        latest = {}
        for r in read_table(path):
            latest[(r.get('lst'), r.get('scope'))] = r.get('applied')
        return {k for k, v in latest.items() if v == '1'}, path
    raise refusal(f"G-D2: dewarp.ROUTE_SOURCE {c.ROUTE_SOURCE!r} is neither 'accepted_list' nor 'screen_record'")


def routing_row(roots, cell):
    """The screen-record row(s) of a cell at routing time (the evidence of the routing decision, kept in the cell record's
    meta; the shared record file itself is not fingerprinted as an input: the install and this step's record stage rewrite
    it, which would make every cell record stale at once)."""
    lst, scope = cell.split('_', 1)
    try:
        return [{k: r.get(k) for k in ('applied', 'status', 'screen_md5', 'written_utc')}
                for r in read_table(roots.record_csv) if (r.get('lst'), r.get('scope')) == (lst, scope)]
    except OSError:
        return None


def route_list_path():
    return os.path.join(cfg().paths.OPS_ROOT, C().ROUTE_LIST)


def carries_mdwarp(path):
    from exopipe.phase3.core.record import fits_primary_cards
    try:
        return bool(fits_primary_cards(path).get('MDWARP'))
    except OSError:
        return False


def cell_gate(roots, cell, routed):
    """None when a cell may go to the LST dewarp, else the refusal reason (G-D2, G-D7)."""
    lst, scope = cell.split('_', 1)
    if (lst, scope) not in routed:
        return (f'G-D2: {cell} is not routed to the LST dewarp (dewarp.ROUTE_SOURCE {C().ROUTE_SOURCE}: '
                f'not listed)')
    pm = roots.promoted_master(cell)
    if not os.path.isfile(pm):
        return f'G-D2: {cell} has no promoted rebuild ({pm} missing)'
    if not os.path.isfile(roots.rebuild_ok(cell)):
        return f'G-D2: {cell} has no rebuild content-test record {roots.rebuild_ok(cell)} (T1-T8)'
    pbc = os.path.join(os.path.dirname(pm), C().MEASURE_FILES[1].format(scope=scope))
    if carries_mdwarp(pm) or (os.path.isfile(pbc) and carries_mdwarp(pbc)):
        return (f'G-D7: {cell} input master already carries MDWARP - never stack a dewarp '
                f'(R-GREGG-20261009-DEWARP-CASCADE-23HGREEN-3CELLS-FAST item 1)')
    return None


def pending_cells(roots, lst, routed):
    """The routed promoted cells of an LST (what `--lsts L` expands to): routed scopes whose promoted rebuild exists."""
    from exopipe.phase3.core import cells as _cells
    out = []
    for scope in _cells.scopes():
        c = f'{lst}_{scope}'
        if (lst, scope) in routed and os.path.isfile(roots.promoted_master(c)):
            out.append(c)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# window gates
# ---------------------------------------------------------------------------------------------------------------------

def gate_write_roots(roots, stages, staging=None, stamp=False):
    """G-W: no derived write root under paths.PRODUCTION_ROOTS while paths.PRODUCTION_WRITES is False (README rule 10).
    ``stamp``: a not-accepted cell will get its MDWSTAT card, so the promoted rebuild root is a write root too (the run checks
    it when a --measurement shows such a cell; steps_cell.record checks it for every cell it stamps). Returns the list of
    violations (empty = pass)."""
    CFG = cfg()
    if CFG.paths.PRODUCTION_WRITES:
        return []
    items = roots.write_roots(stages, stamp) + ([('staging root', staging)] if staging else [])
    bad = []
    for what, path in items:
        pr = CFG.production_root_of(path)
        if pr is not None:
            bad.append(f'{what} {path} is under the production root {pr}' + (
                ' (--out does not re-root it: give --set dewarp.REBUILD_ROOT=<a copy outside the production roots>)'
                if what == STAMP_ROOT else ''))
    if 'measure' in stages and not C().STAGE_INPUTS:
        for what, path in (('working tree', roots.working), ('rebuild root', roots.rebuild)):
            pr = CFG.production_root_of(path)
            if pr is not None:
                bad.append(f'STAGE_INPUTS False measures {what} {path} in place and PyBDSF writes <file>.pybdsf.log '
                           f'beside each input, under the production root {pr}')
    return bad


def gate_input_roots(roots, stages, measurement=None):
    """G-D1: the input roots are directories on this host, and no root (input or derived write root) is node-local to
    ANOTHER host per the site file NODE_LOCAL_ROOTS (core.env.readable_here: the same path here is a different disk -
    chain_cell.sh:17 / reapply_cubic.sh:20 refused by host name). No host names in code: the site file decides."""
    from exopipe.phase3.core import env
    need = [('dewarp.REBUILD_ROOT', roots.rebuild), ('paths.COADD_SB_ROOT', roots.working)]
    if any(s in stages for s in CELL_STAGES):
        need.append(('dewarp.REBUILD_CHECK_ROOT', roots.check))
    if measurement:
        need.append(('--measurement', measurement))
    bad = []
    for k, p in need + [(w, p) for w, p in roots.write_roots(stages)]:
        if not env.readable_here(p):
            bad.append(f'G-D1: {k} {p} is node-local to {env.node_local_holder(p)}, not this host ({env.host()})')
    bad += [f'G-D1: {k} {p} is not a directory on this host' for k, p in need
            if env.readable_here(p) and not os.path.isdir(p)]
    return bad


def gate_pinned_inputs():
    """G-D3: the pinned VLSSr files carry the sha1 recorded in config (DESIGN 11.6). Returns violations."""
    c = C()
    bad = []
    for key in ('VLSSR_PEAKS', 'VLSSR_CATALOG'):
        p = getattr(c, key)
        if not os.path.isfile(p):
            bad.append(f'G-D3: {key} {p} not found')
            continue
        h = sha1(p)
        if h != getattr(c, key + '_SHA1'):
            bad.append(f'G-D3: {key} {p} sha1 {h} != pinned {getattr(c, key + "_SHA1")}')
    return bad


def module_literals(path, names):
    """Module-level literal assignments of a source file, read with ast (no import): {name: value} for the names found.
    Tuple targets (`A, B = 1, 2`) are unpacked."""
    tree = ast.parse(open(path).read(), filename=path)
    out = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for t in node.targets:
            if isinstance(t, ast.Name) and t.id in names:
                try:
                    out[t.id] = ast.literal_eval(node.value)
                except ValueError:
                    pass
            elif isinstance(t, ast.Tuple) and isinstance(node.value, ast.Tuple) and len(t.elts) == len(node.value.elts):
                for e, v in zip(t.elts, node.value.elts):
                    if isinstance(e, ast.Name) and e.id in names:
                        try:
                            out[e.id] = ast.literal_eval(v)
                        except ValueError:
                            pass
    return out


def content_check_script():
    """check_mdewarp_gen.py (CMG) under core.env.legacy_root('exopipe_ops') (called in place, DESIGN 11.1)."""
    from exopipe.phase3.core import env
    rel = C().CONTENT_CHECK_SCRIPT
    try:
        root = env.legacy_root('exopipe_ops')
    except KeyError as e:
        raise refusal(f'dewarp.CONTENT_CHECK_SCRIPT: {e} (EXOPIPE3_SITE unset?)')
    p = os.path.join(root, rel)
    if not os.path.isfile(p):
        raise refusal(f'dewarp.CONTENT_CHECK_SCRIPT {p} not found')
    return p


def child_repo(script=None):
    """The repository check_mdewarp_gen.py puts first on sys.path (CMG:31 `sys.path.insert(0, '/lustre/gh/main/exopipe')`):
    its child imports phase3_master_dewarp, pb_apply and cascade_dewarp from there."""
    script = script or content_check_script()
    m = re.search(r"sys\.path\.insert\(\s*0\s*,\s*['\"]([^'\"]+)['\"]\s*\)", open(script).read())
    return m.group(1) if m else None


def child_production_text(br_rel, text):
    """The production-equivalent text of the branch module ``br_rel`` (a CHILD_MODULES branch path) whose text is ``text``:
    its CHILD_PERMITTED_LINE_DIFFS lines rewritten to production's, then its B-30 site lines removed
    (core.fallback.strip_site_lines). Gate G-D0b requires production's module to be exactly this text; the CI pin
    (CHILD_PINS) is its sha256 (child_text_sha256)."""
    for have, want in CHILD_PERMITTED_LINE_DIFFS.get(br_rel, ()):
        text = text.replace(have + '\n', want + '\n', 1)
    from exopipe.phase3.core import fallback
    return fallback.strip_site_lines(text, pure_calls=CHILD_PURE_CALLS)


def child_text_sha256(text):
    """The sha256 (hex) of a module text as G-D0b reads it (text mode), UTF-8 encoded: the CHILD_PINS value."""
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def gate_child_modules(script=None):
    """G-D0b: the production modules the content-test child imports are the code the step measures and applies with in
    process: each production module's text equals child_production_text of its branch module (byte-equal once the
    CHILD_PERMITTED_LINE_DIFFS lines are rewritten and the B-30 fallback-site statements removed; a comment-only edit
    still differs). Returns (violations, {production path: sha1[:12]}) - the sha1s are compared with the child's own
    fingerprint after it ran."""
    repo = child_repo(script)
    if not repo:
        return ['G-D0b: check_mdewarp_gen.py inserts no repository at sys.path[0] - cannot tell which code its child runs'], {}
    br = branch_root()
    bad, sums = [], {}
    for prod_rel, br_rel in CHILD_MODULES:
        pp, bp = os.path.join(repo, prod_rel), os.path.join(br, br_rel)
        if not (os.path.isfile(pp) and os.path.isfile(bp)):
            bad.append(f'G-D0b: {pp if not os.path.isfile(pp) else bp} missing')
            continue
        pt, bt = open(pp).read(), child_production_text(br_rel, open(bp).read())
        if pt != bt:   # B-30 sites are pure insertions (no-op under 'fallback'; under 'refuse' the step refuses)
            pl, bl = pt.splitlines(), bt.splitlines()
            first = next((i for i, (a, b) in enumerate(zip(pl, bl)) if a != b), min(len(pl), len(bl)))
            bad.append(f'G-D0b: the content-test child would run {pp}, which differs from the branch {bp} at line '
                       f'{first + 1} of the production text - the step applies with one and D3 re-samples with the other')
        sums[os.path.abspath(pp)] = hashlib.sha1(open(pp, 'rb').read()).hexdigest()[:12]
    return bad, sums


def _p2_expected(p2):
    """Section keys taken from phase2_config, as the in-place code reads them."""
    return {'ANCHOR_SUBBAND': p2.ANCHOR_SUBBAND, 'ANCHOR_FREQ_MHZ': p2.ANCHOR_FREQ_MHZ,
            'ANCHOR_MATCH_RADIUS_ARCMIN': float(p2.ANCHOR_MATCH_RADIUS.to_value('arcmin')),
            'ANCHOR_FLUX_RATIO': (p2.ANCHOR_FLUX_RATIO_MIN, p2.ANCHOR_FLUX_RATIO_MAX),
            'CASCADE_MATCH_RADIUS_BASE_ARCMIN': p2.CASCADE_MATCH_RADIUS_BASE,
            'CASCADE_MATCH_RADIUS_EXPONENT': p2.CASCADE_MATCH_RADIUS_EXPONENT,
            'CASCADE_FLUX_RATIO': (p2.CASCADE_FLUX_RATIO_MIN, p2.CASCADE_FLUX_RATIO_MAX),
            'CASCADE_FLUX_CENTER': p2.CASCADE_FLUX_CENTER, 'MAX_CONSECUTIVE_FAILURES': p2.MAX_CONSECUTIVE_FAILURES,
            'MIN_WARP_ANCHORS': p2.MIN_WARP_ANCHORS, 'OUTLIER_CLIP_SIGMA': p2.OUTLIER_CLIP_SIGMA,
            'OUTLIER_CLIP_ITERS': p2.OUTLIER_CLIP_ITERS, 'WARP_RBF_KERNEL': p2.WARP_RBF_KERNEL,
            'WARP_RBF_SMOOTHING': p2.WARP_RBF_SMOOTHING, 'WARP_RBF_EPSILON': p2.WARP_RBF_EPSILON,
            'WARP_RBF_SNR_WEIGHTING': p2.WARP_RBF_SNR_WEIGHTING,
            'ANCHOR_MIN_ELEVATION_DEG': dict(getattr(p2, 'ANCHOR_MIN_ELEVATION_DEG', {})),
            'ANCHOR_EAST_MIN_ELEVATION_DEG': dict(getattr(p2, 'ANCHOR_EAST_MIN_ELEVATION_DEG', {})),
            'ANCHOR_MAX_ISLAND_BEAM_AREAS': dict(getattr(p2, 'ANCHOR_MAX_ISLAND_BEAM_AREAS', {})),
            'VLSSR_CATALOG': p2.VLSSR_CATALOG}


def _same(a, b):
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        try:
            return float(a) == float(b)
        except (TypeError, ValueError):
            return False
    return a == b


def gate_in_place(import_heavy=True):
    """G-D0 (DESIGN 11.1/11.4): (1) no override of a protected or in-place dewarp key; (2) every section value that the
    in-place code reads from its own constants equals that constant (MD module literals and CMG's line-52 literals by ast,
    phase2_config attributes, and - with import_heavy - cascade_dewarp.ANCHOR_FALLBACK, pb_apply.PB_FLOOR,
    membership.DEWARP_INTERP / DEWARP_ACCEPTED); (3) every loaded exopipe module comes from this branch.
    Returns (violations, checked) - checked = number of values compared."""
    import sys
    CFG, c = cfg(), C()
    bad, n = [], 0
    prot = set(getattr(c, 'PROTECTED_KEYS', ()) or ())
    for k in IN_PLACE:                  # config.py refuses overrides of PROTECTED_KEYS; every in-place key must be one
        if k not in prot:
            bad.append(f'G-D0: dewarp.{k} is read IN PLACE during the window but is not in dewarp.PROTECTED_KEYS')
    for o in CFG.overrides:             # defensive: an override that reached an in-place or protected key anyway
        sec, _, rest = str(o[0]).partition('.')
        if sec == 'dewarp' and re.split(r'\[', rest, 1)[0] in prot:
            bad.append(f'G-D0: dewarp.{rest} is protected / read in place and was overridden')
    # MD module literals (ast: no PyBDSF import)
    from exopipe.phase3.core import cells as _cells
    md = module_literals(md_path(), ('MIN_ANCHORS', 'HELDOUT_MIN_GAIN_AS', 'RESAMPLE_METHOD', 'OUT_GEN', 'WIDEBANDS',
                                     'VLSSR_PEAKS'))
    for mk, ck, want in (('MIN_ANCHORS', 'MIN_ANCHORS', c.MIN_ANCHORS),
                         ('HELDOUT_MIN_GAIN_AS', 'HELDOUT_MIN_GAIN_AS', c.HELDOUT_MIN_GAIN_AS),
                         ('RESAMPLE_METHOD', 'RESAMPLE_METHOD', c.RESAMPLE_METHOD), ('OUT_GEN', 'GEN_DIR', c.GEN_DIR),
                         ('WIDEBANDS', '(core/cells.BANDS)', _cells.BANDS), ('VLSSR_PEAKS', 'VLSSR_PEAKS', c.VLSSR_PEAKS)):
        n += 1
        if mk not in md:
            bad.append(f'G-D0: master_dewarp.{mk} not found as a module-level literal in {md_path()}')
        elif not _same(md[mk], want):
            bad.append(f'G-D0: master_dewarp.{mk} = {md[mk]!r} but the section says {ck} = {want!r}')
    # CMG line-52 literals
    try:
        cmg = content_check_script()
        lit = module_literals(cmg, ('D5_SRC_TOL_ARCMIN', 'D6_POOL_LO', 'D6_POOL_HI', 'D6_PROD_TOL', 'D6_MIN_SOURCES'))
        for mk, want in (('D5_SRC_TOL_ARCMIN', c.D5_SRC_TOL_ARCMIN), ('D6_POOL_LO', c.D6_POOL_RANGE[0]),
                         ('D6_POOL_HI', c.D6_POOL_RANGE[1]), ('D6_PROD_TOL', c.D6_PROD_TOL),
                         ('D6_MIN_SOURCES', c.D6_MIN_SOURCES)):
            n += 1
            if mk not in lit:
                bad.append(f'G-D0: check_mdewarp_gen.{mk} not found as a module-level literal in {cmg}')
            elif not _same(lit[mk], want):
                bad.append(f'G-D0: check_mdewarp_gen.{mk} = {lit[mk]!r} but the section says {want!r}')
    except Exception as e:          # an unresolvable CMG is itself a G-D0 failure
        bad.append(f'G-D0: {e}')
    # phase2_config attributes
    from exopipe.common import phase2_config as p2
    for k, want in _p2_expected(p2).items():
        n += 1
        if not _same(getattr(c, k), want):
            bad.append(f'G-D0: dewarp.{k} = {getattr(c, k)!r} but phase2_config gives {want!r}')
    if import_heavy:
        from exopipe.phase2 import cascade_dewarp as CD
        from exopipe.phase3.lib.masters import pb_apply as PB, membership as MB
        for what, have, want in (('cascade_dewarp.ANCHOR_FALLBACK', tuple(CD.ANCHOR_FALLBACK), c.ANCHOR_FALLBACK),
                                 ('pb_apply.PB_FLOOR', PB.PB_FLOOR, c.PB_FLOOR),
                                 ('membership.DEWARP_INTERP', MB.DEWARP_INTERP, c.RESAMPLE_METHOD)):
            n += 1
            if not _same(have, want):
                bad.append(f'G-D0: {what} = {have!r} but the section says {want!r}')
        n += 1
        prod = os.path.join(CFG.paths.PHASE3_ARCHIVE_ROOT, c.SCREEN_RECORD_DIR, CFG.paths.ARCHIVE_RUN, c.SCREEN_RECORD_FILE)
        if MB.DEWARP_ACCEPTED != prod:
            bad.append(f'G-D0: membership.DEWARP_ACCEPTED = {MB.DEWARP_ACCEPTED} (read by verify_products) but the section '
                       f'names the screen record {prod}')
    root = branch_root().rstrip('/') + '/'
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, '__file__', None)
        if name.startswith('exopipe') and f and not os.path.abspath(f).startswith(root):
            bad.append(f'G-D0: module {name} is loaded from {f}, outside this branch ({root}) - the in-place '
                       f'sys.path.insert of /lustre/gh/main/exopipe won (spec B5)')
    return bad, n


def gate_threads():
    """G-D8 (measure_on_09.sh:13): the measurement runs with single-thread BLAS. The thread variables must equal
    MEASURE_THREADS (cli --threads N); threadpoolctl must be importable to cap the pools numpy already loaded (config import
    loads numpy before cli applies --threads: spec blocker B3). Returns violations."""
    want = str(C().MEASURE_THREADS)
    bad = [f'G-D8: {v}={os.environ.get(v)!r}, the measurement needs {want} (launch with --threads {want})'
           for v in THREAD_VARS if os.environ.get(v) != want]
    try:
        import threadpoolctl  # noqa: F401
    except ImportError:
        bad.append('G-D8: threadpoolctl is not importable - the BLAS pools numpy loaded before --threads applied cannot be '
                   'capped')
    return bad


def measurement_currency(roots, cell, row):
    """G-A11 (the step's own gate; only with --measurement): None when the measurement can be of the routed cell's current
    input, else the reason. Refuses a final row measured BEFORE the cell's rebuild passed T1-T8 (the UTC stamp on line 2 of
    <REBUILD_CHECK_ROOT>/<cell>/REBUILD_CONTENT_OK), and an ALREADY DEWARPED row while the rebuilt input carries no MDWARP
    (the measurement saw the installed master, not the rebuild). dewarp_lst.sh always measures fresh, so production never
    meets either case; a missing row is left to the acceptance rule (not accepted, 'not measured')."""
    if not row:
        return None
    try:
        lines = open(roots.rebuild_ok(cell)).read().splitlines()
    except OSError:
        lines = []
    m = re.search(r'(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)', lines[1] if len(lines) > 1 else '')
    meas_at = (row.get('measured_at') or '').strip()
    if m and meas_at and meas_at < m.group(1):
        return (f"G-A11: the final row of {cell} was measured {meas_at}, before its rebuild passed T1-T8 ({m.group(1)}): "
                f"the measurement is not of this input - re-measure (drop --measurement)")
    if str(row.get('status', '')).startswith('ALREADY DEWARPED') and not carries_mdwarp(roots.promoted_master(cell)):
        return (f'G-A11: the final row of {cell} says ALREADY DEWARPED but its rebuilt input carries no MDWARP: the '
                f'measurement saw the installed master, not the rebuild - re-measure (drop --measurement)')
    return None


def install_meta_rebuild(roots, cell):
    return {'kind': 'rebuild', 'gen': os.path.join(roots.rebuild, cell)}


def render_not_accepted(row):
    """The applied=0 status text (dewarp_lst.sh:82-83): r.get(key, default) on the final row (an empty dict when the cell has
    no row), cut to SCREEN_STATUS_MAX_CHARS."""
    c = C()
    r = row or {}
    st = c.SCREEN_NOT_ACCEPTED_STATUS.format(status=r.get('status', 'not measured'),
                                             anchor_off_med_as=r.get('anchor_off_med_as', '?'),
                                             cv_resid_med_as=r.get('cv_resid_med_as', '?'))
    return st[:c.SCREEN_STATUS_MAX_CHARS]


def not_accepted_row(lst, scope, row, written_utc):
    """The applied=0 row of mdewarp_screens.csv (dewarp_lst.sh:84-88; columns phase3_install.SCREEN_COLS)."""
    r = row or {}
    return dict(lst=lst, scope=scope, applied=0, status=render_not_accepted(row), n_anchors=r.get('n_anchors', ''),
                vlssr_med_before_arcmin=r.get('med_before', ''), vlssr_med_after_arcmin=r.get('med_after', ''),
                heldout_resid_med_arcsec=r.get('cv_resid_med_as', ''), anchor_off_med_arcsec=r.get('anchor_off_med_as', ''),
                screen_p50_arcsec='', screen_p95_arcsec='', screen_file='', screen_md5='',
                measured_at=r.get('measured_at', ''), written_utc=written_utc)


STAMP_ROOT = 'promoted rebuild root (MDWSTAT card of a not-accepted cell)'      # G-W's name of that write root


def master_files(d):
    """The masters of a coadd_final directory ``d``, sorted: its top-level files whose names match
    lib/masters/coadd._MASTER_RE - the set release1_cards.CellCards.masters gives MDWSTAT and the install's sibling card gate
    compares. Never the PB maps (PB_deep_<s>, PB_deep_R075_<s>: release1_cards writes MDWSTAT on masters only), loo/ or
    subtracted/."""
    from exopipe.phase3.lib.masters.coadd import _MASTER_RE
    try:
        names = os.listdir(d)
    except (FileNotFoundError, NotADirectoryError):
        return []
    return sorted(os.path.join(d, f) for f in names if f.endswith('.fits') and _MASTER_RE.match(f)
                  and os.path.isfile(os.path.join(d, f)))


def mdwstat_files(roots, cell):
    """The masters the record stage writes MDWSTAT on: master_files of <REBUILD_ROOT>/<cell>/coadd_final (its leave-one-out
    masters, loo_files, take the same value: loo_problems)."""
    return master_files(os.path.join(roots.rebuild, cell, 'coadd_final'))


def loo_files(d):
    """The leave-one-out (LOO) masters of a coadd_final directory ``d``, sorted: the files of <d>/loo whose names match
    lib/masters/coadd._LOO_RE - the set the archive publish copies to <LST>/<date>/<run>/<band>/<I|V>/deep/
    (coadd._archive_publish_cell)."""
    from exopipe.phase3.lib.masters.coadd import _LOO_RE
    ld = os.path.join(d, 'loo')
    try:
        names = os.listdir(ld)
    except (FileNotFoundError, NotADirectoryError):
        return []
    return sorted(os.path.join(ld, f) for f in names if _LOO_RE.match(f) and os.path.isfile(os.path.join(ld, f)))


LOO_GATE = 'G-R5'


def loo_problems(d, value=None, files=None):
    """Gate G-R5 on the coadd_final directory ``d`` and its leave-one-out masters ``files`` (default loo_files(d)): whether
    each takes ``value``, the MDWSTAT of the cell's masters, as production's Release 1 header repair gave every archived
    LOO master its cell's value (exopipe_ops/header_repair_release1.py:1077-1090, mdw_cards :830-863; apply d of 2026-11-14,
    DONE-20261114-HEADER-REPAIR-LATE-DEEP-CLASSES-449-CELLS) - when it is its parent's. ``value`` None: the source of an
    apply (no card yet). Header reads only (core.record.fits_primary_cards). The checks:
      link    the parent master (lib/masters/loo_link.parent_name) is in ``d`` and loo_link.link_problems is empty - the
              one LOO-to-parent rule of the masters' T3 and the search's D-G16: the parent digest by the search's rule
              (PARENTDG = the parent's CONSTDIG; without PARENTDG, COADDOP = the parent's), NCOADD = the parent's - 1 (T3),
              LOOEXCL = the night the name leaves out;
      MDWARP  with ``value``: 'applied' <=> MDWARP T, and a combination of subband products (LSWBSB without MDWARP) takes
              no master's value (mdw_cards :857-861); without (an apply's source): MDWARP is the parent's;
      count   each parent the masters build writes LOO masters of (loo_link.PARENTS) has exactly the number of LOO masters
              in <d>/loo the masters' own count test wants (loo_link.expected, as lib/masters/tests.py
              loo_master.count_per_stokes): its NCOADD when NCOADD is in masters_build.LOO_N_RANGE, else none - one too
              few, one too many, a missing or empty loo/ all refuse; a parent without an integer NCOADD refuses (the
              rule cannot be decided).
    Returns (problems, checked): one line per problem (the stage refuses before any write: a LOO master is never stamped
    with a guessed value and never skipped), and what was checked, in words."""
    from exopipe.phase3.core.record import fits_primary_cards
    from exopipe.phase3.lib.masters import loo_link as LL
    from exopipe.phase3.lib.masters.coadd import _MASTER_RE
    files = loo_files(d) if files is None else list(files)
    out, hdrs, kids, nst = [], {}, {}, {}

    def parent(pn):
        if pn not in hdrs:
            pp = os.path.join(d, pn)
            hdrs[pn] = fits_primary_cards(pp) if os.path.isfile(pp) else None
        return hdrs[pn]
    for p in files:
        n = os.path.basename(p)
        g = LL.parse(n)
        if g is None:
            out.append(f'{n}: not a leave-one-out master name (coadd._LOO_RE)')
            continue
        nst[g['st']] = nst.get(g['st'], 0) + 1
        pn = LL.parent_name(n)
        kids.setdefault(pn, []).append(n)
        ph = parent(pn)
        if ph is None:
            out.append(f'{n}: its parent master {pn} is not in {d}')
            continue
        h = fits_primary_cards(p)
        out += [f'{n}: {x} ({pn})' for x in LL.link_problems(h, ph, g['date'])]
        mdwarp = h.get('MDWARP')
        if value is None:
            if (mdwarp is True) != (ph.get('MDWARP') is True):
                out.append(f'{n}: MDWARP {mdwarp!r} is not its parent\'s {ph.get("MDWARP")!r} ({pn})')
        elif 'LSWBSB' in h and 'MDWARP' not in h:
            out.append(f'{n}: a combination of subband products (LSWBSB, no MDWARP): never master-dewarped itself, it takes '
                       f'no master\'s MDWSTAT')
        elif value.startswith('applied') != (mdwarp is True):
            out.append(f'{n}: MDWSTAT {value!r} disagrees with the file\'s MDWARP {mdwarp!r}')
    lo, hi = LL.n_range()
    need = []
    for m in master_files(d):
        pn = os.path.basename(m)
        g = _MASTER_RE.match(pn).groupdict()
        if g['clean'] or g['pb'] or f"{g['st']}_deep_{g['taper']}_{g['rob']}" != LL.PARENTS.get(g['st']):
            continue
        nco = (parent(pn) or {}).get('NCOADD')
        k = len(kids.get(pn, []))
        if not isinstance(nco, int) or isinstance(nco, bool):
            out.append(f'{pn}: no integer NCOADD ({nco!r}), so whether the masters build writes its leave-one-out masters '
                       f'(masters_build.LOO_N_RANGE [{lo}, {hi}]) cannot be decided')
        else:
            want = LL.expected(nco)
            need.append(f'{pn} NCOADD {nco}: {k} of {want} present')
            if k != want:
                out.append(f'{pn}: NCOADD {nco} ' + (f'is in masters_build.LOO_N_RANGE [{lo}, {hi}]' if LL.needed(nco) else
                                                     f'is outside masters_build.LOO_N_RANGE [{lo}, {hi}]')
                           + f', so the masters\' count rule (loo_master.count_per_stokes) wants {want} leave-one-out '
                           f'master(s) of it, and {d}/loo holds {k}' + (' (none)' if not k else ''))
    checked = (f'{len(files)} leave-one-out master(s) checked (' + (', '.join(f'{v} {k}' for k, v in sorted(nst.items()))
                                                                     or 'none') + ')'
               + (f' against {len(kids)} parent(s): parent digest (the search\'s rule), NCOADD, LOOEXCL, MDWARP' if files
                  else '')
               + f'; the masters\' count rule (NCOADD in LOO_N_RANGE [{lo}, {hi}], else none): '
               + ('; '.join(need) or 'no parent master in the directory'))
    return out, checked


def _gain_text(g, threshold, most=3):
    """g with as many decimals as it needs, from one up to ``most``, to print a number below ``threshold`` (the table's one
    decimal where that suffices; 4.96 prints '4.96', never '5.0 ... < 5'); None when no such number exists (a written gain
    of exactly 5.0 that the measurement found below 5 unrounded, or 8.2 - 3.2 = 4.999999999999999): the value then states
    the comparison without a number, never a rounded number that contradicts it."""
    for d in range(1, most + 1):
        t = f'{g:.{d}f}'
        if float(t) < threshold:
            return t
    return None


def card_cut(v, n):
    """The longest prefix of ``v`` that a one-card FITS string value of ``n`` characters holds (a quote is written twice)."""
    out, k = [], 0
    for ch in v:
        k += 2 if ch == "'" else 1
        if k > n:
            break
        out.append(ch)
    return ''.join(out)


def mdwstat_not_accepted(row):
    """The MDWSTAT card value of a routed cell that is NOT accepted, from its final table row (R-GREGG-20261111-MDWSTAT-CARD:
    "MDWSTAT = 'applied' | 'refused: <reason>' (e.g. gain 3.6 arcsec < 5, median would worsen) | 'not attempted'"). The
    forms are those of install.MDWSTAT_TABLE (the deep chat's mdwstat_for_header_repair.csv), which the header repair wrote
    on every archived master and the install's sibling card gate compares (release1_cards.value_problems); the coordinator's
    decisions of 2026-11-25 on PR 173 (the table's form over dewarp_lst.sh:121-127's status text; no rounded number that
    contradicts its comparison). The numbers are the row's WRITTEN values:
      status OK (a written gain below the threshold, else the row is accepted) or REFERENCE ONLY (the held-out test (b')
          failed), with g = anchor_off_med_as - cv_resid_med_as parsable  ->  'refused: held-out gain <g> arcsec < <thr>',
          g as _gain_text prints it (one decimal, or up to three where one would not print a number below the threshold);
          when no such number exists  ->  'refused: held-out gain < <thr> arcsec';
      status REFUSED regression with a written med_after above med_before (the VLSSr test (a) failed: the median would
          worsen)  ->  'refused: VLSSr median would worsen (<med_before> -> <med_after> arcmin)', the values as written;
      status NOT ATTEMPTED: <why>  ->  'not attempted: <why>'; no row  ->  'not attempted: not measured';
      any other status, or values that do not parse or do not show the increase  ->  'refused: ' + the status cut to 58
          characters (dewarp_lst.sh:127).
    Then cut to what one card holds (card_cut to dewarp.MDWSTAT_MAX_CHARS, a quote counting twice: no CONTINUE card) and
    trailing blanks removed (FITS ignores them, so the card reads back as written). Raises ValueError for an accepted row,
    an empty value, or a value that is not printable ASCII."""
    c = C()
    thr = c.HELDOUT_MIN_GAIN_AS
    if accepted(row, thr):
        raise ValueError('the final row is accepted: its products carry MDWSTAT applied (master_dewarp._apply)')
    r = row or {}
    st = str(r.get('status') or '').strip()

    def num(k):
        try:
            return float(r.get(k))
        except (TypeError, ValueError):
            return None
    a, cv, m0, m1 = num('anchor_off_med_as'), num('cv_resid_med_as'), num('med_before'), num('med_after')
    if not row:
        v = 'not attempted: not measured'
    elif st.startswith('NOT ATTEMPTED'):
        why = st[len('NOT ATTEMPTED'):].lstrip(' :')
        v = 'not attempted' + (f': {why}' if why else '')
    elif (st == 'OK' or st.startswith('REFERENCE ONLY')) and a is not None and cv is not None:
        g = _gain_text(a - cv, thr)
        v = (f'refused: held-out gain {g} arcsec < {thr:g}' if g is not None
             else f'refused: held-out gain < {thr:g} arcsec')
    elif st.startswith('REFUSED regression') and m0 is not None and m1 is not None and m1 > m0:
        v = f"refused: VLSSr median would worsen ({str(r['med_before']).strip()} -> {str(r['med_after']).strip()} arcmin)"
    else:
        v = f'refused: {(st or "not measured")[:58]}'
    v = card_cut(v, c.MDWSTAT_MAX_CHARS).rstrip()
    if not v:
        raise ValueError('the MDWSTAT value is empty after the one-card cut')
    if not (v.isascii() and v.isprintable()):
        raise ValueError(f'the MDWSTAT value {v!r} is not printable ASCII (a FITS card cannot hold it)')
    return v


def jsonable(v):
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, dict):
        return {str(k): jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [jsonable(x) for x in v]
    return str(v)
