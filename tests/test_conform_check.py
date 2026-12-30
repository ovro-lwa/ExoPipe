"""B-02 steps 2 and 4: lib/catalog/conform_check.py - the publish conformance as a check, and the pulsar stage - on synthetic
runs (plan/wave2/B02_DESIGN.md "Steps 2 and 4").

A run of one cell (05h 23MHz - a Red band: a 5-degree Jupiter track - six nights): attempts searched under 'once-in-search'
with their rules record, archived search frames (small FITS on a SIN grid about the 05h zenith, each with its own time block
and beam), frame_noise.csv (a TBLNOISE of its own per frame), table_pulsar_decisions.csv, a gate ledger in which every
removal rule of the search acts (finals, 'elevation', 'jupiter-track', 'table', 'row-line' rows, chosen on the grid so that
each rule's own function decides them), and the merged catalog of the finals. The bright-source table and the parents are
synthetic (a table that cuts the (frame, position) pairs the test names - the frame told by its TBLNOISE); the elevation
floor, the Jupiter track, the daytime gate, the noise rules, the row line, the backing - and, in (4), production's pulsar
group rule with the served localization's estimator - are the real functions.
  (1) the clean run passes, and writes production's outputs (as-run = the merge's output, nothing removed), which pass the
      conformant_catalog content test; V and I attempts of the cell together (their refusal files share names) pass;
  (2) each rule faulted in each direction is refused with exactly its finding: a final below the floor / an 'elevation' row
      above it; a final on the track / a 'jupiter-track' row off it; the table cutting a final / not cutting a 'table' row
      (one frame each); a row line among the finals / a 'row-line' row alone; the row line counted before the table (Gregg
      2026-12-18, option (d)): three 'row-line' rows and two table cuts on one row pass (V and I), three finals with two
      cuts are refused (row-line), a final the table cuts on a line keeps the table's finding; the line in production's
      order: 'elevation' and 'jupiter-track' rows counted (passes with 'row-line' rows, refuses finals; V and I), a V one v110
      judged FP not counted ('b' row-line), one without a verdict counted, a 'row-line' row below the floor today still
      counted (the ledger's count); a searched frame in daytime / a daytime
      refusal at night; a searched V frame above the noise rule / a V noise refusal below it; the I noise rule both ways;
      a catalog row without its final / a final without its row; a duplicate; a searched night excluded now / a night
      the search left out as excluded that data_decisions admits now and no search took up since (each attempt's own
      record: V and I); a v110
      marginal removal; an axis ratio above the search's limit; attempts under 'production', at another version (b02-3b
      among them: no record of the nights left out as excluded), without a record refused before any row; and not
      refused: a frame whose source extraction was refused, on a night excluded since; a night left out as excluded and
      excluded still, or searched since by an append; a final whose rounded size sits above the search's size floor
      (the search's own gate is not re-run);
      the size / axis rule at every S/N (R-GREGG-20261022-ALL-APPROVED-SIZE-GATE-READMISSION-SUBAGENTS): the attempts are
      searched under it (their size_rule.json, the ledger's GLED_COLS_SIZE); a final the rule removes by its recorded excess
      is refused (size, axis), a final it never judged too; production's fixed axis check stays for attempts under
      'production' (configured so); a final at 9 sigma with an axis ratio of 2.4 passes the rule - and the conformance's
      fixed axis step (2.0 x beam above 8 sigma) follows catalog_conform.CONFORM_AXIS_UNDER_RULE: 'replace' (ruled,
      R-REFACTOR-20261104-AXIS-RULE-ALONE-FULLBAND-SIZE-OFF-FROM-PULSARS) keeps it flagged, 'second_gate' (production's
      behavior, the parity file) removes its catalog row in production's words (the check passes, the removal recorded, the
      content tests pass); attempts of two rules, of another product, record version or deep Full-band size test, or not of
      the configured rule are refused before any row; the deep Full band (a 05h_Full run) under search_detect.FULL_BAND_SIZE
      'off': a final above its size limit passes (its size excess recorded, not applied), one above its axis limit is refused,
      one judged with the size test (unmarked) is refused; under 'rule' (attempts and configuration) the size test applies;
  (3) restored rows carry an ID in the catalog's shape (field 2 the LST, as downstream parses it);
  (4) the pulsar stage with production's group rule: a group consistent with its pulsar gets its cut detection back, an
      inconsistent one loses its exempted detections; both recorded (members included) and accepted by the check, which
      refuses a restored row the table no longer cuts; a kept decision that joins neither a catalog row nor a 'row-line'
      ledger row is refused; a cut on a row line is not restored (production's line removed it before its table), and the
      check refuses a stage that restored it;
  (5) the chain's merged set (deep_chain._merged_attempts): a stale attempt left out, an unharvested one refused; the
      config overrides a unit holds reach the module child (forward_overrides / apply_forwarded).
  (6) option B (R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED): an archived production attempt with its adoption
      overlay (search_run.ADOPT_ROOT, here under the scratch root) - attempts() names the overlay's run directory and
      the adopted nights of its own Stokes, the records production's search did not write are read there (_rec; the
      attempt's own file first), the check passes it, refuses from the overlay's records a missing frame-noise row and
      a lifted exclusion, and removes (the judge-again) a searched frame on a night excluded since; the pulsar stage
      reads the overlay's table
      decisions; an attempt appended to an adopted one ('adopted' b02-3d, its adoption.json carried) passes; refused
      before any row, with the words why: no overlay (naming the adopt stage), an archived record changed after the
      adoption (read again in the same process), an overlay file changed, an overlay whose record is not 'adopted' at
      the rules version, an archived attempt holding a file at a path an overlay may hold (the review's header-only
      frame_noise.csv; a gate_population.csv its overlay does not hold), an adoption with no night of the attempt's
      Stokes (archived or appended), an 'adopted' attempt without its adoption.json; the B-02 unit inputs
      (deep_chain._b02_inputs) hold the overlay's records.
  (7) a night pass's left-out attempts (option B, OPTB_CATALOG_PLAN 2e; CC.LEFT_OUT_ATTEMPTS): every published attempt
      of the hour is judged, viewed or left out - a left-out attempt's refusal rows of the night (a lifted
      data_decisions exclusion; an I noise refusal today's qa3 values do not make) are refused as a viewed attempt's,
      the same rows kept by today's rules pass, its rows of other nights are not judged, its rules record is; through
      the command line (--left-out=); the file's refusals (unreadable, columns, nights).
  (8) option B's judge-again (OPTB_CATALOG_PLAN 2b, J1): each removal rule's direction-(a) finding (elevation floor,
      Jupiter track, table, row line, daytime, V noise, excluded, duplicate) on an adopted night removes its rows - the
      check passes, production's words for the first rule in production's order (declared templates), each decision in
      conform_judged_again.csv, the conformant_catalog and per-instant tests passing - and on a night appended to an
      adopted attempt refuses; a frame with no row is listed with none; the size rule's (a), an unbacked row and a (b)
      on an adopted night refuse; a refusal removes an earlier pass's report; a restored row on a removed frame goes
      with it and the conformant_catalog test counts it.
  (9) option B's pulsar stage: on an adopted night, a final production's search kept that today's table cuts (its
      decision cut, no 'table' ledger row) joins the groups in place - kept by a consistent group (recorded 'kept',
      no table finding, its words in conform_note), else removed by the judge-again's table; under the once-in-search
      rules or on an appended night it is refused as before.
  (10) the judge-again lines' served state (OPTB_CATALOG_PLAN 2b, item 4 T3): each row's place in the served run
      (catalog / removed with its reasons / both / absent), its selections, its sources and the surviving ones; a
      served run missing a required file refused before any output; the served run named only for the deep run's work
      directory (served_run); the chain's argument and report check.
Run: python tests/test_conform_check.py
"""
import collections
import csv
import json
import os
import shutil
import subprocess
import sys
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
os.environ.setdefault('EXOPIPE3_SITE', '/lustre/gh/main/exopipe_ops/exopipe3_site.py')

import numpy as np                                                  # noqa: E402
from astropy.io import fits                                         # noqa: E402
from astropy.time import Time, TimeDelta                            # noqa: E402
from astropy.wcs import WCS, FITSFixedWarning                       # noqa: E402
import warnings                                                     # noqa: E402
warnings.filterwarnings('ignore', category=FITSFixedWarning)

from exopipe.phase3.core import env as ENV                          # noqa: E402
ENV.legacy()
from exopipe.common import sun_limits as SL                          # noqa: E402
from exopipe.phase3.config import CFG                               # noqa: E402
from exopipe.phase3.lib.catalog import conform_check as CC          # noqa: E402
from exopipe.phase3.lib.search import removal_rules as RR           # noqa: E402
from exopipe.phase3.lib.search import tests as ST                   # noqa: E402
from exopipe.phase3.lib.search import size_rule as SZ               # noqa: E402

T = '/tmp/exopipe3_tests_conform_check'
ADOPT = os.path.join(T, 'adopt')            # search_run.ADOPT_ROOT for this test (main(); never production's)
LST, SC, LABEL, CELL = '05h', '23MHz', 'CHKTEST', '05h_23MHz'
NIGHTS = ['2024-12-18', '2024-12-19', '2024-12-20', '2024-12-21', '2024-12-22', '2024-12-23']
N0 = 64
FAILS, N = [], [0]
QUIET = dict(out=lambda *a, **k: None)


def check(name, ok, detail=''):
    N[0] += 1
    print(('PASS  ' if ok else 'FAIL  ') + name + ('' if ok else f'\n      {str(detail)[:900]}'), flush=True)
    if not ok:
        FAILS.append(name)


# ---------------------------------------------------------------------------------------------------------------------
# the synthetic run
# ---------------------------------------------------------------------------------------------------------------------

def frame_header(night, k, daytime=False):
    h = fits.Header()
    h['NAXIS'] = 2
    h['NAXIS1'] = h['NAXIS2'] = N0
    h['CTYPE1'], h['CTYPE2'] = 'RA---SIN', 'DEC--SIN'
    h['CRVAL1'], h['CRVAL2'] = 75.0, 37.2
    h['CDELT1'], h['CDELT2'] = -2.0, 2.0
    h['CRPIX1'] = h['CRPIX2'] = N0 / 2 + 0.5
    t0 = (Time(f'{night}T20:00:00') if daytime else Time('2024-12-18T07:03:36') + TimeDelta(86400 * k - 236 * k, format='sec'))
    h['DATE-OBS'] = t0.isot
    h['DATE-END'] = (t0 + TimeDelta(3591, format='sec')).isot
    h['BMAJ'], h['BMIN'], h['BPA'] = 0.2, 0.18, 0.0
    return h


def tblnoise(k):
    """Each frame's own TBLNOISE (the synthetic table tells the frame by it)."""
    return 0.0105 + 0.0001 * k


class Attempt:
    """One synthetic once-in-search attempt (one Stokes of the cell) - see the module docstring."""

    def __init__(self, run, stokes):
        self.run, self.st = run, stokes
        self.A = os.path.join(run.root, 'attempts', f'{CELL}_{stokes}_20261016T000000')
        self.rd = os.path.join(self.A, 'transients', f'Run_{LABEL}')
        os.makedirs(os.path.join(self.rd, 'refusals'), exist_ok=True)
        self.headers = {d: frame_header(d, k) for k, d in enumerate(NIGHTS)}
        self.ledger, self.fnoise, self.tpd = [], [], []
        self.day_ref, self.sanity_v, self.sanity_i, self.xref, self.ddrop = [], [], [], [], []
        self.rules = RR.rules_record('once-in-search')
        self.size = SZ.configured_record('deep', stokes=stokes)   # the size / axis rule the attempt was searched under (the config's)

    def led(self, night, x, y, veto='', final=0, **kw):
        r = dict.fromkeys(ST.GLED_COLS + ST.GLED_COLS_SIZE, '')
        ra, dec = self.run.sky(x, y)
        r.update(lst=LST, scope=SC, stokes=self.st, date=night, ra=ra + 0.001, dec=dec - 0.001, pix_x=x, pix_y=y, snr=7.5,
                 peak_jy=0.5, morph_pass=1, veto_reason=veto, final=final, pass_mstruct=1,
                 fp_prediction='inconclusive' if self.st == 'V' else '')
        if self.size['rule'] == 'envelope':         # judged point-like by the rule at its S/N (the role marked where the deep
            r.update(size_rule=f"envelope:{self.size['envelope']}:{self.size['md5'][:12]}", size_snr=7.5, size_thr=2.99,
                     axis_thr=4.11, size_excess=0.4, axis_excess=0.3, size_verdict='point-like',   # Full band's size test is
                     size_role=SZ.role_of('gate', types.SimpleNamespace(full_band=self.size['full_band_size']), SC))   # off)
        r.update(kw)
        self.ledger.append(r)
        return r

    def build(self):
        """Per night two finals high in the sky, one 'elevation' row low, one 'table' row its frame's table cuts; night 1
        also a 'jupiter-track' row on the track and a row line of five ('row-line')."""
        run = self.run
        for k, d in enumerate(NIGHTS):
            hi = run.pixels(d, 40, 90, 3, avoid=run.used(self))
            for x, y in hi[:2]:
                self.led(d, x, y, final=1)
            x, y = hi[2]
            run.cutset.add((tblnoise(k),) + run.sky(x, y))
            self.led(d, x, y, veto='table')
            x, y = run.pixels(d, 0, 24, 1, avoid=run.used(self))[0]
            self.led(d, x, y, veto='elevation')
            self.fnoise.append(dict(lst=LST, scope=SC, stokes=self.st, date=d, noise_jy=repr(0.010 + 0.0005 * k), admitted=1,
                                    population=1, tblnoise_jy=repr(tblnoise(k)), vsanmed_jy='', vsanity_x='', attempt='A1'))
        pop = sorted(float(r['noise_jy']) for r in self.fnoise)
        if self.st == 'V':                  # the V noise rule's median and factor on V rows only
            for r in self.fnoise:
                r.update(vsanmed_jy=repr(pop[len(pop) // 2]), vsanity_x=repr(3.0))
        jra, jdec, jd = next(p for p in run.track if p[2] == NIGHTS[0])   # a 'jupiter-track' row on night 1's track point
        jx, jy = (int(round(float(v))) for v in run.W.world_to_pixel_values(jra, jdec))
        self.jpix = (jx, jy)
        self.led(NIGHTS[0], jx, jy, veto=f'jupiter-track:{jd}')
        used = run.used(self)
        line = next(L for y in range(20, 44) for L in [[(x, y) for x in range(14, 50, 8)]]
                    if all(run.el(NIGHTS[0], x, y) >= 30 and not ({(x, y), (x, y + 1), (x, y - 1)} & used)
                           and not RR.jupiter_track_hit(*run.sky(x, y), SC, run.track) for x, y in L))
        for x, y in line:                   # five on one pixel row, above the floor, off the track and the other rows
            self.led(NIGHTS[0], x, y, veto='row-line')
        return self

    def write(self):
        run = self.run
        with open(os.path.join(self.A, RR.RULES_RECORD), 'w') as fh:
            json.dump(self.rules, fh)
        sp = os.path.join(self.rd, SZ.RUN_RECORD)
        if self.size['rule'] == 'envelope':
            with open(sp, 'w') as fh:
                json.dump(self.size, fh)
        elif os.path.exists(sp):
            os.remove(sp)
        sub = 'vresid' if self.st == 'V' else 'iresid'
        fdir = os.path.join(self.A, f'Run_{LABEL}', sub, CELL)
        os.makedirs(fdir, exist_ok=True)
        for d, h in self.headers.items():
            fits.PrimaryHDU(np.zeros((N0, N0), np.float32), h).writeto(os.path.join(fdir, f'{d}_{self.st}_redo_resid_{SC}.fits'),
                                                                       overwrite=True)
        wcsv(os.path.join(self.rd, 'v_deep_ledger.csv'),
             ST.GLED_COLS + (ST.GLED_COLS_SIZE if self.size['rule'] == 'envelope' else []), self.ledger)
        wcsv(os.path.join(self.rd, RR.FRAME_NOISE), RR.FRAME_NOISE_COLS, self.fnoise)
        wcsv(os.path.join(self.rd, RR.TABLE_PULSAR), RR.TABLE_PULSAR_COLS, self.tpd)
        ref = os.path.join(self.rd, 'refusals')
        for name, rows in ((f'{LST}_{SC}_daytime_excluded.csv', self.day_ref), (f'{LST}_{SC}_sanity_V_excluded.csv', self.sanity_v),
                           (f'{LST}_{SC}_sanity_I_excluded.csv', self.sanity_i),
                           (f'{LST}_{SC}_extraction_{self.st}_excluded.csv', self.xref),
                           (f'{LST}_{SC}_datadecisions_excluded.csv', self.ddrop)):
            p = os.path.join(ref, name)
            if os.path.exists(p):
                os.remove(p)
            if rows:
                with open(p, 'w', newline='') as fh:
                    csv.writer(fh, lineterminator='\n').writerows(rows)
        os.makedirs(os.path.join(run.U, sub), exist_ok=True)
        link = os.path.join(run.U, sub, CELL)
        if not os.path.islink(link):
            os.symlink(fdir, link)


def wcsv(p, cols, rows):
    with open(p, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


class Run:
    """The cell's coadd root (weights.csv), its attempts and the merged run directory."""

    def __init__(self, root, stokes=('V',)):
        self.root = root
        shutil.rmtree(root, ignore_errors=True)
        self.U = os.path.join(root, 'run')
        self.base = os.path.join(root, 'coadd', CELL)
        for d in (self.U, os.path.join(self.base, 'coadd_final')):
            os.makedirs(d, exist_ok=True)
        self.W = WCS(frame_header(NIGHTS[0], 0)).celestial
        self.cutset, self.notes, self.excluded = set(), {}, set()
        self.multi, self.multi_notes, self.asked = set(), {}, []        # the multiples' tables: their cuts, notes and calls
        self.tables = {f'deep_{S}-multi_{SC}' for S in 'IV'} | {f'deep_V-multi_{SC}_el30-90'}
        self.qa3 = {d: 500 + k for k, d in enumerate(NIGHTS)}
        self.weights()
        self.track = RR.jupiter_track(LST, os.path.join(self.base, 'coadd_final', 'weights.csv'))
        self.att = {}
        for st in stokes:
            self.att[st] = Attempt(self, st).build()

    def weights(self):
        with open(os.path.join(self.base, 'coadd_final', 'weights.csv'), 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['date', 'weight', 'qa3_scale', 'qa3_tilt', 'qa3_nsrc', 'qa3_guard', 'qa3_rms_mjy', 'sci_dir', 'in_master'])
            for d in NIGHTS:
                w.writerow([d, 1.0, 1.0, 0.0, 500, 'pass', self.qa3[d], '', 1])

    def sky(self, x, y):
        s = self.W.pixel_to_world(x, y)
        return round(float(s.ra.deg), 5), round(float(s.dec.deg), 5)

    def el(self, night, x, y):
        return RR.frame_elevation(LST, *self.sky(x, y), frame_header(night, NIGHTS.index(night)), epoch='frame-mid')[0]

    def used(self, a=None):
        return {(int(z['pix_x']), int(z['pix_y'])) for at in self.att.values() for z in at.ledger} | \
               ({(int(z['pix_x']), int(z['pix_y'])) for z in a.ledger} if a else set())

    def pixels(self, night, lo, hi, n, avoid=()):
        """n pixels of the grid whose frame-mid elevation on ``night`` lies in [lo, hi), off the track, apart."""
        out = []
        for y in range(4, N0 - 4, 3):
            for x in range(4, N0 - 4, 3):
                if (x, y) in avoid or any(abs(x - a) < 3 and abs(y - b) < 3 for a, b in out):
                    continue
                if not np.isfinite(self.sky(x, y)[0]):
                    continue
                if lo <= self.el(night, x, y) < hi and not RR.jupiter_track_hit(*self.sky(x, y), SC, self.track):
                    out.append((x, y))
                    if len(out) == n:
                        return out
        raise AssertionError(f'no {n} pixels at {lo}-{hi} deg')

    def write(self):
        self.weights()
        cat = []
        for st, a in self.att.items():
            a.write()
            for j, r in enumerate(x for x in a.ledger if x['final'] in (1, '1')):
                ra, dec = self.sky(int(r['pix_x']), int(r['pix_y']))
                c = dict.fromkeys(ST.CAT_FIELDS, '')
                c.update(cand_id=f'{st}D_{LST}_{r["date"]}_{SC}_{j:04d}', lst=LST, date=r['date'], band=SC, stokes=st,
                         cadence='deep', ra=ra, dec=dec, peak_jy=r['peak_jy'], snr=r['snr'],
                         fp_prediction='inconclusive' if st == 'V' else '', axis_norm=r.get('axis_norm', ''),
                         size_beams=r.get('size_beams', ''))
                cat.append(c)
        self.cat = cat
        wcsv(os.path.join(self.U, 'master_catalog.csv'), ST.CAT_FIELDS, cat)
        self.merged = os.path.join(self.root, 'merged_master_catalog.csv')
        shutil.copy2(os.path.join(self.U, 'master_catalog.csv'), self.merged)
        self.man = os.path.join(self.root, CC.MERGED_ATTEMPTS)
        wcsv(self.man, ['cell', 'stokes', 'node', 'att', 'dir', 'harvested', 'label', 'patched', 'patched_from'],
             [dict(cell=CELL, stokes=st, node='x', att='20261016T000000', dir=a.A, harvested=1, label=LABEL)
              for st, a in self.att.items()])
        for name in (CC.CHECK_REPORT, CC.PULSAR_RECORD, CC.PULSAR_REMOVED, 'frame_times.csv', 'frame_beam_ratio.csv',
                     'frame_beam_bmaj.csv'):
            p = os.path.join(self.U, name)
            if os.path.exists(p):
                os.remove(p)
        return self


class FakeG:
    def __init__(self, beam=0.2):
        self.beam = beam

    def parents(self, l, b):
        return np.zeros((0, 3))

    def phase_centre(self, l, b):
        return (75.0, 37.2)

    def deep_target_beam(self, l, b, d, s):
        return self.beam


def deps(run, beam=0.2, LOC=None):
    class PCT:
        @staticmethod
        def removals(st, b, parents, noise, beam_, ra, dec, elev=None, phase_centre=None, band_elev=None):
            assert band_elev is not None and len(band_elev) == len(ra)
            assert noise is not None and noise > 0 and beam_ == 0.2 and elev is not None and len(elev) == len(ra)
            multi = st.endswith('-multi')       # the tables of sources detected more than once: what they cut, run.multi
            run.asked.append((st, b, len(ra)))
            cuts = {(round(c[0], 9),) + c[1:] for c in (run.multi if multi else run.cutset)}
            keys = [(round(float(noise), 9), round(float(a), 5), round(float(d), 5)) for a, d in zip(ra, dec)]
            cut = np.array([k in cuts for k in keys])
            notes = run.multi_notes if multi else run.notes
            return cut, [notes.get(k[1:], 'table: synthetic cut' if c else '') for k, c in zip(keys, cut)]

        @staticmethod
        def tables():
            return run.tables

        @staticmethod
        def _bands(el, n):
            return ['el30-90' if e >= 30 else 'el0-30' for e in el[:n]]
    return lambda: dict(G=FakeG(beam), LOC=LOC, PCT=PCT, excluded=lambda l, b, d: d in run.excluded)


def stage_record(run):
    """An empty pulsar stage record (the stage judged no group) - the check's precondition."""
    wcsv(os.path.join(run.U, CC.PULSAR_RECORD), CC.PULSAR_RECORD_COLS, [])
    wcsv(os.path.join(run.U, CC.PULSAR_REMOVED), ST.CAT_FIELDS + ['removal_reason'], [])


def run_check(run, stage=True):
    """(passed, the findings {(direction, rule)}, the result) of conform_check.check on ``run``."""
    CC._deps = deps(run)
    CC.cell_base = lambda cell, roots_csv=None: run.base
    if stage:
        stage_record(run)
    return _check(run)


def _check(run):
    try:
        res = CC.check(run.U, run.man, LABEL, merged=run.merged, **QUIET)
        return True, set(), res
    except SystemExit as e:
        rep = os.path.join(run.U, CC.CHECK_REPORT)
        f = {(r['direction'], r['rule']) for r in CC._rows(rep)} if os.path.exists(rep) else set()
        return False, f, f'exit {e.code}'


def fresh(name, stokes=('V',)):
    return Run(os.path.join(T, name), stokes)


def first(a, pred):
    return next(x for x in a.ledger if pred(x))


def line_pixels(r, st, night, want, y=None):
    """Pixels of ``night`` on one pixel row y +/-1 - ``y`` given, or the first row with no other ledger row of the night
    within 3 rows: ``want`` {'low': n below the floor (< 24 deg) off the Jupiter track, 'track': n on the track above the
    floor (>= 30 deg), 'high': n above it off the track} -> {kind: [(x, y)]}, the pixels apart and unused."""
    a, used = r.att[st], r.used()
    for y0 in ([y] if y is not None else range(6, N0 - 6)):
        near = [z for z in a.ledger if z['date'] == night and abs(y0 - int(z['pix_y'])) <= 3]
        if y is None and near:
            continue
        got = {k: [] for k in want}
        for yy in (y0, y0 - 1, y0 + 1):
            for x in range(4, N0 - 4):
                if (x, yy) in used or any(abs(x - p[0]) < 2 and abs(yy - p[1]) < 2 for v in got.values() for p in v):
                    continue
                sk = r.sky(x, yy)
                if not np.isfinite(sk[0]):
                    continue
                e, trk = r.el(night, x, yy), RR.jupiter_track_hit(*sk, SC, r.track)
                k = 'low' if e < 24 and not trk else 'track' if e >= 30 and trk else 'high' if e >= 30 and not trk else ''
                if k in got and len(got[k]) < want[k]:
                    got[k].append((x, yy))
        if all(len(got[k]) == want[k] for k in want):
            return got
    raise AssertionError(f'no pixel row of {night} holds {want}')


# ---------------------------------------------------------------------------------------------------------------------
# (1) the clean run
# ---------------------------------------------------------------------------------------------------------------------

def _header_only(r):
    """Whether the run's JUDGE_AGAIN_REPORT holds its header (JUDGE_AGAIN_COLS) and no row."""
    jp = os.path.join(r.U, CC.JUDGE_AGAIN_REPORT)
    if not os.path.isfile(jp):
        return False
    with open(jp, newline='') as fh:
        rows = list(csv.reader(fh))
    return rows == [CC.JUDGE_AGAIN_COLS]


def test_clean():
    r = fresh('clean').write()
    ok, f, res = run_check(r)
    check('the clean run passes the check (every rule re-made, none missed)', ok, f)
    if ok:
        asrun = os.path.join(r.U, 'master_catalog_asrun.csv')
        rows = CC._rows(os.path.join(r.U, 'master_catalog.csv'))
        rem = CC._rows(os.path.join(r.U, 'master_catalog_removed.csv'))
        check("passed: production's outputs - as-run = the merge's output byte for byte, every row conformant, none removed, the "
              "conform columns added", open(asrun, 'rb').read() == open(r.merged, 'rb').read() and len(rows) == len(r.cat)
              and not rem and 'conform_note' in rows[0] and all(x['fp_prediction'] for x in rows), (len(rows), len(rem)))
        check('passed, no adopted night: conform_judged_again.csv written, its header alone', _header_only(r), r.U)
        from exopipe.phase3.lib.catalog import tests as CT
        cr = CT.conformance_record(os.path.join(r.U, 'master_catalog.csv'), merge_copy=r.merged)
        check("passed: the conformant_catalog content test passes on the check's output (the floor at the frame mid-time from "
              "frame_times.csv)", cr[0], cr)
    r = fresh('clean_iv', stokes=('V', 'I')).write()
    ok, f, res = run_check(r)
    check("V and I attempts of one cell pass together (each attempt's own refusal files - the merge's links would shadow one "
          "Stokes' with the other's)", ok and res['attempts'] == 2, (ok, sorted(f), res))


# ---------------------------------------------------------------------------------------------------------------------
# (2) every rule faulted in each direction
# ---------------------------------------------------------------------------------------------------------------------

def fault(name, edit, want, desc, also=(), stokes=('V',)):
    """A fresh run, ``edit`` applied before it is written; the check must refuse with exactly ``want`` (and ``also``), or,
    with want None, pass."""
    r = fresh(name, stokes)
    edit(r)
    r.write()
    ok, f, res = run_check(r)
    if want:
        check(f'{desc} - refused with {want}' + (f' (and {sorted(also)})' if also else '') + ', nothing else',
              not ok and f == {want, *also}, (ok, sorted(f), res))
    else:
        check(f'{desc} - passes', ok, (ok, sorted(f), res))


def test_faults():
    def final_low(r):
        x, y = r.pixels(NIGHTS[1], 0, 24, 1, avoid=r.used())[0]
        r.att['V'].led(NIGHTS[1], x, y, final=1)
    fault('a_floor', final_low, ('a', 'elevation'), "(a) a final below the elevation floor at its frame's mid-time")

    def elev_high(r):
        x, y = r.pixels(NIGHTS[1], 50, 90, 1, avoid=r.used())[0]
        r.att['V'].led(NIGHTS[1], x, y, veto='elevation')
    fault('b_floor', elev_high, ('b', 'elevation'), "(b) an 'elevation' row that the floor keeps today")

    def final_track(r):
        z = first(r.att['V'], lambda x: x['veto_reason'].startswith('jupiter-track'))
        z['veto_reason'], z['final'] = '', 1
    fault('a_track', final_track, ('a', 'jupiter-track'), '(a) a final on the Jupiter track of a co-added night')

    def track_off(r):
        x, y = r.pixels(NIGHTS[2], 50, 90, 1, avoid=r.used())[0]
        r.att['V'].led(NIGHTS[2], x, y, veto=f'jupiter-track:{NIGHTS[2]}')
    fault('b_track', track_off, ('b', 'jupiter-track'), "(b) a 'jupiter-track' row off every co-added night's track")

    def table_cuts_final(r):
        z = first(r.att['V'], lambda x: x['final'] == 1 and x['date'] == NIGHTS[3])
        r.cutset.add((tblnoise(3),) + r.sky(int(z['pix_x']), int(z['pix_y'])))
    fault('a_table', table_cuts_final, ('a', 'table'), "(a) a final its frame's bright-source table cuts today (tables "
                                                       "re-derived)")

    def table_keeps(r):
        z = first(r.att['V'], lambda x: x['veto_reason'] == 'table' and x['date'] == NIGHTS[2])
        r.cutset.discard((tblnoise(2),) + r.sky(int(z['pix_x']), int(z['pix_y'])))
    fault('b_table', table_keeps, ('b', 'table'), "(b) a 'table' row its frame's table keeps today")

    def finals_line(r):
        for z in [x for x in r.att['V'].ledger if x['veto_reason'] == 'row-line']:
            z['veto_reason'], z['final'] = '', 1
    fault('a_rowline', finals_line, ('a', 'row-line'), '(a) five finals of one epoch on one pixel row +/-1')

    def lone_line(r):
        a = r.att['V']
        for x in [x for x in a.ledger if x['veto_reason'] == 'row-line'][1:]:
            a.ledger.remove(x)
    fault('b_rowline', lone_line, ('b', 'row-line'), "(b) a 'row-line' row alone on its row")

    def line_cuts(st, finals):              # the row line counted BEFORE the table (Gregg 2026-12-18, option (d)): two of the
        def edit(r):                        # line's five are 'table' rows night 1's table cuts today; the other three stay
            a = r.att[st]                   # 'row-line' rows, or are finals (``finals``)
            for k, z in enumerate([x for x in a.ledger if x['veto_reason'] == 'row-line']):
                if k < 2:
                    z['veto_reason'] = 'table'
                    r.cutset.add((tblnoise(0),) + r.sky(int(z['pix_x']), int(z['pix_y'])))
                elif finals:
                    z['veto_reason'], z['final'] = '', 1
        return edit
    for st in ('V', 'I'):
        fault(f'rowline_cuts_{st}', line_cuts(st, False), None, f"{st}: three 'row-line' rows and two 'table' rows the table cuts "
              f"on one pixel row +/-1 (the line counted before the table, its cuts included: Gregg 2026-12-18 (d))", stokes=(st,))
    fault('a_rowline_cuts', line_cuts('V', True), ('a', 'row-line'), '(a) three finals of one epoch on one pixel row +/-1 '
          'with two detections the table cuts (the line counted before the table)')

    def cut_final_on_line(r):               # a final the table cuts today, the fifth of a line: the table's finding, the
        z = [x for x in r.att['V'].ledger if x['veto_reason'] == 'row-line'][0]   # line's four rows still a line
        z['veto_reason'], z['final'] = '', 1
        r.cutset.add((tblnoise(0),) + r.sky(int(z['pix_x']), int(z['pix_y'])))
    fault('a_table_on_line', cut_final_on_line, ('a', 'table'), "(a) a final the table cuts today on a line with four 'row-line' "
          "rows - the table's verdict (the line removes only what the table keeps), the four still a line")

    # the row line in PRODUCTION'S ORDER (Gregg 2026-12-18, option (d): "as production did", one count for every night): the
    # elevation floor's and the Jupiter track's removals are counted too - a V one unless v110 judged it FP (a blank verdict,
    # a search before the verdict was recorded, counted) - and the count is the ledger's, whatever today's rules say
    def b02_line(st, want, kind, fp='inconclusive'):
        def edit(r):                        # on night 2: the ``want`` pixels of one row +/-1; 'low' -> 'elevation' rows,
            a = r.att[st]                   # 'track' -> 'jupiter-track' rows, 'high' -> ``kind`` ('row-line' rows or finals)
            px = line_pixels(r, st, NIGHTS[1], want)
            kw = dict(fp_prediction=fp) if st == 'V' else {}
            for x, y in px.get('low', ()):
                a.led(NIGHTS[1], x, y, veto='elevation', **kw)
            for x, y in px.get('track', ()):
                a.led(NIGHTS[1], x, y, veto=f'jupiter-track:{RR.jupiter_track_hit(*r.sky(x, y), SC, r.track)}', **kw)
            for x, y in px.get('high', ()):
                a.led(NIGHTS[1], x, y, **(dict(final=1) if kind == 'final' else dict(veto=kind)))
        return edit
    for st in ('V', 'I'):
        fault(f'rowline_floor_{st}', b02_line(st, dict(low=2, high=3), 'row-line'), None,
              f"{st}: three 'row-line' rows and two 'elevation' rows on one pixel row +/-1 (the floor's removals counted)",
              stokes=(st,))
    fault('a_rowline_floor_I', b02_line('I', dict(low=2, high=3), 'final'), ('a', 'row-line'), "I: (a) three finals and two "
          "'elevation' rows on one pixel row +/-1", stokes=('I',))
    fault('a_rowline_floor_V', b02_line('V', dict(low=2, high=3), 'final'), ('a', 'row-line'), "V: (a) three finals and two "
          "'elevation' rows v110 keeps on one pixel row +/-1")
    fault('rowline_track_V', b02_line('V', dict(track=1, high=4), 'row-line'), None, "V: four 'row-line' rows and a "
          "'jupiter-track' row on one pixel row +/-1 (the track's removals counted)")
    fault('a_rowline_track_I', b02_line('I', dict(track=1, high=4), 'final'), ('a', 'row-line'), "I: (a) four finals and a "
          "'jupiter-track' row on one pixel row +/-1", stokes=('I',))
    fault('b_rowline_fp', b02_line('V', dict(low=2, high=3), 'row-line', fp='FP'), ('b', 'row-line'), "V: (b) three 'row-line' "
          "rows whose line needs two 'elevation' rows v110 judged FP (production's v110 removed them before its line)")
    fault('a_rowline_blank', b02_line('V', dict(low=2, high=3), 'final', fp=''), ('a', 'row-line'), "V: (a) three finals and "
          "two 'elevation' rows without a v110 verdict (a search before the record: counted, so refused) on one pixel row +/-1")

    def member_low_today(r):                # a line of five 'row-line' rows, one of them below the floor today (an adopted
        a = r.att['V']                      # night: production's floor ran after its line): the count is the ledger's - the
        px = line_pixels(r, 'V', NIGHTS[1], dict(low=1, high=4))   # four stay a line
        for x, y in px['low'] + px['high']:
            a.led(NIGHTS[1], x, y, veto='row-line')
    fault('rowline_member_low_today', member_low_today, None, "five 'row-line' rows on one pixel row +/-1, one of them below "
          "the floor today (the line counted from the ledger, not from today's survivors)")

    def daytime_frame(r):
        r.att['V'].headers[NIGHTS[3]] = frame_header(NIGHTS[3], 3, daytime=True)
    fault('a_daytime', daytime_frame, ('a', 'daytime'), '(a) a searched frame the daytime gate refuses today',
          also={('a', 'elevation')})          # the frame's new times move its finals below the floor too

    def day_at_night(r):
        r.att['V'].day_ref.append([LST, SC, NIGHTS[4], 'V', 'daytime: Sun 1.0 to 6.3 deg over the frame', 'A1'])
    fault('b_daytime', day_at_night, ('b', 'daytime'), '(b) a frame refused as daytime that the daytime gate admits today')

    def v_noisy(r):
        fn = r.att['V'].fnoise[5]
        fn['noise_jy'] = repr(float(fn['vsanmed_jy']) * 3.5)
    fault('a_vnoise', v_noisy, ('a', 'noise'), '(a) a searched V frame whose noise exceeds 3 x the V median it was judged with')

    def v_quiet_refused(r):
        r.att['V'].sanity_v.append([LST, SC, NIGHTS[2], '10.0', '11.0', 'A1'])
    fault('b_vnoise', v_quiet_refused, ('b', 'noise'), '(b) a V noise refusal whose recorded noise and median do not refuse')

    def i_noisy(r):
        r.qa3[NIGHTS[5]] = 2000.0
    fault('a_inoise', i_noisy, ('a', 'noise'), '(a) a searched I frame whose qa3 rms exceeds 3 x its cell median', stokes=('I',))

    def i_quiet_refused(r):
        r.att['I'].sanity_i.append([LST, SC, NIGHTS[2], '502.0', '503.0', 'A1'])
    fault('b_inoise', i_quiet_refused, ('b', 'noise'), "(b) an I noise refusal that today's qa3 values do not make",
          stokes=('I',))

    def marginal(r):
        x, y = r.pixels(NIGHTS[3], 50, 90, 1, avoid=r.used())[0]
        r.att['V'].led(NIGHTS[3], x, y, veto='v110:marginal')
    fault('b_v110', marginal, ('b', 'v110'), '(b) a v110 marginal detection removed (marginal is kept and labelled)')

    def axis_wide(r):
        z = first(r.att['V'], lambda x: x['final'] == 1 and x['date'] == NIGHTS[1])
        z.update(snr=9.0, axis_norm=4.6, axis_excess=1.12)
    fault('a_axis', axis_wide, ('a', 'axis'), "(a) a final whose recorded axis ratio exceeds the size / axis rule's limit at its "
                                              "S/N (axis excess 1.12)")

    def size_wide(r):
        z = first(r.att['V'], lambda x: x['final'] == 1 and x['date'] == NIGHTS[1])
        z.update(snr=6.0, size_beams=3.9, size_excess=1.05)
    fault('a_size', size_wide, ('a', 'size'), "(a) a final whose recorded size exceeds the size / axis rule's limit at its S/N")

    def unjudged(r):
        z = first(r.att['V'], lambda x: x['final'] == 1 and x['date'] == NIGHTS[1])
        z.update(size_verdict='', size_excess='', axis_excess='')
    fault('a_unjudged', unjudged, ('a', 'size'), '(a) a final the size / axis rule never judged (no verdict)')

    def kept_wide(r):                       # 8-12 sigma: the rule keeps axis ratios production's fixed 1.5 / 2.0 would remove
        z = first(r.att['V'], lambda x: x['final'] == 1 and x['date'] == NIGHTS[1])
        z.update(snr=9.0, axis_norm=2.4, axis_excess=0.8)
    fault('kept_wide', kept_wide, None, "a final at 9 sigma with axis ratio 2.4 x beam that the size / axis rule keeps (above "
                                        "production's 1.5 in the search and 2.0 in the conformance; its catalog row the "
                                        "second gate's - test_axis_second_gate)")

    def recorded_final(r):                  # a final whose rule columns say 'record' (measured after an earlier gate): unjudged
        z = first(r.att['V'], lambda x: x['final'] == 1 and x['date'] == NIGHTS[1])
        z.update(size_role='record')
    fault('a_recorded', recorded_final, ('a', 'size'), "(a) a final the size / axis rule only recorded (size_role 'record')")

    def size_rounded(r):                    # Run_P3S5's 04h 69MHz I 2024-12-22 final: 1.6 - 0.099, kept by the search
        z = first(r.att['V'], lambda x: x['final'] == 1 and x['date'] == NIGHTS[1])
        z.update(snr=9.0, size_beams=1.6, size_err_beams=0.099)
    fault('size', size_rounded, None, "a final whose rounded recorded size (1.6 - 0.099) sits above the search's size floor "
                                      "(the search's own gate, not re-run)")

    def xref_excluded(r):                   # a frame whose source extraction was refused, on a night excluded since
        a = r.att['V']
        d = NIGHTS[4]
        a.ledger = [x for x in a.ledger if x['date'] != d]
        a.xref.append([LST, SC, d, 'V', 'source extraction failed: synthetic', 'A1', '2026-10-16T00:00:00Z'])
        r.excluded = {d}
    fault('xref', xref_excluded, None, 'a frame whose source extraction was refused (not searched), on a night excluded since')

    left = '2024-12-24'                     # a night of the cell the search left out as excluded: no frame, no ledger row

    def left_out(r):
        r.att['V'].ddrop.append([LST, SC, left, 'A1'])
        r.excluded = {left}
    fault('dd_kept', left_out, None, 'a night the search left out as excluded by data_decisions, excluded still')

    def appended(r):                        # the reviewer's case: the base left the night out as excluded, an append
        r.att['V'].ddrop.append([LST, SC, NIGHTS[3], 'A0'])   # searched it since (its frame and ledger rows), admitted now
    fault('dd_appended', appended, None, 'a night the base left out as excluded and an append searched since (data_decisions '
                                         'admitting it): the inherited record row is no finding')

    def appended_refused(r):                # ... and an append that built the lifted night's frame, which the V noise rule
        a = r.att['V']                       # then refused (frame_noise admitted 0, its refusal row): still no finding -
        a.ddrop.append([LST, SC, left, 'A0'])   # the attempt took the night up, whatever a per-Stokes gate decided
        fn0 = dict(a.fnoise[0], date=left, admitted=0, population=0)
        fn0['noise_jy'] = repr(float(fn0['vsanmed_jy']) * 4.0)
        a.fnoise.append(fn0)
        a.sanity_v.append([LST, SC, left, fn0['noise_jy'], fn0['vsanmed_jy'], 'A1'])
    fault('dd_appended_refused', appended_refused, None, 'a lifted night an append built the frame of and the V noise rule '
                                                         'refused: the inherited record row is no finding')

    def lifted(r):
        r.att['V'].ddrop.append([LST, SC, left, 'A1'])
    fault('b_excluded', lifted, ('b', 'excluded'), '(b) a night the search left out as excluded by data_decisions that '
                                                   'data_decisions admits now (the exclusion lifted: a night never searched)')

    r = fresh('b_excluded_iv', stokes=('V', 'I'))
    for a in r.att.values():
        a.ddrop.append([LST, SC, left, 'A1'])
    r.write()
    ok, f, res = run_check(r)
    rep = CC._rows(os.path.join(r.U, CC.CHECK_REPORT)) if not ok else []
    check("(b) the lifted exclusion in the V and I attempts of the cell (each attempt's own record) - one finding per attempt, "
          "each naming its Stokes and the night", not ok and f == {('b', 'excluded')}
          and sorted((x['stokes'], x['date']) for x in rep) == [('I', left), ('V', left)],
          (ok, sorted(f), [(x['stokes'], x['date']) for x in rep]))

    r = fresh('wcs_none')                    # a frame whose header reads but holds no sky axes: findings, no crash
    for c_ in ('CTYPE1', 'CTYPE2'):
        del r.att['V'].headers[NIGHTS[2]][c_]
    r.write()
    ok, f, res = run_check(r)
    check("a search frame with no sky axes in its WCS - refused with 'frame' findings, no crash",
          not ok and f and f <= {('a', 'frame'), ('b', 'frame'), ('record', 'frame')}, (ok, sorted(f), res))

    r = fresh('wcs_bad')                     # a frame whose WCS does not parse: one 'frame' finding per row, no crash
    r.att['V'].headers[NIGHTS[2]]['CTYPE1'] = 'RA---XYZ'
    r.write()
    ok, f, res = run_check(r)
    check("a search frame whose WCS does not parse - refused with ('a', 'frame') / ('b', 'frame') findings, no crash, and its "
          "finals still back their catalog rows (no 'unbacked')", not ok and f and f <= {('a', 'frame'), ('b', 'frame'),
                                                                                       ('record', 'frame')}, (ok, sorted(f), res))

    r = fresh('b_unpublished').write()      # (b) a final without its catalog row
    rows = CC._rows(os.path.join(r.U, 'master_catalog.csv'))
    wcsv(os.path.join(r.U, 'master_catalog.csv'), ST.CAT_FIELDS, rows[1:])
    shutil.copy2(os.path.join(r.U, 'master_catalog.csv'), r.merged)
    ok, f, res = run_check(r)
    check("(b) a final detection without its catalog row - refused with ('b', 'unpublished'), nothing else",
          not ok and f == {('b', 'unpublished')}, (ok, sorted(f)))

    r = fresh('a_unbacked').write()         # (a) a catalog row without its final, and a duplicate
    rows = CC._rows(os.path.join(r.U, 'master_catalog.csv'))
    wcsv(os.path.join(r.U, 'master_catalog.csv'), ST.CAT_FIELDS,
         rows + [dict(rows[0], cand_id='VD_X_0001', ra=float(rows[0]['ra']) + 3.0), dict(rows[1], cand_id='VD_DUP_0001')])
    shutil.copy2(os.path.join(r.U, 'master_catalog.csv'), r.merged)
    ok, f, res = run_check(r)
    check("(a) a catalog row without a final detection, and a duplicate row - refused with ('a', 'unbacked') and "
          "('a', 'duplicate'), nothing else", not ok and f == {('a', 'unbacked'), ('a', 'duplicate')}, (ok, sorted(f)))

    r = fresh('a_excluded').write()         # (a) a searched night excluded now
    r.excluded = {NIGHTS[2]}
    ok, f, res = run_check(r)
    check("(a) a searched night excluded since the search - refused with ('a', 'excluded'), nothing else",
          not ok and f == {('a', 'excluded')}, (ok, sorted(f)))

    for name, rules, desc in (('prod', dict(rules='production', version=None), "searched under 'production'"),
                              ('ver', dict(rules='once-in-search', version='b02-3a'), 'searched at another rules version'),
                              ('ver3b', dict(rules='once-in-search', version='b02-3b'),
                               'searched at b02-3b (no record of the nights it left out as excluded)'),
                              ('none', None, 'without a rules record (a production-fleet attempt)')):
        r = fresh(f'rules_{name}').write()
        p = os.path.join(r.att['V'].A, RR.RULES_RECORD)
        if rules is None:
            os.remove(p)
        else:
            json.dump(rules, open(p, 'w'))
        ok, f, res = run_check(r)
        check(f'an attempt {desc} is refused before any row is read (no report)', not ok and not f, (ok, f, res))
    test_size_rule_records()


def test_size_rule_records():
    """The size / axis rule's records: attempts of two rules, of another product, or not of the configured rule are refused
    before any row; production's fixed axis check for attempts under 'production' (configured so)."""
    r = fresh('size_mix', stokes=('V', 'I'))
    r.att['I'].size = SZ.run_record(None)            # the I attempt searched under production, the V attempt under the rule
    r.att['I'].ledger = [dict((k, v) for k, v in x.items() if k not in ST.GLED_COLS_SIZE) for x in r.att['I'].ledger]
    r.write()
    ok, f, res = run_check(r)
    check('attempts of two size rules (V under the rule, I under production) are refused before any row (no report)',
          not ok and not f, (ok, f, res))
    r = fresh('size_other')
    r.att['V'].size = dict(r.att['V'].size, md5='0' * 32)
    r.write()
    ok, f, res = run_check(r)
    check('an attempt searched with another calibration product (md5) than the configured one is refused before any row',
          not ok and not f, (ok, f, res))
    r = fresh('size_v1')
    r.att['V'].size = dict(r.att['V'].size, version='size-rule-1')
    r.write()
    ok, f, res = run_check(r)
    check('an attempt searched by size-rule-1 (8957c42: judged rows only) where the configuration applies size-rule-3 is refused '
          'before any row', not ok and not f, (ok, f, res))
    r = fresh('size_v2')                             # 3aa89e0's record: no full_band_size (read as 'rule'), size-rule-2
    r.att['V'].size = {**{k: v for k, v in r.att['V'].size.items() if k != 'full_band_size'}, 'version': 'size-rule-2'}
    r.write()
    ok, f, res = run_check(r)
    check('an attempt searched by size-rule-2 (3aa89e0: the deep Full band\'s size test on) where the configuration applies '
          'size-rule-3 is refused before any row', not ok and not f, (ok, f, res))
    r = fresh('size_fullband_rule')                  # the deep Full band's size test on in the attempts, off in the configuration
    r.att['V'].size = dict(r.att['V'].size, full_band_size='rule')
    r.write()
    ok, f, res = run_check(r)
    check("an attempt searched with the deep Full band's size test on ('rule') where the configuration has it off is refused "
          "before any row", not ok and not f, (ok, f, res))
    r = fresh('size_prod_cfg')
    r.write()
    keep = CFG.search_detect.SIZE_RULE
    try:
        CFG.search_detect.SIZE_RULE = 'production'
        ok, f, res = run_check(r)
        check('attempts under the rule while the configuration applies production are refused before any row',
              not ok and not f, (ok, f, res))

        def to_production(r_):
            for a in r_.att.values():
                a.size = SZ.run_record(None)
                a.ledger = [dict((k, v) for k, v in x.items() if k not in ST.GLED_COLS_SIZE) for x in a.ledger]

        def prod_axis(r_):
            to_production(r_)
            z = first(r_.att['V'], lambda x: x['final'] == 1 and x['date'] == NIGHTS[1])
            z.update(snr=9.0, axis_norm=1.52)
        fault('a_axis_production', prod_axis, ('a', 'axis'), "(a) production's rule (attempts and configuration): a final above "
                                                              "8 sigma whose axis ratio exceeds the search's 1.5 x beam")
        fault('clean_production', to_production, None, 'attempts and configuration under production: the clean run passes')
    finally:
        CFG.search_detect.SIZE_RULE = keep


def test_axis_second_gate():
    """The conformance's fixed axis step (axis ratio > 2.0 x beam above 8 sigma, R-AXIS-RATIO-REMOVAL-ABOVE-8SIGMA) on the size /
    axis rule's attempts, per catalog_conform.CONFORM_AXIS_UNDER_RULE: under 'replace' (the ruled default, R-REFACTOR-20261104-
    AXIS-RULE-ALONE-FULLBAND-SIZE-OFF-FROM-PULSARS) nothing is removed: the catalog row of a final at 9 sigma with axis 2.4
    (the rule keeps it: limit 3.05 there) kept, flagged as kept by the rule; under 'second_gate' (production's behavior, the
    parity file) the check passes and removes that row in production's words - as the multiples fork's and 10-minute S-G13's
    p3s2_conform.py remove it - recorded in master_catalog_removed.csv and the printed line, the conformant_catalog and
    per-instant content tests passing; a final at 1.8 is kept, flagged 1.5-2.0, under both."""
    from exopipe.phase3.lib.catalog import tests as CT, tests_per_instant as TPI
    AXW = 'axis ratio 2.4 x beam > 2.0 above 8.0 sigma (Gregg 2026-09-05)'

    def build(name):
        r = fresh(name)
        z = first(r.att['V'], lambda x: x['final'] == 1 and x['date'] == NIGHTS[1])
        z.update(snr=9.0, axis_norm=2.4, axis_excess=0.8)
        y = first(r.att['V'], lambda x: x['final'] == 1 and x['date'] == NIGHTS[2])
        y.update(snr=9.5, axis_norm=1.8, axis_excess=0.6)
        return r.write()

    def outputs(r):
        rows = CC._rows(os.path.join(r.U, 'master_catalog.csv'))
        rem = CC._rows(os.path.join(r.U, 'master_catalog_removed.csv'))
        return rows, rem, {x['axis_norm']: x for x in rows}          # the two edited rows: axis 2.4 and 1.8
    assert CFG.catalog_conform.CONFORM_AXIS_UNDER_RULE == 'replace'
    r = build('axis_replace')
    ok, f, res = run_check(r)
    rows, rem, by = outputs(r) if ok else ([], [], {})
    check("'replace' (the ruled default): the check passes and removes nothing - the axis-2.4 row kept, flagged as kept by the "
          "rule", ok and res['second_gate'] == 0 and not rem and len(rows) == len(r.cat)
          and by.get('2.4', {}).get('axis_flag') == 'axis > 2.0 x beam (kept: point-like at its S/N by the size / axis rule)'
          and by.get('1.8', {}).get('axis_flag') == 'axis 1.5-2.0 x beam', (ok, f, res, len(rem)))
    keep = CFG.catalog_conform.CONFORM_AXIS_UNDER_RULE
    try:
        CFG.catalog_conform.CONFORM_AXIS_UNDER_RULE = 'second_gate'
        lines = []
        r = build('axis_second_gate')
        CC._deps = deps(r)
        CC.cell_base = lambda cell, roots_csv=None: r.base
        stage_record(r)
        try:
            res = CC.check(r.U, r.man, LABEL, merged=r.merged, out=lambda *a, **k: lines.append(a[0]))
            ok = True
        except SystemExit as e:
            ok, res = False, f'exit {e.code}'
        rows, rem, by = outputs(r) if ok else ([], [], {})
        check("'second_gate' (production's behavior): the check passes and removes the 9-sigma axis-2.4 row in production's words "
              "(the second gate), keeps the axis-1.8 row flagged 1.5-2.0, says so in its line", ok and res['second_gate'] == 1
              and [x['removal_reason'] for x in rem] == [AXW] and len(rows) == len(r.cat) - 1
              and by.get('1.8', {}).get('axis_flag') == 'axis 1.5-2.0 x beam' and '2.4' not in by
              and 'as the second gate removed 1' in (lines[-1] if lines else '')
              and 'nothing removed but by the second gate' in (lines[-1] if lines else ''),
              (ok, res, [x.get('removal_reason') for x in rem], lines[-1:] if lines else None))
        if ok:
            cr = CT.conformance_record(os.path.join(r.U, 'master_catalog.csv'), merge_copy=r.merged)
            pi = TPI.conform_per_instant(os.path.join(r.U, 'master_catalog.csv'), merge_copy=r.merged, tier='deep')
            check("'second_gate': the conformant_catalog content test (conformant + removed = as-run) and the per-instant test "
                  "(its removal judged at its own instant) pass on the check's output", cr[0] and pi[0], (cr, pi))
    finally:
        CFG.catalog_conform.CONFORM_AXIS_UNDER_RULE = keep


class full_band_cell:
    """The synthetic cell's band switched to the deep Full band (05h_Full) inside the block: SC and CELL are read at call
    time by the run's builders (a Full band has the Red band's 5-degree Jupiter track radius, as 23 MHz)."""

    def __enter__(self):
        global SC, CELL
        self.old = (SC, CELL)
        SC, CELL = SZ.FULL_BAND, f'{LST}_{SZ.FULL_BAND}'
        return self

    def __exit__(self, *exc):
        global SC, CELL
        SC, CELL = self.old


def test_full_band():
    """The deep Full band (R-REFACTOR-20261104-AXIS-RULE-ALONE-FULLBAND-SIZE-OFF-FROM-PULSARS) in the check, on a 05h_Full run.
    Attempts and configuration with its size test off (search_detect.FULL_BAND_SIZE 'off', the default; every ledger row's
    size_role marked ':full_size_off ...'): the clean run passes; a final above its size limit (size excess 1.4) passes - kept
    by size, its excess recorded and not applied; a final above its axis limit too (axis excess 1.2) is refused ('a', 'axis')
    - removed by axis; a final judged with the size test (its role unmarked) is refused ('a', 'size'). Attempts and
    configuration under 'rule': the clean run passes and the same large final is refused ('a', 'size')."""
    FG = f'gate{SZ.ROLE_SEP}{SZ.FULL_OFF_NOTE}'

    def final_of(r_):
        return first(r_.att['V'], lambda x: x['final'] == 1 and x['date'] == NIGHTS[1])

    def wide(r_):
        final_of(r_).update(snr=12.0, size_beams=2.9, size_snr=12.0, size_thr=1.5, size_excess=1.4)

    def wide_long(r_):
        final_of(r_).update(snr=12.0, size_beams=2.9, size_snr=12.0, size_thr=1.5, size_excess=1.4, axis_norm=1.9,
                            axis_thr=1.5, axis_excess=1.2)

    def unmarked(r_):
        final_of(r_).update(size_role='gate')
    with full_band_cell():
        assert CFG.search_detect.FULL_BAND_SIZE == 'off' and SC == 'Full' and CELL == '05h_Full'
        r = fresh('full_clean').write()
        marked = [x['size_role'] for a in r.att.values() for x in a.ledger]
        ok, f, res = run_check(r)
        check("the deep Full band, FULL_BAND_SIZE 'off' in the attempts (their size_rule.json) and the configuration: every "
              "ledger row marked, the clean run passes", ok and marked and set(marked) == {FG}
              and r.att['V'].size['full_band_size'] == 'off', (ok, sorted(f), res, sorted(set(marked))))
        fault('full_wide', wide, None, "the deep Full band under 'off': a final above its size limit (size excess 1.4, the "
                                       "envelope's, recorded and not applied) - kept by size")
        fault('full_wide_long', wide_long, ('a', 'axis'), "the deep Full band under 'off': the same final above its axis limit "
                                                          "(axis excess 1.2) - removed by axis")
        fault('full_unmarked', unmarked, ('a', 'size'), "the deep Full band under 'off': a final judged with the size test (its "
                                                        "size_role unmarked)")
        keep = CFG.search_detect.FULL_BAND_SIZE
        try:
            CFG.search_detect.FULL_BAND_SIZE = 'rule'               # attempts (their record) and configuration under 'rule'
            fault('full_clean_rule', lambda r_: None, None, "the deep Full band under 'rule' (attempts and configuration, rows "
                                                            "unmarked): the clean run")
            fault('full_wide_rule', wide, ('a', 'size'), "the deep Full band under 'rule': the same large final - removed by "
                                                         "size")
        finally:
            CFG.search_detect.FULL_BAND_SIZE = keep
    assert SC == '23MHz' and CELL == '05h_23MHz'


# ---------------------------------------------------------------------------------------------------------------------
# (3) and (4) the pulsar stage
# ---------------------------------------------------------------------------------------------------------------------

PSR = 'PSR JTEST+0000'


def psr_run(name, offset_deg):
    """A run with a pulsar group: on nights 2, 3 and 4 a detection at one pixel - two finals kept as the pulsar's parent, one
    a 'table' cut 'within 1 beam NOT exempting' - the pulsar ``offset_deg`` north of them."""
    r = fresh(name)
    a = r.att['V']
    x, y = r.pixels(NIGHTS[1], 55, 90, 1, avoid=r.used())[0]
    ra, dec = r.sky(x, y)
    for d, c_ in ((NIGHTS[1], 0), (NIGHTS[2], 1), (NIGHTS[3], 0)):
        kn = NIGHTS.index(d)
        note = (f'[el50-90] table-exempt: ATNF pulsar {PSR} is the parent' if not c_ else
                f'[el50-90] table: ATNF pulsar {PSR} within 1 beam NOT exempting')
        if c_:
            a.led(d, x, y, veto='table', snr=20.0)
            r.cutset.add((tblnoise(kn), ra, dec))
        else:
            a.led(d, x, y, final=1, snr=20.0)
        a.tpd.append(dict(lst=LST, scope=SC, stokes='V', date=d, ra=ra, dec=dec, pix_x=x, pix_y=y, cut=c_, note=note))
    r.notes = {(ra, dec): f'[el50-90] table-exempt: ATNF pulsar {PSR} is the parent'}   # the kept rows' table note
    r.psr = {PSR: (ra, dec + offset_deg)}
    r.write()
    return r, (x, y)


def psr_run_epoch(name, offset_deg):
    """A per-epoch pulsar group (exopipe_ops a2d37b9): on night 2, one pixel detected in Stokes V and in Stokes I - both finals
    kept as the pulsar's parent, so one epoch (LST, night) holds two exempted detections - the pulsar ``offset_deg`` north."""
    r = fresh(name, stokes=('V', 'I'))
    x, y = r.pixels(NIGHTS[1], 55, 90, 1, avoid=r.used())[0]
    ra, dec = r.sky(x, y)
    note = f'[el50-90] table-exempt: ATNF pulsar {PSR} is the parent'
    for st in ('V', 'I'):
        a = r.att[st]
        a.led(NIGHTS[1], x, y, final=1, snr=20.0)
        a.tpd.append(dict(lst=LST, scope=SC, stokes=st, date=NIGHTS[1], ra=ra, dec=dec, pix_x=x, pix_y=y, cut=0, note=note))
    r.notes = {(ra, dec): note}
    r.psr = {PSR: (ra, dec + offset_deg)}
    r.write()
    return r, (x, y)


def _stage(r, LOC):
    CC._deps = deps(r, beam=2.0, LOC=LOC)   # production's group rule; the pulsar within its search beam (the grid's
    CC.cell_base = lambda cell, roots_csv=None, _b=r.base: _b   # 2-degree pixels place the detections)
    real = RR.pulsar_positions
    RR.pulsar_positions = lambda path=None, _p=r.psr: dict(_p)
    try:
        return CC.pulsars(r.U, r.man, LABEL, **QUIET)
    finally:
        RR.pulsar_positions = real


def test_pulsar_stage_per_epoch():
    """a2d37b9: a per-epoch group inconsistent with the pulsar removes its exempted detections; consistent, it keeps them."""
    import source_localization as LOC
    for name, off, want in (('psr_ep_cons', 0.0, 'consistent'), ('psr_ep_incons', 1.0, 'inconsistent')):
        r, px = psr_run_epoch(name, off)
        res = _stage(r, LOC)
        grp = CC._rows(os.path.join(r.U, CC.PULSAR_GROUPS))
        rec = CC._rows(os.path.join(r.U, CC.PULSAR_RECORD))
        kinds = sorted(g['grouping'] for g in grp)
        if want == 'consistent':
            ok = res['removed'] == 0 and res['restored'] == 0 and kinds == ['across-epoch', 'per-epoch'] and rec == []
        else:
            ok = (res['removed'] == 2 and res['restored'] == 0 and kinds == ['across-epoch', 'per-epoch']
                  and all(g['consistent'] == '0' for g in grp) and sorted(x['action'] for x in rec) == ['removed', 'removed'])
        check(f'pulsar stage, two exempted detections in one epoch ({want}): '
              f'{"kept" if want == "consistent" else "both removed by their per-epoch group"}', ok, (res, grp, rec))
        okc, f, _res = _check(r)
        n_rem = len(CC._rows(os.path.join(r.U, 'master_catalog_removed.csv'))) if okc else -1
        check(f"the check accepts the stage's decisions, one epoch ({want}): "
              f"{'nothing removed' if want == 'consistent' else 'the two removed rows in master_catalog_removed.csv'}",
              okc and n_rem == (0 if want == 'consistent' else 2), (okc, f, n_rem))


def test_pulsar_stage():
    import source_localization as LOC
    r = fresh('psr0').write()
    CC._deps = deps(r)
    n0 = open(os.path.join(r.U, 'master_catalog.csv')).read()
    res = CC.pulsars(r.U, r.man, LABEL, **QUIET)
    check('pulsar stage, no pulsar decision: the catalog is unchanged, nothing restored or removed, the record written',
          open(os.path.join(r.U, 'master_catalog.csv')).read() == n0 and res['restored'] == res['removed'] == 0
          and os.path.exists(os.path.join(r.U, CC.PULSAR_RECORD)), res)
    for name, off, want in (('psr_cons', 0.0, 'consistent'), ('psr_incons', 1.0, 'inconsistent')):
        r, px = psr_run(name, off)
        res = _stage(r, LOC)
        cat = CC._rows(os.path.join(r.U, 'master_catalog.csv'))
        rec = CC._rows(os.path.join(r.U, CC.PULSAR_RECORD))
        grp = CC._rows(os.path.join(r.U, CC.PULSAR_GROUPS))
        pr = [x for x in cat if CC.is_restored(x['cand_id'])]
        if want == 'consistent':
            ok = (res['restored'] == 1 and res['removed'] == 0 and len(pr) == 1 and pr[0]['cand_id'].startswith('VR_')
                  and pr[0]['cand_id'].split('_')[1] == LST and len(grp) == 1 and grp[0]['consistent'] == '1'
                  and grp[0]['grouping'] == 'across-epoch'
                  and len(grp[0]['members'].split('|')) == 3 and [x['action'] for x in rec] == ['restored'])
        else:
            # a2d37b9: one detection per night, so no per-epoch group of two - an across-epoch group alone removes nothing
            ok = (res['restored'] == 0 and res['removed'] == 0 and not pr and len(grp) == 1 and grp[0]['consistent'] == '0'
                  and grp[0]['grouping'] == 'across-epoch' and rec == []
                  and len(CC._rows(os.path.join(r.U, CC.PULSAR_REMOVED))) == 0)
        from exopipe.phase3.lib.catalog import tests as CT
        pt = CT.pulsar_stage_record(os.path.join(r.U, 'master_catalog.csv'), merge_copy=r.merged)
        check(f"the pulsar_catalog content test passes on the stage's output ({want})", pt[0], pt)
        if want == 'consistent':
            bad = os.path.join(T, 'pulsar_catalog_corrupt.csv')
            rows_ = CC._rows(os.path.join(r.U, 'master_catalog.csv'))
            wcsv(bad, ST.CAT_FIELDS, [x for x in rows_ if not CC.is_restored(x['cand_id'])] +
                 [dict(rows_[0], cand_id=f'VR_{LST}_{NIGHTS[0]}_{SC}_00010001')])
            for nm in (CC.PULSAR_RECORD, CC.PULSAR_REMOVED):
                shutil.copy2(os.path.join(r.U, nm), os.path.join(T, nm))
            pb = CT.pulsar_stage_record(bad, merge_copy=r.merged)
            check('the pulsar_catalog content test refuses a stage catalogue whose restored row the record does not name',
                  not pb[0], pb)
            for what, edit in (('a kept row\'s peak changed', lambda x: dict(x, peak_jy='999') if not CC.is_restored(x['cand_id'])
                                and x is rows_[0] else x),
                               ('a restored row moved', lambda x: dict(x, ra=str(float(x['ra']) + 0.01)) if CC.is_restored(x['cand_id'])
                                else x)):
                wcsv(bad, ST.CAT_FIELDS, [edit(x) for x in rows_])
                pe = CT.pulsar_stage_record(bad, merge_copy=r.merged)
                check(f'the pulsar_catalog content test compares whole rows: {what} - refused', not pe[0], pe)
            restored_id = pr[0]['cand_id'] if pr else ''
            check('a restored ID numbers the detection by its pixel (stable from pass to pass)', restored_id ==
                  f'VR_{LST}_{NIGHTS[2]}_{SC}_{px[0]:04d}{px[1]:04d}', restored_id)
        check(f"pulsar stage with production's group rule, a group {want} with its pulsar: "
              + ('its cut detection restored as VR_<lst>_... (field 2 the LST), the group and its 3 members recorded'
                 if want == 'consistent' else 'one detection per night: the across-epoch group alone removes nothing (a2d37b9)'),
              ok, (res, rec, grp, [x['cand_id'] for x in pr]))
        okc, f, _res = _check(r)
        out = CC._rows(os.path.join(r.U, 'master_catalog.csv')) if okc else []
        check(f"the check accepts the stage's decisions ({want}): " + ("the restored row published with the stage's words in "
              "conform_note" if want == 'consistent' else 'nothing removed (a2d37b9: no per-epoch group)'),
              okc and ((want == 'consistent' and any(CC.is_restored(x['cand_id']) and x['conform_note'] for x in out))
                       or (want == 'inconsistent' and len(CC._rows(os.path.join(r.U, 'master_catalog_removed.csv'))) == 0)),
              (okc, sorted(f)))
        if want == 'consistent':            # the restored row's table cut lifted: the stage's decision no longer holds
            from exopipe.phase3.lib.catalog import tests as CT
            cr = CT.conformance_record(os.path.join(r.U, 'master_catalog.csv'), merge_copy=r.merged) if okc else (False,)
            check("the conformant_catalog content test passes with the restored row (named in pulsar_stage.csv)", cr[0], cr)
            r.cutset.discard((tblnoise(2),) + r.sky(*px))
            shutil.copy2(r.merged, os.path.join(r.U, 'master_catalog.csv'))
            _stage(r, LOC)
            okc, f, _res = _check(r)
            check("a row the pulsar stage restored as a table cut that its table no longer cuts - refused with ('b', "
                  "'pulsar'), nothing else", not okc and f == {('b', 'pulsar')}, (okc, sorted(f)))
    # production's order (Gregg 2026-12-18, option (d)): a table cut on a row line was removed by production's line before its
    # table, so the pulsar stage does not restore it; a stage that did is refused by the check
    for name, old in (('psr_line', False), ('psr_line_restored', True)):
        r, px = psr_run(name, 0.0)
        a = r.att['V']
        for x, y in line_pixels(r, 'V', NIGHTS[2], dict(high=4), y=px[1])['high']:
            a.led(NIGHTS[2], x, y, veto='row-line')
        r.write()
        real = getattr(CC, 'on_line', None)
        if old:
            CC.on_line = lambda rows, min_n=None: set()     # a stage that does not know the line (the order before (d))
        try:
            res = _stage(r, LOC)
        finally:
            if real is not None:
                CC.on_line = real
        okc, f, _res = _check(r)
        if old:
            check("a stage that restored a table cut lying on a row line (four 'row-line' rows with it) - refused by the check "
                  "with ('a', 'row-line'), nothing else", res['restored'] == 1 and not okc and f == {('a', 'row-line')},
                  (res, okc, sorted(f)))
        else:
            check("pulsar stage: a table cut on a row line (four 'row-line' rows with it) of a consistent group is not restored "
                  "(production's line removed it first); the check accepts it", res['restored'] == 0 and res.get('on_line') == 1
                  and okc, (res, okc, sorted(f)))
    r, px = psr_run('psr_join', 0.0)          # a kept decision with no catalog row and no 'row-line' ledger row
    rows = [x for x in CC._rows(os.path.join(r.U, 'master_catalog.csv'))
            if not (x['date'] == NIGHTS[1] and (float(x['ra']), float(x['dec'])) == r.sky(*px))]
    wcsv(os.path.join(r.U, 'master_catalog.csv'), ST.CAT_FIELDS, rows)
    try:
        _stage(r, LOC)
        ok = False
    except SystemExit:
        ok = True
    check("pulsar stage: a kept pulsar decision that joins neither a catalog row nor a 'row-line' ledger row is refused", ok)


# ---------------------------------------------------------------------------------------------------------------------
# (5) the chain's merged set; the overrides the child receives
# ---------------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------------------------------------------------------
# (6) option B: an archived attempt read with its adoption overlay; an attempt appended to an adopted one
# ---------------------------------------------------------------------------------------------------------------------

def seal(ov, archived, nights):
    """The overlay ``ov``'s adoption.json: the sha1s of the archived records and overlay files as they are now,
    ``nights`` {Stokes: [nights]} adopted."""
    ad = dict(archived_attempt=archived,
              archived_sha1={k: RR.file_sha1(p) for k, p in RR.archived_records(archived).items()}, overlay=ov,
              overlay_sha1={k: RR.file_sha1(os.path.join(ov, k)) for k in RR.overlay_files(ov)
                            if k != RR.ADOPTION_RECORD},
              adopted_nights=nights, code_commit='0123abcd', reproduction={'compared': 1})
    with open(os.path.join(ov, RR.ADOPTION_RECORD), 'w') as fh:
        json.dump(ad, fh)


def adopt(r, st='V'):
    """The written run's ``st`` attempt as a published production attempt with its adoption overlay (what the adopt
    stage writes, lib/search/adopt.py): no rules record in the attempt; the records production's search did not write
    (frame noise, table pulsar decisions, data_decisions refusals) moved to the overlay
    ADOPT/<attempt name>/transients/Run_<label>/, beside search_rules.json 'adopted' b02-3d and reproduction.json;
    adoption.json last. Returns the overlay directory."""
    a = r.att[st]
    os.remove(os.path.join(a.A, RR.RULES_RECORD))
    ov = os.path.join(ADOPT, os.path.basename(a.A))
    shutil.rmtree(ov, ignore_errors=True)
    ovr = os.path.join(ov, 'transients', f'Run_{LABEL}')
    os.makedirs(os.path.join(ovr, 'refusals'))
    for rel in (RR.FRAME_NOISE, RR.TABLE_PULSAR, os.path.join('refusals', f'{CELL}_datadecisions_excluded.csv')):
        if os.path.exists(os.path.join(a.rd, rel)):
            shutil.move(os.path.join(a.rd, rel), os.path.join(ovr, rel))
    with open(os.path.join(ov, RR.RULES_RECORD), 'w') as fh:
        json.dump({'rules': 'adopted', 'version': RR.ADOPTED_VERSION}, fh)
    with open(os.path.join(ov, RR.REPRODUCTION_RECORD), 'w') as fh:
        json.dump({'comparisons': 'test fixture'}, fh)
    seal(ov, a.A, {st: list(NIGHTS)})
    return ov


def appended_adopted(r, st, nights, carry=True):
    """The written run's ``st`` attempt as one appended to an adopted attempt: its record 'adopted' b02-3d and
    (``carry``) its adoption.json carried from the overlay (its own records in its run directory, laid there by the
    first append)."""
    a = r.att[st]
    with open(os.path.join(a.A, RR.RULES_RECORD), 'w') as fh:
        json.dump({'rules': 'adopted', 'version': RR.ADOPTED_VERSION}, fh)
    if carry:
        name = f'{CELL}_{st}_20261001T000000'
        with open(os.path.join(a.A, RR.ADOPTION_RECORD), 'w') as fh:
            json.dump(dict(archived_attempt=f'/archive/attempts/{name}', archived_sha1={'v_deep_ledger.csv': '0' * 40},
                           overlay=os.path.join(ADOPT, name), overlay_sha1={RR.RULES_RECORD: '1' * 40},
                           adopted_nights={st: list(nights)}, code_commit='0123abcd', reproduction={}), fh)


def test_adopted():
    import source_localization as LOC
    from exopipe.phase3.lib.search import deep_step as DS
    r = fresh('adopted').write()
    ov = adopt(r)
    ovr = os.path.join(ov, 'transients', f'Run_{LABEL}')
    a = CC.attempts(r.man, LABEL)[0]
    dd = os.path.join('refusals', f'{CELL}_datadecisions_excluded.csv')
    check("attempts(): an archived attempt names its overlay's run directory, the records the overlay may hold and its "
          "adopted nights; _rec reads those from the overlay, the others from the attempt",
          a['ov'] == ovr and a['adopted'] == set(NIGHTS) and a['ovnames'] == tuple(sorted(
              (RR.FRAME_NOISE, RR.TABLE_PULSAR, 'gate_population.csv', dd)))
          and CC._rec(a, RR.FRAME_NOISE) == os.path.join(ovr, RR.FRAME_NOISE)
          and CC._rec(a, dd) == os.path.join(ovr, dd)
          and CC._rec(a, 'v_deep_ledger.csv') == os.path.join(a['rd'], 'v_deep_ledger.csv')
          and CC._rec(a, os.path.join('refusals', f'{CELL}_sanity_V_excluded.csv')) == os.path.join(
              a['rd'], 'refusals', f'{CELL}_sanity_V_excluded.csv'), a)
    ok, f, res = run_check(r)
    check("an archived attempt with its adoption overlay passes the check (production's outputs, nothing removed; "
          "conform_judged_again.csv its header alone)",
          ok and not CC._rows(os.path.join(r.U, 'master_catalog_removed.csv')) and _header_only(r)
          and res['judged_again'] == 0, (ok, sorted(f), res))
    with open(os.path.join(a['rd'], 'v_deep_ledger.csv'), 'a') as fh:    # the archive changed after its adoption
        fh.write('\n')
    bad = CC.rules_findings(CC.attempts(r.man, LABEL))
    ok, f, res = run_check(r)
    check('an archived record changed after the adoption - read again in the same process, refused before any row with '
          'the words why (the whole-cell re-search)', not ok and not f and len(bad) == 1
          and 'differs from its adoption' in bad[0] and '--fresh' in bad[0], (ok, f, bad))

    shutil.rmtree(ADOPT)                     # every run's attempt has one name: the overlays keyed by it go
    r = fresh('adopted_none').write()       # production, no overlay
    os.remove(os.path.join(r.att['V'].A, RR.RULES_RECORD))
    bad = CC.rules_findings(CC.attempts(r.man, LABEL))
    ok, f, res = run_check(r)
    check("an archived attempt without an overlay - refused before any row, the words naming the overlay's path and "
          "the adopt stage", not ok and not f and len(bad) == 1 and DS.ADOPT_STAGE in bad[0]
          and os.path.join(ADOPT, os.path.basename(r.att['V'].A)) in bad[0], (ok, f, bad))
    try:
        CC._deps = deps(r)
        CC.pulsars(r.U, r.man, LABEL, **QUIET)
        why = None
    except CC.Refused as e:
        why = e.reason
    check('... and the pulsar stage refuses it, naming the adopt stage', bool(why) and DS.ADOPT_STAGE in why, why)

    def ov_file(r, ov):                     # an overlay file changed after the adoption
        with open(os.path.join(ov, 'transients', f'Run_{LABEL}', RR.FRAME_NOISE), 'a') as fh:
            fh.write('\n')

    def ov_rules(r, ov):                    # the overlay's own record not 'adopted', sealed as such
        with open(os.path.join(ov, RR.RULES_RECORD), 'w') as fh:
            json.dump({'rules': 'once-in-search', 'version': RR.RULES_VERSION}, fh)
        seal(ov, r.att['V'].A, {'V': list(NIGHTS)})
    for name, edit, words in (('adopted_ovfile', ov_file, 'differs from its adoption.json'),
                              ('adopted_ovrules', ov_rules, "not 'adopted' at")):
        r = fresh(name).write()
        ov = adopt(r)
        edit(r, ov)
        bad = CC.rules_findings(CC.attempts(r.man, LABEL))
        ok, f, res = run_check(r)
        check(f'{name}: ' + ('an overlay file changed after the adoption' if name == 'adopted_ovfile' else
                             "an overlay whose own record is not 'adopted' (sealed as such)")
              + ' - refused before any row with the words why', not ok and not f and len(bad) == 1 and words in bad[0],
              (ok, f, bad))

    got = {}
    for name in ('adopted_fn_searched', 'adopted_fn'):   # no frame-noise row: as searched, and in the overlay
        r = fresh(name)
        r.att['V'].fnoise = []
        r.write()
        fnp = os.path.join(adopt(r), 'transients', f'Run_{LABEL}', RR.FRAME_NOISE) if name == 'adopted_fn' else None
        ok, f, res = run_check(r)
        got[name] = (ok, f, [x['words'] for x in CC._rows(os.path.join(r.U, CC.CHECK_REPORT))
                             if x['rule'] == 'frame noise'] if not ok else [])
    ok, f, words = got['adopted_fn']
    check("the overlay's frame noise without a row - refused with the findings of a searched attempt without one, its "
          "('record', 'frame noise') naming the overlay's file", not ok and ('record', 'frame noise') in f
          and f == got['adopted_fn_searched'][1] and words and all(w.startswith(f'{fnp}: ') for w in words), got)
    r = fresh('adopted_dd')
    r.att['V'].ddrop.append([LST, SC, '2024-12-24', 'A1'])      # a night left out as excluded, admitted now
    r.write()
    ov = adopt(r)
    ok, f, res = run_check(r)
    check("the overlay's data_decisions refusals: a lifted exclusion - refused with ('b', 'excluded'), nothing else",
          not ok and f == {('b', 'excluded')} and os.path.isfile(os.path.join(ov, 'transients', f'Run_{LABEL}', dd))
          and not os.path.exists(os.path.join(r.att['V'].rd, dd)), (ok, sorted(f), res))

    r = fresh('adopted_a_excluded')         # (a) a frame the archived attempt searched, on a night excluded since: no
    r.att['V'].ledger = [x for x in r.att['V'].ledger if x['date'] != NIGHTS[2]]   # row of it, so the frame alone
    r.write()
    adopt(r)
    r.excluded = {NIGHTS[2]}
    ok, f, res = run_check(r)
    rep = CC._rows(os.path.join(r.U, CC.JUDGE_AGAIN_REPORT)) if ok else []
    check("(a) an archived attempt with its overlay: a searched frame (the overlay's frame noise) on an adopted night "
          "excluded since, no row of that night - the judge-again's (option B): passes, its decision listed",
          ok and [(x['rule'], x['date'], x['cand_id']) for x in rep] == [('excluded', NIGHTS[2], '')],
          (ok, sorted(f), res))

    r = fresh('adopted_planted').write()    # a file at a path an overlay may hold, in the archived attempt itself
    adopt(r)
    a0 = CC.attempts(r.man, LABEL)[0]        # read before the file is there: accepted
    fnp = os.path.join(r.att['V'].rd, RR.FRAME_NOISE)
    wcsv(fnp, RR.FRAME_NOISE_COLS, [])       # the review's reproduction: a header-only frame noise
    check("_rec reads the attempt's own file first (the plan's order): a frame noise written into the archived attempt "
          "after the read is the one it names", a0['why'] is None and CC._rec(a0, RR.FRAME_NOISE) == fnp, a0)
    held = {}
    for rel in (RR.FRAME_NOISE, 'gate_population.csv'):    # the overlay holds the first, not the second
        p = os.path.join(r.att['V'].rd, rel)
        if not os.path.exists(p):
            open(p, 'w').write('x\n')
        bad = CC.rules_findings(CC.attempts(r.man, LABEL))
        ok, f, res = run_check(r)
        held[rel] = (ok, f, bad)
        os.remove(p)
    check("an archived attempt holding a file at a path its overlay may hold (a header-only frame_noise.csv the "
          "overlay holds, a gate_population.csv it does not) - refused before any row, the words naming the file; "
          "accepted again without it", all(not ok and not f and len(bad) == 1 and rel in bad[0]
                                  and 'among the paths its adoption overlay' in bad[0]
                                  for rel, (ok, f, bad) in held.items())
          and CC.rules_findings(CC.attempts(r.man, LABEL)) == [], held)

    r = fresh('adopted_iv', stokes=('V', 'I')).write()     # V archived with its overlay, I appended to an adopted one
    adopt(r, 'V')
    appended_adopted(r, 'I', NIGHTS[:4])
    atts = {x['stokes']: x for x in CC.attempts(r.man, LABEL)}
    ok, f, res = run_check(r)
    check("an archived attempt (V) and an attempt appended to an adopted one (I: 'adopted', its adoption.json carried) "
          "pass together; the appended one reads its own records and its carried adopted nights",
          ok and res['attempts'] == 2 and atts['I']['ov'] is None and atts['I']['adopted'] == set(NIGHTS[:4])
          and atts['V']['adopted'] == set(NIGHTS), (ok, sorted(f), res, atts['I']['adopted']))
    r = fresh('adopted_nocarry').write()
    appended_adopted(r, 'V', NIGHTS[:4], carry=False)
    bad = CC.rules_findings(CC.attempts(r.man, LABEL))
    ok, f, res = run_check(r)
    check("an 'adopted' attempt without its adoption.json - refused before any row with the words why",
          not ok and not f and len(bad) == 1 and RR.ADOPTION_RECORD in bad[0], (ok, f, bad))

    r = fresh('adopted_stokes').write()     # adopted nights per Stokes: the attempt's own Stokes only
    ov = adopt(r)
    seal(ov, r.att['V'].A, {'V': list(NIGHTS[:3]), 'I': list(NIGHTS[3:])})
    a = CC.attempts(r.man, LABEL)[0]
    check("attempts(): an adoption of several Stokes gives the attempt the nights of its own Stokes",
          a['why'] is None and a['adopted'] == set(NIGHTS[:3]), a['adopted'])
    got = {}
    for name, nights in (('empty', {'V': [], 'I': list(NIGHTS)}), ('absent', {'I': list(NIGHTS)})):
        seal(ov, r.att['V'].A, nights)
        bad = CC.rules_findings(CC.attempts(r.man, LABEL))
        own = CC.rules_findings([dict(cell=CELL, stokes='V', dir=r.att['V'].A)])    # rules_findings' own read
        ok, f, res = run_check(r)
        got[name] = (ok, f, bad, own)
    r = fresh('adopted_appended_empty').write()
    appended_adopted(r, 'V', [])
    with open(os.path.join(r.att['V'].A, RR.ADOPTION_RECORD)) as fh:     # read_adoption needs a night of some Stokes
        ad = json.load(fh)
    ad['adopted_nights']['I'] = list(NIGHTS)
    with open(os.path.join(r.att['V'].A, RR.ADOPTION_RECORD), 'w') as fh:
        json.dump(ad, fh)
    bad = CC.rules_findings(CC.attempts(r.man, LABEL))
    ok, f, res = run_check(r)
    got['appended'] = (ok, f, bad, bad)
    check("an adoption with no night of the attempt's Stokes (V empty, V absent; an appended attempt's carried copy) - "
          "refused before any row, never passed as adopted", all(
              not ok and not f and len(bad) == 1 and 'adopts no night of Stokes V' in bad[0] and own == bad
              for ok, f, bad, own in got.values()), got)

    r, px = psr_run('psr_adopted', 0.0)   # the pulsar stage on the overlay's table decisions
    adopt(r)
    res = _stage(r, LOC)
    okc, f, _res = _check(r)
    check("the pulsar stage reads an archived attempt's table decisions from its overlay: the consistent group's cut "
          "detection restored, as for a searched attempt, and the check accepts it", res['restored'] == 1
          and res['removed'] == 0 and okc, (res, okc, sorted(f)))

    from exopipe.phase3.lib.catalog import deep_chain as D
    from exopipe.phase3.lib.search import parent_curve_table as PCT
    stub = os.path.join(T, 'stub.csv')
    open(stub, 'w').write('x\n')
    got = []

    class U:
        def add_input(self, p):
            got.append(p)

        def refuse(self, msg):
            raise AssertionError(msg)
    me = types.SimpleNamespace(cfg=types.SimpleNamespace(
        catalog=types.SimpleNamespace(SOLAR_AUDIT=stub, PULSARS_CSV=stub, DEEP_ROOTS_CSV=stub),
        paths=types.SimpleNamespace(DATA_DECISIONS=stub)), label=LABEL)
    keep = PCT.PATH
    PCT.PATH = stub
    try:
        D.DeepRun._b02_inputs(me, U(), r.man)
    finally:
        PCT.PATH = keep
    ov = os.path.join(ADOPT, os.path.basename(r.att['V'].A))
    ovr = os.path.join(ov, 'transients', f'Run_{LABEL}')
    want = {os.path.join(ov, RR.RULES_RECORD), os.path.join(ov, RR.ADOPTION_RECORD), os.path.join(ovr, RR.FRAME_NOISE),
            os.path.join(ovr, RR.TABLE_PULSAR), os.path.join(r.att['V'].rd, 'v_deep_ledger.csv')}
    check("the B-02 unit inputs (deep_chain._b02_inputs) hold the overlay's rules record, adoption.json and records "
          "beside the archived attempt's own", want <= set(got), sorted(want - set(got)))
    shutil.rmtree(ADOPT)                     # no overlay left for a later test's attempt of the same name


PROD_TABLE_NOTE = 'table: parent S=40 at 0.50 bw < 1.00 (bin 25-50)'    # production's table note form (a template's)


def _ja_cases():
    """(name, night, edit applied before the run is written, the rules expected, the catalog rows a pass removes, the
    attempt's Stokes) of each removal rule's direction-(a) finding (the fault cases' edits), on one night."""
    def final_low(r):
        x, y = r.pixels(NIGHTS[1], 0, 24, 1, avoid=r.used())[0]
        r.att['V'].led(NIGHTS[1], x, y, final=1)

    def final_track(r):
        z = first(r.att['V'], lambda x: x['veto_reason'].startswith('jupiter-track'))
        z['veto_reason'], z['final'] = '', 1

    def table_cuts_final(r):
        z = first(r.att['V'], lambda x: x['final'] == 1 and x['date'] == NIGHTS[3])
        p = r.sky(int(z['pix_x']), int(z['pix_y']))
        r.cutset.add((tblnoise(3),) + p)
        r.notes[p] = PROD_TABLE_NOTE

    def finals_line(r):
        for z in [x for x in r.att['V'].ledger if x['veto_reason'] == 'row-line']:
            z['veto_reason'], z['final'] = '', 1

    def daytime_frame(r):
        r.att['V'].headers[NIGHTS[3]] = frame_header(NIGHTS[3], 3, daytime=True)

    def v_noisy(r):
        fn = r.att['V'].fnoise[5]
        fn['noise_jy'] = repr(float(fn['vsanmed_jy']) * 3.5)

    def i_noisy(r):                         # the I noise rule: the night's qa3 rms above 3 x the cell median
        r.qa3[NIGHTS[5]] = 2000.0
    return (('floor', NIGHTS[1], final_low, {'elevation'}, 1, 'V'),
            ('track', NIGHTS[0], final_track, {'jupiter-track'}, 1, 'V'),
            ('table', NIGHTS[3], table_cuts_final, {'table'}, 1, 'V'),
            ('rowline', NIGHTS[0], finals_line, {'row-line'}, 5, 'V'),
            ('daytime', NIGHTS[3], daytime_frame, {'daytime', 'elevation'}, 2, 'V'),
            ('vnoise', NIGHTS[5], v_noisy, {'noise'}, 2, 'V'), ('inoise', NIGHTS[5], i_noisy, {'noise'}, 2, 'I'),
            ('excluded', NIGHTS[2], None, {'excluded'}, 2, 'V'), ('duplicate', NIGHTS[4], None, {'duplicate'}, 1, 'V'))


def _ja_build(name, night, edit, adopted, stokes='V'):
    """A run with the case's edit; its attempt (of ``stokes``) archived with its overlay (every night adopted) or,
    ``adopted`` False, appended to an adopted attempt with ``night`` appended (the other nights adopted)."""
    r = fresh(name, stokes=(stokes,))
    if edit:
        edit(r)
    r.write()
    if adopted:
        adopt(r, stokes)
    else:
        appended_adopted(r, stokes, [d for d in NIGHTS if d != night])
    if name.startswith('ja_excluded'):
        r.excluded = {night}
    if name.startswith('ja_duplicate'):     # the cell executed twice: one row again, under another ID
        row = dict(next(x for x in r.cat if x['date'] == night), cand_id=f'VD_{LST}_{night}_{SC}_0099')
        r.cat.append(row)
        for p in (os.path.join(r.U, 'master_catalog.csv'), r.merged):
            wcsv(p, ST.CAT_FIELDS, r.cat)
    return r


def _ja_outputs(r):
    return (CC._rows(os.path.join(r.U, 'master_catalog.csv')),
            CC._rows(os.path.join(r.U, 'master_catalog_removed.csv')),
            CC._rows(os.path.join(r.U, CC.JUDGE_AGAIN_REPORT)))


# production's conformance's order of its removal rules (ops/p3s2_conform.py:570-616), written out: the judge-again
# gives a row two rules remove the first one's words
PROD_ORDER = ('duplicate', 'excluded', 'elevation', 'daytime', 'jupiter-track', 'table', 'noise', 'row-line')


def test_judge_again():
    """Option B's judge-again (OPTB_CATALOG_PLAN 2b, J1): a rule's direction-(a) finding on an adopted night of an
    archived attempt is a removal - the check passes, the rows removed in production's words (a declared template's,
    the first rule in production's order), each decision in conform_judged_again.csv, the conformant_catalog and
    per-instant content tests passing - and the same finding on an appended night refuses; direction (b), the size
    rule's and the backing's findings on an adopted night refuse, a final with no catalog row on an adopted night that
    a rule removes today too (its finding and its 'unpublished' one recorded); a refused check leaves no judge-again
    report. The rule order is production's, written out (PROD_ORDER)."""
    from exopipe.phase3.lib.catalog import tests as CT, tests_per_instant as TPI
    import source_localization as LOC
    sun = ('sun limits', 'sun limits (part of the image)')     # the Sun limits, with the daytime gate; the Stokes V size limits last
    check("judge-again: the rule order is production's conformance's (p3s2_conform.py:570-616), but for v2's own rules",
          tuple(x for x in CC.JUDGE_AGAIN_ORDER if x not in sun) == PROD_ORDER + ('size',)
          and CC.JUDGE_AGAIN_ORDER[4:6] == sun, CC.JUDGE_AGAIN_ORDER)
    for name, night, edit, rules, n, st in _ja_cases():
        r = _ja_build(f'ja_{name}', night, edit, True, st)
        lines = []
        CC._deps = deps(r)
        CC.cell_base = lambda cell, roots_csv=None, _b=r.base: _b
        stage_record(r)
        try:
            res = CC.check(r.U, r.man, LABEL, merged=r.merged, out=lambda *a, **k: lines.append(a[0]))
            ok, f = True, set()
        except SystemExit:
            ok, res = False, None
            f = {(x['direction'], x['rule']) for x in CC._rows(os.path.join(r.U, CC.CHECK_REPORT))}
        kept, rem, rep = _ja_outputs(r) if ok else ([], [], [])
        first_rule = {}                     # each row's removal reason: its first rule's in production's order
        for x in rep:
            k = PROD_ORDER.index(x['rule'])
            if x['cand_id'] and k < first_rule.get(x['cand_id'], (99, ''))[0]:
                first_rule[x['cand_id']] = (k, x['removal_reason'])
        kinds = {x['cand_id']: TPI.reason_kind(x['removal_reason']) for x in rem}
        check(f"judge-again, (a) {'/'.join(sorted(rules))} on an adopted night ({night}, {st}): the check passes, "
              f"the {n} row(s) removed in production's words for the first rule (declared templates; the noise rule's "
              f"naming the attempt's Stokes), each decision listed, nothing else removed",
              ok and res['judged_again'] == n and len(rem) == n
              and len(kept) + n == len(r.cat) and {x['rule'] for x in rep} == rules
              and {x['date'] for x in rep} == {night} and {x['attempt'] for x in rep} == {r.att[st].A}
              and {x['cand_id'] for x in rem} == set(first_rule)
              and all(x['removal_reason'] == first_rule[x['cand_id']][1] for x in rem)
              and (rules != {'noise'} or {x['removal_reason'] for x in rem} == {RR.noise_reason(st)})
              and all(k[0] is not None for k in kinds.values())
              and f'the judge-again removed {n} on adopted nights' in (lines[-1] if lines else ''),
              (ok, sorted(f), res, [(x['cand_id'], x['removal_reason']) for x in rem], kinds, rep[:6]))
        if ok:
            cr = CT.conformance_record(os.path.join(r.U, 'master_catalog.csv'), merge_copy=r.merged)
            pi = TPI.conform_per_instant(os.path.join(r.U, 'master_catalog.csv'), merge_copy=r.merged, tier='deep')
            check(f"judge-again ({name}): the conformant_catalog test (conformant + removed = as-run) and the "
                  f"per-instant test pass on the check's output", cr[0] and pi[0], (cr, pi))
        r = _ja_build(f'ja_{name}_appended', night, edit, False, st)
        ok, f, res = run_check(r)
        want = {('a', x) for x in rules} | ({('a', 'unbacked')} if name == 'duplicate' else set())
        check(f"judge-again, (a) {'/'.join(sorted(rules))} on a night appended to an adopted attempt ({night}): "
              f"refused with {sorted(want)}, no judge-again report", not ok and f == want
              and not os.path.exists(os.path.join(r.U, CC.JUDGE_AGAIN_REPORT)), (ok, sorted(f), res))

    # the Sun limits (Gregg 2026-12-27): the rows of a searched frame outside them are removed on any night, of any attempt
    words = SL.refusals(['2025-01-12T14:15:00', '2025-01-12T13:30:00'], ['2025-01-12T15:15:00', '2025-01-12T14:30:00'], 'refuse')
    refusals = SL.refusals
    for kind, w in zip(sun, words):
        for what in ('adopted', 'appended', 'searched under the rules'):
            tag = f'ja_sun_{sun.index(kind)}_{what.split()[0]}'
            if what == 'searched under the rules':
                r = fresh(tag, stokes=('V',))
                r.write()
            else:
                r = _ja_build(tag, NIGHTS[3], None, what == 'adopted')
            SL.refusals = lambda starts, ends, partly, _w=w: [_w if str(t)[:10] == NIGHTS[3] else '' for t in starts]
            try:
                ok, f, res = run_check(r)
            finally:
                SL.refusals = refusals
            kept, rem, rep = _ja_outputs(r) if ok else ([], [], [])
            mine = {c['cand_id'] for c in r.cat if c['date'] == NIGHTS[3]}
            check(f"judge-again: a searched frame outside the {kind}, night {what}: its {len(mine)} rows are removed in the rule's "
                  f"words, nothing refuses", ok and mine and {x['cand_id'] for x in rem} == mine and {x['removal_reason'] for x in rem} == {w}
                  and len(kept) + len(rem) == len(r.cat) and {x['rule'] for x in rep} == {kind}
                  and all(TPI.reason_kind(w, 'deep')[0] == kind for _ in rem), (ok, sorted(f), res, rem[:2], rep[:3]))

    r = _ja_build('ja_frame_only', NIGHTS[2], lambda r: setattr(
        r.att['V'], 'ledger', [x for x in r.att['V'].ledger if x['date'] != NIGHTS[2]]), True)
    r.excluded = {NIGHTS[2]}                # a searched frame excluded since, no row of it
    ok, f, res = run_check(r)
    kept, rem, rep = _ja_outputs(r) if ok else ([], [], [])
    check("judge-again: a searched frame on an adopted night excluded since, no row of it - passes, nothing removed, "
          "its decision listed with no row", ok and not rem and len(kept) == len(r.cat)
          and [(x['level'], x['rule'], x['date'], x['cand_id']) for x in rep] == [('frame', 'excluded', NIGHTS[2], '')],
          (ok, sorted(f), res, rep))

    def size_wide(r):
        z = first(r.att['V'], lambda x: x['final'] == 1 and x['date'] == NIGHTS[1])
        z.update(snr=6.0, size_beams=3.9, size_excess=1.05)

    def elev_high(r):
        x, y = r.pixels(NIGHTS[1], 50, 90, 1, avoid=r.used())[0]
        r.att['V'].led(NIGHTS[1], x, y, veto='elevation')

    def unbacked(r):
        x, y = r.pixels(NIGHTS[1], 50, 90, 1, avoid=r.used())[0]
        r.extra = (x, y)
    for name, edit, want in (('size', size_wide, {('a', 'size')}), ('b_floor', elev_high, {('b', 'elevation')}),
                             ('unbacked', unbacked, {('a', 'unbacked')})):
        r = _ja_build(f'ja_{name}', NIGHTS[1], edit, True)
        if name == 'unbacked':              # a catalog row of an adopted night that no final backs
            ra, dec = r.sky(*r.extra)
            r.cat.append(dict(r.cat[0], cand_id=f'VD_{LST}_{NIGHTS[1]}_{SC}_0098', date=NIGHTS[1], ra=ra, dec=dec))
            for p in (os.path.join(r.U, 'master_catalog.csv'), r.merged):
                wcsv(p, ST.CAT_FIELDS, r.cat)
        ok, f, res = run_check(r)
        check(f"judge-again: {sorted(want)} on an adopted night is not the judge-again's - refused with it, nothing "
              f"else", not ok and f == want, (ok, sorted(f), res))

    floor = next(c for c in _ja_cases() if c[0] == 'floor')
    r = _ja_build('ja_unpublished', floor[1], floor[2], True)   # the low final of an adopted night, its row dropped
    z = r.att['V'].ledger[-1]
    pos = r.sky(int(z['pix_x']), int(z['pix_y']))
    r.cat = [c for c in r.cat if not (c['date'] == floor[1] and (c['ra'], c['dec']) == pos)]
    for p in (os.path.join(r.U, 'master_catalog.csv'), r.merged):
        wcsv(p, ST.CAT_FIELDS, r.cat)
    ok, f, res = run_check(r)
    rep = CC._rows(os.path.join(r.U, CC.CHECK_REPORT)) if not ok else []
    check("judge-again: a final of an adopted night that the elevation floor removes today and that backs no catalog "
          "row - refused, its ('a', 'elevation') and ('b', 'unpublished') findings recorded for its night, no "
          "judge-again report", not ok and f == {('a', 'elevation'), ('b', 'unpublished')}
          and {x['date'] for x in rep} == {floor[1]} and z['final'] == 1
          and not os.path.exists(os.path.join(r.U, CC.JUDGE_AGAIN_REPORT)), (ok, sorted(f), res))

    r = _ja_build('ja_stale', NIGHTS[2], None, True)    # a pass, then a refusal on the same run directory
    r.excluded = {NIGHTS[2]}
    ok1, f1, _res = run_check(r)
    had = os.path.exists(os.path.join(r.U, CC.JUDGE_AGAIN_REPORT))
    shutil.copy(r.merged, os.path.join(r.U, 'master_catalog.csv'))
    z = first(r.att['V'], lambda x: x['veto_reason'] == 'table' and x['date'] == NIGHTS[4])
    r.cutset.discard((tblnoise(4),) + r.sky(int(z['pix_x']), int(z['pix_y'])))   # a table row kept today: (b)
    CC._deps = deps(r)
    try:
        CC.check(r.U, r.man, LABEL, merged=r.merged, **QUIET)
        why = None
    except SystemExit:
        why = 'refused'
    f2 = {(x['direction'], x['rule']) for x in CC._rows(os.path.join(r.U, CC.CHECK_REPORT))}
    check("judge-again: a (b) finding beside the judge-again's removals refuses, and the earlier pass's "
          "conform_judged_again.csv is removed", ok1 and had and why and f2 == {('b', 'table')}
          and not os.path.exists(os.path.join(r.U, CC.JUDGE_AGAIN_REPORT)), (ok1, f1, had, why, f2))

    r, px = psr_run('ja_psr', 0.0)          # a restored row on a frame the judge-again removes (V noise, adopted)
    r.att['V'].fnoise[2]['noise_jy'] = repr(float(r.att['V'].fnoise[2]['vsanmed_jy']) * 3.5)
    r.write()
    adopt(r)
    res = _stage(r, LOC)
    okc, f, cres = _check(r)
    kept, rem, rep = _ja_outputs(r) if okc else ([], [], [])
    restored_rem = [x for x in rem if CC.is_restored(x['cand_id'])]
    cr = CT.conformance_record(os.path.join(r.U, 'master_catalog.csv'), merge_copy=r.merged) if okc else (False,)
    check("judge-again: a frame removed on an adopted night takes the pulsar stage's restored row of it; the "
          "conformant_catalog test counts it among the restored (conformant + removed = as-run + restored)",
          res['restored'] == 1 and okc and len(restored_rem) == 1 and restored_rem[0]['date'] == NIGHTS[2]
          and not any(CC.is_restored(x['cand_id']) for x in kept) and cr[0], (res, okc, sorted(f), cres, cr))
    shutil.rmtree(ADOPT)                     # no overlay left for a later test's attempt of the same name

def _superseded(a):
    """The attempt ``a`` as searched under the size product Stokes V had before Gregg 2026-12-25 (the injections'), which the
    configuration judges again; its rows' recorded thresholds stay led()'s."""
    path, md5 = CFG.search_detect.SIZE_ENVELOPE_V_JUDGED_AGAIN[0]
    a.size = dict(a.size, envelope=os.path.basename(path), md5=md5)
    for z in a.ledger:
        z['size_rule'] = f'envelope:{a.size["envelope"]}:{md5[:12]}'


def _over(z, eff=None, axis=None, snr=7.4):
    """The ledger row ``z`` given a fit: its size less the error and axis ratio in beams, at the fitted S/N, as recorded."""
    z.update(size_snr=snr)
    if eff is not None:
        z.update(size_excess=round(eff / z['size_thr'], 6))
    if axis is not None:
        z.update(axis_excess=round(axis / z['axis_thr'], 6))


def test_v_size_limits():
    """The Stokes V size limits judged again (Gregg 2026-12-25, answer 6): in an attempt searched under the superseded product a
    final over the configured limits by its recorded values is removed in the declared words, on adopted, appended and
    once-in-search nights, a restored pulsar row as well; a row within the limits, Stokes I with the same values and an attempt
    searched under the configured product are left alone; a detection the superseded limits removed and the configured ones
    keep is counted as waiting, never added; a row another rule removes keeps that rule's words; a value not
    recorded refuses; without the configuration's list the attempt is refused before any row."""
    from exopipe.phase3.lib.catalog import tests as CT, tests_per_instant as TPI
    import source_localization as LOC
    env = SZ.product_envelope('deep', 'V')
    lim, alim = env.thresholds('V', SZ.band_class(SC), 7.4)
    check('the test values: 1.9 beams and an axis ratio of 2.6 at S/N 7.4 are over the Stokes V limits and within the old ones, '
          '1.6 beams within both', 1.6 < lim < 1.9 < 2.99 and alim < 2.6 < 4.11, (lim, alim))

    def widen(a):
        """Night 2's first final too large, night 3's too elongated, night 4's within the limits -> the first two's pixels."""
        z = {k: first(a, lambda x: x['final'] == 1 and x['date'] == NIGHTS[k]) for k in (1, 2, 3)}
        _over(z[1], eff=1.9)
        _over(z[2], axis=2.6)
        _over(z[3], eff=1.6)
        return {(NIGHTS[k], int(z[k]['pix_x']), int(z[k]['pix_y'])) for k in (1, 2)}

    def removed_before(a):
        """Three detections the search's own size product removed: two within the configured limits (axis ratio at S/N 4, size at
        S/N 7.4), one over them."""
        for y, rule, k in ((3, 'axis-ratio', dict(axis=wide, snr=4.0)), (5, 'gaussfit-size', dict(eff=1.6)),
                           (7, 'gaussfit-size', dict(eff=9.0))):
            _over(a.led(NIGHTS[2], 3, y, veto=rule, size_verdict=rule), **k)
    wide = env.thresholds('V', SZ.band_class(SC), 4.0)[1] - 0.01

    def run_(r):
        lines = []
        CC._deps, CC.cell_base = deps(r), (lambda cell, roots_csv=None, _b=r.base: _b)
        stage_record(r)
        try:
            res = CC.check(r.U, r.man, LABEL, merged=r.merged, out=lambda *a, **k: lines.append(a[0]))
            return True, set(), res, lines
        except SystemExit as e:
            p = os.path.join(r.U, CC.CHECK_REPORT)
            f = {(x['direction'], x['rule'], x['date']) for x in CC._rows(p)} if os.path.exists(p) else set()
            return False, f, str(getattr(e, 'reason', '') or e), lines
    words = {NIGHTS[1]: f'size limit (Stokes V): size less its error 1.900 x beam > {lim:.3f} at fitted S/N 7.40 (Gregg 2026-12-25)',
             NIGHTS[2]: f'size limit (Stokes V): axis ratio 2.600 x beam > {alim:.3f} at fitted S/N 7.40 (Gregg 2026-12-25)'}
    for how in ('searched', 'adopted', 'appended'):
        r = fresh(f'vlim_{how}', stokes=('V', 'I'))
        _superseded(r.att['V'])
        px = widen(r.att['V'])
        for a in r.att.values():
            removed_before(a)
        widen(r.att['I'])                       # Stokes I, the same values under its own product: within its limits
        r.write()
        if how == 'adopted':
            adopt(r)
        elif how == 'appended':
            appended_adopted(r, 'V', [d for d in NIGHTS if d != NIGHTS[1]])
        ok, f, res, lines = run_(r)
        kept, rem, rep = _ja_outputs(r) if ok else ([], [], [])
        pos = {(d,) + r.sky(x, y) for d, x, y in px}
        cr = CT.conformance_record(os.path.join(r.U, 'master_catalog.csv'), merge_copy=r.merged) if ok else (False,)
        pi = (TPI.conform_per_instant(os.path.join(r.U, 'master_catalog.csv'), merge_copy=r.merged, tier='deep') if ok else (False,))
        check(f'the Stokes V limits on an attempt of the superseded product ({how}): the two finals over them removed in the '
              'declared words, the one within them and the same three of Stokes I kept, each decision listed, the counts '
              'printed; the conformant_catalog and per-instant tests pass',
              ok and res['judged_again'] == 2 and res['v_size_limits'] == dict(rows=12, over=2, edge=0, waiting=2)
              and any('WAITING: 2 detection(s) the superseded limits removed' in x for x in lines)
              and {(x['date'], float(x['ra']), float(x['dec'])) for x in rem} == pos and {x['stokes'] for x in rem} == {'V'}
              and {x['date']: x['removal_reason'] for x in rem} == words and len(kept) + 2 == len(r.cat)
              and sorted((x['level'], x['rule'], x['date'], x['cand_id']) for x in rep)
              == sorted(('final', 'size', x['date'], x['cand_id']) for x in rem)
              and {TPI.reason_kind(x['removal_reason'])[0] for x in rem} == {'size limit'}
              and any('judged 12 detection(s) of 1 attempt(s)' in x and '2 over the limits' in x for x in lines)
              and any('and by the Stokes V size limits' in x for x in lines) and cr[0] and pi[0],
              (ok, sorted(f), res, [(x['cand_id'], x['removal_reason']) for x in rem], rep[:4], lines, cr, pi))
        shutil.rmtree(ADOPT, ignore_errors=True)
    r = fresh('vlim_new')
    px = widen(r.att['V'])
    removed_before(r.att['V'])
    r.write()
    ok, f, res, lines = run_(r)
    check('the same values in an attempt searched under the configured product: its own verdict stands, nothing judged again',
          ok and res['judged_again'] == 0 and res['v_size_limits'] == {} and not _ja_outputs(r)[1]
          and not any('size limits' in x for x in lines), (ok, sorted(f), res, lines))

    r = fresh('vlim_edge')                      # within the recorded values' rounding of the limit
    _superseded(r.att['V'])
    _over(first(r.att['V'], lambda x: x['final'] == 1 and x['date'] == NIGHTS[1]), eff=lim - 1e-5)
    r.write()
    ok, f, res, lines = run_(r)
    check("a final within the recorded values' rounding of the limit: judged as recorded (kept) and counted",
          ok and res['v_size_limits'] == dict(rows=12, over=0, edge=1, waiting=0) and not _ja_outputs(r)[1]
          and any('0 over the limits; 1 within' in x for x in lines), (ok, sorted(f), res, lines))

    r = fresh('vlim_table')                     # the table cuts the row too: production's rule comes first
    _superseded(r.att['V'])
    z = first(r.att['V'], lambda x: x['final'] == 1 and x['date'] == NIGHTS[3])
    _over(z, eff=1.9)
    p = r.sky(int(z['pix_x']), int(z['pix_y']))
    r.cutset.add((tblnoise(3),) + p)
    r.notes[p] = PROD_TABLE_NOTE
    r.write()
    adopt(r)
    ok, f, res, lines = run_(r)
    kept, rem, rep = _ja_outputs(r) if ok else ([], [], [])
    check("a final over the limits that the bright-source table removes: removed by the table, in the table's words",
          ok and [x['removal_reason'] for x in rem] == [RR.table_reason(PROD_TABLE_NOTE)] and [x['rule'] for x in rep] == ['table'],
          (ok, sorted(f), res, rem, rep))
    shutil.rmtree(ADOPT, ignore_errors=True)

    for k in ('size_snr', 'size_thr', 'axis_thr'):
        r = fresh(f'vlim_no_{k}')
        _superseded(r.att['V'])
        first(r.att['V'], lambda x: x['final'] == 1 and x['date'] == NIGHTS[1])[k] = ''
        r.write()
        ok, f, res, lines = run_(r)
        check(f'a final without its recorded {k}: refused with it, nothing published',
              not ok and f == {('a', 'size', NIGHTS[1])} and not os.path.exists(os.path.join(r.U, CC.JUDGE_AGAIN_REPORT)),
              (ok, sorted(f), res))

    r = fresh('vlim_waiting_no_value')
    _superseded(r.att['V'])
    removed_before(r.att['V'])
    r.att['V'].ledger[-1]['size_thr'] = ''
    r.write()
    ok, f, res, lines = run_(r)
    check('a detection the superseded limits removed, without its recorded limit: refused, not left out of the count',
          not ok and f == {('record', 'size', NIGHTS[2])}, (ok, sorted(f), res))

    r = fresh('vlim_not_listed')
    _superseded(r.att['V'])
    widen(r.att['V'])
    r.write()
    keep = CFG.search_detect.SIZE_ENVELOPE_V_JUDGED_AGAIN
    try:
        CFG.search_detect.SIZE_ENVELOPE_V_JUDGED_AGAIN = ()
        ok, f, res, lines = run_(r)
    finally:
        CFG.search_detect.SIZE_ENVELOPE_V_JUDGED_AGAIN = keep
    check('an attempt of a product the configuration does not judge again: refused before any row (no report)', not ok and not f,
          (ok, sorted(f), res))

    for eff, want in ((1.9, 1), (1.2, 0)):      # the pulsar stage's restored row (S/N 20 in the catalog; its fit's as given)
        r, px = psr_run(f'vlim_psr_{want}', 0.0)
        a = r.att['V']
        _superseded(a)
        _over(first(a, lambda x: x['date'] == NIGHTS[2] and (int(x['pix_x']), int(x['pix_y'])) == px), eff=eff)
        r.write()
        res = _stage(r, LOC)
        okc, f, cres = _check(r)
        kept, rem, rep = _ja_outputs(r) if okc else ([], [], [])
        cr = CT.conformance_record(os.path.join(r.U, 'master_catalog.csv'), merge_copy=r.merged) if okc else (False,)
        check("the pulsar stage's restored row " + ('over the limits: removed' if want else 'within the limits: kept')
              + '; the conformant_catalog test passes',
              res['restored'] == 1 and okc and [CC.is_restored(x['cand_id']) for x in rem] == [True] * want
              and [(x['level'], x['rule']) for x in rep] == [('catalog', 'size')] * want
              and sum(CC.is_restored(x['cand_id']) for x in kept) == 1 - want and cr[0], (res, okc, sorted(f), cres, rem, rep, cr))


def test_multiples_pool():
    """The detections the singles' bright-source table ALONE removes, judged by the table of sources detected more than once
    (multiples_tables.Pool): those it keeps are written to multiples_table_pool.csv as catalog rows - a row the search's table
    removed (<S>T_ ID) and one the judge-again's removes (its own ID) - with the table that judged them; the catalog, the removed
    rows and the judge-again's report are what they are without the pool. Left out: |S/N| below catalog_fork.SNR_MIN, a row
    the multiples' table cuts or keeps by its pulsar exemption, one another rule removes too, a frame removed today, the size /
    axis rule, a row on a row line and one the pulsar stage has judged. Switched off, nothing is written; a band
    without a table refuses."""
    import source_localization as LOC
    from exopipe.phase3.lib.catalog import multiples_tables as MT
    tabs = lambda r: [z for z in r.att['V'].ledger if z['veto_reason'] == 'table']                      # noqa: E731
    at = lambda r, z: r.sky(int(z['pix_x']), int(z['pix_y']))                                           # noqa: E731

    def build(name):
        r = fresh(name)
        t = tabs(r)
        t[0]['snr'] = 4.99                                              # night 0: below the V minimum of 5
        r.multi.add((tblnoise(1),) + at(r, t[1]))                       # night 1: the multiples' table cuts it too
        r.multi_notes[at(r, t[2])] = 'table-exempt: pulsar'             # night 2: kept only as a pulsar's
        f3 = [z for z in r.att['V'].ledger if z['final'] == 1 and z['date'] == NIGHTS[3]]
        r.cutset.add((tblnoise(3),) + at(r, f3[0]))                     # night 3: a served row the table cuts today
        r.excluded = {NIGHTS[4]}                                        # night 4: its frame excluded since
        t[5].update(axis_excess=1.3, size_verdict='axis-ratio')         # night 5: longer than the size / axis rule allows
        r.write()
        adopt(r)
        return r, t, f3

    r, t, f3 = build('pool_on')
    ok, f, res = run_check(r)
    rows = CC._rows(os.path.join(r.U, MT.POOL)) if ok else []
    kept, rem, rep = _ja_outputs(r) if ok else ([], [], [])
    served = next(c['cand_id'] for c in r.cat if (float(c['ra']), float(c['dec'])) == at(r, f3[0]))
    new = f'VT_{LST}_{NIGHTS[3]}_{SC}_' + f"{int(t[3]['pix_x']):04d}{int(t[3]['pix_y']):04d}"
    check("the pool: of the rows only the singles' table removes, the two the multiples' table keeps - a search's row as VT_, a "
          "served row under its own ID - with the table of their elevation band; the others left out, each for its reason",
          ok and {x['cand_id']: x['pool_source'] for x in rows} == {served: 'judge-again', new: 'search'}
          and {x['multiples_table'] for x in rows} == {f'deep_V-multi_{SC}_el30-90'} and res['multiples_pool'] == 2
          and all(x['singles_note'] and 'detected more than once' in x['conform_note'] for x in rows),
          (ok, sorted(f), res, rows))
    x = next((x for x in rows if x['cand_id'] == new), {})
    check('the pool: a row of the search carries its ledger row (S/N, peak, position of its pixel) in the catalog\'s columns',
          x and (float(x['ra']), float(x['dec'])) == at(r, t[3]) and float(x['snr']) == 7.5 and x['date'] == NIGHTS[3]
          and x['fp_prediction'] and set(kept[0]) <= set(x), x)
    check("the pool judges with the multiples' table of the Stokes only what may join: the rows of nights 0, 4 and 5 never "
          "asked", sum(n for st, _b, n in r.asked if st == 'V-multi') == 4
          and not any(st == 'I-multi' for st, _b, _n in r.asked), r.asked)
    keep = CFG.catalog_grouping.MULTIPLES_TABLES
    try:
        CFG.catalog_grouping.MULTIPLES_TABLES = ()
        r2, _t, _f = build('pool_off')
        ok2, f2, res2 = run_check(r2)
        k2, m2, j2 = _ja_outputs(r2) if ok2 else ([], [], [])
        body = lambda q: [[v for k, v in x.items() if k != 'attempt'] for x in q]                       # noqa: E731
        check("the pool changes nothing of the check's own outputs: the catalog, the removed rows and the judge-again's report "
              'as without it, the served row still removed by the table',
              ok2 and (body(k2), body(m2), body(j2)) == (body(kept), body(rem), body(rep)) and served in {x['cand_id'] for x in rem}
              and not os.path.exists(os.path.join(r2.U, MT.POOL)) and res2['multiples_pool'] == 0, (ok2, sorted(f2), res2))
        open(os.path.join(r2.U, MT.POOL), 'w').write('of an earlier pass\n')
        shutil.copy(r2.merged, os.path.join(r2.U, 'master_catalog.csv'))
        ok2 = run_check(r2)[0]
        check('switched off, the pool of an earlier pass is removed', ok2 and not os.path.exists(os.path.join(r2.U, MT.POOL)), ok2)
    finally:
        CFG.catalog_grouping.MULTIPLES_TABLES = keep
    r, _t, _f = build('pool_missing')
    r.tables.clear()
    CC._deps, CC.cell_base = deps(r), lambda cell, roots_csv=None: r.base
    stage_record(r)
    try:
        why = CC.check(r.U, r.man, LABEL, merged=r.merged, **QUIET)
    except CC.Refused as e:
        why = e.reason
    check("a band without a table for sources detected more than once refuses (it would keep every detection)",
          f'no bright-source table deep_V-multi_{SC}' in str(why) and not os.path.exists(os.path.join(r.U, MT.POOL)), why)

    def limits(name, old, f=lambda t: None):
        """The pool of an attempt of the superseded Stokes V product (``old``) or the configured one: a row of the search over the
        limits by its size (night 0), one by its axis ratio (night 1), one within them (night 2); a served row the table cuts
        today over them (night 3) and one within (night 4)."""
        r = fresh(name)
        if old:
            _superseded(r.att['V'])
        t = tabs(r)
        _over(t[0], eff=1.9); _over(t[1], axis=2.6); _over(t[2], eff=1.6)                               # noqa: E702
        for k, eff in ((3, 1.9), (4, 1.6)):
            z = first(r.att['V'], lambda x: x['final'] == 1 and x['date'] == NIGHTS[k])
            _over(z, eff=eff)
            r.cutset.add((tblnoise(k),) + at(r, z))
        f(t)
        r.write()
        adopt(r)
        return r
    got = {}
    for old in (True, False):
        r = limits(f'pool_vlim_{old}', old)
        ok, f, res = run_check(r)
        rows = CC._rows(os.path.join(r.U, MT.POOL)) if ok else []
        got[old] = (ok, sorted(f), collections.Counter((x['date'], x['pool_source']) for x in rows))
    every = collections.Counter({**{(d, 'search'): 1 for d in NIGHTS}, (NIGHTS[3], 'judge-again'): 1, (NIGHTS[4], 'judge-again'): 1})
    over = collections.Counter({(NIGHTS[0], 'search'): 1, (NIGHTS[1], 'search'): 1, (NIGHTS[3], 'judge-again'): 1})
    check('the pool of an attempt searched under the superseded Stokes V product: the three rows over the limits of 2026-12-25 by '
          'their recorded values are not in it, those within them are; under the configured product its own verdicts stand',
          got[True] == (True, [], every - over) and got[False] == (True, [], every), got)
    r = limits('pool_vlim_no_value', True, lambda t: t[2].update(size_thr=''))
    CC._deps, CC.cell_base = deps(r), lambda cell, roots_csv=None: r.base
    stage_record(r)
    try:
        why = CC.check(r.U, r.man, LABEL, merged=r.merged, **QUIET)
    except CC.Refused as e:
        why = e.reason
    check('a row of the pool without its recorded values refuses, named: the limits cannot judge it',
          'cannot be judged again' in str(why) and f'{LST} {SC} {NIGHTS[2]}' in str(why), why)

    r = _ja_build('pool_line', NIGHTS[0], next(c for c in _ja_cases() if c[0] == 'rowline')[2], True)
    line = [z for z in r.att['V'].ledger if z['date'] == NIGHTS[0] and z['final'] == 1][2:]     # after night 0's two finals
    for z in line:
        r.cutset.add((tblnoise(0),) + at(r, z))                         # the line's finals, under the table too
    ok, f, res = run_check(r)
    rows = CC._rows(os.path.join(r.U, MT.POOL)) if ok else []
    check('the pool: the five served rows of a row line are not in it (the line removes them before the table), the six table rows are',
          ok and res['judged_again'] == len(line) == 5 and len(rows) == len(NIGHTS) and {x['pool_source'] for x in rows} == {'search'},
          (ok, sorted(f), res, [(x['cand_id'], x['pool_source']) for x in rows]))

    r, _px = psr_run('pool_psr', 0.0)       # the pulsar stage gives a table row back: its verdict stands
    r.write()
    st = _stage(r, LOC)
    ok, f, res = _check(r)
    rows = CC._rows(os.path.join(r.U, MT.POOL)) if ok else []
    back = [x for x in CC._rows(os.path.join(r.U, 'master_catalog.csv')) if CC.is_restored(x['cand_id'])] if ok else []
    check('the pool: a table row the pulsar stage restored is in the catalog, not in the pool, and is not judged again',
          ok and st['restored'] == 1 and len(back) == 1 and rows
          and sum(n for st_, _b, n in r.asked if st_ == 'V-multi') == len(rows)
          and not {(x['date'], x['ra'], x['dec']) for x in back} & {(x['date'], x['ra'], x['dec']) for x in rows},
          (st, ok, sorted(f), back, len(rows)))
    shutil.rmtree(ADOPT, ignore_errors=True)


def _served_dir(d, cat=(), removed=(), selected=None, sources=(), drop=()):
    """A served deep run at ``d``: master_catalog.csv (the cand_ids ``cat``), master_catalog_removed.csv (``removed``:
    (cand_id, removal_reason)), selected_<key>.csv ({key: cand_ids}) and the members / survivors files of ``sources``
    [(directory, band, source_id, cand_id, its survivor's identity_id or None)] - each required directory holding a
    file pair at least; the paths in ``drop`` (relative) removed."""
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    wcsv(os.path.join(d, 'master_catalog.csv'), ['cand_id', 'lst', 'snr'],
         [dict(cand_id=c, lst=LST, snr=6) for c in cat])
    wcsv(os.path.join(d, 'master_catalog_removed.csv'), ['cand_id', 'lst', 'removal_reason'],
         [dict(cand_id=c, lst=LST, removal_reason=w) for c, w in removed])
    for k, cs in dict({'all': []}, **(selected or {})).items():
        wcsv(os.path.join(d, f'selected_{k}.csv'), ['cand_id', 'snr'], [dict(cand_id=c, snr=6) for c in cs])
    files = collections.defaultdict(lambda: ([], []))
    for sub in ('source_catalogs_V', 'source_catalogs_I'):
        files[(sub, 'Full')]
    for sub, band, sid, c, ident in sources:
        m, s = files[(sub, band)]
        m.append(dict(source_id=sid, band=band, cand_id=c, det_ra=1.0))
        if ident is not None:
            s.append(dict(rank=len(s) + 1, source_id=sid, identity_id=ident, identity_bands=band))
    for (sub, band), (m, s) in files.items():
        os.makedirs(os.path.join(d, sub), exist_ok=True)
        wcsv(os.path.join(d, sub, f'{band}_source_members.csv'), ['source_id', 'band', 'cand_id', 'det_ra'], m)
        wcsv(os.path.join(d, sub, f'{band}_sources_survivors.csv'),
             ['rank', 'source_id', 'identity_id', 'identity_bands'], s)
    for p in drop:
        p = os.path.join(d, p)
        shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    return d


def _refusal(fn):
    """The words of ``fn``'s refusal (SystemExit; a Refused's reason), or None when it returns."""
    try:
        fn()
        return None
    except SystemExit as e:
        return getattr(e, 'reason', None) or str(e)


def test_served_state():
    """Option B's removal list carries each removal's SERVED STATE (OPTB_CATALOG_PLAN 2b, item 4 T3): served_state
    reads, per row, its place in the served run (its catalog, its removed rows with their reasons, both, or neither),
    the selections holding it, the sources it is a member of (the main V / I catalogs and the multi views) and those
    that survive (with their identity); a served run missing a required file is refused, the multi views and the
    other selections are optional; with_served gives a line with no row the served run alone, and none (with the
    words why) when there is no served run; served_run names the version a deep run's pointer serves only for its
    work directory; the chain's command-line argument and its report check."""
    from exopipe.phase3.lib.serve import versions as V
    d = os.path.join(T, 'served', 'one')
    src = [('source_catalogs_V', 'Full', 'S1', 'A', 'ID1'), ('source_catalogs_V', '23MHz', 'S2', 'A', None),
           ('views/source_catalogs_V_multi', 'Red', 'S9', 'A', 'ID9'), ('source_catalogs_I', 'Full', 'S3', 'D', None),
           ('source_catalogs_I', 'Full', 'S4', 'X', 'ID4'), ('source_catalogs_V_fsb', '23MHz', 'F1', 'A', 'IDF1'),
           ('source_catalogs_V_fwb', 'Red', 'F3', 'B', 'IDF3'), ('source_catalogs_I_fwb', 'Blue', 'F2', 'D', None)]
    sel = {'all': ['A', 'D', 'X'], 'V_sb': ['A'], 'I_wb': ['D']}
    rem = [('B', 'r1'), ('C', 'r2'), ('C', 'r3')]
    _served_dir(d, ['A', 'B', 'D', 'X'], rem, sel, src)
    st = CC.served_state(d, ['A', 'B', 'C', 'D', 'E'])
    e = dict(served_removal_reason='', served_selected='', served_sources='', served_survivors='')
    want = {'A': dict(e, served_row='catalog', served_selected='all;V_sb',
                      served_sources='V/23MHz:S2;V/Full:S1;V_fsb/23MHz:F1;V_multi/Red:S9',
                      served_survivors='V/Full:S1=ID1;V_fsb/23MHz:F1=IDF1;V_multi/Red:S9=ID9'),
            'B': dict(e, served_row='catalog+removed', served_removal_reason='r1', served_sources='V_fwb/Red:F3',
                      served_survivors='V_fwb/Red:F3=IDF3'),
            'C': dict(e, served_row='removed', served_removal_reason='r2 | r3'),
            'D': dict(e, served_row='catalog', served_selected='all;I_wb', served_sources='I/Full:S3;I_fwb/Blue:F2'),
            'E': dict(e, served_row='absent')}
    check("served state: each row's place in the served run (catalog / removed with its reasons / both / absent), its "
          "selections, its sources (V, I, the multi views and the forced sets the served pages show: V_fsb, V_fwb, "
          "I_fwb here) and the surviving ones with their identity; only the rows asked for", st == want, st)
    rows = [dict(level='final', rule='table', cand_id='A'), dict(level='frame', rule='excluded', cand_id='')]
    got = CC.with_served(rows, d)
    check("with_served: a row's line carries its served state and the served run, a frame line with no row the served "
          "run alone", got == [dict(rows[0], served_run=d, **want['A']),
                               dict(rows[1], served_run=d, served_row='', **e)], got)
    got = CC.with_served(rows, None, 'a scratch pass')
    check("with_served with no served run: served_run 'none (<why>)', the other columns empty",
          [x['served_run'] for x in got] == ['none (a scratch pass)'] * 2
          and all(x[k] == '' for x in got for k in CC.SERVED_COLS[1:]) and got[0]['rule'] == 'table', got)
    bad = os.path.join(T, 'served', 'bad')
    _served_dir(bad, ['A'], [], {}, [], drop=['selected_all.csv'])
    check("with_served: no lines - the served run is not read (a broken one is not refused)",
          CC.with_served([], bad) == [], CC.with_served([], bad))
    check("with_served: a frame line alone still reads (and checks) the served run",
          _refusal(lambda: CC.with_served(rows[1:], bad)) is not None)
    _served_dir(bad, ['A'], [], {}, [], drop=['views'] if os.path.isdir(os.path.join(bad, 'views')) else [])
    check("served state: no multi views and only selected_all.csv - not refused (optional)",
          CC.served_state(bad, ['A'])['A']['served_row'] == 'catalog')
    for name, drop, extra, word in (
            ('no master_catalog.csv', ['master_catalog.csv'], None, 'master_catalog.csv'),
            ('no master_catalog_removed.csv', ['master_catalog_removed.csv'], None, 'master_catalog_removed.csv'),
            ('no selected_all.csv', ['selected_all.csv'], None, 'selected_all.csv'),
            ('no members file in source_catalogs_I', ['source_catalogs_I/Full_source_members.csv',
                                                      'source_catalogs_I/Full_sources_survivors.csv'], None,
             'source_catalogs_I'),
            ('a members file without its survivors file', ['source_catalogs_V/Full_sources_survivors.csv'], None,
             'Full_sources_survivors.csv'),
            ('a view members file without its survivors file',
             ['views/source_catalogs_V_multi/Red_sources_survivors.csv'], None, 'Red_sources_survivors.csv'),
            ('a members file without the cand_id column', [], ('source_catalogs_V/Full_source_members.csv',
                                                              ['source_id', 'band']), 'cand_id'),
            ('a survivors file without identity_id', [], ('source_catalogs_V/Full_sources_survivors.csv',
                                                         ['source_id', 'rank']), 'identity_id'),
            ('a removed file without removal_reason', [], ('master_catalog_removed.csv', ['cand_id']),
             'removal_reason')):
        _served_dir(bad, ['A', 'B', 'D'], rem, sel, src, drop=drop)
        if extra:
            wcsv(os.path.join(bad, extra[0]), extra[1], [])
        why = _refusal(lambda: CC.served_state(bad, ['A']))
        check(f"served state: a served run with {name} is refused, naming it", why is not None and word in why, why)

    # a band without a served source of the Stokes: its view holds no survivors file, the union no row of the Stokes
    _served_dir(bad, ['A', 'B', 'D'], rem, sel, src, drop=['source_catalogs_V/23MHz_sources_survivors.csv'])
    os.makedirs(os.path.join(bad, 'source_catalogs'))
    union = os.path.join(bad, 'source_catalogs', '23MHz_sources_survivors.csv')
    got = []
    for of in ('I', 'V'):
        wcsv(union, ['source_id', 'identity_id', 'stokes'], [dict(source_id='S2', identity_id='ID2', stokes=of)])
        got.append(_refusal(lambda: got.append(CC.served_state(bad, ['A'])['A']['served_sources'])))
    check("served state: a view without the survivors file of a band whose union has no row of the Stokes - read, no "
          "survivor; with a row of the Stokes there - refused",
          got[:2] == [want['A']['served_sources'], None] and '23MHz_sources_survivors.csv' in (got[2] or ''), got)

    # served_run: the version the deep run's pointer serves, for its work directory only
    tr = os.path.join(T, 'served', 'transients')
    R = os.path.join(tr, f'Run_{LABEL}' + V._suffix())
    vrun = os.path.join(R, '20301231T000000Z', f'Run_{LABEL}')
    os.makedirs(vrun)
    os.makedirs(os.path.join(R, V.WORK, f'Run_{LABEL}'))
    os.symlink(os.path.relpath(vrun, tr), os.path.join(tr, f'Run_{LABEL}'))
    cfg = types.SimpleNamespace(paths=types.SimpleNamespace(TRANSIENTS_ROOT=tr))
    ptr = os.path.join(tr, f'Run_{LABEL}')
    work = os.path.join(R, V.WORK, f'Run_{LABEL}')
    got = [CC.served_run(u, LABEL, cfg) for u in (work, ptr, vrun, os.path.join(T, 'served', 'one'))]
    check("served_run: the pointer's work directory -> the served version's run; the pointer itself, the version, "
          "another directory -> none, naming the work directory",
          got[0] == (V.served(ptr).run, None) and os.path.realpath(got[0][0]) == os.path.realpath(vrun)
          and all(g[0] is None and 'is not the work directory' in g[1] for g in got[1:]), got)
    night = os.path.join(work, '_nights', '10h', '2030-12-12')
    os.makedirs(night)
    got = [CC.served_run(u, LABEL, cfg) for u in (night, os.path.dirname(night), os.path.join(vrun, '_nights', '10h', '2030-12-12'))]
    check("served_run: the directory of a night appended to the work directory -> the served version's run; not another "
          "directory there or a night under a version", got[0] == (V.served(ptr).run, None)
          and all(g[0] is None and 'is not the work directory' in g[1] for g in got[1:]), got)
    legacy_dir = os.path.join(T, 'served', 'legacy_real', f'Run_{LABEL}')
    os.makedirs(legacy_dir)
    tr2 = os.path.join(T, 'served', 'transients2')
    os.makedirs(tr2)
    os.symlink(legacy_dir, os.path.join(tr2, f'Run_{LABEL}'))
    cfg2 = types.SimpleNamespace(paths=types.SimpleNamespace(TRANSIENTS_ROOT=tr2))
    got = [CC.served_run(u, LABEL, cfg2) for u in (os.path.join(tr2, f'Run_{LABEL}'), legacy_dir, work)]
    check("served_run: a legacy run (a link to a directory, not a pointer) written in place, through its link or its "
          "real directory -> none ('not a versioned run'); another directory -> none ('not the served deep run')",
          all(g[0] is None and 'is not a versioned run' in g[1] for g in got[:2]) and got[2][0] is None
          and 'is not the served deep run' in got[2][1], got)
    got = CC.served_run(work, 'OTHER', cfg)
    check("served_run: no run of the label at TRANSIENTS_ROOT -> none", got[0] is None
          and 'is not the served deep run' in got[1], got)
    ur = [CC.unserved_refusal(LABEL, 'a scratch pass', cfg), CC.unserved_refusal(LABEL, 'x', cfg2),
          CC.unserved_refusal('OTHER', 'x', cfg)]
    check("unserved_refusal: a versioned deep run (a pointer) refuses a pass with no served version, naming the run, "
          "its work directory and why; a legacy run or no run of the label -> None (none accepted before the convert)",
          ur[0] and 'is a versioned run' in ur[0] and ptr in ur[0] and work in ur[0] and 'a scratch pass' in ur[0]
          and ur[1] is None and ur[2] is None, ur)

    sa = [CC.served_arg('none: a scratch pass'), CC.served_arg(d)]
    check("the check's served argument: 'none: <why>' -> (None, why); an absolute directory -> it",
          sa == [(None, 'a scratch pass'), (d, None)], sa)
    rel = os.path.relpath(d)                # the served run itself, named relative to the working directory
    for a in ('relative/dir', rel, os.path.join(T, 'served', 'nowhere'), '', 'none'):
        check(f"the check's served argument {a!r} is refused", os.path.isdir(rel) and not os.path.isabs(rel)
              and _refusal(lambda: CC.served_arg(a)) is not None)
    jp = os.path.join(T, 'served', 'report.csv')
    wcsv(jp, CC.JUDGE_AGAIN_COLS, [dict(cand_id='A', served_run=d), dict(cand_id='', served_run=d)])
    w1 = CC.served_mismatch(jp, d)
    w2 = CC.served_mismatch(jp, 'none (x)')
    wcsv(jp, CC.JUDGE_AGAIN_COLS, [])
    w3 = CC.served_mismatch(jp, d)
    wcsv(jp, CC.JUDGE_AGAIN_COLS[:-len(CC.SERVED_COLS)], [dict(cand_id='A')])
    w4 = CC.served_mismatch(jp, d)
    wcsv(jp, CC.JUDGE_AGAIN_COLS, [dict(cand_id='A', served_run=d),
                                   dict(level='frame', cand_id='', served_run='none (another run)')])
    w5 = CC.served_mismatch(jp, d)
    check("the chain's report check: every line of the served run held -> none; another run (a frame line's too), or "
          "no served_run column -> the words why; a header alone -> none",
          w1 is None and w2 and d in w2 and w3 is None and w4 and 'None' in w4 and w5 and 'another run' in w5,
          (w1, w2, w3, w4, w5))


def test_judge_again_served():
    """The check writes each judge-again line's served state (OPTB_CATALOG_PLAN 2b, item 4 T3) from the served run it is
    given: the row line's five removals on an adopted night, each with its place in the served run, its selections,
    sources and survivors, the summary naming the served run; a served run the check cannot read refuses before any
    output (the earlier pass's report removed, the catalog files untouched); none is accepted while the deep run of the
    label is not a versioned run, refused (before any output) once it is; nothing judged again does not read it."""
    case = next(c for c in _ja_cases() if c[0] == 'rowline')
    r = _ja_build('jas_rowline', case[1], case[2], True)
    ok, f, res = run_check(r)
    ids = sorted(x['cand_id'] for x in _ja_outputs(r)[2] if x['cand_id']) if ok else []
    check("served state (setup): the row line's judge-again removes 5 rows", ok and len(ids) == 5, (ok, f, res, ids))
    if len(ids) != 5:
        return
    others = [x['cand_id'] for x in r.cat if x['cand_id'] not in ids]
    d = _served_dir(os.path.join(T, 'served', 'jas'), others[:3] + [ids[0], ids[1], ids[4]],
                    [(ids[2], 'served reason'), (others[3], 'x')],
                    {'all': [ids[0], ids[1]] + others[:2], 'V_sb': [ids[0]]},
                    [('source_catalogs_V', 'Full', 'S1', ids[0], 'ID1'),
                     ('views/source_catalogs_V_multi', 'Red', 'S9', ids[1], None),
                     ('source_catalogs_I', 'Full', 'S3', ids[4], None),
                     ('source_catalogs_V', 'Full', 'S5', others[0], 'ID5')])
    shutil.copy(r.merged, os.path.join(r.U, 'master_catalog.csv'))
    import contextlib
    import io
    argv = ['check', r.U, r.man, LABEL, r.merged, os.path.join(r.U, CC.PULSAR_RECORD),
            os.path.join(r.U, CC.PULSAR_REMOVED)]
    buf = io.StringIO()
    try:                                # the chain's command line: the served run as the 8th argument
        with contextlib.redirect_stdout(buf):
            CC.main(argv + [d])
        ok, res = True, None
    except SystemExit as e:
        ok, res = False, getattr(e, 'reason', str(e))
    lines = [x for x in buf.getvalue().splitlines() if x.startswith('conform check:')]
    rep = _ja_outputs(r)[2] if ok else []
    e = dict(served_removal_reason='', served_selected='', served_sources='', served_survivors='')
    want = {ids[0]: dict(e, served_row='catalog', served_selected='all;V_sb', served_sources='V/Full:S1',
                         served_survivors='V/Full:S1=ID1'),
            ids[1]: dict(e, served_row='catalog', served_selected='all', served_sources='V_multi/Red:S9'),
            ids[2]: dict(e, served_row='removed', served_removal_reason='served reason'),
            ids[3]: dict(e, served_row='absent'),
            ids[4]: dict(e, served_row='catalog', served_sources='I/Full:S3')}
    got = {x['cand_id']: {k: x[k] for k in CC.SERVED_COLS[1:]} for x in rep}
    check("served state in the check (its command line, the 8th argument): each judge-again line carries its row's "
          "served state from the served run given, and that run; the summary names it",
          ok and got == want and {x['served_run'] for x in rep} == {d}
          and f'their served state from {d}' in (lines[-1] if lines else '')
          and CC.served_mismatch(os.path.join(r.U, CC.JUDGE_AGAIN_REPORT), d) is None, (ok, res, got, lines[-1:]))
    shutil.copy(r.merged, os.path.join(r.U, 'master_catalog.csv'))
    with contextlib.redirect_stdout(io.StringIO()):
        CC.main(argv)                   # the 7-argument command line: none, not given
    rep = _ja_outputs(r)[2]
    shutil.copy(r.merged, os.path.join(r.U, 'master_catalog.csv'))
    res = CC.check(r.U, r.man, LABEL, merged=r.merged, served=d, **QUIET)
    check("served state in the check: the 7-argument command line - every line 'none (not given)', the columns empty; "
          "the check's result names the served run it was given",
          len(rep) == 5 and {x['served_run'] for x in rep} == {'none (not given)'}
          and all(x[k] == '' for x in rep for k in CC.SERVED_COLS[1:]) and res['served_run'] == d, (rep[:2], res))
    bad = _served_dir(os.path.join(T, 'served', 'jas_bad'), others[:3], [], {}, [], drop=['selected_all.csv'])
    shutil.copy(r.merged, os.path.join(r.U, 'master_catalog.csv'))
    before = {n: open(os.path.join(r.U, n), 'rb').read() for n in ('master_catalog.csv', 'master_catalog_removed.csv',
                                                                    'master_catalog_asrun.csv')}
    why = _refusal(lambda: CC.check(r.U, r.man, LABEL, merged=r.merged, served=bad, **QUIET))
    after = {n: open(os.path.join(r.U, n), 'rb').read() for n in before}
    check("served state in the check: a served run it cannot read refuses before any output - the catalog files "
          "untouched, the earlier pass's judge-again report removed", why and 'selected_all.csv' in why
          and after == before and not os.path.exists(os.path.join(r.U, CC.JUDGE_AGAIN_REPORT)), (why, before == after))
    # 'none' is accepted only while the deep run is not a versioned run (before the convert): the check's command line
    # with a legacy run of the label at TRANSIENTS_ROOT passes; with a versioned one (a pointer) it refuses before any
    # output, given none or not given, and passes given the served run
    from exopipe.phase3.lib.serve import versions as V
    trv, trl = os.path.join(T, 'served', 'tr_versioned'), os.path.join(T, 'served', 'tr_legacy')
    vrun = os.path.join(trv, f'Run_{LABEL}' + V._suffix(), '20301231T000000Z', f'Run_{LABEL}')
    os.makedirs(vrun)
    os.symlink(os.path.relpath(vrun, trv), os.path.join(trv, f'Run_{LABEL}'))
    os.makedirs(os.path.join(trl, 'legacy_real'))
    os.symlink(os.path.join(trl, 'legacy_real'), os.path.join(trl, f'Run_{LABEL}'))
    keep_tr = CFG.paths.TRANSIENTS_ROOT
    out = {}
    try:
        for name, tr_, extra in (('legacy', trl, []), ('versioned', trv, []),
                                 ('versioned none', trv, ['none: scratch']), ('versioned served', trv, [d])):
            CFG.paths.TRANSIENTS_ROOT = tr_            # the attribute: no override recorded
            shutil.copy(r.merged, os.path.join(r.U, 'master_catalog.csv'))
            with contextlib.redirect_stdout(io.StringIO()):
                CC.main(argv + [d])                    # an earlier pass's report
            shutil.copy(r.merged, os.path.join(r.U, 'master_catalog.csv'))
            before = {n: open(os.path.join(r.U, n), 'rb').read() for n in ('master_catalog.csv',
                                                                            'master_catalog_removed.csv')}
            with contextlib.redirect_stdout(io.StringIO()):
                why = _refusal(lambda: CC.main(argv + extra))
            after = {n: open(os.path.join(r.U, n), 'rb').read() for n in before}
            jp_ = os.path.join(r.U, CC.JUDGE_AGAIN_REPORT)
            out[name] = (why, after == before, {x['served_run'] for x in _ja_outputs(r)[2]} if os.path.exists(jp_)
                         else None)
    finally:
        CFG.paths.TRANSIENTS_ROOT = keep_tr
    ptr = os.path.join(trv, f'Run_{LABEL}')
    check("served state in the check: a legacy deep run (not versioned) - none accepted ('none (not given)' on each "
          "line)", out['legacy'][0] is None and out['legacy'][2] == {'none (not given)'}, out['legacy'])
    check("served state in the check: a versioned deep run - a pass with no served version (none given, or not given) "
          "refuses before any output, naming the run (the catalog files untouched, the earlier report removed); the "
          "served run given passes", all(out[k][0] and 'is a versioned run' in out[k][0] and ptr in out[k][0]
                                         and out[k][1] and out[k][2] is None for k in ('versioned', 'versioned none'))
          and 'scratch' in out['versioned none'][0] and out['versioned served'][0] is None
          and out['versioned served'][2] == {d}, out)
    r = _ja_build('jas_clean', NIGHTS[2], None, True)    # an adopted run, nothing judged again
    ok, f, res = run_check(r)
    shutil.copy(r.merged, os.path.join(r.U, 'master_catalog.csv'))
    got = []
    why = _refusal(lambda: got.append(CC.check(r.U, r.man, LABEL, merged=r.merged, served=bad, **QUIET)))
    rep = _ja_outputs(r)[2]
    check("served state in the check: nothing judged again - the served run is not read (a broken one passes), a "
          "header-only report; with no served run the result says none and why", ok and why is None and rep == []
          and res['served_run'] == 'none (no served run given)' and got and got[0]['served_run'] == bad
          and open(os.path.join(r.U, CC.JUDGE_AGAIN_REPORT)).readline().strip().split(',') == CC.JUDGE_AGAIN_COLS,
          (ok, f, why, rep))
    shutil.rmtree(ADOPT)                     # no overlay left for a later test's attempt of the same name


# production's pulsar cut note form (parent_curve_table.removals)
PSR_CUT_NOTE = (f'[el50-90] table: parent S=40 at 0.50 bw < 1.00 (bin 25-50); xm pulsars_atnf:{PSR} NOT exempting '
                f'(only pulsars exempt, Gregg 2026-09-28); ATNF pulsar {PSR} within 1 beam NOT exempting: a '
                f'triggering parent is not the pulsar (1.7 x the 3.034-sigma radius; Gregg 2026-09-28)')


def psr_run_adopted(name, offset_deg, how='adopted'):
    """psr_run's group with its night-3 detection a FINAL production's search kept (a catalog row, no 'table' ledger
    row) that today's table cuts (its decision cut, the check's table cuts it); ``how``: 'adopted' (archived with its
    overlay), 'appended' (night 3 appended to an adopted attempt) or 'searched' (once-in-search)."""
    r = fresh(name)
    a = r.att['V']
    x, y = r.pixels(NIGHTS[1], 55, 90, 1, avoid=r.used())[0]
    ra, dec = r.sky(x, y)
    for d, c_ in ((NIGHTS[1], 0), (NIGHTS[2], 1), (NIGHTS[3], 0)):
        note = f'[el50-90] table-exempt: ATNF pulsar {PSR} is the parent' if not c_ else PSR_CUT_NOTE
        a.led(d, x, y, final=1, snr=20.0)
        if c_:
            r.cutset.add((tblnoise(NIGHTS.index(d)), ra, dec))
        a.tpd.append(dict(lst=LST, scope=SC, stokes='V', date=d, ra=ra, dec=dec, pix_x=x, pix_y=y, cut=c_, note=note))
    r.notes = {(ra, dec): PSR_CUT_NOTE}     # the check's table: the night-3 frame cuts it (its cutset), the others keep
    r.psr = {PSR: (ra, dec + offset_deg)}
    r.write()
    if how == 'adopted':
        adopt(r)
    elif how == 'appended':
        appended_adopted(r, 'V', [d for d in NIGHTS if d != NIGHTS[2]])
    return r, (x, y)


def test_pulsar_stage_adopted_in_place():
    """Option B: an adopted night's final that today's table cuts (no 'table' ledger row) joins the pulsar groups in
    place (conform_check.pulsars): a consistent group keeps it ('kept' in pulsar_stage.csv; the check makes no table
    finding and gives it the stage's words), an inconsistent one leaves it to the judge-again (removed by the table);
    under the once-in-search rules or on an appended night the decision does not join and is refused."""
    from exopipe.phase3.lib.catalog import tests as CT, tests_per_instant as TPI
    import source_localization as LOC
    for name, off, want in (('psr_inplace_cons', 0.0, 'consistent'), ('psr_inplace_incons', 1.0, 'inconsistent')):
        r, px = psr_run_adopted(name, off)
        n0 = len(r.cat)
        res = _stage(r, LOC)
        rec = CC._rows(os.path.join(r.U, CC.PULSAR_RECORD))
        cat = CC._rows(os.path.join(r.U, 'master_catalog.csv'))
        pt = CT.pulsar_stage_record(os.path.join(r.U, 'master_catalog.csv'), merge_copy=r.merged)
        if want == 'consistent':
            ok = (res['judged_in_place'] == 1 and res['kept_in_place'] == 1 and res['restored'] == res['removed'] == 0
                  and [(x['action'], x['date'], x['pix_x'], x['pix_y']) for x in rec]
                  == [('kept', NIGHTS[2], str(px[0]), str(px[1]))]
                  and 'pulsar-consistent' in rec[0]['words'] and len(cat) == n0)
        else:
            ok = res['judged_in_place'] == 1 and res['kept_in_place'] == 0 and rec == [] and len(cat) == n0
        check(f"pulsar stage, an adopted night's final that today's table cuts ({want} group): joined in place - "
              + ("recorded 'kept'" if want == 'consistent' else 'no record') + ', the catalog unchanged'
              + '; the pulsar_catalog content test passes', ok and pt[0], (res, rec, pt))
        okc, f, cres = _check(r)
        kept, rem, rep = _ja_outputs(r) if okc else ([], [], [])
        row3 = [x for x in kept if x['date'] == NIGHTS[2] and (float(x['ra']), float(x['dec'])) == r.sky(*px)]
        if want == 'consistent':
            ok = okc and not rem and rep == [] and len(row3) == 1 and row3[0]['conform_note'] == rec[0]['words']
        else:
            ok = (okc and [(x['date'], x['removal_reason']) for x in rem] == [(NIGHTS[2], RR.table_reason(
                r.notes[r.sky(*px)]))] and [(x['level'], x['rule'], x['date']) for x in rep] == [('final', 'table',
                                                                                                    NIGHTS[2])])
        cr = CT.conformance_record(os.path.join(r.U, 'master_catalog.csv'), merge_copy=r.merged) if okc else (False,)
        pi = (TPI.conform_per_instant(os.path.join(r.U, 'master_catalog.csv'), merge_copy=r.merged, tier='deep')
              if okc else (False,))
        check(f"the check on it ({want}): " + ("passes, no table finding, nothing removed, the row's conform_note the "
              "stage's words" if want == 'consistent' else "passes, the judge-again removes it by the table in "
              "production's words") + '; the conformant_catalog and per-instant tests pass', ok and cr[0] and pi[0],
              (okc, sorted(f), cres, [(x['cand_id'], x['removal_reason']) for x in rem], rep, cr, pi))
        shutil.rmtree(ADOPT)
    for how in ('searched', 'appended', 'no final'):
        r, px = psr_run_adopted(f'psr_inplace_{how.replace(" ", "")}', 0.0, 'searched' if how == 'no final' else how)
        if how == 'no final':               # adopted, the catalog row there, but no final at the pixel in the ledger
            z = first(r.att['V'], lambda x: x['date'] == NIGHTS[2] and (int(x['pix_x']), int(x['pix_y'])) == px)
            z['final'] = 0
            r.att['V'].write()              # the attempt's records alone: the catalog row stays
            adopt(r)
        try:
            _stage(r, LOC)
            why = None
        except CC.Refused as e:
            why = e.reason
        where = {'searched': 'under the once-in-search rules', 'appended': 'on a night appended to an adopted attempt',
                 'no final': 'on an adopted night with its catalog row but no final at the pixel'}[how]
        check(f"pulsar stage: the same decision {where} does not join in place - refused, no 'table' ledger row",
              bool(why) and "no 'table' ledger row" in why and NIGHTS[2] in why, why)
    shutil.rmtree(ADOPT, ignore_errors=True)


def test_conformant_floor_at_the_recorded_function():
    """The conformant_catalog content test (lib/catalog/tests.conformance_record) judges the deep floor with the function the
    stage recorded (stage.json elev_function, which deep_chain writes as catalog_conform.DEEP_ELEV_FUNCTION in check mode; no
    record = the formula, every stage before 2026-12-19): a conformant row below 25 deg by the formula and above it exactly
    (the T3 position of tests/test_elevation_exact.py) passes under 'exact-altaz' and fails under 'formula' or no record; a
    row below exactly and above by the formula, the reverse. R-GREGG-20261219-ELEVATION-EXACT-ON-SERVED-AND-DOC-UPDATE-APPROVED."""
    from exopipe.phase3.core import exclusions
    from exopipe.phase3.lib.catalog import tests as CT
    ex = exclusions.for_tier('deep')
    cases = (('formula below, exact above', 337.0458174937502, 53.86702193440409, '2025-01-17',
              ('2025-01-17T04:37:00', '2025-01-17T05:37:00.000'), {'exact-altaz': True, 'formula': False, None: False}),
             ('exact below, formula above', 227.16339993972792, 35.70933014679157, '2025-01-18',
              ('2025-01-18T09:05:00', '2025-01-18T10:05:00.000'), {'exact-altaz': False, 'formula': True, None: True}))
    cols = ['cand_id', 'lst', 'date', 'band', 'stokes', 'ra', 'dec', 'peak_ra', 'peak_dec', 'fp_prediction']
    for what, ra, dec, night, ft, want in cases:
        band = next(b for b in ('41MHz', '46MHz', '50MHz', '55MHz', '59MHz') if not ex.is_excluded('05h', b, night))
        row = dict(cand_id=f'ID_05h_{night}_{band}_0001', lst='05h', date=night, band=band, stokes='I', ra=ra, dec=dec,
                   peak_ra='', peak_dec='', fp_prediction='')
        for fn, passes in want.items():
            d = os.path.join(T, 'conformant_floor', f'{night}_{fn}')
            os.makedirs(d, exist_ok=True)
            wcsv(os.path.join(d, 'master_catalog.csv'), cols, [row])
            wcsv(os.path.join(d, 'master_catalog_asrun.csv'), cols, [row])
            wcsv(os.path.join(d, 'master_catalog_removed.csv'), cols + ['removal_reason'], [])
            wcsv(os.path.join(d, 'frame_times.csv'), ['stokes', 'lst', 'band', 'date', 'date_obs', 'date_end'],
                 [dict(stokes='I', lst='05h', band=band, date=night, date_obs=ft[0], date_end=ft[1])])
            stage = dict(elev_epoch='frame-mid', **({'elev_function': fn} if fn else {}))
            with open(os.path.join(d, 'stage.json'), 'w') as fh:
                json.dump(stage, fh)
            cr = CT.conformance_record(os.path.join(d, 'master_catalog.csv'))
            check(f"conformant_catalog at the recorded function: {what}, stage.json elev_function {fn!r}: "
                  f"{'passes' if passes else 'fails (below the deep floor)'}",
                  cr[0] == passes and (passes or 'below the deep floor' in str(cr[2])), cr)


def test_pulsar_undecided():
    """An adopted night's final whose table note names a pulsar today, with no recorded table decision in its overlay - one
    the overlay's prefilter put below its elevation floor (an overlay prefiltered with the formula; reproduction.json
    pulsar_decisions.prefiltered) and today's floor keeps (design 2026-12-19, section 3) - REFUSES the check (a 'record'
    finding 'pulsar' naming the prefilter's reason): the pulsar stage never judged it, and the table alone does not decide it
    (before, the judge-again removed it by the table). The same final with its recorded decision: no such finding
    (test_pulsar_stage_adopted_in_place)."""
    import source_localization as LOC
    for name, pre in (('psr_undecided_elev', 'elevation'), ('psr_undecided_none', None)):
        r, px = psr_run_adopted(name, 0.0)
        a = r.att['V']
        ov = os.path.join(ADOPT, os.path.basename(a.A))
        tp = os.path.join(ov, 'transients', f'Run_{LABEL}', RR.TABLE_PULSAR)
        rows = [x for x in CC._rows(tp) if x['date'] != NIGHTS[2]]
        wcsv(tp, RR.TABLE_PULSAR_COLS, rows)
        rep = {'comparisons': 'test fixture', 'pulsar_decisions': {'prefiltered': [[NIGHTS[2], px[0], px[1], pre]] if pre else []}}
        with open(os.path.join(ov, RR.REPRODUCTION_RECORD), 'w') as fh:
            json.dump(rep, fh)
        seal(ov, a.A, {'V': list(NIGHTS)})
        _stage(r, LOC)
        okc, f, _res = _check(r)
        words = [x['words'] for x in CC._rows(os.path.join(r.U, CC.CHECK_REPORT))
                 if (x['direction'], x['rule']) == ('record', 'pulsar')] if not okc else []
        want = f"prefiltered as {pre!r}" if pre else 'not prefiltered'
        check(f"the check: an adopted night's final with a pulsar table note and no recorded decision ({want}) - refused, "
              f"a 'record' finding 'pulsar' at its night and pixel naming the prefilter",
              not okc and len(words) == 1 and want in words[0] and 'never judged it' in words[0]
              and 'DEEP_ELEV_FUNCTION' in words[0], (okc, sorted(f), words))
        shutil.rmtree(ADOPT, ignore_errors=True)


def test_chain_pieces():
    from exopipe.phase3.lib.catalog import deep_chain as D
    d = os.path.join(T, 'merged')
    os.makedirs(d, exist_ok=True)
    man = os.path.join(d, 'harvest_manifest.csv')
    wcsv(man, ['cell', 'stokes', 'node', 'att', 'dir', 'harvested', 'label', 'patched', 'patched_from'],
         [dict(cell=c_, stokes=s_, node='x', att='a', dir=f'/x/{c_}_{s_}', harvested=1, label=LABEL)
          for c_ in ('05h_23MHz', '06h_Red') for s_ in ('V', 'I')])

    class U:
        def __init__(self):
            self.meta = {}

        def refuse(self, why):
            raise RuntimeError(why)

    def fake(meta):
        return types.SimpleNamespace(u=lambda st: f'X.{st}', chain=types.SimpleNamespace(
            meta=lambda unit, k: (meta.get(k) if unit == 'X.merge' else (man if k == 'harvest_manifest' else None))))
    u = U()
    out = D.DeepRun._merged_attempts(fake({'stale_attempts': [['06h_Red', 'V']]}), u, d)
    got = [(x['cell'], x['stokes']) for x in CC._rows(out)]
    check("the merged set: the harvest manifest less the attempts the merge refused as stale", got ==
          [('05h_23MHz', 'V'), ('05h_23MHz', 'I'), ('06h_Red', 'I')] and u.meta['merged_attempts']['n'] == 3, (got, u.meta))
    try:
        D.DeepRun._merged_attempts(fake({'unharvested_warning': 'merge: WARNING 1 published attempts not harvested yet'}),
                                   U(), d)
        ok = False
    except RuntimeError as e:
        ok = 'unharvested' in str(e)
    check("the merged set: an attempt the merge skipped as unharvested refuses (the merged set is not recorded)", ok)
    try:
        CFG.authorize(out=os.path.join(T, 'out'))
        CFG.set('catalog_conform.DEEP_ELEV_EPOCH', 'mid-hour')
        js = CC.forward_overrides(CFG)
        CFG.reset()
        CFG.authorize(out=os.path.join(T, 'out'))
        CFG.set('catalog_conform.DEEP_ELEV_EPOCH', 'mid-hour')
        CFG.set('search_detect.SANITY_X', '3.5')
        CFG.set('catalog_conform.TABLE_ELEV[deep]', 'False')
        want = {o[0]: o[2] for o in CFG.overrides}
        js2 = CC.forward_overrides(CFG)
    finally:
        CFG.reset()
    code = ('import sys; sys.path.insert(0, %r)\nfrom exopipe.phase3.core import env; env.legacy()\n'
            'from exopipe.phase3.lib.catalog import conform_check as CC\nfrom exopipe.phase3.config import CFG\n'
            'import os\nn = CC.apply_forwarded(os.environ[CC.OVERRIDES_ENV])\n'
            'print(n, CFG.catalog_conform.DEEP_ELEV_EPOCH, CFG.overrides[0][3])' % REPO)
    p = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', **{CC.OVERRIDES_ENV: js}))
    check("the unit's config overrides reach the module child: catalog_conform.DEEP_ELEV_EPOCH='mid-hour' set in the parent "
          "is the child's value, as a forwarded override", p.stdout.strip().startswith('1 mid-hour forwarded'),
          (p.stdout[-300:], p.stderr[-600:]))
    code2 = ('import sys; sys.path.insert(0, %r)\nfrom exopipe.phase3.core import env; env.legacy()\n'
             'from exopipe.phase3.lib.catalog import conform_check as CC\nfrom exopipe.phase3.config import CFG\n'
             'import os\nCC.apply_forwarded(os.environ[CC.OVERRIDES_ENV])\n'
             'print(repr({o[0]: o[2] for o in CFG.overrides}))' % REPO)
    p = subprocess.run([sys.executable, '-c', code2], capture_output=True, text=True,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', **{CC.OVERRIDES_ENV: js2}))
    got = {}
    try:
        import ast as _ast
        got = _ast.literal_eval(p.stdout.strip().splitlines()[-1])
    except Exception:
        pass
    check('the forwarded overrides are exact: a str, a float and a dict entry arrive with the parent\'s values and types',
          got == want and all(type(got[k]) is type(want[k]) for k in want), (want, got, p.stderr[-400:]))


def test_literal():
    import ast
    vals = [float('inf'), -float('inf'), (1.0, float('inf')), {('V', 'Red'): 2.0}, ((25, 35), (35, 50)), '5', None, 1e-3, True,
            [1, 2], (3,), {'deep': float('inf')}]
    back = [ast.literal_eval(CC.literal(v)) for v in vals]
    check('override text: every value type (infinities, tuples of tuples, tuple keys, a one-tuple, None, str) round-trips '
          'exactly; a NaN refuses', back == vals and all(type(a) is type(b) for a, b in zip(back, vals))
          and _raises(lambda: CC.literal(float('nan'))), (vals, back))


def test_mode():
    check("catalog_conform.MODE is 'check' (ruled) and refuses an unknown value", CC.conform_mode() == 'check'
          and _raises(lambda: CC.conform_mode('chek')), CC.conform_mode())
    pf = open(os.path.join(REPO, 'exopipe', 'phase3', 'parity', 'production_20261013.cfg')).read()
    check("the parity file names catalog_conform.MODE = 'remove' with catalog_conform.DEEP_ELEV_EPOCH = 'mid-hour'",
          "catalog_conform.MODE = 'remove'" in pf and "catalog_conform.DEEP_ELEV_EPOCH = 'mid-hour'" in pf)
    from exopipe.phase3.lib.catalog import deep_chain as D
    check("the deep chain uses MODE and DEEP_ELEV_EPOCH (an override of them is not a dead override) and orders pulsars between "
          "merge and conform", {'MODE', 'DEEP_ELEV_EPOCH'} <= set(D.LIVE_KEYS['catalog_conform'])
          and list(CFG.catalog.DEEP_STAGES[:5]) == ['preflight', 'harvest', 'merge', 'pulsars', 'conform'])
    check('restored IDs: VR_/IR_ + the catalog fields (field 2 the LST); VD_, VM_ and others are not restored rows',
          CC.is_restored('VR_05h_2024-12-18_23MHz_0007') and CC.is_restored('IR_05h_2024-12-18_23MHz_0007')
          and not any(CC.is_restored(x) for x in ('VD_05h_2024-12-18_23MHz_0007', 'VM_05h_2024-12-18_23MHz_0007',
                                                  'PR_V_05h', 'XR_05h')))


# ---------------------------------------------------------------------------------------------------------------------
# (7) a night pass's left-out attempts
# ---------------------------------------------------------------------------------------------------------------------

def left_run(name, edit, night, excluded=(), qa3=None, cli=False, st='I'):
    """A clean run of the other Stokes (its attempt viewed) and the cell's ``st`` attempt left out of the night view
    (no frame of ``night``: its frame, frame noise and ledger rows of it removed), ``edit`` applied to the left-out
    attempt; the check given it. (passed, findings, result or exit, the report's (Stokes, date) rows)."""
    r = fresh(name, stokes=('V',) if st == 'I' else ('I',))
    if qa3:
        r.qa3.update(qa3)
    a = Attempt(r, st).build()
    a.ledger = [x for x in a.ledger if x['date'] != night]
    a.fnoise = [x for x in a.fnoise if x['date'] != night]
    a.headers.pop(night, None)
    edit(a)
    r.write()
    a.write()
    r.excluded = set(excluded)
    lo = os.path.join(r.root, CC.LEFT_OUT_ATTEMPTS)
    CC.write_left_out(lo, [dict(cell=CELL, stokes=st, node='x', att='20261016T000000', dir=a.A)], night)
    CC._deps = deps(r)
    CC.cell_base = lambda cell, roots_csv=None: r.base
    stage_record(r)
    rep = os.path.join(r.U, CC.CHECK_REPORT)
    try:
        if cli:
            CC.main(['check', r.U, r.man, LABEL, r.merged, os.path.join(r.U, CC.PULSAR_RECORD),
                     os.path.join(r.U, CC.PULSAR_REMOVED), f'--left-out={lo}'])
            res = None
        else:
            res = CC.check(r.U, r.man, LABEL, merged=r.merged, left_out=lo, **QUIET)
        return True, set(), res, []
    except SystemExit as e:
        rows = CC._rows(rep) if os.path.exists(rep) else []
        return (False, {(x['direction'], x['rule']) for x in rows}, getattr(e, 'reason', None) or str(e),
                sorted((x['stokes'], x['date']) for x in rows))


def test_night_beams():
    """A night pass links whole attempts, whose frames of other nights are in the frozen pass's beam tables already: with
    --night= the check writes the beams of that night's frames alone; without it, of every frame."""
    got = {}
    for night in (None, NIGHTS[4]):
        r = fresh('night_beams')
        r.write()
        CC._deps = deps(r)
        CC.cell_base = lambda cell, roots_csv=None: r.base
        stage_record(r)
        CC.main(['check', r.U, r.man, LABEL, r.merged, os.path.join(r.U, CC.PULSAR_RECORD),
                 os.path.join(r.U, CC.PULSAR_REMOVED)] + ([f'--night={night}'] if night else []))
        got[night] = [{x['date'] for x in CC._rows(os.path.join(r.U, n))} for n in ('frame_beam_bmaj.csv', 'frame_beam_ratio.csv')]
    check('a night pass (--night=): the frame beam tables hold the frames of its night alone; without it every frame',
          got[NIGHTS[4]] == [{NIGHTS[4]}] * 2 and got[None][0] == got[None][1] and len(got[None][0]) > 1, got)


def test_left_out():
    night = NIGHTS[4]
    left = '2024-12-24'                     # a night of the cell no attempt searched (left out as excluded)

    def other_nights(a):                    # refusal rows of other nights that today's rules would not make: not judged
        a.ddrop.append([LST, SC, '2024-12-25', 'A1'])           # a night unsearched, not excluded
        a.sanity_i.append([LST, SC, NIGHTS[2], '502.0', '503.0', 'A1'])
        a.sanity_v.append([LST, SC, NIGHTS[2], '10.0', '11.0', 'A1'])
        a.day_ref.append([LST, SC, NIGHTS[1], a.st, 'daytime: Sun 1.0 to 6.3 deg over the frame', 'A1'])
        a.day_ref.append([LST, SC, '2024-12-26', a.st, 'daytime: Sun 1.0 to 6.3 deg over the frame', 'A1'])  # no frame
    for st in ('I', 'V'):
        ok, f, res, rows = left_run(f'lo_clean_{st}', other_nights, night, st=st)
        check(f"left out: a {st} attempt without a frame of the night, its refusal rows of other nights (a lifted "
              "exclusion, noise refusals today's rules do not make, daytime refusals - one of a frame the daytime "
              "gate admits today, one of no frame) not judged - passes, the left-out attempt counted",
              ok and res['left_out'] == 1 and res['attempts'] == 1, (ok, sorted(f), res))

    def lifted(a):
        a.ddrop.append([LST, SC, left, 'A1'])
    ok, f, res, rows = left_run('lo_dd', lifted, left)
    check("left out: the night left out as excluded by data_decisions, admitted now (the exclusion lifted) - refused "
          "with ('b', 'excluded') for the left-out attempt's Stokes and the night, nothing else",
          not ok and f == {('b', 'excluded')} and rows == [('I', left)], (ok, sorted(f), res, rows))
    ok, f, res, rows = left_run('lo_dd_kept', lifted, left, excluded={left})
    check('left out: the night left out as excluded by data_decisions, excluded still - passes', ok,
          (ok, sorted(f), res))
    ok, f, res, rows = left_run('lo_dd_cli', lifted, left, cli=True)
    check("left out, through the command line (--left-out=): the lifted exclusion refused the same",
          not ok and f == {('b', 'excluded')} and rows == [('I', left)], (ok, sorted(f), res, rows))

    def i_refused(a):
        a.sanity_i.append([LST, SC, night, '502.0', '503.0', 'A1'])
    ok, f, res, rows = left_run('lo_inoise', i_refused, night)
    check("left out: an I noise refusal of the night that today's qa3 values do not make - refused with ('b', 'noise') "
          "for the night, nothing else", not ok and f == {('b', 'noise')} and rows == [('I', night)],
          (ok, sorted(f), res, rows))
    ok, f, res, rows = left_run('lo_inoise_kept', i_refused, night, qa3={night: 2000.0})
    check("left out: an I noise refusal of the night that today's qa3 values make - passes", ok, (ok, sorted(f), res))
    def v_refused(a):
        a.sanity_v.append([LST, SC, night, '10.0', '11.0', 'A1'])
    ok, f, res, rows = left_run('lo_vnoise', v_refused, night, st='V')
    check("left out: a V noise refusal of the night with no frame noise row of it - refused with ('b', 'noise') "
          "for the night, nothing else", not ok and f == {('b', 'noise')} and rows == [('V', night)],
          (ok, sorted(f), res, rows))
    def v_refused_noisy(a):                 # judged with the attempt's own frame noise row of the night
        v_refused(a)
        x = dict(next(r for r in a.fnoise if r['stokes'] == 'V'), date=night, admitted='0')
        x['noise_jy'] = repr(float(x['vsanmed_jy']) * 3.5)
        a.fnoise.append(x)
    ok, f, res, rows = left_run('lo_vnoise_kept', v_refused_noisy, night, st='V')
    check("left out: a V noise refusal of the night its own frame noise row makes (noise 3.5 x the V median) - passes",
          ok, (ok, sorted(f), res))

    def no_rules(a):
        a.rules = {}
    ok, f, res, rows = left_run('lo_rules', no_rules, night)
    check('left out: a left-out attempt not searched under the in-search rules - refused before any row, naming it',
          not ok and not f and 'neither searched under' in str(res), (ok, sorted(f), res))

    # the file's refusals
    d = os.path.join(T, 'lo_files')
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, CC.LEFT_OUT_ATTEMPTS)
    att = dict(cell=CELL, stokes='I', node='x', att='a', dir='/nonexistent')
    CC.write_left_out(p, [], night)
    check('left out: a header-only file - no attempt, no night', CC.read_left_out(p, LABEL) == ([], None))

    def refusal(fn):
        try:
            fn()
        except SystemExit as e:
            return getattr(e, 'reason', None) or str(e)
        return None
    why = refusal(lambda: CC.read_left_out(os.path.join(d, 'absent.csv'), LABEL))
    check('left out: an unreadable file refused', why and 'unreadable' in why, why)
    wcsv(p, [c for c in CC.LEFT_OUT_COLS if c != 'night'], [att])
    why = refusal(lambda: CC.read_left_out(p, LABEL))
    check("left out: a file without the column 'night' refused, naming it", why and "['night']" in why, why)
    wcsv(p, CC.LEFT_OUT_COLS, [dict(att, night=night), dict(att, stokes='V', night=NIGHTS[0])])
    why = refusal(lambda: CC.read_left_out(p, LABEL))
    check('left out: rows of two nights refused', why and 'one night' in why, why)
    wcsv(p, CC.LEFT_OUT_COLS, [dict(att, night='2024-12')])
    why = refusal(lambda: CC.read_left_out(p, LABEL))
    check('left out: a night not of the form YYYY-MM-DD refused', why and 'one night' in why, why)
    for argv in (['pulsars', 'u', 'm', LABEL, f'--left-out={p}'], ['check', 'u', 'm', LABEL, 'c', f'--left-out={p}',
                                                                   f'--left-out={p}']):
        why = refusal(lambda: CC.main(argv))
        check(f'left out: the command line refuses {argv[0]} with {argv.count(f"--left-out={p}")} --left-out',
              why and 'usage' in why, why)

    # the chain (deep_chain): a night pass writes its view's left-out attempts for the check and names their records
    # among the unit's inputs; any other pass writes none
    from exopipe.phase3.lib.catalog import deep_chain as D
    from exopipe.phase3.lib.catalog import night_view as NV
    r = fresh('lo_chain')
    a = Attempt(r, 'I').build()
    r.write()
    a.write()
    view = os.path.join(r.root, 'view')
    os.makedirs(view)
    lo = dict(cell=CELL, stokes='I', node='x', att='20261016T000000', dir=a.A, why=NV.NO_FRAME)
    with open(os.path.join(view, NV.MANIFEST), 'w') as fh:
        json.dump({'kind': 'deep', 'night': night, 'left_out': {f'{CELL}_I': lo}}, fh)
    me = types.SimpleNamespace(night=night, view_root=view, U=r.U, label=LABEL)
    path = D.DeepRun.left_out_attempts(me)
    got = CC._rows(path)
    check('the chain: a night pass writes its view\'s left-out attempts with the night (CC.LEFT_OUT_ATTEMPTS in the '
          'run directory)', path == os.path.join(r.U, CC.LEFT_OUT_ATTEMPTS)
          and got == [dict(cell=CELL, stokes='I', node='x', att='20261016T000000', dir=a.A, night=night)], got)
    check('the chain: any other pass writes none', D.DeepRun.left_out_attempts(
        types.SimpleNamespace(night=None, view_root=None, U=r.U, label=LABEL)) is None)
    with open(os.path.join(view, NV.MANIFEST), 'w') as fh:
        json.dump({'kind': 'deep', 'night': night}, fh)
    try:
        D.DeepRun.left_out_attempts(me)
        why = None
    except D.Refusal as e:
        why = str(e)
    check('the chain: a view without its left_out refuses', why and 'no readable left_out' in why, why)
    stub = os.path.join(r.root, 'stub.csv')
    open(stub, 'w').write('x\n')
    seen = []
    from exopipe.phase3.lib.search import parent_curve_table as PCT
    keep = PCT.PATH
    PCT.PATH = stub
    try:
        D.DeepRun._b02_inputs(types.SimpleNamespace(cfg=types.SimpleNamespace(
            catalog=types.SimpleNamespace(SOLAR_AUDIT=stub, PULSARS_CSV=stub, DEEP_ROOTS_CSV=stub),
            paths=types.SimpleNamespace(DATA_DECISIONS=stub)), label=LABEL),
            types.SimpleNamespace(add_input=seen.append, refuse=None), r.man, path)
    finally:
        PCT.PATH = keep
    check("the chain: the unit's inputs hold the left-out attempts' file and records (their refusal files)",
          path in seen and os.path.join(a.rd, RR.FRAME_NOISE) in seen and os.path.join(a.A, RR.RULES_RECORD) in seen,
          sorted(seen))
    src = open(os.path.join(REPO, 'exopipe', 'phase3', 'lib', 'catalog', 'deep_chain.py')).read()
    body = src[src.index('    def st_conform('):src.index('    def st_fitpos(')]
    check('the chain: the conform stage passes the left-out attempts to the check (--left-out=) and among its inputs',
          "left = self.left_out_attempts()" in body and "self._b02_inputs(u, pc[CC.MERGED_ATTEMPTS], left)" in body
          and "+ ([f'--left-out={left}'] if left else [])" in body
          and body.index('left = self.left_out_attempts()') < body.index("[f'--left-out={left}']"))


def _raises(fn):
    try:
        fn()
    except Exception:
        return True
    return False


def main():
    shutil.rmtree(T, ignore_errors=True)
    os.makedirs(T)
    keep = (CC._deps, CC.cell_base, RR.pulsar_positions, CFG.search_run.ADOPT_ROOT)
    CFG.search_run.ADOPT_ROOT = ADOPT       # the attribute, not CFG.set: no override recorded (test_chain_pieces
    #                                         counts them)
    try:
        test_mode()
        test_literal()
        test_clean()
        test_faults()
        test_axis_second_gate()
        test_full_band()
        test_pulsar_stage()
        test_pulsar_stage_per_epoch()
        test_adopted()
        test_night_beams()
        test_left_out()
        test_judge_again()
        test_v_size_limits()
        test_multiples_pool()
        test_served_state()
        test_judge_again_served()
        test_pulsar_stage_adopted_in_place()
        test_conformant_floor_at_the_recorded_function()
        test_pulsar_undecided()
        test_chain_pieces()
    finally:
        CC._deps, CC.cell_base, RR.pulsar_positions, CFG.search_run.ADOPT_ROOT = keep
        if os.environ.get('KEEP_T') != '1':
            shutil.rmtree(T, ignore_errors=True)
    print(f'{N[0] - len(FAILS)} of {N[0]} checks passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
