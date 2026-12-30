#!/usr/bin/env python3
"""STANDING TEST - the deep omission of the short tiers (lib/catalog/deep_omission.py; Gregg 2026-10-24,
R-GREGG-20261024-DEEP-OMISSION-DESIGN-APPROVED-AND-10MIN-HOLD-RELEASED).

  pin        production's ported files are the pinned ones (tests/production_pin.py; V_combview review F3): the only test
             production's later commits fail; every other test reads production at the pin
  drift      the port's rule and layout = production's modules at the pin (exopipe_ops sublst_deep_omission.py,
             snapshot_deep_omission.py, sublst_deep_omission_drop.py, snapshot_combined_view.py): the propagating gates, band
             groups, SIGMA, the refusal record, the window-rms table, the snapshot tiers and fleet root, every decision text, the
             cand_id and panel patterns
  snapshot   a synthetic fleet (two LSTs, eight nights, subbands and band groups, both Stokes and tiers, refusals of every gate
             kind, an older attempt, a stale_input row) and two served batch runs: production's own code (snapshot_deep_omission
             .decide and the combined view's step 0, run in this process, read only) and the port - the decision table byte for
             byte, the omitted detections and the dropped identities equal; hand-checked keys (the 18 MHz carve-out, member OMIT
             and ABSENT, the latest attempt, the Stokes scopes, ABSENT, fewer than 3 nights, rms and rate); the per-tier
             consequences (source dropped, partial re-pointed, member rows, panels) against the rule written out here
  tenmin     a synthetic window tree, searched lists, window-rms table, published LST runs and wideband windows (WBMEMB):
             production's sublst_deep_omission.decide (its roots patched) and the port byte for byte; the detections the merge's
             drop removes = production's sublst_deep_omission_drop.filter_rows on the member tables
  floor      the below-floor list beside the 10-minute table (deep_omission_floor.csv) through the omit stage, the night append and
             the switch's re-rate (the data-free tests of the list itself: tests/test_tenmin_below_floor.py)
  serve      `serve --tier sublst` build: the stage's table written outside the build, recorded, passed to the in-place merge
             as SUBLST_DEEP_OMISSION (the merge itself stubbed)
  serve_merge the same build with the REAL in-place merge (production's sublst_cumulative.py + sublst_deep_omission_drop.py,
             copied with their two data roots pointed at the fixture, run through core.legacy.run - its SUBLST_* clearing
             included): the merge drops what the stage predicts (its record = the stage's), the build's record registered and
             passing its content and per-instant tests; no /data07 needed (Q review F9)
  gates      G1 no record / no file / a foreign row, G2 a run without catalogue, G3 an identity without detections, G4 a source of
             no served identity, G4b a batch without served_tiers.csv or with a per-tier catalogue lost, G4c a kept source whose
             page holds no detection (V_combview review F4), G6 served detections in an ABSENT key ('refuse'; 'production' keeps
             and counts)
  content    omission_decisions and omission_record refuse a changed verdict, a member row without its member, a removal whose
             key is not OMIT, a why of another key; omission_record.per_instant refuses O1 (another night's cand_id), O2 (an
             undeclared reason), O3 (a member of another tier); the templates are the writer's own
  kept       the kept product deep_omission_kept.csv (Q review F2): its kept detections = production's step 0 clusters (the
             merge's input) exactly; omission_kept refuses a kept detection of an OMIT key, one the record omits, a missing or an
             extra per-tier row, a re-pointed source whose new best is not a kept detection of its identity, a count off the summary;
             and (Q fix verification N2) a detection key kept twice, a kept detection the served product never had or moved to
             another identity (the served-set digests of the summary), a summary without digests, a record detection row lost;
             (V_combview review F5) K5 / omission_served: the served counts the decisions were made with - a count changed, a key
             lost, the file missing
  stage      `exopipe3 catalog --tier snapshot --stages omit` and `--tier sublst --stages omit` through the step's run();
             --omit-refusals is an override of the RULED catalog_omission.REFUSALS (refused into a production root without
             --ruling-for, allowed and recorded with one or into a non-production --out; Q review F8)
  pending    production's two values RULED 2026-11-04 (RATE_FLOOR_PER_NIGHT, WIDEBAND_MEMBER_VERDICTS: R-GREGG-20261104-DEEP-
             OMISSION-SHORT-TIERS-ANSWERS) are not PROTECTED and their alternatives work (0 = the card's rule without a floor;
             ('OMIT',) = no ABSENT propagation); ABSENT_WITH_SERVED's 'refuse' is RULED (R-REFACTOR-20261104-ABSENT-WITH-SERVED-
             REFUSE) with production's value in the parity file and the WAVE2 G6 marks (Q review F3, F5); an invalid value
             refuses at --set through the real CLI, before the run (N3)
  prodbugs   production's bugs carried for parity, pinned as they are today (Q review F1: a wideband detection dropped for a member
             its own frame / window lacks; F4: deep_value / deep_threshold in the record's listing order, gates sorted, the
             meaning from the first sorted gate; F10: 'tier rms above threshold' without a threshold) - a fix shows here; the
             10-minute F1 world is also decided by PRODUCTION's sublst_deep_omission.decide, its table = the port's (N5)
  injrecord  an ordinary run refuses an injected run's refusal record however it is named (N1): run_snapshot, tenmin_table,
             the real CLI with --set catalog_omission.REFUSALS= and --omit-refusals, dry run included
  real       READ ONLY: the port's decisions = production's decide for one LST of the served batch B6H (served counts of B6H);
             SKIP (reported as SKIP, not PASS) on a host without the served batch

Scratch: /tmp/exopipe3_tests_deep_omission/ (removed at the end). Production trees are only read.
Run standalone:  python tests/test_deep_omission.py [test_name ...]
"""
import collections
import csv
import filecmp
import glob
import json
import os
import random
import shutil
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
_SITE = '/lustre/gh/main/exopipe_ops/exopipe3_site.py'
if os.path.isfile(_SITE):           # the automatic tests run without a site file (tests.yml names the tests that need none)
    os.environ.setdefault('EXOPIPE3_SITE', _SITE)
SCRATCH = '/tmp/exopipe3_tests_deep_omission'
OPS = '/lustre/gh/main/exopipe_ops'
DEEP_RUN_POINTER = {'/fast/gh/main/phase3/Run_P3S5/refusals': '/data07/gh/phase3/transients/Run_P3S5/refusals'}
TAG, OLD = '20261006T000000', '20261001T000000'
NIGHTS = ['2025-01-0%d' % i for i in range(1, 9)]
SUBBANDS = ('18MHz', '23MHz', '27MHz', '46MHz', '55MHz')
csv.field_size_limit(10 ** 9)


def _fresh(name):
    d = os.path.join(SCRATCH, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    return d


def _wcsv(path, cols, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _rows(p):
    return list(csv.DictReader(open(p, newline='')))


def _DO():
    from exopipe.phase3.lib.catalog import deep_omission as DO
    return DO


def _cfg():
    from exopipe.phase3.config import CFG
    return CFG


# THE PRODUCTION PIN (V_combview review F3; tests/production_pin.py): the production modules this stage PORTS are read at the
# pinned exopipe_ops commit, so a later production commit never breaks the port's own tests - it fails test_production_pin alone,
# naming the commits to port. The pinned files are materialized under SCRATCH and imported from there (first on sys.path; exopipe_ops
# after them for what is not pinned).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import production_pin as PIN        # noqa: E402
import snapshot_chain_fixture       # noqa: E402
PINNED = ('snapshot_combined_view.py', 'snapshot_deep_omission.py', 'snapshot_rejudge.py', 'sublst_deep_omission.py',
          'sublst_deep_omission_drop.py', 'sublst_cumulative.py')
_PIN_DIR = []


def pinned_ops():
    """The directory holding the pinned production files (materialized once per test run, under SCRATCH), with the 10-minute
    builder build_source_catalogs_v3.py beside them as production has it (the drop's re-judging reads its THR there, edf3263;
    the builder runs in place: the live file)."""
    if not _PIN_DIR:
        d = PIN.materialize(os.path.join(SCRATCH, 'production_pin'), PINNED)
        shutil.copy(os.path.join(OPS, 'build_source_catalogs_v3.py'), d)
        _PIN_DIR.append(d)
    return _PIN_DIR[0]


def _prod():
    """production's modules at the pin (read only)."""
    pin = pinned_ops()
    if OPS not in sys.path:
        sys.path.insert(0, OPS)
    sys.path[:] = [pin] + [x for x in sys.path if x != pin]
    import snapshot_deep_omission as SDO
    import snapshot_rejudge as SRJ          # cached here: the view's source imports it after putting exopipe_ops first
    import sublst_deep_omission as PDO
    import sublst_deep_omission_drop as PDROP
    for m in (SDO, SRJ, PDO, PDROP):
        assert os.path.dirname(os.path.abspath(m.__file__)) == os.path.abspath(pin), (m.__name__, m.__file__)
    return SDO, PDO, PDROP


def _ops_src(name):
    """A pinned production file's text."""
    return open(os.path.join(pinned_ops(), name)).read()


class Patch:
    """Set config / module attributes for a block, restore after."""

    def __init__(self, *items):
        self.items, self.saved = items, []

    def __enter__(self):
        for obj, k, v in self.items:
            self.saved.append((obj, k, getattr(obj, k)))
            setattr(obj, k, v)
        return self

    def __exit__(self, *a):
        for obj, k, v in reversed(self.saved):
            setattr(obj, k, v)


# ---------------------------------------------------------------------------------------------------------------------
# a synthetic snapshot world: refusal record, fleet records, two served batch runs
# ---------------------------------------------------------------------------------------------------------------------

def refusal_record(rdir):
    """Every gate kind: searchtier per Stokes (with an older attempt), beam (both, values), stale_input (not propagated),
    sanity_V / sanity_I (one Stokes; with and without values), nightimage (no values), epochgate of a band group, sanity
    (both, values), a band group's searchtier; 06h's 27 MHz has records of only two nights (no threshold)."""
    os.makedirs(rdir, exist_ok=True)
    files = {
        '05h_46MHz_searchtier': [['05h', '46MHz', NIGHTS[0], 'I', '9.1', '4.5', TAG], ['05h', '46MHz', NIGHTS[1], 'V', '8.0', '4.0', TAG],
                                 ['05h', '46MHz', NIGHTS[4], 'I', '7.2', '4.5', TAG], ['05h', '46MHz', NIGHTS[2], 'I', '9.9', '4.5', OLD]],
        '05h_46MHz_beam': [['05h', '46MHz', NIGHTS[3], '3.73', '1.5', TAG]],
        '05h_46MHz_stale_input': [['05h', '46MHz', NIGHTS[5], 'V product unreadable', TAG]],
        '05h_18MHz_sanity_V': [['05h', '18MHz', NIGHTS[0], '1181.9', '286.6', TAG]],
        '05h_23MHz_sanity_I': [['05h', '23MHz', NIGHTS[0], TAG], ['05h', '23MHz', NIGHTS[6], TAG]],
        '05h_55MHz_nightimage': [['05h', '55MHz', NIGHTS[1], TAG], ['05h', '55MHz', NIGHTS[7], TAG]],
        '05h_Green_epochgate': [['05h', 'Green', NIGHTS[2], TAG]],
        '05h_Red_searchtier': [['05h', 'Red', NIGHTS[4], 'V', '3.1', '2.0', TAG]],
        '06h_27MHz_searchtier': [['06h', '27MHz', NIGHTS[1], 'I', '5.5', '2.0', TAG]],
        '06h_46MHz_sanity': [['06h', '46MHz', NIGHTS[2], '40.1', '3.3', TAG]],
    }
    for name, rows in files.items():
        with open(os.path.join(rdir, name + '_excluded.csv'), 'w', newline='') as f:
            csv.writer(f).writerows(rows)
    return rdir


NOISE_COLS = ['idx', 'ts', 'date_obs', 'elev_bin', 'n_subbands', 'wsum', 'admitted', 'global_rms_jyb', 'n_components',
              'flood_refused', 'refuse_reason']


def searched(lst, ni, band):
    """the synthetic search ran there (05h 55 MHz has no night 8; 06h 27 MHz only nights 1-2)."""
    return not ((lst, band, ni) == ('05h', '55MHz', 7) or (lst == '06h' and band == '27MHz' and ni > 1))


def fleet(proto, rng):
    """Noise tables per (cell, band, Stokes, tier) and the cells' wideband member lists. Fixed points: 05h 46 MHz I 10-s is
    noisy on night 1 (rms OMIT); 05h 55 MHz has no records of night 8 (ABSENT); 06h 27 MHz only nights 1-2 (< 3 nights).
    Every table has a refused (admitted 0) row, an 'True' row, an empty and a non-numeric rms."""
    for lst in ('05h', '06h'):
        for ni, night in enumerate(NIGHTS):
            cell = os.path.join(proto, f'{lst}_{night}')
            os.makedirs(cell, exist_ok=True)
            for band in SUBBANDS + ('Red', 'Green'):
                if not searched(lst, ni, band):
                    continue
                for S in ('I', 'V'):
                    for T, sfx in (('10s', ''), ('1min', '_1min')):
                        n = rng.randint(6, 12)
                        base = 1.0 + 0.05 * rng.random()
                        if (lst, band, S, T, ni) == ('05h', '46MHz', 'I', '10s', 0):
                            base = 4.0
                        rows = [dict(idx=i, ts='x', admitted='1', global_rms_jyb='%.6f' % (base * (1 + 0.02 * rng.random())))
                                for i in range(n)]
                        rows += [dict(idx=n, admitted='0', global_rms_jyb='99.0'), dict(idx=n + 1, admitted='True',
                                                                                         global_rms_jyb='%.6f' % base),
                                 dict(idx=n + 2, admitted='1', global_rms_jyb=''), dict(idx=n + 3, admitted='1', global_rms_jyb='nan?')]
                        _wcsv(os.path.join(cell, f'noise_{band}_{S}_median{sfx}.csv'), NOISE_COLS, rows)
            for sb in SUBBANDS:                       # the per-subband admission tables (dde1760's fail-closed rule reads them)
                if searched(lst, ni, sb):
                    _wcsv(os.path.join(cell, f'admission_{sb}.csv'), ['idx', 'ts', 'admitted'],
                          [dict(idx=k, ts=frame_ts(lst, night, k), admitted='1') for k in range(0, 60, 9)])
            if lst != '05h':                          # 06h: searched before the frame-time fix, no member table (fail closed)
                continue
            for S in ('I', 'V'):
                mem = [('Red', '18MHz'), ('Red', '23MHz'), ('Green', '55MHz')] + ([('Red', '27MHz')] if ni % 2 else []) \
                    + ([('Green', '46MHz')] if ni != 3 else [])
                rows = [dict(group=g, ts=frame_ts(lst, night, k), date_obs=date_obs(frame_ts(lst, night, k)), subband=sb)
                        for k in range(60) for g, sb in mem if not ((g, sb) == ('Green', '46MHz') and k % 5 == 0)]
                _wcsv(os.path.join(cell, f'wideband_members_{S}.csv'), ['group', 'ts', 'date_obs', 'subband'], rows)
    return proto


def frame_ts(lst, night, k):
    """The 10-s frame k of a cell (detection()'s ts)."""
    return '%s_%02d%02d%02d' % (night.replace('-', ''), int(lst[:2]), k // 6, (k % 6) * 10)


def date_obs(ts):
    """The DATE-OBS of a frame whose integration midpoint is ts (clv15 INTEGRATION_S / 2 before it)."""
    import datetime
    t = datetime.datetime.strptime(ts, '%Y%m%d_%H%M%S') - datetime.timedelta(seconds=5.0155102)
    return t.strftime('%Y-%m-%dT%H:%M:%S.%f')[:-3]


DET_COLS = ['lst', 'date', 'band', 'subband', 'stokes', 'ts', 'snr', 'ra', 'dec', 'tier', 'instant', 'cand_id', 'ra_peak',
            'dec_peak']
BAND_CLASS = {'18MHz': 'Red', '23MHz': 'Red', '27MHz': 'Red', 'Red': 'Red', '46MHz': 'Green', '55MHz': 'Green', 'Green': 'Green'}


# The exact elevation floor (exopipe_ops 4dec088f / e282055e) measures every record row at its own UTC time, which the synthetic
# ts encodes as <night>_<LST hour>MMSS: on NIGHTS that is 05-06 h UTC, LST about 3.8-5.4 h at OVRO. The drawn positions (RA 40-41
# deg, dec 20-21 deg) stand above 49 deg at every such time; SETTING (RA 0.5, dec 20) stands above 35 deg in the first ten minutes
# of 05 h UTC and below 26 deg in those of 06 h UTC on NIGHTS[0] (the floor is 30 deg).
SETTING = (0.5, 20.0)


def detection(lst, night, sb, S, T, k, snr, rng, pos=None, elev_bin=None):
    """pos: (ra, dec) in deg (drawn from rng when absent); elev_bin: the chain record's (2 when absent; '-1' = the hour's first
    1-min block, which production's exact floor counts apart)."""
    snr = snr + 0.013 if min(abs(snr - 10.0), abs(snr - 8.0)) < 0.006 else snr   # clear of the record's rounding at a floor
    ts = '%s_%02d%02d%02d' % (night.replace('-', ''), int(lst[:2]), k // 6, (k % 6) * 10)
    if T == '1min':
        ts = ts[:-2] + '00'
    ra, dec = pos or (40 + rng.random(), 20 + rng.random())
    d = dict(lst=lst, date=night, band=BAND_CLASS[sb], subband=sb, stokes=S, ts=ts, snr='%.2f' % snr, ra='%.5f' % ra,
             dec='%.5f' % dec, tier=T, instant=ts[:13] if T == '1min' else ts, cand_id=f'{lst}_{night}_{sb}_{S}_{T}_{ts}',
             ra_peak='%.5f' % (ra + 0.001), dec_peak='%.5f' % dec)
    if elev_bin is not None:
        d['elev_bin'] = elev_bin
    return d


def batch_run(root, name, cells, rng, fixed=(), card2=()):
    """A served batch run: identities of 1-6 detections in its cells (plus ``fixed`` identities: (J, [detections args])),
    the general catalogue (source_catalogs/), the chain record, chain_summary.json and served_tiers.csv
    (tests/snapshot_chain_fixture.py: the chain's own route functions decide which (identity, tier) qualifies), the per-tier
    views of the QUALIFYING (identity, tier) (source_catalogs_<S>_<T>/: survivors, members), their page directories with
    detections.csv and one panel + page.json per detection, card2_vleak.csv (every 10-s Stokes V detection; ``card2``: the
    cand_ids Card 2 flags), FLUXSCAL_APPLIED.json with no scaled hour-band (production's flux-scale gate, exopipe_ops 5c49199)."""
    run = os.path.join(root, name)
    idents = []
    for i in range(36):
        dets = []
        while len(dets) < rng.randint(1, 6):
            lst, night = rng.choice(cells)
            sb = rng.choice(SUBBANDS + ('Red', 'Green'))
            if searched(lst, NIGHTS.index(night), sb):     # a detection only where the search ran (its noise table exists)
                dets.append(detection(lst, night, sb, rng.choice('IV'), rng.choice(('10s', '1min')), rng.randint(0, 59),
                                      6 + 20 * rng.random(), rng))
        idents.append((f'J{name[-12:-9]}{i:03d}+0000', dets))
    for J, spec in fixed:
        idents.append((J, [detection(*a[:7], rng, **(a[7] if len(a) > 7 else {})) for a in spec]))
    gen = []
    for J, dets in idents:
        rd = f'candidates/_identity/{J}'
        _wcsv(os.path.join(run, rd, 'detections.csv'), DET_COLS, dets)
        gen.append(dict(rank='rank0001', source_id=J, review_dir=rd, ra=dets[0]['ra'], dec=dets[0]['dec'],
                        best_snr=max(d['snr'] for d in dets)))
    qual = snapshot_chain_fixture.write_chain(run, idents, sorted({'%s_%s' % c for c in cells}))
    for J, dets in idents:
        by = collections.defaultdict(list)
        for d in dets:
            if qual.get((J, d['tier'])):
                by[(d['subband'], d['stokes'], d['tier'])].append(d)
        for (sb, S, T), dd in by.items():
            pd = f'candidates/{S}/{J}_{sb}' + ('_1min' if T == '1min' else '')
            _wcsv(os.path.join(run, pd, 'detections.csv'), DET_COLS, dd)
            for d in dd:
                stem = f"rank0001_{d['lst']}_{d['date']}_{sb}{d['ts'].replace('_', '')}" + ('1min' if T == '1min' else '')
                for ext in ('.png', '.page.json'):
                    open(os.path.join(run, pd, stem + ext), 'w').close()
            open(os.path.join(run, pd, 'astrometry.png'), 'w').close()
            best = max(dd, key=lambda d: float(d['snr']))
            surv = os.path.join(run, f'source_catalogs_{S}_{T}', f'{sb}_sources_survivors.csv')
            mem = os.path.join(run, f'source_catalogs_{S}_{T}', f'{sb}_source_members.csv')
            for p, cols, rows in ((surv, ['rank', 'source_id', 'identity_id', 'review_dir', 'best_snr', 'n_det', 'best_cand_id',
                                          'ts', 'subband'],
                                   [dict(rank='rank0001', source_id=f'{J}_{sb}', identity_id=J, review_dir=pd, best_snr=best['snr'],
                                         n_det=len(dd), best_cand_id=best['cand_id'], ts=best['ts'], subband=sb)]),
                                  (mem, ['source_id', 'cand_id', 'det_snr', 'det_date', 'band'],
                                   [dict(source_id=f"{J}_{d['lst']}_{d['date']}_{sb}", cand_id=d['cand_id'], det_snr=d['snr'],
                                         det_date=d['date'], band=sb) for d in dd])):
                old = _rows(p) if os.path.exists(p) else []
                _wcsv(p, cols, old + rows)
    _wcsv(os.path.join(run, 'source_catalogs', 'Red_sources_survivors.csv'),
          ['rank', 'source_id', 'review_dir', 'ra', 'dec', 'best_snr'], gen)
    card2_file(run, idents, card2)
    with open(os.path.join(run, 'FLUXSCAL_APPLIED.json'), 'w') as f:
        json.dump({'factors': {}}, f)
    return run


C2_COLS = ['det_uid', 'cand_id', 'ra_peak', 'dec_peak', 'identity_jname', 'stokes', 'tier', 'served', 'peak_jyb', 'i_here_jy',
           'v_over_i_here', 'card2_ratio', 'card2_would_remove']


def card2_file(run, idents, flagged):
    """card2_vleak.csv (phase3_snapshot_card2.py's columns the view reads): every 10-s Stokes V detection, by the chain record's
    det_uid, the ratio to 5 decimals and the flag at 0.05 (0.03 for the cand_ids in ``flagged``, 0.4 otherwise)."""
    rows = []
    tag = os.path.basename(run)
    for i, (J, dets) in enumerate(idents):
        for j, d in enumerate(dets):
            if (d['tier'], d['stokes']) != ('10s', 'V'):
                continue
            ratio = 0.03 if d['cand_id'] in flagged else 0.4
            pk = abs(float(d['snr'])) * 0.1
            rows.append(dict(det_uid='%s:%d:%d' % (tag, i, j), cand_id=d['cand_id'], ra_peak=d['ra_peak'], dec_peak=d['dec_peak'],
                             identity_jname=J, stokes='V', tier='10s', served='1', peak_jyb='%.4g' % pk,
                             i_here_jy='%.6g' % (pk / ratio), v_over_i_here='%.5f' % ratio, card2_ratio='0.05',
                             card2_would_remove='1' if ratio <= 0.05 else '0'))
    _wcsv(os.path.join(run, 'card2_vleak.csv'), C2_COLS, rows)


def write_served_tiers(run):
    """served_tiers.csv of a synthetic batch run: each general-catalogue identity 'served' in both tiers, qualifying in a tier
    exactly when it holds a per-tier source there (production's relation, G4b; V_combview review F4) - written from the run's
    own files, so a fixture that edits its catalogues afterwards calls it again."""
    import glob as _g
    tiers_of = collections.defaultdict(set)
    for T in ('10s', '1min'):
        for p in _g.glob(os.path.join(run, f'source_catalogs_[IV]_{T}', '*_sources_survivors.csv')):
            for r in _rows(p):
                tiers_of[r['identity_id']].add(T)
    ids = sorted({r['source_id'] for p in _g.glob(os.path.join(run, 'source_catalogs', '*_sources_survivors.csv'))
                  for r in _rows(p)} | set(tiers_of))
    _wcsv(os.path.join(run, 'served_tiers.csv'), ['identity_jname', 'chain_outcome', 'tier', 'qualifies'],
          [dict(identity_jname=J, chain_outcome='served', tier=T, qualifies='1' if T in tiers_of[J] else '0')
           for J in ids for T in ('10s', '1min')])


def snapshot_world(name='snap', seed=7):
    root = _fresh(name)
    rng = random.Random(seed)
    rdir = refusal_record(os.path.join(root, 'refusals'))
    proto = fleet(os.path.join(root, 'fleet'), rng)
    cells_a = [(l, n) for l in ('05h', '06h') for n in NIGHTS[:4]]
    cells_b = [(l, n) for l in ('05h', '06h') for n in NIGHTS[4:]]
    # fixed identities: one entirely on the noisy key (dropped), one partial whose best detection is omitted (re-pointed), and
    # the rate case: 05h 46 MHz V 1-min night 2 served 40 times
    fixed_a = [('J0000+0001', [('05h', NIGHTS[0], '46MHz', 'I', '10s', 3, 30.0), ('05h', NIGHTS[0], '46MHz', 'I', '10s', 4, 20.0)]),
               ('J0000+0002', [('05h', NIGHTS[0], '46MHz', 'I', '10s', 5, 50.0), ('05h', NIGHTS[1], '46MHz', 'I', '10s', 5, 9.0),
                               ('05h', NIGHTS[1], '46MHz', 'I', '10s', 6, 8.0)]),
               ('J0000+0003', [('05h', NIGHTS[1], '46MHz', 'V', '1min', k, 7.0 + k) for k in range(40)]),
               # Card 2 (dbc40a6): one of the two 10-s Stokes V frames flagged - its member row and panel leave the view
               ('J0000+0004', [('05h', NIGHTS[2], '23MHz', 'V', '10s', 7, 12.0), ('05h', NIGHTS[2], '23MHz', 'V', '10s', 8, 11.0)]),
               # the exact elevation floor (4dec088f / e282055e), every tier: at SETTING the best 10-s and the best 1-min
               # detection (06 h UTC, below 26 deg; the 1-min one in the hour's first block, elev_bin -1) are removed - their
               # panels and member rows leave the pages, which keep a 05 h detection each (above 35 deg), re-pointed to it; at
               # dec +89 deg (37-39 deg at any time) kept
               ('J0000+0005', [('06h', NIGHTS[0], '23MHz', 'I', '10s', 20, 15.0, dict(pos=SETTING)),
                               ('05h', NIGHTS[0], '23MHz', 'I', '10s', 30, 11.0, dict(pos=SETTING)),
                               ('06h', NIGHTS[0], '23MHz', 'I', '1min', 21, 14.0, dict(pos=SETTING, elev_bin='-1')),
                               ('05h', NIGHTS[0], '23MHz', 'I', '1min', 45, 12.5, dict(pos=SETTING))]),
               ('J0000+0006', [('05h', NIGHTS[0], '23MHz', 'I', '1min', 22, 13.0, dict(pos=(10.5, 89.0), elev_bin='-1'))]),
               # 10-s Stokes V at SETTING: a 06 h frame Card 2 flags (Card 2's: it is below the floor too), a 06 h frame below
               # the floor only (the floor's), a 05 h frame kept (the page re-pointed to it)
               ('J0000+0007', [('06h', NIGHTS[0], '23MHz', 'V', '10s', 24, 12.0, dict(pos=SETTING)),
                               ('06h', NIGHTS[0], '23MHz', 'V', '10s', 26, 11.5, dict(pos=SETTING)),
                               ('05h', NIGHTS[0], '23MHz', 'V', '10s', 25, 9.0, dict(pos=SETTING))])]
    flagged = {'05h_%s_23MHz_V_10s_%s' % (NIGHTS[2], frame_ts('05h', NIGHTS[2], 8)),
               '06h_%s_23MHz_V_10s_%s' % (NIGHTS[0], frame_ts('06h', NIGHTS[0], 24))}
    runs = [batch_run(os.path.join(root, 'review'), 'Run_SNAPT1A_20261101', cells_a, rng, fixed_a, card2=flagged),
            batch_run(os.path.join(root, 'review'), 'Run_SNAPT1B_20261101', cells_b, rng)]
    return root, rdir, proto, runs


def prod_snapshot(runs, rdir, proto, outdir):
    """production's own code: the combined view's source up to its merge (step 0: identities, decide, drop) in this process
    with snapshot_deep_omission.decide's record and fleet roots given; returns (DEC, REC, n_all)."""
    SDO, _p, _d = _prod()
    orig = SDO.decide
    SDO.decide = lambda lsts, served, cells=None: orig(lsts, served, rdir=rdir, proto=proto, cells=cells)
    saved = (SDO.wb_image_members.__defaults__, SDO.wb_image_omitted.__defaults__)
    SDO.wb_image_members.__defaults__ = SDO.wb_image_omitted.__defaults__ = (proto,)   # the per-image member tables (dde1760)
    for c_ in (SDO._NS, SDO._WM, SDO._SA, SDO._WIM):
        c_.clear()
    try:
        src = _ops_src('snapshot_combined_view.py')
        g = {'__name__': 'prod_step0'}
        argv = sys.argv
        sys.argv = ['snapshot_combined_view.py', os.path.join(outdir, 'NEVER_WRITTEN')] + list(runs)
        try:
            exec(compile(src[:src.index("# ---- 2. the chain's merge")], 'snapshot_combined_view.py', 'exec'), g)
        finally:
            sys.argv = argv
    finally:
        SDO.decide = orig
        SDO.wb_image_members.__defaults__, SDO.wb_image_omitted.__defaults__ = saved
        for c_ in (SDO._NS, SDO._WM, SDO._SA, SDO._WIM):
            c_.clear()
    assert not os.path.exists(os.path.join(outdir, 'NEVER_WRITTEN'))
    SDO.write(os.path.join(outdir, 'prod_deep_omission.csv'), g['DEC'])
    kept = collections.Counter((g['TAG'][r], J) + tuple(g['dkey'](m['_row'])) for (r, J, _grs), c in zip(g['cinfo'], g['clusters'])
                               for m in c)         # step 0's kept identities and detections: the merge's input
    return g['DEC'], g['REC'], g['n_all'], kept


def _dec_by_key(rows):
    out = collections.defaultdict(list)
    for r in rows:
        out[(r['lst'], r['band'], r['night'], r['stokes'], r['tier'])].append(r)
    return out


# ---------------------------------------------------------------------------------------------------------------------

def test_production_pin():
    """THE EXPLICIT DRIFT TEST (V_combview review F3): the production files this port reproduces are the pinned ones
    (tests/production_pin.py). When production changes one, this test fails, naming the files and the commits to port; the
    port's own tests keep running against the pin. Moving the pin is the port of those commits."""
    d = PIN.drift(PINNED)
    assert not d, PIN.drift_message(d)


def test_drift():
    """The port's constants and texts are production's at the pin (the modules read as text / imported, nothing executed beyond
    import)."""
    SDO, PDO, PDROP = _prod()
    DO, C = _DO(), _cfg()
    c = C.catalog_omission
    assert tuple(c.PROPAGATE) == tuple(PDO.PROPAGATE), (c.PROPAGATE, PDO.PROPAGATE)
    assert {g: list(v) for g, v in C.instrument.SUBBAND_BANDS.items()} == PDO.GROUPS
    assert c.SIGMA == PDO.SIGMA and c.TENMIN_FRAME_RMS == PDO.FRAME_RMS
    # the one recorded departure: the port reads the deep record through the run's POINTER, production's
    # sublst_deep_omission.py:28 names the real directory that serve --tier deep --stages convert moves (flagged: an
    # exopipe_ops change); any other difference is drift
    assert c.REFUSALS == DEEP_RUN_POINTER.get(PDO.REFUSALS, PDO.REFUSALS), (c.REFUSALS, PDO.REFUSALS)
    assert tuple(c.SNAPSHOT_TIERS) == tuple(SDO.TIERS) and C.paths.SNAPSHOT_FLEET_OUT == SDO.PROTO
    assert os.path.join(C.paths.SUBLST_ROOT) == PDO.SL and C.paths.TRANSIENTS_ROOT == PDO.RUNS
    src_s = _ops_src('snapshot_deep_omission.py')
    src_t = _ops_src('sublst_deep_omission.py')
    src_d = _ops_src('sublst_deep_omission_drop.py')
    src_v = _ops_src('snapshot_combined_view.py')
    for txt, where in ((DO.PASSES, src_s), (DO.RMS_ABOVE, src_s), (DO.RATE_HIGH, src_s), (DO.PASSES, src_t), (DO.RMS_ABOVE, src_t),
                       (DO.RATE_HIGH, src_t), (DO.TENMIN_NO_WINDOWS, src_t), (DO.TENMIN_NIGHT_ABSENT, src_t),
                       (DO.SANITY_MEANING, src_s), (DO.SANITY_MEANING, src_t), (DO.SNAPSHOT_PARTIAL_NOTE, src_v),
                       ("% (', '.join(sorted(why)), g)", src_s), ("'member ' + ', '.join(sorted(why))", src_s),
                       ("'member ' + ', '.join(sorted(why))", src_t), ("'%s %s' % (r['band'], r['verdict'])", src_s),
                       ("'%s %s' % (r['band'], r['verdict'])", src_t), ("'%s: %s' % (r.get('gates', ''), r.get('reason', ''))", src_d),
                       ("' | '.join(WHY[o])", src_d)):
        assert txt in where, txt
    # the rate definitions (string literals of production's code, read with ast) and the record names
    import ast
    lit = {}
    for name, src in (('s', src_s), ('t', src_t)):
        for n in ast.walk(ast.parse(src)):
            if isinstance(n, ast.Assign) and len(n.targets) == 1:
                t = n.targets[0]
                sl = (t.slice.value if isinstance(t.slice, ast.Index) else t.slice) if isinstance(t, ast.Subscript) else None
                k = t.id if isinstance(t, ast.Name) else (sl.value if isinstance(sl, ast.Constant) else None)
                if k in ('RATE_DEF', 'rate_definition') and isinstance(n.value, (ast.Constant, ast.JoinedStr)):
                    lit[(name, k)] = ast.literal_eval(n.value)
    assert lit[('s', 'rate_definition')] == DO.SNAPSHOT_RATE_DEF and lit[('t', 'RATE_DEF')] == DO.TENMIN_RATE_DEF, lit
    for T, sfx in (('10s', ''), ('1min', '_1min')):
        assert c.SNAPSHOT_NOISE[T].format(band='46MHz', stokes='V') == 'noise_%s_%s_median%s.csv' % ('46MHz', 'V', sfx)
    assert "'noise_%s_%s_median%s.csv' % (band, S, '' if T == '10s' else '_1min')" in src_s
    assert c.SNAPSHOT_MEMBERS.format(stokes='I') == 'wideband_members_%s.csv' % 'I' and "'wideband_members_%s.csv' % S" in src_s
    assert c.TENMIN_RUN.format(hh='05', arm='B') == 'Run_SLST%sB' % '05' and "'Run_SLST%sB' % lst[:-1]" in src_t
    # the parameterized texts render production's words
    assert DO.snapshot_absent_reason('10s') == ('no searched %s data of this night, band and Stokes in the tier (nothing to drop)'
                                                % '10s')
    assert "no searched %s data of this night, band and Stokes in the tier (nothing to drop)" in src_s
    # the member reasons since dde1760: per image (the frame exception) and fail closed (no member table)
    flat_s = src_s.replace("'\n                                      '", '')
    assert ("'wideband-member: %s this night - omitted only in the %s images that include it (frame exception)'" in src_s and
            DO.snapshot_member_image_reason('%s', '%s') == 'wideband-member: %s this night - omitted only in the %s images that '
                                                          'include it (frame exception)')
    assert ('wideband-member: %s this night - the cell has no wideband member table (searched before 2026-10-07): every %s '
            'image of the night is taken to include it (fail closed)') in flat_s and \
        DO.snapshot_member_failclosed_reason('%s', '%s') == ('wideband-member: %s this night - the cell has no wideband member '
                                                             'table (searched before 2026-10-07): every %s image of the night is '
                                                             'taken to include it (fail closed)')
    assert DO.snapshot_member_reason('46MHz OMIT', 'Green') == ("wideband-member: %s this night, a member of the cell's %s frames"
                                                                 % ('46MHz OMIT', 'Green'))      # before dde1760 (old tables)
    # the gate pairing (dde1760, both tiers) and the rate population (dbc40a6)
    assert "gs = sorted(gates, key=lambda g: g[0])" in src_s and "gs = sorted(gates, key=lambda g: g[0])" in src_t
    assert "deep_value=';'.join(g[1] for g in gs), deep_threshold=';'.join(g[2] for g in gs)" in src_s
    assert 'inview = (lambda nt: True) if cells is None else (lambda nt: "%s_%s" % (lst, nt) in cells)' in src_s
    assert DO.tenmin_member_reason('46MHz OMIT') == 'wideband-member: %s this night, in the WBMEMB of its wideband windows' % '46MHz OMIT'
    assert "wideband-member: %s this night, in the WBMEMB of its wideband windows" in src_t
    # the patterns of keys: snapshot_combined_view CIDK / PANEL, sublst_deep_omission_drop CID
    assert DO.SNAP_CID.pattern in src_v and DO.SNAP_PANEL.pattern in src_v and DO.TENMIN_CID.pattern in src_d
    assert DO.MEMBER_SOURCE.pattern in src_v
    assert 'RATE FLOOR' in src_t and '1.0 / max(nwm, 1.0)' in src_t and c.RATE_FLOOR_PER_NIGHT == 1.0
    assert "x['band'] != '18MHz'" in src_t and "r['band'] != '18MHz'" in src_s and tuple(c.WIDEBAND_EXCEPT) == ('18MHz',)
    assert "x['verdict'] in ('OMIT', 'ABSENT')" in src_t and "r['verdict'] in ('OMIT', 'ABSENT')" in src_s
    assert tuple(c.WIDEBAND_MEMBER_VERDICTS) == ('OMIT', 'ABSENT')     # production's value (pending Gregg; Q review F3)


def test_snapshot():
    """The port = production's own code on a synthetic world; hand-checked keys; per-tier consequences."""
    DO = _DO()
    root, rdir, proto, runs = snapshot_world()
    out = os.path.join(root, 'port')
    summ = DO.run_snapshot(runs, out, rdir=rdir, proto=proto)
    DEC, REC, n_all, prod_kept = prod_snapshot(runs, rdir, proto, root)
    assert filecmp.cmp(os.path.join(out, 'deep_omission.csv'), os.path.join(root, 'prod_deep_omission.csv'), shallow=False), \
        'decision tables differ'
    rec = _rows(os.path.join(out, 'deep_omission_dropped.csv'))
    K = lambda r: (r['batch'], r['identity'], r['cand_id'], r['lst'], r['band'], r['night'], r['stokes'], r['tier'], r['snr'])
    port_det = collections.Counter(K(r) for r in rec if r['kind'] == 'detection')
    prod_det = collections.Counter(K(r) for r in REC if r['kind'] == 'detection')
    assert port_det == prod_det and sum(port_det.values()) == summ['omitted'] > 0, (len(port_det), len(prod_det))
    assert {(r['batch'], r['identity']) for r in rec if r['kind'] == 'identity dropped'} == \
        {(r['batch'], r['identity']) for r in REC if r['kind'] == 'identity dropped'}
    assert summ['served'] == n_all and summ['kept'] == n_all - summ['omitted'] - summ['card2'] - summ['elevation']
    c2r = collections.Counter(K(r) for r in REC if r['kind'] == 'card2 detection')
    assert collections.Counter(K(r) for r in rec if r['kind'] == 'card2 detection') == c2r and sum(c2r.values()) == summ['card2'] > 0
    # the exact elevation floor (4dec088f / e282055e): J0000+0005's 06 h 10-s and 1-min detections and J0000+0007's 06 h 10-s V
    # frame Card 2 did not flag removed (production's record, detection for detection); the frame Card 2 flagged is Card 2's
    # (counted below the floor too); J0000+0006 (dec +89 deg) and the 05 h detections kept
    elr = collections.Counter(K(r) for r in REC if r['kind'] == DO.ELEV_KIND)
    assert collections.Counter(K(r) for r in rec if r['kind'] == DO.ELEV_KIND) == elr and \
        sum(elr.values()) == summ['elevation'] == 3, (elr, summ['elevation'])
    assert sorted((k[1], k[3], k[6], k[7]) for k in elr) == [('J0000+0005', '06h', 'I', '10s'), ('J0000+0005', '06h', 'I', '1min'),
                                                             ('J0000+0007', '06h', 'V', '10s')], elr
    assert any(r['kind'] == 'card2 detection' and r['identity'] == 'J0000+0007' and r['lst'] == '06h' for r in rec), rec
    ec = summ['elev_exact_counts']
    assert (ec['below_floor_records'], ec['below_floor_served'], ec['below_floor_1min_first_block'], ec['removed_from_view'],
            ec['readmit_candidates_listed'], ec['chain_floor_removed_records']) == (4, 4, 1, 3, 0, 0), ec
    assert ec['below_floor_by_tier_stokes'] == {'10s_I': 1, '10s_V': 2, '1min_I': 1} and ec['rows'] == n_all and \
        ec['rows_10s'] + ec['rows_1min'] == n_all and ec['floor_deg'] == 30.0, ec
    for J in ('J0000+0005', 'J0000+0007'):
        assert any(r['kind'] == 'source partial' and r['identity'] == J and 're-pointed to 05h_' in r['note'] for r in rec), (J, rec)
    # hand-checked decisions
    D = _dec_by_key(_rows(os.path.join(out, 'deep_omission.csv')))
    one = lambda k, kind='decision': [r for r in D[k] if (r['gates'].startswith('member ')) == (kind == 'member')]
    r = one(('05h', '46MHz', NIGHTS[0], 'I', '10s'))[0]
    assert (r['verdict'], r['reason'], r['rms_pass']) == ('OMIT', DO.RMS_ABOVE, '0'), r            # the noisy night
    assert not D[('05h', '46MHz', NIGHTS[0], 'V', '10s')]                                          # searchtier: its Stokes only
    assert not D[('05h', '46MHz', NIGHTS[2], 'I', '10s')]                                          # an older attempt: not read
    assert not D[('05h', '46MHz', NIGHTS[5], 'V', '10s')]                                          # stale_input: not propagated
    assert one(('05h', '46MHz', NIGHTS[3], 'I', '1min')) and one(('05h', '46MHz', NIGHTS[3], 'V', '1min'))   # beam: both
    r = one(('05h', '46MHz', NIGHTS[1], 'V', '1min'))[0]
    assert (r['verdict'], r['reason'], r['rms_pass'], r['rate_pass']) == ('OMIT', DO.RATE_HIGH, '1', '0'), r   # the rate case
    assert one(('05h', '18MHz', NIGHTS[0], 'V', '10s')) and not one(('05h', '18MHz', NIGHTS[0], 'I', '10s'))   # sanity_V: V
    for T in ('10s', '1min'):                                                                      # 18 MHz never omits Red
        for S in ('I', 'V'):
            for m in one(('05h', 'Red', NIGHTS[0], S, T), 'member'):
                assert '18MHz' not in m['gates'], m
    r = one(('05h', '55MHz', NIGHTS[7], 'I', '10s'))[0]
    assert (r['verdict'], r['reason']) == ('ABSENT', DO.snapshot_absent_reason('10s')), r            # no record of the night
    m = one(('05h', 'Green', NIGHTS[7], 'I', '10s'), 'member')                                     # ABSENT member -> Green
    assert m and '55MHz ABSENT' in m[0]['gates'] and m[0]['verdict'] == 'OMIT', m
    r = one(('06h', '27MHz', NIGHTS[1], 'I', '10s'))[0]
    assert (r['verdict'], r['tier_rms_threshold'], r['rms_pass']) == ('OMIT', 'nan', '0'), r         # fewer than 3 nights
    assert one(('05h', 'Green', NIGHTS[2], 'V', '10s'))                                            # a deep-refused group night
    # per-tier consequences, the rule written out: J0000+0001 dropped, J0000+0002's 46 MHz I 10-s source re-pointed
    kinds = collections.Counter(r['kind'] for r in rec)
    assert kinds['identity dropped'] >= 1 and kinds['source dropped'] >= 1 and kinds['member row'] >= 1 and kinds['panel'] >= 1
    part = [r for r in rec if r['kind'] == 'source partial' and r['identity'] == 'J0000+0002']
    assert part and 're-pointed to 05h_%s_46MHz_I_10s' % NIGHTS[1] in part[0]['note'], part
    assert any(r['kind'] == 'source dropped' and r['identity'] == 'J0000+0001' and r['note'] == 'identity left with no detection'
               for r in rec)
    dec_ = _rows(os.path.join(out, 'deep_omission.csv'))
    OM, OMWB = DO.omitted_keys(dec_), DO.omitted_wb(dec_)
    for r in rec:
        if r['kind'] in ('panel', 'detection') or (r['kind'] == 'member row' and r['lst']):
            k = (r['lst'], r['band'], r['night'], r['stokes'], r['tier'])
            assert k in OM or k in OMWB, r                                  # a whole-night key, or a per-image one (dde1760)
    assert any(k[1] in ('Red', 'Green') for k in OMWB), sorted(OMWB)[:3]        # the world has per-image member rows
    assert any(r['kind'] == 'detection' and (r['lst'], r['band'], r['night'], r['stokes'], r['tier']) in OMWB for r in rec)
    # the content tests of both classes and the per-instant test pass on the stage's products
    from exopipe.phase3.core import validate
    for cls, p in (('omission_decisions', 'deep_omission.csv'), ('omission_record', 'deep_omission_dropped.csv')):
        for t in validate.run(cls, os.path.join(out, p), tier='snapshot'):
            assert t['passed'], t
    pi = [t for t in validate.run('omission_record', os.path.join(out, 'deep_omission_dropped.csv')) if t['name'].endswith('per_instant')]
    assert pi and pi[0]['passed'] and pi[0]['value'] > 0, pi
    # the kept product (Q review F2): its kept detections ARE production's step 0 clusters, and its content test passes
    kp = _rows(os.path.join(out, 'deep_omission_kept.csv'))
    port_kept = collections.Counter((r['batch'], r['identity'], r['cand_id'], r['ra_peak'], r['dec_peak']) for r in kp
                                    if r['kind'] == 'detection kept')
    assert port_kept == prod_kept and sum(port_kept.values()) == summ['kept'] > 0, (sum(port_kept.values()), sum(prod_kept.values()))
    for t in validate.run('omission_kept', os.path.join(out, 'deep_omission_kept.csv'), tier='snapshot'):
        assert t['passed'] and t['value'] == summ['kept'], t
    rp = [r for r in kp if r['kind'] == 'source re-pointed' and r['identity'] == 'J0000+0002']
    # dbc40a6: the new best is the kept detection of largest |S/N| (cand_id / snr of the row, named in the note), the survivors
    # row's best_cand_id '<identity>_<lst>_<date>_<band>'
    assert rp and rp[0]['cand_id'] == part[0]['note'].split('re-pointed to ')[1].split(' ')[0], rp
    assert json.loads(rp[0]['fields'])['best_cand_id'] == 'J0000+0002_05h_%s_46MHz' % NIGHTS[1], rp


# ---------------------------------------------------------------------------------------------------------------------
# a synthetic 10-minute world
# ---------------------------------------------------------------------------------------------------------------------

def tenmin_world(name='tenmin', seed=11):
    """SUBLST root (tenmin_root_x2/<LST>_<band>/frames.csv + window files, search_B/.../v_deep_images.csv), the window-rms
    table, the published runs Run_SLST<hh>B (master_catalog.csv, member tables) and Green wideband windows with WBMEMB."""
    import numpy as np
    from astropy.io import fits
    root = _fresh(name)
    rng = random.Random(seed)
    sl, tr = os.path.join(root, 'sublst'), os.path.join(root, 'transients')
    rdir = refusal_record(os.path.join(root, 'refusals'))
    frms = []
    served = collections.defaultdict(list)
    for lst in ('05h', '06h'):
        for band in SUBBANDS + ('Red', 'Green'):
            fr = []
            for ni, night in enumerate(NIGHTS):
                if (lst, band, ni) == ('05h', '55MHz', 7) or (lst == '06h' and band == '27MHz' and ni > 1):
                    continue
                for b in range(3):
                    key = f'{night}T{b:02d}'
                    for S in ('I', 'V'):
                        p = os.path.join(sl, 'tenmin_root_x2', f'{lst}_{band}', 'subtracted', f'{key}_{S}_sub_{band}.fits')
                        os.makedirs(os.path.dirname(p), exist_ok=True)
                        h = fits.Header()
                        if band == 'Green':
                            h['WBMEMB'] = '46MHz,55MHz' if ni != 3 else '55MHz'
                        fits.writeto(p, np.zeros((2, 2), 'float32'), h, overwrite=True)
                        st = os.stat(p)
                        rms = 1.0 + 0.05 * rng.random() if not (lst, band, S, ni) == ('05h', '46MHz', 'I', 0) else 4.0
                        frms.append(dict(path=p, size=st.st_size, mtime=int(st.st_mtime), rms='%.6f' % rms))
                        fr.append(dict(key=key, date=night, bin=b, stokes=S, src='', sub_path=p))
                        if rng.random() < 0.3:
                            served[lst].append(dict(band=band, date=key, stokes=S))
            _wcsv(os.path.join(sl, 'tenmin_root_x2', f'{lst}_{band}', 'frames.csv'), ['key', 'date', 'bin', 'stokes', 'src', 'sub_path'], fr)
            for S in ('I', 'V'):
                _wcsv(os.path.join(sl, 'search_B', f'{lst}_{band}_{S}', 'transients', f'Run_SLST{lst[:2]}B', 'v_deep_images.csv'),
                      ['date'], [dict(date=x['key']) for x in fr if x['stokes'] == S])
    for k in range(40):                                                           # the rate case: 05h 46 MHz V night 2
        served['05h'].append(dict(band='46MHz', date=f'{NIGHTS[1]}T00', stokes='V'))
    for lst in ('05h', '06h'):
        R = os.path.join(tr, f'Run_SLST{lst[:2]}B')
        rows = [dict(r, cand_id=f"{r['stokes']}1_{lst}_{r['date']}_{r['band']}_{i:04d}") for i, r in enumerate(served[lst])]
        _wcsv(os.path.join(R, 'master_catalog.csv'), ['cand_id', 'band', 'date', 'stokes'], rows)
        for S in ('I', 'V'):
            for T, bands in (('sb', SUBBANDS), ('wb', ('Red', 'Green'))):
                for band in bands:
                    mem = [dict(source_id=f'J{i:04d}_{band}', cand_id=r['cand_id'], band=band, det_snr='7')
                           for i, r in enumerate(rows) if r['stokes'] == S and r['band'] == band]
                    _wcsv(os.path.join(R, f'source_catalogs_{S}_{T}', f'{band}_source_members.csv'),
                          ['source_id', 'cand_id', 'band', 'det_snr'], mem)
    _wcsv(os.path.join(root, 'page_context_frames.csv'), ['path', 'size', 'mtime', 'rms'], frms)
    set_job_rule(sl, 'configured')          # searched under each LST's configured rule (G12 reads each job's size_rule.json)
    return root, rdir, sl, tr, os.path.join(root, 'page_context_frames.csv')


_ENV_REC = {}


def by_lst(rule, lsts=None):
    """search_sublst.SIZE_RULE_BY_LST with ``rule`` at ``lsts`` (every LST when None), the committed rule elsewhere."""
    m = dict(_cfg().search_sublst.SIZE_RULE_BY_LST)
    m.update({L: rule for L in (lsts or m)})
    return m


def _envelope_record(S):
    """The configured 10-minute envelope's run record of Stokes ``S`` (lib/search/size_rule.configured_record of an LST under 'envelope';
    loaded once)."""
    if S not in _ENV_REC:
        from exopipe.phase3.lib.search import size_rule as SZ
        C = _cfg()
        with Patch((C.search_sublst, 'SIZE_RULE_BY_LST', by_lst('envelope'))):
            _ENV_REC[S] = SZ.configured_record('10min', '05h', S)
    return dict(_ENV_REC[S])


def set_job_rule(sl, rule, lsts=None):
    """Every 10-minute search job of the fixture (sl/search_B/<lst>_<band>_<S>/transients/Run_SLST<hh>B) searched under
    ``rule``: 'envelope' writes its size_rule.json (the engine's record), 'production' removes it (production writes none),
    'configured' the rule its LST has in the configuration (search_sublst.SIZE_RULE_BY_LST, as it stands when called)."""
    from exopipe.phase3.lib.search import size_rule as SZ
    for d in glob.glob(os.path.join(sl, 'search_B', '*_*_[IV]', 'transients', 'Run_SLST*B')):
        lst, _band, S = os.path.basename(os.path.dirname(os.path.dirname(d))).split('_')
        if lsts and lst not in lsts:
            continue
        rec = _envelope_record(S) if (SZ.lst_rule(lst) if rule == 'configured' else rule) == 'envelope' else None
        p = os.path.join(d, SZ.RUN_RECORD)
        if rec is None:
            if os.path.exists(p):
                os.remove(p)
        else:
            with open(p, 'w') as f:
                json.dump(rec, f, indent=1, sort_keys=True)


def test_tenmin():
    """The port = production's sublst_deep_omission.decide (roots patched) byte for byte; the detections the merge drop removes
    = production's sublst_deep_omission_drop.filter_rows on every member table."""
    DO, C = _DO(), _cfg()
    SDO, PDO, PDROP = _prod()
    root, rdir, sl, tr, frms = tenmin_world()
    lsts = ['05h', '06h']
    os.makedirs(os.path.join(root, 'prodcache'))           # production's driver makes it (sublst_cumulative.sh mkdir -p)
    with Patch((PDO, 'SL', sl), (PDO, 'RUNS', tr), (PDO, 'FRAME_RMS', frms), (PDO, '_FR', None), (PDO, '_WBW', {}), (PDO, '_WBM', {})):
        prows = []
        for L in lsts:
            prows += PDO.decide(L, rdir, os.path.join(root, 'prodcache'))
    for r in prows:
        r['rate_definition'] = DO.TENMIN_RATE_DEF
    with open(os.path.join(root, 'prod.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(prows[0]))
        w.writeheader()
        w.writerows(prows)
    with Patch((C.paths, 'SUBLST_ROOT', sl), (C.paths, 'TRANSIENTS_ROOT', tr)):
        summ = DO.run_tenmin(lsts, os.path.join(root, 'port'), rdir=rdir, seed_dir='', frame_rms=frms)
    assert filecmp.cmp(os.path.join(root, 'prod.csv'), os.path.join(root, 'port', 'deep_omission.csv'), shallow=False), \
        'decision tables differ'
    assert summ['window_rms'].get('page-context', 0) > 0 and not summ['window_rms'].get('recomputed'), summ['window_rms']
    rows = _rows(os.path.join(root, 'port', 'deep_omission.csv'))
    V = {(r['lst'], r['band'], r['night'], r['stokes'], r['gates'].startswith('member')): r for r in rows}
    assert V[('05h', '46MHz', NIGHTS[0], 'I', False)]['verdict'] == 'OMIT'
    assert V[('05h', '46MHz', NIGHTS[1], 'V', False)]['reason'] == DO.RATE_HIGH
    assert V[('05h', '55MHz', NIGHTS[7], 'I', False)]['reason'] == DO.TENMIN_NIGHT_ABSENT
    g = V.get(('05h', 'Green', NIGHTS[7], 'I', True))
    assert g and '55MHz ABSENT' in g['gates'], g                        # by the windows' own WBMEMB card
    assert ('05h', 'Green', NIGHTS[3], 'I', True) not in V or '46MHz' not in V[('05h', 'Green', NIGHTS[3], 'I', True)]['gates']
    # the merge drop's detections: production's filter_rows over every member table = the stage's record
    PDROP.OM.clear()
    PDROP.WHY.clear()
    del PDROP.REC[:]
    PDROP.CNT.clear()
    PDROP._CTX.clear()
    PDROP.load(os.path.join(root, 'port', 'deep_omission.csv'))
    for L in lsts:
        R = os.path.join(tr, f'Run_SLST{L[:2]}B')
        for S in ('I', 'V'):
            for T in ('sb', 'wb'):
                d = os.path.join(R, f'source_catalogs_{S}_{T}')
                for nm in sorted(os.listdir(d)):
                    PDROP.filter_rows(L, R, f'source_catalogs_{S}_{T}/{nm}', _rows(os.path.join(d, nm)))
    want = collections.Counter((r['lst'], r['stokes'], r['view'], r['source_id'], r['band'], r['cand_id'], r['night'], r['why'])
                               for r in PDROP.REC if r['kind'] == 'detection')
    got = collections.Counter((r['lst'], r['stokes'], r['view'], r['source_id'], r['band'], r['cand_id'], r['night'], r['why'])
                              for r in _rows(os.path.join(root, 'port', 'deep_omission_dropped.csv')))
    assert want == got and sum(got.values()) == summ['omitted'] > 0, (sum(want.values()), sum(got.values()))
    from exopipe.phase3.core import validate
    for cls, p in (('omission_decisions', 'deep_omission.csv'), ('omission_record', 'deep_omission_dropped.csv')):
        for t in validate.run(cls, os.path.join(root, 'port', p), tier='sublst'):
            assert t['passed'], t


def deep_attempts(sout, rdir, lsts=('05h', '06h'), drop=(), unregistered=(), tag=TAG, host='testhost'):
    """The per-hour deep search's published attempts of every cell of ``lsts`` under its out root ``sout``, as it writes them
    (lib/search/deep_step.py: <sout>/attempts/<cell>_<S>_<tag>/transients/Run_<label>/, the register <sout>/published_<S>.csv
    of lines cell,host,tag): each attempt holds the cell's refusal files of the merged record ``rdir`` (both Stokes' rows, as
    a search attempt writes them, the older attempt's rows above) and an image ledger with a row of every night and Stokes.
    ``drop``: (cell, night) pairs the attempts hold no record of (no image row, no refusal row); ``unregistered``: cells with
    no register line (no published attempt). Every subband of the band groups has its cell (the search searches them all);
    ``tag``, ``host``: the attempts' tag and the register's host."""
    label = _cfg().search.RUN_LABEL
    shutil.rmtree(sout, ignore_errors=True)
    members = sorted({m for g in ('Red', 'Green') for m in _cfg().instrument.SUBBAND_BANDS[g]} - set(SUBBANDS))
    for S in ('I', 'V'):
        reg = []
        for lst in lsts:
            for band in SUBBANDS + tuple(members) + ('Red', 'Green'):
                cell = f'{lst}_{band}'
                d = os.path.join(sout, 'attempts', f'{cell}_{S}_{tag}', 'transients', f'Run_{label}')
                os.makedirs(os.path.join(d, 'refusals'))
                for p in glob.glob(os.path.join(rdir, f'{cell}_*_excluded.csv')):
                    with open(p, newline='') as f:
                        rows = [r for r in csv.reader(f) if r and (cell, r[2]) not in drop]
                    with open(os.path.join(d, 'refusals', os.path.basename(p)), 'w', newline='') as f:
                        csv.writer(f).writerows(rows)
                _wcsv(os.path.join(d, 'v_deep_images.csv'), ['lst', 'scope', 'stokes', 'date'],
                      [dict(lst=lst, scope=band, stokes=S, date=n) for n in NIGHTS if (cell, n) not in drop])
                if cell not in unregistered:
                    reg.append(f'{cell},{host},{tag}\n')
        with open(os.path.join(sout, f'published_{S}.csv'), 'w') as f:
            f.writelines(reg)
    return sout


def _c_prop():
    return tuple(_cfg().catalog_omission.PROPAGATE)


def _csv_rows(p):
    with open(p, newline='') as f:
        return [r for r in csv.reader(f)]


_REFUSED = object()                  # deep_omission.refuse raises core.record.Refusal in the package


def test_tenmin_append_night():
    """append_night (the per-hour item's omit unit): a table that predates one night of an LST - the full table without the
    night's rows, its coverage record without the night's cells - with that night appended (rated on an all-nights directory
    without the night plus the night's own directory) holds production's rows of the night (the full table's: run_tenmin =
    production's decide, test_tenmin), after the predating table's bytes, unchanged; its coverage record holds the night's
    cells as the full one does; a second append appends nothing. The night's deep refusals are read ONLY where the per-hour
    deep search writes them (its published attempts, deep_attempts; the merged record catalog_omission.REFUSALS is absent):
    a night with refusals there gets production's OMIT and ABSENT rows; a night searched clean gets no row and its detections
    are kept; a cell of the night's detections the attempts hold no record of (no image row and no refusal row of the night,
    or no published attempt) REFUSES (G18), never kept by default. Refusals: a parent changed since recorded, a night decided
    in part, detections of another night, an ABSENT verdict over detections (G6)."""
    DO, C = _DO(), _cfg()
    from exopipe.phase3.core import validate
    from exopipe.phase3.lib.catalog.wraps import builder_grouping as BG
    root, rdir, sl, tr, frms = tenmin_world('tenmin_append')
    sout = deep_attempts(os.path.join(root, 'search_out'), rdir)            # the per-hour deep search's own record
    with Patch((C.paths, 'SUBLST_ROOT', sl), (C.paths, 'TRANSIENTS_ROOT', tr), (C.paths, 'OPS_ROOT', os.path.join(root, 'ops')),
               (C.catalog_omission, 'REFUSALS', os.path.join(root, 'no_merged_record'))):
        DO.run_tenmin(['05h', '06h'], os.path.join(root, 'full'), rdir=rdir, seed_dir='', frame_rms=frms)
        full = os.path.join(root, 'full', 'deep_omission.csv')
        frows, fcov = _rows(full), _rows(BG.cells_path(full))
        per = collections.Counter((r['lst'], r['night']) for r in frows)
        L, N = max(sorted(per), key=lambda k: per[k])                       # the (LST, night) with the most decisions

        def predating(name, lst, night, extra=()):
            """the full table without the night's rows and its coverage record without the night's cells (+ extra)"""
            d = os.path.join(root, name)
            os.makedirs(d, exist_ok=True)
            p = os.path.join(d, 'deep_omission.csv')
            with open(p, 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(frows[0]))
                w.writeheader()
                w.writerows(r for r in frows if (r['lst'], r['night']) != (lst, night))
            cells = {(r['lst'], r['band'], r['night'], r['stokes']): int(r['detections']) for r in fcov
                     if (r['lst'], r['night']) != (lst, night)}
            cells.update(extra)
            BG.write_cells(p, cells)
            return BG.Omission(p).ref()

        def split(lst, night, name):
            """the LST's all-nights directory without the night, and the night's own directory"""
            mc = _rows(os.path.join(tr, f'Run_SLST{lst[:2]}B', 'master_catalog.csv'))
            F, D = os.path.join(root, name, 'F'), os.path.join(root, name, 'night')
            _wcsv(os.path.join(F, 'master_catalog.csv'), list(mc[0]), [r for r in mc if r['date'][:10] != night])
            _wcsv(os.path.join(D, 'master_catalog.csv'), list(mc[0]), [r for r in mc if r['date'][:10] == night])
            return F, D

        par = predating('pred', L, N)
        F, D = split(L, N, 'split')
        out = os.path.join(root, 'split', 'night', DO.APPEND_DIR)
        kw = dict(search_out=sout, seed_dir='', frame_rms=frms)
        summ = DO.append_night(par, L, N, D, out, lst_dirs={L: F}, **kw)
        new = os.path.join(out, 'deep_omission.csv')
        want = [r for r in frows if (r['lst'], r['night']) == (L, N)]
        got = _rows(new)
        with open(par['path'], 'rb') as f, open(new, 'rb') as g:
            pb, nb = f.read(), g.read()
        assert summ['status'] == 'appended' and summ['appended_rows'] == len(want) == per[(L, N)] > 2, summ
        assert nb.startswith(pb) and got[len(got) - len(want):] == want, 'the night\'s rows are not production\'s'
        assert {r['verdict'] for r in want} >= {'OMIT'}, want
        # read where the per-hour search writes them: the view holds the merged record's rows of the night, nothing else
        assert summ['refusals'] == os.path.join(out, DO.ATTEMPT_VIEW) and summ['deep_search_roots'] == [sout], summ
        merged = sorted(tuple(r) for p in glob.glob(os.path.join(rdir, f'{L}_*_excluded.csv')) for r in _csv_rows(p)
                        if r and r[2] == N and r[-1] == TAG)
        view = sorted(tuple(r) for p in glob.glob(os.path.join(summ['refusals'], '*_excluded.csv')) for r in _csv_rows(p))
        assert view == merged and merged, (view, merged)
        mine = sorted({(r['lst'], r['band'], r['night'], r['stokes']) for r in fcov if (r['lst'], r['night']) == (L, N)
                       and int(r['detections'])})
        need = DO.proof_need({(k[1], k[3]) for k in mine})       # the night's cells and their band groups' members
        assert sorted(summ['searched']) == sorted(f'{b}/{S}' for b, S in need) and len(need) > len(mine), summ['searched']
        # the night's dropped record (production's columns), on the night with the most detections in OMIT cells: every
        # detection of the night in an OMIT cell of the full table, once; the full run's member rows of the night among them;
        # no re-judging at the omit unit (the night is not grouped yet); G12 ran (the LST's size rule recorded)
        Full = BG.Omission(full)
        # one parse per (path, sha256, cells_sha256) in a process, each instance with its own containers; the bytes are still
        # read and checked (a sha256 other than the recorded one REFUSES on a cached table too)
        parsed, cv = [], BG._cell_verdicts
        with Patch((BG, '_cell_verdicts', lambda rows: parsed.append(1) or cv(rows))):
            again = BG.Omission(full, Full.sha256, Full.cells_sha256)
            try:
                BG.Omission(full, '0' * 64)
                raise AssertionError('a cached table taken for another sha256')
            except BG.Refused as e:
                assert 'changed since' in str(e), e
        assert not parsed and again.keys == Full.keys and again.keys is not Full.keys and again.rows == Full.rows, parsed
        hit = collections.Counter((k[0], k[2]) for k in Full.keys if int(Full.detections.get(k) or 0) > 0)
        Ld, Nd = hit.most_common(1)[0][0]
        Fd, Dd = split(Ld, Nd, 'splitd')
        sd = DO.append_night(predating('predd', Ld, Nd), Ld, Nd, Dd, os.path.join(root, 'splitd', 'night', DO.APPEND_DIR),
                             lst_dirs={Ld: Fd}, **kw)
        dets = {(r['cand_id'], k[3]) for _p, r, k in DO.dir_rows(Dd, DO.Reader()) if k in Full.keys}
        drec = _rows(sd['dropped'])
        assert sorted((r['cand_id'], r['stokes']) for r in drec) == sorted(dets) and drec, (len(dets), len(drec))
        assert all(r['kind'] == 'detection' and (r['lst'], r['night']) == (Ld, Nd) and r['why'] and not r['source_id']
                   for r in drec), drec[:2]
        fdet = {(r['cand_id'], r['stokes']) for r in _rows(os.path.join(root, 'full', 'deep_omission_dropped.csv'))
                if r['kind'] == 'detection' and (r['lst'], r['night']) == (Ld, Nd)}
        assert fdet and fdet <= dets, (len(fdet), sorted(fdet - dets)[:3])
        assert sd['omitted'] == len(drec) and sd['rejudged'] is None and sd['rejudge'] == DO.NIGHT_REJUDGE, sd
        rl = _cfg().search_sublst.SIZE_RULE_BY_LST[Ld]               # the night's LST's rule, as committed
        assert sd['rejudge_size_gate'] == dict(rule=rl, gate_beams={'envelope': 'inf', 'production': '1.7'}[rl],
                                               lst_rules={Ld: DO.tenmin_rule_check([Ld])[Ld]}) and \
            DO.tenmin_rule_check([Ld])[Ld] == rl, sd['rejudge_size_gate']
        assert _rows(sd['table']['path'])[-sd['appended_rows']:] == [r for r in frows if (r['lst'], r['night']) == (Ld, Nd)]
        V = BG.Omission(new)
        assert V.extends(par) == '' and V.night_refusal(L, N) == ''
        cov = lambda rows, l=L, n=N: {(r['lst'], r['band'], r['night'], r['stokes']): (r['verdict'], r['detections'])
                                      for r in rows if (r['lst'], r['night']) == (l, n)}
        assert cov(_rows(BG.cells_path(new))) == cov(fcov), 'the night\'s cells differ from the full coverage record'
        for t in validate.run('omission_append', os.path.join(out, DO.APPEND_RECORD), tier='sublst'):
            assert t['passed'], t
        # a second append: nothing (the table already decides the night)
        again = DO.append_night(V.ref(), L, N, D, os.path.join(root, 'again'), lst_dirs={L: F}, **kw)
        assert again['status'] == 'covered' and again['table'] == V.ref() and not os.path.exists(os.path.join(root, 'again'))
        with open(new, 'rb') as g:
            assert g.read() == nb
        # G18: a cell of the night's detections the search holds no record of (neither an image row nor a refusal row of the
        # night), or one with no published attempt, REFUSES - nothing written; never kept by default
        b0, s0 = mine[0][1], mine[0][3]
        s18 = deep_attempts(os.path.join(root, 'search_out_18'), rdir, drop={(f'{L}_{b0}', N)})
        msg = _raises(_REFUSED, DO.append_night, par, L, N, D, os.path.join(root, 'r18'), lst_dirs={L: F},
                      **dict(kw, search_out=s18))
        assert (msg.startswith('G18') and f'{L}_{b0} Stokes {s0}: the image ledger' in msg
                and 'never kept by default' in msg), msg
        assert not os.path.exists(os.path.join(root, 'r18')), 'a refused append wrote'
        s18b = deep_attempts(os.path.join(root, 'search_out_18b'), rdir, unregistered={f'{L}_{b0}'})
        msg = _raises(_REFUSED, DO.append_night, par, L, N, D, os.path.join(root, 'r18b'), lst_dirs={L: F},
                      **dict(kw, search_out=s18b))
        assert msg.startswith('G18') and f'{L}_{b0} Stokes {s0}: no published deep attempt' in msg, msg
        # a refusal row of the night is proof too: a cell of the night's detections without its image rows of the night but with
        # a refusal row of the night (a gate that does not propagate, so the verdicts stay production's) is proven by it
        sref = deep_attempts(os.path.join(root, 'search_out_ref'), rdir)
        for S in ('I', 'V'):
            d = os.path.join(sref, 'attempts', f'{L}_{b0}_{S}_{TAG}', 'transients', f'Run_{C.search.RUN_LABEL}')
            _wcsv(os.path.join(d, 'v_deep_images.csv'), ['lst', 'scope', 'stokes', 'date'],
                  [r for r in _rows(os.path.join(d, 'v_deep_images.csv')) if r['date'] != N])
            with open(os.path.join(d, 'refusals', f'{L}_{b0}_stale_input_excluded.csv'), 'a', newline='') as f:
                csv.writer(f).writerow([L, b0, N, 'V product unreadable', TAG])
        assert 'stale_input' not in _c_prop(), 'the proof gate must not propagate'
        sr = DO.append_night(par, L, N, D, os.path.join(root, 'ref', DO.APPEND_DIR), lst_dirs={L: F},
                             **dict(kw, search_out=sref))
        assert _rows(sr['table']['path'])[len(got) - len(want):] == want, 'refusal-proven night: other rows'
        assert sr['searched'][f'{b0}/{s0}'] == ['refusal', f'{L}_{b0} stale_input'], sr['searched']
        # one mapping of gates to Stokes, load_refusals' (gate_stokes): a gate with an _V suffix other than sanity_V refuses
        # BOTH Stokes - a cell's Stokes I is proven by an epochgate_V row of the night alone; load_refusals reads it alike
        bI = next(k[1] for k in mine if k[3] == 'I')
        row = [L, bI, N, '9.9', '5.0', TAG]
        assert 'epochgate_V' not in _c_prop() and DO.gate_stokes('epochgate_V', row) == ['I', 'V']
        assert DO._covers('epochgate_V', row, 'I') and not DO._covers('sanity_V', row, 'I')
        sev = deep_attempts(os.path.join(root, 'search_out_ev'), rdir)
        for S in ('I', 'V'):
            d = os.path.join(sev, 'attempts', f'{L}_{bI}_{S}_{TAG}', 'transients', f'Run_{C.search.RUN_LABEL}')
            _wcsv(os.path.join(d, 'v_deep_images.csv'), ['lst', 'scope', 'stokes', 'date'],
                  [r for r in _rows(os.path.join(d, 'v_deep_images.csv')) if r['date'] != N])
            if S == 'V':                       # production's merge takes an _V gate from the Stokes V attempt
                with open(os.path.join(d, 'refusals', f'{L}_{bI}_epochgate_V_excluded.csv'), 'w', newline='') as f:
                    csv.writer(f).writerow(row)
        ev = os.path.join(root, 'ev', DO.APPEND_DIR)
        se = DO.append_night(par, L, N, D, ev, lst_dirs={L: F}, **dict(kw, search_out=sev))
        assert se['searched'][f'{bI}/I'] == ['refusal', f'{L}_{bI} epochgate_V'], se['searched']
        assert _rows(se['table']['path'])[len(got) - len(want):] == want, 'epochgate_V-proven night: other rows'
        for t in validate.run('omission_append', os.path.join(ev, DO.APPEND_RECORD), tier='sublst'):
            assert t['passed'], t
        rx = os.path.join(root, 'rx')
        os.makedirs(rx, exist_ok=True)
        with open(os.path.join(rx, f'{L}_{bI}_epochgate_V_excluded.csv'), 'w', newline='') as f:
            csv.writer(f).writerow(row)
        with Patch((C.catalog_omission, 'PROPAGATE', _c_prop() + ('epochgate_V',))):
            lr = DO.load_refusals(rx, L)
        assert sorted(lr) == [(bI, N, 'I'), (bI, N, 'V')], dict(lr)
        # G18 for a band group's members: a member subband of a group with detections on the night, the search with no
        # record of it on the night, REFUSES (its refusal rows would give the group's detections their consequence rows)
        G = C.instrument.SUBBAND_BANDS
        g0, gs0 = sorted((k[1], k[3]) for k in mine if k[1] in G)[0]
        m0 = sorted(m for m in G[g0] if m not in C.catalog_omission.WIDEBAND_EXCEPT and (L, m, N, gs0) not in mine
                    and not glob.glob(os.path.join(rdir, f'{L}_{m}_*_excluded.csv')))[0]
        swb = deep_attempts(os.path.join(root, 'search_out_wb'), rdir, drop={(f'{L}_{m0}', N)})
        msg = _raises(_REFUSED, DO.append_night, par, L, N, D, os.path.join(root, 'rwb'), lst_dirs={L: F},
                      **dict(kw, search_out=swb))
        assert (msg.startswith('G18') and f'{L}_{m0} Stokes {gs0}: the image ledger' in msg
                and "band groups' members" in msg), msg
        assert not os.path.exists(os.path.join(root, 'rwb')), 'a refused append wrote'
        # every site root of the search (search_roots: the chain's deep search writes to the default root of the node that ran
        # it, which no record names): another node's attempts are found; of two registers the NEWEST attempt is the published
        # one; two registers naming different attempts as the newest are not settled - G18
        site = os.path.join(root, 'collect', 'p3s5_collect_{host}')
        kn = dict(kw, search_out=None)
        with Patch((C.search_run, 'COLLECT_ROOT', site)):
            nA, nB = site.format(host='nodeA'), site.format(host='nodeB')
            deep_attempts(nB, rdir, host='nodeB')
            deep_attempts(nA, rdir, drop={(f'{L}_{b0}', N)}, tag=OLD, host='nodeA')
            assert DO.search_roots(None) == [nA, nB]
            sb = DO.append_night(par, L, N, D, os.path.join(root, 'site', DO.APPEND_DIR), lst_dirs={L: F}, **kn)
            assert sb['deep_search_roots'] == [nA, nB] and _rows(sb['table']['path'])[len(got) - len(want):] == want
            assert {os.path.dirname(os.path.dirname(a)) for v in sb['deep_attempts'].values() for a in v.values()} == {nB}
            deep_attempts(nA, rdir, drop={(f'{L}_{b0}', N)}, tag='20261010T000000', host='nodeA')
            msg = _raises(_REFUSED, DO.append_night, par, L, N, D, os.path.join(root, 'rA'), lst_dirs={L: F}, **kn)
            assert msg.startswith('G18') and f'{L}_{b0} Stokes {s0}: the image ledger {nA}/' in msg, msg
            deep_attempts(nA, rdir, host='nodeA')                    # the same tag as nodeB's: two attempts, one newest
            msg = _raises(_REFUSED, DO.append_night, par, L, N, D, os.path.join(root, 'rAB'), lst_dirs={L: F}, **kn)
            assert msg.startswith('G18') and 'is not settled' in msg and nA in msg and nB in msg, msg
            assert not os.path.exists(os.path.join(root, 'rA')) and not os.path.exists(os.path.join(root, 'rAB'))
        # a parent that decides the night on NO detection (decision rows only: the deep search refused cells of the night
        # before the tier rated a detection of it - served 13h 2025-01-08: ABSENT rows of 23, 27, 32 MHz and Red, no
        # detection): the night is rated now - neither G15 nor 'covered'; the full table's rows of the night follow the
        # parent's, which stay; each detection of the night is kept or dropped as the full table keeps or drops it
        DO.run_tenmin([L], os.path.join(root, 'nodet'), rdir=rdir, seed_dir='', frame_rms=frms, lst_dirs={L: F})
        T0 = BG.Omission(os.path.join(root, 'nodet', 'deep_omission.csv'))
        assert any((k[0], k[2]) == (L, N) for k in T0.cells) and not T0.rated_cells(L, N)
        assert 'decides it on no detection' in T0.night_refusal(L, N), T0.night_refusal(L, N)
        nu = os.path.join(root, 'nodet_n', DO.APPEND_DIR)
        su = DO.append_night(T0.ref(), L, N, D, nu, lst_dirs={L: F}, **kw)
        Vu = BG.Omission(su['table']['path'])
        assert su['status'] == 'appended' and su['parent_rows_of_night'] > 0 and Vu.extends(T0.ref()) == '', su
        assert Vu.rows[T0.decisions:] == want, 'the night rated on a parent with decision rows only: other rows'
        assert all((Vu.omitted(r['cand_id'], r['stokes']) is None) == (Full.omitted(r['cand_id'], r['stokes']) is None)
                   for _p, r, _k in DO.dir_rows(D, DO.Reader())), 'a detection kept or dropped otherwise than by the full table'
        for t in validate.run('omission_append', os.path.join(nu, DO.APPEND_RECORD), tier='sublst'):
            assert t['passed'], t
        # a night searched clean (06h has refusals on nights 2-3 only): no decision row, its cells covered, every detection kept
        Nc = NIGHTS[5]
        pc = predating('predc', '06h', Nc)
        Fc, Dc = split('06h', Nc, 'splitc')
        sc = DO.append_night(pc, '06h', Nc, Dc, os.path.join(root, 'splitc', 'night', DO.APPEND_DIR), lst_dirs={'06h': Fc},
                             **kw)
        Vc = BG.Omission(sc['table']['path'])
        dets = _rows(os.path.join(Dc, 'master_catalog.csv'))
        assert sc['status'] == 'appended' and sc['appended_rows'] == 0 and sc['appended_cells'] > 0 and dets, sc
        assert not [r for r in frows if (r['lst'], r['night']) == ('06h', Nc)], 'the fixture night is not clean'
        assert cov(_rows(BG.cells_path(sc['table']['path'])), '06h', Nc) == cov(fcov, '06h', Nc)
        assert all(Vc.omitted(r['cand_id'], r['stokes']) is None for r in dets), 'a detection of a clean night dropped'
        assert all(v[0] == 'image' for v in sc['searched'].values()) and Vc.extends(pc) == ''
        # refusals
        msg = _raises(_REFUSED, DO.append_night, dict(par, sha256='0' * 64), L, N, D, os.path.join(root, 'r1'),
                      lst_dirs={L: F}, **kw)
        assert 'changed since' in msg, msg                                    # the parent changed since recorded
        assert len(mine) >= 2, mine
        part = predating('part', L, N, extra={mine[0]: 1})
        msg = _raises(_REFUSED, DO.append_night, part, L, N, D, os.path.join(root, 'r2'), lst_dirs={L: F}, **kw)
        assert msg.startswith('G15') and 'only in part' in msg and '/'.join(mine[1]) in msg, msg
        D2, O = os.path.join(root, 'other_night'), [n for n in NIGHTS if n != N][0]
        mc = _rows(os.path.join(D, 'master_catalog.csv'))
        _wcsv(os.path.join(D2, 'master_catalog.csv'), list(mc[0]),
              mc + [dict(mc[0], cand_id=f'I1_{L}_{O}T00_46MHz_9999', date=f'{O}T00', band='46MHz', stokes='I')])
        msg = _raises(_REFUSED, DO.append_night, par, L, N, D2, os.path.join(root, 'r3'), lst_dirs={L: F}, **kw)
        assert msg.startswith('G14') and f'outside the night {N} of {L}' in msg, msg
        # 05h night 8: 55 MHz refused by the deep search (nightimage, in its attempt) with no window in the tier: ABSENT, as
        # production; with detections there, G6 refuses
        N7 = NIGHTS[7]
        p7 = predating('pred7', '05h', N7)
        F7, D7 = split('05h', N7, 'split7')
        s7 = DO.append_night(p7, '05h', N7, D7, os.path.join(root, 'split7', 'ok', DO.APPEND_DIR), lst_dirs={'05h': F7}, **kw)
        w7 = [r for r in frows if (r['lst'], r['night']) == ('05h', N7)]
        assert _rows(s7['table']['path'])[-len(w7):] == w7 and 'ABSENT' in {r['verdict'] for r in w7}, (w7, s7)
        mc = _rows(os.path.join(D7, 'master_catalog.csv'))
        _wcsv(os.path.join(D7, 'master_catalog.csv'), list(mc[0]),
              mc + [dict(mc[0], cand_id=f'I1_05h_{N7}T00_55MHz_9999', date=f'{N7}T00', band='55MHz', stokes='I')])
        msg = _raises(_REFUSED, DO.append_night, p7, '05h', N7, D7, os.path.join(root, 'r4'), lst_dirs={'05h': F7}, **kw)
        assert msg.startswith('G6') and 'hold served detections' in msg, msg


def _step_omit(argv, out, patches):
    """One `exopipe3 catalog ... --stages omit` run in this process into the non-production ``out`` (test_stage's way):
    (unit statuses, unit reasons, the omit unit record or None)."""
    import argparse
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import record
    from exopipe.phase3.steps import catalog as step
    p = argparse.ArgumentParser()
    step.add_arguments(p)
    p.add_argument('--tier')
    p.add_argument('--run', dest='run_label')
    p.add_argument('--lsts')
    p.add_argument('--epochs')
    a = p.parse_args(argv)
    CFG.authorize(out=out)                  # as the CLI: --omit-refusals overrides a RULED key into a non-production --out
    run = record.Run('catalog', argv, out, CFG)
    try:
        with Patch(*patches):
            step.run(a, run)
    finally:
        CFG.reset()
        CFG.authorize()
    recs = sorted(glob.glob(os.path.join(out, '_records', 'catalog', '*.omit.json')))
    return [u.status for u in run.units], [u.reason for u in run.units], (json.load(open(recs[-1])) if recs else None)


def floor_ready(D, low=(), dark=()):
    """The catalog directory ``D`` as the exact floor judges it: every row of its master_catalog.csv gets its LST and its two
    positions (Dec +89 deg: at 36 to 38 deg at every time; the peak of the cand_ids ``low`` at Dec -60 deg: always below the
    horizon) and frame_times.csv its windows' times: 06 h UTC, but 01 h, outside the Sun limits, for those of ``dark``. Returns D."""
    p = os.path.join(D, 'master_catalog.csv')
    rows = [dict(r, lst=_DO().TENMIN_CID.match(r['cand_id']).group(2), ra='90.0', dec='89.0', peak_ra='90.0',
                 peak_dec='-60.0' if r['cand_id'] in low else '89.0') for r in _rows(p)]
    _wcsv(p, list(rows[0]), rows)
    wins = sorted({(r['stokes'], r['lst'], r['band'], r['date']) for r in rows})
    hour = {w: '01' if w in {(r['stokes'], r['lst'], r['band'], r['date']) for r in rows if r['cand_id'] in dark} else '06' for w in wins}
    _wcsv(os.path.join(D, 'frame_times.csv'), ['stokes', 'lst', 'band', 'date', 'date_obs', 'date_end'],
          [dict(stokes=w[0], lst=w[1], band=w[2], date=w[3], date_obs=f'{w[3][:10]}T{hour[w]}:{w[3][-2:]}:00',
                date_end=f'{w[3][:10]}T{hour[w]}:{int(w[3][-2:]) + 10}:00') for w in wins])
    return D


def kept_rows(D, om, n=1):
    """``n`` cand_ids of the catalog directory ``D`` in cells the table ``om`` keeps."""
    out = [r['cand_id'] for _p, r, _k in _DO().dir_rows(D, _DO().Reader()) if om.omitted(r['cand_id'], r['stokes']) is None][:n]
    assert len(out) == n, (D, len(out))
    return out


def admissions(sb, cell, *rows):
    """A deep cell's installed Stokes I master and its admission record coadd_final/admissions.csv under the tree ``sb``:
    ``rows`` = dicts of the record's columns, each made into the installed master unless it names another one. Returns the
    record's path."""
    from astropy.io import fits
    from exopipe.phase3.lib.masters import admit as A, admit_stages as AS
    import numpy as np
    d = os.path.join(sb, cell)
    os.makedirs(os.path.join(d, 'coadd_final'), exist_ok=True)
    fits.PrimaryHDU(np.ones((8, 8), 'f4'), fits.Header([('CONSTDIG', 'c' * 32)])).writeto(A.master_path(d), overwrite=True)
    cdg, md5 = A.master_identity(d)
    assert cdg == 'c' * 32 and md5, (cdg, md5)
    p = os.path.join(d, 'coadd_final', A.ADMISSIONS)
    if os.path.exists(p):
        os.remove(p)
    AS.write_admissions(d, [dict(dict(reference_constdig=cdg, reference_md5=md5), **r) for r in rows])
    return p


def test_tenmin_append_admission_refusal():
    """A night whose one-hour image the admission refused (chain step 3; first case 05h 2026-11-15, 82 MHz) never reaches the
    deep search, so no attempt names it: append_night takes the refusal from the cell's admission record as the row of the gate
    that refused it. The night 05h NIGHTS[7], whose 55 MHz refusal the full table read in the search's record, gets the full
    table's rows from the admission record alone; without a refusal into the INSTALLED master by one of the two gates the
    night still REFUSES (G18), never kept by default."""
    DO, C = _DO(), _cfg()
    from exopipe.phase3.core import validate
    from exopipe.phase3.lib.catalog.wraps import builder_grouping as BG
    root, rdir, sl, tr, frms = tenmin_world('tenmin_admission')
    L, N, band = '05h', NIGHTS[7], '55MHz'
    cell, sb = f'{L}_{band}', os.path.join(root, 'coadd_sb')
    sout = deep_attempts(os.path.join(root, 'search_out'), rdir, drop={(cell, N)})      # the search knows nothing of the night
    with Patch((C.paths, 'SUBLST_ROOT', sl), (C.paths, 'TRANSIENTS_ROOT', tr), (C.paths, 'OPS_ROOT', os.path.join(root, 'ops')),
               (C.paths, 'COADD_SB_ROOT', sb), (C.catalog_omission, 'REFUSALS', os.path.join(root, 'no_merged_record'))):
        DO.run_tenmin([L, '06h'], os.path.join(root, 'full'), rdir=rdir, seed_dir='', frame_rms=frms)
        full = os.path.join(root, 'full', 'deep_omission.csv')
        frows, fcov = _rows(full), _rows(BG.cells_path(full))
        want = [r for r in frows if (r['lst'], r['night']) == (L, N)]
        assert {(r['band'], r['verdict']) for r in want} >= {(band, 'ABSENT'), ('Green', 'OMIT')}, want
        os.makedirs(os.path.join(root, 'pred'))
        par = os.path.join(root, 'pred', 'deep_omission.csv')
        with open(par, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(frows[0]))
            w.writeheader()
            w.writerows(r for r in frows if (r['lst'], r['night']) != (L, N))
        BG.write_cells(par, {(r['lst'], r['band'], r['night'], r['stokes']): int(r['detections']) for r in fcov
                             if (r['lst'], r['night']) != (L, N)})
        par = BG.Omission(par).ref()
        mc = _rows(os.path.join(tr, 'Run_SLST05B', 'master_catalog.csv'))
        F, D = os.path.join(root, 'F'), os.path.join(root, 'night')
        _wcsv(os.path.join(F, 'master_catalog.csv'), list(mc[0]), [r for r in mc if r['date'][:10] != N])
        _wcsv(os.path.join(D, 'master_catalog.csv'), list(mc[0]), [r for r in mc if r['date'][:10] == N])
        kw = dict(search_out=sout, seed_dir='', frame_rms=frms, lst_dirs={L: F})

        def refused(name):
            msg = _raises(_REFUSED, DO.append_night, par, L, N, D, os.path.join(root, name), **kw)
            assert msg.startswith('G18') and f'{cell} Stokes ' in msg and 'never kept by default' in msg, msg
            assert not os.path.exists(os.path.join(root, name)), 'a refused append wrote'
            return msg

        no = dict(date=N, verdict='refused', reason='night-image check FAIL: noise', night_image='FAIL', epoch_gate='pass')
        refused('r0')                                                         # no admission record at all
        admissions(sb, cell, dict(no, date=NIGHTS[6]))
        refused('r1')                                                         # another night's refusal
        admissions(sb, cell, dict(no, reference_md5='0' * 32))
        refused('r2')                                                         # a refusal into another master than the installed
        admissions(sb, cell, dict(no, reference_constdig='d' * 32))
        refused('r3')
        admissions(sb, cell, dict(no, verdict='admitted', reason='', night_image='pass'))
        refused('r4')                                                         # admitted, but the search never took it
        admissions(sb, cell, no, dict(no, verdict='admitted', reason='', night_image='pass'))
        refused('r5')                                                         # admitted after a refusal: not refused
        admissions(sb, cell, dict(no, reason='alignment: blank field', night_image='', epoch_gate=''))
        assert 'alignment: blank field' in refused('r6')                      # refused by neither gate: named, not decided
        for gate, row in (('nightimage', no), ('epochgate', dict(no, reason='epoch-image check FAIL: median epoch/master 0.003',
                                                                 night_image='pass', epoch_gate='FAIL'))):
            rec = admissions(sb, cell, row)
            out = os.path.join(root, gate, DO.APPEND_DIR)
            s = DO.append_night(par, L, N, D, out, **kw)
            got = _rows(s['table']['path'])[-len(want):]
            # the full table's rows; an epochgate refusal under its own name
            assert s['status'] == 'appended' and s['appended_rows'] == len(want) and got == [
                {k: v.replace('nightimage', gate) for k, v in r.items()} for r in want], (gate, got, want)
            assert {k: v for k, v in s['searched'].items() if k.startswith(band)} == {
                f'{band}/{S}': ['refusal', f'{cell} {gate}'] for S in ('I', 'V') if f'{band}/{S}' in s['searched']}
            assert any(k.startswith(band) for k in s['searched']) and rec in s['deep_record_files'], s['deep_record_files']
            assert _csv_rows(os.path.join(s['refusals'], f'{cell}_{gate}_excluded.csv')) == [[L, band, N, TAG]]
            green = [r for r in mc if r['date'][:10] == N and r['band'] == 'Green']
            V = BG.Omission(s['table']['path'])
            assert green and all(V.omitted(r['cand_id'], r['stokes']) for r in green), 'a wideband detection kept'
            for t in validate.run('omission_append', os.path.join(out, DO.APPEND_RECORD), tier='sublst'):
                assert t['passed'], t
        # attempts without any refusal row of the cell (the row takes the newest attempt's tag), and with another gate's row
        # of the night (it stays beside the admission's)
        admissions(sb, cell, no)
        r2 = os.path.join(root, 'rdir2')
        shutil.copytree(rdir, r2)
        os.remove(os.path.join(r2, f'{cell}_nightimage_excluded.csv'))
        s2 = deep_attempts(os.path.join(root, 'search_out2'), r2, drop={(cell, N)})
        old = os.path.join(s2, 'attempts', f'{cell}_I_{TAG}')
        os.rename(old, old.replace(TAG, OLD))
        reg = open(os.path.join(s2, 'published_I.csv')).read()
        with open(os.path.join(s2, 'published_I.csv'), 'w') as f:
            f.write(reg.replace(f'{cell},testhost,{TAG}', f'{cell},testhost,{OLD}'))
        s = DO.append_night(par, L, N, D, os.path.join(root, 'norows', DO.APPEND_DIR), **dict(kw, search_out=s2))
        assert _rows(s['table']['path'])[-len(want):] == want, 'the tag of an attempt without refusal rows'
        for S in ('I', 'V'):
            with open(os.path.join(sout, 'attempts', f'{cell}_{S}_{TAG}', 'transients', f'Run_{C.search.RUN_LABEL}', 'refusals',
                                   f'{cell}_beam_excluded.csv'), 'w', newline='') as f:
                csv.writer(f).writerow([L, band, N, '3.7', '1.5', TAG])
        s = DO.append_night(par, L, N, D, os.path.join(root, 'two', DO.APPEND_DIR), **kw)
        assert {r['gates'] for r in _rows(s['table']['path'])[-len(want):] if r['band'] == band} == {'beam;nightimage'}, s


def test_admission_alignment_refusal():
    """The admission's row of a night refused before it had an image (admit_stages.alignment_refusal): a flux scale that cannot
    be measured is a FAIL of the night-image gate, as in the build's record, read back as that gate's refusal; a blank field
    and another grid name no gate."""
    from exopipe.phase3.lib.masters import admit_stages as AS
    from exopipe.phase3.lib.search import admitted as ADS
    why, row = AS.alignment_refusal(dict(qa3_in=False, params=None, gate=dict(verdict='FAIL', reason='flux scale not measurable')))
    assert why == 'flux scale not measurable' and row == dict(
        verdict='refused', reason='alignment: flux scale not measurable', qa3_window='OUTSIDE', night_image='FAIL',
        night_image_reason='flux scale not measurable'), row
    assert ADS.gate_failures({'n': row}) == ({'n'}, set())
    why, row = AS.alignment_refusal(dict(qa3_in=True, params=None, gate=None))
    assert row == dict(verdict='refused', reason='alignment: blank field', qa3_window='inside') and why == 'blank field', row
    why, row = AS.alignment_refusal(None)
    assert row == dict(verdict='refused', reason=f'alignment: {why}', qa3_window='') and 'grid' in why, row
    assert ADS.gate_failures({'n': row}) == (set(), set())
    assert set(row) <= set(AS.ADMISSION_COLS) and {'night_image', 'night_image_reason'} <= set(AS.ADMISSION_COLS)


def test_tenmin_floor():
    """The below-floor list (deep_omission.floor_list; Gregg 2026-12-19, R-GREGG-20261219-ELEVATION-EXACT-ON-SERVED-AND-DOC-
    UPDATE-APPROVED) through the omit stage: a full table made while the present grouping's table has a list gets one (its
    directories judged, the class omission_floor recorded and tested), none otherwise; the detections of an appended night's
    table follow the parent's list, byte for byte; the merge's prediction and the table itself do not change; a re-rate of a
    parent with a list needs the grouping's directories, and judges every one of them again: a row of another LST's directory or
    of a night is listed, one in a rebuilt LST refuses, and so does an LST re-rated on another directory than is grouped."""
    DO, C = _DO(), _cfg()
    from exopipe.phase3.core import validate
    from exopipe.phase3.lib.catalog.wraps import builder_grouping as BG
    root, rdir, sl, tr, frms = tenmin_world('tenmin_floor')
    sout = deep_attempts(os.path.join(root, 'search_out'), rdir)
    N5 = NIGHTS[3]
    F5, D5, F6 = (os.path.join(root, x) for x in ('F5', 'night5', 'F6'))
    for F, lst in ((F5, '05'), (F6, '06')):
        shutil.copytree(os.path.join(tr, f'Run_SLST{lst}B'), F)
    mc = _rows(os.path.join(F5, 'master_catalog.csv'))
    _wcsv(os.path.join(F5, 'master_catalog.csv'), list(mc[0]), [r for r in mc if r['date'][:10] != N5])
    _wcsv(os.path.join(D5, 'master_catalog.csv'), list(mc[0]), [r for r in mc if r['date'][:10] == N5])
    paths = [(C.paths, 'SUBLST_ROOT', sl), (C.paths, 'TRANSIENTS_ROOT', tr), (C.paths, 'OPS_ROOT', os.path.join(root, 'ops')),
             (C.catalog_omission, 'TENMIN_FRAME_RMS', frms), (C.catalog_omission, 'TENMIN_RMS_CACHE_SEED', '')]
    argv = ['--tier', 'sublst', '--stages', 'omit', '--lsts', '05h,06h', '--omit-refusals', rdir, '--omit-lst-dir', f'05h={F5}',
            '--omit-lst-dir', f'06h={F6}']
    base = {}
    for had in (False, True):
        out = os.path.join(root, f'base{int(had)}')
        os.makedirs(out)
        if had:                             # one detection of each catalog directory below the floor, in cells the table keeps
            low5, low6 = kept_rows(F5, base[False]), kept_rows(F6, base[False])
            floor_ready(F5, low5), floor_ready(F6, low6)
        st, why, rec = _step_omit(argv, out, paths + [(DO, 'present_has_floor', lambda had=had: had)])
        assert st == ['done'] and all(t['passed'] for t in rec['tests']), (st, why)
        base[had] = BG.Omission(os.path.join(out, 'deep_omission.csv'))
        assert ('omission_floor' in {o['class'] for o in rec['outputs']}) == had == ('floor' in rec['meta']['summary']) == \
            any(t['name'].startswith('omission_floor.') for t in rec['tests']), rec['outputs']
    n, b = base[False], base[True]
    assert not n.floor_sha256 and set(b.floor) == set(low5 + low6) and b.data == n.data and b.cells == n.cells, b.floor
    assert [(d['lst'], d['kind'], d['below']) for d in rec['meta']['summary']['floor']['directories']] == [
        ('05h', 'taken in', 1), ('06h', 'taken in', 1)], rec['meta']['summary']['floor']
    assert all(b.omitted(c) and n.omitted(c) is None and b.outcome(c) == BG.FLOOR_OUTCOME for c in low5 + low6)
    # a night appended: the parent's list with it, byte for byte; from a parent without one, none
    with Patch(*paths, (C.catalog_omission, 'REFUSALS', os.path.join(root, 'no_merged_record'))):
        for had, par in base.items():
            s = DO.append_night(par.ref(), '05h', N5, D5, os.path.join(root, f'n5_{int(had)}', DO.APPEND_DIR), lst_dirs={'05h': F5},
                                search_out=sout, seed_dir='', frame_rms=frms)
            P = BG.Omission(s['table']['path'])
            assert s['status'] == 'appended' and P.floor_data == par.floor_data and P.extends(par.ref()) == '', s
            for t in validate.run('omission_append', os.path.join(root, f'n5_{int(had)}', DO.APPEND_DIR, DO.APPEND_RECORD),
                                  tier='sublst'):
                assert t['passed'], t
    # the switch's re-rate of a parent with a list (P)
    F6r = os.path.join(root, 'F6r')
    shutil.copytree(F6, F6r)
    floor_ready(F6r)
    lowN = kept_rows(D5, P)
    floor_ready(D5, lowN)
    rules = [(C.search_sublst, 'SIZE_RULE_BY_LST', by_lst('envelope', ['06h']))]
    with Patch(*rules):
        set_job_rule(sl, 'envelope', ['06h'])

    def splice(name, dirs=None, nights=(('05h', D5),), F=F6r, group=True):
        with Patch(*(paths + rules)):
            return DO.splice_tenmin(P.ref(), ['06h'], _fresh(f'tenmin_floor_{name}'), {'06h': F}, rdir=rdir, seed_dir='',
                                    frame_rms=frms, group_dirs=(dirs or {'05h': F5, '06h': F}, list(nights)) if group else None)
    s = splice('ok')
    V = BG.Omission(s['table']['path'])
    assert set(V.floor) == set(low5 + lowN) and s['floor']['sha256'] == V.floor_sha256 and s['floor']['path'] == V.floor_path and [
        (d['lst'], d['directory'], d['kind'], d['below']) for d in s['floor']['directories']] == [
            ('05h', F5, 'taken in', 1), ('06h', F6r, 'rebuilt', 0), ('05h', D5, 'night', 1)], s['floor']
    rp = os.path.join(root, '..', 'tenmin_floor_ok', DO.SPLICE_RECORD)
    assert DO.splice_check(rp)[0] == [], DO.splice_check(rp)[0]
    for name, kw, word in (('nogroup', dict(group=False), 'the splice needs the grouping\'s directories to judge again'),
                           ('elsewhere', dict(dirs={'05h': F5, '06h': F6}), 'not for the directory the LST is re-rated on'),
                           ('absent', dict(dirs={'05h': F5}), '06h=None, not for the directory'),
                           ('rebuilt_low', dict(F=F6), 'was rebuilt for the switch and holds 1 row(s) below 25 deg')):
        m = _raises(_REFUSED, splice, name, **kw)
        assert word in m and not os.path.exists(os.path.join(root, '..', f'tenmin_floor_{name}', 'deep_omission.csv')), (name, m)
    # the content test of the record: each number of the list it states
    with open(rp) as f:
        good = json.load(f)
    fl = good['floor']
    dirs = fl['directories']
    other = [dict(d, below=d['below'] + (d['kind'] == 'night') - (d['kind'] == 'taken in')) for d in dirs]
    for name, floor, word in (('no list', None, 'the record names the below-floor list None'),
                              ('another list', dict(fl, sha256='0' * 64), 'the record names the below-floor list 000000000000'),
                              ('the counts per directory', dict(fl, directories=other), 'the record counts'),
                              ('the number of rows', dict(fl, rows=3), 'the record counts 3 of 2'),
                              ('the limit', dict(fl, limit_deg=24.0), 'judged at another limit'),
                              ('no rebuilt LST', dict(fl, directories=[dict(d, kind='taken in') for d in dirs]),
                               'does not hold every re-rated LST as rebuilt')):
        with open(rp, 'w') as f:
            json.dump({k: v for k, v in dict(good, floor=floor).items() if v is not None}, f)
        assert any(word in x for x in DO.splice_check(rp)[0]), (name, DO.splice_check(rp)[0])
    with open(rp, 'w') as f:
        json.dump(good, f)
    # a window outside the Sun limits (Gregg 2026-12-27), of the rebuilt LST too: its detections are listed and counted apart
    one = kept_rows(F6r, P)
    floor_ready(F6r, dark=one)
    rows = _rows(os.path.join(F6r, 'master_catalog.csv'))
    win = [(r['stokes'], r['band'], r['date']) for r in rows if r['cand_id'] in one]
    dark = {r['cand_id'] for r in rows if (r['stokes'], r['band'], r['date']) in win}
    s = splice('sun')
    V = BG.Omission(s['table']['path'])
    assert 0 < len(dark) < len(rows) and set(V.floor) == set(low5 + lowN) | dark and [(d['kind'], d['below'], d['twilight'])
        for d in s['floor']['directories']] == [('taken in', 1, 0), ('rebuilt', 0, len(dark)), ('night', 1, 0)], s['floor']
    assert V.outcome(one[0]) == BG.SUN_OUTCOME and V.outcome(low5[0]) == BG.FLOOR_OUTCOME
    rp = os.path.join(root, '..', 'tenmin_floor_sun', DO.SPLICE_RECORD)
    assert DO.splice_check(rp)[0] == [], DO.splice_check(rp)[0]
    with open(rp) as f:
        good = json.load(f)
    with open(rp, 'w') as f:
        json.dump(dict(good, floor=dict(good['floor'], directories=[dict(d, twilight=0) for d in good['floor']['directories']])), f)
    assert any('the record counts' in x for x in DO.splice_check(rp)[0]), DO.splice_check(rp)[0]


def test_tenmin_splice():
    """The 10-minute switch's re-rate (deep_omission.splice_tenmin, `--stages omit --omit-splice`): a base table rated on
    every LST under production's size rule (a real omit unit, its record), two nights appended to it (one of a carried LST,
    one of the re-rated LST), then the re-rated LST's rule switched to 'envelope' and its all-nights catalog rebuilt: the
    spliced table = the base's header + the carried LST's base rows BYTE FOR BYTE + the re-rated LST's rows as a fresh omit
    stage rates them + both appended nights' rows byte for byte; its coverage record the parent's carried cells and the
    re-rated cells exactly; both appended nights still rated; the record's content test passes. The two detections below the
    elevation floor, one of the carried LST's catalog directory and one of an appended night's, are in its below-floor list. The refusal record is read
    through a link to the one the base was rated on (the same files: the digest is over their content). Refusals: --lsts
    other than the LSTs whose rule changed; a re-rated LST without --omit-lst-dir; condition 1 - a refusal file of a CARRIED
    LST changed or a file added since the base (DIGEST MISMATCH, the refactor chat re-decides; never the newer record), a
    file read by the re-rate other than the checked ones; condition 2 - a re-rated cell of a carried appended night; G12 -
    the re-rated LST's jobs still under production's rule (before the promotion); an out holding a finished splice; a base
    without its unit record; an append record not of the table beside it; a base with an LST in two places. The content
    test fails a carried row changed and a table without the appended rows. Under its key the re-rate rates only the LSTs'
    production catalog directories holding the all-nights rebuild."""
    DO, C = _DO(), _cfg()
    from exopipe.phase3.core import validate
    from exopipe.phase3.lib.catalog import tier_sublst as TS
    from exopipe.phase3.lib.catalog.wraps import builder_grouping as BG
    root, rdir, sl, tr, frms = tenmin_world('tenmin_splice')
    sout = deep_attempts(os.path.join(root, 'search_out'), rdir)            # the per-hour deep search's own record
    N5, N6 = NIGHTS[3], NIGHTS[2]                     # the appended nights: 05h (carried), 06h (re-rated)
    # the merged record as the base read it: without the appended nights' rows (production's predates December)
    rb = os.path.join(root, 'refusals_base')
    os.makedirs(rb)
    for p in sorted(glob.glob(os.path.join(rdir, '*_excluded.csv'))):
        keep = [r for r in _csv_rows(p) if r and (r[0], r[2]) not in (('05h', N5), ('06h', N6))]
        with open(os.path.join(rb, os.path.basename(p)), 'w', newline='') as f:
            csv.writer(f).writerows(keep)
    link = os.path.join(root, 'refusals_link')        # another name of the same record (production: a run pointer)
    os.symlink(rb, link)

    def split(lst, night, name, extra=()):
        """the LST's all-nights directory (its published run, copied) without the night, and the night's own directory"""
        F, D = os.path.join(root, name, 'F'), os.path.join(root, name, 'night')
        shutil.copytree(os.path.join(tr, f'Run_SLST{lst[:2]}B'), F)
        mc = _rows(os.path.join(F, 'master_catalog.csv'))
        _wcsv(os.path.join(F, 'master_catalog.csv'), list(mc[0]), [r for r in mc if r['date'][:10] != night] + list(extra))
        _wcsv(os.path.join(D, 'master_catalog.csv'), list(mc[0]), [r for r in mc if r['date'][:10] == night])
        return F, D

    F5, D5 = split('05h', N5, 's5')
    F6, D6 = split('06h', N6, 's6')
    paths = [(C.paths, 'SUBLST_ROOT', sl), (C.paths, 'TRANSIENTS_ROOT', tr), (C.paths, 'OPS_ROOT', os.path.join(root, 'ops')),
             (C.catalog_omission, 'TENMIN_FRAME_RMS', frms), (C.catalog_omission, 'TENMIN_RMS_CACHE_SEED', '')]
    base = os.path.join(root, 'base')
    os.makedirs(base)
    st, why, brec = _step_omit(['--tier', 'sublst', '--stages', 'omit', '--lsts', '05h,06h', '--omit-refusals', rb,
                                '--omit-lst-dir', f'05h={F5}', '--omit-lst-dir', f'06h={F6}'], base, paths)
    assert st == ['done'] and brec['status'] == 'done', (st, why)
    B = BG.Omission(os.path.join(base, 'deep_omission.csv'))
    assert brec['meta']['summary']['rejudge_size_gate']['lst_rules'] == {'05h': 'production', '06h': 'production'}
    # the record lists its few refusal files one by one (more than 300: a digest): both forms give Reader.digest's value
    rd = DO.Reader()
    for L in ('05h', '06h'):
        DO.load_refusals(rb, L, rd)
    assert 'refusals' not in (brec['meta'].get('input_digests') or {}) and \
        DO.recorded_refusal_digest(brec) == (rb, ) + rd.digest('refusals'), DO.recorded_refusal_digest(brec)
    assert DO.recorded_refusal_digest({'meta': {'input_digests': {'refusals': {'root': '/x', 'files': 3,
                                                                              'content_sha256': 'ab'}}}}) == ('/x', 3, 'ab')
    with Patch(*paths, (C.catalog_omission, 'REFUSALS', os.path.join(root, 'no_merged_record'))):
        kw = dict(search_out=sout, seed_dir='', frame_rms=frms)
        s1 = DO.append_night(B.ref(), '05h', N5, D5, os.path.join(root, 'n5', DO.APPEND_DIR), lst_dirs={'05h': F5}, **kw)
        s2 = DO.append_night(s1['table'], '06h', N6, D6, os.path.join(root, 'n6', DO.APPEND_DIR), lst_dirs={'06h': F6}, **kw)
    assert s1['status'] == s2['status'] == 'appended' and s1['appended_rows'] > 0 and s2['appended_rows'] > 0, (s1, s2)
    P = BG.Omission(s2['table']['path'])
    assert DO.append_chain(P) == ([dict(lst='05h', night=N5, dir=os.path.join(root, 'n5', DO.APPEND_DIR)),
                                   dict(lst='06h', night=N6, dir=os.path.join(root, 'n6', DO.APPEND_DIR))],
                                  dict(B.ref())), DO.append_chain(P)
    # the switch: 06h re-searched under 'envelope', its all-nights catalog rebuilt (here: 40 more detections of a refused
    # cell, which changes the cell's rate), no detection of the appended night in it
    mc = _rows(os.path.join(F6, 'master_catalog.csv'))
    more = [dict(mc[0], cand_id=f'I1_06h_{NIGHTS[1]}T00_27MHz_{9000 + k}', band='27MHz', date=f'{NIGHTS[1]}T00', stokes='I')
            for k in range(40)]
    F6r, _d = split('06h', N6, 's6r', extra=more)
    rules = [(C.search_sublst, 'SIZE_RULE_BY_LST', by_lst('envelope', ['06h']))]
    with Patch(*rules):
        set_job_rule(sl, 'envelope', ['06h'])
    out = os.path.join(root, 'splice')
    os.makedirs(out)
    # what the regroup takes in: the carried LST's directory, the rebuilt one, both nights' (present_group_dirs)
    low = kept_rows(F5, P) + kept_rows(D6, P)
    for D in (F5, F6r, D5, D6):
        floor_ready(D, low)
    asked = []
    sp = paths + rules + [(DO, 'present_omission', lambda: P.ref()), (DO, 'present_group_dirs', lambda dirs: asked.append(dirs) or (
        {'05h': F5, '06h': F6r}, [('05h', D5), ('06h', D6)]))]
    st, why, rec = _step_omit(['--tier', 'sublst', '--stages', 'omit', '--omit-splice', '--lsts', '06h', '--omit-refusals',
                               link, '--omit-lst-dir', f'06h={F6r}'], out, sp)
    assert st == ['done'] and rec['unit'] == 'Run_SLSTOMIT_SPLICE.omit', (st, why)
    assert {o['class'] for o in rec['outputs']} == {'omission_decisions', 'omission_record', 'omission_cells',
                                                    'omission_splice', 'omission_floor'}, rec['outputs']
    assert asked == [{'06h': F6r}] and any(t['name'] == 'omission_floor.listed_rows_are_below_the_floor' for t in rec['tests']), asked
    assert all(t['passed'] for t in rec['tests']) and \
        any(t['name'] == 'omission_splice.spliced_table_carries_its_rows' for t in rec['tests']), rec['tests']
    summ = rec['meta']['summary']
    assert summ['lsts'] == ['06h'] and summ['carried_lsts'] == ['05h'] and summ['parent'] == P.ref(), summ
    # independently: the re-rated rows = a fresh omit stage's on the rebuilt catalog; the rest the base's and the parent's
    ind = os.path.join(root, 'independent')
    with Patch(*(paths + rules)):
        DO.run_tenmin(['06h'], ind, rdir=rb, seed_dir='', frame_rms=frms, lst_dirs={'06h': F6r})

    def lines(p):
        with open(p, 'rb') as f:
            return f.read().splitlines(keepends=True)
    bl, il = lines(B.path), lines(os.path.join(ind, 'deep_omission.csv'))
    with open(B.path, 'rb') as f, open(P.path, 'rb') as g:
        tail = g.read()[len(f.read()):]
    b05 = b''.join(x for x in bl[1:] if x.startswith(b'05h,'))
    b06 = b''.join(x for x in bl[1:] if x.startswith(b'06h,'))
    with open(os.path.join(out, 'deep_omission.csv'), 'rb') as f:
        got = f.read()
    assert il[0] == bl[0] and b05 and tail.count(b'\n') == s1['appended_rows'] + s2['appended_rows']
    assert got == bl[0] + b05 + b''.join(il[1:]) + tail, 'the spliced table is not base 05h + re-rated 06h + appended rows'
    assert b''.join(il[1:]) != b06, 'the re-rate changed nothing (the fixture does not test the splice)'
    cov = lambda p: {(r['lst'], r['band'], r['night'], r['stokes']): (r['verdict'], r['detections'])  # noqa: E731
                     for r in _rows(BG.cells_path(p))}
    want = {k: v for k, v in cov(P.path).items() if k[0] == '05h' or (k[0], k[2]) == ('06h', N6)}
    want.update(cov(os.path.join(ind, 'deep_omission.csv')))
    assert cov(os.path.join(out, 'deep_omission.csv')) == want
    V = BG.Omission(os.path.join(out, 'deep_omission.csv'))
    assert set(V.floor) == set(low) and [d['below'] for d in summ['floor']['directories']] == [1, 0, 0, 1], summ['floor']
    assert V.night_refusal('05h', N5) == '' == V.night_refusal('06h', N6) and summ['table'] == V.ref()

    # refusals (direct calls, each into a fresh out: nothing of the table written)
    def refused(name, lsts=('06h',), dirs=None, rdir_=rb, more_p=()):
        o = _fresh(f'tenmin_splice_r_{name}')
        with Patch(*(paths + rules + list(more_p))):
            m = _raises(_REFUSED, DO.splice_tenmin, P.ref(), list(lsts), o, {'06h': F6r} if dirs is None else dirs,
                        rdir=rdir_, seed_dir='', frame_rms=frms)
        assert not os.path.exists(os.path.join(o, 'deep_omission.csv')), name
        return m
    for ls in (('05h', '06h'), ('05h',), ()):
        m = refused('lsts', lsts=ls)
        assert 're-rates exactly the LSTs whose configured' in m and '(06h)' in m, m
    assert 'without --omit-lst-dir' in refused('nodir', dirs={})
    # condition 1: a CARRIED LST's refusal file changed; a file added
    def change(d, name='05h_23MHz_sanity_I_excluded.csv'):
        with open(os.path.join(d, name), 'a') as f:            # one more refusal row of the carried LST's own night
            f.write(f'05h,23MHz,{NIGHTS[5]},{TAG}\n')
    for name, fn in (('changed', change),
                     ('added', lambda d: open(os.path.join(d, '06h_18MHz_beam_excluded.csv'), 'w').write(
                         f'06h,18MHz,{NIGHTS[0]},2.0,1.5,{TAG}\n'))):
        d = os.path.join(root, f'refusals_{name}')
        shutil.copytree(rb, d)
        fn(d)
        m = refused(name, rdir_=d)
        assert 'condition 1, DIGEST MISMATCH' in m and DO.SPLICE_REDECIDE in m and 'never falls back' in m, m
        assert not os.path.isdir(os.path.join(root, f'tenmin_splice_r_{name}', DO.SPLICE_RERATED)), 're-rated anyway'
    bn = DO.recorded_refusal_digest(brec)
    m = refused('during', more_p=[(DO, 'refusal_digest', lambda r, ls, as_root=None: (bn[1], bn[2], {}))])
    assert 'condition 1, DIGEST MISMATCH: the re-rate read' in m and DO.SPLICE_REDECIDE in m, m
    # condition 2: the rebuilt catalog holds detections of the carried appended night of 06h
    nd = _rows(os.path.join(D6, 'master_catalog.csv'))
    F6b, _d = split('06h', N6, 's6b', extra=more + nd)
    m = refused('cond2', dirs={'06h': F6b})
    assert m.startswith('condition 2') and f'06h {N6}' in m, m
    # G12 (conditions 3 and 4): the re-rated LST's jobs still searched under production's rule
    with Patch(*rules):
        set_job_rule(sl, 'production', ['06h'])
    try:
        assert 'G12' in refused('g12')
    finally:
        with Patch(*rules):
            set_job_rule(sl, 'envelope', ['06h'])
    # a finished splice is never written over
    with Patch(*(paths + rules)):
        m = _raises(_REFUSED, DO.splice_tenmin, P.ref(), ['06h'], out, {'06h': F6r}, rdir=rb, seed_dir='', frame_rms=frms)
    assert 'finished splice' in m, m
    # the base's unit record; an append record not of the table beside it
    rp = glob.glob(os.path.join(base, '_records', 'catalog', '*.omit.json'))[0]
    os.rename(rp, rp + '.x')
    try:
        assert '0 done 10-minute omit unit record(s)' in refused('norec')
    finally:
        os.rename(rp + '.x', rp)
    ap = os.path.join(root, 'n5', DO.APPEND_DIR, DO.APPEND_RECORD)
    with open(ap) as f:
        a = json.load(f)
    with open(ap, 'w') as f:
        json.dump(dict(a, table=dict(a['table'], sha256='0' * 64)), f)
    try:
        assert 'not the table beside it' in refused('chain')
    finally:
        with open(ap, 'w') as f:
            json.dump(a, f)
    msg = _raises(_REFUSED, DO.lst_blocks, bl[0] + bl[1] + b'06h,x\n' + bl[1], 'a table')
    assert 'in two places' in msg, msg
    # the content test: a carried row changed (its coverage record rewritten to match), the appended rows left out
    for name, edit in (('row', lambda b: b.replace(b05, b05[:-3] + b'99' + b05[-3:], 1)),     # a carried row's last field
                       ('tail', lambda b: b[:len(b) - len(tail)])):
        d = _fresh(f'tenmin_splice_ct_{name}')
        t = os.path.join(d, 'deep_omission.csv')
        with open(t, 'wb') as f:
            f.write(edit(got))
        BG.write_cells(t, {k: int(v[1]) for k, v in want.items()}, floor=V.floor_data)
        try:
            W = BG.Omission(t)
        except BG.Refused:
            raise AssertionError(f'the {name} edit does not leave a readable table')
        with open(os.path.join(d, DO.SPLICE_RECORD), 'w') as f:
            json.dump(dict(rec['meta']['summary'], table=W.ref()), f)
        res = list(validate.run('omission_splice', os.path.join(d, DO.SPLICE_RECORD)))
        assert res and not any(r['passed'] for r in res), res
        msgs = DO.splice_check(os.path.join(d, DO.SPLICE_RECORD))[0]
        assert any(x.startswith('05h:') for x in msgs) if name == 'row' else \
            any('does not end with the parent' in x for x in msgs), msgs
    # under its key: only the LSTs' production catalog directories holding the finished all-nights rebuild
    cat = os.path.join(root, 'cat')
    with Patch((C.catalog_sublst, 'CAT_ROOT', cat)):
        U = TS.lst_catalog_dir('06h', C.catalog_sublst.ARM)
        assert 'another directory' in DO.splice_key_refusal({'06h': F6r})
        os.makedirs(os.path.join(U, '_records', 'catalog'))
        assert 'no unit record' in DO.splice_key_refusal({'06h': U})
        for unit, key, status in (('06h_B.preflight', TS.ALLNIGHTS_KEY, 'done'), ('06h_B.veto', TS.ALLNIGHTS_KEY, 'error')):
            with open(os.path.join(U, '_records', 'catalog', unit + '.json'), 'w') as f:
                json.dump(dict(unit=unit, status=status, allow_key=key), f)
        assert 'has not finished its veto stage' in DO.splice_key_refusal({'06h': U})
        with open(os.path.join(U, '_records', 'catalog', '06h_B.veto.json'), 'w') as f:
            json.dump(dict(unit='06h_B.veto', status='done', allow_key=TS.ALLNIGHTS_KEY), f)
        # the band-key clamps' records (AMEND-20261222-ELEVATION-CONVENTIONS-A4, -A5): the conformance's done line and the
        # two window ties' (measure and frames); a catalog without one of them enters neither the re-rate nor the regroup
        kd = 'CONFORM-KEY-CLAMP done: 0 row(s) of 9 10-minute table call(s) keyed at the lowest band (x)'
        pd = ['PERTIE-CLAMP done: measure: 0 lookup(s) clamped', 'PERTIE-CLAMP done: frames: 0 lookup(s) clamped']

        def unit(stage, meta, status='done'):
            with open(os.path.join(U, '_records', 'catalog', f'06h_B.{stage}.json'), 'w') as f:
                json.dump(dict(unit=f'06h_B.{stage}', status=status, allow_key=TS.ALLNIGHTS_KEY, meta=meta), f)

        noise = TS.conform_noise_record(U)                           # the recorded noise values that judged the conformance

        def noise_file(text='lst,band,stokes,n,median_jy\n'):
            with open(noise, 'w') as f:
                f.write(text)
        noise_file()
        pin = TS.md5_file(noise)

        def clamps():
            unit('conform', {'table_key_clamp': kd, 'table_noise_md5': pin})
            unit('tie-pulsars', {'pertie_clamp': pd})
            unit('tie', {'pertie_clamp': pd})
        why = DO.splice_key_refusal({'06h': U})
        assert all(f'no done {x} unit' in why for x in ('conform', 'tie-pulsars', 'tie')) and 'clamp is not on record' in why
        clamps()
        with Patch((C.catalog_conform, 'REBUILD_NOISE_MD5', {'06h_B': pin})):
            assert DO.splice_key_refusal({'06h': U}) is None
            # judged by noise values recomputed from its own rows (no md5 in its provenance), or holding another record
            unit('conform', {'table_key_clamp': kd})
            why = DO.splice_key_refusal({'06h': U})
            assert 'not judged by the recorded noise values' in why and 'meta.table_noise_md5 is None' in why, why
            clamps()
            noise_file('another record\n')
            why = DO.splice_key_refusal({'06h': U})
            assert 'not judged by the recorded noise values' in why and f'{noise} has md5 ' in why, why
            noise_file()
            assert DO.splice_key_refusal({'06h': U}) is None
        assert 'the recorded values have ' + C.catalog_conform.REBUILD_NOISE_MD5['06h_B'] in DO.splice_key_refusal({'06h': U})
        for stage, meta, status, word in (
                ('conform', {}, 'done', '06h_B.conform: meta.table_key_clamp'),                     # built before the clamp
                ('conform', None, 'done', '06h_B.conform: meta.table_key_clamp'),
                ('conform', {'table_key_clamp': 'CONFORM-KEY-CLAMP off: the noise record off'}, 'done', 'KEY-CLAMP off'),
                ('conform', {'table_key_clamp': 'CONFORM-KEY-CLAMP done: no band-key clamp (P3_TABLE_ELEV not 1)'}, 'done',
                 'no band-key clamp'),
                ('conform', {'table_key_clamp': kd}, 'error', 'no done conform unit'),
                ('tie', {}, 'done', '06h_B.tie: meta.pertie_clamp'),
                ('tie', {'pertie_clamp': pd[:1]}, 'done', '06h_B.tie: meta.pertie_clamp'),          # measure alone
                ('tie', {'pertie_clamp': [pd[0], 'PERTIE-CLAMP start: x frames']}, 'done', '06h_B.tie: meta.pertie_clamp'),
                ('tie-pulsars', {}, 'done', '06h_B.tie-pulsars: meta.pertie_clamp'),
                ('tie-pulsars', {'pertie_clamp': pd}, 'error', 'no done tie-pulsars unit')):
            clamps()
            unit(stage, meta, status)
            why = DO.splice_key_refusal({'06h': U})
            assert why and word in why and 'clamp is not on record' in why and why.count('06h_B.') <= 1, (stage, meta, why)
        clamps()
        with Patch((C.catalog_conform, 'REBUILD_NOISE_MD5', {'06h_B': pin})):
            assert DO.splice_key_refusal({'06h': U}) is None
        with open(os.path.join(U, '_records', 'catalog', '06h_B.merge.json'), 'w') as f:
            json.dump(dict(unit='06h_B.merge', status='done', allow_key=None), f)
        assert 'not written by the all-nights rebuild' in DO.splice_key_refusal({'06h': U})


def _refused():
    from exopipe.phase3.core.record import Refusal
    return Refusal


def _raises(exc, fn, *a, **k):
    exc = _refused() if exc is _REFUSED else exc
    try:
        fn(*a, **k)
    except exc as e:
        return str(e)
    raise AssertionError(f'{fn.__name__} did not raise {exc.__name__}')


def test_tenmin_window_status():
    """SPEED (design 2.3a stage 4): the cached windows' status (size, mtime) is read ONCE per path and on threads
    (TenminRecords.stats; catalog_omission.TENMIN_STAT_THREADS) - the decision table and the window-rms cache files are the
    bytes of the one-after-another run (1 thread) and of production's own driver, on a first run (every window read from the
    page-context table) and on a second (every window from the cache), with one cache row made stale and one window removed."""
    import threading
    DO, C = _DO(), _cfg()
    SDO, PDO, PDROP = _prod()
    root, rdir, sl, tr, frms = tenmin_world('tenmin_status')
    lsts = ['05h', '06h']
    pc = os.path.join(root, 'prodcache')
    os.makedirs(pc)

    def prod(tag):
        with Patch((PDO, 'SL', sl), (PDO, 'RUNS', tr), (PDO, 'FRAME_RMS', frms), (PDO, '_FR', None), (PDO, '_WBW', {}), (PDO, '_WBM', {})):
            rows = []
            for L in lsts:
                rows += PDO.decide(L, rdir, pc)
        for r in rows:
            r['rate_definition'] = DO.TENMIN_RATE_DEF
        with open(os.path.join(root, f'prod_{tag}.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    def port(n, tag, count=None):
        cd = os.path.join(root, f'cache_{n}')
        items = [(C.paths, 'SUBLST_ROOT', sl), (C.paths, 'TRANSIENTS_ROOT', tr), (C.catalog_omission, 'TENMIN_STAT_THREADS', n)]
        if count is not None:
            real, lock = os.stat, threading.Lock()

            def counting(path, *a, **k):
                if sys._getframe(1).f_code.co_filename.endswith('deep_omission.py'):      # the stage's own status calls
                    with lock:
                        count[str(path)] += 1
                return real(path, *a, **k)
            items.append((os, 'stat', counting))
        with Patch(*items):
            _rows_, recs = DO.tenmin_table(lsts, os.path.join(root, f'port_{n}_{tag}.csv'), rdir=rdir, cache_dir=cd, seed_dir=None,
                                           frame_rms=frms)
        return dict(recs.n)

    def same(tag):
        for n in (1, 16):
            assert filecmp.cmp(os.path.join(root, f'prod_{tag}.csv'), os.path.join(root, f'port_{n}_{tag}.csv'), shallow=False), \
                f'{tag}: the decision table on {n} thread(s) differs from production\'s'
            for L in lsts:
                a, b = os.path.join(pc, f'window_rms_{L}.csv'), os.path.join(root, f'cache_{n}', f'window_rms_{L}.csv')
                assert filecmp.cmp(a, b, shallow=False), f'{tag}: the window-rms cache of {L} on {n} thread(s) differs from production\'s'
    prod('first')
    n1 = [port(n, 'first') for n in (1, 16)]
    assert n1[0] == n1[1] and n1[0].get('page-context', 0) > 0 and not n1[0].get('recomputed') and not n1[0].get('loaded-cache'), n1
    same('first')
    cached = [r['path'] for L in lsts for r in _rows(os.path.join(pc, f'window_rms_{L}.csv'))]
    assert len(cached) > 20 and len(set(cached)) == len(cached), len(cached)
    prod('second')
    count = collections.Counter()
    n2 = [port(1, 'second'), port(16, 'second', count)]
    assert n2[0] == n2[1] and n2[0].get('cache', 0) >= len(cached) and not n2[0].get('page-context') \
        and not n2[0].get('recomputed'), (n2, len(cached))
    same('second')
    per = [count[p] for p in cached]
    assert per and set(per) == {1}, collections.Counter(per)
    # a stale cache row (the window rewritten: other mtime) and a window that is gone: re-read / left out, as production
    stale, gone = cached[0], cached[-1]
    st = os.stat(stale)
    os.utime(stale, (st.st_atime, st.st_mtime + 100))
    held = gone + '.held'
    os.rename(gone, held)
    try:
        prod('third')
        n3 = [port(n, 'third') for n in (1, 16)]
        assert n3[0] == n3[1] and n3[0].get('recomputed', 0) >= 1 and n3[0].get('not-finite', 0) >= 1, n3
        same('third')
        got = {r['path']: r for L in lsts for r in _rows(os.path.join(root, 'cache_16', f'window_rms_{L}.csv'))}
        assert gone not in got and got[stale]['mtime'] == str(int(st.st_mtime + 100)), (gone in got, got.get(stale))
    finally:
        os.rename(held, gone)


def test_serve_build():
    """`serve --tier sublst` build: the decision table (this stage's) is written outside the build, recorded (class
    omission_decisions) and passed to the in-place merge as SUBLST_DEEP_OMISSION (sublst_cumulative.sh:98-100)."""
    import types
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.serve import sublst_build
    DO, C = _DO(), _cfg()
    root, rdir, sl, tr, frms = tenmin_world('serve_build', seed=13)
    calls = []

    def fake_run(name, args=(), env=None, **kw):              # the merge is not run: its call is the test
        calls.append((name, list(args), dict(env or {})))
        return types.SimpleNamespace(ok=False, rc=1, tail='stopped by the test', reason='stopped by the test', refused=False)
    out = os.path.join(root, 'out')
    U = os.path.join(out, 'sublst', 'Run_SLSTB')
    plan = types.SimpleNamespace(run_name='Run_SLSTB', lsts=['05h', '06h'], parity=True, U=U, U_src=U, out=out)
    run = record.Run('serve', ['test_serve_build'], out, C)
    with Patch((C.paths, 'SUBLST_ROOT', sl), (C.paths, 'TRANSIENTS_ROOT', tr), (C.catalog_omission, 'REFUSALS', rdir),
               (C.catalog_omission, 'TENMIN_FRAME_RMS', frms), (C.catalog_omission, 'TENMIN_RMS_CACHE_SEED', ''),
               (sublst_build.scripts, 'run', fake_run), (sublst_build, 'generation_mix', lambda lsts: []),
               (sublst_build, 'lst_run', lambda l: os.path.join(tr, f'Run_SLST{l[:2]}B'))):
        # the fixture's LST runs are production builds (no grouping_table.json): under the design-B default the build refuses
        # them before the merge (G8 design-B grouping mix, item F.3) ...
        u0 = sublst_build.build_stage(record.Run('serve', ['test_serve_build_designb'], out, C), plan)
        assert u0.status == 'refused' and 'G8 design-B grouping mix' in u0.reason and not calls, (u0.status, u0.reason, calls)
        # ... and the parity plan runs production's grouping, as the parity file sets it (catalog_grouping.GROUPING =
        # MULTIPLES_RULE = 'production')
        with Patch((C.catalog_grouping, 'GROUPING', 'production'), (C.catalog_grouping, 'MULTIPLES_RULE', 'production')):
            u = sublst_build.build_stage(run, plan)
        DO.run_tenmin(plan.lsts, os.path.join(root, 'stage'), seed_dir='')
    assert u.status == 'refused' and 'merge failed' in u.reason, (u.status, u.reason)
    assert len(calls) == 1 and calls[0][0] == 'sublst_cumulative' and calls[0][1][1:] == plan.lsts, calls
    # the V3 round: the merge's drop judges a remaining single with the builder's gate under each LST's configured 10-minute
    # size rule (search_sublst.SIZE_RULE_BY_LST) - production's at 05h and 06h as committed: nothing set (the drop's 1.7);
    # 'envelope': P3_SIZE_GATE_7_8 = inf (no fixed gate)
    assert 'P3_SIZE_GATE_7_8' not in calls[0][2] and u.meta['rejudge_size_gate'] == dict(rule='production', gate_beams='1.7',
                                                                                         env={}), (calls[0][2], u.meta)
    pt = lambda m: Patch((C.paths, 'SUBLST_ROOT', sl), (C.paths, 'TRANSIENTS_ROOT', tr), (C.catalog_omission, 'REFUSALS', rdir),
                         (C.catalog_omission, 'TENMIN_FRAME_RMS', frms), (C.catalog_omission, 'TENMIN_RMS_CACHE_SEED', ''),
                         (sublst_build.scripts, 'run', fake_run), (sublst_build, 'generation_mix', lambda lsts: []),
                         (sublst_build, 'lst_run', lambda l: os.path.join(tr, f'Run_SLST{l[:2]}B')),
                         (C.catalog_grouping, 'GROUPING', 'production'), (C.catalog_grouping, 'MULTIPLES_RULE', 'production'),
                         (C.search_sublst, 'SIZE_RULE_BY_LST', m))
    with pt(by_lst('envelope', plan.lsts)):
        set_job_rule(sl, 'configured')
        u2 = sublst_build.build_stage(record.Run('serve', ['test_serve_build_envrule'], out, C), plan)
    assert len(calls) == 2 and calls[1][2].get('P3_SIZE_GATE_7_8') == 'inf' and u2.meta['rejudge_size_gate'] == dict(
        rule='envelope', gate_beams='inf', env={'P3_SIZE_GATE_7_8': 'inf'}), (calls[1][2], u2.meta.get('rejudge_size_gate'))
    # G12, EACH LST'S GATE (Gregg 2026-12-19, R-GREGG-20261219-CUMULATIVE-DROP-PER-LST-SIZE-RULE-APPROVED): production's drop
    # reads one P3_SIZE_GATE_7_8 for every LST it merges, so LSTs of two rules merge through the per-LST runner
    # (scripts.run_through; lib/catalog/wraps/sublst_rejudge_per_lst.py) with each LST's gate and no P3_SIZE_GATE_7_8
    thru = []

    def fake_through(runner, name, args=(), env=None, **kw):
        thru.append((runner, name, list(args), dict(env or {})))
        return types.SimpleNamespace(ok=False, rc=1, tail='stopped by the test', reason='stopped by the test', refused=False)
    for m in (by_lst('envelope', ['05h']), by_lst('envelope', ['06h'])):
        with pt(m), Patch((sublst_build.scripts, 'run_through', fake_through)):
            set_job_rule(sl, 'configured')
            u3 = sublst_build.build_stage(record.Run('serve', ['test_serve_build_mixed'], out, C), plan)
        assert u3.status == 'refused' and 'merge failed' in u3.reason and len(calls) == 2, (u3.reason, calls)
        runner, name, args, env = thru[-1]
        want = {L: 'inf' if m[L] == 'envelope' else '1.7' for L in plan.lsts}
        assert (name == 'sublst_cumulative' and args[1:] == plan.lsts and os.path.isfile(runner)
                and os.path.basename(runner) == 'sublst_rejudge_per_lst.py'), thru[-1]
        assert ('P3_SIZE_GATE_7_8' not in env and json.loads(env['EXOPIPE3_SUBLST_REJUDGE_GATES']) == want
                and env['SUBLST_DEEP_OMISSION'].endswith('Z.csv')), env
        assert u3.meta['rejudge_size_gate'] == dict(rule='per LST', gate_beams='per LST', lst_rules={L: m[L] for L in plan.lsts},
                                                    lst_gate_beams=want, runner='sublst_rejudge_per_lst.py'), u3.meta
        assert os.path.abspath(runner) in u3.inputs and all(f'{L} {want[L]} beams' in ' '.join(u3.notes)
                                                               for L in plan.lsts), (u3.inputs, u3.notes)
    assert len(thru) == 2, thru
    set_job_rule(sl, 'configured')
    table = calls[0][2].get('SUBLST_DEEP_OMISSION', '')
    assert table.startswith(os.path.join(out, 'sublst', 'deep_omission', 'deep_omission_')) and table.endswith('Z.csv'), table
    assert filecmp.cmp(table, os.path.join(root, 'stage', 'deep_omission.csv'), shallow=False), 'the build table is the stage\'s'
    outs = {o['class']: o['path'] for o in u.outputs}
    assert outs.get('omission_decisions') == table and all(t['passed'] for t in u.tests), (outs, u.tests)
    assert os.path.exists(os.path.join(out, 'sublst', 'deep_omission', 'cache', 'window_rms_05h.csv'))


def merge_ready(tr, lsts):
    """What production's cumulative merge needs of each published LST run beyond tenmin_world's tables: master_catalog.csv
    with pos_kind, pertie_detections.csv (one row per detection), a survivors table per members table (one row per
    (source_id, band), identity_id, best = its first member), candidates/<S>/<page>/ with one block per member detection
    (rank0001_<lst>_<night>_bin<k>_<band>.png, the drop's BLOCK pattern)."""
    from exopipe.phase3.lib.catalog import conform_inputs as CI
    DO = _DO()
    for L in lsts:
        R = os.path.join(tr, f'Run_SLST{L[:2]}B')
        mc = _rows(os.path.join(R, 'master_catalog.csv'))
        _wcsv(os.path.join(R, 'master_catalog.csv'), ['cand_id', 'band', 'date', 'stokes', 'pos_kind', 'peak_jy'],
              [dict(r, pos_kind='fitted', peak_jy='1.0') for r in mc])
        _wcsv(os.path.join(R, 'pertie_detections.csv'), ['cand_id', 'tie_sys_arcsec'],
              [dict(cand_id=r['cand_id'], tie_sys_arcsec='30') for r in mc])
        _wcsv(os.path.join(R, 'pertie_frames.csv'), ['frame'], [dict(frame='f0')])
        # G8 (PR 37): the recorded copy of the tie tables and a read line of it that travels with the pages
        cid, _ = CI.record(R)
        with open(os.path.join(cid, CI.LOG_COPY), 'w') as f:
            f.write(f"{CI.READ}{cid}/pertie_detections.csv sha256 {CI.sums(cid)['pertie_detections.csv']}\n")
        for S in ('I', 'V'):
            os.makedirs(os.path.join(R, 'candidates', S), exist_ok=True)
            for T in ('sb', 'wb'):
                d = os.path.join(R, f'source_catalogs_{S}_{T}')
                for nm in sorted(os.listdir(d)):
                    if not nm.endswith('_source_members.csv'):
                        continue
                    band, mem = nm[:-len('_source_members.csv')], _rows(os.path.join(d, nm))
                    first = collections.OrderedDict()
                    for m in mem:
                        first.setdefault(m['source_id'], m)
                    _wcsv(os.path.join(d, f'{band}_sources_survivors.csv'),
                          ['source_id', 'band', 'identity_id', 'n_det', 'best_cand_id', 'best_snr'],
                          [dict(source_id=sid, band=band, identity_id=sid.split('_')[0], best_cand_id=m['cand_id'], best_snr='7',
                                n_det=sum(1 for x in mem if x['source_id'] == sid)) for sid, m in first.items()])
                    for m in mem:
                        c = DO.TENMIN_CID.match(m['cand_id'])
                        page = os.path.join(R, 'candidates', S, f"{m['source_id']}_{L}_{c.group(3)}_{band}")
                        os.makedirs(page, exist_ok=True)
                        b = int(m['cand_id'].split('T')[1][:2])
                        open(os.path.join(page, f'rank0001_{L}_{c.group(3)}_bin{b}_{band}.png'), 'w').close()


# the 10-minute RE-JUDGING world (edf3263; the V3 round): partial survivors in 05h's Stokes I 46 MHz table - one member on the OMIT
# key (05h 46 MHz 2025-06-01 I) and one kept (2025-06-07); (source, kept |S/N|, size, axis, promotion, xm_best)
REJUDGE_SOURCES = (('JR01_46MHz', 7.5, 1.85, 1.10, '', ''),        # a 7-8 sigma single above 1.7 beams: out under production only
                   ('JR02_46MHz', 6.5, 1.00, 1.00, '', ''),        # below the survivor threshold: no route (both rules)
                   ('JR03_46MHz', 9.5, 2.50, 1.00, '', ''),        # above 8 sigma: survives (both)
                   ('JR04_46MHz', 7.4, 1.20, 1.00, '', ''),        # a compact 7-8 sigma single: survives (both)
                   ('JR05_46MHz', 6.8, 1.00, 1.00, 'RPT', ''),     # a repeat promotion void with one member: no route (both)
                   ('JR06_46MHz', 7.5, 1.90, 1.00, '', 'gaia:1'),   # a cross-matched single: the gate does not apply (both)
                   ('JR08_46MHz', 7.5, 1.95, 1.00, '', '', 0.35))   # 1.95 beams less its 0.35 error = 1.60: survives (both;
                                                                    # exopipe_ops 40d6f42 - the raw size, compared before, removed it)
REJUDGE_OUT = {'production': {'JR01_46MHz', 'JR02_46MHz', 'JR05_46MHz'}, 'envelope': {'JR02_46MHz', 'JR05_46MHz'}}


def rejudge_ready(tr, lst='05h', extra=()):
    """Add REJUDGE_SOURCES (+ ``extra``) to the LST run of a merge_ready world: members, survivors (promotion, xm_best), master
    rows (size_beams, size_err_beams when given, axis_norm), page directories with their blocks."""
    R = os.path.join(tr, f'Run_SLST{lst[:2]}B')
    gone_n, keep_n = f'{NIGHTS[0]}T00', f'{NIGHTS[6]}T01'
    mp = os.path.join(R, 'master_catalog.csv')
    mc = _rows(mp)
    d = os.path.join(R, 'source_catalogs_I_sb')
    mem = _rows(os.path.join(d, '46MHz_source_members.csv'))
    sv = _rows(os.path.join(d, '46MHz_sources_survivors.csv'))
    for i, (sid, snr, sz, ax, promo, xm, *se) in enumerate(REJUDGE_SOURCES + tuple(extra)):
        g, k = f'I1_{lst}_{gone_n}_46MHz_{9000 + 2 * i}', f'I1_{lst}_{keep_n}_46MHz_{9001 + 2 * i}'
        mc += [dict(cand_id=g, band='46MHz', date=gone_n, stokes='I', pos_kind='fitted', peak_jy='1.0', size_beams='1.0',
                    axis_norm='1.0'),
               dict(cand_id=k, band='46MHz', date=keep_n, stokes='I', pos_kind='fitted', peak_jy='1.0', size_beams='%.2f' % sz,
                    size_err_beams='%.2f' % se[0] if se else '', axis_norm='%.2f' % ax)]
        mem += [dict(source_id=sid, cand_id=g, band='46MHz', det_snr='9.0'), dict(source_id=sid, cand_id=k, band='46MHz',
                                                                                  det_snr='%.2f' % snr)]
        sv.append(dict(source_id=sid, band='46MHz', identity_id=sid.split('_')[0], n_det=2, best_cand_id=g, best_snr='9.0',
                       promotion=promo, xm_best=xm))
        for c_, night in ((g, NIGHTS[0]), (k, NIGHTS[6])):
            page = os.path.join(R, 'candidates', 'I', f'{sid}_{lst}_{night}_46MHz')
            os.makedirs(page, exist_ok=True)
            b = int(c_.split('T')[1][:2])
            open(os.path.join(page, f'rank0001_{lst}_{night}_bin{b}_46MHz.png'), 'w').close()
    _wcsv(mp, ['cand_id', 'band', 'date', 'stokes', 'pos_kind', 'peak_jy', 'size_beams', 'size_err_beams', 'axis_norm'], mc)
    _wcsv(os.path.join(d, '46MHz_source_members.csv'), ['source_id', 'cand_id', 'band', 'det_snr'], mem)
    _wcsv(os.path.join(d, '46MHz_sources_survivors.csv'),
          ['source_id', 'band', 'identity_id', 'n_det', 'best_cand_id', 'best_snr', 'promotion', 'xm_best'], sv)


def prod_rejudge(PDROP, table, tr, lsts, gate, approved):
    """Production's drop (pinned) on the decision table: its re-judging (_ctx) per LST with SIZE_GATE_7_8 = ``gate`` (what
    P3_SIZE_GATE_7_8 sets; unset = 1.7), then filter_rows over every members table - (REJ, its 'detection' REC rows)."""
    with Patch((PDROP, 'SIZE_GATE_7_8', gate), (PDROP, 'APPROVED', approved)):
        PDROP.OM.clear()
        PDROP.WHY.clear()
        del PDROP.REC[:]
        PDROP.CNT.clear()
        PDROP._CTX.clear()
        PDROP.REJ.clear()
        PDROP.load(table)
        for L in lsts:
            R = os.path.join(tr, f'Run_SLST{L[:2]}B')
            PDROP._ctx(L, R)
            for S in ('I', 'V'):
                for T in ('sb', 'wb'):
                    dd = os.path.join(R, f'source_catalogs_{S}_{T}')
                    for nm in sorted(os.listdir(dd)):
                        if nm.endswith('_source_members.csv'):
                            PDROP.filter_rows(L, R, f'source_catalogs_{S}_{T}/{nm}', _rows(os.path.join(dd, nm)))
        return dict(PDROP.REJ), [dict(r) for r in PDROP.REC if r['kind'] == 'detection']


def test_tenmin_rejudge():
    """THE 10-MINUTE RE-JUDGING (exopipe_ops edf3263 + 35aad1a; the V3 round): on partial survivors the stage's prediction
    (run_tenmin: 'source re-judged' rows, the reasons) = production's drop (pinned sublst_deep_omission_drop: _ctx's REJ), for
    BOTH size rules - under 'envelope' the remaining single carries the rule's verdict and no fixed 7-8 sigma gate acts (the
    drop given P3_SIZE_GATE_7_8 = inf, as the builder), under 'production' (the parity file) the drop's 1.7 beams; the rule is
    the source's LST's (search_sublst.SIZE_RULE_BY_LST: with 05h and 06h under two rules, the 05h sources are judged by 05h's
    gate whichever LST comes first); the members of a re-judged-out source get no 'detection' row (production's filter_rows);
    the summary records the gate of each LST; G11 refuses without the go file; G10 refuses where survival rests on a
    statistic not re-derived (production too)."""
    DO, C = _DO(), _cfg()
    SDO, PDO, PDROP = _prod()
    root, rdir, sl, tr, frms = tenmin_world('rejudge', seed=11)
    lsts = ['05h', '06h']
    merge_ready(tr, lsts)
    rejudge_ready(tr)
    go = os.path.join(root, 'go.txt')
    open(go, 'w').write('the test go\n')
    for rule, gate, gate_txt in (('production', 1.7, '1.7'), ('envelope', float('inf'), 'inf')):
        out = os.path.join(root, f'stage_{rule}')
        set_job_rule(sl, rule)                      # the jobs searched under the rule the configuration applies (G12)
        with Patch((C.paths, 'SUBLST_ROOT', sl), (C.paths, 'TRANSIENTS_ROOT', tr),
                   (C.search_sublst, 'SIZE_RULE_BY_LST', by_lst(rule, lsts)),
                   (C.catalog_omission, 'TENMIN_REJUDGE_APPROVED', go)):
            for L in lsts:
                assert DO.tenmin_size_gate(L)[:2] == (gate, {'P3_SIZE_GATE_7_8': 'inf'} if rule == 'envelope' else {}), rule
            summ = DO.run_tenmin(lsts, out, rdir=rdir, seed_dir='', frame_rms=frms)
        rec = _rows(os.path.join(out, 'deep_omission_dropped.csv'))
        port = {(r['lst'], r['stokes'], r['view'], r['source_id'], r['band']): r['why'] for r in rec if r['kind'] == 'source re-judged'}
        REJ, pdet = prod_rejudge(PDROP, os.path.join(out, 'deep_omission.csv'), tr, lsts, gate, go)
        prod = {k: 're-judged on the members it keeps: %s' % v for k, v in REJ.items()}
        assert port == prod, (rule, sorted(set(port.items()) ^ set(prod.items()))[:4])
        assert {k[3] for k in port} == REJUDGE_OUT[rule], (rule, sorted(port))
        assert summ['rejudged'] == len(REJUDGE_OUT[rule]) and summ['rejudge_size_gate'] == dict(
            rule=rule, gate_beams=gate_txt, lst_rules={L: rule for L in lsts}, lst_gate_beams={L: gate_txt for L in lsts}), \
            summ['rejudge_size_gate']
        K = lambda r: (r['lst'], r['stokes'], r['view'], r['source_id'], r['band'], r['cand_id'], r['night'], r['why'])
        got = collections.Counter(K(r) for r in rec if r['kind'] == 'detection')
        assert got == collections.Counter(K(r) for r in pdet), (rule, sum(got.values()), len(pdet))
        assert not [r for r in rec if r['kind'] == 'detection' and r['source_id'] in REJUDGE_OUT[rule]], rule
        assert any(r['kind'] == 'detection' and r['source_id'] == 'JR03_46MHz' for r in rec)    # a survivor's omitted member: listed
        from exopipe.phase3.core import validate
        for t in validate.run('omission_record', os.path.join(out, 'deep_omission_dropped.csv'), tier='sublst'):
            assert t['passed'], (rule, t)
    # the 7-8 sigma reason names production's gate and the measured size; under 'envelope' no size reason at all
    why1 = [r['why'] for r in _rows(os.path.join(root, 'stage_production', 'deep_omission_dropped.csv'))
            if r['kind'] == 'source re-judged' and r['source_id'] == 'JR01_46MHz']
    assert why1 and '7-8 sigma size/axis gate' in why1[0] and 'size 1.85' in why1[0] and '> 1.7' in why1[0], why1
    assert not [r for r in _rows(os.path.join(root, 'stage_envelope', 'deep_omission_dropped.csv')) if 'size/axis gate' in r['why']]
    # THE RULE IS PER LST: 05h and 06h under two rules (each LST's jobs under its own), the LSTs in both orders - the 05h
    # sources (REJUDGE_SOURCES) are re-judged by 05h's gate, as production's drop with that gate judges them; the summary
    # names both rules and gates
    for r05, r06, order in (('production', 'envelope', ['06h', '05h']), ('envelope', 'production', ['06h', '05h']),
                            ('production', 'envelope', ['05h', '06h'])):
        m = dict(by_lst(r05, ['05h']), **{'06h': r06})
        out = os.path.join(root, f'stage_mixed_{r05}_{order[0]}')
        with Patch((C.paths, 'SUBLST_ROOT', sl), (C.paths, 'TRANSIENTS_ROOT', tr), (C.search_sublst, 'SIZE_RULE_BY_LST', m),
                   (C.catalog_omission, 'TENMIN_REJUDGE_APPROVED', go)):
            set_job_rule(sl, 'configured')
            summ = DO.run_tenmin(order, out, rdir=rdir, seed_dir='', frame_rms=frms)
        port = {(r['lst'], r['stokes'], r['view'], r['source_id'], r['band']): r['why']
                for r in _rows(os.path.join(out, 'deep_omission_dropped.csv')) if r['kind'] == 'source re-judged'}
        REJ, _pdet = prod_rejudge(PDROP, os.path.join(out, 'deep_omission.csv'), tr, ['05h'],
                                  1.7 if r05 == 'production' else float('inf'), go)
        assert port == {k: 're-judged on the members it keeps: %s' % v for k, v in REJ.items()}, (r05, order, sorted(port))
        assert {k[3] for k in port} == REJUDGE_OUT[r05] and {k[0] for k in port} == {'05h'}, (r05, order, sorted(port))
        g = {'production': '1.7', 'envelope': 'inf'}
        assert summ['rejudge_size_gate'] == dict(rule=DO.PER_LST, gate_beams=DO.PER_LST, lst_rules={'05h': r05, '06h': r06},
                                                 lst_gate_beams={'05h': g[r05], '06h': g[r06]}), summ['rejudge_size_gate']
    # G12: an LST's search jobs must be searched under ITS configured rule - a job without the envelope's record (production's
    # search) at an envelope LST, or envelope records at a production LST, refuse; and an LST without any job under 'envelope'
    for rule, jobs_rule, lsts_off in (('envelope', 'production', ['06h']), ('production', 'envelope', None)):
        set_job_rule(sl, 'envelope')
        set_job_rule(sl, jobs_rule, lsts=lsts_off)
        with Patch((C.paths, 'SUBLST_ROOT', sl), (C.paths, 'TRANSIENTS_ROOT', tr),
                   (C.search_sublst, 'SIZE_RULE_BY_LST', by_lst(rule, lsts)),
                   (C.catalog_omission, 'TENMIN_REJUDGE_APPROVED', go)):
            try:
                DO.run_tenmin(lsts, os.path.join(root, f'stage_g12_{rule}'), rdir=rdir, seed_dir='', frame_rms=frms)
                raise AssertionError('G12 did not refuse')
            except Exception as e:
                assert 'G12' in str(e) and ('06h' in str(e) if lsts_off else '05h' in str(e)), e
    # ... and the check is per LST: jobs that are right for one LST's rule do not pass another LST's
    set_job_rule(sl, 'envelope', lsts=['05h'])
    set_job_rule(sl, 'production', lsts=['06h'])
    for m, bad in ((dict(by_lst('envelope', ['05h']), **{'06h': 'production'}), None),
                   (by_lst('envelope', lsts), '06h'), (by_lst('production', lsts), '05h')):
        with Patch((C.paths, 'SUBLST_ROOT', sl), (C.search_sublst, 'SIZE_RULE_BY_LST', m)):
            try:
                assert DO.tenmin_rule_check(lsts) == {'05h': 'envelope', '06h': 'production'} and bad is None, bad
            except AssertionError:
                raise
            except Exception as e:
                assert bad and 'G12' in str(e) and bad in str(e), (bad, e)
    with Patch((C.search_sublst, 'SIZE_RULE_BY_LST', {k: v for k, v in by_lst('envelope').items() if k != '06h'})):
        try:
            DO.tenmin_size_gate('06h')
            raise AssertionError('an LST the mapping does not name must refuse')
        except Exception as e:
            assert 'G12' in str(e) and '06h' in str(e), e
    set_job_rule(sl, 'envelope')
    bare = os.path.join(root, 'bare_sl')
    shutil.copytree(sl, bare, ignore=shutil.ignore_patterns('search_B'))
    with Patch((C.paths, 'SUBLST_ROOT', bare), (C.paths, 'TRANSIENTS_ROOT', tr), (C.catalog_omission, 'TENMIN_REJUDGE_APPROVED', go),
               (C.search_sublst, 'SIZE_RULE_BY_LST', by_lst('envelope', lsts))):
        try:
            DO.tenmin_rule_check(lsts)
            raise AssertionError('G12 accepted an LST without search jobs under the envelope')
        except Exception as e:
            assert 'G12' in str(e) and 'no 10-minute search job' in str(e), e
    set_job_rule(sl, 'configured')
    # G11: re-judging removes sources and no go is recorded - refused before anything is written
    with Patch((C.paths, 'SUBLST_ROOT', sl), (C.paths, 'TRANSIENTS_ROOT', tr),
               (C.catalog_omission, 'TENMIN_REJUDGE_APPROVED', os.path.join(root, 'no_go.txt'))):
        try:
            DO.run_tenmin(lsts, os.path.join(root, 'stage_nogo'), rdir=rdir, seed_dir='', frame_rms=frms)
            raise AssertionError('G11 did not refuse')
        except Exception as e:
            assert 'G11' in str(e), e
    assert not os.path.exists(os.path.join(root, 'stage_nogo', 'deep_omission_dropped.csv'))
    # G10: a cross-match E promotion rests on the members left - refused (production refuses the same)
    root2, rdir2, sl2, tr2, frms2 = tenmin_world('rejudge_g10', seed=11)
    merge_ready(tr2, lsts)
    rejudge_ready(tr2, extra=(('JR07_46MHz', 6.5, 1.0, 1.0, 'E:gaia', ''),))
    with Patch((C.paths, 'SUBLST_ROOT', sl2), (C.paths, 'TRANSIENTS_ROOT', tr2), (C.catalog_omission, 'TENMIN_REJUDGE_APPROVED', go)):
        try:
            DO.run_tenmin(lsts, os.path.join(root2, 'stage'), rdir=rdir2, seed_dir='', frame_rms=frms2)
            raise AssertionError('G10 did not refuse')
        except Exception as e:
            assert 'G10' in str(e) and 'JR07_46MHz' in str(e), e
    try:
        prod_rejudge(PDROP, os.path.join(root, 'stage_production', 'deep_omission.csv'), tr2, lsts, 1.7, go)
        raise AssertionError('production did not refuse')
    except SystemExit as e:
        assert 'REFUSING re-judging' in str(e) and 'E:gaia' in str(e), e


def prod_merge_copy(ops_dir, tr, sl):
    """production's sublst_cumulative.py with its two data roots (T, SL) pointed at the fixture - the one line rewritten,
    refused if production changed it - and sublst_deep_omission_drop.py verbatim, into ``ops_dir`` (the merge imports the drop
    and, since d1616d6, gate_inputs from its own directory)."""
    os.makedirs(ops_dir, exist_ok=True)
    src = _ops_src('sublst_cumulative.py')
    line = "T = '/data07/gh/phase3/transients'; SL = '/lustre/gh/main/phase3/sublst'"
    assert src.count(line) == 1, 'production changed the merge\'s root line: update the fixture rewrite'
    open(os.path.join(ops_dir, 'sublst_cumulative.py'), 'w').write(src.replace(line, f'T = {tr!r}; SL = {sl!r}'))
    shutil.copy(os.path.join(pinned_ops(), 'sublst_deep_omission_drop.py'), ops_dir)
    shutil.copy(os.path.join(pinned_ops(), 'build_source_catalogs_v3.py'), ops_dir)    # the drop's re-judging reads its THR (edf3263)
    # the merge's ghost-track refusal (exopipe_ops d1616d6) imports gate_inputs from its own directory: production's live file, run
    # in place by the port too (lib/catalog/tier_sublst.py), so not pinned - as the builder beside the pinned files
    shutil.copy(os.path.join(OPS, 'gate_inputs.py'), ops_dir)
    # the master identity (exopipe_ops fa669f0; R-GREGG-20261117-TENMIN-MASTER-IDENTITY-BEFORE-RELEASE1), run right after the
    # merge: production's live file, run in place by the stage
    shutil.copy(os.path.join(OPS, 'sublst_master_identity.py'), ops_dir)


def stub_master_grouping(B, G, label, u=None):
    """sublst_build.batch_grouping's stand-in on the merge fixture (its master_catalog has no positions to group): one design-B
    identity per served identity (a served member detection -> its survivors row's identity_id; any other detection of the build
    its own), so production's master identity merges nothing and passes M1-M4 on the REAL merge's catalogs. Not a grouping
    product: nothing recorded on u. The real grouping and a real merge of identities: tests/test_tenmin_master_identity.py."""
    out = {}
    for S in ('I', 'V'):
        gid = {}
        for T in ('sb', 'wb'):
            d = os.path.join(B, f'source_catalogs_{S}_{T}')
            if not os.path.isdir(d):
                continue
            surv = {}
            for p in sorted(glob.glob(os.path.join(d, '*_sources_survivors.csv'))):
                for r in _rows(p):
                    surv[(r['source_id'], r['band'])] = r['identity_id']
            for p in sorted(glob.glob(os.path.join(d, '*_source_members.csv'))):
                for r in _rows(p):
                    if (r['source_id'], r['band']) in surv:
                        gid[r['cand_id']] = 'B_' + surv[(r['source_id'], r['band'])]
        cids = [r['cand_id'] for r in _rows(os.path.join(B, 'master_catalog.csv')) if r['stokes'] == S]
        os.makedirs(os.path.join(G, f'grouping_{S}'), exist_ok=True)
        p = os.path.join(G, f'grouping_{S}', 'detections.csv')
        _wcsv(p, ['cand_id', 'identity_id'], [dict(cand_id=c, identity_id=gid.get(c, 'B_' + c)) for c in cids])
        out[S] = (p, dict(detections=len(cids)))
    return out


def test_serve_build_merge():
    """Q review F9: `serve --tier sublst` build with the REAL in-place merge (production's code, its roots pointed at a tiny
    fixture, run through scripts.run / core.legacy.run - SUBLST_DEEP_OMISSION survives its SUBLST_* clearing): the merge drops
    exactly the detections the stage predicts, the build's record is registered (class omission_record) and passes its
    content and per-instant tests, no omitted row is left in the build, the LST runs keep their files. The build is stopped
    after the merge (build_localizations stubbed). The V3 round: partial survivors (REJUDGE_SOURCES) - the merge's own
    re-judging removes exactly the sources the stage predicts, with 05h and 06h under the envelope size rule
    (search_sublst.SIZE_RULE_BY_LST: the merge given P3_SIZE_GATE_7_8 = inf) and under production's (as committed for these
    LSTs and in the parity file: 1.7 beams), JR01 only under the latter."""
    import types
    from exopipe.phase3.core import record
    from exopipe.phase3.lib.serve import sublst_build
    DO, C = _DO(), _cfg()
    root, rdir, sl, tr, frms = tenmin_world('serve_merge', seed=13)
    lsts = ['05h', '06h']
    merge_ready(tr, lsts)
    rejudge_ready(tr)
    ops_dir = os.path.join(root, 'ops')
    prod_merge_copy(ops_dir, tr, sl)
    real_run, calls = sublst_build.scripts.run, []

    def run_(name, args=(), **kw):
        calls.append(name)
        if name in ('sublst_cumulative', 'sublst_master_identity'):
            return real_run(name, args, **kw)
        return types.SimpleNamespace(ok=False, rc=1, tail='stopped by the test', reason='stopped by the test', refused=False)
    out = os.path.join(root, 'out')
    U = os.path.join(out, 'sublst', 'Run_SLSTB')
    plan = types.SimpleNamespace(run_name='Run_SLSTB', lsts=lsts, parity=True, U=U, U_src=U, out=out)
    run = record.Run('serve', ['test_serve_build_merge'], out, C)
    os.environ['SUBLST_DEEP_OMISSION'] = '/nonexistent/an_inherited_table.csv'     # cleared by core.legacy.run, then set
    try:
        with Patch((C.paths, 'SUBLST_ROOT', sl), (C.paths, 'TRANSIENTS_ROOT', tr), (C.catalog_omission, 'REFUSALS', rdir),
                   (C.catalog_omission, 'TENMIN_FRAME_RMS', frms), (C.catalog_omission, 'TENMIN_RMS_CACHE_SEED', ''),
                   (sublst_build.scripts, 'run', run_), (sublst_build.scripts, 'ops_root', lambda: ops_dir),
                   (sublst_build, 'lst_run', lambda l: os.path.join(tr, f'Run_SLST{l[:2]}B')),
                   (sublst_build, 'batch_grouping', stub_master_grouping),
                   # production-built LST runs, a parity plan: production's grouping, as the parity file sets it (item F.3)
                   (C.catalog_grouping, 'GROUPING', 'production'), (C.catalog_grouping, 'MULTIPLES_RULE', 'production'),
                   (C.search_sublst, 'SIZE_RULE_BY_LST', by_lst('envelope', lsts))):
            set_job_rule(sl, 'configured')
            u = sublst_build.build_stage(run, plan)
            summ = DO.run_tenmin(lsts, os.path.join(root, 'stage'), seed_dir='')
        set_job_rule(sl, 'configured')
    finally:
        os.environ.pop('SUBLST_DEEP_OMISSION', None)
    B = sublst_build.build_dir(plan)
    assert calls == ['sublst_cumulative', 'sublst_master_identity', 'build_localizations'], calls
    assert u.status == 'refused' and 'G9 localizations failed' in u.reason, (u.status, u.reason)
    # G13 the master identity ran on the real merge's catalogs (production's script: M1-M4 passed, nothing merged) and its
    # outcome test passed for every served Stokes
    mi = u.meta['master_identity']
    assert mi['how'].startswith('production grouping') and set(mi['outcome']) == {'I', 'V'} and all(
        o['splits'] == o['unlinked'] == o['twice'] == o['blank'] == 0 and o['members'] > 0 for o in mi['outcome'].values()), mi
    assert any(n.startswith('MASTER-IDENTITY OK') for n in u.notes), u.notes
    assert os.path.exists(os.path.join(B, 'source_catalogs', 'master_identity_summary.txt'))
    table = [o['path'] for o in u.outputs if o['class'] == 'omission_decisions'][0]
    assert filecmp.cmp(table, os.path.join(B, 'deep_omission.csv'), shallow=False), 'the merge copied another table'
    K = lambda r: (r['lst'], r['stokes'], r['view'], r['source_id'], r['band'], r['cand_id'], r['night'], r['why'])
    merged = collections.Counter(K(r) for r in _rows(os.path.join(B, 'deep_omission_dropped.csv')) if r['kind'] == 'detection')
    stage = collections.Counter(K(r) for r in _rows(os.path.join(root, 'stage', 'deep_omission_dropped.csv'))
                                if r['kind'] == 'detection')
    assert merged == stage and sum(stage.values()) == summ['omitted'] > 0, (sum(merged.values()), sum(stage.values()))
    outs = {o['class']: o for o in u.outputs}
    assert outs['omission_record']['path'] == os.path.join(B, 'deep_omission_dropped.csv')
    names = {t['name'] for t in u.tests}
    assert {'omission_record.removals_follow_decisions', 'omission_record.per_instant'} <= names, names
    assert all(t['passed'] for t in u.tests), [t for t in u.tests if not t['passed']]
    OM4 = {k[:4] for k in DO.omitted_keys(_rows(table))}
    left = [r['cand_id'] for r in _rows(os.path.join(B, 'master_catalog.csv'))
            if (lambda m: m and (m.group(2), m.group(4), m.group(3), r['stokes']) in OM4)(DO.TENMIN_CID.match(r['cand_id']))]
    assert not left, f'omitted rows left in the build master_catalog: {left[:3]}'
    gone, kept_in_run = 0, 0
    for S in ('I', 'V'):
        for page in os.listdir(os.path.join(tr, 'Run_SLST05B', 'candidates', S)) + os.listdir(os.path.join(tr, 'Run_SLST06B', 'candidates', S)):
            for L in lsts:
                d = os.path.join(tr, f'Run_SLST{L[:2]}B', 'candidates', S, page)
                for fn in (os.listdir(d) if os.path.isdir(d) else []):
                    parts = fn[:-4].split('_')          # rank0001 <lst> <night> bin<k> <band>
                    if (parts[1], parts[4], parts[2], S) in OM4:
                        kept_in_run += 1
                        gone += not os.path.exists(os.path.join(B, 'candidates', S, page, fn))
    assert kept_in_run and gone == kept_in_run, (gone, kept_in_run)    # every omitted block left the build, none left a run
    # the re-judging under both size rules: the merge's own (in place) = the stage's prediction
    RJ = lambda p: {(r['lst'], r['stokes'], r['view'], r['source_id'], r['band']): r['why'] for r in _rows(p)
                    if r['kind'] == 'source re-judged'}
    assert RJ(os.path.join(B, 'deep_omission_dropped.csv')) == RJ(os.path.join(root, 'stage', 'deep_omission_dropped.csv'))
    assert {k[3] for k in RJ(os.path.join(B, 'deep_omission_dropped.csv'))} == REJUDGE_OUT['envelope']
    calls.clear()
    with Patch((C.paths, 'SUBLST_ROOT', sl), (C.paths, 'TRANSIENTS_ROOT', tr), (C.catalog_omission, 'REFUSALS', rdir),
               (C.catalog_omission, 'TENMIN_FRAME_RMS', frms), (C.catalog_omission, 'TENMIN_RMS_CACHE_SEED', ''),
               (sublst_build.scripts, 'run', run_), (sublst_build.scripts, 'ops_root', lambda: ops_dir),
               (sublst_build, 'lst_run', lambda l: os.path.join(tr, f'Run_SLST{l[:2]}B')),
               (sublst_build, 'batch_grouping', stub_master_grouping),
               (C.catalog_grouping, 'GROUPING', 'production'), (C.catalog_grouping, 'MULTIPLES_RULE', 'production')):
        assert {L: C.search_sublst.SIZE_RULE_BY_LST[L] for L in lsts} == {L: 'production' for L in lsts}, 'as committed'
        u2 = sublst_build.build_stage(record.Run('serve', ['test_serve_build_merge_prodrule'], out, C), plan)
        DO.run_tenmin(lsts, os.path.join(root, 'stage_prodrule'), seed_dir='')
    assert u2.status == 'refused' and 'G9 localizations failed' in u2.reason, (u2.status, u2.reason)
    assert all(t['passed'] for t in u2.tests), [t for t in u2.tests if not t['passed']]
    got = RJ(os.path.join(B, 'deep_omission_dropped.csv'))
    assert got == RJ(os.path.join(root, 'stage_prodrule', 'deep_omission_dropped.csv')) and {k[3] for k in got} == \
        REJUDGE_OUT['production'], sorted(got)
    merged2 = collections.Counter(K(r) for r in _rows(os.path.join(B, 'deep_omission_dropped.csv')) if r['kind'] == 'detection')
    stage2 = collections.Counter(K(r) for r in _rows(os.path.join(root, 'stage_prodrule', 'deep_omission_dropped.csv'))
                                 if r['kind'] == 'detection')
    assert merged2 == stage2, (sum(merged2.values()), sum(stage2.values()))


# ---------------------------------------------------------------------------------------------------------------------

def test_serve_merge_floor():
    """The below-floor list with PRODUCTION'S merge and drop (their pinned text, the data roots pointed at the fixture) run through
    the per-LST runner as the design-B serve runs them (sublst_build.merge_call, scripts.run_through): one listed detection per
    LST, in a cell the table keeps and in no source (the LST build dropped it), leaves the merged pertie_detections.csv and
    master_catalog.csv; every other row of every table is the one of the same merge without a list; the list goes into the build
    and check_merge_omission accepts it. A listed detection still a member of a source of its LST run refuses the merge."""
    import types
    from exopipe.phase3.lib.catalog.wraps import builder_grouping as BG
    from exopipe.phase3.lib.serve import sublst_build as SB
    DO, C = _DO(), _cfg()
    root, rdir, sl, tr, frms = tenmin_world('serve_merge_floor', seed=13)
    lsts, runs = ['05h', '06h'], {L: os.path.join(tr, f'Run_SLST{L[:2]}B') for L in ('05h', '06h')}
    with Patch((C.paths, 'SUBLST_ROOT', sl), (C.paths, 'TRANSIENTS_ROOT', tr)):
        DO.run_tenmin(lsts, os.path.join(root, 'plain'), rdir=rdir, seed_dir='', frame_rms=frms)
        om0 = BG.Omission(os.path.join(root, 'plain', 'deep_omission.csv'))
        low = [kept_rows(runs[L], om0)[0] for L in lsts]
    members = {}                                        # the members tables that hold them, as they were
    for R in runs.values():
        for p in glob.glob(os.path.join(R, 'source_catalogs_*', '*_source_members.csv')):
            rows = _rows(p)
            if any(r['cand_id'] in low for r in rows):
                members[p] = rows
                _wcsv(p, list(rows[0]), [r for r in rows if r['cand_id'] not in low])
    assert len(members) == 2, list(members)
    merge_ready(tr, lsts)
    table = os.path.join(root, 'listed', 'deep_omission.csv')
    os.makedirs(os.path.dirname(table))
    shutil.copy(om0.path, table)
    rows = [dict(zip(('lst', 'band', 'night', 'stokes'), BG.cell_of(c)), cand_id=c, elevation_deg=24.9, elevation_peak_deg=30,
                 floor_deg=25) for c in low]
    q = os.path.join(root, 'list.csv')
    _wcsv(q, BG.FLOOR_COLS, [{k: r.get(k, '') for k in BG.FLOOR_COLS} for r in rows])
    with open(q, 'rb') as f:
        BG.write_cells(table, {k: BG._ndet(om0.detections.get(k)) for k in om0.cells}, floor=f.read())
    om = BG.Omission(table)
    ops_dir = os.path.join(root, 'ops')
    prod_merge_copy(ops_dir, tr, sl)

    def merge(name, o):
        """the merge of both LSTs, under two size rules (the runner then without a list too)"""
        B = os.path.join(root, name)
        with Patch((SB.scripts, 'ops_root', lambda: ops_dir), (C.search_sublst, 'SIZE_RULE_BY_LST', by_lst('envelope', ['05h']))):
            runner, env, _rec = SB.merge_call(lsts, o.path, floor=o)
            assert runner == SB.rejudge_runner(), (name, runner)
            res = SB.scripts.run_through(runner, 'sublst_cumulative', [B] + lsts, env=env, log=os.path.join(root, name + '.log'))
        return B, res
    (B0, r0), (B1, r1) = merge('B0', om0), merge('B1', om)
    assert r0.ok and r1.ok, (r0.tail[-600:], r1.tail[-600:])
    files = {b: {os.path.relpath(p, b) for p in glob.glob(os.path.join(b, '*.csv')) + glob.glob(os.path.join(b, '*', '*.csv'))}
             for b in (B0, B1)}
    assert files[B1] - files[B0] == {SB.FLOOR_COPY} and files[B0] < files[B1], (files[B0], files[B1])
    left = {}
    for rel in sorted(files[B0]):
        a, b = _csv_rows(os.path.join(B0, rel)), _csv_rows(os.path.join(B1, rel))
        if a != b:
            left[rel] = sorted(r[a[0].index('cand_id')] for r in a if r not in b)
            assert [r for r in a if r in b] == b, rel
    assert left == {'master_catalog.csv': sorted(low), 'pertie_detections.csv': sorted(low)}, left

    def refuse(why):
        raise _refused()(why)
    u = types.SimpleNamespace(meta={}, note=lambda x: None, refuse=refuse)
    SB.check_merge_omission(B1, om, u)
    assert u.meta['merge_omission']['floor_list']['rows'] == 2, u.meta
    SB.check_merge_omission(B0, om0, u)
    assert 'floor_list' not in u.meta['merge_omission'], u.meta
    # an LST run whose source still holds the detection was not built by the grouping that has the list
    p, rows = sorted(members.items())[0]
    _wcsv(p, list(rows[0]), rows)
    r2 = merge('B2', om)[1]
    assert not r2.ok and 'was not built by the grouping that has the list' in r2.tail and os.path.basename(p) in r2.tail, \
        r2.tail[-600:]


def test_gates():
    from exopipe.phase3.core.record import Refusal
    DO, C = _DO(), _cfg()
    root, rdir, proto, runs = snapshot_world('gates', seed=3)

    def refused(fn, want):
        try:
            fn()
        except Refusal as e:
            assert want in str(e), (want, str(e))
            return
        raise AssertionError(f'no refusal ({want})')
    refused(lambda: DO.run_snapshot(runs, os.path.join(root, 'o1'), rdir=os.path.join(root, 'none'), proto=proto), 'G1: no deep')
    os.makedirs(os.path.join(root, 'empty'))
    refused(lambda: DO.run_snapshot(runs, os.path.join(root, 'o2'), rdir=os.path.join(root, 'empty'), proto=proto), 'holds no')
    bad = os.path.join(root, 'foreign')
    shutil.copytree(rdir, bad)
    with open(os.path.join(bad, '05h_46MHz_beam_excluded.csv'), 'a') as f:
        f.write('06h,46MHz,2025-01-05,1,1,%s\n' % TAG)
    refused(lambda: DO.run_snapshot(runs, os.path.join(root, 'o3'), rdir=bad, proto=proto), 'not of its LST 05h')
    nothing = os.path.join(root, 'nothing')
    refused(lambda: DO.run_snapshot(runs + [nothing], os.path.join(root, 'o4'), rdir=rdir, proto=proto),
            'G9b: nothing: nothing has no sample_catalogs/')     # cutover row 70: the record gate comes first of all
    assert not os.path.exists(os.path.join(root, 'o4.rejudge')), 'nothing built before G9b'
    from exopipe.phase3.lib.catalog import run_samples as RS
    os.makedirs(nothing)
    RS.write(nothing, snapshot_chain_fixture.CLV15, RS.chain_names(), 'chain')
    refused(lambda: DO.run_snapshot(runs + [nothing], os.path.join(root, 'o4'), rdir=rdir, proto=proto), 'G2:')
    p = os.path.join(runs[0], 'candidates', '_identity', 'J0000+0003', 'detections.csv')
    os.rename(p, p + '.x')
    refused(lambda: DO.run_snapshot(runs, os.path.join(root, 'o5'), rdir=rdir, proto=proto), 'G3: T1A identity J0000+0003')
    os.rename(p + '.x', p)
    cat = os.path.join(runs[1], 'source_catalogs_V_10s', 'stray_sources_survivors.csv')
    _wcsv(cat, ['source_id', 'identity_id', 'review_dir'], [dict(source_id='Jx_stray', identity_id='J9999+9999', review_dir='x')])
    refused(lambda: DO.run_snapshot(runs, os.path.join(root, 'o6'), rdir=rdir, proto=proto), 'G4:')
    os.remove(cat)
    # G4b / G4c (V_combview review F4): incomplete batch inputs refuse, never booked as a deep omission nor lost unrecorded
    st = os.path.join(runs[0], 'served_tiers.csv')
    os.rename(st, st + '.x')
    refused(lambda: DO.run_snapshot(runs, os.path.join(root, 'o6b'), rdir=rdir, proto=proto), 'G4b: T1A has no served_tiers.csv')
    os.rename(st + '.x', st)
    cdir = os.path.join(runs[0], 'source_catalogs_I_10s')       # I3: a per-tier catalogue lost (survivors + members)
    lost = sorted(f for f in os.listdir(cdir) if f.endswith('_sources_survivors.csv'))
    keep = {f: open(os.path.join(cdir, f), 'rb').read() for f in os.listdir(cdir)}
    for f in os.listdir(cdir):
        os.remove(os.path.join(cdir, f))
    refused(lambda: DO.run_snapshot(runs, os.path.join(root, 'o6c'), rdir=rdir, proto=proto), 'G4b: T1A tier 10s')
    for f, b in keep.items():
        open(os.path.join(cdir, f), 'wb').write(b)
    assert lost and not os.path.exists(os.path.join(root, 'o6b')) and not os.path.exists(os.path.join(root, 'o6c'))
    # I2: a kept per-tier source's page detections.csv emptied (its member rows kept or not: G4c either way) - a source of an
    # identity the intact world keeps (a dropped identity's sources are dropped before their pages are read)
    DO.run_snapshot(runs, os.path.join(root, 'o6ok'), rdir=rdir, proto=proto)
    gone = {r['identity'] for r in _rows(os.path.join(root, 'o6ok', 'deep_omission_dropped.csv'))
            if r['kind'] == 'identity dropped' and r['batch'] == 'T1A'}
    src = next(r for f in lost for r in _rows(os.path.join(cdir, f)) if r['identity_id'] not in gone)
    dp = os.path.join(runs[0], src['review_dir'], 'detections.csv')
    keep_d = open(dp, 'rb').read()
    _wcsv(dp, DET_COLS, [])
    refused(lambda: DO.run_snapshot(runs, os.path.join(root, 'o6d'), rdir=rdir, proto=proto),
            f'G4c: T1A source_catalogs_I_10s source {src["source_id"]}: its page')
    open(dp, 'wb').write(keep_d)
    # G6: a served detection in an ABSENT key (05h 55 MHz night 8 has no record): refused; 'production' keeps and counts it
    _wcsv(os.path.join(runs[1], 'candidates', '_identity', 'J0000+0009', 'detections.csv'), DET_COLS,
          [detection('05h', NIGHTS[7], '55MHz', 'I', '10s', 1, 8.0, random.Random(1))])
    g = os.path.join(runs[1], 'source_catalogs', 'Red_sources_survivors.csv')
    gen = _rows(g)
    _wcsv(g, list(gen[0]), gen + [dict(gen[0], source_id='J0000+0009', review_dir='candidates/_identity/J0000+0009')])
    refused(lambda: DO.run_snapshot(runs, os.path.join(root, 'o7'), rdir=rdir, proto=proto), 'G6: 1 deep-refused keys')
    with Patch((C.catalog_omission, 'ABSENT_WITH_SERVED', 'production')):
        s = DO.run_snapshot(runs, os.path.join(root, 'o8'), rdir=rdir, proto=proto)
    assert s['absent_with_served'] == 1, s


def test_content():
    """The content tests refuse what they must; the per-instant test reads the writer's own templates."""
    DO = _DO()
    from exopipe.phase3.lib.catalog import tests_deep_omission as TD
    from exopipe.phase3.lib.catalog import tests_per_instant as PI
    root, rdir, proto, runs = snapshot_world('content', seed=5)
    out = os.path.join(root, 'port')
    DO.run_snapshot(runs, out, rdir=rdir, proto=proto)
    dec, rec = os.path.join(out, 'deep_omission.csv'), os.path.join(out, 'deep_omission_dropped.csv')
    assert TD.check_decisions(dec)[0] and TD.check_record(rec)[0] and PI.check_omission(rec)[0]
    rows, hdr = _rows(dec), list(_rows(dec)[0])
    # the omission kinds are the writer's: its texts classify, added words do not
    for r in rows:
        if r['verdict'] == 'OMIT':
            assert PI.omission_kind(DO.why_part(r['gates'], r['reason'])), r
    assert PI.omission_kind('beam: tier rms above threshold of night 2025-01-03') is None
    assert PI.omission_kind('stale_input: tier rms above threshold') is None
    assert set(k for k, *_ in PI.omission_templates()) == {'deep omission', 'deep omission (wideband member)'}

    def mutated(path, rows_, fix, check, want):
        bad = os.path.join(root, 'mut', os.path.basename(path))
        os.makedirs(os.path.dirname(bad), exist_ok=True)
        rr = [dict(r) for r in rows_]
        fix(rr)
        _wcsv(bad, list(rows_[0]), rr)
        if bad.endswith('_dropped.csv'):
            shutil.copy(dec, os.path.join(os.path.dirname(bad), 'deep_omission.csv'))
        ok, val, det = check(bad)
        assert not ok and want in det, (want, det)

    def flip(rr):                                     # a KEEP made OMIT (its values pass)
        r = next(r for r in rr if r['verdict'] == 'KEEP')
        r['verdict'] = 'OMIT'
    mutated(dec, rows, flip, TD.check_decisions, 'with rms_pass 1 rate_pass 1')

    def orphan(rr):                                   # a member row whose member has no decision of its own night
        r = next(r for r in rr if r['gates'].startswith('member '))
        r['night'] = '2024-12-31'
    mutated(dec, rows, orphan, TD.check_decisions, 'has no decision row of its own night')
    rr0 = _rows(rec)

    def not_omit(rr):                                 # a removal whose key is no OMIT key
        r = next(r for r in rr if r['kind'] == 'detection')
        r['night'] = '2024-12-31'
    mutated(rec, rr0, not_omit, TD.check_record, 'is not an OMIT key')
    mutated(rec, rr0, not_omit, PI.check_omission, 'O1')

    def other_why(rr):                                # the text of another key
        ds = [r for r in rr if r['kind'] == 'detection']
        a = next(r for r in ds if r['why'] != ds[0]['why'])
        a['why'] = ds[0]['why']
    mutated(rec, rr0, other_why, PI.check_omission, 'O3')

    def undeclared(rr):
        r = next(r for r in rr if r['kind'] == 'detection')
        r['why'] = r['why'] + ' of night 2025-01-03'
    mutated(rec, rr0, undeclared, PI.check_omission, 'O2')

    def other_tier(rr):                               # a 1-minute removal recorded as 10-s
        r = next(r for r in rr if r['kind'] == 'detection' and r['tier'] == '1min')
        r['tier'] = '10s'
    mutated(rec, rr0, other_tier, PI.check_omission, 'O1')


def test_kept_product():
    """Q review F2: the kept product's content test (class omission_kept, K1-K4) refuses what the cumulative step must never
    apply: a kept detection of an OMIT key, a kept detection the record omits, a per-tier row missing or added against the
    record, a re-pointed source whose new best is not a kept detection of its identity, kept detections off the summary."""
    DO = _DO()
    from exopipe.phase3.lib.catalog import tests_deep_omission as TD
    root, rdir, proto, runs = snapshot_world('kept', seed=7)
    out = os.path.join(root, 'port')
    summ = DO.run_snapshot(runs, out, rdir=rdir, proto=proto)
    kp = os.path.join(out, 'deep_omission_kept.csv')
    ok, val, det = TD.check_kept(kp)
    assert ok and val == summ['kept'], det
    rows = _rows(kp)
    kinds = collections.Counter(r['kind'] for r in rows)
    assert set(kinds) <= set(DO.KEPT_KINDS) and {'detection kept', 'source dropped', 'source re-pointed', 'member row dropped',
                                                 'panel dropped', 'card2 member row dropped', 'card2 panel dropped',
                                                 'elevation-floor member row dropped', 'elevation-floor panel dropped',
                                                 'source routes'} <= set(kinds), kinds     # the re-judged kinds: test_snapshot_view
    rec = _rows(os.path.join(out, 'deep_omission_dropped.csv'))
    OM = DO.omitted_keys(_rows(os.path.join(out, 'deep_omission.csv')))

    def mutated(fix, want):
        d = os.path.join(root, 'mut_kept')
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(out, d)
        rr = [dict(r) for r in rows]
        fix(rr)
        _wcsv(os.path.join(d, 'deep_omission_kept.csv'), DO.KEPT_COLS, rr)
        ok_, _v, det_ = TD.check_kept(os.path.join(d, 'deep_omission_kept.csv'))
        assert not ok_ and want in det_, (want, det_)

    def omit_key(rr):                                   # a kept detection moved onto an OMIT key
        k = sorted(OM)[0]
        r = next(r for r in rr if r['kind'] == 'detection kept')
        r.update(lst=k[0], band=k[1], night=k[2], stokes=k[3], tier=k[4])
    mutated(omit_key, 'is an OMIT key')
    det0 = next(r for r in rec if r['kind'] == 'detection')

    def resurrect(rr):                                  # an omitted detection listed as kept (its own key unchanged)
        r = next(r for r in rr if r['kind'] == 'detection kept' and r['batch'] == det0['batch'])
        r.update(identity=det0['identity'], cand_id=det0['cand_id'])
    mutated(resurrect, 'the record removes it')
    mutated(lambda rr: rr.remove(next(r for r in rr if r['kind'] == 'member row dropped')), 'member row dropped: 0 rows not in')
    mutated(lambda rr: rr.append(dict(next(r for r in rr if r['kind'] == 'panel dropped'))), 'panel dropped: 1 rows not in')

    def bad_best(rr):                                   # a re-pointed source pointing at a detection its identity does not keep
        r = next(r for r in rr if r['kind'] == 'source re-pointed')
        f = json.loads(r['fields'])
        f['best_cand_id'] = r['cand_id'] = r['cand_id'][:-1] + ('1' if r['cand_id'][-1] != '1' else '2')
        r['fields'] = json.dumps(f, sort_keys=True)
    mutated(bad_best, 'is no kept detection of its identity')
    mutated(lambda rr: rr.remove(next(r for r in rr if r['kind'] == 'detection kept')), 'K2 ')
    mutated(lambda rr: next(r for r in rr if r['kind'] == 'source dropped').update(catalog='source_catalogs_I_10s/x_source_members.csv'),
            'is not its tier')
    # Q fix verification N2: the three corruptions the test could not see (vrq_kept_gap.py) refuse now - a kept detection listed
    # twice in place of another (counts unchanged), one the served product never had, one moved to another kept identity
    kept_i = [i for i, r in enumerate(rows) if r['kind'] == 'detection kept']

    def swap_dup(rr):
        rr[kept_i[1]] = dict(rr[kept_i[0]])
    mutated(swap_dup, 'this detection key is kept twice')

    def swap_foreign(rr):
        r = rr[kept_i[0]]
        r['cand_id'] = r['cand_id'][:-2] + '99'
        r['ra_peak'] = '0.00001'
    mutated(swap_foreign, "is not the summary's kept digest")

    def swap_identity(rr):
        nid = collections.Counter((rr[i]['batch'], rr[i]['identity']) for i in kept_i)
        a = rr[next(i for i in kept_i if nid[(rr[i]['batch'], rr[i]['identity'])] >= 2)]
        a['identity'] = next(rr[i] for i in kept_i if rr[i]['batch'] == a['batch'] and rr[i]['identity'] != a['identity'])['identity']
    mutated(swap_identity, "is not the summary's kept digest")
    # the summary's digests: present, additive (kept + omitted = served), and required
    sj = json.load(open(os.path.join(out, 'deep_omission_summary.json')))
    dg = {k: DO.MultisetDigest(v) for k, v in sj['digests'].items()}
    assert dg['kept'] + dg['omitted'] + dg['card2'] + dg['elevation'] == dg['served'] and dg['kept'].n == summ['kept'] and \
        dg['omitted'].n == summ['omitted'] and dg['card2'].n == summ['card2'] and dg['elevation'].n == summ['elevation'] == 3, sj
    d = os.path.join(root, 'mut_kept_nodigest')
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(out, d)
    json.dump(dict(sj, digests={}), open(os.path.join(d, 'deep_omission_summary.json'), 'w'))
    ok_, _v, det_ = TD.check_kept(os.path.join(d, 'deep_omission_kept.csv'))
    assert not ok_ and 'has no served / kept / omitted / card2 / elevation digests' in det_, det_
    # the record's detection rows are the omitted detections of the digest: one removed refuses
    shutil.copy(os.path.join(out, 'deep_omission_summary.json'), os.path.join(d, 'deep_omission_summary.json'))
    rp_ = os.path.join(d, 'deep_omission_dropped.csv')
    rr_ = _rows(rp_)
    rr_.remove(next(r for r in rr_ if r['kind'] == 'detection'))
    _wcsv(rp_, DO.RECORD_COLS, rr_)
    ok_, _v, det_ = TD.check_kept(os.path.join(d, 'deep_omission_kept.csv'))
    assert not ok_ and "record's detection rows are not the omitted detections" in det_, det_
    # K5 / omission_served (V_combview review F5): the served counts the decisions were made with = the kept + omitted detections
    # of each key, summing to the summary's served; a count changed, a key lost, or the file missing refuses
    sv = os.path.join(out, 'deep_omission_served.csv')
    ok_, val_, det_ = TD.check_served(sv)
    assert ok_ and val_ == summ['served'] - summ['card2_served'] - summ['elevation_served'] and summ['elevation_served'] == 3 \
        and summ['card2_served'] == 2, det_    # dbc40a6 / 4dec088f: Card 2 and below-floor detections not counted (a row of both
                                               # is Card 2's)
    pend_ = DO.served_identities(runs, DO.Reader())
    assert DO.read_served(sv) == DO.served_counts(pend_, DO.Card2(runs), DO.ElevExact(runs))[0]   # less Card 2 and the floor
    srows = _rows(sv)
    for name, fix, want_k5, want_sv in (('count', lambda rr: rr[0].update(n=str(int(rr[0]['n']) + 1)), 'K5 1 served counts',
                                         'the summary\'s served'),
                                        ('lost', lambda rr: rr.pop(), 'K5 1 served counts', 'the summary\'s served'),
                                        ('missing', None, 'K5 no deep_omission_served.csv', None)):
        d = os.path.join(root, 'mut_served')
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(out, d)
        if fix is None:
            os.remove(os.path.join(d, 'deep_omission_served.csv'))
        else:
            rr = [dict(r) for r in srows]
            fix(rr)
            _wcsv(os.path.join(d, 'deep_omission_served.csv'), DO.SERVED_COLS, rr)
            ok_, _v, det_ = TD.check_served(os.path.join(d, 'deep_omission_served.csv'))
            assert not ok_ and want_sv in det_, (name, det_)
        ok_, _v, det_ = TD.check_kept(os.path.join(d, 'deep_omission_kept.csv'))
        assert not ok_ and want_k5 in det_, (name, det_)


def test_pending_values():
    """Q review F3 / F5 and the 2026-11-04 decision. The rate floor and the ABSENT propagation to band groups were production's
    values pending Gregg; on 2026-11-04 Gregg delegated and the refactor chat decided, values unchanged
    (R-GREGG-20261104-DEEP-OMISSION-SHORT-TIERS-ANSWERS): both RULED under that row, not PROTECTED - their alternatives still
    work through the config into a non-production --out (into a production root only with --ruling-for) and change the
    decisions as stated (floor 0 = the card's median + 5 x 1.4826 MAD; ('OMIT',) = no ABSENT member). G6's 'refuse' is RULED by its
    own row (R-REFACTOR-20261104-ABSENT-WITH-SERVED-REFUSE), not PROTECTED; production's 'production' in the parity file, the code
    sites marked WAVE2 G6."""
    from exopipe.phase3.config import CFG, ConfigRefusal
    DO = _DO()
    c = CFG.catalog_omission
    for k in ('RATE_FLOOR_PER_NIGHT', 'WIDEBAND_MEMBER_VERDICTS'):
        assert CFG.ruled(f'catalog_omission.{k}') and 'R-GREGG-20261104-DEEP-OMISSION-SHORT-TIERS-ANSWERS' in \
            ((CFG.ruled(f'catalog_omission.{k}'),) if isinstance(CFG.ruled(f'catalog_omission.{k}'), str)
             else tuple(CFG.ruled(f'catalog_omission.{k}'))) and not CFG.protected(f'catalog_omission.{k}'), k
    assert CFG.ruled('catalog_omission.ABSENT_WITH_SERVED') == ('R-REFACTOR-20261104-ABSENT-WITH-SERVED-REFUSE',) and \
        not CFG.protected('catalog_omission.ABSENT_WITH_SERVED')            # ruled 2026-11-04, overridable (parity file 'production')
    for k in ('PROPAGATE', 'SIGMA', 'WIDEBAND_EXCEPT'):
        assert CFG.ruled(f'catalog_omission.{k}') and CFG.protected(f'catalog_omission.{k}'), k
    assert (c.RATE_FLOOR_PER_NIGHT, tuple(c.WIDEBAND_MEMBER_VERDICTS), c.ABSENT_WITH_SERVED) == (1.0, ('OMIT', 'ABSENT'), 'refuse')
    src_s = _ops_src('snapshot_deep_omission.py')
    src_t = _ops_src('sublst_deep_omission.py')
    assert "r['verdict'] in ('OMIT', 'ABSENT')" in src_s and "x['verdict'] in ('OMIT', 'ABSENT')" in src_t   # production's values
    root, rdir, proto, runs = snapshot_world('pending', seed=7)
    DO.run_snapshot(runs, os.path.join(root, 'base'), rdir=rdir, proto=proto)
    try:
        CFG.authorize(out=DO.default_out(type('A', (), {'tier': 'sublst'})()))   # a production root: refused without a ruling
        try:
            CFG.set('catalog_omission.RATE_FLOOR_PER_NIGHT', '0')
            raise AssertionError('a RULED key overridden into a production root without --ruling-for')
        except ConfigRefusal as e:
            assert 'carries a ruling' in str(e), e
        CFG.authorize(out=os.path.join(root, 'alt'))                              # a scratch --out: allowed, recorded
        CFG.set('catalog_omission.RATE_FLOOR_PER_NIGHT', '0')
        CFG.set('catalog_omission.WIDEBAND_MEMBER_VERDICTS', "('OMIT',)")
        assert all(str(o[4]).startswith('non-production out:') for o in CFG.overrides) and len(CFG.ruled_overrides()) == 2, \
            CFG.overrides
        DO.run_snapshot(runs, os.path.join(root, 'alt'), rdir=rdir, proto=proto)
        from exopipe.phase3.core import validate
        for cls, f in (('omission_decisions', 'deep_omission.csv'), ('omission_record', 'deep_omission_dropped.csv'),
                       ('omission_kept', 'deep_omission_kept.csv')):
            for t in validate.run(cls, os.path.join(root, 'alt', f), tier='snapshot'):
                assert t['passed'], t
        for bad_k, bad_v in (('WIDEBAND_MEMBER_VERDICTS', "('ABSENT',)"), ('RATE_FLOOR_PER_NIGHT', '-1.0')):
            CFG.set(f'catalog_omission.{bad_k}', bad_v)
            try:
                DO.member_verdicts() if bad_k == 'WIDEBAND_MEMBER_VERDICTS' else DO.rate_floor()
                raise AssertionError(f'{bad_k}={bad_v} accepted')
            except ValueError as e:
                assert bad_k in str(e), e
            assert any(bad_k in p for p in DO.check_values()), DO.check_values()      # N3: named before any run
    finally:
        CFG.reset()
        CFG.authorize()
    assert DO.check_values() == [], DO.check_values()
    # Q fix verification N3: through the real CLI an invalid value REFUSES at --set (exit 2, 'invalid value', before the run) -
    # it no longer starts a run that stops late with an error; the floor is refused without any cell of 3 nights
    for bad_k, bad_v in (('WIDEBAND_MEMBER_VERDICTS', "('ABSENT',)"), ('RATE_FLOOR_PER_NIGHT', '-1.0'),
                         ('ABSENT_WITH_SERVED', 'keep')):
        r = _cli('catalog', '--tier', 'snapshot', '--stages', 'omit', '--omit-runs', ','.join(runs), '--omit-refusals', rdir,
                 '--set', f'catalog_omission.{bad_k}={bad_v}', '--out', os.path.join(root, 'n3_out'), '--cores', 'none')
        assert r.returncode == 2 and 'invalid value' in r.stderr and bad_k in r.stderr, (bad_k, r.returncode, r.stderr[-500:])
        assert not os.path.exists(os.path.join(root, 'n3_out', 'deep_omission.csv')), 'a run started'
    B, A = (_dec_by_key(_rows(os.path.join(root, x, 'deep_omission.csv'))) for x in ('base', 'alt'))
    member = lambda D, k: [r for r in D[k] if r['gates'].startswith('member ')]
    g8 = ('05h', 'Green', NIGHTS[7], 'I', '10s')
    assert member(B, g8) and '55MHz ABSENT' in member(B, g8)[0]['gates'] and not member(A, g8)    # ABSENT no longer propagates
    assert all('ABSENT' not in r['gates'] for k in A for r in member(A, k)) and any(member(A, k) for k in A)   # OMIT still does
    lower = strict = 0
    for k in B:
        for rb, ra in zip([r for r in B[k] if not r['gates'].startswith('member ')], [r for r in A[k] if not r['gates'].startswith('member ')]):
            fb, fa = DO_float(rb['rate_threshold']), DO_float(ra['rate_threshold'])
            if fb is not None and fa is not None:
                assert fa <= fb * (1 + 1e-3), (k, rb['rate_threshold'], ra['rate_threshold'])     # the floor only raises it
                lower += 1
                strict += fa < fb * (1 - 1e-3)
    assert lower and strict, (lower, strict)
    # F5: production's G6 value in the parity file, the code sites marked
    par = open(os.path.join(REPO, 'exopipe', 'phase3', 'parity', 'production_20261013.cfg')).read().splitlines()
    i = par.index("catalog_omission.ABSENT_WITH_SERVED = 'production'")
    assert any(ln.startswith('# WAVE2 G6') for ln in par[max(0, i - 3):i]), par[max(0, i - 3):i + 1]
    do_src = open(os.path.join(REPO, 'exopipe', 'phase3', 'lib', 'catalog', 'deep_omission.py')).read()
    sb_src = open(os.path.join(REPO, 'exopipe', 'phase3', 'lib', 'serve', 'sublst_build.py')).read()
    assert "if bad and mode == 'refuse':    # WAVE2 G6" in do_src and '# WAVE2 G6' in sb_src


def DO_float(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def _pin_world():
    """A fleet (fleet()), a refusal record with two-gate keys, and one served batch run whose fixed identities hold Green I
    10-s detections of 05h night 1 on two frames: frame A of 46 + 55 MHz, frame B of 55 MHz only (wideband_members_I.csv of
    the cell, by ts)."""
    root = _fresh('pins')
    rng = random.Random(23)
    proto = fleet(os.path.join(root, 'fleet'), rng)
    rdir = os.path.join(root, 'refusals')
    os.makedirs(rdir)
    files = {'05h_46MHz_searchtier': [['05h', '46MHz', NIGHTS[0], 'I', '9.1', '4.5', TAG]],      # 10-s: OMIT (the noisy night)
             '05h_27MHz_searchtier': [['05h', '27MHz', NIGHTS[1], 'I', '2895.8', '166.5', TAG]],  # F4: two gates of one key
             '05h_27MHz_beam': [['05h', '27MHz', NIGHTS[1], '3.96', '1.5', TAG]],
             '05h_23MHz_sanity': [['05h', '23MHz', NIGHTS[2], '40.1', '3.3', TAG]],               # F4: 'beam;sanity'
             '05h_23MHz_beam': [['05h', '23MHz', NIGHTS[2], '3.73', '1.5', TAG]],
             '06h_27MHz_searchtier': [['06h', '27MHz', NIGHTS[1], 'I', '5.5', '2.0', TAG]]}       # F10: two nights only
    for name, rows in files.items():
        with open(os.path.join(rdir, name + '_excluded.csv'), 'w', newline='') as f:
            csv.writer(f).writerows(rows)
    ts = lambda k: detection('05h', NIGHTS[0], 'Green', 'I', '10s', k, 9.0, random.Random(0))['ts']
    _wcsv(os.path.join(proto, f'05h_{NIGHTS[0]}', 'wideband_members_I.csv'), ['group', 'ts', 'subband'],
          [dict(group='Green', ts=ts(1), subband='46MHz'), dict(group='Green', ts=ts(1), subband='55MHz'),
           dict(group='Green', ts=ts(2), subband='55MHz')])
    fixed = [('J0000+0101', [('05h', NIGHTS[0], 'Green', 'I', '10s', 1, 11.0)]),          # frame A (46 + 55 MHz)
             ('J0000+0102', [('05h', NIGHTS[0], 'Green', 'I', '10s', 2, 12.0)]),          # frame B (55 MHz only)
             ('J0000+0103', [('06h', NIGHTS[0], '46MHz', 'I', '10s', 3, 8.0)])]           # 06h served: its LST is decided
    runs = [batch_run(os.path.join(root, 'review'), 'Run_SNAPP1A_20261101', [('05h', n) for n in NIGHTS[1:4]], rng, fixed)]
    return root, rdir, proto, runs, ts


def test_production_bugs_pinned():
    """Production's bugs the port carries or carried for parity (Q review F1, F4, F10), pinned AS THEY ARE TODAY - production's
    own code agrees on every pinned case. Production fixed F1 for the 10-s / 1-minute tiers (per image) and F4 (gate pairing,
    both tiers) in exopipe_ops dde1760, and the port followed (the V2 follow-up round): those asserts changed on purpose; the
    10-minute F1 and F10 stand (dde1760 left them; the review's T9: production first)."""
    DO = _DO()
    SDO, PDO, PDROP = _prod()
    root, rdir, proto, runs, ts = _pin_world()
    out = os.path.join(root, 'port')
    DO.run_snapshot(runs, out, rdir=rdir, proto=proto)
    DEC, REC, _n, _k = prod_snapshot(runs, rdir, proto, root)
    assert filecmp.cmp(os.path.join(out, 'deep_omission.csv'), os.path.join(root, 'prod_deep_omission.csv'), shallow=False)
    D = _dec_by_key(_rows(os.path.join(out, 'deep_omission.csv')))
    rec = _rows(os.path.join(out, 'deep_omission_dropped.csv'))
    # F1 FIXED (10-s / 1-minute, dde1760): 46 MHz night 1 is OMIT at 10 s; the Green row is per image - the detection of frame A
    # (46 + 55 MHz) is omitted, the one of frame B (55 MHz only) is KEPT, in production and in the port
    assert D[('05h', '46MHz', NIGHTS[0], 'I', '10s')][0]['verdict'] == 'OMIT'
    m = [r for r in D[('05h', 'Green', NIGHTS[0], 'I', '10s')] if r['gates'].startswith('member ')]
    assert m and m[0]['gates'] == 'member 46MHz OMIT' and m[0]['wb_omitted_members'] == '46MHz', m
    assert m[0]['reason'] == DO.snapshot_member_image_reason('46MHz OMIT', 'Green'), m
    om = {(r['identity'], r['cand_id']) for r in rec if r['kind'] == 'detection'}
    frame_a, frame_b = f'05h_{NIGHTS[0]}_Green_I_10s_{ts(1)}', f'05h_{NIGHTS[0]}_Green_I_10s_{ts(2)}'
    assert ('J0000+0101', frame_a) in om and ('J0000+0102', frame_b) not in om, sorted(om)[:4]
    prod_om = {(r['identity'], r['cand_id']) for r in REC if r['kind'] == 'detection'}
    assert ('J0000+0101', frame_a) in prod_om and ('J0000+0102', frame_b) not in prod_om       # production too
    # F4 FIXED (dde1760): names, values and thresholds in ONE order - the gates sorted by name, stably; whatever the listing
    r27 = [r for r in D[('05h', '27MHz', NIGHTS[1], 'I', '10s')] if not r['gates'].startswith('member ')][0]
    assert (r27['gates'], r27['deep_value'], r27['deep_threshold']) == ('beam;searchtier', '3.96;2895.8', '1.5;166.5'), r27
    for listing in (lambda d, l: sorted(glob_(d, l), reverse=True), lambda d, l: sorted(glob_(d, l))):
        with Patch((DO, 'refusal_files', listing)):
            g = DO.load_refusals(rdir, '05h')[('27MHz', NIGHTS[1], 'I')]
            b = DO._base('05h', '27MHz', NIGHTS[1], 'I', g)
        assert (b['gates'], b['deep_value'], b['deep_threshold']) == ('beam;searchtier', '3.96;2895.8', '1.5;166.5'), b
    r23 = [r for r in D[('05h', '23MHz', NIGHTS[2], 'I', '10s')] if not r['gates'].startswith('member ')][0]
    assert r23['gates'] == 'beam;sanity' and r23['deep_threshold_meaning'] == DO.GATE_MEANING, r23   # sanity's median, read
    # F10: fewer than 3 nights - no threshold, never passed, and the reason still 'tier rms above threshold'      # as a threshold
    r06 = [r for r in D[('06h', '27MHz', NIGHTS[1], 'I', '10s')] if not r['gates'].startswith('member ')][0]
    assert (r06['verdict'], r06['tier_rms_threshold'], r06['rms_pass'], r06['reason']) == ('OMIT', 'nan', '0', DO.RMS_ABOVE), r06
    # F1 (10-minute): ONE window of the night whose WBMEMB holds the omitted subband omits the group's whole night - the Green
    # detection of a window stacked without 46 MHz is dropped too (production's merge drop agrees)
    from astropy.io import fits
    import numpy as np
    root2, rdir2, sl, tr, frms = tenmin_world('pins_tenmin', seed=11)
    w1 = os.path.join(sl, 'tenmin_root_x2', '05h_Green', 'subtracted', f'{NIGHTS[0]}T01_I_sub_Green.fits')
    h = fits.Header()
    h['WBMEMB'] = '55MHz'
    fits.writeto(w1, np.zeros((2, 2), 'float32'), h, overwrite=True)
    st = os.stat(w1)
    fr = _rows(frms)
    for r in fr:
        if r['path'] == w1:
            r.update(size=st.st_size, mtime=int(st.st_mtime))
    _wcsv(frms, ['path', 'size', 'mtime', 'rms'], fr)
    R = os.path.join(tr, 'Run_SLST05B')
    cid = f'I1_05h_{NIGHTS[0]}T01_Green_9001'
    mc = _rows(os.path.join(R, 'master_catalog.csv'))
    _wcsv(os.path.join(R, 'master_catalog.csv'), ['cand_id', 'band', 'date', 'stokes'],
          mc + [dict(cand_id=cid, band='Green', date=f'{NIGHTS[0]}T01', stokes='I')])
    mp = os.path.join(R, 'source_catalogs_I_wb', 'Green_source_members.csv')
    _wcsv(mp, ['source_id', 'cand_id', 'band', 'det_snr'], _rows(mp) + [dict(source_id='J9001_Green', cand_id=cid, band='Green',
                                                                            det_snr='9')])
    C = _cfg()
    with Patch((C.paths, 'SUBLST_ROOT', sl), (C.paths, 'TRANSIENTS_ROOT', tr)):
        DO.run_tenmin(['05h'], os.path.join(root2, 'port'), rdir=rdir2, seed_dir='', frame_rms=frms)
    T = _dec_by_key([dict(r, tier='10min') for r in _rows(os.path.join(root2, 'port', 'deep_omission.csv'))])
    g = [r for r in T[('05h', 'Green', NIGHTS[0], 'I', '10min')] if r['gates'].startswith('member ')]
    assert g and '46MHz OMIT' in g[0]['gates'], g
    assert cid in {r['cand_id'] for r in _rows(os.path.join(root2, 'port', 'deep_omission_dropped.csv'))}
    # Q fix verification N5: PRODUCTION'S OWN decide on this pinned world (its roots patched, as test_tenmin) - its table equals
    # the port's byte for byte and holds the same Green member row, and production's merge drop on PRODUCTION's table omits the
    # window-without-46-MHz detection; a production fix of F1 inside sublst_deep_omission.decide fails here
    os.makedirs(os.path.join(root2, 'prodcache'))
    with Patch((PDO, 'SL', sl), (PDO, 'RUNS', tr), (PDO, 'FRAME_RMS', frms), (PDO, '_FR', None), (PDO, '_WBW', {}), (PDO, '_WBM', {})):
        prows = PDO.decide('05h', rdir2, os.path.join(root2, 'prodcache'))
    for r in prows:
        r['rate_definition'] = DO.TENMIN_RATE_DEF
    with open(os.path.join(root2, 'prod.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(prows[0]))
        w.writeheader()
        w.writerows(prows)
    assert filecmp.cmp(os.path.join(root2, 'prod.csv'), os.path.join(root2, 'port', 'deep_omission.csv'), shallow=False), \
        'the pinned 10-minute world: production\'s decide table differs from the port\'s'
    gp = [r for r in prows if (r['band'], r['night'], r['stokes']) == ('Green', NIGHTS[0], 'I') and r['gates'].startswith('member ')]
    assert gp and '46MHz OMIT' in gp[0]['gates'] and gp[0]['verdict'] == 'OMIT', gp
    PDROP.OM.clear()
    PDROP.WHY.clear()
    PDROP.load(os.path.join(root2, 'prod.csv'))
    assert PDROP.omitted(cid, 'I'), 'production\'s merge drop on production\'s own table keeps it'
    PDROP.OM.clear()
    PDROP.WHY.clear()
    PDROP.load(os.path.join(root2, 'port', 'deep_omission.csv'))
    assert PDROP.omitted(cid, 'I'), 'production\'s merge drop keeps it'


def glob_(rdir, lst):
    import glob as _g
    return _g.glob(os.path.join(rdir, '%s_*_excluded.csv' % lst))


def _cli(*args, timeout=900):
    """The real CLI (python -m exopipe.phase3) of this tree, an ordinary run (no inherited injected flag)."""
    import subprocess
    e = {k: v for k, v in os.environ.items() if k not in ('EXOPIPE3_INJECTED', 'P3_SNAP_INJECTED', 'EXOPIPE3_PARITY_ROOT')}
    e['PYTHONPATH'] = REPO + (os.pathsep + e['PYTHONPATH'] if e.get('PYTHONPATH') else '')
    return subprocess.run([sys.executable, '-m', 'exopipe.phase3'] + [str(a) for a in args], cwd=REPO, env=e,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=timeout)


def _inject_mark(root):
    """An injected run's start record under ``root`` (core/record.INJECTED_DIR, as cli writes it): the products under ``root``
    carry synthetic sources."""
    from exopipe.phase3.core import record
    p = os.path.join(root, '_records', record.INJECTED_DIR, 'search_20261103T000000Z_test_1.json')
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w') as f:
        json.dump({'run_id': 'search_20261103T000000Z_test_1', 'step': 'search', 'injected': 'test: an injected run'}, f)
    return p


def test_injected_record():
    """Q fix verification N1: an ordinary run never takes its decisions from an injected run's refusal record, however the record
    is named - run_snapshot and tenmin_table (every caller: the omit stage, the 10-minute cumulative build) refuse it, and the
    real CLI refuses `--set catalog_omission.REFUSALS=<it>` (the config route the flag check could not see) as it refuses
    `--omit-refusals <it>`, dry run included; an injected run may read it."""
    from exopipe.phase3.core import injected
    from exopipe.phase3.core.record import Refusal
    DO = _DO()
    root, rdir, proto, runs = snapshot_world('inj_record', seed=7)
    inj = os.path.join(root, 'injout')
    _inject_mark(inj)
    irdir = os.path.join(inj, 'refusals')
    shutil.copytree(rdir, irdir)
    for what, fn in (('run_snapshot', lambda: DO.run_snapshot(runs, os.path.join(root, 'o1'), rdir=irdir, proto=proto)),
                     ('tenmin_table', lambda: DO.tenmin_table(['05h'], os.path.join(root, 'o2.csv'), rdir=irdir))):
        try:
            fn()
            raise AssertionError(f'{what}: an injected run\'s refusal record was read')
        except Refusal as e:
            assert 'G1 INJECTED-RUN GUARD' in str(e) and irdir in str(e), (what, str(e))
    assert not os.path.exists(os.path.join(root, 'o1')) and not os.path.exists(os.path.join(root, 'o2.csv'))
    saved = os.environ.get(injected.ENV)
    os.environ[injected.ENV] = 'test: an injected consumer'
    try:
        DO.injected_record_gate(irdir)            # an injected run may read an injected run's record
    finally:
        if saved is None:
            os.environ.pop(injected.ENV, None)
        else:
            os.environ[injected.ENV] = saved
    DO.injected_record_gate(rdir)                 # an ordinary record, an ordinary run
    for extra in (['--set', f'catalog_omission.REFUSALS={irdir}'], ['--omit-refusals', irdir]):
        for dry in (['--dry-run'], []):
            r = _cli('catalog', '--tier', 'snapshot', '--stages', 'omit', '--omit-runs', ','.join(runs), *extra,
                     '--out', os.path.join(root, 'cli_out'), '--cores', 'none', *dry)
            assert r.returncode == 2 and 'INJECTED-RUN GUARD' in r.stderr, (extra, dry, r.returncode, r.stderr[-500:])
    assert not os.path.exists(os.path.join(root, 'cli_out', 'deep_omission.csv'))


def test_record_one_version():
    """G1b: the refusal record read through the deep run's pointer is read from ONE version - run_snapshot
    (decide_snapshot, which the snapshot view's G-V8 re-decision calls too) and tenmin_table (run_tenmin, the 10-minute
    cumulative build) refuse when the run directory holding the record was switched while they read it (a publish or the
    conversion of the deep run: a new link, lib/serve/versions.switch), and decide as before when it was not; the
    configured record names the run's pointer (paths.TRANSIENTS_ROOT/Run_P3S5/refusals), never the real directory
    /fast/gh/main/phase3/Run_P3S5 that serve --tier deep --stages convert moves."""
    from exopipe.phase3.core.record import Refusal
    DO, C = _DO(), _cfg()
    assert C.catalog_omission.REFUSALS == os.path.join(C.paths.TRANSIENTS_ROOT, 'Run_P3S5', 'refusals'), \
        C.catalog_omission.REFUSALS
    sroot, srdir, proto, runs = snapshot_world('one_version', seed=5)
    root, rdir, sl, tr, frms = tenmin_world('one_version_tenmin')
    vids = ('20261217T000000Z', '20261217T010000Z')
    U = os.path.join(root, 'pointer', 'Run_V')
    os.makedirs(os.path.dirname(U))

    def place(src):
        vs = [os.path.join(root, 'Run_V.versions', v, 'Run_V') for v in vids]
        for v in vs:
            shutil.rmtree(v, ignore_errors=True)
            shutil.copytree(src, os.path.join(v, 'refusals'))
        if os.path.lexists(U):
            os.unlink(U)
        os.symlink(vs[0], U)
        return vs
    real = DO.load_refusals

    def switching(vs):
        def f(*a, **k):
            os.symlink(vs[1], U + '.new')
            os.replace(U + '.new', U)                  # the switch: a new link in one rename
            DO.load_refusals = real
            return real(*a, **k)
        return f
    ur = os.path.join(U, 'refusals')
    cases = (('run_snapshot', srdir, lambda o: DO.run_snapshot(runs, os.path.join(sroot, o), rdir=ur, proto=proto)),
             ('tenmin_table', rdir, lambda o: DO.tenmin_table(['05h', '06h'], os.path.join(root, o + '.csv'), rdir=ur,
                                                              frame_rms=frms)))
    with Patch((C.paths, 'SUBLST_ROOT', sl), (C.paths, 'TRANSIENTS_ROOT', tr)):
        for what, src, fn in cases:
            vs = place(src)
            fn(what + '_ok')                           # not switched: decided
            vs = place(src)
            DO.load_refusals = switching(vs)
            try:
                fn(what + '_switched')
                raise AssertionError(f'{what}: a record switched while it was read was used')
            except Refusal as e:
                assert 'G1b' in str(e) and U in str(e) and vs[1] in str(e), (what, str(e))
            finally:
                DO.load_refusals = real
    assert os.path.exists(os.path.join(sroot, 'run_snapshot_ok', 'deep_omission.csv'))
    assert os.path.exists(os.path.join(root, 'tenmin_table_ok.csv'))
    assert not os.path.exists(os.path.join(sroot, 'run_snapshot_switched'))
    assert not os.path.exists(os.path.join(root, 'tenmin_table_switched.csv'))
    st = DO.record_stamp(srdir)                        # a plain directory: its stamp never changes
    DO.record_unmoved(st, 'a plain record')


def test_stage():
    """`exopipe3 catalog --tier snapshot|sublst --stages omit` through the step: records, classes, refusal on a missing record."""
    import argparse
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import record
    from exopipe.phase3.steps import catalog as step
    DO = _DO()
    root, rdir, proto, runs = snapshot_world('stage', seed=9)
    p = argparse.ArgumentParser()
    step.add_arguments(p)
    p.add_argument('--tier')
    p.add_argument('--run', dest='run_label')
    p.add_argument('--lsts')
    p.add_argument('--epochs')
    for argv, want in ((['--tier', 'snapshot', '--stages', 'omit', '--omit-runs', ','.join(runs), '--omit-refusals', rdir], 'done'),
                       (['--tier', 'snapshot', '--stages', 'omit', '--omit-runs', ','.join(runs), '--omit-refusals',
                         os.path.join(root, 'none')], 'refused')):
        a = p.parse_args(argv)
        assert DO.wants(a)
        out = _fresh('stage_out')
        CFG.authorize(out=out)                  # as the CLI: --omit-refusals overrides a RULED key into a non-production --out
        run = record.Run('catalog', argv, out, CFG)
        try:
            with Patch((CFG.paths, 'SNAPSHOT_FLEET_OUT', proto)):
                step.run(a, run)
            hdr = run.header()
        finally:
            CFG.reset()
            CFG.authorize()
        st = [u.status for u in run.units]
        assert st == [want], (st, [u.reason for u in run.units])
        recp = os.path.join(out, '_records', 'catalog', 'Run_SNAPOMIT_T1A_T1B.omit.json')
        r = json.load(open(recp))
        assert r['status'] == want
        ro = [o for o in hdr['ruled_overrides'] if o['key'] == 'catalog_omission.REFUSALS']
        assert ro and ro[0]['authority'].startswith('non-production out:'), hdr['ruled_overrides']   # Q review F8: recorded
        if want == 'done':
            assert {o['class'] for o in r['outputs']} == {'omission_decisions', 'omission_record', 'omission_served',
                                                           'omission_rejudged', 'omission_kept'}
            assert any(t['name'] == 'omission_served.served_counts_add_up' and t['passed'] for t in r['tests'])
            assert all(t['passed'] for t in r['tests']) and any(t['name'] == 'omission_record.per_instant' for t in r['tests'])
            assert any(t['name'].startswith('omission_kept.') for t in r['tests'])
            assert any(p_.startswith(rdir) for p_ in r['inputs']), 'the refusal files are inputs'
    assert DO.wants(p.parse_args(['--tier', 'sublst', '--stages', 'omit'])) and not DO.wants(p.parse_args(['--tier', 'sublst']))
    assert CFG.catalog_omission.REFUSALS == DO._cfg().catalog_omission.REFUSALS and not CFG.overrides


def test_refusals_override():
    """Q review F8: --omit-refusals is an override of the RULED catalog_omission.REFUSALS through the config - refused into a
    production root without --ruling-for (a run-level refusal, the config unchanged), allowed with --ruling-for (authority
    'ruling:<ID>') or into a non-production --out (authority 'non-production out:'), recorded as an override of a ruled key."""
    import argparse
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core.record import Refusal
    DO = _DO()
    assert CFG.ruled('catalog_omission.REFUSALS') and not CFG.protected('catalog_omission.REFUSALS')
    default = CFG.catalog_omission.REFUSALS
    other = _fresh('override_refusals')
    a = argparse.Namespace(omit_refusals=other)
    prod_out = DO.default_out(argparse.Namespace(tier='sublst'))         # <TRANSIENTS_ROOT>/deep_omission: never written here
    assert CFG.production_root_of(prod_out), prod_out
    lid = 'R-GREGG-20261031-SNAPSHOT-RESEARCH-LC-DEEPOMIT-GPU-RELEASE'
    try:
        CFG.authorize(out=prod_out)
        try:
            DO.refusals_arg(a)
            raise AssertionError('--omit-refusals into a production root without --ruling-for was not refused')
        except Refusal as e:
            assert '--omit-refusals' in str(e) and 'carries a ruling' in str(e), str(e)
        assert CFG.catalog_omission.REFUSALS == default and not CFG.overrides
        assert DO.refusals_arg(argparse.Namespace(omit_refusals=None)) == default      # no flag: the ruled record
        CFG.authorize(rulings=[f'catalog_omission.REFUSALS={lid}'], out=prod_out)
        assert DO.refusals_arg(a) == os.path.abspath(other) == CFG.catalog_omission.REFUSALS
        assert CFG.ruled_overrides() == [{'key': 'catalog_omission.REFUSALS', 'ruled_by': list(CFG.ruled('catalog_omission.REFUSALS')),
                                          'authority': f'ruling:{lid}'}], CFG.ruled_overrides()
        CFG.reset()
        CFG.authorize(out=os.path.join(other, 'out'))
        assert DO.refusals_arg(a) == os.path.abspath(other)
        assert CFG.ruled_overrides()[0]['authority'].startswith('non-production out:'), CFG.ruled_overrides()
    finally:
        CFG.reset()
        CFG.authorize()
    assert CFG.catalog_omission.REFUSALS == default


class Skip(Exception):
    """A test that cannot run on this host (its read-only production inputs are absent): reported as SKIP, never PASS."""


def test_real_one_lst():
    """READ ONLY: the port's decisions = production's snapshot_deep_omission.decide for 07h on the served counts of B6H."""
    DO = _DO()
    SDO, PDO, _d = _prod()
    run = '/data07/gh/phase3/snapshot_search/review/Run_SNAPB6H_20261023'
    if not (os.path.isdir(run) and os.path.isdir(PDO.REFUSALS)):
        raise Skip('no served B6H or no refusal record on this host (lwacalim07 only)')
    reader = DO.Reader()
    pending = DO.served_identities([run], reader)
    served, n = DO.served_counts(pending)
    t0 = time.time()
    SDO._NS.clear()
    SDO._WM.clear()
    prod = SDO.decide(['07h'], served)
    port = DO.decide_snapshot(['07h'], served, reader=DO.Reader())
    assert prod == port and prod, (len(prod), len(port))
    print(f'    07h on B6H ({n} served detections): {len(port)} decisions identical to production ({time.time() - t0:.0f} s)')


def test_elev_exact_removed():
    """The snapshot floor's exact elevation (deep_omission.elev_exact_removed, the port of production's
    snapshot_rejudge.elev_exact_removed at e282055e; R-GREGG-20261219-ELEVATION-EXACT-ON-SERVED-AND-DOC-UPDATE-APPROVED) on a
    synthetic detection record, against production's function on the same record under one IERS table: equal removals, row
    information, counts and re-admission list. The rows pin the times and the position: a 10-s row judged at its
    instant_mid_unix 900 s after its file-name ts (below 30 deg there, above at ts) is removed and its twin (above there,
    below at ts) kept; a 1-min row judged at ts + 30 s (below there, above at its first member's instant 31 s before ts) is
    removed and its twin kept; a row whose peak position is below 30 deg and whose ra/dec is high is removed (the load
    position); a row the chain removed ('remove') that the exact elevation passes is listed for re-admission, one it does
    not pass is not. Refusals, in both: a verdict outside pass/remove, a 10-s instant 1,201 s from ts, a 1-min ts that is
    not a minute start, a 1-min instant at ts + 120 s, a missing column."""
    import gzip as _gz
    import numpy as np
    from astropy.utils import iers
    DO = _DO()
    _prod()
    if snapshot_chain_fixture.CLV15 not in sys.path:
        sys.path.append(snapshot_chain_fixture.CLV15)
    import snapshot_rejudge as SRJ
    A = DO.astrometry()
    T0 = 1735880400.0                                   # 2025-01-03T05:00:00Z, a minute start
    ra, dec = np.meshgrid(np.arange(0.0, 360.0, 0.05), np.arange(-30.0, 80.0, 1.0))
    ra, dec = ra.ravel(), dec.ravel()
    e = {k: A.elevation_exact_deg(ra, dec, T0 + k) for k in (-31.0, 0.0, 30.0, 900.0)}

    def pick(m, what):
        i = np.flatnonzero(m)
        assert len(i), 'no grid position: ' + what
        return '%.4f' % ra[i[0]], '%.1f' % dec[i[0]]
    lo, hi = (lambda x: (x >= 26.0) & (x < 29.98)), (lambda x: (x >= 30.02) & (x < 34.0))
    P = dict(s10=pick(lo(e[900.0]) & hi(e[0.0]), '10-s below at the instant, above at ts'),
             s10k=pick(hi(e[900.0]) & lo(e[0.0]), '10-s above at the instant, below at ts'),
             m1=pick(lo(e[30.0]) & hi(e[-31.0]), '1-min below at ts + 30 s, above at its first member'),
             m1k=pick(hi(e[30.0]) & lo(e[-31.0]), '1-min above at ts + 30 s, below at its first member'),
             hi=pick(e[0.0] > 60.0, 'high'), rd=pick((e[0.0] >= 30.05) & (e[0.0] < 33.0), 'above'),
             low=pick((e[0.0] > 25.0) & (e[0.0] < 29.5) & (e[30.0] < 29.5), 'below at ts and at ts + 30 s'))
    ts0, ts1 = '20250103_050000', '20250103_050000'
    hdr = ['det_uid', 'cand_id', 'tier', 'stokes', 'ts', 'ra', 'dec', 'ra_peak', 'dec_peak', 'served', 'instant_mid_unix',
           'elevation_deg', 'elev_bin', 'gate_elevation']

    def row(uid, tier, st, pos, served, imid, gate, peak=None, ts=ts0):
        rd_ = peak or pos
        return [uid, 'C_' + uid, tier, st, ts, *pos, *(rd_ if peak else ('', '')), served, repr(imid), '31.0',
                '-1' if tier == '1min' else '2', gate]
    good = [row('u10', '10s', 'I', P['s10'], '1', T0 + 900.0, 'pass'),
            row('u10k', '10s', 'V', P['s10k'], '1', T0 + 900.0, 'pass'),
            row('u1m', '1min', 'I', P['m1'], '1', T0 - 31.0, 'pass', ts=ts1),
            row('u1mk', '1min', 'V', P['m1k'], '0', T0 - 31.0, 'pass', ts=ts1),
            row('upk', '10s', 'I', P['hi'], '1', T0, 'pass', peak=P['low']),        # the load position is the peak
            row('uhi', '10s', 'I', P['hi'], '0', T0, 'pass'),
            row('urd', '10s', 'I', P['rd'], '0', T0, 'remove'),
            row('urk', '1min', 'I', P['low'], '0', T0 + 5.0, 'remove', ts=ts1)]

    def run_dir(name, rows, cols=hdr):
        d = os.path.join(SCRATCH, 'elev_exact', name)
        os.makedirs(d, exist_ok=True)
        with _gz.open(os.path.join(d, 'detection_record.csv.gz'), 'wt', newline='') as f:
            w = csv.writer(f)
            w.writerow(cols)
            w.writerows([[x for c, x in zip(hdr, r) if c in cols] for r in rows])
        return d

    def both(d):
        out = []
        for fn in (DO.elev_exact_removed, SRJ.elev_exact_removed):
            with iers.earth_orientation_table.set(iers.IERS_B.open()):
                try:
                    out.append(fn(d))
                except Exception as x:          # noqa: BLE001 (a refusal of either is compared below)
                    out.append(x)
        return out
    port, prod = both(run_dir('good', good))
    assert not isinstance(port, Exception) and not isinstance(prod, Exception), (port, prod)
    rem, info, n, readmit = port
    assert rem == prod[0] and info == prod[1] and readmit == prod[3] and n.get('floor_deg') == 30.0 \
        and {k: v for k, v in n.items() if k != 'floor_deg'} == dict(prod[2]), (port, prod)     # the port records its floor
    assert rem == {'u10', 'u1m', 'upk'}, (rem, P)
    assert set(readmit) == {'urd'} and readmit['urd'][:3] == ('10s', 'I', '0'), readmit
    assert (n['removed'], n['removed_served'], n['removed_served_10s_I'], n['removed_served_1min_I'], n['chain_floor_removed'],
            n['readmit_candidates'], n['rows_10s_instant_more_than_40s_from_ts'], n['rows_1min_instant_before_ts']) == \
        (3, 3, 2, 1, 2, 1, 2, 2), dict(n)
    assert info['upk'][1:3] == P['low'], info['upk']
    bad = [('vocabulary', [r[:-1] + ['fail'] if r[0] == 'urd' else r for r in good], hdr),
           ('10-s bound', good + [row('ub', '10s', 'I', P['hi'], '0', T0 + 1201.0, 'pass')], hdr),
           ('1-min ts', good + [row('ub', '1min', 'I', P['hi'], '0', T0 + 10.0, 'pass', ts='20250103_050010')], hdr),
           ('1-min bound', good + [row('ub', '1min', 'I', P['hi'], '0', T0 + 120.0, 'pass', ts=ts1)], hdr),
           ('column', good, [c for c in hdr if c != 'instant_mid_unix'])]
    for what, rows_, cols in bad:
        port, prod = both(run_dir(what.replace(' ', '_'), rows_, cols))
        assert isinstance(port, Exception) and 'G8 elevation floor' in str(port) and isinstance(prod, RuntimeError) \
            and 'REFUSED' in str(prod), (what, port, prod)


TESTS = [test_production_pin, test_drift, test_elev_exact_removed, test_snapshot, test_tenmin, test_tenmin_append_night, test_tenmin_append_admission_refusal,
         test_admission_alignment_refusal,
         test_tenmin_floor, test_tenmin_splice, test_tenmin_window_status, test_tenmin_rejudge, test_serve_build, test_serve_build_merge, test_serve_merge_floor,
         test_gates, test_content,
         test_kept_product, test_stage, test_refusals_override, test_pending_values, test_production_bugs_pinned,
         test_injected_record, test_record_one_version, test_real_one_lst]


def main(argv):
    want = set(argv[1:])
    unknown = sorted(set(want) - {t.__name__ for t in TESTS})
    if unknown:                     # never '0 of 0 passed' for a renamed test
        print(f'FAIL no such test: {unknown}')
        return 1
    t0 = time.time()
    failed, skipped = [], []
    os.makedirs(SCRATCH, exist_ok=True)
    try:
        for t in TESTS:
            if want and t.__name__ not in want:
                continue
            t1 = time.time()
            try:
                t()
                print(f'PASS {t.__name__} ({time.time() - t1:.1f} s)')
            except Skip as e:
                skipped.append(t.__name__)
                print(f'SKIP {t.__name__}: {e}')
            except Exception:
                import traceback
                failed.append(t.__name__)
                print(f'FAIL {t.__name__}\n{traceback.format_exc()}')
    finally:
        shutil.rmtree(SCRATCH, ignore_errors=True)
    n = len([t for t in TESTS if not want or t.__name__ in want])
    passed = n - len(failed) - len(skipped)
    print((f'{len(failed)} failed: {failed}; ' if failed else '') + f'{passed} of {n} passed'
          + (f', {len(skipped)} skipped: {skipped}' if skipped else '') + f' ({time.time() - t0:.1f} s)')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
