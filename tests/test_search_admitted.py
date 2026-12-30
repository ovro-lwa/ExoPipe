"""D-ADMIT (a) slice 6: the deep search with a cell's admitted nights (lib/search/admitted.py and the WAVE2 D-ADMIT lines of
lib/search/deep_search.run_deep_cell; plan/wave2/DADMIT_DESIGN.md "Slices 5 and 6 as they will be written").

Part 1, the helpers on synthetic inputs: the reading passed to the engine (EXOPIPE3_ADMITTED_NIGHTS or config; an unknown
value refuses); which nights the search accepts (admitted into this master, every product carrying the admission's cards;
none at 10 minutes or under production's reading); E10 / E11 from admissions.csv (a FAIL refuses, as for the build's
records); the admitted nights' own gate values; residual dates and populations (the same objects when no night is
admitted - production's calls unchanged); each admitted night's sigma stack over the cell's searched nights plus itself,
never another admitted night.
Part 2, the engine source: every population the engine computes leaves the admitted nights out, and every insertion is
marked WAVE2 D-ADMIT.
Part 3 (end to end, about 15 minutes, no GPU): a copy of 05h_78MHz with two member nights taken out of its records and its
master's constituent list and admitted again (tests/test_masters_admit6.py's copy), searched by run_deep_cell in a child in
incremental mode for one admitted night (x2 flow refinement off, v110 off): under production's reading the membership gate
refuses the cell; under the ruled reading the night is accepted, passes the gates against the cell's own nights, is
searched with its own sigma stack over the cell's 20 searched nights plus itself (not the other admitted night), written
beside the cell's map.
Run: python tests/test_search_admitted.py [--quick]   (--quick: parts 1 and 2 only)
"""
import ast
import collections
import csv
import glob
import inspect
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
os.environ.setdefault('EXOPIPE3_SITE', '/lustre/gh/main/exopipe_ops/exopipe3_site.py')

from exopipe.phase3.core import env as ENV                          # noqa: E402
ENV.legacy()
from exopipe.phase3.config import CFG                               # noqa: E402
from exopipe.phase3.core.record import Refusal                      # noqa: E402
from exopipe.phase3.lib.masters import admit as A                   # noqa: E402
from exopipe.phase3.lib.search import admitted as ADS               # noqa: E402

T = '/tmp/exopipe3_tests_search_admitted'
FAILS, N = [], [0]
CELL, LST, SC = '05h_78MHz', '05h', '78MHz'


def check(name, ok, detail=''):
    N[0] += 1
    print(('PASS  ' if ok else 'FAIL  ') + name + ('' if ok else f'  ({detail})'), flush=True)
    if not ok:
        FAILS.append(name)


# ---------------------------------------------------------------------------------------------------------------------
# part 1: the helpers
# ---------------------------------------------------------------------------------------------------------------------

def _cell(root):
    """root/<CELL>: the installed I master linked, two admitted nights' I and V sub products (small FITS with the cards) and
    their admissions.csv rows."""
    from astropy.io import fits
    from exopipe.phase3.lib.masters import admit_stages as AS
    src, cd = os.path.join(CFG.paths.COADD_SB_ROOT, CELL), os.path.join(root, CELL)
    os.makedirs(os.path.join(cd, 'coadd_final'))
    os.makedirs(os.path.join(cd, 'subtracted'))
    os.symlink(os.path.join(src, 'coadd_final', f'I_deep_Taper_R075_{SC}.fits'),
               os.path.join(cd, 'coadd_final', f'I_deep_Taper_R075_{SC}.fits'))
    cdg, md5 = A.master_identity(cd)
    rows = []
    for d, ng, eg in (('2026-10-20', 'pass', 'pass'), ('2026-10-21', 'pass', 'pass')):
        for st in ('I', 'V'):
            h = fits.Header()
            h['ADMITTED'] = True
            h['ADMITREF'] = cdg[:32]
            fits.writeto(os.path.join(cd, 'subtracted', f'{d}_{st}_sub_{SC}.fits'), np.zeros((4, 4), np.float32), h)
        r = dict.fromkeys(AS.ADMISSION_COLS, '')
        r.update(date=d, verdict='admitted', reference_constdig=cdg, reference_md5=md5, night_image=ng, epoch_gate=eg,
                 qa3_rms_mjy='12.50', stage2_i_rms_mjy='3.2500', stage2_v_rms_mjy='', utc='2026-10-22T00:00:00Z')
        rows.append(r)
    AS.write_admissions(cd, rows)
    return cd


def test_policy():
    old = os.environ.pop(ADS.POLICY_ENV, None)
    try:
        a = ADS.policy()
        os.environ[ADS.POLICY_ENV] = 'absent'
        b = ADS.policy()
        os.environ[ADS.POLICY_ENV] = 'admited'
        try:
            ADS.policy()
            c = 'no refusal'
        except Refusal as e:
            c = str(e)
    finally:
        os.environ.pop(ADS.POLICY_ENV, None)
        if old is not None:
            os.environ[ADS.POLICY_ENV] = old
    check('the engine\'s reading: config without the variable (ruled \'admitted\'), the variable when the step passes it, an '
          'unknown value refuses', a == 'admitted' and b == 'absent' and 'ADMITTED_NIGHTS' in c, (a, b, c))
    from exopipe.phase3.lib.search import deep_step as DS
    from exopipe.phase3.lib.frames import deep_engine as FE
    src = inspect.getsource(DS.engine_env) + inspect.getsource(FE.child_env)
    check('the search step and the frames step pass masters_admit.ADMITTED_NIGHTS to the engine child',
          src.count('_ADS.POLICY_ENV') == 2 and src.count('masters_admit.ADMITTED_NIGHTS') == 2)
    from exopipe.phase3.steps import archive, frames, install, masters, search
    miss = [m.__name__ for m in (archive, frames, install, masters, search) if 'masters_admit' not in m.CONFIG]
    check('every step that reads the switch declares masters_admit (its config hash moves with the value)', not miss, miss)


def test_nights(cd):
    from astropy.io import fits
    os.environ[ADS.POLICY_ENV] = 'admitted'
    try:
        ok, bad = ADS.nights(cd, SC, 'deep')
        check('two admitted nights with their cards are accepted', sorted(ok) == ['2026-10-20', '2026-10-21'] and not bad,
              (sorted(ok), bad))
        ok10, bad10 = ADS.nights(cd, SC, '10min')
        check('the 10-minute cadence accepts none (the snapshot chat\'s tier: through the deep record once agreed)',
              ok10 == {} and bad10 == {})
        p = os.path.join(cd, 'subtracted', f'2026-10-21_V_sub_{SC}.fits')
        with fits.open(p, mode='update') as h:
            h[0].header['ADMITREF'] = 'another'
        ok, bad = ADS.nights(cd, SC, 'deep')
        check('a product whose ADMITREF is not the master\'s CONSTDIG: the night is refused, named', sorted(ok) == ['2026-10-20']
              and 'ADMITREF' in bad.get('2026-10-21', ''), (sorted(ok), bad))
        os.environ[ADS.POLICY_ENV] = 'absent'
        check('production\'s reading: no night accepted', ADS.nights(cd, SC, 'deep') == ({}, {}))
    finally:
        os.environ.pop(ADS.POLICY_ENV, None)


def test_unreadable_and_same_state(cd):
    """MINOR 10 (eighth review): an unreadable admitted product refuses its night by name, not the engine; same_state_v."""
    p = os.path.join(cd, 'subtracted', f'2026-10-20_I_sub_{SC}.fits')
    keep = open(p, 'rb').read()
    open(p, 'wb').write(b'not a FITS file')
    os.environ[ADS.POLICY_ENV] = 'admitted'
    try:
        try:
            ok, bad = ADS.nights(cd, SC, 'deep')
            r = None
        except Exception as e:                       # noqa: BLE001 - the failure this test guards against
            ok, bad, r = {}, {}, f'{type(e).__name__}: {e}'
    finally:
        os.environ.pop(ADS.POLICY_ENV, None)
        open(p, 'wb').write(keep)
    check('an unreadable admitted product refuses its night by name (E15), the engine goes on', r is None
          and '2026-10-20' not in ok and 'unreadable' in bad.get('2026-10-20', ''), (r, sorted(ok), bad))
    adm = {'a': dict(v_products='refused (B-03 same-state): x'), 'b': dict(v_products='admitted'),
           'c': dict(v_products='no V image'), 'd': dict(v_products='refused (alignment: the V image ...)')}
    check('same_state_v: only an admitted night whose V the same-state rule refused (a member\'s refusals_input.csv rule)',
          ADS.same_state_v(adm) == {'a'}, ADS.same_state_v(adm))


def test_unit_outputs():
    """MINOR 7 (eighth review): an admitted night's own sigma stacks are outputs of the search unit (class noise_map)."""
    from exopipe.phase3.lib.search import deep_step as DS
    att = os.path.join(T, 'outputs_att')
    sd = os.path.join(att, 'transients', 'Run_X', 'sigstack')
    os.makedirs(sd)
    for name in (f'{CELL}_I_sigstack.fits', f'{CELL}_I_sigstack_2026-10-20.fits', f'{CELL}_V_sigstack_2026-10-20.fits'):
        open(os.path.join(sd, name), 'w').close()
    outs = DS.outputs_of(DS.Item(CELL, 'I', 'bulk'), {}, dict(attempt=att, label='X'))
    got = sorted(os.path.basename(p) for p, cls, _c in outs if cls == 'noise_map')
    check('the search unit\'s outputs: the cell\'s map and each admitted night\'s own stack of its Stokes',
          got == [f'{CELL}_I_sigstack.fits', f'{CELL}_I_sigstack_2026-10-20.fits'], got)


def test_b02_units():
    """B-02 step 3a: removal_rules' search helpers - the switch, a product's time block, the daytime gate on frames whose times
    put the Sun up or down or cannot be read, the track hit; every engine line of them marked WAVE2 B-02."""
    from astropy.io import fits
    from exopipe.phase3.lib.search import removal_rules as RR
    old = os.environ.pop(RR.RULES_ENV, None)
    try:
        ok_cfg = RR.search_rules() == CFG.search_detect.REMOVAL_RULES == 'once-in-search'
        os.environ[RR.RULES_ENV] = 'production'
        ok_env = RR.search_rules() == 'production'
        bad = []
        for v_ in ('Production', ''):                # a typo, an empty value: refused (RuntimeError - a refusal in the child)
            os.environ[RR.RULES_ENV] = v_
            try:
                RR.search_rules()
            except RuntimeError as e_:
                bad.append('REFUSING' in str(e_))
        ok_bad = bad == [True, True]
    finally:
        os.environ.pop(RR.RULES_ENV, None)
        if old is not None:
            os.environ[RR.RULES_ENV] = old
    check("search_detect.REMOVAL_RULES: the ruled 'once-in-search' by default, the step's value through the engine env, an "
          "unknown or empty value refused", ok_cfg and ok_env and ok_bad, (ok_cfg, ok_env, bad))
    d = os.path.join(T, 'b02_units')
    os.makedirs(d, exist_ok=True)

    def prod(name, **cards):
        h = fits.Header()
        for k_, v_ in cards.items():
            h[k_.replace('_', '-')] = v_
        p_ = os.path.join(d, name)
        fits.writeto(p_, np.zeros((4, 4), np.float32), h, overwrite=True)
        return p_
    night = prod('night.fits', DATE_OBS='2025-01-11T08:00:00.000', DATE_END='2025-01-11T09:00:00.000')   # local midnight (PST)
    day = prod('day.fits', DATE_OBS='2025-06-21T20:00:00.000', DURATION=3600.0)                          # local 13:00 (PDT)
    none_ = prod('none.fits')
    check('product_times: DATE-END, else DATE-OBS + DURATION, else None', RR.product_times(night)[1].startswith('2025-01-11T09')
          and RR.product_times(day)[1].startswith('2025-06-21T21:00') and RR.product_times(none_) is None,
          (RR.product_times(night), RR.product_times(day), RR.product_times(none_)))
    got = RR.daytime_frames({('I', '05h', '78MHz', '2025-01-11'): night, ('V', '05h', '78MHz', '2025-06-21'): day,
                             ('I', '05h', '78MHz', '2025-02-02'): none_}, quar={})
    check('daytime_frames: the night frame passes, the Sun-up frame is refused in its Stokes with the conformance\'s words, '
          'a frame without times is refused', set(got) == {('V', '2025-06-21'), ('I', '2025-02-02')}
          and got[('V', '2025-06-21')].startswith('daytime: Sun') and got[('I', '2025-02-02')] == RR.DAYTIME_UNREADABLE, got)
    dusk = prod('dusk.fits', DATE_OBS='2025-06-22T03:40:00.000', DATE_END='2025-06-22T04:40:00.000')   # the Sun to -4.7 deg
    kd = ('I', '05h', '78MHz', '2025-06-22')
    tw_q = RR.daytime_frames({kd: dusk}, quar={('05h', '2025-06-22'): {'78'}})
    tw_n = RR.daytime_frames({kd: dusk}, quar={})
    check('daytime_frames: twilight refused in every band, with its own words in one the solar audit quarantines that night',
          list(tw_q) == [('I', '2025-06-22')] == list(tw_n) and tw_q[('I', '2025-06-22')].startswith('twilight in a solar-audit QUARANTINE')
          and tw_n[('I', '2025-06-22')].startswith('twilight: Sun -13.9 to -4.7 deg, the whole image'), (tw_q, tw_n))
    olda = os.environ.pop(RR.AUDIT_ENV, None)
    try:
        os.environ[RR.AUDIT_ENV] = CFG.search_tables.SOLAR_AUDIT          # the real audit, named as the step names it
        real = RR.daytime_frames({('I', '05h', '78MHz', '2025-01-11'): night})
        os.environ[RR.AUDIT_ENV] = os.path.join(d, 'no_such_audit.csv')
        try:
            RR.daytime_frames({('I', '05h', '78MHz', '2025-01-11'): night})
            miss = None
        except RuntimeError as e_:
            miss = str(e_)
    finally:
        os.environ.pop(RR.AUDIT_ENV, None)
        if olda is not None:
            os.environ[RR.AUDIT_ENV] = olda
    check('daytime_frames: the quarantine bands from the audit the step names (EXOPIPE3_SOLAR_AUDIT); without that file the '
          'cell refuses (RuntimeError with the conformance\'s words)', real == {} and miss is not None and 'REFUSING' in miss,
          (real, miss))
    wcsv = os.path.join(d, 'weights.csv')
    with open(wcsv, 'w') as fh:
        fh.write('date,in_master\n2024-12-18,1\n2024-13-45,1\n2024-12-19,0\n')
    sk1, sk2 = [], []
    pts1 = RR.jupiter_track('05h', wcsv, skipped=sk1)
    pts2 = RR.jupiter_track('05h', os.path.join(d, 'no_weights.csv'), skipped=sk2)
    check('jupiter_track: the co-added nights it cannot place are named to the caller (one bad date; no weights.csv: every '
          'night), the others placed; a night not in the master not tracked', [p_[2] for p_ in pts1] == ['2024-12-18']
          and len(sk1) == 1 and sk1[0].startswith('2024-13-45') and pts2 == [] and len(sk2) == 1, (pts1, sk1, sk2))
    from exopipe.phase3.lib.search import tests as ST
    check('the search step\'s content tests know the new veto reason (with a night) and refusal kind (6 columns, the Stokes of '
          'column 4)', ST.known_veto_reason('jupiter-track:2024-12-30') and not ST.known_veto_reason('jupiter-track:')
          and not ST.known_veto_reason('jupiter-track:x') and ST.REFUSAL_KINDS.get('daytime') == (6, 'row'),
          ST.REFUSAL_KINDS.get('daytime'))
    pts = [(80.0, 22.0, '2024-12-30'), (90.0, 23.0, '2025-01-20')]
    check('jupiter_track_hit: the first co-added night within the band\'s radius (Blue 0.5 deg), none outside',
          RR.jupiter_track_hit(80.3, 22.1, '78MHz', pts) == '2024-12-30' and RR.jupiter_track_hit(85.0, 22.0, '78MHz', pts) is None
          and RR.jupiter_track_hit(84.0, 22.0, 'Red', pts) == '2024-12-30',
          (RR.jupiter_track_hit(80.3, 22.1, '78MHz', pts), RR.jupiter_track_hit(84.0, 22.0, 'Red', pts)))
    from exopipe.phase3.lib.search import deep_search as DSE
    src = inspect.getsource(DSE).splitlines()
    unmarked = [ln for ln in src if re.search(r'_RR\b|_b02\b|_jtrack\b|_jth\b|_jskip\b|_dfr\b|_day\b|_dw\b|_sk\b', ln)
                and 'WAVE2 B-02' not in ln and not ln.strip().startswith('#') and not ln.strip().startswith('if _jtrack else')]
    check('every engine line of the search\'s removal rules is marked WAVE2 B-02 (a continuation excepted)', not unmarked,
          unmarked[:4])
    D_ = '2024-12-1'
    fr_ = RR.daytime_candidate_frames('05h', '78MHz', '/b', [D_ + '8', D_ + '9'],
                                      {'I': {D_ + '8': 1, D_ + '9': 1, '2024-12-20': 1}, 'V': {D_ + '8': 1}},
                                      {'I': {D_ + '9'}, 'V': set()})
    check('the daytime gate judges each Stokes\' searched nights with a residual, none another gate refused, none of the '
          'nights a stack only needs', sorted(fr_) == [('I', '05h', '78MHz', D_ + '8'), ('V', '05h', '78MHz', D_ + '8')]
          and fr_[('I', '05h', '78MHz', D_ + '8')] == '/b/subtracted/2024-12-18_I_sub_78MHz.fits', fr_)
    trk = [ln for ln in src if 'jupiter_track_hit(' in ln and 'WAVE2 B-02' in ln]
    check('the engine tests the track at the catalogue row\'s 5-decimal position in both chains (as candidates.write_candidates '
          'rounds; pinned in the source - the effect is under 1e-5 deg)', len(trk) == 2
          and all(ln.count('round(float(') == 2 and ln.count(', 5)') == 2 for ln in trk), trk)
    srcj = inspect.getsource(DSE)
    ix_a = [m.start() for m in re.finditer(r"reason='ateam', pass_ms=1\)\)", srcj)]
    ix_e = [m.start() for m in re.finditer(r"reason='elevation', pass_ms=1\)\)", srcj)]
    ix_t = [m.start() for m in re.finditer(r"reason=f'jupiter-track:\{_jth\}'", srcj)]
    ix_c = [m.start() for m in re.finditer(r'\n\s+cut = False\n', srcj)]
    check('after the A-team veto in both chains (the V gating loop, the I finals): the elevation floor (step 3b), then the '
          'track; both before the I table', len(ix_a) == 2 and len(ix_e) == 2 and len(ix_t) == 2 and len(ix_c) == 1
          and ix_a[0] < ix_e[0] < ix_t[0] < ix_a[1] < ix_e[1] < ix_t[1] < ix_c[0], (ix_a, ix_e, ix_t, ix_c))


def test_b02_3b_units():
    """B-02 step 3b: removal_rules' helpers - the table noise (the cell's admitted nights; an admitted night with itself; an
    append with its base's), card-exact values, the record rows (only the frames a run processed) read back as a base, the
    summary, the pulsar notes, the elevation from a frame's own times under the step's convention; the search's table calls
    take those inputs and the frames keep production's cards; no step-3b name on the frames_only path of the proposed seam;
    the content tests of frame_noise and table_pulsar_decisions on synthetic files, each fault refused."""
    from astropy.io import fits
    from exopipe.phase3.lib.search import removal_rules as RR, tests as ST, deep_search as DSE
    from exopipe.phase3.lib.frames import deep_seam as SEAM
    D = ['2024-12-18', '2024-12-19', '2024-12-20', '2024-12-21', '2024-12-22']
    nz = {'I': {D[0]: 0.010, D[1]: 0.012, D[2]: 0.014, D[3]: 0.020, D[4]: None}, 'V': {D[0]: 0.005, D[1]: 0.007}}
    adm = {'I': set(D), 'V': {D[0]}}
    cell = {D[0], D[1], D[2], D[4]}                  # D[3] admitted (D-ADMIT)
    # rules b02-3d: the table's noise is the median of |peak / global S/N| over the harvested gate-ledger rows (global S/N 8:
    # exact quotients); D[4] has no row; the harvest leaves out |S/N| < 5, a mid-hour elevation < 20 deg, no global S/N, no peak
    G = lambda st, d, x, **k: dict(dict.fromkeys(ST.GLED_COLS, ''), **dict(dict(lst='05h', scope='78MHz', stokes=st, date=d,
                                   ra='82.5', dec='37.0', snr='6.0', peak_jy=repr(8 * x), global_snr='8.0'), **k))
    lrows = [G('I', D[0], 0.010), G('I', D[1], 0.012), G('I', D[2], -0.014, snr='-6.0', global_snr='-8.0'), G('I', D[3], 0.020),
             G('V', D[0], 0.005), G('V', D[1], 0.007), G('I', D[0], 0.5, snr='4.99'), G('I', D[0], 0.5, dec='-40.0'),
             G('I', D[0], 0.5, global_snr=''), G('I', D[0], 0.5, peak_jy='0.0'), G('I', D[0], 0.5, ra=''),
             G('I', D[0], 0.5, lst='06h')]
    rms = RR.ledger_rms(lrows, '05h', '78MHz')
    t = RR.table_noise(rms, {st: set(v) for st, v in nz.items()}, adm, cell)
    check('table_noise (rules b02-3d): the population is the cell\'s admitted nights, its value the median of |peak / global '
          'S/N| over their harvested gate-ledger rows; they and every other frame carry it; an admitted night of D-ADMIT is '
          'judged with those rows plus its own; a Stokes is its own population; rows below the floors, without a global S/N or '
          'a peak, without a position or of another cell are not harvested',
          rms == {'I': {D[0]: [0.010], D[1]: [0.012], D[2]: [0.014], D[3]: [0.020]}, 'V': {D[0]: [0.005], D[1]: [0.007]}}
          and t['I']['population'] == [D[0], D[1], D[2], D[4]] and t['I']['median'] == 0.012 and t['I']['n'] == 3
          and t['I']['night'][D[0]] == 0.012 and t['I']['night'][D[3]] == float(np.median([0.010, 0.012, 0.014, 0.020]))
          and t['I']['night'][D[4]] == 0.012 and t['V']['population'] == [D[0]]
          and t['V']['night'] == {D[0]: 0.005, D[1]: 0.005}, (rms, t))
    tb = RR.table_noise({'I': {'2025-01-05': [0.030]}}, {'I': {'2025-01-05', '2025-01-06'}, 'V': set()},
                        {'I': {'2025-01-05'}}, set(), base={'I': [0.010, 0.012, 0.014]})
    check('table_noise of an append: its base\'s rows; the appended admitted night with them plus its own, a frame not '
          'admitted with the base\'s median', tb['I']['population'] == [] and tb['I']['n'] == 3 and tb['I']['median'] == 0.012
          and tb['I']['night'] == {'2025-01-05': float(np.median([0.010, 0.012, 0.014, 0.030])), '2025-01-06': 0.012}
          and tb['V']['median'] is None, tb)
    import random as _rnd
    rg = _rnd.Random(7)
    vals = [rg.uniform(1e-5, 1e-3) for _ in range(2000)] + [rg.uniform(1e-3, 10.0) for _ in range(2000)]
    rt = [v for v in vals if float(fits.Card.fromstring(fits.Card('IMGRMS', RR.card_value(v)).image).value) != RR.card_value(v)]
    check('card_value: the value a FITS card gives back - written and read again it is unchanged (4,000 values, 10 uJy to '
          '10 Jy; astropy shortens some 9-decimal values below 1 mJy, which card_value carries)', not rt
          and RR.card_value(0.000123456789) == 0.000123457, rt[:3])
    att = os.path.join(T, 'b02_3b_units', 'att')
    rd = os.path.join(att, 'transients', 'Run_T')
    os.makedirs(rd, exist_ok=True)
    rows = RR.frame_noise_rows('05h', '78MHz', D, nz, adm, t, 0.006, 'A1', sanity_x=3.0)
    rows_f = RR.frame_noise_rows('05h', '78MHz', D, nz, adm, t, 0.006, 'A1', framed={'I': {D[0]}, 'V': set()}, sanity_x=3.0)
    with open(os.path.join(rd, RR.FRAME_NOISE), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(RR.FRAME_NOISE_COLS)
        w.writerows(rows)
    with open(os.path.join(rd, 'v_deep_ledger.csv'), 'w', newline='') as fh:   # the rows the table's noise was taken over
        w = csv.DictWriter(fh, fieldnames=ST.GLED_COLS)
        w.writeheader()
        w.writerows(lrows)
    base = RR.base_population(rd)
    summ = RR.frame_noise_summary(os.path.join(rd, RR.FRAME_NOISE), 'I')
    check('frame_noise_rows: one row per frame of the run\'s nights (with framed=, only the frames the run processed); '
          'base_population reads the population back (an append\'s base); no FRAME_NOISE is no base (None); the unit '
          'record\'s summary', len(rows) == 7 and [r[3] for r in rows_f] == [D[0]]
          and base == {'I': [0.010, 0.012, 0.014], 'V': [0.005]} and RR.base_population(os.path.join(T, 'b02_3b_units')) is None
          and summ == dict(rows=5, admitted=5, population=4, tblnoise_median_jy=0.012, vsanmed_jy=[])
          and RR.base_vsanmed(rd) == 0.006 and RR.base_vsanmed(os.path.join(T, 'b02_3b_units')) is None
          and np.isnan(RR.card_value(float('nan'))), (rows, base, summ, RR.base_vsanmed(rd)))

    def frame(st, d, **cards):
        fp = ST.frame_path(att, 'T', '05h', '78MHz', d, st)
        os.makedirs(os.path.dirname(fp), exist_ok=True)
        h = fits.Header()
        for k_, v_ in cards.items():
            if v_ is not None:
                h[k_] = v_
        fits.writeto(fp, np.zeros((4, 4), np.float32), h, overwrite=True)
    for r in rows:
        frame(r[2], r[3], IMGRMS=(float(r[4]) if r[4] else 0.0123))
    img = os.path.join(rd, 'v_deep_images.csv')
    with open(img, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(ST.GIMG_COLS)
        w.writerows([['05h', '78MHz', r[2], r[3], 0, 0, '', '', 0, 0, 25.0] for r in rows])
    fnp = os.path.join(rd, RR.FRAME_NOISE)
    ok0 = ST.medians_and_cards(fnp)
    keep = open(fnp).read()

    def faulty(mut, words=None):
        open(fnp, 'w').write(mut(keep))
        try:
            r_ = ST.medians_and_cards(fnp)
            return r_[0] or (words is not None and words not in str(r_[2]))
        finally:
            open(fnp, 'w').write(keep)
    lines = keep.splitlines(True)
    f1 = faulty(lambda x: x.replace(',0.005,0.006,3.0,A1', ',0.0051,0.006,3.0,A1', 1))             # a V row's table noise
    f2 = faulty(lambda x: ''.join(lines[:2]) + lines[2].replace(',1,1,', ',0,1,', 1) + ''.join(lines[3:]))   # population, not admitted
    f5 = faulty(lambda x: x.replace('0.005,1,1,0.005,0.006,3.0,A1', '0.019,1,1,0.005,0.006,3.0,A1', 1),   # V admitted above
                'the V noise rule refuses it')                                                               # 3 x VSANMED
    f6 = faulty(lambda x: x.replace('0.007,0,0,0.005,0.006,3.0,A1', '0.007,0,0,0.005,0.0065,3.0,A1', 1),  # two medians
                'different V noise-rule medians')
    f8 = faulty(lambda x: x.replace(',0.006,3.0,A1', ',0.006,,A1', 1), 'without its factor')   # a median without its factor
    f9 = faulty(lambda x: x.replace(',0.005,0.006,3.0,A1', ',0.005,,,A1', 1),                   # an admitted V frame that
                'without the V noise-rule median the attempt holds')                             # escaped the V noise rule
    frame('I', D[3], IMGRMS=0.0201)                                                               # a frame's IMGRMS off
    f3 = ST.medians_and_cards(fnp)[0]
    frame('I', D[3], IMGRMS=0.020)
    os.remove(ST.frame_path(att, 'T', '05h', '78MHz', D[1], 'V'))                                  # a frame missing
    f4 = ST.medians_and_cards(fnp)[0]
    frame('V', D[1], IMGRMS=0.007)
    with open(img, 'a', newline='') as fh:                                                         # an image row, no record
        csv.writer(fh).writerow(['05h', '78MHz', 'V', '2024-12-23', 0, 0, 0, 0, 0, 0, 25.0])
    f7 = ST.medians_and_cards(fnp)[0]
    with open(img, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(ST.GIMG_COLS)
        w.writerows([['05h', '78MHz', r[2], r[3], 0, 0, '', '', 0, 0, 25.0] for r in rows])
    check('frame_noise content test: the synthetic record and its frames pass; a wrong table noise, a population night not '
          'admitted, an admitted V frame above 3 x its V noise median, two V medians in one run, a frame\'s IMGRMS off, a '
          'missing frame, an image-ledger row without its record, an admitted V frame without the attempt\'s V median are each '
          'refused', ok0[0] and ST.medians_and_cards(fnp)[0]
          and not (f1 or f2 or f3 or f4 or f5 or f6 or f7 or f8 or f9), (ok0, f1, f2, f3, f4, f5, f6, f7, f8, f9))
    # the pulsar decisions: kept as the parent / cut not exempting, each against the gate ledger at its pixel
    led = os.path.join(rd, 'v_deep_ledger.csv')
    lrow = lambda st, d, x, y, v: dict(dict.fromkeys(ST.GLED_COLS, ''), lst='05h', scope='78MHz', stokes=st, date=d, pix_x=x,
                                       pix_y=y, veto_reason=v, final='1' if v == '' else '0', mstruct='1.0')
    with open(led, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=ST.GLED_COLS)
        w.writeheader()
        w.writerows([lrow('V', D[0], 10, 20, 'table'), lrow('V', D[0], 30, 40, ''), lrow('I', D[1], 50, 60, 'row-line')])
    tp = os.path.join(rd, RR.TABLE_PULSAR)
    good = [['05h', '78MHz', 'V', D[0], 80.1, 22.0, 10, 20, 1, 'table: parent S=40 at 0.50 bw < 1.00 (bin 25-50); ATNF pulsar '
             'B0531+21 within 1 beam NOT exempting: a triggering parent is not the pulsar (2.0 x the 3.034-sigma radius)'],
            ['05h', '78MHz', 'V', D[0], 80.3, 22.1, 30, 40, 0, 'table-exempt: ATNF pulsar B0531+21 is the parent (every '
             'triggering parent within 3.034 sigma of it; would remove: table: ...)'],
            ['05h', '78MHz', 'I', D[1], 81.0, 22.5, 50, 60, 0, 'table-exempt: ATNF pulsar B0531+21 is the parent (...)']]

    def tpd(rows_):
        with open(tp, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(RR.TABLE_PULSAR_COLS)
            w.writerows(rows_)
        return ST.named_and_ledgered(tp)[0]
    g0 = tpd(good)
    b1 = tpd([good[0][:8] + [0, good[0][9]]] + good[1:])                                      # cut note, kept
    b2 = tpd(good[:1] + [good[1][:6] + [31, 40] + good[1][8:]] + good[2:])                     # no ledger row at the pixel
    b3_ = tpd(good[:2] + [good[2][:9] + ['table-exempt: xm HWJ:x, parent S=10 < 20']])          # no pulsar named
    check('table_pulsar_decisions content test: kept-as-parent and cut-not-exempting rows with their ledger rows pass; a cut '
          'note on a kept row, a row with no ledger row at its pixel, a note naming no pulsar are each refused',
          g0 and not (b1 or b2 or b3_), (g0, b1, b2, b3_))
    check('names_pulsar: the two pulsar notes of parent_curve_table.removals, not a table or cross-match note',
          RR.names_pulsar(good[0][9]) and RR.names_pulsar(good[1][9]) and not RR.names_pulsar('table: parent S=40 at 0.5 bw')
          and not RR.names_pulsar('table-exempt: xm HWJ:x, parent S=10 < 20') and not RR.names_pulsar(''))
    h1, h2 = fits.Header(), fits.Header()
    h1['DATE-OBS'], h1['DATE-END'] = '2025-01-11T08:00:00.000', '2025-01-11T09:00:00.000'
    h2['DATE-OBS'], h2['DATE-END'] = '2025-01-11T09:00:00.000', '2025-01-11T10:00:00.000'
    e1, e2 = RR.frame_elevation('05h', 80.0, 22.0, h1), RR.frame_elevation('05h', 80.0, 22.0, h2)
    want1 = RR.deep_elevation('05h', 80.0, 22.0, epoch='frame-mid', frame_time=(h1['DATE-OBS'], h1['DATE-END']))
    oldv = os.environ.pop(RR.ELEV_EPOCH_ENV, None)
    try:
        os.environ[RR.ELEV_EPOCH_ENV] = 'mid-hour'   # the step's value, handed to the engine (deep_step.engine_env)
        ee = RR.engine_elev_epoch()
        em = RR.frame_elevation('05h', 80.0, 22.0, h1, epoch=ee)
        e1b = RR.frame_elevation('05h', 80.0, 22.0, h1)           # any other caller: its own config, never the variable
        os.environ[RR.ELEV_EPOCH_ENV] = 'noon'
        try:
            RR.engine_elev_epoch()
            bad_e = None
        except RuntimeError as e_:
            bad_e = str(e_)
    finally:
        os.environ.pop(RR.ELEV_EPOCH_ENV, None)
        if oldv is not None:
            os.environ[RR.ELEV_EPOCH_ENV] = oldv
    check("frame_elevation: the check's function (deep_elevation under catalog_conform.DEEP_ELEV_EPOCH - ruled 'frame-mid' - "
          "or the step's value the engine reads, engine_elev_epoch) on the frame header's own times; another hour another "
          "elevation; only the engine reads the variable; an unknown value refuses",
          CFG.catalog_conform.DEEP_ELEV_EPOCH == 'frame-mid' and e1 == want1 and abs(e1[0] - e2[0]) > 5.0
          and e1[1] == 'at the frame mid-time' and ee == 'mid-hour' and em == (RR.mid_hour_elevation('05h', 80.0, 22.0), 'at mid-hour')
          and e1b == e1 and bad_e is not None and 'REFUSING' in bad_e, (e1, e2, em, e1b, bad_e))
    src = inspect.getsource(DSE)
    calls = re.findall(r"_table_and_inputs\((?:\[c\]|finals), '([IV])', scope, _pa(?:_v)?, _b02_tnoise\('[IV]', d_?\), "   # the call
                       r"float\(_fh([IV])\[d_?\]\['BMAJ'\]\)", src)        # since 249c323 (2026-10-17: the table's inputs recorded)
    check("under 'once-in-search' each table call takes the frame's table noise, its own beam (the archived frame's BMAJ) - "
          "and (by the lines after) the catalogue position and the frame-mid elevation; production's calls unchanged; the "
          "frames keep production's cards (no step-3b argument to the frame header)", sorted(calls) == [('I', 'I'), ('V', 'V')]
          and src.count("[c['_b02_pos'][0]], [c['_b02_pos'][1]]") == 1 and src.count("[c['_b02_pos'][0] for c in finals]") == 1
          and src.count("elev=[c['_b02_el']") == 2 and src.count('max(drI_, 1e-12), em * cd') == 1
          and src.count('max(_rmsV, 1e-12), em * cd') == 1 and not re.search(r'\bcards=', src) and 'TBLNOISE' not in src
          and "hdr0, ebase, d, scope, 'I', em, cd, None, _rmsI, mI, _loo_i, mI," in src
          and "hdr0, ebase, d, scope, 'V', em, cd, _tn, _tn, mVp, _loo_v, mI," in src, calls)
    # the proposed frames/search seam (lib/frames/deep_seam.py): a frames_only run reaches no step-3b name
    ps = SEAM.propose(src)
    i0 = ps.index("    for d in dates:\n        ot = _epoch_time(ebase, d, scope)\n")
    iI = ps.index("        if not frames_only and 'I' in stokes and d in resid_I and _xfI is None:\n", i0)
    iV = ps.index("        if d in resid_V:\n", iI)
    iVc = ps.index("            if frames_only:\n                _fo['V'].append(vr_path)\n                continue\n", iV)
    fo_path = ps[i0:iI] + ps[iV:iVc]
    names = ['_fnz', '_tbn', '_tpd', '_b02s', '_nbase', '_ivskip', '_b02_tnoise', '_b02_psr', '_vmed', '_srch', '_vb', '_ok_v',
             '_eep']
    hit = [n for n in names if re.search(rf'\b{n}\b', fo_path)]
    check('the proposed frames_only seam: no step-3b name on the path a frames_only run takes through the per-epoch loop (its '
          'block is skipped there; the record is written after the seam\'s frames_only return)', not hit
          and ps.index('return _frames_only_result(lst, scope, dates, _fo, run_root, _refdir)')
          < ps.index('_RR.frame_noise_rows('), hit)


def test_values():
    adm = {'a': dict(night_image='pass', epoch_gate='pass', qa3_rms_mjy='12.5', stage2_i_rms_mjy='3.25', stage2_v_rms_mjy=''),
           'b': dict(night_image='FAIL', epoch_gate='pass', qa3_rms_mjy='nan', stage2_i_rms_mjy='x', stage2_v_rms_mjy='4'),
           'c': dict(night_image='pass', epoch_gate='FAIL', qa3_rms_mjy='', stage2_i_rms_mjy='', stage2_v_rms_mjy='')}
    check('E10 / E11 from admissions.csv: a FAIL refuses (the build records\' rule)', ADS.gate_failures(adm) == ({'b'}, {'c'}),
          ADS.gate_failures(adm))
    check('an admitted night\'s own values; blank, nan or unreadable are absent (the gate\'s unmeasured rule applies)',
          ADS.values(adm, 'qa3_rms_mjy') == {'a': 12.5} and ADS.values(adm, 'stage2_i_rms_mjy') == {'a': 3.25}
          and ADS.values(adm, 'stage2_v_rms_mjy') == {'b': 4.0})
    check('no admitted night: every helper returns production\'s values', ADS.gate_failures({}) == (set(), set())
          and ADS.values({}, 'qa3_rms_mjy') == {} and ADS.without(['x', 'y'], {}) == ['x', 'y'])


def test_residuals_and_stacks():
    from exopipe.phase3.lib.search import deep_search as E
    dates = ['m1', 'm2', 'm3']
    check('residual dates: the same list object when no admitted night is searched (production\'s call unchanged)',
          ADS.residual_dates(dates, dates, {}) is dates and ADS.residual_dates(dates, ['m4'], {'a': {}}) is dates)
    check('incremental with an admitted night: its searched dates plus the cell\'s nights its stack needs',
          ADS.residual_dates(['a'], ['m1', 'm2'], {'a': {}}) == ['a', 'm1', 'm2'])
    r = {d: np.full((2, 2), i, float) for i, d in enumerate(['m1', 'm2', 'a', 'b'])}
    check('only(): the same mapping when it holds no other date', ADS.only(r, ['m1', 'm2', 'a', 'b', 'z']) is r)
    lz = E._Lazy()
    calls = []
    for d in r:
        dict.__setitem__(lz, d, (lambda _d=d: calls.append(_d) or r[_d]))
    sub = ADS.only(lz, ['m1', 'a'])
    check('only() of a streaming mapping keeps its loaders (nothing loaded) and its kind', isinstance(sub, E._Lazy)
          and sorted(dict.keys(sub)) == ['a', 'm1'] and not calls, (type(sub), sorted(dict.keys(sub)), calls))
    built, written = [], []
    out = ADS.stacks(['a', 'm1', 'b'], ['m1', 'm2', 'b'], {'a': {}, 'b': {}}, r,
                     lambda rr: built.append(sorted(dict.keys(rr))) or len(rr), lambda s, d: written.append((d, s)))
    check('each admitted night\'s stack: the cell\'s searched nights plus itself, never another admitted night; each written',
          built == [['a', 'm1', 'm2'], ['b', 'm1', 'm2']] and out == {'a': 3, 'b': 3} and written == [('a', 3), ('b', 3)],
          (built, out, written))
    check('no admitted night searched: no stack built', ADS.stacks(['m1'], ['m1', 'm2'], {}, r, lambda rr: 1 / 0,
                                                                  lambda s, d: 1 / 0) == {})


# ---------------------------------------------------------------------------------------------------------------------
# part 2: the engine source
# ---------------------------------------------------------------------------------------------------------------------

def test_engine_source():
    from exopipe.phase3.lib.search import deep_search as E
    src = inspect.getsource(E.run_deep_cell)
    lines = [ln for ln in src.splitlines() if ('_adm' in ln or '_ADS' in ln or '_rdates' in ln or '_ssA_' in ln)
             and not ln.strip().startswith('#')]   # a comment reads nothing (its 'wideband_admission' holds '_adm', dc2e530)
    unmarked = [ln.strip() for ln in lines if 'WAVE2 D-ADMIT' not in ln and not ln.strip().startswith('lambda')]
    check('every engine line that reads the admitted nights is marked WAVE2 D-ADMIT (a lambda continues a marked call)',
          len(lines) >= 25 and not unmarked, (len(lines), unmarked))
    want = {
        'the membership gate reads admitted nights': "_ADS.verify_master(base, policy=_ADS.policy())",   # (and the 18 MHz carve-out)
        'E10 night-image verdicts of admitted nights': "_ngf = set(_ngf) | _ADS.gate_failures(_adm)[0]",
        'E11 epoch verdicts of admitted nights': "_egf = set(_egf) | _ADS.gate_failures(_adm)[1]",
        'the I sanity gate: own value after the median': "_wr = {**_wr, **_ADS.values(_adm, 'qa3_rms_mjy')}",
        'the search-tier gate: own value after the threshold': "_rm = {**_rm, **_ADS.values(_adm, f'stage2_{_st.lower()}_rms_mjy')}",
        # 2026-11-13: the condition goes on to the per-hour 10-minute term on the next line (the engine's line no longer ends at _adm)
        'E15 accepts an admitted night': "and _kd(d) not in _cur and _kd(d) not in _adm   # WAVE2 D-ADMIT: admitted accepted",
        'E15 accepts a 10-minute night with its tree-entry record': "and _kd(d) not in _nm10):",
        'the beam gate median: the cell\'s nights': "_fin = sorted(v for d, v in _areas.items() if d not in _adm)",
        'outside the V populations: the admitted nights and those with nothing subtracted (core/v_state.py)': "_vown = set(_adm) | _vbare",
        'the V sanity median: the cell\'s nights': "and _d not in _vown)",
        'the members\' I stack: the cell\'s nights': "_sigma_stack(_ADS.only(resid_I, _ADS.without(dates, _adm))",
        'the members\' V stack: the cell\'s nights': "_sigma_stack(_ADS.only(resid_V, _ADS.without(dates, _vown))",
        # 2026-11-11: the call is made through the look-ahead (deep_search._IdentAhead.take -> _ident_call); the loop still passes
        # the admitted night's own stack, and a look-ahead result is used only when it was computed from that very stack (digest)
        'an admitted night\'s I gate uses its own stack': "_ahead_id.take('I', d, rI, hdr, _ssA_I.get(d, sstack_I), None)",
    }
    miss = [k for k, v in want.items() if v not in src]
    check('the engine applies each rule at its gate', not miss, miss)
    # order: the median / threshold is taken BEFORE the admitted night's value joins the lookup
    i_med, i_wr = src.find('_med = _fin[len(_fin) // 2]'), src.find("_wr = {**_wr, **_ADS.values(_adm, 'qa3_rms_mjy')}")
    i_thr, i_rm = src.find('_thr = SEARCH_TIER_RATIO * _med'), src.find("_rm = {**_rm, **_ADS.values(")   # 2.0 x the median (702dd68)
    check('an admitted night\'s value joins the lookup after the population\'s median / threshold is taken (it never moves '
          'them)', 0 < i_med < i_wr and 0 < i_thr < i_rm, (i_med, i_wr, i_thr, i_rm))
    from exopipe.phase3.lib.frames import deep_seam
    try:
        deep_seam.propose(inspect.getsource(E))
        seam = 'ok'
    except ValueError as e:
        seam = str(e)
    check('the frames seam still applies to the engine (its anchors found once each)', seam == 'ok', seam)


# ---------------------------------------------------------------------------------------------------------------------
# part 3: end to end on a copy of 05h_78MHz
# ---------------------------------------------------------------------------------------------------------------------

_DRIVER = r'''
import json, os, sys
sys.path.insert(0, sys.argv[1])
from exopipe.phase3.core import env
env.legacy()
from exopipe.phase3.lib.search import deep_search as E
from exopipe.phase3.lib.search import removal_rules as _RR
if not os.environ.get('TEST_STOKES'):   # both Stokes in one run, as no step runs the engine: one product judges both (the engine
    from exopipe.phase3.config import CFG as _CF   # refuses such a run where each has its own; the pairs run one Stokes each)
    _sd = _CF.search_detect
    _sd.SIZE_ENVELOPE_V, _sd.SIZE_ENVELOPE_V_MD5 = _sd.SIZE_ENVELOPE, _sd.SIZE_ENVELOPE_MD5
_b02 = json.loads(os.environ.get('TEST_B02') or 'null')
_calls = {'daytime_frames': [], 'jupiter_track': []}
if _b02 is not None:             # B-02 step 3a: the frames the daytime gate refuses and the track points, given (deterministic);
    _real_day, _real_jt = _RR.daytime_frames, _RR.jupiter_track   # each call recorded, the real rule run on its arguments too

    def _day(frames, quar=None):
        real = _real_day(frames, quar)
        _calls['daytime_frames'].append({'frames': sorted([list(k), p] for k, p in frames.items()),
                                         'real': sorted([list(k), v] for k, v in real.items())})
        if _b02.get('real'):                     # record only: the real rule's verdicts
            return real
        return {(st, d): 'daytime: Sun 5.0 to 10.0 deg over the frame (test)' for st, d in _b02.get('day', [])
                if any(k[0] == st and k[3] == d for k in frames)}

    def _jt(lst, weights_path, nights=None, skipped=None):
        sk = []
        real = _real_jt(lst, weights_path, nights, skipped=sk)
        _calls['jupiter_track'].append({'lst': lst, 'weights': weights_path, 'n_real': len(real), 'skipped': sk})
        if skipped is not None:                  # the nights the track cannot place, to the engine's B-30 site: the real ones,
            skipped.extend(sk if _b02.get('real') else _b02.get('skip', []))   # or those given
        if _b02.get('real'):
            return real
        return [tuple(x) for x in _b02.get('track', [])]
    _RR.daytime_frames, _RR.jupiter_track = _day, _jt
    if _b02.get('floor') is not None:        # B-02 step 3b test device: the search's per-detection floor raised (the masks keep 25)
        _real_er = _RR.elevation_reason
        _RR.elevation_reason = lambda el, words, floor=None: _real_er(el, words, floor=_b02['floor'])
    if _b02.get('table_scale') is not None or _b02.get('psr'):   # B-02 step 3b test devices on the table call: its noise scaled
        _real_rm, _depth = E._PCT.removals, [0]                    # (S x 1/scale: real cuts on quiet nights) and one detection's
        _psr = _b02.get('psr')                                     # decision forced to a cut naming a pulsar (outer call only:
                                                                   # removals calls itself per elevation band)
        def _rm(stokes, band, par, rms, *a, **k):
            _depth[0] += 1
            try:
                outer = _depth[0] == 1
                cut, note = _real_rm(stokes, band, par, rms * (_b02.get('table_scale') or 1.0) if outer else rms, *a, **k)
                if outer and _psr and stokes == _psr[0]:
                    import numpy as _np
                    ra_, de_ = _np.atleast_1d(a[1]), _np.atleast_1d(a[2])
                    for i_ in range(len(ra_)):
                        if abs(float(ra_[i_]) - _psr[1]) < 1e-6 and abs(float(de_[i_]) - _psr[2]) < 1e-6:
                            cut = _np.array(cut, bool); cut[i_] = True
                            note = list(note); note[i_] = ('table: parent S=99 at 0.10 bw < 1.00 (bin test); ATNF pulsar TEST '
                                                           'within 1 beam NOT exempting: a test device')
                return cut, note
            finally:
                _depth[0] -= 1
        E._PCT.removals = _rm
        _real_ti = E._PCT.table_inputs                             # the same devices on the table's recorded inputs (the gate

        def _ti(stokes, band, par, rms, *a, **k):                   # ledger's table_* columns, deep_search._table_and_inputs):
            out = _real_ti(stokes, band, par, rms * (_b02.get('table_scale') or 1.0), *a, **k)   # the scaled noise (table_inputs
            if _psr and stokes == _psr[0]:                          # never calls itself), and the forced decision's own inputs -
                import numpy as _np                                 # so each recorded margin agrees with its verdict (< 1
                ra_, de_ = _np.atleast_1d(a[1]), _np.atleast_1d(a[2])   # exactly where it cuts: gate_ledger.complete)
                for i_ in range(len(ra_)):
                    if abs(float(ra_[i_]) - _psr[1]) < 1e-6 and abs(float(de_[i_]) - _psr[2]) < 1e-6:
                        out[i_] = dict(out[i_], table_margin=0.1, table_parent_S=99.0, table_parent_sep_bw=0.1, table_R=1.0,
                                       table_bin='test')
            return out
        E._PCT.table_inputs = _ti
_nf = json.loads(os.environ.get('TEST_NOFLOW') or '[]')
if _nf:                          # B-02 step 3c test device: the x2 flow batch gives these nights no flow (under
    def _bf(cw_, mup_, items_):  # P3_REFINE_OFF every night has one); every other night's flow is None and the
        E._REFINE_OFF = True      # switch is back on before the residuals, so they are the plain P3_REFINE_OFF ones
        return {d_: None for d_, _p in items_ if d_ not in _nf}
    E._REFINE_OFF = False         # off only so that the engine asks the batch for its flows
    E._batch_flows = _bf
_xn = json.loads(os.environ.get('TEST_EXCLUDE') or '[]')
if _xn:                          # B-02 step 3c test device: these nights excluded as a data_decisions row of the cell's own
    _real_le = E.load_exclusions     # subband excludes them (the real list plus them; the search's reading only)
    E.load_exclusions = lambda: _real_le() | {(sys.argv[2], sys.argv[3].replace('MHz', ''), d_) for d_ in _xn}
if os.environ.get('TEST_OPEN_JUPITER'):    # B-02 test device: the per-night Jupiter veto opened (both runs of a pair); I only -
    if 'V' in (os.environ.get('TEST_STOKES') or 'IV'):   # the V chain takes a zero radius as 'no Jupiter' and fails on it
        raise SystemExit('TEST_OPEN_JUPITER is a device of the Stokes I pair only')
    E.JUPITER_VETO_DEG = {k: 0.0 for k in E.JUPITER_VETO_DEG}
fail = json.loads(sys.argv[6]) if len(sys.argv) > 6 else None
if fail:                         # force this night's Stokes I residual to fail (the builder then drops it, B-30 counted)
    for _name in ('_resid_task', '_resid_task_spill'):
        _f0 = getattr(E, _name)
        def _w(d, _f=_f0):
            if d == fail and E._RESID_CTX.get('tag') == 'I':
                return d, None
            return _f(d)
        setattr(E, _name, _w)
out = {'ok': False}
try:
    n = E.run_deep_cell(sys.argv[2], sys.argv[3], label='ADMITTEST', included_dates=json.loads(sys.argv[4]),
                        stokes=os.environ.get('TEST_STOKES') or 'IV')
    out = {'ok': True, 'n': n}
except Exception as e:
    out = {'ok': False, 'error': f'{type(e).__name__}: {e}'}
out['b02_calls'] = _calls
try:                             # the run's B-30 events (kind, key, n, detail): a gate's own record of its population
    from exopipe.phase3.core import fallback as _FB
    _FB._drain()
    out['fallbacks'] = [[e[2], e[1], e[3], e[4]] for e in _FB.EVENTS]
except Exception as e:
    out['fallbacks_error'] = f'{type(e).__name__}: {e}'
json.dump(out, open(sys.argv[5], 'w'))
'''


def strip_constituents(path, nights):
    """The master copy without the HISTORY 'COADD constituent <date>' lines of ``nights`` (the pixels and every other card
    unchanged): the nights are then neither constituents nor in weights.csv - a night newer than its master."""
    from astropy.io import fits
    with fits.open(path) as h:
        data, hdr = h[0].data, h[0].header
        hist = [str(x) for x in hdr.get('HISTORY', [])]
        keep = [x for x in hist if not (x.startswith('COADD constituent') and x.split()[-1] in nights)]
        del hdr['HISTORY']
        for x in keep:
            hdr['HISTORY'] = x
        tmp = path + '.part'
        fits.writeto(tmp, data, hdr)
    os.remove(path)
    os.replace(tmp, path)
    return len(hist) - len(keep)


_SERVED_NOISE = {}
_SEED_EXCLUDE = set()   # the copy's admitted nights (test_end_to_end): never in a base's population


def seed_base_noise(label_root, exclude, stokes=None):
    """B-02 step 3b: an incremental search appends to an attempt that carries its FRAME_NOISE (the frame noise of the cell's
    admitted nights: the table's population) and its frames. A test attempt is fresh, so it is given the served search's frames
    of the cell (CFG.calibrate.SERVED_RUN) as that base: each night's archived IMGRMS (the same statistic: the 25 deg mask
    never reaches the central box on any deep grid; as a card gives it back) and the frame itself (a symlink, where the run
    writes its frames), its image-ledger rows (the run's Stokes) and its gate-ledger rows (rules b02-3d: the table's noise of
    an append is the median of |peak / global S/N| over the base's harvested gate-ledger rows plus the night's own; the
    served attempt's rows of the run's Stokes, under the header the engine writes, with its size-rule record and its finals'
    catalogue rows, as a base attempt carries them), the nights of this run and the copy's admitted nights left out. The
    base's recorded table noise is that statistic over its seeded rows (the frame_noise content test recomputes it).
    Returns {Stokes: {night: noise}}."""
    from astropy.io import fits
    from exopipe.phase3.lib.search import removal_rules as RR
    pop = {st: {d: v for d, v in nz.items() if d not in exclude and d not in _SEED_EXCLUDE} for st, nz in served_noise().items()}
    rd = os.path.join(label_root, 'transients', 'Run_ADMITTEST')
    os.makedirs(rd, exist_ok=True)
    ip = os.path.join(rd, 'v_deep_images.csv')
    if not os.path.exists(ip):                    # the base's image rows come with its frames (an append's base has them)
        srv = os.path.join(CFG.calibrate.SERVED_RUN['deep'], 'v_deep_images.csv')
        keep = [r for r in csv.DictReader(open(srv)) if r['lst'] == LST and r['scope'] == SC and r['stokes'] in (stokes or 'IV')
                and r['date'] in pop.get(r['stokes'], {})]
        with open(ip, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(keep[0]) if keep else ['lst'])
            w.writeheader(); w.writerows(keep)
    lp = os.path.join(rd, 'v_deep_ledger.csv')
    if not os.path.exists(lp):                    # the base's gate-ledger rows (its table noise's rows)
        from exopipe.phase3.lib.search import deep_search as DSE, size_rule as SZ
        szr = SZ.engine_rule('deep', stokes=stokes or 'I')   # both Stokes in one run: the driver judges both by I's product
        # the base was searched under the rule the append applies: its size-rule record goes beside its ledger, written by the
        # engine's own writer before the ledger exists (a ledger without a record reads as production's: one rule per run)
        SZ.write_run_record(rd, szr)
        cols = DSE.GLED_COLS + (list(SZ.GLED_COLS_SIZE) if szr is not None else [])
        srv = CFG.calibrate.SERVED_RUN['deep']
        prov = {(r['cell'], r['stokes']): r['attempt_dir'] for r in csv.DictReader(open(os.path.join(srv, 'merge_provenance.csv')))}
        keep, kcat, ccols = [], [], None
        for st in sorted(s_ for s_ in pop if s_ in (stokes or 'IV')):   # the run's Stokes, as its image rows (an attempt's
            sd = os.path.join(prov[(CELL, st)], 'transients', os.path.basename(srv))    # ledger is its own)
            keep += [r for r in csv.DictReader(open(os.path.join(sd, 'v_deep_ledger.csv'))) if r['lst'] == LST
                     and r['scope'] == SC and r['stokes'] == st and r['date'] in pop[st]]
            with open(os.path.join(sd, 'master_catalog.csv'), newline='') as fh:   # ... and its finals' catalogue rows (a
                cr = csv.DictReader(fh)                                            # base's finals are its catalogue rows)
                ccols = cr.fieldnames
                kcat += [r for r in cr if r['lst'] == LST and r['band'] == SC and r['stokes'] == st and r['date'] in pop[st]]
        with open(lp, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=cols, restval='', extrasaction='ignore')
            w.writeheader(); w.writerows(keep)
        if ccols and not os.path.exists(os.path.join(rd, 'master_catalog.csv')):
            with open(os.path.join(rd, 'master_catalog.csv'), 'w', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=ccols)
                w.writeheader(); w.writerows(kcat)
    lr = RR.ledger_rms(RR.read_ledger(rd), LST, SC)   # rules b02-3d: the base's table noise is the derivation's statistic
    with open(os.path.join(rd, RR.FRAME_NOISE), 'w', newline='') as fh:   # over its harvested gate-ledger rows
        w = csv.writer(fh)
        w.writerow(RR.FRAME_NOISE_COLS)
        for st, nz in sorted(pop.items()):
            m = RR.median_rms([x for d in nz for x in lr.get(st, {}).get(d, ())])
            vv = sorted(v for v, _f in nz.values())
            vm = repr(vv[len(vv) // 2]) if st == 'V' and len(vv) >= CFG.search_detect.SANITY_MIN_NIGHTS else ''   # the V gate's
            vx = repr(float(CFG.search_detect.SANITY_X)) if vm else ''                                           # median, as run
            fd = os.path.join(label_root, 'iresid' if st == 'I' else 'vresid', CELL)
            os.makedirs(fd, exist_ok=True)
            for d, (v, f_) in sorted(nz.items()):
                w.writerow([LST, SC, st, d, repr(v), 1, 1, repr(m) if m is not None else '', vm, vx, 'served-base'])
                if not os.path.lexists(os.path.join(fd, os.path.basename(f_))):
                    os.symlink(f_, os.path.join(fd, os.path.basename(f_)))
    return {st: {d: v for d, (v, _f) in nz.items()} for st, nz in pop.items()}


def seed_base_beam(label_root, exclude=()):
    """PER-HOUR (R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS (2)): an append reads the beam gate's population frozen by its
    base's whole-cell search (gate_population.csv) and refuses without one. A test attempt is fresh, so it is given the
    record of the served base: the backfill of the cell's published Stokes I attempt (read only), the copy's admitted nights
    left out (they were in no base) and the median taken over the rest by the engine's own expression. ``exclude``: the
    nights the run's exclusion device excludes, left out too - the base of such an append was searched under those
    exclusions (a night excluded since would stay in a base population as built, R-GREGG-20261214-FROZEN-STATISTICS-KEEP-NIGHTS-EXCLUDED-SINCE-AS-BUILT)."""
    from exopipe.phase3.core import exclusions as EX
    from exopipe.phase3.lib.search import deep_step as D, gate_population as GP, wideband_admission as WBA
    src = os.path.join(CFG.paths.COADD_SB_ROOT, CELL)
    att = D.resolve_published(CELL, 'I', os.path.join(T, 'no_out'))
    ex = EX.load()
    area = lambda d: WBA.beam_area(src, SC, LST, d)
    fac, mn = float(CFG.search_detect.BEAM_GATE_RATIO), int(CFG.search_detect.BEAM_GATE_MIN_NIGHTS)
    r, rep = GP.backfill_attempt(att, CELL, 'I', src, fac, mn, area, ADS.nights(src, SC, 'deep')[0],
                                 lambda d: ex.is_excluded(LST, SC, d))
    if r is None:
        raise RuntimeError(f'seed_base_beam: the backfill of {att} refused: {rep.get("refused")}')
    pop = [d for d in r[8].split(';') if d and d not in _SEED_EXCLUDE and d not in set(exclude)]
    fin = sorted(area(d) for d in pop)
    ok = len(fin) >= mn
    rd = os.path.join(label_root, 'transients', 'Run_ADMITTEST')
    os.makedirs(rd, exist_ok=True)
    GP.append(rd, [GP.row(LST, SC, 'beam', pop, fin[len(fin) // 2] if ok else None, fac, mn,
                          'applied' if ok else 'below-minimum', 'search', 'served-base')])


def served_base(st):
    """The run directory of the served attempt whose rows and frames seed_base_noise makes the base an append extends."""
    srv = CFG.calibrate.SERVED_RUN['deep']
    with open(os.path.join(srv, 'merge_provenance.csv'), newline='') as f:
        at, = {r['attempt_dir'] for r in csv.DictReader(f) if (r['cell'], r['stokes']) == (CELL, st)}
    return os.path.join(at, 'transients', os.path.basename(srv))


def engine(root, work, label_root, policy, dates, fail_i=None, rules=None, b02=None, stokes=None, open_jupiter=False,
           seed=True, exclude=None, noflow=None):
    """_engine under the size rule the search step hands an append: its base's own product (size_rule.append_product: Stokes V's
    superseded one until its cell is searched again). A caller that set the rule, and a run of both Stokes, keep theirs."""
    from exopipe.phase3.lib.search import deep_step, size_rule as SZ
    a = (root, work, label_root, policy, dates, fail_i, rules, b02, stokes, open_jupiter, seed, exclude, noflow)
    if not stokes or SZ.RULE_ENV in os.environ:
        return _engine(*a)
    new = SZ.step_env_for('deep', deep_step.size_rule_frames(), stokes=stokes, base_run=served_base(stokes))
    os.environ.update(new)
    try:
        return _engine(*a)
    finally:
        for k in new:
            os.environ.pop(k)


def _engine(root, work, label_root, policy, dates, fail_i, rules, b02, stokes, open_jupiter, seed, exclude, noflow):
    from exopipe.phase3.lib.search import size_rule as SZ
    rec = os.path.join(label_root, 'transients', 'Run_ADMITTEST', SZ.RUN_RECORD)
    if stokes and os.environ.get(SZ.ENVELOPE_MD5_ENV) in SZ.judged_again('deep', stokes) and not os.path.exists(rec):
        os.makedirs(os.path.dirname(rec), exist_ok=True)   # a superseded product extends an attempt of that product and starts
        shutil.copy2(os.path.join(served_base(stokes), SZ.RUN_RECORD), rec)   # none: the base's own record, under either rules
    if seed and dates and (rules or CFG.search_detect.REMOVAL_RULES) == 'once-in-search' and not os.path.exists(
            os.path.join(label_root, 'transients', 'Run_ADMITTEST', 'frame_noise.csv')):
        seed_base_noise(label_root, set(dates), stokes)   # B-02 step 3b: the base an incremental search appends to
    if seed and dates and not os.path.exists(os.path.join(label_root, 'transients', 'Run_ADMITTEST', 'gate_population.csv')):
        seed_base_beam(label_root, exclude or ())        # PER-HOUR: the beam population an append reads (either rules)
    env = {k: v for k, v in os.environ.items() if not k.startswith('P3_')}
    env.update(PYTHONPATH=REPO, P3_COADD_ROOT=root, P3_FLOW_ROOT=work, P3_STAGING_ROOT=label_root,
               P3_IRESID_ROOT=os.path.join(label_root, 'iresid'), P3_VRESID_ROOT=os.path.join(label_root, 'vresid'),
               P3_REFINE_OFF='1', P3_ARCHIVE_WRITE='0', P3_V110_OFF='1', P3_MASTER_GEN='ivw-mean-v3',
               P3_FLOW_LOCK=os.path.join(work, '.flow.lock'))
    env[ADS.POLICY_ENV] = policy
    from exopipe.phase3.lib.search import removal_rules as RR
    env[RR.ELEV_FUNCTION_ENV] = CFG.catalog_conform.DEEP_ELEV_FUNCTION   # the floor's function, as the step hands it
    if rules:                                        # B-02: the search's removal rules (else the config's, as the step passes)
        env['EXOPIPE3_REMOVAL_RULES'] = rules
    if b02 is not None:
        env['TEST_B02'] = json.dumps(b02)
    if stokes:                                       # one Stokes per run, as the search step runs the engine (else 'IV')
        env['TEST_STOKES'] = stokes
    if open_jupiter:
        env['TEST_OPEN_JUPITER'] = '1'
    if exclude:                                      # B-02 step 3c: nights the search reads as excluded (a test device)
        env['TEST_EXCLUDE'] = json.dumps(exclude)
    if noflow:                                       # B-02 step 3c: nights the flow batch gives no flow (a test device)
        env['TEST_NOFLOW'] = json.dumps(noflow)
    if fail_i:                                       # production's handling of a failed residual: dropped, counted
        env.update(DEEP_NPROC_RESID='1', EXOPIPE3_FALLBACK_POLICY=json.dumps({'fallbacks.SEARCH_RESIDUAL_FALLBACK': 'fallback'}))
    res = os.path.join(label_root, f'result_{policy}.json')
    os.makedirs(label_root, exist_ok=True)
    p = subprocess.run(['nice', sys.executable, '-c', _DRIVER, REPO, LST, SC, json.dumps(dates), res]
                       + ([json.dumps(fail_i)] if fail_i else []), env=env, capture_output=True, text=True, timeout=5400)
    log = p.stdout + p.stderr
    open(os.path.join(label_root, f'engine_{policy}.log'), 'w').write(log)
    return (json.load(open(res)) if os.path.exists(res) else {'ok': False, 'error': f'rc {p.returncode}'}), log


def test_end_to_end():
    from astropy.io import fits
    sys.path.insert(0, os.path.join(REPO, 'tests'))
    import test_masters_admit6 as M6
    M6.T = os.path.join(T, 'admit6')
    os.makedirs(M6.T, exist_ok=True)
    src = os.path.join(CFG.paths.COADD_SB_ROOT, CELL)
    w = list(csv.DictReader(open(os.path.join(src, 'coadd_final', 'weights.csv'))))
    flows = os.path.join(src, 'flow')
    cands = sorted(r['date'] for r in w if r.get('in_master') == '1' and r.get('qa3_guard') == 'pass'
                   and os.path.exists(os.path.join(flows, f'{r["date"]}_scaled_flow.npy')))
    nights = cands[-2:]
    _SEED_EXCLUDE.update(nights)                     # B-02 step 3b: the admitted nights are in no base's population
    wt, out = os.path.join(M6.T, 'wt'), os.path.join(M6.T, 'out')
    cd = M6.copy_without(set(nights), wt)
    # --epochs: the two nights alone (the copy's build is dated before them, so every later Phase 2 night of the cell
    # would qualify too - the nights Phase 2 adds keep coming)
    common = ['--out', out, '--deep-installed-root', wt, '--epochs', ','.join(f'{LST}_{d}' for d in nights)]
    rc1, t1 = M6.cli('masters', '--stages', 'admit-prep', *common)
    for d in nights:
        for f in (f'{d}_scaled_flow.npy', f'{d}_scaled_dewarp.fits'):
            shutil.copy2(os.path.join(flows, f), os.path.join(cd, A.ADMIT_DIR, 'flow', f))
            os.utime(os.path.join(cd, A.ADMIT_DIR, 'flow', f))
    rc2, t2 = M6.cli('flow', '--stages', 'admit', '--out', out)          # the pairs carry the cell tree's paths
    rc3, t3 = M6.cli('masters', '--stages', 'admit', *common, '--set', 'masters_admit.DC2_MEDIAN_WITHOUT_RECORD=1.0')
    rows = A.admitted_rows(cd)
    check('setup: the two nights admitted into the copy (admit-prep, the flow step\'s admit, admit)',
          (rc1, rc2, rc3) == (0, 0, 0) and sorted(rows) == nights, ((rc1, rc2, rc3), sorted(rows), t2[-300:], t3[-300:]))
    if sorted(rows) != nights:
        return
    # the rest of what a search reads, linked read only: the members' products, leave-one-out masters, PB maps; the
    # admitted nights have no leave-one-out master (they are not in the master). Only the nights of the cell's record: a
    # later Phase 2 night (its residual written, admitted into production's master alone) is no night of the copy
    recorded = {r['date'] for r in w}
    for sub in ('subtracted', os.path.join('coadd_final', 'loo')):
        os.makedirs(os.path.join(cd, sub), exist_ok=True)
        for f in sorted(os.listdir(os.path.join(src, sub))):
            if f[:10] in recorded and f[:10] not in nights and not os.path.exists(os.path.join(cd, sub, f)):
                os.symlink(os.path.join(src, sub, f), os.path.join(cd, sub, f))
    for f in os.listdir(os.path.join(src, 'coadd_final')):
        if f.startswith('PB_deep') and not os.path.exists(os.path.join(cd, 'coadd_final', f)):
            os.symlink(os.path.join(src, 'coadd_final', f), os.path.join(cd, 'coadd_final', f))
    n = strip_constituents(os.path.join(cd, 'coadd_final', f'I_deep_Taper_R075_{SC}.fits'), set(nights))
    check('the copy\'s master lists neither night as a constituent; its pixels unchanged (the admission still its own)',
          n == 2 and sorted(A.admitted_rows(cd)) == nights, (n, sorted(A.admitted_rows(cd))))
    work, att = os.path.join(T, 'work'), os.path.join(T, 'attempt')
    res, log = engine(wt, work, att, 'absent', [nights[0]])
    check("production's reading: the membership gate refuses the cell (the admitted nights are absent nights)",
          not res['ok'] and 'membership rulings' in res.get('error', '') and 'ABSENT' in res.get('error', ''),
          (res, log[-600:]))
    res, log = engine(wt, work, att, 'admitted', [nights[0]], b02={'real': True})   # B-02 hooks record only
    check('ruled reading: the engine runs (incremental, one admitted night)', res['ok'], (res, log[-1500:]))
    from exopipe.phase3.lib.search import removal_rules as RR
    fnr = list(csv.DictReader(open(os.path.join(att, 'transients', 'Run_ADMITTEST', RR.FRAME_NOISE))))
    lrms = RR.ledger_rms(RR.read_ledger(os.path.join(att, 'transients', 'Run_ADMITTEST')), LST, SC)   # rules b02-3d
    base_ = {st: [x for r in fnr if r['stokes'] == st and r['population'] == '1' for x in lrms.get(st, {}).get(r['date'], ())]
             for st in ('I', 'V')}
    mine = {r['stokes']: r for r in fnr if r['date'] == nights[0]}
    bad3 = []
    for st, r in sorted(mine.items()):
        fp_ = os.path.join(att, 'iresid' if st == 'I' else 'vresid', CELL, f'{nights[0]}_{st}_redo_resid_{SC}.fits')
        h_ = fits.getheader(fp_) if os.path.exists(fp_) else {}
        want_ = RR.median_rms(base_[st] + list(lrms.get(st, {}).get(nights[0], ())))
        vseed_ = {x['vsanmed_jy'] for x in fnr if x['stokes'] == 'V' and x['population'] == '1'}
        if not (r['admitted'] == '1' and r['population'] == '0' and float(r['tblnoise_jy']) == want_
                and h_.get('IMGRMS') == float(r['noise_jy']) and 'TBLNOISE' not in h_ and 'VSANMED' not in h_
                and (st != 'V' or (len(vseed_) == 1 and r['vsanmed_jy'] in vseed_ and r['vsanmed_jy'] != ''))):
            bad3.append((st, dict(r), want_, h_.get('IMGRMS')))
    check("B-02 step 3b: the admitted night's frames (I and V) are judged with the base's population plus themselves (the "
          "median of |peak / global S/N| over the base's harvested gate-ledger rows and the night's own) - "
          "recorded (admitted, not in the population; the medians in frame_noise.csv, not on the frames), each frame's "
          "IMGRMS its own noise", res['ok'] and sorted(mine) == ['I', 'V'] and not bad3
          and all(len(v) > 10 for v in base_.values()) and not set(nights) & {r['date'] for r in fnr if r['population'] == '1'},
          (bad3, {k: len(v) for k, v in base_.items()}))
    fr0 = ((res.get('b02_calls') or {}).get('daytime_frames') or [{}])[0].get('frames', [])
    check("B-02: an admitted night's search judges its own frames only (I and V) - not the cell's other nights, whose "
          "residuals it builds for its stack", res['ok'] and fr0 and {x[0][3] for x in fr0} == {nights[0]}
          and {x[0][0] for x in fr0} == {'I', 'V'}, [x[0] for x in fr0][:6])
    pop = [r['date'] for r in w if r['date'] not in nights]
    m = re.search(r'(\d+) admitted night\(s\) \[([^\]]*)\]', log)
    check('it names both admitted nights (judged against the cell\'s own nights)', m and m.group(1) == '2', log[-800:])
    check('E15 accepts the admitted night (no input-provenance refusal of it)',
          not re.search(rf'INPUT-PROVENANCE GATE[^\n]*{nights[0]}', log), log[-800:])
    ss = sorted(os.listdir(os.path.join(att, 'transients', 'Run_ADMITTEST', 'sigstack'))) if os.path.isdir(
        os.path.join(att, 'transients', 'Run_ADMITTEST', 'sigstack')) else []
    own = [f for f in ss if f.endswith(f'_sigstack_{nights[0]}.fits')]
    check('the admitted night\'s own sigma stacks (I and V) are written beside the cell\'s map', len(own) == 2, ss)
    if own:
        h = fits.getheader(os.path.join(att, 'transients', 'Run_ADMITTEST', 'sigstack', own[0]))
        check('the stack records which night it was made for', h.get('ADMITTED') == nights[0], dict(h).get('ADMITTED'))
    # the stack's nights: the cell's nights the gates kept (its record's nights less those a refusing gate dropped -
    # exclusions, the night-image / epoch / 10x sanity / provenance / beam gates; the 3x I sanity and search-tier gates only
    # skip a search), never the other admitted night
    from exopipe.phase3.core import exclusions as EX
    ex = EX.load()
    rd = os.path.join(att, 'transients', 'Run_ADMITTEST', 'refusals')
    dropped = set()
    for kind in ('nightimage', 'epochgate', 'sanity', 'stale_input', 'beam'):
        f = os.path.join(rd, f'{LST}_{SC}_{kind}_excluded.csv')
        if os.path.exists(f):
            dropped |= {ln.split(',')[2] for ln in open(f) if ln.count(',') >= 3}
    want = sorted(d for d in pop if not ex.is_excluded(LST, SC, d) and d not in dropped)
    got = {m.group(1): m.group(3).split(',') for m in re.finditer(
        r'05h 78MHz ([IV]): admitted night (\S+): own sigma stack over \d+ of the cell\'s searched nights \+ itself: (\S*)', log)
        if m.group(2) == nights[0]}
    check('the I stack: exactly the cell\'s nights the gates kept, plus the night itself (not the other admitted night)',
          got.get('I') == want and nights[1] not in got.get('I', []), (got.get('I'), want, sorted(dropped)))
    vwant = [d for d in want if os.path.exists(os.path.join(cd, 'subtracted', f'{d}_V_sub_{SC}.fits'))]
    check('the V stack: those of them with a V product', got.get('V') == vwant, (got.get('V'), vwant))
    # the candidates of the admitted night were judged / annotated with its own stack
    led = list(csv.DictReader(open(os.path.join(att, 'transients', 'Run_ADMITTEST', 'v_deep_ledger.csv'))))
    bad, n = [], 0
    for st in ('I', 'V'):
        p_ = os.path.join(att, 'transients', 'Run_ADMITTEST', 'sigstack', f'{LST}_{SC}_{st}_sigstack_{nights[0]}.fits')
        if not os.path.exists(p_):
            continue
        ssd = np.squeeze(fits.getdata(p_)).astype(float)
        for r in led:
            if r['stokes'] == st and r['date'] == nights[0] and r.get('sstack') not in (None, ''):
                n += 1
                if abs(float(r['sstack']) - round(float(ssd[int(float(r['pix_y'])), int(float(r['pix_x']))]), 2)) > 0.005:
                    bad.append((st, r['pix_x'], r['pix_y'], r['sstack']))
    check('every gate-ledger row of the admitted night carries the value of ITS OWN stack at its pixel', n > 0 and not bad,
          (n, bad[:3]))
    print(f'  (end to end: {len(pop)} nights in the cell\'s record; the log is {att}/engine_admitted.log)')
    A0, B0 = nights
    # MAJOR 1 (eighth review): a night whose I residual fails leaves both searches - and both of the admitted night's stacks
    fail_n = want[0]
    att1 = os.path.join(T, 'attempt_fail')
    res, log1 = engine(wt, work, att1, 'admitted', [A0], fail_i=fail_n)
    st1 = {m.group(1): m.group(3).split(',') for m in re.finditer(
        r"05h 78MHz ([IV]): admitted night (\S+): own sigma stack over \d+ of the cell's searched nights \+ itself: (\S*)", log1)
        if m.group(2) == A0}
    check('MAJOR (eighth review): a night whose I residual failed (production: dropped, counted) is in neither of the admitted '
          'night\'s stacks - the V epochs follow the I-filtered dates, as production\'s',
          res['ok'] and st1.get('I') == [d for d in want if d != fail_n] and st1.get('V') == [d for d in vwant if d != fail_n],
          (res, {k: len(v) for k, v in st1.items()}, fail_n in st1.get('V', []), log1[-600:]))
    # ... and its production half (ninth review: the stacks above come out right with the population filter alone): with no
    # admitted night searched, a night whose I residual failed gets no V residual, so no V search - production's dates
    m1, m2 = want[1], want[0]
    att5 = os.path.join(T, 'attempt_fail_members')
    res5, log5 = engine(wt, work, att5, 'admitted', [m1, m2], fail_i=m2, rules='production')   # production's own path
    ip5 = os.path.join(att5, 'transients', 'Run_ADMITTEST', 'v_deep_images.csv')
    img5 = [(r['stokes'], r['date']) for r in csv.DictReader(open(ip5))] if os.path.exists(ip5) else []
    vgate = [ev[3] for ev in res5.get('fallbacks', []) if 'Stokes V sanity gate, nights with a V frame rms' in ev[3]]
    check('the production path (ninth review): members searched, one night\'s I residual failing - its V epochs follow the '
          'I-filtered dates: the V sanity gate\'s population is the other night\'s V frame alone (the gate\'s own record: 1 '
          'night), that night searched in I and V, the failed night in neither',
          res5['ok'] and len(vgate) == 1 and ': 1 (needs' in vgate[0] and ('I', m1) in img5 and ('V', m1) in img5
          and not [x for x in img5 if x[1] == m2],
          (res5.get('error'), vgate, res5.get('fallbacks_error'), img5, log5[-500:]))
    # MAJOR 2 (eighth review): an admitted night whose V the same-state rule refused - I searched, V skipped (not refused by E15)
    import io as _io
    aside = os.path.join(T, 'aside_v')
    os.makedirs(aside, exist_ok=True)
    vprods = sorted(glob.glob(os.path.join(cd, 'subtracted', f'{A0}_V_*')))
    adm_p = os.path.join(cd, 'coadd_final', A.ADMISSIONS)
    adm_keep = open(adm_p, newline='').read()
    rows_ = list(csv.DictReader(_io.StringIO(adm_keep)))
    for r in rows_:
        if r['date'] == A0:
            r['v_products'] = 'refused (B-03 same-state): forced (test)'
    with open(adm_p, 'w', newline='') as f:
        dw = csv.DictWriter(f, fieldnames=list(rows_[0].keys()))
        dw.writeheader()
        dw.writerows(rows_)
    for q in vprods:
        os.replace(q, os.path.join(aside, os.path.basename(q)))
    att2 = os.path.join(T, 'attempt_vsame')
    try:
        res, log2 = engine(wt, work, att2, 'admitted', [A0])
    finally:
        for q in vprods:
            os.replace(os.path.join(aside, os.path.basename(q)), q)
        open(adm_p, 'w', newline='').write(adm_keep)
    img2 = list(csv.DictReader(open(os.path.join(att2, 'transients', 'Run_ADMITTEST', 'v_deep_images.csv')))) if os.path.exists(
        os.path.join(att2, 'transients', 'Run_ADMITTEST', 'v_deep_images.csv')) else []
    check('MAJOR (eighth review): an admitted night whose V image the same-state rule refused keeps its I search (E15 skips '
          'its V, as for a member with its refusals_input.csv row) and has no V search',
          res['ok'] and not re.search(rf'INPUT-PROVENANCE GATE[^\n]*{A0}', log2)
          and [r['stokes'] for r in img2 if r['date'] == A0] == ['I'], (res, [(r['stokes'], r['date']) for r in img2],
                                                                       log2[-600:]))
    # MINOR 6 (eighth review): an admitted night is appended alone
    att3 = os.path.join(T, 'attempt_mixed')
    res, log3 = engine(wt, work, att3, 'admitted', [A0, want[0]])
    check('an incremental list holding an admitted night and another night is refused (an admitted night is appended alone)',
          not res['ok'] and 'appended alone' in res.get('error', ''), (res, log3[-400:]))
    # a member's results do not change because nights were admitted (the reviewer's gap): the same member night searched
    # with the admitted nights' products and record present, and with them moved out of the copy
    m = want[0]

    def member_rows(att_):
        rd_ = os.path.join(att_, 'transients', 'Run_ADMITTEST')
        out_ = {}
        for name in ('master_catalog.csv', 'v_deep_ledger.csv', 'v_deep_images.csv'):
            p_ = os.path.join(rd_, name)
            rows__ = list(csv.DictReader(open(p_))) if os.path.exists(p_) else []
            out_[name] = sorted(json.dumps(r, sort_keys=True) for r in rows__ if r.get('date') == m)
        return out_
    attm1 = os.path.join(T, 'attempt_member_with')
    res1, logm1 = engine(wt, work, attm1, 'admitted', [m])
    moved = sorted(glob.glob(os.path.join(cd, 'subtracted', f'{A0}_*')) + glob.glob(os.path.join(cd, 'subtracted', f'{B0}_*'))
                   + [adm_p])
    aside2 = os.path.join(T, 'aside_adm')
    os.makedirs(aside2, exist_ok=True)
    for q in moved:
        os.replace(q, os.path.join(aside2, os.path.basename(q)))
    attm0 = os.path.join(T, 'attempt_member_without')
    try:
        res0, logm0 = engine(wt, work, attm0, 'admitted', [m])
    finally:
        for q in moved:
            os.replace(os.path.join(aside2, os.path.basename(q)), q)
    r1, r0 = member_rows(attm1), member_rows(attm0)
    check('a member night\'s catalogue, gate-ledger and image rows are the same with the admitted nights present and with '
          'them taken out of the cell (no population of its gates or stack holds an admitted night)',
          res1['ok'] and res0['ok'] and r1 == r0 and r1['v_deep_images.csv'],
          (res1, res0, {k: (len(r1[k]), len(r0[k])) for k in r1}, logm1[-300:], logm0[-300:]))
    # B-02 step 3c: the nights data_decisions excludes, recorded. The cell has no excluded night with a residual, so two
    # member nights (not the one searched) are excluded by a test device, one of them also given no flow by a second
    # device (the record's two halves: excluded with a flow, excluded without one): under 'once-in-search' the record names
    # exactly the cell's residual nights data_decisions excludes, with the attempt's tag, and passes its content test; the
    # engine drops the flowed night as before; under 'production' (the parity rules) no record
    from exopipe.phase3.core import exclusions as EX
    from exopipe.phase3.lib.search import tests as ST
    resid = sorted(os.path.basename(q)[:10] for q in glob.glob(os.path.join(cd, 'subtracted', f'*_I_sub_{SC}.fits')))
    xn, xf = [d for d in resid if d in want and d != m][-2:]   # member nights with a residual, not the one searched;
    ex_ = EX.load()                                          # xf is given no flow as well
    xwant = sorted({d for d in resid if ex_.is_excluded(LST, SC, d)} | {xn, xf})
    recs = {}
    for rules_ in ('once-in-search', 'production'):
        attx = os.path.join(T, f'attempt_excluded_{rules_}')
        resx, logx = engine(wt, work, attx, 'admitted', [m], rules=rules_, exclude=[xn, xf], noflow=[xf])
        recp = os.path.join(attx, 'transients', 'Run_ADMITTEST', 'refusals', f'{CELL}_datadecisions_excluded.csv')
        recs[rules_] = (resx, logx, recp, [ln.split(',') for ln in open(recp).read().splitlines()] if os.path.exists(recp)
                        else None)
    resx, logx, recp, rows_x = recs['once-in-search']
    drop_line = f"dropped 1 data_decisions-excluded epoch(s): ['{xn}']"
    check("B-02 step 3c, 'once-in-search': the record of the nights data_decisions excludes names exactly the cell's residual "
          "nights it excludes (here the devices' two member nights: one with a flow, one without), each with the attempt's "
          "tag; the engine drops the flowed night as before", resx['ok'] and rows_x is not None and [r[2] for r in rows_x] == xwant
          and all(len(r) == 4 and (r[0], r[1]) == (LST, SC) and re.match(r'^\d{8}T\d{6}$', r[3]) for r in rows_x)
          and drop_line in logx, (resx.get('error'), rows_x, xwant, logx[-400:]))
    if rows_x is not None:
        okp = ST.parses(recp)
        check('B-02 step 3c: the record passes its content test (refusal_record: the kind\'s columns, no gate-ledger row of '
              'the night)', okp[0], okp)
    resp_, logp_, recp_, rows_p = recs['production']
    check("B-02 step 3c, 'production' (the parity rules): no record - the night dropped as before", resp_['ok']
          and rows_p is None and drop_line in logp_, (resp_.get('error'), rows_p, logp_[-400:]))
    test_b02_end_to_end(wt, work, want[:3])


def served_noise():
    """{Stokes: {night: (IMGRMS as a card gives it back, frame path)}} of the served search's frames of the cell (cached)."""
    from astropy.io import fits
    from exopipe.phase3.lib.search import removal_rules as RR
    if not _SERVED_NOISE:
        srv = CFG.calibrate.SERVED_RUN['deep']
        for st, sub in (('I', 'iresid'), ('V', 'vresid')):
            for f_ in sorted(glob.glob(os.path.join(srv, sub, CELL, f'*_{st}_redo_resid_{SC}.fits'))):
                v_ = fits.getheader(f_).get('IMGRMS')
                if v_:
                    _SERVED_NOISE.setdefault(st, {})[os.path.basename(f_).split('_')[0]] = (RR.card_value(v_), f_)
    return _SERVED_NOISE


def test_b02_end_to_end(wt, work, b3):
    """B-02 steps 3a and 3b on three member nights (``b3``) of the copy ``wt``, one Stokes per run as the search step runs the
    engine (the harness's 'IV' call skips a night's V search with its refused I frame - production's per-date loop - which no
    step or fleet call meets). Each run is seeded with the served search's cell sigma stack (the map an incremental search
    reads, so a search of a few nights gates as the full search did and detections reach the end of each chain) and, under
    'once-in-search', with the served frames and their noise as the base it appends to (seed_base_noise). Per Stokes three
    runs: production's rules (P); 'once-in-search' without the 3a inputs (O); 'once-in-search' with the daytime gate refusing
    one night's frame and the Jupiter track holding one point, on a detection that reached the track's place in its chain in O
    (O1). These nights are quiet (Run_P3S5's conformance removed 3 rows of this cell in all its nights), so O and O1 run with
    three test devices, chosen from P, that let step 3b act: the per-detection floor raised (the masks keep 25 deg), the table's
    noise scaled down (more cuts), and one V detection's table decision forced to a cut naming a pulsar. Step 3a: O1 against O.
    Step 3b on O: the frames are production's; the noise record (and its content test, on the engine's output); every
    'elevation' row below the floor, every row past it above; every table verdict recomputed from the record, the frame and
    the catalogue position; the pulsar decisions; O against P: every changed row a 3b rule's. In this cell no I detection of
    these nights gets past the A-team veto but Jupiter's own, which the per-night Jupiter veto removes first, so the I runs run
    with that veto opened (a test device; the track then meets Jupiter itself)."""
    from astropy.io import fits
    from astropy.wcs import WCS
    from astropy.coordinates import SkyCoord, AltAz
    import astropy.units as au
    from exopipe.phase3.lib.search import removal_rules as RR, tests as ST, parent_curve_table as PCT, search_v as SV
    from exopipe.phase3.lib.search import deep_search as DSE
    ssrc = os.path.join(CFG.calibrate.SERVED_RUN['deep'], 'sigstack')
    cdir = os.path.join(wt, CELL)
    mh = fits.getheader(os.path.join(cdir, 'coadd_final', f'I_deep_Taper_R075_{SC}.fits'))
    W = WCS(mh).celestial
    pc0 = (float(mh['CRVAL1']) % 360.0, float(mh['CRVAL2']))
    zen0 = SkyCoord(float(mh['CRVAL1']), float(mh['CRVAL2']), unit='deg')      # production's deep mask zenith (the phase centre)
    mask_floor = float(CFG.search_detect.ELEVATION_FLOOR_DEG)
    PSR_NOTE = 'ATNF pulsar TEST within 1 beam NOT exempting'

    def sky(r):                                      # the catalogue's position of a ledger row: its pixel's, 5 decimals
        s_ = W.pixel_to_world(int(float(r['pix_x'])), int(float(r['pix_y'])))
        return round(float(s_.ra.deg), 5), round(float(s_.dec.deg), 5)

    def b02_run(name, st, rules, b02, open_jupiter):
        att_ = os.path.join(T, name)
        shutil.rmtree(att_, ignore_errors=True)      # a fresh attempt (the engine appends to its ledgers)
        sg = os.path.join(att_, 'transients', 'Run_ADMITTEST', 'sigstack')
        os.makedirs(sg, exist_ok=True)
        shutil.copy2(os.path.join(ssrc, f'{CELL}_{st}_sigstack.fits'), sg)
        res_, log_ = engine(wt, work, att_, 'admitted', b3, rules=rules, b02=b02, stokes=st, open_jupiter=open_jupiter)
        rd_ = os.path.join(att_, 'transients', 'Run_ADMITTEST')
        for sub in ('iresid', 'vresid'):             # the step's layout: <attempt>/Run_<label>/<sub> (harness: <attempt>/<sub>)
            if os.path.isdir(os.path.join(att_, sub)):
                os.makedirs(os.path.join(att_, 'Run_ADMITTEST'), exist_ok=True)
                os.symlink(os.path.join(att_, sub), os.path.join(att_, 'Run_ADMITTEST', sub))
        out_ = {}
        for name_ in ('v_deep_ledger.csv', 'v_deep_images.csv', RR.FRAME_NOISE, RR.TABLE_PULSAR):
            p_ = os.path.join(rd_, name_)
            out_[name_] = ([r for r in csv.DictReader(open(p_)) if name_ == RR.FRAME_NOISE or r.get('date') in b3]
                           if os.path.exists(p_) else [])   # the noise record whole: the base's population rows are its input
        dayf = os.path.join(rd_, 'refusals', f'{CELL}_daytime_excluded.csv')
        out_['day'] = open(dayf).read().splitlines() if os.path.exists(dayf) else []
        out_['att'], out_['rd'] = att_, rd_
        return res_, log_, out_

    def frame_path(att_, st, d):
        return os.path.join(att_, 'iresid' if st == 'I' else 'vresid', CELL, f'{d}_{st}_redo_resid_{SC}.fits')

    def reach(r):                                    # past the A-team veto and the floor: v110 (V), the table, the row line,
        return r['final'] == '1' or r['veto_reason'] in ('table', 'row-line') or r['veto_reason'].startswith('v110:')   # a final
    def band_key(ra, de, h):                         # the elevation that chooses the table's band: the formula, clamped at the
        return RR.deep_table_key(RR.frame_band_elevation(LST, ra, de, h), RR.frame_elevation(LST, ra, de, h)[0])   # lowest band
    key = lambda r: (r['date'], r['ra'], r['dec'])
    pkey = lambda r: (r['date'], str(int(float(r['pix_x']))), str(int(float(r['pix_y']))))
    cols = ('n_ident5', 'n_after_morph', 'n_after_mstruct', 'n_after_jupiter', 'n_final', 'n_raw_floor')
    early = {'I': 'mstruct_I', 'V': 'mstruct'}       # a gate before the A-team veto in each chain
    p3 = {k: os.environ.pop(k) for k in [k for k in os.environ if k.startswith('P3_')]}   # the table read as the child reads it
    par = None
    for st, night, night2, oj in (('I', '2024-12-30', '2024-12-31', True), ('V', '2025-01-04', '2025-01-05', False)):
        dev = ' (the per-night Jupiter veto opened in all three runs)' if oj else ''
        resp, logp, rp = b02_run(f'attempt_b02_{st}_production', st, 'production', {'day': [], 'track': []}, oj)
        if not resp['ok']:
            check(f"B-02 setup ({st}): the nights searched under production's rules{dev}", False, (resp.get('error'), logp[-300:]))
            continue
        if par is None:
            par = np.array(DSE._read_gaul_parents(os.path.join(work, CELL, 'catdir', f'master_R075_{CELL}.gaul.csv')))
        fhp = {d: fits.getheader(frame_path(rp['att'], st, d)) for d in b3}
        lpp = {key(r): r for r in rp['v_deep_ledger.csv'] if r['stokes'] == st}
        # ---- the devices, from P's rows (what the new rules meet is close to them)
        past_p = [r for r in lpp.values() if reach(r)]
        els_p = sorted(RR.frame_elevation(LST, *sky(r), fhp[r['date']])[0] for r in past_p)
        floor = (els_p[len(els_p) // 4] if len(els_p) >= 8 else els_p[0] + 1e-3 if len(els_p) >= 3 else None)
        nzb = [v for d, (v, _f) in served_noise().get(st, {}).items() if d not in b3 and d not in _SEED_EXCLUDE]
        tbn = {d: RR.median_noise(nzb + [RR.card_value(fhp[d]['IMGRMS'])]) for d in b3}
        trow = [r for r in lpp.values() if r['veto_reason'] in ('table', 'row-line', '')
                and (floor is None or RR.frame_elevation(LST, *sky(r), fhp[r['date']])[0] >= floor)]

        def cuts(rows, k_):
            return sum(bool(PCT.removals(st, SC, par, tbn[r['date']] * k_, float(fhp[r['date']]['BMAJ']), [sky(r)[0]],
                                         [sky(r)[1]], elev=[RR.frame_band_elevation(LST, *sky(r), fhp[r['date']])],
                                         phase_centre=pc0, band_elev=[band_key(*sky(r), fhp[r['date']])])[0][0]) for r in rows)
        scale, frac = None, None
        if trow:
            opts = [(k_, cuts(trow, k_) / len(trow)) for k_ in (1.0, 0.5, 0.3, 0.2, 0.1, 0.05)]
            ok_ = [(abs(f_ - 0.4), k_, f_) for k_, f_ in opts if 0 < f_ < 1]
            if ok_:
                _d, scale, frac = min(ok_)
        psr_r = None
        if st == 'V':                                # a detection that reached the table well inside the masks and the floor
            for r in sorted(trow, key=lambda r: (r['date'], int(float(r['pix_x'])), int(float(r['pix_y'])))):
                h_ = fhp[r['date']]
                zoff = SkyCoord(alt=90 * au.deg, az=0 * au.deg, frame=AltAz(obstime=SV.frame_mid_time(h_),
                                                                             location=SV.OVRO_LOC)).icrs.separation(zen0).deg
                if RR.frame_elevation(LST, *sky(r), h_)[0] >= max(floor or 0.0, mask_floor + zoff + 1.0) + 0.5:
                    psr_r = r
                    break
        devs = {'floor': floor, 'table_scale': scale}
        if psr_r is not None:
            devs['psr'] = [st, *sky(psr_r)]
        elif st == 'V':
            check("B-02 setup (V): a detection that reached the table well inside the masks and the floor, for the forced pulsar "
                  "decision", False, (len(trow), floor))
        print(f'  (B-02 step 3b {st}: devices floor {floor}, table noise x {scale} (cut fraction on P {frac}), '
              f'forced pulsar decision {pkey(psr_r) if psr_r else None})')
        res0, log0, r0 = b02_run(f'attempt_b02_{st}_once0', st, 'once-in-search', {'day': [], 'track': [], **devs}, oj)
        if not res0['ok']:
            check(f"B-02 setup ({st}): the nights searched under 'once-in-search'{dev}", False, (res0.get('error'), log0[-300:]))
            continue
        led0 = [r for r in r0['v_deep_ledger.csv'] if r['stokes'] == st]
        fh = {d: fits.getheader(frame_path(r0['att'], st, d)) for d in b3}
        # ---- step 3b: the frames are production's; the record; its content test on the engine's output
        fdiff = []
        for d in b3:
            hp_, h_ = fhp[d], fh[d]
            kd = sorted(k for k in set(hp_.keys()) | set(h_.keys()) if k not in ('', 'COMMENT', 'HISTORY', 'DATE')
                        and str(hp_.get(k)) != str(h_.get(k)))
            same = sha1_data(frame_path(rp['att'], st, d)) == sha1_data(frame_path(r0['att'], st, d))
            if kd or not same:
                fdiff.append((d, kd[:5], same))
        check(f"B-02 step 3b ({st}): the search frames under 'once-in-search' are production's - the same pixels and every card "
              f"(IMGRMS and THERMNOI included; no new card){dev}", not fdiff, fdiff)
        lrms_ = RR.ledger_rms(RR.read_ledger(r0['rd']), LST, SC).get(st, {})   # rules b02-3d: the table noise's rows
        base_ = [x for r in r0[RR.FRAME_NOISE] if r['stokes'] == st and r['population'] == '1' for x in lrms_.get(r['date'], ())]
        mine = {r['date']: r for r in r0[RR.FRAME_NOISE] if r['stokes'] == st and r['attempt'] != 'served-base'}
        bad = [(d, mine.get(d)) for d in b3 if not (d in mine and mine[d]['admitted'] == '1' and mine[d]['population'] == '0'
                                                       and float(mine[d]['tblnoise_jy']) == RR.median_rms(base_ + list(lrms_.get(d, ())))
                                                       and float(fh[d]['IMGRMS']) == float(mine[d]['noise_jy']))]
        vseed = {r['vsanmed_jy'] for r in r0[RR.FRAME_NOISE] if r['stokes'] == 'V' and r['population'] == '1'}
        vx = repr(float(CFG.search_detect.SANITY_X))
        vbad = [(d, mine[d].get('vsanmed_jy'), mine[d].get('vsanity_x')) for d in b3 if st == 'V' and d in mine
                and not (len(vseed) == 1 and '' not in vseed and mine[d]['vsanmed_jy'] in vseed and mine[d]['vsanity_x'] == vx)]
        vskip = [ev for ev in res0.get('fallbacks', []) if 'Stokes V sanity gate' in str(ev[3])]
        bad += [('V noise rule', vbad, vskip)] if (vbad or (st == 'V' and vskip)) else []
        ct0 = ST.medians_and_cards(os.path.join(r0['rd'], RR.FRAME_NOISE))
        check(f"B-02 step 3b ({st}): each night's frame noise recorded (admitted; appended, so judged with the base's population "
              f"plus itself; the frame's IMGRMS; V: the V noise rule's median and factor are the base's, the gate not skipped), and "
              f"the frame_noise content test passes on the engine's output (the base's frames, the image ledger){dev}", not bad and len(base_) > 10 and ct0[0], (bad, len(base_), ct0[2][:300]))
        # ---- step 3b: the elevation floor at the frame's mid-time, at the catalogue position (the check's function)
        flo = floor if floor is not None else float(CFG.catalog_conform.DEEP_ELEV_FLOOR_DEG)
        el = {key(r): RR.frame_elevation(LST, *sky(r), fh[r['date']])[0] for r in led0
              if r['veto_reason'] == 'elevation' or reach(r)}
        low = [key(r) for r in led0 if r['veto_reason'] == 'elevation']
        past = [key(r) for r in led0 if reach(r)]
        check(f"B-02 step 3b ({st}): every 'elevation' row lies below the floor ({flo:.2f} deg) at its frame's mid-time, every "
              f"row past it above ({len(low)} below, {len(past)} past){dev}", past and (low or floor is None)
              and all(el[k] < flo for k in low) and all(el[k] >= flo for k in past),
              ([(k, el[k]) for k in low if el[k] >= flo][:3], [(k, el[k]) for k in past if el[k] < flo][:3]))
        # ---- step 3b: every table verdict recomputed from the record (TBLNOISE), the frame (BMAJ) and the catalogue position
        tbr = {r['date']: float(r['tblnoise_jy']) for r in mine.values()}
        k_ = scale or 1.0
        tab = [r for r in led0 if r['veto_reason'] in ('table', 'row-line', '')]
        mism, psr, dist = [], set(), 0
        for r in tab:
            h = fh[r['date']]
            ra5, de5 = sky(r)
            c3, n3 = PCT.removals(st, SC, par, tbr[r['date']] * k_, float(h['BMAJ']), [ra5], [de5],
                                  elev=[RR.frame_band_elevation(LST, ra5, de5, h)],   # the row's own: the formula
                                  phase_centre=pc0, band_elev=[band_key(ra5, de5, h)])
            if psr_r is not None and pkey(r) == pkey(psr_r):
                continue                             # the forced decision (below)
            if bool(c3[0]) != (r['veto_reason'] == 'table'):
                mism.append((key(r), r['veto_reason'], n3[0][:120]))
            if RR.names_pulsar(n3[0]):
                psr.add((r['date'], r['pix_x'], r['pix_y'], int(bool(c3[0]))))
            # production's inputs: the epoch's own noise (I: the frame's rms; V: the median |peak / global S/N| over the
            # epoch's rows at the table), the I master's empirical beam (EBMAJ), the centroid, the mid-hour elevation
            if st == 'I':
                nzp = float(h['IMGRMS'])
            else:
                nzp = float(np.nanmedian([abs(float(x['peak_jy'])) / abs(float(x['global_snr'] or 1)) for x in tab
                                          if x['date'] == r['date']]))
            cp = PCT.removals(st, SC, par, nzp * k_, float(h['EBMAJ']), [float(r['ra'])], [float(r['dec'])],
                              elev=RR.mid_hour_elevations(LST, [float(r['ra'])], [float(r['dec'])]), phase_centre=pc0)[0][0]
            dist += bool(cp) != bool(c3[0])
        own = [r for r in tab if psr_r is None or pkey(r) != pkey(psr_r)]
        ncut = sum(r['veto_reason'] == 'table' for r in own)
        print(f'  (B-02 step 3b {st}: {len(own)} rows reached the table (the forced one aside), {ncut} cut; production\'s '
              f'inputs would decide {dist} of them otherwise)')
        check(f"B-02 step 3b ({st}): every table verdict recomputed from the record - S over its TBLNOISE (x the device's "
              f"{k_:g}), the distance in the frame's BMAJ from the catalogue position, the band table keyed by the formula "
              f"elevation at the frame mid-time - is the search's, with cuts and keeps among them ({len(own)} rows, {ncut} cut){dev}",
              own and not mism and (scale is None or len(own) < 6 or 0 < ncut < len(own)), mism[:4])
        # ---- step 3b: the pulsar decisions - exactly the forced one and any the recomputation names
        want_p = set(psr) | ({(*pkey(psr_r), 1)} if psr_r is not None else set())
        got_p = {(r['date'], r['pix_x'], r['pix_y'], int(r['cut'])) for r in r0[RR.TABLE_PULSAR] if r['stokes'] == st}
        tpp = os.path.join(r0['rd'], RR.TABLE_PULSAR)
        tpt = ST.named_and_ledgered(tpp) if os.path.exists(tpp) else (True, 0, 'none')
        forced_ok = psr_r is None or any(pkey(r) == pkey(psr_r) and r['veto_reason'] == 'table' for r in led0)
        check(f"B-02 step 3b ({st}): the table's pulsar decisions recorded are exactly those the recomputation names plus the "
              f"forced one ({len(want_p)}), each ledgered at its pixel, and pass their content test{dev}",
              got_p == want_p and tpt[0] and forced_ok,
              (sorted(want_p), sorted(got_p), tpt[2][:200], forced_ok))
        # ---- step 3b: against production's rules every changed row is a 3b rule's
        lo0 = {key(r): r for r in led0}
        cls_, odd = collections.Counter(), []
        for k in sorted(set(lpp) | set(lo0)):
            a, b = lpp.get(k), lo0.get(k)
            va, vb = (a or {}).get('veto_reason'), (b or {}).get('veto_reason')
            if a and b and va == vb:
                continue
            r = b or a
            h_ = fh[r['date']]
            zoff = SkyCoord(alt=90 * au.deg, az=0 * au.deg, frame=AltAz(obstime=SV.frame_mid_time(h_),
                                                                         location=SV.OVRO_LOC)).icrs.separation(zen0).deg
            near = st == 'V' and abs(RR.frame_elevation(LST, *sky(r), h_)[0] - mask_floor) <= zoff + 1.0
            if a and b and vb == 'elevation':
                cls_['elevation floor'] += 1
            elif a and b and ('table' in (va, vb) or 'row-line' in (va, vb)):
                cls_['table verdict (or the row line it moves)'] += 1
            elif near:
                cls_["V near the masks' floor (the mask now at the frame's zenith)"] += 1
            else:
                odd.append((k, va, vb))
        print(f'  (B-02 step 3b {st}: rows changed against production: {dict(cls_)}; unexplained {len(odd)})')
        check(f"B-02 step 3b ({st}): against production's rules every changed ledger row is a 3b rule's - the elevation floor, "
              f"a table verdict (and a row line it moves), a V detection within the frame's zenith offset (+1 deg) of the masks' "
              f"floor{dev}", not odd and (cls_ or (floor is None and scale is None)), odd[:5])
        # ---- step 3a (O1 against O): the target - a detection past the A-team veto and the floor in O (not the forced one)
        cand = sorted((r for r in led0 if reach(r) and (psr_r is None or pkey(r) != pkey(psr_r))),
                      key=lambda r: (r['final'] != '1', r['date']))
        # the track point: inside the band's radius at the target's catalogue position (its pixel's), outside it at the source
        # finder's centroid (the ledger's ra/dec) - a track tested at the centroid misses it (the first review's MAJOR)
        R_ = RR.jupiter_track_radius(SC)
        tgt = ra0 = de0 = None
        for r in cand:
            (px, py), (cx, cy) = sky(r), (float(r['ra']), float(r['dec']))
            ux, uy = ((px - cx + 180.0) % 360.0 - 180.0) * np.cos(np.radians(py)), py - cy
            dl = float(np.hypot(ux, uy))
            if dl < 2e-3:
                continue
            P = (px + ux / dl * (R_ - dl / 2) / np.cos(np.radians(py)), py + uy / dl * (R_ - dl / 2))
            if RR.jupiter_track_hit(px, py, SC, [(*P, 'x')]) and not RR.jupiter_track_hit(cx, cy, SC, [(*P, 'x')]):
                tgt, (ra0, de0) = r, (float(P[0]), float(P[1]))
                break
        if tgt is None:
            check(f"B-02 setup ({st}): a detection past the A-team veto whose pixel and centroid are 0.002 deg apart or more{dev}",
                  False, [(r['date'], r['ra'], r['dec'], sky(r)) for r in cand[:5]])
            continue
        xn = psr_r['date'] if psr_r is not None else None   # the daytime frame: another night's, not the forced decision's
        dn = next((d for d in b3 if d != tgt['date'] and d != xn), None) or next(d for d in b3 if d != tgt['date'])
        # a second point on a row an earlier gate removed, far from the first: the row keeps its reason (the track's place)
        erow = next((r for r in led0 if r['veto_reason'] == early[st]
                     and r['date'] != dn and RR.jupiter_track_hit(*sky(r), SC, [(ra0, de0, 'x')]) is None
                     and RR.jupiter_track_hit(ra0, de0, SC, [(*sky(r), 'x')]) is None), None)
        pts = [(ra0, de0, night)] + ([(*sky(erow), night2)] if erow else [])
        reso, logo, ro = b02_run(f'attempt_b02_{st}_once', st, 'once-in-search',
                                 {'day': [[st, dn]], 'track': [list(x) for x in pts], **devs}, oj)
        lp = {key(r): r for r in led0}
        lo = {key(r): r for r in ro['v_deep_ledger.csv'] if r['stokes'] == st}
        ip = {r['date']: r for r in r0['v_deep_images.csv'] if r['stokes'] == st}
        io = {r['date']: r for r in ro['v_deep_images.csv'] if r['stokes'] == st}
        zeros = ('0', '0', '', '', '0', '0') if st == 'I' else ('0',) * 6
        check(f"B-02 step 3a ({st}): the frame the daytime gate refuses is not searched (its image row of zeros, no ledger row, "
              f"one row in refusals/<cell>_daytime_excluded.csv); without the refusal it is{dev}",
              reso['ok'] and any(k[0] == dn for k in lp) and not any(k[0] == dn for k in lo) and dn in io
              and tuple(io[dn][c] for c in cols) == zeros and len(ro['day']) == 1
              and ro['day'][0].startswith(f'{LST},{SC},{dn},{st},') and not r0['day'] and not rp['day'],
              (reso.get('error'), dn, io.get(dn), ro['day'], r0['day'], logo[-300:]))
        # the track: every detection past the A-team veto and the floor within the band's radius of a point (at its catalogue
        # position), of any night searched in both, vetoed, naming the first point's night; the row an earlier gate removed keeps it
        hit = {k: RR.jupiter_track_hit(*sky(r), SC, pts) for k, r in lp.items()}
        want_v = {k for k, r in lp.items() if k[0] != dn and reach(r) and hit[k]}
        got_v = {k for k, r in lo.items() if r['veto_reason'].startswith('jupiter-track')}
        ok_v = bool(want_v) and want_v == got_v and all(
            lo[k]['veto_reason'] == f'jupiter-track:{hit[k]}' and lo[k]['final'] == '0' for k in got_v)
        ek = key(erow) if erow else None
        check(f"B-02 step 3a ({st}): a track point on a row an earlier gate removed ({early[st]}) leaves its reason - the track "
              f"sits after that gate{dev}", erow is not None and lo.get(ek, {}).get('veto_reason') == early[st],
              (ek, lo.get(ek, {}).get('veto_reason') if ek else None))
        check(f"B-02 step 3a ({st}): the track point sits inside the radius at the target's catalogue position and outside it at "
              f"its centroid, and the target is vetoed - the track is tested at the catalogue position{dev}",
              key(tgt) in got_v, (key(tgt), lo.get(key(tgt), {}).get('veto_reason')))
        # the hooks: none under production; once each under once-in-search, on what the search reads
        cp, co = resp.get('b02_calls', {}), reso.get('b02_calls', {})
        want_fr = sorted([[st, LST, SC, d], os.path.join(cdir, 'subtracted', f'{d}_{st}_sub_{SC}.fits')] for d in b3)
        dcall = (co.get('daytime_frames') or [{}])[0]
        jcall = (co.get('jupiter_track') or [{}])[0]
        check(f"B-02 ({st}): under 'production' the search calls neither rule; under 'once-in-search' the daytime gate once, on "
              f"the Stage-1 products of the searched Stokes and nights (the real rule on them: all dark), the track once, on the "
              f"cell's weights.csv (the real track: every co-added night placed){dev}",
              cp == {'daytime_frames': [], 'jupiter_track': []} and len(co.get('daytime_frames', [])) == 1
              and len(co.get('jupiter_track', [])) == 1 and dcall.get('frames') == want_fr and dcall.get('real') == []
              and all(os.path.exists(x[1]) for x in want_fr)
              and jcall.get('weights') == os.path.join(cdir, 'coadd_final', 'weights.csv') and jcall.get('n_real', 0) > 0
              and jcall.get('skipped') == [], (cp, dcall, jcall))
        # the refused frame still archived; the search step's content tests on the once-in-search outputs (its verify)
        arch = frame_path(ro['att'], st, dn)
        rdo = ro['rd']
        ct = [ST.complete(os.path.join(rdo, 'v_deep_ledger.csv'), stokes=st, cell=CELL, tier='deep'),
              ST.parses(os.path.join(rdo, 'refusals', f'{CELL}_daytime_excluded.csv')),
              ST.one_row_per_searched_epoch(os.path.join(rdo, 'v_deep_images.csv'), stokes=st, cell=CELL, tier='deep'),
              ST.medians_and_cards(os.path.join(rdo, RR.FRAME_NOISE))]
        check(f"B-02 step 3a ({st}): the refused frame is still archived, and the search step's content tests pass on the "
              f"'once-in-search' outputs (gate ledger, the daytime refusal record, image ledger, frame noise){dev}",
              os.path.exists(arch) and all(t_[0] for t_ in ct), (os.path.exists(arch), [t_[2][:300] for t_ in ct]))
        # every other ledger and image row of the nights searched in both is O's, but for the counts of the vetoed: a gated V
        # row's n_v_epoch counts what its epoch's gates kept (an A-team veto's rule), the image row's n_final what the night
        # kept to its end (V: after the gates - every vetoed row; I: the finals)
        nv = collections.Counter(k[0] for k in got_v)
        nf = collections.Counter(k[0] for k in got_v if st == 'V' or lp[k]['final'] == '1')
        diff = []
        for k, r in lp.items():
            if k[0] == dn or k in got_v:
                continue
            exp = dict(r)
            if st == 'V' and r['n_v_epoch'] not in ('', None):
                exp['n_v_epoch'] = str(int(r['n_v_epoch']) - nv[k[0]])
            if lo.get(k) != exp:
                diff.append((k, {c: (exp[c], lo[k][c]) for c in exp if exp[c] != lo[k][c]} if k in lo else 'missing'))
        extra = [k for k in lo if k not in lp]
        idiff = []
        for d, r in ip.items():
            if d == dn:
                continue
            exp = dict(r)
            if r['n_final'] not in ('', None):
                exp['n_final'] = str(int(r['n_final']) - nf[d])
            if io.get(d) != exp:
                idiff.append((d, exp, io.get(d)))
        check(f"B-02 step 3a ({st}): the track vetoes every detection past the A-team veto and the floor within the band's "
              f"radius of its point, 'jupiter-track:<night>' (final 0); every other ledger and image row is the run's without "
              f"the 3a inputs (their counts less the vetoed){dev}", ok_v and not diff and not extra and not idiff,
              (tgt['date'], tgt['veto_reason'] or 'final', sorted(want_v), sorted(got_v), diff[:3], extra[:3], idiff[:2]))
        check(f"B-02 ({st}): the search's log names the daytime refusal in the run given one only",
              'DAYTIME GATE (B-02)' in logo and 'DAYTIME GATE' not in logp and 'DAYTIME GATE' not in log0,
              (logo[-300:], logp[-300:]))
    os.environ.update(p3)
    # the B-30 site: a co-added night the track cannot place refuses the search under the ruled policy, naming the site
    ress, logs, _rs = b02_run('attempt_b02_track_skip', 'I', 'once-in-search',
                              {'day': [], 'track': [], 'skip': ['2024-12-25 (test: no position)']}, False)
    check("B-02 step 3a: a co-added night the Jupiter track cannot place refuses the search (B-30, ruled 'refuse'), naming "
          "fallbacks.SEARCH_JUPITER_TRACK_FALLBACK and the night", not ress['ok']
          and 'SEARCH_JUPITER_TRACK_FALLBACK' in ress.get('error', '') and '2024-12-25' in ress.get('error', ''),
          (ress.get('error'), logs[-300:]))


def sha1_data(path):
    """sha1 of a FITS file's primary data section."""
    from astropy.io import fits
    import hashlib
    with fits.open(path, memmap=False) as h:
        return hashlib.sha1(np.ascontiguousarray(h[0].data).tobytes()).hexdigest()


def main(argv):
    shutil.rmtree(T, ignore_errors=True)
    os.makedirs(T)
    try:
        test_policy()
        cd = _cell(os.path.join(T, 'unit'))
        test_nights(cd)
        test_unreadable_and_same_state(cd)
        test_unit_outputs()
        test_b02_units()
        test_b02_3b_units()
        test_values()
        test_residuals_and_stacks()
        test_engine_source()
        if '--quick' not in argv:
            test_end_to_end()
    finally:
        if not os.environ.get('EXOPIPE3_TEST_KEEP'):
            shutil.rmtree(T, ignore_errors=True)
    print(f'{N[0] - len(FAILS)} of {N[0]} checks passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
