"""The Sun limits hold in Phase 3 in every band (Gregg 2026-12-27: -12 deg while the Sun rises, -18 deg while it sets).

  1. the two numbers stand in one place, exopipe/common/sun_limits.py: every other place takes them from there;
  2. its function: a 10-second image at the middle of its integration, a longer one over its interval; entirely and partly outside;
     an image of which only a part lies outside, by one configuration value;
  3. every gate refuses a twilight image of a band without a row in the solar audit: the search's daytime gate, a co-add's
     members, a night admitted into an installed cell, the 10-minute stacks, the 10-second and 1-minute searches, the 10-minute
     conformance and the forced photometry; the audit's own refusals and the daytime refusals keep their words;
  4. a Master already built keeps its nights: the content test of its members names none for this reason;
  5. on the cluster only: the snapshot search in production (clv15) - whether it has the change yet is printed, not tested.

Data-free but for 5. The twilight of the examples: 2025-01-10, on which the Sun passes -12 deg (rising) at 14:06 UTC and
-18 deg (setting) at 02:28 UTC. Run: python tests/test_sun_limits.py"""
import ast
import contextlib
import datetime
import importlib.util
import io
import os
import sys
import tempfile
import textwrap
import time
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import numpy as np                                                                   # noqa: E402
from astropy.time import Time                                                        # noqa: E402

from exopipe.common import sun_limits as SL                                          # noqa: E402
from exopipe.phase3.config import CFG                                                # noqa: E402
from exopipe.phase3.core.record import Refusal                                       # noqa: E402

DAY = '2025-01-10'
DARK, EDGE, LATE = ('08:00:00', '08:59:20'), ('13:30:00', '14:29:20'), ('14:15:00', '14:55:00')     # UTC; hour images: inside the
#                                                              limits, the last 24 minutes outside, entirely outside
MORNING_CUT, EVENING_CUT = f'{DAY}T14:06:00', f'{DAY}T02:28:00'
CLV15 = '/lustre/gh/main/clv15/phase3_snapshot_search.py'
N, FAILS = [0], []


def check(name, ok, detail=''):
    N[0] += 1
    print(f'{"PASS" if ok else "FAIL"}  {name}' + (f'  ({str(detail)[:900]})' if not ok else ''))
    if not ok:
        FAILS.append(name)


def at(t):
    """The UTC times (DATE-OBS, DATE-END) of an image of the example day, for the two clock times of ``t``."""
    return f'{DAY}T{t[0]}', f'{DAY}T{t[1]}'


def words(t, partly='refuse'):
    return SL.refusals([at(t)[0]], [at(t)[1]], partly)[0]


def raises(what, fn, *a):
    try:
        fn(*a)
    except what as e:
        return str(e)
    return ''


def image(path, t):
    """A FITS file whose header holds the times ``t`` of the example day."""
    from astropy.io import fits
    fits.PrimaryHDU(header=fits.Header(list(zip(('DATE-OBS', 'DATE-END'), at(t))))).writeto(path)
    return path


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@contextlib.contextmanager
def setting(obj, **new):
    old = {k: getattr(obj, k) for k in new}
    try:
        for k, v in new.items():
            setattr(obj, k, v)
        yield
    finally:
        for k, v in old.items():
            setattr(obj, k, v)


def test_one_place():
    from exopipe.common import phase2_config, pipeline_config
    check('the limits: -12 deg while the Sun rises, -18 deg while it sets', (SL.RISING_MAX_DEG, SL.SETTING_MAX_DEG) == (-12.0, -18.0))
    c, p = CFG.catalog_conform, CFG.photometry_measure
    check('the configuration takes them from the one place, and names the ruling', (c.TWILIGHT_RISING_DEG, c.TWILIGHT_SETTING_DEG) == (-12.0, -18.0)
          and p.TWILIGHT_SUN_DEG['deep'] == {'rising': -12.0, 'setting': -18.0}
          and all('R-GREGG-20261227-PHASE-3-SUN-LIMITS-BACK-TO-MINUS-12-MINUS-18' in ' '.join(CFG.ruled(k)) for k in (
              'catalog_conform.TWILIGHT_RISING_DEG', 'catalog_conform.TWILIGHT_SETTING_DEG', 'photometry_measure.TWILIGHT_SUN_DEG')))
    # no other module writes the pair: an assignment or an argument -12 / -18 whose statement speaks of the Sun
    found = []
    for top, dirs, files in os.walk(os.path.join(REPO, 'exopipe')):
        dirs[:] = [d for d in dirs if d != '__pycache__']
        for f in sorted(files):
            q = os.path.join(top, f)
            if not f.endswith('.py') or os.path.samefile(q, SL.__file__):
                continue
            with open(q, encoding='utf-8') as g:
                src = g.read()
            if '-12' not in src and '-18' not in src:
                continue
            for n in ast.walk(ast.parse(src)):
                if isinstance(n, (ast.Assign, ast.Compare, ast.Call)) and any(
                        isinstance(x, ast.UnaryOp) and isinstance(x.op, ast.USub) and isinstance(x.operand, ast.Constant)
                        and x.operand.value in (12, 18) for x in ast.walk(n)):
                    text = ast.get_source_segment(src, n) or ''
                    if any(w in text.lower() for w in ('sun', 'twilight', 'solar', 'rising')):
                        found.append((os.path.relpath(q, REPO), text[:60]))
    # the one left describes the audit file's own classes for its builder: it refuses nothing
    check('no other module of the package holds the two numbers', {f for f, _ in found} == {'exopipe/phase3/config/steps/status.py'}, found)
    check('the site is the pipeline\'s, the integration its own', SL.site() == pipeline_config.OVRO_LOC
          and abs(phase2_config.LWA_DT - SL.INTEGRATION_S) < 1e-3)


def test_function():
    def shifted(cut, minutes):
        return Time([(datetime.datetime.fromisoformat(cut) + datetime.timedelta(minutes=m)).isoformat() for m in minutes], scale='utc')
    a, up = SL.sun(shifted(MORNING_CUT, (-4, 4)))
    check('morning: the Sun rises through -12 deg at 14:06 UTC', up.all() and a[0] < -12 < a[1] and list(SL.outside(a, up)) == [False, True], a)
    a, up = SL.sun(shifted(EVENING_CUT, (-4, 4)))
    check('evening: it sets through -18 deg at 02:28 UTC', not up.any() and a[0] > -18 > a[1] and list(SL.outside(a, up)) == [True, False], a)
    check('at the limit itself an image is inside', list(SL.outside([-12.0, -18.0, -18.0], [True, False, True])) == [False] * 3
          and list(SL.outside([-11.99, -17.99, -12.0], [True, False, False])) == [True] * 3)
    check('an altitude that is no number is never taken for one inside', list(SL.outside([float('nan')] * 2, [True, False])) == [True] * 2)
    check('an hour inside the limits: no words', words(DARK) == '' == words(DARK, 'admit'))
    w = words(LATE)
    check('an hour entirely outside: refused under both values of the key, in words that name the limits', w == words(LATE, 'admit')
          and w.startswith('twilight: Sun -') and ', the whole image above the limits of -12 deg rising and -18 deg setting' in w
          and SL.rule(w) == SL.RULE, w)
    w = words(EDGE)
    check("an hour partly outside: 'refuse' refuses it under the rule's own name, 'admit' admits it", ', a part of the hour above' in w
          and SL.rule(w) == SL.RULE_PART != SL.RULE and words(EDGE, 'admit') == '', w)
    w = words(('02:25:00', '03:24:20'))
    check('... also when only its first three minutes are outside, in the evening', ', a part of the hour above' in w and SL.rule(w) == SL.RULE_PART, w)
    w = words(('14:00:00', '14:10:00'))
    check('a 10-minute window partly outside: the same; one entirely outside is refused under both values', ', a part of the window above' in w
          and words(('14:00:00', '14:10:00'), 'admit') == '' and SL.rule(w) == SL.RULE_PART and words(('14:10:00', '14:20:00'), 'admit') != '', w)
    # Phase 1 judges a set at its start: the last integration of a night's last hour may end after the limit
    cut = Time(MORNING_CUT, scale='utc').unix
    t = np.arange(cut - 120, cut + 120, 1.0)
    alt, up = SL.sun(Time(t, format='unix'))
    first = t[SL.outside(alt, up)][0]                          # the first second outside
    ends = [Time(first + dt, format='unix').utc.isot for dt in (0.9 * SL.INTEGRATION_S, 2.0 * SL.INTEGRATION_S)]
    start = Time(first - 3000, format='unix').utc.isot
    check('one integration beyond the limit at an end is Phase 1\'s own, two are not', [bool(x) for x in SL.refusals([start] * 2, ends, 'refuse')]
          == [False, True], ends)
    ten = [Time(first + dt, format='unix').utc.isot for dt in (-6.0, 4.1, -4.0, 6.1)]
    check('a 10-second image is judged at the middle of its integration', [bool(x) for x in SL.refusals(ten[::2], ten[1::2], 'refuse')]
          == [False, True], ten)
    check('no image, no words', SL.refusals([], [], 'refuse') == [])
    check('another answer than the two, or an image that ends before it starts, refuses', 'is not one of' in raises(ValueError, words, DARK, 'maybe')
          and 'ends before it starts' in raises(ValueError, words, DARK[::-1]))
    check('words of another rule are not this one\'s', SL.rule('twilight in a solar-audit QUARANTINE band: Sun to -3.0 deg') is None
          and SL.rule('') is None)


def test_ruling():
    c = CFG.catalog_conform
    check('images partly outside stay (Gregg 2026-12-30): one key, changed only by a commit', c.SUN_PARTLY_OUTSIDE == 'admit'
          and 'SUN_PARTLY_OUTSIDE' in c.PROTECTED_KEYS and CFG.ruled('catalog_conform.SUN_PARTLY_OUTSIDE')[0].startswith('R-GREGG-20261230-'))


def test_phase1():
    """The plan of a new night uses the same function: its sets stop where Phase 3's images do."""
    from exopipe.phase1 import night_plan
    d = datetime.datetime.fromisoformat(MORNING_CUT)
    got = night_plan.sun_ok([d + datetime.timedelta(minutes=m) for m in (-4, 4)])
    check('Phase 1: a set that starts 4 minutes before the limit is taken, one 4 minutes after it is not', list(got) == [True, False], got)


def test_search_gate():
    from exopipe.phase3.lib.search import removal_rules as R
    t = {('I', '14h', '55MHz', 'dark'): at(DARK), ('I', '14h', '55MHz', 'edge'): at(EDGE), ('V', '14h', '82MHz', 'late'): at(LATE),
         ('I', '14h', '23MHz', 'late'): at(LATE), ('I', '14h', 'Red', 'late'): at(LATE), ('I', '14h', '55MHz', 'day'): at(('14:30:00', '15:29:20'))}
    quar = {('14h', 'late'): {'23'}}
    with setting(CFG.catalog_conform, SUN_PARTLY_OUTSIDE='refuse'):
        got = {(k[2], k[3]): v for k, v in R.daytime_verdicts(t, quar).items()}
    check('search and catalogs: twilight refused in a band the audit has no row for; dark admitted', got['55MHz', 'dark'] == ''
          and got['55MHz', 'edge'] == words(EDGE) and got['82MHz', 'late'] == words(LATE) != '', got)
    check('... the audit\'s refusals and the Sun above the horizon keep their words', all(got[b, 'late'].startswith(
        'twilight in a solar-audit QUARANTINE band: ') for b in ('23MHz', 'Red')) and got['55MHz', 'day'].startswith('daytime: '), got)
    got = {(k[2], k[3]): v for k, v in R.daytime_verdicts(t, quar).items()}
    check("... the key's value admits the hour partly outside, and nothing else", got['55MHz', 'edge'] == ''
          and got['82MHz', 'late'] == words(LATE) and got['23MHz', 'late'], got)


def test_masters(tmp):
    """The members of a co-add, and the content test of a co-add already built."""
    from exopipe.phase3.lib.masters import admit as AD, coadd, membership as MB
    im = {k: image(os.path.join(tmp, f'{k}.fits'), t) for k, t in (('dark', DARK), ('edge', EDGE), ('late', LATE))}
    check('Masters: an image within the limits passes, one partly or entirely outside is named', [bool(AD.sun_refusal(im[k])) for k in ('dark', 'edge', 'late')]
          == [False, True, True] and AD.sun_refusal(im['late']) == words(LATE))
    bad = os.path.join(tmp, 'bad.fits')
    with open(bad, 'w') as f:
        f.write('x')
    check('Masters: an image without readable times is never admitted', 'the Sun limits cannot be applied, REFUSING' in raises(RuntimeError, AD.sun_refusal, bad))
    # a night to add to an installed cell; every other rule of admission passes here
    from exopipe.phase3.lib.masters import deep_stages
    days = dict(dark='2025-02-01', edge='2025-02-02', late='2025-02-03')
    with setting(AD, build_record=lambda c: None, build_time=lambda c: ('w', 0.0), seen_nights=lambda c: {}, admitted_nights=lambda c: set(),
                 science_dirs_before=lambda *a, **k: []), setting(deep_stages, _freq=lambda s: s), \
            setting(coadd, wideband_admission_findings=lambda *a: []), setting(CFG.paths, PHASE2_ROOT=tmp):
        take, why = AD.nights_to_admit('14h', '55MHz', '/x', [(d, f'/x/{d}', im[k]) for k, d in days.items()],
                                       types.SimpleNamespace(is_excluded=lambda *a: False), coadd)
    check('a night added to an installed cell: the one within the limits, the others with their words', [t[0] for t in take] == [days['dark']]
          and why == {days['edge']: words(EDGE), days['late']: words(LATE)}, (take, why))
    # the co-add's final stage: its block, run from its source with the night's names
    with open(coadd.__file__) as f:
        src = f.read()
    a = src.index('    # THE SUN LIMITS (Gregg 2026-12-27)')
    block = textwrap.dedent(src[a:src.index('    # NAMED OUT-OF-MASTER NIGHTS', a)])
    ns = dict(dates=[('d1', None, im['dark']), ('d2', None, im['edge']), ('d3', None, im['late']), ('d4', None, bad)],
              good_dates_deep={'d1', 'd2', 'd3'}, lst='14h', fl='55MHz', _MBs=MB)              # (d4: refused before, never asked)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(block, ns)
    check('a co-add takes no night outside the limits, in a band without audit rows, and says so', ns['good_dates_deep'] == {'d1'}
          and out.getvalue().count('SUN LIMITS - night d') == 2, (ns['good_dates_deep'], out.getvalue()))
    body = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'run_final_lst_freq')
    lines = [i for i, x in enumerate(src.splitlines(), 1) if '# THE SUN LIMITS (Gregg 2026-12-27)' in x]
    check('... in the final stage, once', len(lines) == 1 and body.lineno < lines[0] < body.end_lineno, lines)
    calls = [n.func.attr for n in ast.walk(body) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
    check('... whose own content test of the membership does not refuse the co-add for it', calls.count('left_out_for_sun') == calls.count('verify') == 1, calls)
    # verify: the cell's record is a file; every other membership rule passes here
    cell = os.path.join(tmp, '14h_55MHz')
    os.makedirs(os.path.join(cell, 'coadd_final'))
    nights = dict(dark='2025-01-01', edge='2025-01-02', late='2025-01-03', gone='2025-01-04')      # (gone: its image was deleted)

    def verify(*members):
        with open(os.path.join(cell, 'coadd_final', 'weights.csv'), 'w') as f:
            f.write('date,in_master,qa3_scale,qa3_guard,sci_dir\n' + ''.join(f'{d},{int(k in members)},1.0,,{k}\n' for k, d in nights.items()))
        with setting(MB, stage2_record=lambda c: dict(outlier=dict.fromkeys(nights.values(), False), source='', disagree=[], problem=None),
                     solar_quarantined=lambda *a: False, named_out_of_master=lambda *a: ''), \
             setting(coadd, wideband_admission_findings=lambda *a: [], find_subband_alignment_image=lambda sd, f: im.get(sd)):
            v, rep = AD.verify(cell, exclusions=set())
            final = AD.left_out_for_sun(cell, MB.verify(cell, exclusions=set()))[0]        # what the co-add's final stage asks
            check('... the final stage reads the content test the same way', final == v, (final, v))
            check('... and each night left out for the Sun is reported', len(rep) == sum(k in ('edge', 'late') and k not in members for k in nights), rep)
            return v
    got = verify(*nights)
    check('a Master already built keeps its nights outside the limits: its content test passes', got == [], got)
    got = verify('dark', 'gone')
    check('one built since leaves them out: its content test passes too', got == [], got)
    got = verify()
    check('a good night left out, and one whose image is gone, are still named', [x.split(':')[0] for x in got] == ['14h 55MHz 2025-01-01', '14h 55MHz 2025-01-04']
          and all('LEFT OUT' in x for x in got), got)


def test_stacks():
    """The 10-minute stacks: images outside the limits are not counted, and the stacker must refuse them itself."""
    from exopipe.phase3.lib.masters import tier_sublst as TS
    cut = Time(MORNING_CUT, scale='utc').unix
    mids = cut + np.arange(-300, 300, SL.INTEGRATION_S)
    want = ~SL.outside(*SL.sun(Time(mids, format='unix')))
    got = TS.dark_frames(mids, want, 'x')
    check('10-minute stacks: the images within the limits', 25 < want.sum() < 35 and (got == want).all(), (want.sum(), len(want)))
    one = want.copy()
    one[int(want.sum())] = True
    check('... one image that the stacker\'s rule judges the other way is Phase 1\'s own margin: left out of the count', (TS.dark_frames(mids, one, 'x') == want).all())
    why = raises(Refusal, TS.dark_frames, mids, np.ones(len(mids), bool), '14h_2025-01-10 55MHz')
    check('... a stacker that would take the others is refused, by the name of its rule', f'admits {int((~want).sum())} 10-second images' in why
          and 'night_verdict' in why and why.startswith('14h_2025-01-10 55MHz: '), why)
    none = want & (np.arange(len(want)) % 2 == 0)
    check('... what the stacker\'s rule refuses stays refused', (TS.dark_frames(mids, none, 'x') == none).all())
    # the plan of the stacks counts through it: its lines, run from their source on the images' times
    with open(TS.__file__) as f:
        src = f.read()
    a = src.index('        dark = np.array([night_verdict(')
    block = textwrap.dedent(src[a:src.index('\n\n', a)]).replace('return ', 'n = ')
    ns = dict(vars(TS), np=np, _time=time, tk=list(mids), ts=list(mids), lst='14h', night=DAY, sb='55MHz', c='14h_2025-01-10', blank=want & False,
              beam_bad=want & False, night_verdict=lambda *a: '')
    why = raises(Refusal, exec, block, ns)
    check('... the plan of the stacks asks it', 'night_verdict' in why and why.startswith('14h_2025-01-10 55MHz: '), why)
    late = {time.strftime('%Y%m%d_%H%M%S', time.gmtime(int(m))) for m in mids[~want][1:]}         # (one image: Phase 1's own margin)
    exec(block, dict(ns, night_verdict=lambda t, *a: 'late' if t in late else ''), out := {})
    check('... and counts the images within the limits', out.get('n') == (int(want.sum()), len(want)), out)


def snapshot_search(path, audit, name):
    """The snapshot search's module from its file, with the solar audit ``audit``."""
    here = os.path.dirname(path)
    sys.path.insert(0, here)
    try:
        m = module(path, name)
    finally:
        sys.path.remove(here)
    m.SOLAR_AUDIT = audit
    return m


FRAMES = [('20250110_080000', '55MHz', ''), ('20250110_142000', '55MHz', 'twilight'), ('20250110_142000', '27MHz', 'twilight'),
          ('20250110_142000', '23MHz', 'twilight-flagged'), ('20250110_142000', 'Red', 'twilight-flagged'), ('20250110_142000', 'Blue', 'twilight'),
          ('20250110_153000', '55MHz', 'sun-up'), ('20250110_140300', '55MHz', ''), ('20250110_022400', '55MHz', 'twilight'),
          ('20250110_023200', '55MHz', '')]


def test_snapshots(tmp):
    audit = os.path.join(tmp, 'audit.csv')
    with open(audit, 'w') as f:
        f.write('lst,date,subband,verdict\n14h,2025-01-10,23MHz,QUARANTINE\n14h,2025-01-10,27MHz,suspect\n')
    SS = snapshot_search(os.path.join(REPO, 'exopipe/phase3/lib/snapshot_engine/phase3_snapshot_search.py'), audit, 'v2_snapshot_search')
    got = [SS.night_verdict(ts, '14h', DAY, sb) for ts, sb, _ in FRAMES]
    check('10-second and 1-minute searches: twilight refused in every band, the audit\'s word kept where it flags', got == [v for _, _, v in FRAMES],
          [(f, g) for f, g in zip(FRAMES, got) if f[2] != g])
    m = SS.night_refused_mask([{'ts': ts} for ts, _, _ in FRAMES], '14h', DAY, '55MHz')
    check('... and leave the frames of a band without audit rows', list(m) == [ts not in ('20250110_080000', '20250110_140300', '20250110_023200')
                                                                             for ts, _, _ in FRAMES], m)
    check('... with the numbers of the one place', (SS.TWILIGHT_MORNING_DEG, SS.TWILIGHT_EVENING_DEG) == (SL.RISING_MAX_DEG, SL.SETTING_MAX_DEG))
    rec = SS.night_refusal_record(['20250110_142000', '20250110_143000'], '14h', DAY, '55MHz', 'I', 'snapshot')
    check('... a band refused whole leaves its record, the audit without a row', rec and rec['verdict_counts'] == {'twilight': 2}
          and 'refused in every band' in rec['rule'], rec)
    if not os.path.isfile(CLV15):
        print("SKIP  production's snapshot search is not on this machine")
        return
    P = snapshot_search(CLV15, audit, 'clv15_snapshot_search')
    check("production's snapshot search has the same two numbers", (P.TWILIGHT_MORNING_DEG, P.TWILIGHT_EVENING_DEG) == (SL.RISING_MAX_DEG, SL.SETTING_MAX_DEG))
    off = [f[:2] for f, g in zip(FRAMES, [P.night_verdict(ts, '14h', DAY, sb) for ts, sb, _ in FRAMES]) if f[2] != g]
    print(f"NOTE  production's snapshot search ({CLV15}) " + (f'does not have the change yet: it admits {off}' if off else 'has the change'))


def test_conformance_hook():
    CN = module(os.path.join(REPO, 'exopipe/phase3/lib/catalog/wraps/conform_noise.py'), 'conform_noise_of_the_test')
    w = {'dark': ('08:00:00', '08:10:00'), 'edge': ('14:00:00', '14:10:00'), 'late': ('14:15:00', '14:25:00'), 'day': ('16:00:00', '16:10:00')}
    old = os.environ.get('P3_CADENCE')
    try:
        for cadence, want in (('10min', ['', '', words(w['late']), 'daytime: x']), ('deep', ['', '', '', 'daytime: x'])):
            os.environ['P3_CADENCE'] = cadence
            day = dict(dark='', edge='', late='', day='daytime: x')
            with contextlib.redirect_stdout(io.StringIO()):
                CN.Hook.sun_limits(None, day, {k: at(t) for k, t in w.items()})
            check(f'10-minute conformance: a window outside is refused, one partly outside stays, a refused one keeps its words ({cadence} cadence)',
                  list(day.values()) == want and CN.PARTLY_OUTSIDE == CFG.catalog_conform.SUN_PARTLY_OUTSIDE, day)
    finally:
        os.environ.pop('P3_CADENCE')
        if old is not None:
            os.environ['P3_CADENCE'] = old


def test_photometry():
    import re
    W = module(os.path.join(REPO, 'exopipe/phase3/lib/photometry/wraps/deep_phot_elevation.py'), 'deep_phot_elevation_of_the_test')
    f, g = W.sun_limits('refuse'), W.sun_limits('admit')
    check('forced photometry: the words of the one function, for both answers', f(*at(DARK)) == '' and f(*at(LATE)) == g(*at(LATE)) == words(LATE)
          and f(*at(EDGE)) == words(EDGE) and g(*at(EDGE)) == '')
    check('... another answer refuses', 'is not one of' in raises(W.Refused, W.sun_limits, 'maybe'))
    pats = CFG.photometry_measure.ADMISSION_REASONS['deep']
    check('... and the frame list\'s content test knows them', all(sum(bool(re.search(p, w)) for p in pats) == 1 for w in (words(LATE), words(EDGE))))


def main():
    with tempfile.TemporaryDirectory(prefix='sunlim_') as tmp:
        test_one_place()
        test_function()
        test_ruling()
        test_phase1()
        test_search_gate()
        test_masters(tmp)
        test_stacks()
        test_snapshots(tmp)
        test_conformance_hook()
        test_photometry()
    print(f'{N[0] - len(FAILS)} of {N[0]} checks passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
