"""The beam gate's frozen population (lib/search/gate_population.py; R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS (2)).

Checks: the record's rows and reader (one content per cell and gate; a thin cell is the recorded outcome 'below-minimum', told
apart from no record); frozen_beam refuses a missing record, another factor or minimum, a base searched with the gate off, an
inconsistent row and a population holding a night excluded now; the engine reads the record on the append path only and
writes it on the whole-cell path only, its whole-cell gate lines unchanged. On a fixed copy of one real attempt's records
(10h Blue Stokes I, tests/fixtures/gate_population_10h_Blue_I.json; no data read): the backfill reconstructs the attempt's
population and reproduces its beam refusals; the per-hour verdict of every night the whole-cell search judged equals that
search's verdict; the median equals the engine's own expression over the same areas; the content test passes the row and
fails a tampered one; a tampered refusal record makes the backfill refuse; with nights admitted now, the reading the records
support is returned, a night the attempt never searched is named and left out, and a reading that cannot be tested refuses.
One check on live data (read only, skipped where the archive is absent): the published attempt still gives the copy's row.
Run: python tests/test_search_gate_population.py
"""
import csv
import json
import os
import shutil
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
if os.path.exists('/lustre/gh/main/exopipe_ops/exopipe3_site.py'):       # the live check's paths; the rest runs without it
    os.environ.setdefault('EXOPIPE3_SITE', '/lustre/gh/main/exopipe_ops/exopipe3_site.py')

from exopipe.phase3.config import CFG                               # noqa: E402
from exopipe.phase3.lib.search import gate_population as GP         # noqa: E402

T = '/tmp/exopipe3_tests_gate_population'
FAILS, N = [], [0]
FIXTURE = os.path.join(REPO, 'tests', 'fixtures', 'gate_population_10h_Blue_I.json')
LST, SCOPE, STOKES = '10h', 'Blue', 'I'
CELL = f'{LST}_{SCOPE}'
FACTOR, MIN_NIGHTS = float(CFG.search_detect.BEAM_GATE_RATIO), int(CFG.search_detect.BEAM_GATE_MIN_NIGHTS)


def check(name, ok, detail=''):
    N[0] += 1
    print(('PASS  ' if ok else 'FAIL  ') + name + ('' if ok else f'  ({detail})'))
    if not ok:
        FAILS.append(name)


def _refuses(f):
    try:
        f()
        return 'no refusal'
    except RuntimeError as e:
        return str(e)


def test_record_and_reader():
    d = os.path.join(T, 'unit')
    os.makedirs(d)
    no = lambda _n: False
    miss = _refuses(lambda: GP.frozen_beam(d, '10h', 'Blue', 1.5, 5, no))
    nights = [f'2025-01-{i:02d}' for i in range(1, 8)]
    GP.append(d, [GP.row('10h', 'Blue', 'beam', nights, 0.25, 1.5, 5, 'applied', 'search', '20261101T000000')])
    GP.append(d, [GP.row('10h', 'Green', 'beam', nights[:3], None, 1.5, 5, 'below-minimum', 'search', '20261101T000000')])
    GP.append(d, [GP.row('10h', 'Red', 'beam', [], None, 1.5, 5, 'off', 'search', '20261101T000000')])
    fz = GP.frozen_beam(d, '10h', 'Blue', 1.5, 5, no)
    thin = GP.frozen_beam(d, '10h', 'Green', 1.5, 5, no)
    check('the record round-trips the median exactly; a thin cell reads as the recorded outcome below-minimum (n 3), a missing '
          'record refuses naming the backfill', fz['median'] == 0.25 and fz['n'] == 7 and fz['nights'] == nights
          and thin['outcome'] == 'below-minimum' and thin['n'] == 3 and thin['median'] is None
          and 'holds no frozen beam-gate population' in miss and GP.BACKFILL_STAGE in miss, (fz, thin, miss))
    check('frozen_beam refuses another factor, another minimum, a base searched with the gate off', all('REFUSING' in x for x in (
              _refuses(lambda: GP.frozen_beam(d, '10h', 'Blue', 1.4, 5, no)),
              _refuses(lambda: GP.frozen_beam(d, '10h', 'Blue', 1.5, 4, no)),
              _refuses(lambda: GP.frozen_beam(d, '10h', 'Red', 1.5, 5, no)))))
    kept = GP.frozen_beam(d, '10h', 'Blue', 1.5, 5, lambda n: n == nights[2])
    check('a population night excluded since the record was made stays in the population as built, listed in excluded_since '
          '(R-GREGG-20261214-FROZEN-STATISTICS-KEEP-NIGHTS-EXCLUDED-SINCE-AS-BUILT)', kept['nights'] == nights and kept['median'] == 0.25 and kept['n'] == 7
          and kept['excluded_since'] == [nights[2]] and fz['excluded_since'] == [], kept)
    GP.append(d, [GP.row('10h', 'Blue', 'beam', nights, 0.25, 1.5, 5, 'applied', 'backfill', '20261102T000000')])
    same = GP.read(d, '10h', 'Blue', 'beam')
    GP.append(d, [GP.row('10h', 'Blue', 'beam', nights, 0.26, 1.5, 5, 'applied', 'search', '20261103T000000')])
    two = _refuses(lambda: GP.read(d, '10h', 'Blue', 'beam'))
    check('rows of the same content (another tag, another basis) read as one; rows of different content refuse',
          same['median'] == 0.25 and 'rows of different content' in two, (same, two))
    bad = os.path.join(T, 'unit_bad')
    os.makedirs(bad)
    with open(os.path.join(bad, GP.FILE), 'w', newline='') as fh:
        csv.writer(fh).writerows([GP.COLS, ['10h', 'Blue', 'beam', '7', '0.25', '1.5', '5', 'applied', ';'.join(nights[:6]),
                                            'search', 't']])
    check('frozen_beam refuses an inconsistent row (n 7, 6 nights listed)',
          'inconsistent' in _refuses(lambda: GP.frozen_beam(bad, '10h', 'Blue', 1.5, 5, no)))
    check('judge: applied refuses area > factor x median; below-minimum judges none',
          GP.judge(fz, {'a': 0.375, 'b': 0.376}, ['a', 'b']) == ['b'] and GP.judge(thin, {'a': 9.0}, ['a']) == [])


def test_engine_wiring():
    src = open(os.path.join(REPO, 'exopipe', 'phase3', 'lib', 'search', 'deep_search.py')).read()
    check('the engine reads the frozen population on the append path only (included_dates, at the deep and the 10-minute '
          'cadence) and writes it on the whole-cell path only; the whole-cell gate is the unchanged expression',
          "_ph = cadence == 'deep' and bool(included_dates)" in src
          and "_ph10 = cadence == '10min' and bool(included_dates)" in src
          and "if _ph or _ph10:" in src and '_GP.frozen_beam(run_root, lst, scope' in src
          and "if cadence in ('deep', '10min') and not included_dates:" in src
          and "_append_locked(f'{run_root}/{_GP.FILE}'" in src
          and "_bok = _enough(len(_fin), BEAM_GATE_MIN_NIGHTS, f'{lst} {scope}: beam gate, nights with a beam area')" in src
          and "_bmed = _fin[len(_fin) // 2] if _bfz is None else _bfz['median']" in src
          and "if _areas.get(d, 0) > _thr * _bmed]" in src)
    check('an append with the gate off (P3_BEAM_GATE_OFF=1) reads the base row and refuses unless the base ran with it off',
          "if os.environ.get('P3_BEAM_GATE_OFF') == '1' and cadence == 'deep' and included_dates:" in src
          and "if _bfz is None or _bfz['outcome'] != 'off':" in src)


def _copy():
    with open(FIXTURE) as fh:
        return json.load(fh)


class _Attempt:
    """The fixed copy (or an edited one, ``c``) laid out in scratch: the attempt's records, its residual frames and the cell's
    Stokes I products as empty files. The products' change times are the copy's: GP._changed is asked by inode."""

    def __init__(self, name, c):
        self.c, base = c, os.path.join(T, name)
        self.att = os.path.join(base, os.path.basename(c['attempt']))
        self.rd = os.path.join(self.att, 'transients', c['run'])
        self.cd = os.path.join(base, CELL)
        os.makedirs(os.path.join(self.rd, 'refusals'))
        os.makedirs(os.path.join(self.cd, 'subtracted'))
        frames = os.path.join(self.att, c['run'], 'iresid', CELL)
        os.makedirs(frames)
        for g, rows in c['refusals'].items():
            with open(self.gate(g), 'w', newline='') as fh:
                csv.writer(fh).writerows(rows)
        with open(os.path.join(self.rd, 'v_deep_images.csv'), 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['lst', 'scope', 'stokes', 'date'])
            w.writerows([LST, SCOPE, STOKES, d] for d in c['searched'])
        for d in c['residuals']:
            open(os.path.join(frames, f'{d}_I_redo_resid_{SCOPE}.fits'), 'w').close()
        self.times = {}
        for d, p in c['products'].items():
            f = os.path.join(self.cd, 'subtracted', f'{d}_I_sub_{SCOPE}.fits')
            open(f, 'w').close()
            self.times[os.stat(f).st_ino] = GP._utc(p['changed'])

    def gate(self, g):
        return os.path.join(self.rd, 'refusals', f'{CELL}_{g}_excluded.csv')

    def backfill(self, admitted):
        was, GP._changed = GP._changed, lambda st: self.times[st.st_ino]
        try:
            return GP.backfill_attempt(self.att, CELL, STOKES, self.cd, FACTOR, MIN_NIGHTS,
                                       lambda d: self.c['products'][d]['beam_area'], admitted,
                                       lambda d: self.c['products'].get(d, {}).get('excluded', False))
        finally:
            GP._changed = was


def _edited(edit, as_searched=False):
    """The copy after ``edit``; ``as_searched``: without the nights admitted since (the cell as the attempt found it)."""
    c = _copy()
    for d in c['admitted'] if as_searched else ():
        del c['products'][d]
    edit(c)
    return c


def test_backfill_and_verdicts():
    from exopipe.phase3.core import validate
    from exopipe.phase3.lib.search import tests as _st      # noqa: F401 (registers the content tests)
    c = _copy()
    a, adm = _Attempt('whole', c), c['admitted']
    r, rep = a.backfill(adm)
    check(f'backfill of the copied {os.path.basename(a.att)}: accepted', r is not None, rep.get('refused'))
    if r is None:
        return
    # residual membership (option B step 2): the archived residual frames are exactly the beam gate's survivors
    gone = c['residuals'][len(c['residuals']) // 2]
    rm, repm = _Attempt('membership', _edited(lambda x: x['residuals'].remove(gone))).backfill(adm)
    check(f'the archived residuals ({len(c["residuals"])}) are the survivors: accepted with all, refused as membership without '
          f'{gone}', rep['resid']['n'] == len(c['residuals']) and rm is None and repm.get('kind') == 'membership'
          and gone in repm.get('refused', ''), (rep.get('resid'), repm.get('kind'), repm.get('refused')))
    GP.append(a.rd, [r])
    fz = GP.read(a.rd, LST, SCOPE, 'beam')
    batch = {x[2] for x in c['refusals']['beam']}
    areas = {d: c['products'][d]['beam_area'] for d in fz['nights']}
    fin = sorted(areas.values())                                          # the engine's whole-cell expression
    per_hour = {d for d in fz['nights'] if GP.judge(fz, areas, [d])}      # each judged night alone, as an append judges it
    check(f'per-hour verdict = the whole-cell verdict for every night it judged ({fz["n"]} nights, {len(batch)} refused); the '
          f'frozen median = the engine\'s _fin[len // 2]', per_hour == batch and fz['median'] == fin[len(fin) // 2]
          and fz['outcome'] == 'applied', (sorted(per_hour), sorted(batch), fz['median'], fin[len(fin) // 2]))
    path = os.path.join(a.rd, GP.FILE)
    res = validate.run('gate_population', path, cell=CELL)
    check('content test gate_population passes the backfilled row', res and all(x['passed'] for x in res), res)
    with open(path, newline='') as fh:
        rows = list(csv.reader(fh))
    rows[1][7], rows[1][4] = 'below-minimum', ''
    with open(path, 'w', newline='') as fh:
        csv.writer(fh).writerows(rows)
    res2 = validate.run('gate_population', path, cell=CELL)
    beam0 = c['refusals']['beam'][0]

    def ratio(x):
        x['refusals']['beam'][0][3] = f'{float(beam0[3]) + 0.5:.2f}'
    r3, rep3 = _Attempt('tampered', _edited(ratio)).backfill(adm)
    check('the content test fails a row whose outcome contradicts the recorded beam refusals; a beam refusal whose ratio the '
          'reconstruction does not reproduce makes the backfill refuse, under both readings of the admitted nights',
          res2 and not all(x['passed'] for x in res2) and r3 is None and 'does not reproduce' in rep3.get('refused', '')
          and rep3['admitted_reading'] == 'neither', (res2, rep3.get('refused'), rep3.get('admitted_reading')))
    # nights refused after the gate (daytime, source extraction) stay in its population (review of pull request 26, finding 1)
    night = c['searched'][len(c['searched']) // 2]
    for gate, extra in (('daytime', []), ('extraction_I', ['2026-11-01T00:00:00Z'])):
        ra, repa = _Attempt(f'no_{gate}', _edited(lambda x: x['searched'].remove(night))).backfill(adm)

        def refused_after(x):
            x['searched'].remove(night)
            x['refusals'][gate] = [[LST, SCOPE, night, STOKES, f'{gate}, synthetic', r[10], *extra]]
        rb, repb = _Attempt(f'after_{gate}', _edited(refused_after)).backfill(adm)
        check(f'a night the attempt refused for {gate} (after the beam gate) stays in its population: the same row; without '
              f'that record it is unplaced', ra is None and 'do not place' in repa.get('refused', '')
              and repa.get('unplaced') == [night] and rb is not None and rb[3:9] == r[3:9],
              (repa.get('refused'), repb.get('refused')))


def test_admitted_readings():
    """The nights admitted into the installed Master now, against an attempt that does not record whether its population holds
    them (review of pull request 26, finding 2): never a silent choice."""
    c = _copy()
    new, = c['admitted']                                     # admitted on 2026-12-22, forty days after the attempt
    row = c['admitted'][new]
    r = _Attempt('before', _edited(lambda x: None, True)).backfill({})[0]
    a = _Attempt('since', c)
    rn, repn = a.backfill(c['admitted'])
    check(f'a night admitted after the attempt ({new}) that it never searched is left out of both readings and named: the row '
          f'is the attempt\'s own', rn is not None and rn[3:9] == r[3:9] and new not in rn[8]
          and repn['admitted_never_searched'] == [new] and repn['admitted_reading'] == 'either (the same row)', repn)

    def told(got, *words):
        x, rep = got
        return (x is None and rep['kind'] == 'ambiguous-population' and rep['admitted_reading'] == 'untestable'
                and all(w in rep['refused'] for w in ('cannot be tested', 'cannot be told', 're-search the one cell') + words))
    first = '20261112T034107'
    unknown, early = a.backfill({new}), a.backfill({new: dict(row, utc='2026-11-12T03:41:07Z')})
    late = a.backfill({new: dict(row, utc='2026-11-12T03:41:08Z')})
    old = _Attempt('old_product', _edited(lambda x: x['products'][new].update(changed=first))).backfill(c['admitted'])
    names = (f"['{new}']", 'do not place')
    check(f'the same night refuses, named, when nothing shows that the attempt never searched it: no admission time; admitted '
          f'by the attempt\'s first run ({first}; one second later is accepted); its product unchanged since that run',
          told(unknown, *names) and told(early, *names) and late[0] is not None and told(old, *names),
          (unknown[1], early[1], late[1], old[1]))
    other = '2026-12-08'

    def both(x):
        x['products'][other] = dict(x['products'][new])
    two = _Attempt('two', _edited(both))
    rows = {new: row, other: dict(row, utc='2026-11-01T00:00:00Z')}
    x2, rep2 = two.backfill(rows)
    check(f'of two admitted nights the refusal names the one that cannot be told ({other}), and lists the one never searched',
          told((x2, rep2), f"admitted night(s) ['{other}']") and rep2['admitted_never_searched'] == [new], rep2)
    many = [f'2026-12-{i:02d}' for i in range(1, 7)]
    six = _Attempt('six', _edited(lambda x: x['products'].update({d: dict(c['products'][new]) for d in many}), True)).backfill(
        dict.fromkeys(many, row))
    check('six such nights are all left out', six[0] is not None and six[0][3:9] == r[3:9]
          and six[1]['admitted_never_searched'] == many, six[1])
    plain = two.backfill({new: row})
    check('a night without a record that is not admitted now keeps both readings refused, as without admitted nights',
          plain[0] is None and plain[1]['kind'] == 'unplaced' and other in plain[1]['refused']
          and plain[1]['admitted_reading'] == 'neither', plain[1])

    # a night the attempt did search, admitted now: the engine left it out of the population, or kept it. The copy's median is
    # the 15th of its 29 areas: without a night below it the recorded ratios are not reproduced, without one above it they are
    low, high, was = '2024-12-22', '2024-12-18', dict(utc='2026-11-01T00:00:00Z')
    whole, med = _Attempt('searched', _edited(lambda x: None, True)), c['products']['2025-01-08']['beam_area']
    kept = whole.backfill({low: was})
    check(f'{low}, searched, admitted now: the reading without it does not reproduce the recorded ratios, so it was kept',
          kept[0] is not None and kept[0][3:9] == r[3:9] and kept[1]['admitted_reading'].startswith('kept (1 admitted'), kept)
    kept = a.backfill({low: was, new: row})
    check(f'the same with {new} admitted after the attempt: kept, counts {low} alone and names {new}', kept[0] is not None
          and kept[0][3:9] == r[3:9] and kept[1]['admitted_reading'].startswith('kept (1 admitted')
          and kept[1]['admitted_never_searched'] == [new], kept)
    out = _Attempt('left_out', _edited(lambda x: x['products'][high].update(beam_area=10 * med), True)).backfill({high: was})
    check(f'{high} with a beam the gate would have refused, and no refusal recorded: the reading with it is contradicted, so it '
          f'was left out', out[0] is not None and out[1]['admitted_reading'] == 'left out' and out[0][3] == 28
          and high not in out[0][8], out)
    amb = whole.backfill({high: was})
    check(f'{high} as it is: both readings reproduce the records with different populations - refused', amb[0] is None
          and amb[1]['admitted_reading'] == 'ambiguous' and 'both readings of the 1 admitted night(s)' in amb[1]['refused'], amb)

    def two_runs(x):
        rows = x['refusals']['searchtier']
        rows += [q[:-1] + ['20261112T040000'] for q in rows]
        rows.append([LST, SCOPE, high, STOKES, '282.0', '109.8', 'ratio2xmedian', '20261112T040000'])
    for kind, word, edit in (
            ('changed-since', f'{high}_I_sub_{SCOPE}.fits', lambda x: x['products'][high].update(changed='20261201T000000')),
            ('no-beam', 'no readable beam', lambda x: x['products'][high].update(beam_area=None)),
            ('record', 'differ between the attempt\'s runs', two_runs)):
        got = _Attempt(f'untested_{kind}', _edited(edit, True)).backfill({high: was})
        check(f'{high}: the reading that keeps it cannot be tested ({kind}) - refused, never the other reading in silence',
              told(got, f"['{high}']", word), got)


def test_records_missing_or_unreadable():
    """The night admitted since the attempt that it never searched (test_admitted_readings sets it aside), with the records
    that show it missing, unreadable or cut short: refused or an error, never a row."""
    c = _copy()
    new, = c['admitted']
    row, image = c['admitted'][new], lambda a: os.path.join(a.rd, 'v_deep_images.csv')
    frames = lambda a: os.path.join(a.att, c['run'], 'iresid', CELL)

    def write(path, data, mode='wb'):
        with open(path, mode) as fh:
            fh.write(data)

    def half(path):
        with open(path, 'rb') as fh:
            data = fh.read()
        write(path, data[:len(data) // 2])
    damage = {
        'no image ledger': lambda a: os.remove(image(a)),
        'an empty image ledger': lambda a: write(image(a), b''),
        'half an image ledger': lambda a: half(image(a)),
        'an image ledger that is not text': lambda a: write(image(a), b'\xff\xfe\x00'),
        'no refusal files': lambda a: shutil.rmtree(os.path.dirname(a.gate('beam'))),
        'no beam refusal file': lambda a: os.remove(a.gate('beam')),
        'a beam refusal file that is not text': lambda a: write(a.gate('beam'), b'\xff\xfe\x00'),
        'its beam refusal cut short after the night': lambda a: write(a.gate('beam'), f'{LST},{SCOPE},{new}\n'.encode(), 'ab'),
        'its beam refusal cut short within the night': lambda a: write(a.gate('beam'), f'{LST},{SCOPE},2026-1'.encode(), 'ab'),
        'its source-extraction refusal cut short': lambda a: write(a.gate('extraction_I'), f'{LST},{SCOPE},{new}'.encode()),
        'its residual frame without an image row': lambda a: write(os.path.join(frames(a), f'{new}_I_redo_resid_{SCOPE}.fits'), b''),
        'no residual frames': lambda a: shutil.rmtree(frames(a)),
        'no run directory': lambda a: shutil.rmtree(a.rd)}

    def outcome(a, admitted):
        try:
            x, rep = a.backfill(admitted)
        except (OSError, UnicodeDecodeError) as e:
            return f'{type(e).__name__}: {e}'
        return x if x is not None else f'refused, {rep["kind"]}: {rep["refused"]}'
    got = {}
    for i, (what, f) in enumerate(damage.items()):
        a = _Attempt(f'damaged_{i}', _copy())
        f(a)
        got[what] = outcome(a, c['admitted'])
    whole = _Attempt('undamaged', c)
    check(f'{new}, never searched, with the attempt\'s records damaged ({"; ".join(got)}): refused or an error, never a row',
          not isinstance(outcome(whole, c['admitted']), str) and all(isinstance(x, str) for x in got.values()), got)
    rows = {'no row': None, 'an empty row': {}, 'no time': dict(row, utc=''), 'no time read': dict(row, utc=None),
            'a time that is not one': dict(row, utc='unknown'), 'a day without a time': dict(row, utc=row['utc'][:10])}
    got = {what: outcome(whole, {new: x}) for what, x in rows.items()}
    check(f'{new} with its admission record incomplete ({"; ".join(got)}): refused as ambiguous, naming it', all(
        isinstance(x, str) and x.startswith(f"refused, ambiguous-population: admitted night(s) ['{new}']") for x in got.values()), got)


def test_live():
    """The one check on live data (read only): the published attempt of the copied cell, with the cell's products, admissions
    and exclusions as they are now, still gives the copy's row; a difference is named by night."""
    c = _copy()
    if not os.path.isdir(os.path.dirname(c['attempt'])):
        print(f'SKIP  live: {os.path.dirname(c["attempt"])} is not on this machine')
        return
    from exopipe.phase3.core import env as ENV
    ENV.legacy()
    from exopipe.phase3.core import exclusions
    from exopipe.phase3.lib.search import admitted as ADS, deep_step as D, wideband_admission as WBA
    a = _Attempt('live_copy', c)
    want = a.backfill(c['admitted'])[0]
    att = D.resolve_published(CELL, STOKES, os.path.join(T, 'no_out'))
    cd = os.path.join(CFG.paths.COADD_SB_ROOT, CELL)
    adm, ex = ADS.nights(cd, SCOPE, 'deep')[0], exclusions.load()
    r, rep = GP.backfill_attempt(att, CELL, STOKES, cd, FACTOR, MIN_NIGHTS, lambda d: WBA.beam_area(cd, SCOPE, LST, d), adm,
                                 lambda d: ex.is_excluded(LST, SCOPE, d)) if att else (None, dict(refused='none published'))
    new = sorted(set(rep.get('admitted_never_searched', ())) - set(c['admitted']))
    now, then = set(r[8].split(';')) if r else set(), set(want[8].split(';'))
    print(f'      live: {att}; admitted now {sorted(adm)}, of these never searched by it {rep.get("admitted_never_searched")}'
          + (f', since the copy {new}' if new else ''))
    check(f'live: the published attempt of {CELL} Stokes {STOKES} gives the copy\'s row', r is not None and r[3:9] == want[3:9],
          f'attempt {att}, copied {c["attempt"]}; refused: {rep.get("refused")}; nights only in the live population '
          f'{sorted(now - then)}, only in the copy\'s {sorted(then - now)}; median {r[4] if r else None}, the copy\'s {want[4]}')


def main():
    shutil.rmtree(T, ignore_errors=True)
    os.makedirs(T)
    try:
        test_record_and_reader()
        test_engine_wiring()
        test_backfill_and_verdicts()
        test_admitted_readings()
        test_records_missing_or_unreadable()
        test_live()
    finally:
        shutil.rmtree(T, ignore_errors=True)
    print(f'{N[0] - len(FAILS)} of {N[0]} checks passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
