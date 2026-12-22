#!/usr/bin/env python3
"""The identity of a deep cell's provisional masters (lib/masters/provisional.py, <cell>/coadd_provisional/PROVENANCE.json;
data-free: constructed cells, a constructed evidence table).

An admitted night's stage-2 residual rms is measured against the cell's provisional masters and judged with the values the
build recorded for its own nights, so the files must be the ones those values were measured against. On 2026-12-22, 284 of the
456 installed cells held provisional masters of another build, under the right names and with a plausible header.
  gate     admit_stages.provisional_problem: a present file is not enough - no record, another file of the same name, changed
           or additional or missing stage-2 records, a file the record does not name, a night list that is not the file's
           NCOADD or not the record's nights: refused, the reason naming what differs. A night excluded since the build
           changes nothing (R-GREGG-20261214-FROZEN-STATISTICS-KEEP-NIGHTS-EXCLUDED-SINCE-AS-BUILT).
  record   from a build (the nights of its stage-2 record: every row for I, the rows with a V value for V) and from the
           pinned evidence table (a master made again may leave out nights the record holds).
  stage    `masters --tier deep --stages provisional-identity`: writes that one file; refuses a second record without
           --fresh, a table that is not the pinned one, a cell without rows, files the table does not describe, and a
           production root without the backfill key.
  install  the record is an output of the install unit, tested where it landed.
  wiring   the statements of the build that write it, run on a constructed cell; an input of the admission; the evidence table's
           sha1 is protected and that of the file (compared where the file exists: not in CI).

Run standalone:  python tests/test_masters_provisional_identity.py
Under pytest:    pytest tests/test_masters_provisional_identity.py
"""
import contextlib
import csv
import io
import json
import os
import shutil
import sys
import tempfile

import numpy as np
from astropy.io import fits

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')

from exopipe.phase3 import cli                                      # noqa: E402
from exopipe.phase3.config import CFG                               # noqa: E402
from exopipe.phase3.core import record as R, validate               # noqa: E402
from exopipe.phase3.lib.masters import admit_stages as AS, deep_inplace as IP, deep_stages as DS   # noqa: E402
from exopipe.phase3.lib.masters import provisional as PV            # noqa: E402
from exopipe.phase3.lib.masters import tests as _MT                 # noqa: E402,F401 (registers the content test)

FAILS, N = [], [0]
CELL, SC = '10h_41MHz', '41MHz'
DATES = ['2025-01-01', '2025-01-02', '2025-01-03', '2025-01-04', '2025-01-05']
NO_V = DATES[3]                                  # its V value is blank: not in the V co-add
I_NAME, V_NAME = f'I_deep_Taper_R075_{SC}.fits', f'V_deep_Taper_R0_{SC}.fits'
ROOT = None


def check(name, ok, detail=''):
    N[0] += 1
    print(('PASS  ' if ok else 'FAIL  ') + name + ('' if ok else f'  ({detail})'))
    if not ok:
        FAILS.append(name)


def fits_file(path, n, seed):
    h = fits.Header()
    h['NCOADD'] = n
    fits.writeto(path, np.random.RandomState(seed).normal(size=(8, 8)).astype(np.float32), h, overwrite=True)


def write_records(cd, dates=DATES, i0=10.0):
    with open(f'{cd}/residuals_provisional.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['date', 'i_rms_mjy', 'v_rms_mjy'])
        for k, d in enumerate(dates):
            w.writerow([d, i0 + k, 'nan' if d == NO_V else 5.0 + k])


def cell(name, verdict=True, cell_name=CELL):
    """A constructed built cell: records, provisional masters whose NCOADD is the record's, no identity record."""
    cd = os.path.join(ROOT, name, cell_name)
    os.makedirs(f'{cd}/coadd_final')
    os.makedirs(f'{cd}/coadd_provisional')
    write_records(cd)
    if verdict:
        open(f'{cd}/coadd_final/stage2_verdict.csv', 'w').write('date,verdict\n' + ''.join(f'{d},pass\n' for d in DATES))
    fits_file(f'{cd}/coadd_provisional/{I_NAME}', 5, 1)
    fits_file(f'{cd}/coadd_provisional/{V_NAME}', 4, 2)
    return cd


def identified(name, **kw):
    cd = cell(name, **kw)
    R.atomic_write_json(PV.path_of(cd), PV.compute(cd, 'build', 'constructed', run_id='r', commit='c'))
    return cd


def gate(cd):
    return AS.provisional_problem(cd, os.path.basename(cd))


def edit(cd, fn):
    rec = PV.read(cd)
    fn(rec)
    json.dump(rec, open(PV.path_of(cd), 'w'))
    return cd


def content(cd):
    return all(t['passed'] for t in validate.run('provisional_identity', PV.path_of(cd)))


def refused(name, cd, *words):
    """The gate refuses with every word, and the content test fails on the same record."""
    why = gate(cd) or ''
    check(f'gate: {name}: refused, the reason says it', why and all(w in why for w in words), why)
    if os.path.exists(PV.path_of(cd)):
        check(f'content test: {name}: fails', not content(cd))


def raises(fn, *words):
    try:
        fn()
    except Exception as e:                       # noqa: BLE001 - the refusal is the test
        return all(w in str(e) for w in words), f'{type(e).__name__}: {e}'
    return False, 'no refusal'


def test_gate():
    cd = identified('ok')
    rec = PV.read(cd)
    check('a build\'s record: I holds every night of residuals_provisional.csv, V those with a V value; the gate and the '
          'content test pass', gate(cd) is None and content(cd) and rec['files'][I_NAME]['nights'] == DATES
          and rec['files'][V_NAME]['nights'] == [d for d in DATES if d != NO_V]
          and rec['files'][I_NAME]['nights_left_out'] == [] and sorted(rec['records']) == [
              'coadd_final/stage2_verdict.csv', 'residuals_provisional.csv'], (gate(cd), rec))
    check('a cell whose build wrote no stage2_verdict.csv passes too', gate(identified('noverdict', verdict=False)) is None)
    # a night excluded since the build: the record is compared with the files, never with data_decisions.csv
    from exopipe.phase3.core import exclusions as EX
    real = EX.load
    EX.load = lambda *a, **k: (_ for _ in ()).throw(AssertionError('the gate read data_decisions.csv'))
    try:
        why = gate(cd)
    finally:
        EX.load = real
    check('the gate never reads the exclusions (a night excluded since stays as built)', why is None, why)

    refused('no identity record', cell('none'), 'PROVENANCE.json missing', 'provisional-identity')
    for st, name, n in (('I', I_NAME, 5), ('V', V_NAME, 4)):
        cd = identified(f'other_{st}')
        fits_file(f'{cd}/coadd_provisional/{name}', n, 77)
        refused(f'another {st} file under the same name with the same NCOADD', cd, f'{name}: sha256', rec['files'][name]['sha256'])
        cd = identified(f'gone_{st}')
        os.remove(f'{cd}/coadd_provisional/{name}')
        why = gate(cd) or ''
        check(f'gate: the {st} file missing: refused', name in why and 'missing' in why, why)
        check(f'content test: the {st} file missing: fails', not content(cd))
        said = '; '.join(PV.problems(PV.read(cd), cd))
        check(f'the {st} file missing: the record names it, and the stage-2 record holds values against it - both said',
              f'{name} recorded, but missing' in said and f'no provisional {st} master' in said, said)
        edit(cd, lambda r: r['files'].pop(name))
        said = '; '.join(PV.problems(PV.read(cd), cd))
        check(f'the {st} file missing and not in the record either: still refused for the {n} recorded {st} values',
              f'no provisional {st} master' in said and f'{n} {st} value(s)' in said, said)
    cd = identified('record')
    write_records(cd, i0=11.0)
    refused('the stage-2 record measured again', cd, 'stage-2 record residuals_provisional.csv: sha1')
    cd = identified('verdict')
    open(f'{cd}/coadd_final/stage2_verdict.csv', 'a').write('\n')
    refused('another stage2_verdict.csv', cd, 'stage-2 record coadd_final/stage2_verdict.csv: sha1')
    cd = identified('verdict_gone')
    os.remove(f'{cd}/coadd_final/stage2_verdict.csv')
    refused('the recorded stage2_verdict.csv missing', cd, 'coadd_final/stage2_verdict.csv: missing')
    cd = identified('verdict_new', verdict=False)
    open(f'{cd}/coadd_final/stage2_verdict.csv', 'w').write('date\n')
    refused('a stage2_verdict.csv the record does not name', cd, 'stage2_verdict.csv', 'a build without one')

    refused('the record of another cell', edit(identified('cell'), lambda r: r.update(cell='11h_41MHz')), "cell '11h_41MHz'")
    refused('another version', edit(identified('version'), lambda r: r.update(version=2)), 'version 2')
    refused('an unknown basis', edit(identified('basis'), lambda r: r.update(basis='guess')), "basis 'guess'")
    refused('a record with another key', edit(identified('keys'), lambda r: r.update(x=1)), "keys ['x']")
    refused('a file the record does not name', edit(identified('unnamed'), lambda r: r['files'].pop(V_NAME)),
            f'{V_NAME} is not in the record')
    refused('an entry without its night list', edit(identified('entry'), lambda r: r['files'][I_NAME].pop('nights')), I_NAME, 'entry')
    refused('an entry of the other Stokes', edit(identified('stokes'), lambda r: r['files'][I_NAME].update(stokes='V')), I_NAME, 'entry')

    def move_out(r):                             # one night fewer listed than the file co-adds, the lists still complete
        e = r['files'][I_NAME]
        e['nights_left_out'] = [e['nights'].pop()]
    refused('fewer nights listed than the file\'s NCOADD', edit(identified('fewer'), move_out), f'{I_NAME}: 4 different night(s)', 'NCOADD 5')
    refused('a night listed twice', edit(identified('twice'), lambda r: r['files'][I_NAME]['nights'].__setitem__(4, DATES[0])),
            f'{I_NAME}: 4 different night(s)')
    refused('another NCOADD recorded than the file\'s', edit(identified('ncoadd'), lambda r: r['files'][I_NAME].update(ncoadd=6)),
            'NCOADD 5 (recorded 6)')

    def fewer_all(r):                            # nights, left-out nights and the recorded NCOADD agree - the file does not
        move_out(r)
        r['files'][I_NAME]['ncoadd'] = 4
    refused('a night list one short with its own count: the file\'s NCOADD decides', edit(identified('short'), fewer_all),
            f'{I_NAME}: 4 different night(s)', 'NCOADD 5 (recorded 4)')
    cd = cell('zero')
    fits_file(f'{cd}/coadd_provisional/{I_NAME}', 0, 1)
    rec = dict(PV.compute(identified('zero_from'), 'build', 'x'), records=PV.record_sha1s(cd))
    rec['files'][I_NAME].update(ncoadd=0, nights=[], nights_left_out=DATES,
                                sha256=PV.sha256_file(f'{cd}/coadd_provisional/{I_NAME}'))
    json.dump(rec, open(PV.path_of(cd), 'w'))
    refused('a file of no night (NCOADD 0, every night left out)', cd, f'{I_NAME}: 0 different night(s)')
    refused('a night the stage-2 record does not hold', edit(identified('foreign'), lambda r: r['files'][I_NAME]['nights'].__setitem__(
        4, '2025-02-01')), 'not the 5 nights of residuals_provisional.csv', '2025-02-01')
    refused('a night both held and left out', edit(identified('both'), lambda r: r['files'][I_NAME].update(
        nights_left_out=[DATES[0]])), 'not the 5 nights', DATES[0])
    for what, text in (('cut short', '{"version": 1, "ce'), ('no object', '[]'), ('empty', '')):
        cd = identified('bad_' + what.replace(' ', '_'))
        open(PV.path_of(cd), 'w').write(text)
        why = gate(cd) or ''
        check(f'gate: a record {what}: refused, never an exception', 'PROVENANCE.json' in why, why)


def test_compute():
    cd = cell('compute')
    fits_file(f'{cd}/coadd_provisional/{I_NAME}', 4, 1)
    ok, why = raises(lambda: PV.compute(cd, 'build', 'x'), I_NAME, 'NCOADD 4')
    check('a build whose I file does not co-add the record\'s nights gets no identity record', ok, why)
    left = PV.compute(cd, 'build', 'x', nights={'I': DATES[1:], 'V': [d for d in DATES if d != NO_V]})
    check('nights given: the ones not held are listed as left out', left['files'][I_NAME]['nights_left_out'] == [DATES[0]]
          and left['files'][V_NAME]['nights_left_out'] == [], left['files'])
    os.remove(f'{cd}/residuals_provisional.csv')
    ok, why = raises(lambda: PV.compute(cd, 'build', 'x'), 'residuals_provisional.csv missing')
    check('no stage-2 record: no identity record', ok, why)


def evidence(path, cd, change=None, stokes=('I', 'V')):
    """An evidence table of the cell as it is on disk: I made again without DATES[0], V of the record's run."""
    rows = []
    for st, name in PV.files_of(cd):
        nights = PV.record_nights(cd)[st][1 if st == 'I' else 0:]
        p = f'{cd}/coadd_provisional/{name}'
        rows.append(dict(cell=os.path.basename(cd), stokes=st, file=name, sha256=PV.sha256_file(p), ncoadd=PV.ncoadd(p),
                         nights=' '.join(nights), nights_left_out=DATES[0] if st == 'I' else '',
                         records=json.dumps(PV.record_sha1s(cd)), made=f'made {st}', evidence=f'evidence {st}'))
    rows = [r for r in rows if r['stokes'] in stokes]
    for r in rows:
        r.update((change or {}).get(r['stokes'], {}))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=PV.EVIDENCE_COLUMNS, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    return path


def rebuilt(name):
    cd = cell(name)
    fits_file(f'{cd}/coadd_provisional/{I_NAME}', 4, 3)
    return cd


def test_from_evidence():
    cd = rebuilt('ev')
    tab = f'{ROOT}/ev.csv'

    def make(**kw):
        evidence(tab, cd, **kw)
        return PV.from_evidence(cd, PV.evidence_rows(tab, CELL), tab, 'sha', run_id='r', commit='c')
    rec = make()
    check('from the evidence table: basis, how each file was made, its nights and the night left out; the table named',
          rec['basis'] == 'evidence' and rec['files'][I_NAME]['made'] == 'made I' and rec['files'][V_NAME]['made'] == 'made V'
          and rec['files'][I_NAME]['nights'] == DATES[1:] and rec['files'][I_NAME]['nights_left_out'] == [DATES[0]]
          and rec['evidence'] == dict(table='ev.csv', sha1='sha', I='evidence I', V='evidence V') and not PV.problems(rec, cd), rec)
    other = json.dumps(dict(PV.record_sha1s(cd), **{'residuals_provisional.csv': '0' * 40}))
    for what, kw, words in (
            ('another sha256', dict(change={'I': dict(sha256='0' * 64)}), (I_NAME, 'sha256')),
            ('another NCOADD', dict(change={'V': dict(ncoadd=5)}), (V_NAME, 'NCOADD 4', 'says 5')),
            ('other stage-2 records', dict(change={'I': dict(records=other)}), ('stage-2 records on disk', I_NAME)),
            ('a file that is not there', dict(change={'V': dict(file='V_x.fits')}), ('V_x.fits missing',)),
            ('no row of one file', dict(stokes=('I',)), (V_NAME, 'no row')),
            ('a night list that is not the file\'s', dict(change={'I': dict(nights=' '.join(DATES[2:]))}), (I_NAME, 'NCOADD 4'))):
        ok, why = raises(lambda: make(**kw), *words)
        check(f'an evidence row with {what}: no identity record', ok, why)
    evidence(tab, cd)
    text = open(tab).read()
    open(tab, 'w').write(text.replace('nights_left_out', 'left', 1))
    ok, why = raises(lambda: PV.evidence_rows(tab, CELL), 'columns')
    check('an evidence table with other columns is refused', ok, why)


def run_stage(root, *extra, out=None):
    out = out or os.path.join(ROOT, 'out')
    argv = ['masters', '--tier', 'deep', '--stages', 'provisional-identity', '--cells', CELL, '--cores', 'none', '--out', out]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        rc = cli.main(argv + (['--deep-installed-root', root] if root else []) + list(extra))
    p = f'{out}/_records/masters/provisional-identity_{CELL}.json'
    return rc, (json.load(open(p)) if os.path.exists(p) else {}), buf.getvalue()


@contextlib.contextmanager
def pinned(table, sha1=None, **paths):
    c, p = CFG.masters_admit, CFG.paths
    old = c.PROVISIONAL_EVIDENCE, c.PROVISIONAL_EVIDENCE_SHA1, {k: getattr(p, k) for k in paths}
    c.PROVISIONAL_EVIDENCE, c.PROVISIONAL_EVIDENCE_SHA1 = table, sha1 or IP.sha1_file(table)
    for k, v in paths.items():
        setattr(p, k, v)
    try:
        yield
    finally:
        c.PROVISIONAL_EVIDENCE, c.PROVISIONAL_EVIDENCE_SHA1 = old[:2]
        for k, v in old[2].items():
            setattr(p, k, v)


def tree(cd):
    return {os.path.relpath(os.path.join(d, f), cd): open(os.path.join(d, f), 'rb').read()
            for d, _s, fs in os.walk(cd) for f in fs}


def test_stage():
    check('the stage is on demand: in the stage list before build-stats, in no default; the module\'s order is the config\'s',
          DS.STAGE_ORDER == tuple(CFG.masters.STAGES['deep']) and 'provisional-identity' in DS.STAGES
          and DS.STAGE_ORDER.index('provisional-identity') == DS.STAGE_ORDER.index('build-stats') - 1
          and 'provisional-identity' not in CFG.masters.DEFAULT_STAGES['deep'], DS.STAGE_ORDER)
    cd = rebuilt('stage')
    root, tab, dest = os.path.dirname(cd), evidence(f'{ROOT}/stage.csv', cd), PV.path_of(cd)
    before = tree(cd)
    with pinned(tab):
        rc, _r, txt = run_stage(root, '--dry-run')
        check('dry run: names the evidence table and the output, no gate, writes nothing',
              rc == 0 and tab in txt and dest in txt and 'GATE' not in txt and tree(cd) == before, (rc, txt[-600:]))
        rc, r, txt = run_stage(root)
        names = {t['name']: t['passed'] for t in r.get('tests', [])}
        after = tree(cd)
        check('the stage writes PROVENANCE.json alone, changes no other file, its content test passes, and the gate then '
              'passes', rc == 0 and r.get('status') == 'done' and {k: v for k, v in after.items() if k in before} == before
              and set(after) - set(before) == {'coadd_provisional/PROVENANCE.json'}
              and names.get('provisional_identity.provisional_identity_holds') is True and gate(cd) is None,
              (rc, r.get('reason'), names, sorted(set(after) - set(before)), gate(cd), txt[-600:]))
        check('the unit names the evidence table, the masters and the stage-2 records as inputs',
              {tab, f'{cd}/coadd_provisional/{I_NAME}', f'{cd}/coadd_provisional/{V_NAME}', f'{cd}/residuals_provisional.csv',
               f'{cd}/coadd_final/stage2_verdict.csv'} <= set(r.get('inputs', {})), sorted(r.get('inputs', {})))
        rc, r, txt = run_stage(root)
        check('a second run refuses (--fresh) and changes nothing', rc == 2 and '--fresh' in r.get('reason', '')
              and tree(cd) == after, (rc, r.get('reason')))
        rc, _r, txt = run_stage(root, '--dry-run')
        check('dry run of a cell that has a record: says the stage would refuse', rc == 2
              and f'GATE would refuse: {dest} exists' in txt and tree(cd) == after, (rc, txt[-600:]))
        rc, r, txt = run_stage(root, '--fresh')
        now = tree(cd)
        aside = [k for k in now if k.startswith('coadd_provisional/PROVENANCE.superseded_')]
        check('--fresh writes the record again, the old one moved aside unchanged, and the gate passes', rc == 0 and len(aside) == 1
              and now[aside[0]] == after['coadd_provisional/PROVENANCE.json'] and gate(cd) is None, (rc, r.get('reason'), aside))
        # the cell's files changed after the table was made
        fits_file(f'{cd}/coadd_provisional/{I_NAME}', 4, 9)
        kept = tree(cd)
        rc, r, txt = run_stage(root, '--fresh')
        check('files the table does not describe: refused, the earlier record left in place', rc == 2
              and 'the evidence is of a file' in r.get('reason', '') and tree(cd) == kept, (rc, r.get('reason')))
    cd2 = rebuilt('stage2')
    root2 = os.path.dirname(cd2)
    with pinned(tab, sha1='0' * 40):
        rc, r, _t = run_stage(root2, out=f'{ROOT}/out2')
    check('a table that is not the pinned one: refused, nothing written', rc == 2 and 'pinned' in r.get('reason', '')
          and not os.path.exists(PV.path_of(cd2)), (rc, r.get('reason')))
    empty = f'{ROOT}/empty.csv'
    open(empty, 'w').write(','.join(PV.EVIDENCE_COLUMNS) + '\n')
    with pinned(empty):
        rc, r, _t = run_stage(root2, out=f'{ROOT}/out2')
    check('a cell without rows in the table: refused', rc == 2 and 'nothing says which nights' in r.get('reason', ''), (rc, r.get('reason')))
    tab2 = evidence(f'{ROOT}/stage2.csv', cd2)
    lock = os.path.join(cd2, 'coadd_provisional')
    with pinned(tab2), DS.build_stats_lock(lock, CELL, 'provisional-identity'):
        rc, r, _t = run_stage(root2, out=f'{ROOT}/out2')
    check('another run on the cell: refused, nothing written', rc == 2 and 'another provisional-identity run' in r.get('reason', '')
          and not os.path.exists(PV.path_of(cd2)), (rc, r.get('reason')))
    # a production root: only the backfill form (its key in paths.PRODUCTION_WRITES_ALLOWED) writes there
    key = 'masters:deep:provisional-identity'
    prod = dict(COADD_SB_ROOT=root2, PRODUCTION_ROOTS=tuple(CFG.paths.PRODUCTION_ROOTS) + (root2,))
    with pinned(tab2, PRODUCTION_WRITES_ALLOWED={}, **prod):
        rc, r, _t = run_stage(None, out=f'{ROOT}/out3')
    check('the production tree without its allowance entry: refused, nothing written', rc == 2 and 'production root' in r.get(
        'reason', '') and not os.path.exists(PV.path_of(cd2)), (rc, r.get('reason')))
    with pinned(tab2, PRODUCTION_WRITES_ALLOWED={key: (root2,)}, **prod):
        rc, r, _t = run_stage(None, '--fresh', out=f'{ROOT}/out3')
        check('... with the entry, --fresh (not the backfill form): refused', rc == 2 and 'production root' in r.get('reason', '')
              and not os.path.exists(PV.path_of(cd2)), (rc, r.get('reason')))
        rc, r, txt = run_stage(None, out=f'{ROOT}/out3')
        check('... with the entry, the backfill form: written, the gate passes', rc == 0 and gate(cd2) is None,
              (rc, r.get('reason'), txt[-400:]))
        rc, r, _t = run_stage(None, out=f'{ROOT}/out3')
        os.rename(PV.path_of(cd2), PV.path_of(cd2) + '.old')
        rc2, r2, txt = run_stage(None, out=f'{ROOT}/out3')
        check('... again: refused, the reason says to rename the record by hand; renamed, the stage writes it again', rc == 2
              and 'by hand' in r.get('reason', '') and rc2 == 0 and gate(cd2) is None, (rc, r.get('reason'), rc2, r2.get('reason')))
        for _st, n in PV.files_of(cd2):
            os.remove(os.path.join(cd2, PV.DIR, n))
        os.remove(PV.path_of(cd2))
        rc, _r, txt = run_stage(None, '--dry-run', out=f'{ROOT}/out3')
        rc2, r, _t = run_stage(None, out=f'{ROOT}/out3')
        check('a cell without provisional masters: the dry run says so, the unit ends as no-input, nothing written',
              rc == 2 and 'GATE would refuse: no provisional master in' in txt and rc2 == R.EXIT_NO_INPUT
              and r.get('status') == 'no-input' and not os.path.exists(PV.path_of(cd2)), (rc, txt[-400:], rc2, r.get('reason')))


def test_resume():
    import argparse
    cd = rebuilt('resume')
    verdict = f'{cd}/coadd_final/stage2_verdict.csv'
    os.remove(verdict)
    root, tab, out = os.path.dirname(cd), evidence(f'{ROOT}/resume.csv', cd), f'{ROOT}/out_resume'

    class _Run:                                   # the real resume_check (core.record), as Run.resume_check calls it
        def resume_check(self, unit, inputs, admitted):
            return R.resume_check(out, 'masters', unit, inputs=inputs, admitted=admitted)

    def ok(root=root):
        return DS._resume_ok(_Run(), f'provisional-identity_{CELL}', 'provisional-identity', CELL, out,
                             argparse.Namespace(deep_installed_root=root, epochs=None))
    with pinned(tab):
        run_stage(root, out=out)
        p = f'{out}/_records/masters/provisional-identity_{CELL}.json'
        r = json.load(open(p))
        r['commit'] = str(r.get('commit')).replace('-dirty', '')      # this scratch record: as if from a clean tree
        json.dump(r, open(p, 'w'))
        same = ok()
        other = ok(os.path.dirname(rebuilt('resume_other')))
        open(verdict, 'w').write('date\n')
        added = ok()
        os.remove(verdict)
        again = ok()
        write_records(cd, i0=12.0)
        changed = ok()
    check('--resume: the same files skip; another cell tree, or a stage-2 record added since or changed, runs again',
          same[0] is True and again[0] is True and [x[0] for x in (other, added, changed)] == [False] * 3,
          (same, other, added, again, changed))


def test_build_writes():
    """The statements of deep_stages.build from its import of ``provisional`` to the registration of the outputs, run as they
    are on a constructed cell: the co-add before them needs Phase 2 images."""
    import ast
    import inspect
    import textwrap
    import types
    body = ast.parse(textwrap.dedent(inspect.getsource(DS.build))).body[0].body[-1].body         # `with run.unit(...) as u:`
    at = next(i for i, s in enumerate(body) if isinstance(s, ast.ImportFrom) and 'PV' in [a.asname for a in s.names])
    code = compile(ast.Module(body=body[at:-1], type_ignores=[]), 'build', 'exec')

    def build(cd):
        got = []
        exec(code, dict(vars(DS), cell=CELL, cell_dir=cd, run=types.SimpleNamespace(run_id='r1', commit='c1'),
                        u=types.SimpleNamespace(add_output=lambda p, cls, **k: got.append((p, cls)), refuse=_refuse)))
        return got
    cd = cell('build')
    got = build(cd)
    rec = PV.read(cd) if os.path.exists(PV.path_of(cd)) else {}
    check('the build writes the record (basis build, its run and commit) and lists it as an output; the gate passes',
          got == [(PV.path_of(cd), 'provisional_identity')] and gate(cd) is None
          and [rec.get(k) for k in ('basis', 'run_id', 'commit')] == ['build', 'r1', 'c1'], (got, rec, gate(cd)))
    cd = cell('build_bad')
    fits_file(f'{cd}/coadd_provisional/{V_NAME}', 5, 2)
    ok, why = raises(lambda: build(cd), 'do not agree', V_NAME)
    check('a build whose files and record do not agree is refused, no record written',
          ok and not os.path.exists(PV.path_of(cd)), why)


def _refuse(why):
    raise DS.Refusal(why)


def test_admission_input():
    """admit_stages.admit_inputs with its other sources stubbed (no night, no screen, done prep and flow records)."""
    import argparse
    from unittest import mock
    from exopipe.phase3.lib.masters import admit as A
    cd = identified('admission')
    done = dict(status='done', run_id='p', meta=dict(admit=dict(admit_prep_record='p')))
    with mock.patch.object(AS, 'prep_inputs', lambda *a, **k: ([], {}, [])), mock.patch.object(R, 'load_record', lambda *a: done), \
            mock.patch.object(A, 'screen_inputs', lambda *a: []):
        inputs = AS.admit_inputs(CELL, argparse.Namespace(deep_installed_root=os.path.dirname(cd)), None, f'{ROOT}/out_adm')[1]
    check('the identity record is an input of the admission, with the two files it names', {PV.path_of(cd)} | {
        f'{cd}/coadd_provisional/{n}' for n in (I_NAME, V_NAME)} <= set(inputs), inputs)


def test_pin():
    c = CFG.masters_admit
    check('no override may change the evidence table or its sha1', CFG.protected('masters_admit.PROVISIONAL_EVIDENCE')
          and CFG.protected('masters_admit.PROVISIONAL_EVIDENCE_SHA1'))
    if os.path.exists(c.PROVISIONAL_EVIDENCE):
        sha1 = IP.sha1_file(c.PROVISIONAL_EVIDENCE)
        check('the committed sha1 is that of the evidence table', sha1 == c.PROVISIONAL_EVIDENCE_SHA1, sha1)
    else:
        print(f'not compared: {c.PROVISIONAL_EVIDENCE} is not on this machine')


def test_install_output():
    import inspect
    from exopipe.phase3.lib.install import install as PI, steps_deep as ISD
    check('the install and the recover both list it (each run on a synthetic cell in test_install.py)',
          'add_identity_output(u, plan.cdir)' in inspect.getsource(ISD.install_cell)
          and 'add_identity_output(u, roots.cdir(cell))' in inspect.getsource(ISD.recover_cell))
    got = []

    class _U:
        def add_output(self, p, cls, **k):
            got.append((p, cls))
    cd = identified('build_root')
    landed = os.path.join(ROOT, 'landed', CELL)
    shutil.copytree(cd, landed)                  # phase3_install copies coadd_provisional/ and the stage-2 records
    ISD.add_identity_output(_U(), landed)
    ISD.add_identity_output(_U(), cell('install_none'))
    check('install: the record is an output of the install unit where it landed, its content test passes there; a cell '
          'without one adds none; the folder and the records travel together', got == [(PV.path_of(landed), 'provisional_identity')]
          and content(landed) and 'coadd_provisional' in PI.CELL_DIRS and 'residuals_provisional.csv' in PI.CELL_TOP
          and 'stage2_verdict.csv' in PI.CELL_FILES, got)
    os.remove(f'{landed}/coadd_provisional/{V_NAME}')
    check('install: a copy that lost a file fails the content test', not content(landed))


TESTS = (test_gate, test_compute, test_from_evidence, test_stage, test_resume, test_build_writes, test_admission_input, test_pin,
         test_install_output)


def run():
    global ROOT
    ROOT = tempfile.mkdtemp(prefix='provisional_identity_')
    try:
        for t in TESTS:
            t()
    finally:
        shutil.rmtree(ROOT, ignore_errors=True)
    print(f'{N[0] - len(FAILS)} of {N[0]} checks passed' + (f'; FAILED: {FAILS}' if FAILS else ''))
    return 1 if FAILS else 0


def test_masters_provisional_identity():
    assert run() == 0, FAILS


for _t in TESTS:
    _t.__test__ = False                          # they need ROOT: run() calls them, pytest collects the one above


if __name__ == '__main__':
    sys.exit(run())
