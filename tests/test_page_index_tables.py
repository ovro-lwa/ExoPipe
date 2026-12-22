#!/usr/bin/env python3
"""Tests of which folders a run's page index must hold (content tests detections_index.folders_cover_catalogs and records_current,
lib/serve/tests.py): data-free, plain checks, runnable with python, a few seconds. Each run works in a new temp directory and
leaves it there.

    NUMPY_MADVISE_HUGEPAGE=0 /opt/devel/pipeline/envs/py38_orca_nkosogor/bin/python3 tests/test_page_index_tables.py
    ... tests/test_page_index_tables.py --real /fast/gh/main/phase3/Run_P3S5 /data07/gh/phase3/transients/Run_SLSTB
        (by hand, read-only: the two content tests on the served runs' own page indexes, beside the real registry)

The catalog step's per-tier tables (source_catalogs_<Stokes>_<tier>) carry the builder's own folder numbers, which never exist on
disk; the tables a page reads carry the folders the pages step wrote. Until 2026-12-22 the test demanded a folder for every row of
every table, so no page index of a real deep or 10-minute run could pass it.

1. the tables a page reads are the pages' own definition (serve.PAGES), equal to what every page's server argv names;
2. a deep and a 10-minute run whose per-tier folders do not exist pass, with the absent folders counted per table;
3. each table a page reads still needs every folder; a table that nobody declared does too;
4. a table a page reads that the index does not record, and a registered page of the run that reads a table the pages'
   definition does not name, fail (its arguments in two words or in one, --catalog-dir=X); a page's table that is a symbolic link
   to a per-tier table needs its folders; an unreadable registry fails; the registration is by the run's name, on a version too;
5. a per-tier folder is recorded as the disk has it;
6. records_current samples only folders a page opens, and names one that is gone.
7. sources_listed (the served_page test): an index that the review server sends in parts, as it does above 5000 sources, is read to
   its last part, on a page's own port and at /p/<id>/ on the hub; a source missing from a part, a part that does not answer and a
   server that repeats the first part fail.
"""
import argparse
import csv
import glob
import gzip
import hashlib
import http.server
import json
import os
import sys
import tempfile
import threading
import time
import urllib.parse

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
TMP = tempfile.mkdtemp(prefix='exopipe3_tests_page_index_tables_')

from exopipe.phase3.config import CFG                                               # noqa: E402
from exopipe.phase3.lib.serve import flow, plan as planmod, procs, scripts, tests as content  # noqa: E402

S = CFG.serve
N, FAILED = [0], []
NO_REGISTRY = os.path.join(TMP, 'no_registry')


def check(what, ok, detail=''):
    N[0] += 1
    print(f'{"ok  " if ok else "FAIL"}  {what}' + ('' if ok else f'  {str(detail)[:1500]}'), flush=True)
    if not ok:
        FAILED.append(what)
        assert 'PYTEST_CURRENT_TEST' not in os.environ, what          # run as a script the checks are counted at the end


def survivors(run, table, rds, band='Red'):
    """<run>/<table>/<band>_sources_survivors.csv, one row per review_dir."""
    os.makedirs(f'{run}/{table}', exist_ok=True)
    with open(f'{run}/{table}/{band}_sources_survivors.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, ['source_id', 'band', 'review_dir'])
        w.writeheader()
        w.writerows(dict(source_id=f'J{i:04d}', band=band, review_dir=rd) for i, rd in enumerate(rds))


def folder(run, rd):
    os.makedirs(f'{run}/{rd}')
    with open(f'{run}/{rd}/detections.csv', 'w') as f:
        f.write('cand_id,snr\nc1,7\n')
    open(f'{run}/{rd}/rank1_x.png', 'wb').close()


def index(run, leave_out=(), flip=()):
    """<run>/page_index as build_detections_index.py writes it: a record per review_dir of every survivors catalog, {"d": false}
    for a folder that is not there; ``leave_out`` catalogs (relative) not recorded, ``flip`` folders recorded the other way."""
    cats = sorted({os.path.realpath(p) for pat in ('source_catalogs*', '*/source_catalogs*')
                   for p in glob.glob(f'{run}/{pat}/*_sources_survivors.csv')} - {os.path.realpath(f'{run}/{c}') for c in leave_out})
    shards, n_det = {}, 0
    for rd in sorted({r['review_dir'] for c in cats for r in csv.DictReader(open(c))}):
        d = f'{run}/{rd}'
        rec, stats = dict(d=False, t=None, n=[], m=[], a=False), [None, [], []]
        if os.path.isdir(d):
            st, png = os.stat(f'{d}/detections.csv'), os.stat(f'{d}/rank1_x.png')
            rec = dict(d=True, t=open(f'{d}/detections.csv').read(), n=['rank1_x.png'], m=[png.st_mtime], a=False)
            stats = [[st.st_size, st.st_mtime_ns], [[png.st_size, png.st_mtime_ns]], ['rank1_x.png']]
            n_det += 1
        if rd in flip:
            rec['d'] = not rec['d']
        shards.setdefault(os.path.dirname(rd), []).append(
            f'{rd}\t{json.dumps(stats, separators=(",", ":"))}\t{json.dumps(rec, separators=(",", ":"))}\n')
    os.makedirs(f'{run}/page_index', exist_ok=True)
    sh = {}
    for i, (parent, lines) in enumerate(sorted(shards.items())):
        p = f'{run}/page_index/shard_{i:03d}.tsv.gz'
        with gzip.open(p, 'wt', encoding='UTF-8', newline='\n') as f:
            f.writelines(lines)
        sh[parent] = dict(file=os.path.basename(p), n_folders=len(lines),
                          n_det_rows=sum('"d":true' in x for x in lines) if not flip else 0,
                          sha256=hashlib.sha256(open(p, 'rb').read()).hexdigest())
    man = dict(format=S.PAGE_INDEX_FORMAT, run_dir=run, encoding='UTF-8', n_errors=0, started_ns=time.time_ns() - 10 ** 9,
               created_utc='now', n_folders=sum(e['n_folders'] for e in sh.values()),
               n_det_rows=sum(e['n_det_rows'] for e in sh.values()), shards=sh,
               catalogs={c: dict(size=os.stat(c).st_size, mtime_ns=os.stat(c).st_mtime_ns) for c in cats})
    with open(f'{run}/page_index/manifest.json', 'w') as f:
        json.dump(man, f)
    return f'{run}/page_index/manifest.json'


READ = {'deep': ('source_catalogs', 'source_catalogs_I', 'source_catalogs_V', 'views/source_catalogs_I_multi',
                 'views/source_catalogs_V_multi'),
        'sublst': ('source_catalogs', 'source_catalogs_I', 'source_catalogs_V', 'source_catalogs_I_multi', 'source_catalogs_V_multi')}
OWN = {'deep': [f'source_catalogs_{ST}_{t}' for ST in 'IV' for t in ('sb', 'wb', 'fsb', 'fwb')],
       'sublst': [f'source_catalogs_{ST}_{t}' for ST in 'IV' for t in ('sb', 'wb')]}


def make_run(name, tier, sub=''):
    """A run as the catalog, pages and view stages leave it: each table a page reads names one folder of its own and one shared by
    all, all there; each per-tier table names two folders of the builder's numbering, none there."""
    run = os.path.join(TMP, name, sub, f'Run_{name}')
    folder(run, 'candidates/I/rank0001_shared')
    for t in READ[tier]:
        rd = f'candidates/{t.replace("/", "_")}/rank0002_x'
        folder(run, rd)
        survivors(run, t, ['candidates/I/rank0001_shared', rd])
    for t in OWN[tier]:
        survivors(run, t, [f'candidates/Red/rank{i:04d}_{t}' for i in (1, 2)])
    return run


def cover(run, **k):
    k.setdefault('registry', NO_REGISTRY)
    return content.folders_cover_catalogs(f'{run}/page_index/manifest.json', run=run, **k)


def test_definition():
    o_ops, o_int = scripts.ops_root, scripts.interpreter
    scripts.ops_root, scripts.interpreter = (lambda: '/x/ops'), (lambda key='default': sys.executable)   # no site file needed
    try:
        _definition()
    finally:
        scripts.ops_root, scripts.interpreter = o_ops, o_int


def _definition():
    want = {content.SERVER_CATALOG_DIR}
    n = 0
    for tier, run in (('deep', 'TEST'), ('sublst', None), ('snapshot', 'Run_SNAPTEST_20300101')):
        for fam in ('review', 'pinned'):
            if fam == 'pinned' and tier == 'snapshot':
                continue
            a = argparse.Namespace(tier=tier, run_label=run, port_offset=0, pages=None, stokes=None, lsts=None, label='x', source=None,
                                   family=fam, forced_tag=None, restart=None, stop=None)
            p = planmod.make(a, f'{TMP}/plan_{tier}_{fam}')
            for pg in p.pages:
                av = p.argv(pg, '2030-01-01 00:00')
                for flag in ('--catalog-dir', '--mchain-catalog-dir'):
                    c = procs.argv_value(av, flag)
                    if c:
                        n += 1
                        want.add(os.path.relpath(c, procs.argv_value(av, '--run')))
    got = content.page_tables()
    check(f'the tables a page reads hold every catalog directory the {n} server arguments of the deep, 10-minute and snapshot pages '
          f'name', n >= 14 and want <= got, sorted(want - got))
    for tier in READ:
        check(f'{tier}: its page tables are among them, none of its per-tier tables is',
              set(READ[tier]) <= got and not set(OWN[tier]) & got and set(OWN[tier]) <= content.builder_tables(),
              (sorted(got), sorted(content.builder_tables())))


def test_absent_builder_folders():
    for tier in READ:
        run = make_run(f'plain_{tier}', tier)
        mf = index(run)
        ok, _, detail = cover(run)
        n = 2 * len(OWN[tier])
        check(f'{tier}: a run whose {n} per-tier folders do not exist passes, and the detail counts them per table',
              ok and f'{n} folders named only by the per-tier tables' in detail and all(f'{t} 2' in detail for t in OWN[tier]), detail)
        survivors(run, OWN[tier][0], ['candidates/I/rank0001_shared', 'candidates/Red/rank0005_y'])
        read, own = content._catalog_dirs(json.load(open(index(run))), run)
        check(f'{tier}: a folder that a page\'s table and a per-tier table both name is one a page opens, and in one set only',
              'candidates/I/rank0001_shared' in read and own.get('candidates/Red/rank0005_y') == OWN[tier][0]
              and not read & set(own), sorted(read & set(own)))
        o_dir, S.TWO_PORT_DIR = S.TWO_PORT_DIR, NO_REGISTRY
        try:
            why = flow._index_current(run)
        finally:
            S.TWO_PORT_DIR = o_dir
        check(f'{tier}: the serve\'s own question (flow._index_current: all three tests, as the publish asks) calls it current',
              why == '' and content.manifest_current(mf, run=run)[0], why)


def test_page_tables_strict():
    for tier in READ:
        for t in READ[tier]:
            run = make_run(f'gone_{tier}_{t.replace("/", "_")}', tier)
            rd = f'candidates/{t.replace("/", "_")}/rank0002_x'
            os.rename(f'{run}/{rd}', f'{run}/aside')
            index(run)
            ok, n, detail = cover(run)
            check(f'{tier}: a folder of {t} that is not there fails', not ok and n == 1 and f"1 recorded as not a folder, e.g. ['{rd}']"
                  in detail, detail)
    run = make_run('undeclared', 'deep')
    survivors(run, 'source_catalogs_I_new', ['candidates/Red/rank0009_new'])
    index(run)
    ok, _, detail = cover(run)
    check('a table that neither the pages nor the view builders declare needs its folders too',
          not ok and '1 recorded as not a folder' in detail and 'rank0009_new' in detail, detail)
    for what in ('directory', 'file'):
        run = make_run(f'linked_{what}', 'deep')
        t, f = f'{run}/views/source_catalogs_I_multi', 'Red_sources_survivors.csv'
        if what == 'directory':
            os.rename(t, f'{run}/aside')
            os.symlink('../source_catalogs_I_fsb', t)
        else:
            os.rename(f'{t}/{f}', f'{run}/aside')
            os.symlink(f'../../source_catalogs_I_fsb/{f}', f'{t}/{f}')
        index(run)
        ok, _, detail = cover(run)
        check(f'a page\'s table that is a symbolic link to a per-tier table ({what}) needs that table\'s folders', not ok
              and '2 recorded as not a folder' in detail and '_source_catalogs_I_fsb' in detail, detail)
    o_pages = S.PAGES
    S.PAGES = {**o_pages, ('deep', 'new'): dict(o_pages[('deep', 'I')], mchain_catalog='source_catalogs_I_fsb')}
    try:
        run = make_run('newpage', 'deep')
        index(run)
        ok, _, detail = cover(run)
        check('a page of serve.PAGES that reads a per-tier table makes every folder of that table required',
              not ok and '2 recorded as not a folder' in detail and '_source_catalogs_I_fsb' in detail, detail)
    finally:
        S.PAGES = o_pages


def registry(name, entries, text=None):
    d = os.path.join(TMP, 'registry_' + name)
    os.makedirs(d)
    for f in (S.TWO_PORT_REGISTRY, S.TWO_PORT_REGISTERED):
        with open(f'{d}/{f}', 'w') as h:
            h.write(text if text is not None and f == S.TWO_PORT_REGISTERED else
                    json.dumps({'pages': entries if f == S.TWO_PORT_REGISTERED else []}))
    return d


def entry(pid, run, *argv):
    return dict(id=pid, argv=['--run', run, *argv])


def test_which_tables():
    run = make_run('reg', 'deep', sub='Run_reg.versions/20300101T000000Z')      # a version: the pages are registered on the pointer
    ptr = '/pointer/transients/Run_reg'
    index(run, leave_out=('views/source_catalogs_I_multi/Red_sources_survivors.csv',))
    ok, _, detail = cover(run)
    check('a table a page reads that the index does not record fails',
          not ok and "1 catalogs a page reads are not in the index, e.g. ['views/source_catalogs_I_multi/Red_sources_survivors.csv']"
          in detail, detail)
    index(run)
    good = registry('good', [entry('p1', ptr, '--catalog-dir', f'{ptr}/source_catalogs_I', '--mchain-catalog-dir',
                                   f'{ptr}/views/source_catalogs_I_multi'), entry('p2', ptr), dict(id='site', path='/s/x/'),
                             entry('p3', '/pointer/transients/Run_other', '--catalog-dir',
                                   '/pointer/transients/Run_other/source_catalogs_I_sb')])
    ok, _, detail = cover(run, registry=good)
    check('registered pages of the run that read the declared tables pass; another run\'s page does not count', ok, detail)
    check('registered_tables: by the name of the run, with the server\'s own directory where a page names none',
          content.registered_tables(run, good) == {'source_catalogs_I': ['p1'], 'views/source_catalogs_I_multi': ['p1'],
                                                   'source_catalogs': ['p2']}, content.registered_tables(run, good))
    for flag in ('--catalog-dir', '--mchain-catalog-dir'):
        bad = registry('bad' + flag, [entry('p9', ptr, '--catalog-dir', f'{ptr}/source_catalogs_I', flag, f'{ptr}/source_catalogs_I_sb')
                                      if flag != '--catalog-dir' else entry('p9', ptr, flag, f'{ptr}/source_catalogs_I_sb')])
        ok, _, detail = cover(run, registry=bad)
        check(f'a registered page of the run that reads a per-tier table ({flag}) fails and is named',
              not ok and 'a registered page reads a table that no page of serve.PAGES names' in detail
              and 'source_catalogs_I_sb (page p9)' in detail, detail)
    for what, argv in (('--catalog-dir=', ['--run', ptr, f'--catalog-dir={ptr}/source_catalogs_I_sb']),
                       ('--mchain-catalog-dir=', ['--run', ptr, f'--mchain-catalog-dir={ptr}/source_catalogs_I_sb']),
                       ('--run=', [f'--run={ptr}', '--catalog-dir', f'{ptr}/source_catalogs_I_sb'])):
        ok, _, detail = cover(run, registry=registry('oneword' + what, [dict(id='p9', argv=argv)]))
        check(f'the same with {what}<value> written in one word', not ok and 'source_catalogs_I_sb (page p9)' in detail, detail)
    argv = ['--run', '/a/R', '--port=8766', '--queue-dir=/q', '--note=a=b', '--last']
    got = [procs.argv_value(argv, f) for f in ('--run', '--port', '--queue-dir', '--note', '--queue', '--last')]
    check('an argument is read whole in both forms; another flag that begins the same and a flag without a value give none',
          got == ['/a/R', '8766', '/q', 'a=b', None, None], got)
    ok, n, detail = cover(run, registry=registry('torn', [], text='{"pages": ['))
    check('a registry that cannot be read fails (which pages read what is unknown)',
          not ok and n is None and detail.startswith('the registered pages of the run: JSONDecodeError'), detail)


def test_builder_folder_records():
    rd = 'candidates/Red/rank0001_source_catalogs_I_sb'
    run = make_run('there', 'deep')
    folder(run, rd)
    index(run)
    ok, _, detail = cover(run)
    check('a per-tier folder that is there and recorded so passes', ok and '15 folders named only' in detail, detail)
    index(run, flip=(rd,))
    ok, _, detail = cover(run)
    check('a per-tier folder that is there and recorded as absent fails', not ok and '1 folders of the per-tier tables recorded other '
          'than the disk has them' in detail and rd in detail, detail)
    run = make_run('notthere', 'deep')
    index(run, flip=(rd,))
    ok, _, detail = cover(run)
    check('a per-tier folder that is not there and recorded as a folder fails', not ok and '1 folders of the per-tier tables recorded '
          'other than the disk has them' in detail and rd in detail, detail)
    run = make_run('unindexed', 'deep')
    index(run)
    survivors(run, 'source_catalogs_I_sb', [rd, 'candidates/Red/rank0003_later'])
    ok, _, detail = cover(run)
    check('a per-tier folder that the index does not hold fails', not ok and "1 catalog folders not indexed, e.g. "
          "['candidates/Red/rank0003_later']" in detail, detail)


def test_records_current():
    run = make_run('records', 'sublst')
    mf = index(run)
    ok, _, detail = content.records_current(mf)
    check('records_current: every folder a page opens is read again, none of the absent per-tier ones',
          ok and detail.startswith(f'{len(READ["sublst"]) + 1} of {len(READ["sublst"]) + 1} catalog folders'), detail)
    rd = 'candidates/source_catalogs_V/rank0002_x'
    os.rename(f'{run}/{rd}', f'{run}/aside')
    ok, n, detail = content.records_current(mf)
    check('records_current: a folder that is gone since the index fails and is named', not ok and n == 1
          and detail == f'{rd}: cannot be read now (FileNotFoundError)', detail)


class Index(http.server.BaseHTTPRequestHandler):
    """An index of sources in parts of 10 rows, its pager as classify_transients.App._pager writes it. The server's ``mode``:
    'parts', 'gone' (part 3 answers 404), 'repeats' (?page= is ignored). Its ``at`` is the path of the index: '/' on a page's own
    port, '/p/<id>/' on the hub's, which serves another page's index everywhere else."""
    def do_GET(self):
        u = urllib.parse.urlsplit(self.path)
        if u.path != self.server.at:
            return self.answer(b'<a href="/source/J9999">J9999</a>')
        ids, k = self.server.ids, int(urllib.parse.parse_qs(u.query).get('page', ['1'])[0])
        npg = max(1, -(-len(ids) // 10))
        if self.server.mode == 'gone' and k == 3:
            return self.send_error(404)
        k = 1 if self.server.mode == 'repeats' else k
        link = lambda p, lab: f'<a class="btn" href="?{urllib.parse.urlencode({"page": p})}">{lab}</a>'
        near = sorted({q for q in (1, k - 1, k, k + 1, npg) if 1 <= q <= npg})
        pager = '' if npg == 1 else ' '.join(f'<b class="chip">page {q} of {npg}</b>' if q == k else link(q, q) for q in near)
        body = (pager + ''.join(f'<tr><td><a href="/source/{urllib.parse.quote(s)}">{s}</a></td></tr>'
                                for s in ids[(k - 1) * 10:k * 10])).encode()
        self.answer(body)

    def answer(self, body):
        self.send_response(200)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def test_sources_listed_in_parts():
    srv = http.server.HTTPServer(('127.0.0.1', 0), Index)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    rec = os.path.join(TMP, 'served_page.json')

    def listed(n, mode='parts', expected=None, page=None):
        srv.ids, srv.mode, srv.at = [f'J{i:04d}+01' for i in range(n)], mode, f'/p/{page}/' if page else '/'
        port = srv.server_address[1]
        json.dump({**(dict(registered=True, listener=port, id=page, port=1) if page else dict(port=port)), 'program': 'classify',
                   'expected_kind': 'app', 'expected_sources': n if expected is None else expected}, open(rec, 'w'))
        return content.sources_listed(rec)
    try:
        for n in (7, 43):
            r = listed(n, page='p8768')
            check(f'sources_listed: the index of a registered page, {n} sources, is read at /p/<id>/ on the hub, every part of it',
                  r[:2] == (True, n) and ('in 5 parts of the index' in r[2]) == (n == 43), r)
        r = listed(43, 'gone', page='p8768')
        check('sources_listed: a part of a registered page that does not answer fails', r[:2] == (False, 404)
              and 'part 3 of 5' in r[2], r)
        for n in (0, 9, 10):
            r = listed(n)
            check(f'sources_listed: an index of {n} sources in one part', r[:2] == (True, n) and 'parts' not in r[2], r)
        for n in (11, 43, 70):
            r = listed(n)
            check(f'sources_listed: an index of {n} sources in {-(-n // 10)} parts is read to its last part',
                  r[:2] == (True, n) and f'in {-(-n // 10)} parts of the index' in r[2], r)
        r = listed(43, expected=44)
        check('sources_listed: a source in no part fails', r[:2] == (False, 43) and 'expected 44' in r[2], r)
        r = listed(43, expected=42)
        check('sources_listed: a source more than expected fails', r[:2] == (False, 43), r)
        r = listed(43, 'gone')
        check('sources_listed: a part that does not answer fails and is named', r[:2] == (False, 404) and 'part 3 of 5' in r[2], r)
        r = listed(43, 'repeats')
        check('sources_listed: a server that repeats the first part fails', r[:2] == (False, 10), r)
    finally:
        srv.shutdown()
        srv.server_close()


def real(runs):
    """By hand, read-only: the content tests on served runs, beside the registry the two-port server reads."""
    for run in runs:
        mf = os.path.join(run, 'page_index', 'manifest.json')
        man = json.load(open(mf))
        read, own = content._catalog_dirs(man, run)
        there = sum(os.path.isdir(os.path.join(run, rd)) for rd in read)
        check(f'{run}: {len(read)} folders of the tables a page reads, all there', there == len(read), there)
        check(f'{run}: {len(own)} folders named only by the per-tier tables, none there (what this fix is for)',
              own and not any(os.path.isdir(os.path.join(run, rd)) for rd in own))
        reg = content.registered_tables(run)
        check(f'{run}: its registered pages read {len(reg)} tables, all of the pages\' own definition: '
              + '; '.join(f'{t} ({", ".join(p)})' for t, p in sorted(reg.items())), reg and set(reg) <= content.page_tables(), reg)
        for t in (content.manifest_current, content.folders_cover_catalogs, content.records_current):
            t0 = time.time()
            ok, _, detail = t(mf, run=run)
            check(f'{run}: {t.__name__}: {detail} [{time.time() - t0:.1f} s]', ok, detail)


def main():
    if sys.argv[1:2] == ['--real']:
        real(sys.argv[2:])
    else:
        for t in (test_definition, test_absent_builder_folders, test_page_tables_strict, test_which_tables, test_builder_folder_records,
                  test_records_current, test_sources_listed_in_parts):
            t()
    print(f'{N[0] - len(FAILED)} of {N[0]} checks passed; working directory {TMP}')
    return 1 if FAILED else 0


if __name__ == '__main__':
    sys.exit(main())
