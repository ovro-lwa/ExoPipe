#!/usr/bin/env python3
"""The 10-minute switch's placing of a staged build (lib/catalog/place_staged; docs/specs/tenmin_switch.md step 5): what is
rewritten and what is kept, each condition that refuses, a kill before every file operation of a run with the next run
finishing it to the same result, and the gates that hold until its record is done. Standard library; every root is a scratch
directory (the configuration patched). The exact elevations need production's modules: stubbed here, run on the real staged
builds in the sandbox check.
"""
import contextlib
import csv
import glob
import hashlib
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from exopipe.phase3.config import CFG                                                     # noqa: E402
from exopipe.phase3.core import record, validate                                          # noqa: E402
from exopipe.phase3.lib.catalog import place_staged as PS, tests_sublst as CT, tier_sublst as TS   # noqa: E402
from exopipe.phase3.lib.search import sublst_switch as SW                                 # noqa: E402

UTC = '2026-12-24T01:02:03Z'
CAND = 'I1_20h_2025-04-14T00_18MHz_0000'
NOISE = 'lst,band,stokes,noise\n20h,18MHz,I,1.5\n'
CELL = '20h_18MHz_I'
FREE = contextlib.nullcontext


def write(root, rel, text):
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w', newline='') as f:
        f.write(text)
    os.utime(p, ns=(10 ** 18, 10 ** 18 + 7))
    return p


def edit(p, old, new):
    with open(p, newline='') as f:
        s = f.read()
    assert s.count(old) >= 1, (p, old)
    write('/', p[1:], s.replace(old, new))


def code_now():
    files = {}
    code = record.code_fingerprint(files=files)
    return {k: v for k, v in code.items() if k.startswith('exopipe.phase3.')}, files


@contextlib.contextmanager
def patched(*items):
    saved = [(o, k, getattr(o, k)) for o, k, _v in items]
    try:
        for o, k, v in items:
            setattr(o, k, v)
        yield
    finally:
        for o, k, v in reversed(saved):
            setattr(o, k, v)


DECISIONS = '''lst,subband,date,verdict,reason
20h,Red,2025-04-14,exclude,bad flow
04h,Red,2025-04-14,exclude,bad flow
20h,Green,2025-04-15,keep,looked at
'''


class World:
    """Production's catalog root and quarantine, and a staged build of 20h beside them, all under one scratch directory."""

    def __init__(self, lst='20h'):
        self.d = tempfile.mkdtemp(prefix='place_staged_', dir=os.environ.get('EXOPIPE3_TEST_SCRATCH'))
        self.lst, self.sfx = lst, TS.sfx_of(lst, 'B')
        self.fp = os.path.join(self.d, 'prod')
        self.cat = os.path.join(self.fp, 'sublst_catalogs')
        os.makedirs(self.cat)
        self.lock = write(self.fp, 'sublst_heavy.lock', '')
        self.U = os.path.join(self.cat, f'catalog_{self.sfx}')
        self.staged = os.path.join(self.d, 'staging', 'c1', f'catalog_{self.sfx}')
        s = CFG.search_sublst
        self.decisions = write(self.d, 'clv15/data_decisions.csv', DECISIONS)
        self.items = [(CFG.paths, 'DATA_DECISIONS', self.decisions),
                      (CFG.paths, 'SNAPSHOT_GPU_FRAME_CELLS', write(self.d, 'gpu_cells.txt', '20h 2025-04-14\n')),
                      (CFG.catalog_sublst, 'CAT_ROOT', self.cat), (s, 'SWITCH_CAT_QUARANTINE', os.path.join(self.fp, '_quarantine')),
                      (CFG.catalog_conform, 'REBUILD_NOISE_MD5', {f'{lst}_B': hashlib.md5(NOISE.encode()).hexdigest()}),
                      (PS, 'elevation_problems', lambda D: []), (SW, 'utc', lambda: UTC), (CFG, 'allow_key', None)]

    def __enter__(self):
        self.ctx = patched(*self.items)
        self.ctx.__enter__()
        self.lay = PS.layout(self.lst)
        write(self.lay['old'], 'conform_table_noise.csv', NOISE)
        self.cell_table = write(self.d, 'cells/master_catalog.csv', 'a,b\n1,2\n')
        self.build(self.staged)
        return self

    def __exit__(self, *a):
        self.ctx.__exit__(*a)

    def build(self, U, commit='aaaa1111', code=None, own=None):
        """A finished all-nights build in ``U``, its own paths written as ``own`` (default U: not copied since)."""
        own, cid = own or U, CAND.replace('20h', self.lst)
        side = f'{own}/_side'
        coll, att = f'collect_{self.sfx}', f'collect_{self.sfx}/x_collect/attempts/{CELL}_x'
        write(U, 'master_catalog.csv', f'cand_id,lst\n{cid},{self.lst}\n')
        write(U, 'master_catalog_asrun.csv', f'cand_id,lst\n{cid},{self.lst}\nREMOVED,{self.lst}\n')
        write(U, 'master_catalog_removed.csv', f'cand_id,lst\nREMOVED,{self.lst}\n')
        write(U, TS.RULE3_KEPT, f'cand_id\n{cid}\nREMOVED\n')
        write(U, 'conform_table_noise.csv', NOISE)
        write(U, 'merge_provenance.csv', f'cell,attempt_dir,merged_utc\r\n{CELL},{side}/{att},2026-12-23T00:00:00Z\r\n')
        write(U, 'refusals_provenance.csv', f'cell,source_attempts\n{CELL},{side}/{att};{side}/{att}2\n')
        write(U, 'fit_positions_record.csv', f'cand_id,frame,cutout,note\n{cid},{own}/iresid/{CELL}/t.fits,'
                                             f'{own}/candidates/{cid}/{cid}_resid.fits,"a, b"\n')
        write(U, 'fit_positions_summary.json', json.dumps(dict(catalogue=own, out=f'{own}/master_catalog.csv', rows=1,
                                                               seconds=3.5), indent=1))
        write(U, 'pertie/pertie_frame_fits.csv', f'image,ref_ra,ref_dec,status\n{side}/catalog_sublst_{self.lst}_B_scratch/'
                                                 f'sublst_pertie_scratch/pertie_frames_q/t.fits,1,2,ok\n')
        write(U, 'pertie/pertie_detections.csv', 'cand_id\n')
        write(U, 'pertie/pertie.log', f'start {own}\n')
        write(U, 'catalogs.log', f'2026 CATALOG {own}\n')
        write(U, f'candidates/{cid}/{cid}_resid.fits', 'pixels')
        write(U, f'_side/{att}/fit_positions.csv', 'a\n1\n')
        write(U, f'_side/state_{self.sfx}/published_I.csv', 'a\n1\n')
        write(U, f'_side/sublst_catalog_chain_{self.sfx}.log', f'CHAIN-START {own}\n')
        write(U, f'_side/sublst_parentcheck_{self.lst}.txt', 'ok\n')
        write(U, '_side/sublst_heavy.lock', '')
        os.makedirs(f'{U}/_side/catalog_sublst_{self.lst}_B_scratch')
        os.makedirs(f'{U}/iresid')
        os.symlink(f'{side}/{att}', f'{U}/iresid/{CELL}')
        os.symlink('/lustre/somewhere/v110_out', f'{U}/_side/{coll}/v110')
        rd = f'{U}/_records/catalog'
        write(rd, '_runs/run1.json', json.dumps(dict(argv=['--out', own])))
        write(rd, f'{self.lst}_B/preflight.json', json.dumps(dict(plan=[f'U={own}']), indent=1, sort_keys=True))
        write(rd, f'{self.lst}_B/stage_fitpos/stage.json', json.dumps(dict(run_dir=own), indent=1, sort_keys=True))
        now, files = code_now()
        old = os.path.join(self.cat, f'catalog_{self.sfx}', 'conform_table_noise.csv')
        prov = f'{own}/merge_provenance.csv'
        for i, st in enumerate(PS.nine()):
            meta = dict(exclusions=TS._exclusions_fp(), legacy_code={}, plan=[f'{st}: U={own}'],
                        legacy_calls=[dict(argv=['x.py', own], log=f'{own}/catalogs.log')],
                        output_fingerprints={f'{own}/master_catalog.csv': record.fingerprint(f'{U}/master_catalog.csv')})
            if st == 'merge':
                meta['output_fingerprints'][prov] = record.fingerprint(f'{U}/merge_provenance.csv')
            if st == 'conform':
                meta.update(table_key_clamp='CONFORM-KEY-CLAMP done: 1 row', table_noise=f'from {own}',
                            table_noise_frozen_from=old, table_noise_md5=hashlib.md5(NOISE.encode()).hexdigest())
            if st in ('tie', 'tie-pulsars'):
                meta['pertie_clamp'] = ['PERTIE-CLAMP done a', 'PERTIE-CLAMP done b']
            inputs = {self.cell_table: record.fingerprint(self.cell_table),
                      f'{own}/master_catalog.csv': dict(size=1, mtime_ns=1, sha1='as the stage read it')}
            if st == 'conform':
                inputs[old] = record.fingerprint(os.path.join(self.lay['old'], 'conform_table_noise.csv'))
            r = dict(unit=f'{self.lst}_B.{st}', status='done', allow_key=TS.ALLNIGHTS_KEY, commit=commit, code=code or now,
                     code_files=files, site_sha1=getattr(CFG, 'site_sha1', None), config_overrides=[], waivers=[], meta=meta,
                     inputs=inputs, notes=[f'in {own}'], argv=['exopipe3 catalog', '--lsts', self.lst, '--out', own],
                     started=f'2026-12-23T0{i}:00:00Z',
                     finished=f'2026-12-23T0{i}:30:00Z', tests=[dict(name='csv_table.x', passed=True, path=f'{own}/a.csv')],
                     outputs=[{'path': f'{own}/master_catalog.csv', 'class': 'csv_table',
                               'ctx': dict(run_dir=own, tier='sublst')}])
            write(rd, f'{self.lst}_B.{st}.json', json.dumps(r, indent=1, sort_keys=True))
        return U

    def record(self, U, stage, change):
        p = f'{U}/_records/catalog/{self.lst}_B.{stage}.json'
        r = json.load(open(p))
        change(r)
        write('/', p[1:], json.dumps(r, indent=1, sort_keys=True))

    def run(self, control=None, staged=None, dry=False):
        args = types.SimpleNamespace(lsts=self.lst, tier='sublst', stages='place', place_staged=staged or self.staged,
                                     place_control=control)
        assert PS.wants(args) and PS.default_out(args) == self.lay['J']
        run = record.Run('catalog', ['exopipe3 catalog', 'place'], self.lay['J'], CFG, dry_run=dry)
        with contextlib.redirect_stdout(io.StringIO()):
            PS.run(args, run)
        return run.units[0] if run.units else None


def tree(*roots):
    """{path: what it is} of every entry: links by target, files by content and modification time."""
    out = {}
    for root in roots:
        for rel, kind, st, target in SW.walk(root):
            p = os.path.join(root, rel)
            out[p] = target if kind == 'link' else kind if kind == 'dir' else (open(p, 'rb').read(), st.st_mtime_ns)
    return out


def result(W):
    """The three production directories, the manifest and the plan."""
    J = W.lay['J']
    return dict(tree(*(d for d in W.lay['final'].values() if os.path.exists(d))),
                **{n: open(os.path.join(J, n)).read() for n in ('manifest.csv', 'plan.json') if os.path.exists(os.path.join(J, n))})


def refuses(W, text, untouched=True, **kw):
    before = tree(W.cat) if untouched else None
    u = W.run(**kw)
    assert u.status == 'refused' and text in u.reason, (text, u.status, u.reason)
    if untouched:                                   # the refusal's own record, and nothing else
        new = {p for p, v in tree(W.cat).items() if before.get(p) != v}
        assert all('/_records' in p or p in (W.lay['J'], os.path.dirname(W.lay['J'])) for p in new), new
        assert not any(os.path.exists(d) for d in W.lay['final'].values()) or before, u.reason
    return u


def test_what_is_placed():
    """every file at its place with the staged build's bytes, but the named paths; the records say where they come from"""
    for lst in ('20h', '19h'):                                      # 19h: catalog_B
        with World(lst) as W:
            before = tree(W.staged)
            u = W.run()
            assert u.status == 'done' and u.tests and all(t['passed'] for t in u.tests), (u.status, u.reason, u.tests)
            assert {t['name'] for t in u.tests} == {'placed_build.placed_build_as_listed', 'staged_rebuild.staged_rebuild_equal',
                                                    'the_nine_stages_content_tests', 'the_recorded_inputs'}, u.tests
            assert u.meta['data_decisions']['after'][0]['rows_compared'] is None, u.meta['data_decisions']     # the same file
            assert tree(W.staged) == before, 'the staged build changed'
            U, S, cid = W.U, W.staged, CAND.replace('20h', lst)
            coll, state = f'{W.cat}/collect_{W.sfx}', f'{W.cat}/state_{W.sfx}'
            att = f'{coll}/x_collect/attempts/{CELL}_x'
            text = lambda rel: open(f'{U}/{rel}', newline='').read()            # noqa: E731
            assert text('merge_provenance.csv') == f'cell,attempt_dir,merged_utc\r\n{CELL},{att},2026-12-23T00:00:00Z\r\n'
            assert text('refusals_provenance.csv') == f'cell,source_attempts\n{CELL},{att};{att}2\n'
            assert text('fit_positions_record.csv') == (f'cand_id,frame,cutout,note\n{cid},{U}/iresid/{CELL}/t.fits,'
                                                        f'{U}/candidates/{cid}/{cid}_resid.fits,"a, b"\n')
            assert json.loads(text('fit_positions_summary.json')) == dict(catalogue=U, out=f'{U}/master_catalog.csv', rows=1,
                                                                          seconds=3.5)
            assert text('pertie/pertie_frame_fits.csv').splitlines()[1] == \
                f'{W.fp}/sublst_pertie_scratch/pertie_frames_q/t.fits,1,2,ok'
            assert os.readlink(f'{U}/iresid/{CELL}') == att and os.path.isfile(f'{U}/iresid/{CELL}/fit_positions.csv')
            assert os.readlink(f'{coll}/v110') == '/lustre/somewhere/v110_out'
            assert os.listdir(state) == ['published_I.csv'] and not os.path.exists(f'{U}/_side')
            assert sorted(os.listdir(W.lay['built'])) == [f'sublst_catalog_chain_{W.sfx}.log', f'sublst_parentcheck_{lst}.txt']
            # every file that still names the staging root is one of those kept as built
            left = sorted(os.path.relpath(p, W.cat) for p, v in tree(W.cat).items() if S.encode() in (
                v[0] if isinstance(v, tuple) else str(v).encode()) and '/_placing/' not in p)
            rec = f'catalog_{W.sfx}/_records/catalog'
            assert left == sorted([f'catalog_{W.sfx}/catalogs.log', f'catalog_{W.sfx}/pertie/pertie.log', f'{rec}/_runs/run1.json',
                                   f'{rec}/{lst}_B/preflight.json'] + [f'{rec}/{lst}_B.{s}.json' for s in PS.nine()]), left
            r = json.load(open(f'{U}/_records/catalog/{lst}_B.conform.json'))
            assert r['placed'] == dict(source=S, commit='aaaa1111', built_utc='2026-12-23T04:30:00Z', placed_utc=UTC, journal=W.lay['J'],
                                       text=f'placed from {S}, built at aaaa1111, 2026-12-23T04:30:00Z'), r['placed']
            assert r['argv'][-1] == S and r['notes'] == [f'in {S}'] and r['meta']['plan'] == [f'conform: U={S}'] \
                and r['meta']['table_noise'] == f'from {S}' and r['meta']['legacy_calls'][0]['log'] == f'{S}/catalogs.log', r
            assert r['outputs'][0]['path'] == f'{U}/master_catalog.csv' and r['outputs'][0]['ctx']['run_dir'] == U, r['outputs']
            assert r['tests'][0]['path'] == f'{U}/a.csv' and r['meta']['table_noise_frozen_from'] == \
                f'{W.lay["old"]}/conform_table_noise.csv', r
            assert set(r['inputs']) == {W.cell_table, f'{U}/master_catalog.csv', f'{W.lay["old"]}/conform_table_noise.csv'}, r['inputs']
            # the recorded fingerprints are those of the placed files, the rewritten ones included: a later stage's --from
            # reads this directory as if it had been built here
            for st in PS.nine():
                for p, fp in json.load(open(f'{U}/_records/catalog/{lst}_B.{st}.json'))['meta']['output_fingerprints'].items():
                    assert p.startswith(U + '/') and fp == record.fingerprint(p), (st, p)
            assert TS.check_from(U, f'{lst}_B', TS.STAGES, len(PS.nine()), f'{U}/_records/catalog/{lst}_B', TS.IN_PLACE) == []
            assert TS.allnights_built_refusal(U) is None
            man = {r['path']: r for r in csv.DictReader(open(f'{W.lay["J"]}/manifest.csv'))}
            assert {r['how'] for r in man.values()} == {'copied', 'rewritten', 'as built', 'link'}, man
            for p, r in man.items():
                if r['how'] != 'link':
                    b = open(p, 'rb').read()
                    assert r['sha256'] == hashlib.sha256(b).hexdigest() and r['sha256_source'] == hashlib.sha256(
                        open(r['source'], 'rb').read()).hexdigest() and int(r['bytes']) == len(b), r
                    assert os.stat(p).st_nlink == 1 and (r['sha256'] == r['sha256_source']) == (r['how'] != 'rewritten'), r
            # the same command again: everything read again, nothing changed
            now = result(W)
            u = W.run()
            assert u.status == 'done' and result(W) == now, (u.status, u.reason)


def test_a_copied_build():
    """a staged build copied since it was made: its files name the directory it was built in"""
    with World() as W:
        shutil.rmtree(W.staged)
        built = os.path.join(W.d, 'gone', 'c0', 'catalog_20h_B')
        W.build(W.staged, own=built)
        u = W.run()
        assert u.status == 'done', u.reason
        assert not [p for p, v in tree(W.U).items() if isinstance(v, tuple) and b'/gone/' in v[0]
                    and not p.endswith('.log') and '/_records/' not in p]
        assert json.load(open(f'{W.U}/_records/catalog/20h_B.tie.json'))['placed']['source'] == W.staged


# (what is wrong, how, the text of the refusal)
def _rec(stage, change):
    return lambda W: W.record(W.staged, stage, change)


REFUSED = [
    ('an earlier generation at the place', lambda W: write(W.U, 'master_catalog.csv', 'x\n'), 'production is written only from absent'),
    ('only its collect directory there', lambda W: write(W.lay['final']['collect'], 'x', ''), 'production is written only from absent'),
    ('a stage missing', lambda W: os.remove(f'{W.staged}/_records/catalog/20h_B.veto.json'), "missing ['20h_B.veto.json']"),
    ('a stage of another chain', lambda W: write(W.staged, '_records/catalog/20h_B.build.json', '{}'), "not of them ['20h_B.build.json']"),
    ('a stage not done', _rec('tie', lambda r: r.update(status='refused')), 'status refused'),
    ('another key', _rec('tie', lambda r: r.update(allow_key=None)), 'key None'),
    ('a failed test', _rec('tie', lambda r: r['tests'][0].update(passed=False)), "failed tests ['csv_table.x']"),
    ('stages of two directories', _rec('tie', lambda r: r.update(argv=['--out', '/elsewhere'])), 'not built in one directory'),
    ('an input changed', lambda W: write('/', W.cell_table[1:], 'a,b\n1,3\n'), 'master_catalog.csv changed since the build read it'),
    ('an input gone', lambda W: os.remove(W.cell_table), 'master_catalog.csv is missing'),
    ('the noise record of the earlier generation not moved', lambda W: os.remove(f'{W.lay["old"]}/conform_table_noise.csv'),
     'conform_table_noise.csv is missing'),
    ('other exclusions', _rec('merge', lambda r: r['meta'].update(exclusions={'sha1': 'x'})), 'merge: the exclusions are'),
    ('the noise values not the recorded ones', lambda W: write(W.staged, 'conform_table_noise.csv', NOISE + '\n'),
     'the conformance was not judged by the recorded noise values'),
    ('no clamp', _rec('conform', lambda r: r['meta'].pop('table_key_clamp')), 'the elevation band-key clamp is not on record'),
    ('a product that fails its test', _rec('select', lambda r: r['outputs'].append(
        {'path': r['argv'][-1] + '/master_catalog_removed.csv', 'class': 'csv_table', 'ctx': dict(min_rows=5)})), '1 rows < 5'),
    ('a kept detection in no list', lambda W: write(W.staged, TS.RULE3_KEPT, 'cand_id\nLOST\n'), "exactly one of the catalog and its removal lists: ['LOST']"),
    ('a kept detection in two lists', lambda W: write(W.staged, 'master_catalog_ghost_removed.csv', 'cand_id\nREMOVED\n'),
     "exactly one of the catalog and its removal lists: ['REMOVED']"),
    ('rows of another LST', lambda W: write(W.staged, 'master_catalog.csv', f'cand_id,lst\n{CAND},20h\nREMOVED2,21h\n'), "LSTs ['20h', '21h']"),
    ('a detection twice', lambda W: write(W.staged, 'master_catalog.csv', f'cand_id,lst\n{CAND},20h\n{CAND},20h\n'), '1 detection names'),
]
# found while the files are copied: the journal holds files then, production's three places stay absent
REFUSED_LATER = [
    ('a file no rule names', lambda W: write(W.staged, 'candidates/x/note.txt', f'see {W.staged}/a'), 'note.txt holds a path under'),
    ('a path of a neighbor of the build', lambda W: write(W.staged, 'candidates/x/note.txt', f'{W.d}/staging/c1/catalog_21h_B'), 'note.txt holds a path under'),
    ('another column of a named table', lambda W: edit(f'{W.staged}/fit_positions_record.csv', '"a, b"', f'{W.staged}/a'), 'outside its path columns'),
    ('another key of a named file', lambda W: edit(f'{W.staged}/fit_positions_summary.json', '"rows": 1', f'"rows": "{W.staged}"'), 'outside its path keys'),
    ('another key of a unit record', _rec('merge', lambda r: r['meta'].update(new=r['argv'][-1])), 'the key meta.new holds a staging path'),
    ('a neighbor in a mapped key', _rec('merge', lambda r: r['tests'][0].update(path=os.path.dirname(r['argv'][-1]) + '/x')), 'the key tests.path holds a staging path'),
    ('a link to a neighbor of the build', lambda W: os.symlink(f'{W.d}/staging/c1/x', f'{W.staged}/iresid/y'), 'no rule re-points it'),
    ('a side file without a place', lambda W: write(W.staged, '_side/other.txt', 'x'), 'has no place in production'),
    ('a scratch directory not empty', lambda W: write(W.staged, '_side/catalog_sublst_20h_B_scratch/x', ''), 'is not empty'),
]


def test_each_condition_refuses():
    for later, cases in ((False, REFUSED), (True, REFUSED_LATER)):
        for what, change, text in cases:
            with World() as W:
                change(W)
                u = refuses(W, text, untouched=not later)
                if what != 'an earlier generation at the place':
                    assert TS.allnights_built_refusal(W.U), what
                if later:
                    assert not any(os.path.lexists(d) for d in W.lay['final'].values()), (what, u.reason)
    with World() as W, patched((PS, 'elevation_problems', lambda D: ['1 of 1 rows below 25.0 deg'])):
        refuses(W, '1 of 1 rows below 25.0 deg')
    with World() as W:
        assert W.run(dry=True) is None and not os.path.exists(W.lay['J'])       # the checks alone write nothing
        with SW.heavy_lock_nowait(W.lock):
            refuses(W, 'is held: a catalogue chain runs on this node')
        refuses(W, 'no directory', staged=W.staged + 'x')
        os.remove(W.lock)
        refuses(W, 'not the node that holds')
    with World() as W, patched((CFG.paths, 'PRODUCTION_ROOTS', tuple(CFG.paths.PRODUCTION_ROOTS) + (W.fp,)),
                               (CFG.paths, 'PRODUCTION_WRITES_ALLOWED', {PS.ALLOW_KEY: (W.cat,)}), (CFG, 'allow_key', 'other')):
        refuses(W, 'does not open it')
        CFG.allow_key = PS.ALLOW_KEY
        assert W.run().status == 'done'
    with World('20h') as W, patched((CFG.search_sublst, 'SWITCH_LSTS', ('19h',))):
        refuses(W, 'is not one of the LSTs of the switch')


def test_the_exclusion_list():
    """data_decisions.csv may change after the build in the rows of other LSTs, and in no row that can concern this one: compared
    with the recorded version, read from the file's git history"""
    def git(W, *a):
        subprocess.check_call(['git', '-C', os.path.dirname(W.decisions), '-c', 'user.name=t', '-c', 'user.email=t@localhost'] + list(a),
                              stdout=subprocess.DEVNULL)

    def commit(W, text):
        write('/', W.decisions[1:], text)
        os.utime(W.decisions)                           # write() gives every file one time: git would see no change
        git(W, 'add', '-A')
        git(W, 'commit', '-q', '-m', 'x')
    sha = lambda s: hashlib.sha1(s.encode()).hexdigest()                        # noqa: E731
    own, other = '20h,Red,2025-04-14,exclude,bad flow\n', '04h,Red,2025-04-14,exclude,bad flow\n'
    line = lambda s: s.strip().replace(',', ' | ')                              # noqa: E731
    was, now = 'only in the recorded version: ', 'only in the present one: '
    for what, new, texts in (
            ('a row of another LST', DECISIONS + '05h,Full,2026-12-21,exclude,new\n', None),
            ('a row of another LST gone', DECISIONS.replace(other, ''), None),
            ('the rows in another order', DECISIONS.replace(own, '') + own, None),
            ('a row of this LST', DECISIONS + '20h,Blue,2026-12-21,exclude,new\n', [now + '20h | Blue | 2026-12-21 | exclude | new']),
            ('a readmission of this LST', DECISIONS + '20h,Red,2025-04-14,keep,new\n', [now + '20h | Red | 2025-04-14 | keep | new']),
            ('a changed row', DECISIONS.replace(own, own.replace('bad flow', '[PERBAND]')), [was + line(own), now + line(own.replace('bad flow', '[PERBAND]'))]),
            ('a row gone', DECISIONS.replace(own, ''), [was + line(own)]),
            ('a wildcard', DECISIONS + '*,Red,2026-12-21,exclude,new\n', [now + '* | Red | 2026-12-21 | exclude | new']),
            ('no hour name', DECISIONS + '4h,Red,2026-12-21,exclude,new\n', [now + '4h | Red']),
            ('no such hour', DECISIONS + '24h,Red,2026-12-21,exclude,new\n', [now + '24h | Red']),
            ('an empty LST', DECISIONS + ',Red,2026-12-21,exclude,new\n', [now + ' | Red | 2026-12-21'])):
        with World() as W:
            git(W, 'init', '-q')
            for text in (DECISIONS, DECISIONS + '07h,Red,2026-12-01,exclude,x\n', new):
                commit(W, text)
            if texts:
                u = refuses(W, f'{len(texts)} row(s) that can concern 20h differ: ')
                assert all(t in u.reason for t in texts) and '07h' not in u.reason and '04h' not in u.reason, (what, u.reason)
                continue
            u = W.run()
            assert u.status == 'done', (what, u.reason)
            same = [dict(recorded_sha1=sha(DECISIONS), now_sha1=sha(new), rows_compared=2)]
            assert u.meta['data_decisions'] == dict(before=same, after=same), (what, u.meta['data_decisions'])
    with World() as W:                                  # the recorded version is in no commit, then there is no repository
        write('/', W.decisions[1:], DECISIONS + other)
        refuses(W, 'cannot be looked up')
        git(W, 'init', '-q')
        commit(W, DECISIONS + other)
        refuses(W, f'holds the recorded version {sha(DECISIONS)} (1 versions read)')
    with World() as W:                                  # the GPU frame cells keep the exact checksum
        write('/', CFG.paths.SNAPSHOT_GPU_FRAME_CELLS[1:], '20h 2025-04-14\n04h 2026-12-21\n')
        refuses(W, 'the exclusions are')
    with World() as W:                                  # changed while the files were copied: placed, and not done
        git(W, 'init', '-q')
        commit(W, DECISIONS)
        real = PS.copy_all
        with patched((PS, 'copy_all', lambda *a: (real(*a), write('/', W.decisions[1:], DECISIONS.replace(own, '')))[0])):
            u = W.run()
        assert u.status == 'refused' and [t['name'] for t in u.tests if not t['passed']] == ['the_recorded_inputs'], (u.status, u.tests)
        assert 'placing is not finished' in TS.allnights_built_refusal(W.U) and was + line(own) in str(u.tests), u.tests


def test_the_elevations():
    """every row by its own window's times, at the catalog position and at the peak; below the floor or without a time fails"""
    with World() as W:
        real = [i for i in W.items if i[1] == 'elevation_problems']
        assert real
    D = tempfile.mkdtemp(prefix='place_elev_', dir=os.environ.get('EXOPIPE3_TEST_SCRATCH'))
    write(D, 'frame_times.csv', 'lst,date,band,stokes,date_obs,date_end\n20h,2025-04-14T01,18MHz,I,t0,t1\n')
    write(D, 'master_catalog.csv', 'cand_id,lst,date,band,stokes,ra,dec,peak_ra,peak_dec\nA,20h,2025-04-14T01,18MHz,I,1,2,3,4\n')
    seen = []

    def stub(low, miss=()):
        def f(ops, rows, times):
            seen.append((rows, times('20h', '2025-04-14', '18MHz', 'I', 1), times('20h', '2025-04-14', '18MHz', 'I', 2)))
            return [low if rows[0][4] == '3' else 40.0], list(miss)
        return f
    for low, miss, want in ((25.0, (), 0), (24.99, (), 1), (float('nan'), (), 1), (40.0, (0,), 2)):
        with patched((TS, 'window_exact_elevations', stub(low, miss)), (CT, '_legacy', lambda x: None)):
            got = PS.elevation_problems(D)
        assert len(got) == want and all('(peak_ra, peak_dec)' in g for g in got[-1:]), (low, miss, got)
    assert seen[0] == ([('20h', '2025-04-14T01', '18MHz', 'I', '1', '2')], ('t0', 't1'), None), seen[0]


def test_the_code():
    """a build by another code is placed only with a control: the present code's build of an LST equal to that LST's staged
    build of the same other code, stage by stage"""
    now = code_now()[0]
    other = dict(now, **{'exopipe.phase3.lib.catalog.tier_sublst': '0' * 12})
    with World() as W:
        S = os.path.join(W.d, 'staging', 'c2')
        shutil.rmtree(W.staged)
        W.build(W.staged, code=other)
        refuses(W, 'stages; conform: code changed: exopipe.phase3.lib.catalog.tier_sublst), and no --place-control')
        part, ctrl = W.build(f'{S}/catalog_20h_B', code=other), W.build(f'{W.d}/control/catalog_20h_B')
        u = W.run(control=f'{ctrl}={part}')
        assert u.status == 'done', u.reason
        shutil.rmtree(W.cat)
        os.makedirs(W.cat)
        refuses(W, 'CONTROL=STAGED', control=ctrl)
        refuses(W, 'is not of the present code (stage preflight', control=f'{part}={ctrl}')
        for k, v in (('code', dict(other, more='1')), ('commit', 'bbbb'), ('site_sha1', 'x')):
            keep = {}
            W.record(part, 'fitpos', lambda r: (keep.update({k: r[k]}), r.update({k: v})))
            refuses(W, f'the stage fitpos of the staged build and of {part} were not made by the same code: {k} differ', control=f'{ctrl}={part}')
            W.record(part, 'fitpos', lambda r: r.update(keep))
        W.record(part, 'fitpos', lambda r: r['meta'].update(legacy_code={'/x.py': '1'}))
        refuses(W, 'legacy_code differ', control=f'{ctrl}={part}')
        W.record(part, 'fitpos', lambda r: r['meta'].update(legacy_code={}))
        write(ctrl, 'pertie/pertie_detections.csv', 'cand_id\nX\n')
        refuses(W, 'the control does not equal its staged build', control=f'{ctrl}={part}')


def test_the_settings():
    """a changed setting that is no number of workers, a waiver and injected sources refuse, in the staged build, in the control
    and in the control's staged build: the recorded code shows none of them"""
    env = dict(CFG.runner.ENV_DEFAULTS)
    speed = [[k, '16', '3', '--set', None] for k in ('catalog_sublst.PERTIE_SHARDS', 'catalog_sublst.PERTIE_WORKERS',
                                                     'catalog_fitpos.NPROC[sublst]')] + [
             ['runner.ENV_DEFAULTS', repr(env), repr(dict(env, P3S3_MERGE_COPY_WORKERS='3')), '--set', None]]
    cases = ((dict(config_overrides=[['catalog_select.SNR_MIN', '6.5', '9.0', '--set', None]]),
              'the setting catalog_select.SNR_MIN was changed'),
             (dict(config_overrides=[['runner.ENV_DEFAULTS', repr(env), repr(dict(env, OTHER='1')), '--set', None]]),
              'the setting runner.ENV_DEFAULTS'),
             (dict(config_overrides=None), 'does not say which settings'),
             (dict(waivers=[['csv_table.x', 'R']]), 'a test was waived'),
             (dict(injected='synthetic sources'), 'an injected run'))
    other = dict(code_now()[0], **{'exopipe.phase3.lib.catalog.tier_sublst': '0' * 12})
    for new, text in cases:
        with World() as W:
            W.record(W.staged, 'select', lambda r: r.update(new))
            refuses(W, text)
    with World() as W:
        shutil.rmtree(W.staged)
        W.build(W.staged, code=other)
        part, ctrl = W.build(f'{W.d}/staging/c2/catalog_20h_B', code=other), W.build(f'{W.d}/control/catalog_20h_B')
        for d in (part, ctrl):
            W.record(d, 'select', lambda r: r.update(cases[0][0]))
            refuses(W, f'{d}: select: the setting catalog_select.SNR_MIN was changed', control=f'{ctrl}={part}')
            W.record(d, 'select', lambda r: r.update(config_overrides=[]))
        for d in (W.staged, part):
            for s in PS.nine():
                W.record(d, s, lambda r: r.update(config_overrides=speed))
        assert W.run(control=f'{ctrl}={part}').status == 'done'


def test_as_the_stages_left_it():
    """a file edited, or a stage run again, after the build ended refuses; so do a relative link and the staging root named
    without a file under it"""
    cid = CAND
    for do, text in ((lambda W: write(W.staged, 'master_catalog.csv', f'cand_id,lst\n{cid[:-1]}9,20h\n{cid},20h\n'),
                      'master_catalog.csv is not the file that the stage veto wrote'),
                     (lambda W: W.record(W.staged, 'conform', lambda r: r.update(finished='2026-12-24T00:00:00Z')),
                      'fitpos: started')):
        with World() as W:
            do(W)
            refuses(W, text)
    for do, text in ((lambda W: os.symlink('../_side/collect_20h_B', f'{W.staged}/iresid/x'), 'a relative link'),
                     (lambda W: os.symlink(os.path.dirname(W.staged), f'{W.staged}/iresid/x'), 'no rule re-points it'),
                     (lambda W: write(W.staged, 'note.txt', f'in {os.path.dirname(W.staged)}\n'), 'that no rule rewrites')):
        with World() as W:
            do(W)
            refuses(W, text, untouched=False)
            assert not any(os.path.lexists(d) for d in W.lay['final'].values())


def test_what_the_code_check_leaves_out():
    """the modules that cannot change a catalog, and in config/shared.py the lists of allowance keys only"""
    now, files = code_now()
    shared = 'exopipe.phase3.config.shared'
    rec = dict(code=now, code_files=files, meta={}, site_sha1=getattr(CFG, 'site_sha1', None))
    assert PS.not_current(rec) == ''
    for m in ('exopipe.phase3.cli', 'exopipe.phase3.lib.serve.versions', 'exopipe.phase3.config.steps.serve', 'exopipe.phase3.lib.catalog.place_staged'):
        assert PS.not_current(dict(rec, code=dict(now, **{m: '0' * 12}))) == '', m
    for m in ('exopipe.phase3.lib.catalog.tier_sublst', 'exopipe.phase3.config.steps.catalog', 'exopipe.phase3.core.record', shared):
        assert PS.not_current(dict(rec, code=dict(now, **{m: '0' * 12}))) == f'code changed: {m}', m
    assert PS.not_current(dict(rec, site_sha1='x')) == 'another site file' and PS.not_current(dict(rec, code={})) == 'the record names no code'
    d = tempfile.mkdtemp(prefix='place_code_', dir=os.environ.get('EXOPIPE3_TEST_SCRATCH'))
    src = open(record.module_file(shared)).read()
    a, b = "    PRODUCTION_WRITES_ALLOWED = {\n", "    PRODUCTION_WRITES = False"
    assert src.count(a) == 1 and src.count(b) == 1
    for new, want in ((src.replace(a, a + "        'some:key': ('/x',),\n"), ''), (src.replace(b, '    PRODUCTION_WRITES = True'), f'code changed: {shared}')):
        p = write(d, 'shared.py', new)
        r = dict(rec, code=dict(now, **{shared: record._sha12(p)}), code_files=dict(files, **{shared: p}))
        assert PS.not_current(r) == want, (want, PS.not_current(r))
    os.remove(p)                                                # the recorded source is gone: not comparable
    assert PS.not_current(r) == f'code changed: {shared}'


OPS = ('mkdir', 'symlink', 'replace', 'rename', 'remove', 'utime')


def killed_before(W, nth):
    """The stage in a process of its own that is killed (SIGKILL) before its ``nth`` file operation; True when it was."""
    pid = os.fork()
    if pid == 0:
        n = [0]

        def wrap(f):
            def g(*a, **k):
                n[0] += 1
                if n[0] == nth:
                    os.kill(os.getpid(), signal.SIGKILL)
                return f(*a, **k)
            return g
        for k in OPS:
            setattr(os, k, wrap(getattr(os, k)))
        try:
            u = W.run()
            os._exit(0 if u.status == 'done' else 3)
        except BaseException:                       # noqa: BLE001 - the child ends here whatever happened
            os._exit(4)
    st = os.waitpid(pid, 0)[1]
    if os.WIFSIGNALED(st):
        assert os.WTERMSIG(st) == signal.SIGKILL, st
        return True
    assert os.WEXITSTATUS(st) == 0, (nth, st)
    return False


def test_a_kill_before_every_file_operation():
    """what stands at production is absent or whole at any moment and never usable before the end; the same command then gives
    the same result as a run that was not stopped, with no temporary file left"""
    with World() as W:
        staged = tree(W.staged)
        assert W.run().status == 'done'
        want, n, moved = result(W), 0, set()
        final = sorted(W.lay['final'].values())
        while True:
            n += 1
            shutil.rmtree(W.cat)
            os.makedirs(W.cat)
            if not killed_before(W, n):
                break
            for d in final:
                if os.path.lexists(d):
                    moved.add((n, d))
                    assert tree(d) == {p: v for p, v in want.items() if p.startswith(d + '/')}, (n, d)
            assert not os.path.lexists(W.U) or all(os.path.isdir(d) for d in final), n           # the catalog comes last
            done = (TS.stage_record(W.lay['J'], '20h_B.place') or {}).get('status') == 'done'
            assert done or TS.allnights_built_refusal(W.U), n
            u = W.run()
            assert u.status == 'done', (n, u.reason)
            assert result(W) == want, (n, sorted(p for p in set(want) ^ set(result(W)))[:4])
            assert not [p for d in final + [W.lay['built']] for p in glob.glob(f'{d}/**/*.tmp', recursive=True)], n
        assert n > 80 and len({k for k, _d in moved}) >= 4 and len({d for _k, d in moved}) == 3, (n, moved)   # 90 on 2026-12-23
        assert tree(W.staged) == staged


def test_between_two_runs():
    """what another hand changed between a stopped run and the next refuses: a file of the copy, a file placed, another
    staged build, a directory that appeared"""
    def stopped(W, at):                             # stopped before the rename of ``at`` (None: before the first)
        real = os.rename

        def f(a, b):
            if at is None or b == W.lay['final'][at]:
                raise KeyboardInterrupt
            return real(a, b)
        with patched((os, 'rename', f)):
            try:
                W.run()
                raise AssertionError('not stopped')
            except KeyboardInterrupt:
                pass
    with World() as W:
        stopped(W, None)
        assert not any(os.path.lexists(d) for d in W.lay['final'].values())
        p = f'{W.lay["temp"]["catalog"]}/master_catalog.csv'
        keep = open(p).read()
        write('/', p[1:], keep + 'X,20h\n')
        refuses(W, 'is not what this stage places there', untouched=False)
        write('/', p[1:], keep)
        x = write(W.lay['temp']['catalog'], 'extra.csv', '')
        refuses(W, 'extra.csv is not of the staged build', untouched=False)
        os.remove(x)
        other = W.build(f'{W.d}/staging/c2/catalog_20h_B')
        refuses(W, 'is the journal of', untouched=False, staged=other)
        os.makedirs(W.U)
        refuses(W, 'this stage did not place it', untouched=False)
        os.rmdir(W.U)
        assert W.run().status == 'done'
    with World() as W:
        stopped(W, 'catalog')
        c, s = W.lay['final']['collect'], W.lay['final']['state']
        assert os.path.isdir(c) and os.path.isdir(s) and not os.path.lexists(W.U)
        assert 'no unit record' in TS.allnights_built_refusal(W.U)
        os.rename(f'{s}/published_I.csv', f'{W.d}/aside')
        refuses(W, 'is missing from a directory that was placed', untouched=False)
        os.rename(f'{W.d}/aside', f'{s}/published_I.csv')
        assert W.run().status == 'done'


def test_a_bad_copy():
    """a file that does not read back as it was written: refused, nothing at the production places"""
    from exopipe.phase3.core import placement
    real = placement.atomic

    @contextlib.contextmanager
    def lossy(dst, *a, **k):
        with real(dst, *a, **k) as tmp:
            yield tmp
            if dst.endswith('master_catalog_asrun.csv'):
                with open(tmp, 'r+b') as f:
                    f.truncate(5)
    with World() as W, patched((placement, 'atomic', lossy)):
        refuses(W, 'master_catalog_asrun.csv reads back with sha256', untouched=False)
        assert not any(os.path.lexists(d) for d in W.lay['final'].values())


def test_a_done_record_stays():
    """a run after the placing is done, refused before or after it looked at the production directories, or done again: its
    outcome is a record beside the done one, which stays as it is, and with it the gate"""
    with World() as W:
        R = f'{W.lay["J"]}/_records/catalog'
        names = lambda: sorted(n for n in os.listdir(R) if n.startswith('20h_B.place'))         # noqa: E731
        assert refuses(W, 'no directory', staged=f'{W.d}/none').name == '20h_B.place'
        assert W.run().name == '20h_B.place' and names() == ['20h_B.place.json']     # a refused record is written over
        done = open(f'{R}/20h_B.place.json', 'rb').read()
        assert json.loads(done)['status'] == 'done' and TS.allnights_built_refusal(W.U) is None
        rec = lambda **k: W.record(W.staged, 'select', lambda r: r.update(k))                    # noqa: E731
        lost, aside = f'{W.U}/master_catalog.csv', f'{W.d}/aside.csv'
        waive = lambda: rec(waivers=[['csv_table.x', 'R']]), lambda: rec(waivers=[]), 'a test was waived'      # noqa: E731
        for do, undo, text, gate in (
                (*waive, None),
                (lambda: os.rename(lost, aside), lambda: os.rename(aside, lost),
                 'is missing from a directory that was placed', 'found it other than as placed'),
                (*waive, 'found it other than as placed')):    # (refused before it read the directory: still closed)
            before = names()
            time.sleep(1.1)                                              # (the name holds the second)
            do()
            refuses(W, text, untouched=False)
            undo()
            new, = set(names()) - set(before)
            assert new.startswith('20h_B.place.again_2') and json.load(open(f'{R}/{new}'))['status'] == 'refused', new
            why = TS.allnights_built_refusal(W.U)          # a placing found broken closes the gate; a wrong call does not
            assert open(f'{R}/20h_B.place.json', 'rb').read() == done and (gate in why if gate else why is None), why
        time.sleep(1.1)
        u = W.run()
        assert TS.allnights_built_refusal(W.U) is None
        assert u.status == 'done' and u.name.startswith('20h_B.place.again_2') and len(names()) == 5, (u.name, u.reason)
        assert open(f'{R}/20h_B.place.json', 'rb').read() == done


def test_the_gates_until_it_is_done():
    """a file changed after the renames: the content tests at the production path refuse, and with them the re-rate's and the
    regroup's gate; no all-nights rebuild is run over a placed directory"""
    with World() as W:
        real = os.rename

        def spoil(a, b):
            real(a, b)
            if b == W.U:
                write(b, 'pertie/pertie_detections.csv', 'cand_id\nX\n')
        with patched((os, 'rename', spoil)):
            u = W.run()
        assert u.status == 'refused' and not all(t['passed'] for t in u.tests), (u.status, u.tests)
        why = TS.allnights_built_refusal(W.U) or ''
        assert 'its placing is not finished' in why and '20h_B.place' in why and 'refused' in why, why
        ctx = types.SimpleNamespace(prod=True, cfg=types.SimpleNamespace(allow_key=TS.ALLNIGHTS_KEY), U=W.U)
        assert 'a staged build, placed' in TS.allnights_out_refusal(ctx)
        write(W.U, 'pertie/pertie_detections.csv', 'cand_id\n')
        # the nine stages' tests at the production path alone: a failure there keeps the record from done
        with patched((PS, 'elevation_problems', lambda D: ['a row too low'] if D == W.U else [])):
            u = W.run()
        assert u.status == 'refused' and [t['name'] for t in u.tests if not t['passed']] == ['the_nine_stages_content_tests'] \
            and 'a row too low' in str(u.tests) and TS.allnights_built_refusal(W.U), (u.status, u.tests)
        assert W.run().status == 'done' and TS.allnights_built_refusal(W.U) is None
        # the test at the production path itself: a file more, a file less, a link elsewhere
        man, dirs = f'{W.lay["J"]}/manifest.csv', list(W.lay['final'].values())
        look = lambda: validate.run('placed_build', man, dirs=dirs)[0]                         # noqa: E731
        assert look()['passed'], look()
        x = write(W.U, 'x.csv', '')
        assert 'x.csv: not in the manifest' in look()['detail'] and not look()['passed'], look()
        os.remove(x)
        p = f'{W.U}/iresid/{CELL}'
        t = os.readlink(p)
        os.remove(p)
        assert 'not as placed' in look()['detail'] and not look()['passed'], look()
        os.symlink(t + 'x', p)
        assert 'not as placed' in look()['detail'] and not look()['passed'], look()


def test_an_all_nights_build_starts_from_an_absent_directory():
    """The preflight stage's parents check runs in the build's directory: absent at the start of the switch's all-nights
    rebuild (allnights_out_refusal admits it), so the stage makes it before the launch; a dry run makes nothing."""
    class Launched(Exception):
        pass

    top = tempfile.mkdtemp()
    seen = []

    def call(ctx, s, target, args, python='default', env=None, log=None, cwd=None, **k):
        seen.append((args[0], cwd, os.path.isdir(cwd)))
        r = subprocess.run([sys.executable, '-c', 'import os; print(os.getcwd())'], cwd=cwd, stdout=subprocess.PIPE,
                           universal_newlines=True)                          # the launch itself: FileNotFoundError without it
        raise Launched(r.stdout.strip())
    stub = dict(search_complete=lambda ctx: (True, ''), tables_present=lambda *a: (True, 1), binding_check=lambda *a: [],
                k_binding=lambda *a: [], binding_gate=lambda *a: None, call=call)
    real = {k: getattr(TS, k) for k in stub}
    U = os.path.join(top, 'catalogs', 'catalog_10h_B')
    ctx = types.SimpleNamespace(
        U=U, lst='10h', arm='B', tree='t', flux='baked', dry=False, tables=top, ops=top, coadd=top, parents=top,
        prod=True, pcheck_txt=os.path.join(top, 'ops', 'sublst_parentcheck_10h.txt'), opsc=lambda n: n, flux_table=lambda: None,
        c=types.SimpleNamespace(FLUX_V1_TABLE='', TABLES_REQUIRED_METRIC=''), py={'default': 'python'},
        cfg=types.SimpleNamespace(allow_key=TS.ALLNIGHTS_KEY, catalog_sublst_tie=types.SimpleNamespace(PINNED_TABLES={})))
    unit = types.SimpleNamespace(check=lambda *a, **k: None, meta={})
    s = types.SimpleNamespace(u=unit, inp=lambda *a: None, code=lambda *a: None)
    try:
        for k, v in stub.items():
            setattr(TS, k, v)
        assert TS.allnights_out_refusal(ctx) is None and not os.path.exists(U)
        try:
            TS.st_preflight(ctx, s, [])
            assert False, 'the parents check was not launched'
        except Launched as e:
            assert os.path.realpath(U) == str(e) and seen == [('pcheck', U, True)], (str(e), seen)
        assert not os.path.exists(U) and TS.allnights_out_refusal(ctx) is None, 'a rerun after it still starts'
        # the parents check refuses: the directory this run made does not stay, or the placing would refuse the production path
        def stale(ctx, s, *a, cwd=None, **k):
            assert os.path.isdir(cwd)
            if left:
                open(os.path.join(cwd, left), 'w').close()
            return types.SimpleNamespace(ok=False, tail='PARENT-CHECK 2 stale')
        TS.call, lay = stale, dict(J=os.path.join(top, 'journal'), final={k: U for k in PS.KINDS},
                                   temp={k: U + '.placing' for k in PS.KINDS})
        for there, left, stays in ((False, '', False), (False, 'a.log', True), (True, '', True)):
            shutil.rmtree(U, ignore_errors=True)
            if there:
                os.makedirs(U)
            try:
                TS.st_preflight(ctx, s, [])
                assert False, 'stale parents pass'
            except record.Refusal as e:
                assert 'S-G2: PARENT-CHECK 2 stale' in str(e), e
            assert os.path.isdir(U) == stays, 'only an empty directory that this run made goes'
            try:
                PS.target_state(lay, 'staged')
                assert not stays, 'a directory that this run did not make, or that holds a file, is not placed over'
            except record.Refusal as e:
                assert stays and 'this stage did not place it' in str(e), e
        shutil.rmtree(U)
        TS.call = call
        ctx.dry = True
        try:
            TS.st_preflight(ctx, s, [])
        except Exception:                                                    # noqa: BLE001 - later stubs are not needed here
            pass
        assert not os.path.exists(U) and len(seen) == 1, 'a dry run makes no directory and starts nothing'
    finally:
        for k, v in real.items():
            setattr(TS, k, v)
        shutil.rmtree(top, ignore_errors=True)


def test_the_names():
    m = PS.mapper([('/a/catalog_B', '/P/catalog_B'), ('/a/catalog_B/_side/collect_B', '/P/collect_B')])
    for s, want in (('/a/catalog_B', '/P/catalog_B'), ('x /a/catalog_B/f;/a/catalog_B/_side/collect_B/g', 'x /P/catalog_B/f;/P/collect_B/g'),
                    ('/a/catalog_B2/f', '/a/catalog_B2/f'), ('/x/a/catalog_B/f', '/x/a/catalog_B/f'), ('/a/catalog_B/_side/x', '/P/catalog_B/_side/x')):
        assert m(s) == want, (s, m(s))


def main():
    for name, f in sorted(globals().items()):
        if name.startswith('test_') and callable(f) and (len(sys.argv) < 2 or name in sys.argv[1:]):
            f()
            print('PASS', name, flush=True)
    print('ALL PASS')


if __name__ == '__main__':
    main()
