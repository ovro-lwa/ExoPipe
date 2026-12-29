"""The 10-minute multiples page holds every multiple of the one multiples rule that has detections in two 10-minute windows on
the main page, and nothing else (lib/serve/sublst_build.recount, queues.
section_tier_queue / sublst_multiples and their content tests; Gregg 2026-09-05 "multi-epoch just means multiple detections along
the time axis - adjacent LST blocks or different nights and everything in between", 2026-10-26 one multiples rule):

  1. recount: a source detected in two LSTs carries the number of its detections and both LSTs, whichever LST its row is from,
     in the survivors, and the number of its 10-minute windows in every pages_input row; nothing else changes, and a second
     pass writes nothing;
  2. the sections: a multiple with one detection in its band is in the first section when its group has a second window on the
     main page - in another band, another tier or another source of the group - and not when the tests left one window; two
     fits in one image are no multiple; a multiple in no queue entry, a catalog without the flag, the group or the members and
     a blank flag refuse and write nothing; without ``multiples`` (a parity build) production's text;
  3. the content tests: `sections` finds a multiple in a single section, one missing from the queue, a source in the first
     section that is no multiple and two windows of one band without the flag; `merge_invariants` finds a count that is not
     the members';
  4. the stages: build recounts and views sections by the flag, and neither does in a parity build.

Run: python3 tests/test_tenmin_multiples.py [test names], or pytest. Standard library; scratch under tempfile.gettempdir()."""
import contextlib
import csv
import glob
import os
import shutil
import sys
import tempfile
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from exopipe.phase3.config import CFG                                             # noqa: E402
from exopipe.phase3.core.record import Refusal, Run                               # noqa: E402
from exopipe.phase3.lib.serve import queues, sublst_build as SB, tests as T       # noqa: E402

SURV = ['source_id', 'band', 'lst_cells', 'n_det', 'best_cand_id', 'best_snr', 'multiples_id', 'multiple', 'note']
MEM = ['source_id', 'band', 'cand_id', 'det_snr']
PIN = ['_sid', 'lst', 'date', 'band', 'snr', 'n_det', 'label']
# source: (best detection, members, flag). JA: one detection in the LST of its row, one in another LST. The grouping flagged JC
# and JE for detections in other bands: JC's second window is on the main page (WB, the wideband tier), JE's was removed
CAT = {'JA': ('V1_13h_2025-04-01T00_23MHz_0001', ['V1_13h_2025-04-01T00_23MHz_0001', 'V1_15h_2025-04-02T01_23MHz_0007'], 1),
       'JB': ('V1_13h_2025-04-01T01_23MHz_0002', ['V1_13h_2025-04-01T01_23MHz_0002'], 0),
       'JC': ('V1_13h_2025-04-01T02_23MHz_0003', ['V1_13h_2025-04-01T02_23MHz_0003'], 1),
       'JD': ('V1_13h_2025-04-01T03_23MHz_0004', ['V1_13h_2025-04-01T03_23MHz_0004',
                                                  'V1_13h_2025-04-01T03_23MHz_0005'], 0),            # two fits in one image
       'JE': ('V1_13h_2025-04-01T04_23MHz_0006', ['V1_13h_2025-04-01T04_23MHz_0006'], 1)}
GROUP = {'JE': 'M1_e', **{s: f'M1_{s}' for s in ('JA', 'JB', 'JC', 'JD')}}
WB = [('JF', 'M1_JC', 'V1_13h_2025-04-03T05_Red_0001', 1),                        # another source of JC's group
      ('JE', 'M1_e', 'V1_13h_2025-04-01T04_Red_0002', 1)]                         # JE again: the same window, another band
N0 = {'JA': 1, 'JB': 1, 'JC': 1, 'JD': 2, 'JE': 1}                                # n_det as the merge leaves it


def write(p, cols, rows):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return p


def rows(p):
    with open(p, newline='') as f:
        return list(csv.DictReader(f))


def pid(s):
    _p, lst, date, band, _n = CAT[s][0].split('_')
    return f'{s}_{lst}_{date}_{band}'


@contextlib.contextmanager
def tree(n_det=N0, K='V_sb', wide=True):
    """A build directory after the merge and the pages index: one band of tier ``K``, its members, pages_input and queue, and
    (``wide``) the wideband catalog WB."""
    top = tempfile.mkdtemp(prefix='tenmin_multiples_')
    B = os.path.join(top, 'Run_SLSTB')
    try:
        write(f'{B}/source_catalogs_{K}/23MHz_sources_survivors.csv', SURV,
              [dict(source_id=s, band='23MHz', lst_cells='13h', n_det=n_det[s], best_cand_id=b, best_snr=9 - i, multiple=m,
                    multiples_id=GROUP[s], note=f'x{i}') for i, (s, (b, _c, m)) in enumerate(CAT.items())])
        write(f'{B}/source_catalogs_{K}/23MHz_source_members.csv', MEM,
              [dict(source_id=s, band='23MHz', cand_id=c, det_snr=8) for s, (_b, cc, _m) in CAT.items() for c in cc])
        if wide:
            write(f'{B}/source_catalogs_V_wb/Red_sources_survivors.csv', SURV,
                  [dict(source_id=s, band='Red', lst_cells='13h', n_det=1, best_cand_id=c, best_snr=8, multiples_id=g,
                        multiple=m, note='') for s, g, c, m in WB])
            write(f'{B}/source_catalogs_V_wb/Red_source_members.csv', MEM,
                  [dict(source_id=s, band='Red', cand_id=c, det_snr=8) for s, _g, c, _m in WB])
        pin = [dict(_sid=s, lst='13h', date=b.split('_')[2], band='23MHz', snr=9, n_det=n_det[s], label='')
               for s, (b, _c, _m) in CAT.items()]
        pin.insert(0, dict(_sid='JA', lst='15h', date='2025-04-02T01', band='23MHz', snr=8, n_det=1, label=''))   # its other LST
        write(f'{B}/source_catalogs/pages_input_{K}.csv', PIN, pin)
        os.makedirs(f'{B}/judgements')
        with open(queues.tier_queue_path(B, K), 'w') as f:
            f.write('# queue_name: pages\n' + '\n'.join(pid(s) for s in CAT) + '\n')
        yield B
    finally:
        shutil.rmtree(top, ignore_errors=True)


class Unit:
    def __init__(self):
        self.meta, self.notes = {}, []

    def note(self, t):
        self.notes.append(t)

    def refuse(self, why):
        raise Refusal(why)


@contextlib.contextmanager
def patched(*subs):
    old = [(o, a, getattr(o, a)) for o, a, _v in subs]
    try:
        for o, a, v in subs:
            setattr(o, a, v)
        yield
    finally:
        for o, a, v in reversed(old):
            setattr(o, a, v)


def refusal(f, *a, **k):
    try:
        f(*a, **k)
    except Refusal as e:
        return str(e)
    raise AssertionError('no refusal')


def section(B, K='V_sb', **k):
    """{section: [source]} of the queue after section_tier_queue, and its header lines."""
    queues.section_tier_queue(B, K, 'sublst', lsts_text='2 LSTs', **k)
    return parsed(queues.tier_queue_path(B, K))


def parsed(p):
    cur, out, head = None, {'multi': [], 'single': []}, []
    for ln in open(p).read().split('\n'):
        if ln.startswith('#'):
            head.append(ln)
            cur = 'multi' if 'MULTI-INTEGRATION' in ln else 'single' if 'single-integration' in ln else cur
        elif ln:
            out[cur].append(ln.split('_')[0])
    return out, head


def test_recount():
    with tree() as B:
        sp, pp = f'{B}/source_catalogs_V_sb/23MHz_sources_survivors.csv', f'{B}/source_catalogs/pages_input_V_sb.csv'
        before, pbefore, u = rows(sp), rows(pp), Unit()
        # a member written twice is one detection
        mp = f'{B}/source_catalogs_V_sb/23MHz_source_members.csv'
        write(mp, MEM, rows(mp) + rows(mp)[:1])
        got = SB.recount(B, u)
        assert got == {'source_catalogs_V_sb/23MHz_sources_survivors.csv': 1, 'source_catalogs/pages_input_V_sb.csv': 3} \
            == u.meta['recount'], got
        after = {r['source_id']: r for r in rows(sp)}
        assert (after['JA']['n_det'], after['JA']['lst_cells']) == ('2', '13h+15h'), after['JA']
        for r in before:
            if r['source_id'] == 'JA':
                r.update(n_det='2', lst_cells='13h+15h')
            assert after[r['source_id']] == r, 'the other values and the other rows stay'
        assert [r['source_id'] for r in rows(sp)] == [r['source_id'] for r in before], 'in the same order'
        assert [dict(r, n_det='') for r in rows(pp)] == [dict(r, n_det='') for r in pbefore]
        assert [(r['_sid'], r['lst'], r['n_det']) for r in rows(pp)] == [('JA', '15h', '2'), ('JA', '13h', '2')] + [
            (s, '13h', '1') for s in ('JB', 'JC', 'JD', 'JE')], 'windows: the two fits of JD in one image are one'
        st = [os.stat(p) for p in (sp, pp)]
        assert SB.recount(B, u) == {} and [(s.st_ino, s.st_mtime_ns) for s in st] == \
            [(s.st_ino, s.st_mtime_ns) for s in map(os.stat, (sp, pp))], 'a second pass writes nothing'
        write(mp, MEM, [r for r in rows(mp) if r['source_id'] != 'JB'])
        assert 'JB (23MHz)' in refusal(SB.recount, B, u)


def test_the_sections():
    with tree() as B:
        q = queues.tier_queue_path(B, 'V_sb')
        plain = open(q).read()
        assert section(B)[0] == {'multi': ['JD'], 'single': ['JA', 'JB', 'JC', 'JE']}, 'as production: one LST\'s count'
        assert CFG.serve.QUEUE_HEADERS['sublst_tier'][1] in open(q).read().split('\n') and not queues.one_rule(B, 'V')
        SB.recount(B, Unit())
        open(q, 'w').write(plain)
        assert section(B)[0] == {'multi': ['JA'], 'single': ['JB', 'JC', 'JD', 'JE']}
        m = queues.sublst_multiples(B, 'V_sb')
        assert m == {('JA', '23MHz'), ('JC', '23MHz')}, 'JE is flagged, and the main page holds one window of its group'
        assert queues.sublst_multiples(B, 'V_wb') == {('JF', 'Red')}
        open(q, 'w').write(plain)
        got, head = section(B, multiples=m)
        assert got == {'multi': ['JA', 'JC'], 'single': ['JB', 'JD', 'JE']}, got
        assert CFG.serve.QUEUE_HEADERS['sublst_multiples'] in head and queues.one_rule(B, 'V') and not queues.one_rule(B, 'I')
        with open(q, 'w') as f:                                      # one name in two bands: the flag is a band's
            f.write(plain + pid('JB').replace('23MHz', '27MHz') + '\n')
        queues.section_tier_queue(B, 'V_sb', 'sublst', multiples={('JB', '27MHz')})
        assert parsed(q)[0] == {'multi': ['JB'], 'single': ['JA', 'JB', 'JC', 'JD', 'JE']}, open(q).read()
        open(q, 'w').write(plain)
        section(B, multiples=m)
        qm = f'{B}/m.txt'
        assert queues.sublst_multi_queue(q, qm) and open(qm).read().split('\n')[1:3] == [pid(s) for s in ('JA', 'JC')]
        text = open(q).read()
        for bad in (('JC', '27MHz'), ('JZ', '23MHz')):
            assert bad[0] in refusal(queues.section_tier_queue, B, 'V_sb', 'sublst', multiples=m | {bad})
        assert open(q).read() == text, 'a refusal writes nothing'
        sp = f'{B}/source_catalogs_V_sb/23MHz_sources_survivors.csv'
        rr = rows(sp)
        write(sp, SURV, [dict(r, multiples_id='M1_JC' if r['source_id'] == 'JB' else r['multiples_id']) for r in rr])
        assert queues.sublst_multiples(B, 'V_sb') == m, 'a row that the rule does not flag stays out, whatever its group holds'
        write(sp, SURV, [dict(r, multiple='' if r['source_id'] == 'JB' else r['multiple']) for r in rr])
        assert 'neither 1 nor 0' in refusal(queues.sublst_multiples, B, 'V_sb')
        for cut, why in ((['multiple'], 'no column multiple'), (['multiples_id'], 'names no multiples_id for JA (23MHz)')):
            cols = [c for c in SURV if c not in cut]
            write(sp, cols, [{k: r[k] for k in cols} for r in rr])
            assert why in refusal(queues.sublst_multiples, B, 'V_sb'), why
        write(sp, SURV, rr)
        mp = f'{B}/source_catalogs_V_sb/23MHz_source_members.csv'
        write(mp, MEM, [r for r in rows(mp) if r['source_id'] != 'JB'])
        assert 'JB (23MHz)' in refusal(queues.sublst_multiples, B, 'V_sb')
    with tree(wide=False) as B:
        assert queues.sublst_multiples(B, 'V_sb') == {('JA', '23MHz')}, 'JC\'s other window is not on the main page'


def test_the_content_test_of_the_sections():
    def look(B, *move, drop=(), one=True):
        """`sections` on the queue with the sources ``move`` moved to the other section and ``drop`` left out."""
        q = queues.tier_queue_path(B, 'V_sb')
        got = {'multi': ['JA', 'JC'], 'single': ['JB', 'JD', 'JE']}
        for s in move:
            a, b = ('multi', 'single') if s in got['multi'] else ('single', 'multi')
            got[a].remove(s)
            got[b].append(s)
        H = CFG.serve.QUEUE_HEADERS
        with open(q, 'w') as f:
            f.write('# queue_name: x\n' + (H['sublst_multiples'] if one else H['sublst_tier'][1]) + '\n'
                    + ''.join(pid(s) + '\n' for s in got['multi'] if s not in drop) + H['sublst_tier'][2] + '\n'
                    + ''.join(pid(s) + '\n' for s in got['single'] if s not in drop))
        r = T.sections(q)
        return r[0], str(r[2] if len(r) > 2 else r)
    with tree() as B:
        SB.recount(B, Unit())
        assert look(B)[0], look(B)
        for s, why in (('JC', 'a multiple of the one multiples rule'), ('JA', 'single section'), ('JB', 'multi section'),
                       ('JD', 'multi section with n_det 1, no multiple'), ('JE', 'multi section with n_det 1, no multiple')):
            ok, text = look(B, s)
            assert not ok and s in text and why in text, (s, text)
        ok, text = look(B, drop=('JC',))
        assert not ok and 'the multiple JC (23MHz) is not in the queue' in text, text
        ok, text = look(B, one=False)
        assert not ok and 'JC' in text, 'the count alone: JC is no pair'
        pp = f'{B}/source_catalogs/pages_input_V_sb.csv'
        rr = rows(pp)
        write(pp, PIN, [dict(r, n_det=2 if r['_sid'] == 'JB' else r['n_det']) for r in rr])
        ok, text = look(B)
        assert not ok and 'JB' in text and 'single section with n_det 2, no multiple' in text, text
        write(pp, PIN, rr)
        assert look(B, 'JC', one=False)[0], 'production\'s sections by the count stay valid'


def test_the_queue_that_the_build_writes_passes_its_protocol():
    """Every '#' line of the queue that section_tier_queue writes under the one multiples rule is known to the content test, judged as
    in production, where the lines of p3s3_stokes_queue.py can be read (without them the test lets any MULTI- line pass, which
    hid on GitHub's machine that this line was missing; the scratch serve of 2026-12-29 found it). A changed line refuses."""
    was = dict(T._SEC_CACHE)
    T._SEC_CACHE['v'] = {'# selection: a line of p3s3_stokes_queue.py'}
    try:
        with tree() as B:
            SB.recount(B, Unit())
            queues.section_tier_queue(B, 'V_sb', 'sublst', lsts_text='01h', multiples=queues.sublst_multiples(B, 'V_sb'))
            q = queues.tier_queue_path(B, 'V_sb')
            with open(q) as f:
                text = f.read()
            assert CFG.serve.QUEUE_HEADERS['sublst_multiples'] in text and T.protocol(q)[0], T.protocol(q)
            with open(q, 'w') as f:
                f.write(text.replace('two different 10-minute windows', 'a 10-minute window'))
            assert not T.protocol(q)[0] and 'unknown section line' in T.protocol(q)[2], T.protocol(q)
    finally:
        T._SEC_CACHE.clear()
        T._SEC_CACHE.update(was)


def test_the_content_test_of_the_counts():
    with tree() as B:
        write(f'{B}/master_catalog.csv', ['cand_id', 'pos_kind'], [dict(cand_id=CAT['JB'][0], pos_kind='x')])
        write(f'{B}/pertie_detections.csv', ['cand_id'], [dict(cand_id=CAT['JB'][0])])
        look = lambda **k: T.merge_invariants(B, lst_runs_root=os.path.join(B, 'none'), **k)                      # noqa: E731
        assert 'n_det of 1 rows' in str(look(recounted=True)) and 'JA' in str(look(recounted=True))
        assert 'n_det of' not in str(look())
        SB.recount(B, Unit())
        assert 'n_det of' not in str(look(recounted=True)) and look(recounted=True)[0], look(recounted=True)


def views_of(B, parity):
    """views_stage on the build ``B`` with the scripts, the filters and the later checks stubbed: the multiples queue of V."""
    from exopipe.phase3.lib.serve import flow, scripts, views
    pages = [types.SimpleNamespace(stokes='V', multi=False, key='V'), types.SimpleNamespace(stokes='V', multi=True, key='V-multi')]
    plan = types.SimpleNamespace(run_name='Run_SLSTB', parity=parity, pages=pages, lsts_text='2 LSTs')

    def script(what, args, **k):
        if what == 'stokes_queue':                                       # production's: the tiers' sections joined
            shutil.copy(queues.tier_queue_path(B, 'V_sb'), f'{B}/judgements/queue_p3s3_V.txt')
        return types.SimpleNamespace(ok=True, tail=[], reason=None)
    none = lambda *a, **k: None                                                                                   # noqa: E731
    with patched((SB, 'build_dir', lambda p: B), (scripts, 'run', script), (SB, 'filters', none), (SB, 'tess_coverage', none),
                 (SB, 'elevation_floor_check', none), (views, 'sublst_union', lambda B: 1),
                 (views, 'sublst_stokes_view', lambda B, S: dict(rows=1, dir=B)),
                 (views, 'sublst_multi_view', lambda B, S, q: dict(sources=1, dir=B))):
        u = SB.views_stage(Run('serve', ['test'], f'{B}/rec', CFG, config_sections=None), plan, flow.new_state())
    return parsed(f'{B}/judgements/queue_p3s3_V_multi.txt')[0]['multi'], u


def test_the_views_stage():
    with tree() as B:
        SB.recount(B, Unit())
        queue = lambda: [open(p).read() for p in sorted(glob.glob(f'{B}/judgements/queue_p3s3_*.txt'))]             # noqa: E731
        assert views_of(B, False)[0] == ['JA', 'JC']
        once = queue()
        assert views_of(B, False)[0] == ['JA', 'JC'] and queue() == once and len(once) > 2, 'the stage again (--stages views,test)'
    with tree() as B:
        assert views_of(B, True)[0] == ['JD'], 'a parity build: production\'s sections'


class Writes:
    """The configuration, with the merge log of the scratch build allowed."""
    def __getattr__(self, k):
        return (lambda p: True) if k == 'run_writes_allowed' else getattr(CFG, k)


def test_the_build_stage():
    from exopipe.phase3.lib.catalog import deep_omission, grouping_stage
    from exopipe.phase3.lib.serve import flow, scripts
    for parity, want in ((False, '2'), (True, '1')):
        with tree() as src:
            top = os.path.dirname(src)
            plan = types.SimpleNamespace(run_name='Run_SLSTB', lsts=['13h', '15h'], parity=parity, tier='sublst',
                                         U=f'{top}/out/Run_SLSTB', U_src=f'{top}/out/Run_SLSTB', out=f'{top}/out')
            B, asked = SB.build_dir(plan), []

            def script(name, args=(), env=None, **k):
                if name == 'sublst_cumulative':                          # the merge: its tables are the tree's
                    shutil.copytree(src, B, dirs_exist_ok=True)
                    for f in ('deep_omission.csv', 'deep_omission_dropped.csv', 'deep_omission_summary.txt'):
                        open(f'{B}/{f}', 'w').write('nothing dropped (stand-in)\n')
                if name == 'build_localizations':                        # the first reader after the merge
                    asked.append(rows(f'{B}/source_catalogs_V_sb/23MHz_sources_survivors.csv')[0]['n_det'])
                return types.SimpleNamespace(ok=True, rc=0, tail='', reason='', refused=False)

            with patched((flow, 'excl_note', lambda u, tier=None: None), (SB, 'generation_mix', lambda l: []),
                         (SB, 'lst_run', lambda l: f'{top}/Run_SLST{l[:2]}B'), (SB, 'omission_table', lambda p, u: f'{top}/t.csv'),
                         (scripts, 'ops_root', lambda: top), (SB, '_CFG', Writes),
                         (grouping_stage, 'mode', lambda: types.SimpleNamespace(design_b=False)),
                         (deep_omission, 'tenmin_rule_check', lambda l: None),
                         (deep_omission, 'tenmin_size_gate', lambda lst: ('1.7', {}, 'production')),
                         (SB, 'master_identity', lambda plan, B, u: None), (SB, 'stokes_link_stage', lambda B, u: {}),
                         (SB, 'figures', lambda *a, **k: (0, 0, 0, [])), (scripts, 'run', script)):
                for h in ('13', '15'):
                    write(f'{top}/Run_SLST{h}B/master_catalog.csv', ['cand_id', 'lst', 'band', 'stokes', 'snr'], [])
                    write(f'{top}/Run_SLST{h}B/pertie_detections.csv', ['cand_id'], [])
                u = SB.build_stage(Run('serve', ['test'], f'{top}/rec', CFG, config_sections=None), plan)
            assert asked == [want], (parity, asked, u.status, u.reason)
            assert ('recount' in u.meta) == (not parity)
            test = [t for t in u.tests if t.get('cls') == 'sublst_cumulative' and 'merge_invariants' in t['name']]
            assert len(test) == 1 and 'n_det of' not in str(test[0].get('detail')), test
            assert [o['ctx'].get('recounted') for o in u.outputs if o['class'] == 'sublst_cumulative'] == [not parity], u.outputs


def main():
    for name, f in sorted(globals().items()):
        if name.startswith('test_') and callable(f) and (len(sys.argv) < 2 or name in sys.argv[1:]):
            f()
            print('PASS', name, flush=True)
    print('ALL PASS')


if __name__ == '__main__':
    main()
