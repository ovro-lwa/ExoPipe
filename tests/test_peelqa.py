#!/usr/bin/env python3
"""`exopipe3 peelqa` (steps/peelqa.py, lib/peelqa) and its section of the hour's email (lib/notify/peelqa.py), data-free.

The solution files are those of test_diffractive_scale.py: one synthetic hour (LST 03h, 2024-12-22) of two sources with known
screens at the 352 real antenna positions, in 11 subbands, with the core antennas noisy in the highest subbands so that the fit
above 40 MHz must leave 78 and 82 MHz out (a refit). Each test has its own tree of Phase 1 runs, Phase 2 logs, exclusion table and
output root; the step runs through cli.main in the chain's own command form.

  1. an hour with 4 of 15 subbands missing: each file read once, both reductions equal to the tools' own, every missing subband
     named, exit 0; the unit records carry the evidence that both reductions passed, with the sha256 of the solution file;
  2. a retry reads no solution file, says "already measured" and leaves every product as it was; a new subband is the only one
     read, and what it replaces is moved to superseded/; a removed solution file keeps its measurement;
  3. measured again: --fresh, another file at the path, a new version or setting of a tool, a damaged reduction; a valid result
     is replaced only by a new one that passed its tests, and is marked when an older version of the tool made it;
  4. a truncated file, a file changed while read, and a refusal of one of the two tools: that subband is refused with the reason,
     the hour is fitted from the others, exit 2; a retry measures only that subband;
  5. two runs of one subband: Phase 2's log decides; without one the subband is refused; never a guess;
  6. an hour without files is done with zero measurements (exit 0), told apart from an hour whose files are all unusable (exit 2);
  7. excluded hours and subbands are measured and marked, and an excluded subband is in no fit;
  8. the chain: a closing step before the email, never a step; its allowance key opens its own root to the chain's form alone;
  9. the content tests refuse what they are there to refuse: wrong files, and right files with changed values;
 10. the email: every outcome in plain words and never the word beam, the refit labeled, an earlier run's values dated, the
     percentiles with the exclusions of the day the email is made, and the whole email of `notify`.

Run:  python tests/test_peelqa.py [test_name ...]   (about 4 minutes; TMPDIR for scratch)
"""
import contextlib
import copy
import glob
import io
import json
import os
import shutil
import sys
import tempfile
import time

os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'tests')]

import numpy as np                                        # noqa: E402

import test_diffractive_scale as D                        # noqa: E402
from exopipe.phase1 import beam_response as br            # noqa: E402
from exopipe.phase1 import diffractive_scale as ds        # noqa: E402
from exopipe.phase3 import cli                            # noqa: E402
from exopipe.phase3.config import CFG                     # noqa: E402
from exopipe.phase3.core import record, runner, validate  # noqa: E402
from exopipe.phase3.lib.notify import peelqa as mail      # noqa: E402
from exopipe.phase3.lib.peelqa import stages              # noqa: E402
from exopipe.phase3.lib.peelqa import tests as content    # noqa: E402,F401  (registers the content tests)
from exopipe.phase3.steps import peelqa as step           # noqa: E402

LST, DATE = D.LST, D.DATE
ITEM = f'{LST}_{DATE}'
RUN, RUN2 = 'Run_20241222_050000', 'Run_20241223_120000'
BANDS = D.QUIET_BANDS                                     # 11 subbands; 18, 27, 32 and 46 MHz have no file
MISSING = [b for b in CFG.instrument.ALL_SUBBANDS if b not in BANDS]
FEW = ['50MHz', '55MHz', '64MHz']
SOURCES = ('Cas A', 'Tau A')
SCRATCH = tempfile.mkdtemp(prefix='test_peelqa_', dir=os.environ.get('TMPDIR'))
_LIB = {}


def decisions_file(rows=(), path=None):
    """An exclusion table with an 'exclude' row for each (lst, subband, date[, text of its reason]) of ``rows``."""
    path = path or os.path.join(tempfile.mkdtemp(dir=SCRATCH), 'decisions.csv')
    with open(path, 'w') as f:
        f.write('lst,subband,date,verdict,reason\n' + ''.join(f'{r[0]},{r[1]},{r[2]},exclude,{(r + ("test",))[3]}\n' for r in rows))
    return path


CFG.paths.DATA_DECISIONS = decisions_file()               # of the email outside a Tree: no hour is excluded


def library(sources=SOURCES):
    """{subband: solution file} of the synthetic hour, written once: Cas A a quiet hour (below the noise floor at 78 and 82 MHz),
    Tau A at 59 and 82 MHz; or of an hour with some of these sources."""
    lib = _LIB.setdefault(sources, {})
    if not lib:
        enu = D.positions()[1]
        core = np.hypot(*(enu[:, :2] - np.median(enu[:, :2], axis=0)).T) < 150.0
        buried = {'Cas A': D.QUIET_LEFT_OUT, 'Tau A': D.SCATTERED}

        def noise(name, band):
            return np.where(core, 0.3, 0.003)[:, None, None] if band in buried[name] else 0.003
        h = D.Hour(BANDS, [dict(name=n, screen=dict(beta=1.8, r_diff60_m=25e3, seed=k)) for n, k in zip(SOURCES, (61, 62)) if n in sources],
                   seed=12, noise=noise)
        el = np.array([br.azimuth_elevation(n, D.times_mjd_s())[1] for n in sources])
        for b in BANDS:
            lib[b] = D.write_peel_file(os.path.join(SCRATCH, 'library', '_'.join(sources).replace(' ', '')), b, dict(h.arrays(b), elevation_deg=el))
    return lib


class Tree:
    """One test's Phase 1 runs, Phase 2 logs, exclusion table and output root, with the step pointed at them."""
    last_second = None                                        # the second in which the last run of this process ended

    def __init__(self, bands=(), run=RUN, sources=SOURCES):
        self.sources = sources
        self.d = tempfile.mkdtemp(dir=SCRATCH)
        self.p1, self.p2, self.out = (os.path.join(self.d, x) for x in ('phase1', 'phase2', 'out'))
        self.hour = os.path.join(self.out, LST, DATE)
        self.decisions = os.path.join(self.d, 'decisions.csv')
        self.exclude()
        os.makedirs(self.p1)
        self.put(bands, run)
        self.read = []                                    # the solution files read, in order

    def exclude(self, *subbands):
        decisions_file([(LST, b, DATE) for b in subbands], self.decisions)

    def path(self, band, run=RUN):
        return os.path.join(self.p1, LST, DATE, run, band, 'peeling_solutions', f'{band}_{DATE}_{LST}_sky.npz')

    def put(self, bands, run=RUN):
        for b in bands:
            os.makedirs(os.path.dirname(self.path(b, run)), exist_ok=True)
            os.link(library(self.sources)[b], self.path(b, run))

    def write(self, band, raw, run=RUN):
        """Another file at the path (never through the link to the library)."""
        os.makedirs(os.path.dirname(self.path(band, run)), exist_ok=True)
        with contextlib.suppress(FileNotFoundError):
            os.remove(self.path(band, run))
        with open(self.path(band, run), 'wb') as f:
            f.write(raw)

    def remove_solutions(self):
        """The hour's Phase 1 runs leave the tree, as a rule on removing solution files would leave it."""
        os.rename(os.path.join(self.p1, LST), os.path.join(self.d, 'removed'))

    def log(self, runs, name='Science_20241222_090000'):
        """A Phase 2 log that names a Phase 1 run for each subband of ``runs``."""
        sci = os.path.join(self.p2, LST, DATE, name)
        os.makedirs(sci, exist_ok=True)
        with open(os.path.join(sci, f'phase2_{LST}_{DATE}_{name}.log'), 'w') as f:
            f.write(''.join(f'2024-12-22 09:00:0{i % 10} - INFO -    {b}  {r} (12 FITS files)\n' for i, (b, r) in enumerate(runs.items())))

    def __enter__(self):
        self.old = [(CFG.peelqa, 'SOLUTIONS_ROOT', CFG.peelqa.SOLUTIONS_ROOT), (CFG.paths, 'PHASE2_ROOT', CFG.paths.PHASE2_ROOT),
                    (CFG.paths, 'DATA_DECISIONS', CFG.paths.DATA_DECISIONS), (ds, 'resolve_positions', ds.resolve_positions),
                    (ds, 'read_peel_file', ds.read_peel_file)]
        CFG.peelqa.SOLUTIONS_ROOT, CFG.paths.PHASE2_ROOT, CFG.paths.DATA_DECISIONS = self.p1, self.p2, self.decisions
        ds.resolve_positions = lambda meta, positions_file=None: ds.positions_from_file(D.POSITIONS_CSV)
        reader = ds.read_peel_file

        def read(path):
            self.read.append(path)
            return reader(path)
        ds.read_peel_file = read
        return self

    def __exit__(self, *exc):
        for o, k, v in self.old:
            setattr(o, k, v)

    def go(self, *more, item=ITEM):
        """Run the step as the chain does; returns (exit code, what it printed)."""
        self.read.clear()
        # a run is named by its step, second, host and process: two runs of this one process within a second would share
        # superseded/<run id>/, where nothing is moved over an earlier file (the hour's runs are separate processes)
        while int(time.time()) == Tree.last_second:
            time.sleep(0.02)
        text = io.StringIO()
        with contextlib.redirect_stdout(text), contextlib.redirect_stderr(text):
            rc = cli.main(['peelqa', '--epochs', item, '--cores', 'none', '--out', self.out] + list(more))
        Tree.last_second = int(time.time())                   # no run named so far can carry a later second
        self.text = text.getvalue()
        return rc

    def rec(self):
        with open(stages.hour_record_path(self.out, ITEM)) as f:
            return json.load(f)

    def bands(self):
        return {e['subband']: e for e in self.rec()['band_hours']}

    def unit(self, name):
        return record.load_record(self.out, 'peelqa', f'{ITEM}.{name}')

    def files(self, d=None):
        """{path under the hour's directory: (inode, modification time)}, without superseded/."""
        out = {}
        for p in glob.glob(os.path.join(self.hour, '*')) + glob.glob(os.path.join(self.hour, 'reduced', '*')):
            if os.path.isfile(p):
                out[os.path.relpath(p, self.hour)] = (os.stat(p).st_ino, os.stat(p).st_mtime_ns)
        return out

    def superseded(self):
        return sorted(os.path.basename(p) for p in glob.glob(os.path.join(self.hour, 'superseded', '*', '*')))


def names(paths):
    return [os.path.basename(p).split('_')[0] for p in paths]


_HOUR, _CLEAN, _BAD = {}, {}, {}


def full_hour(kept=_HOUR, bands=BANDS, sources=SOURCES):
    """The tree of the 11-subband hour (a refit) after one run, kept for the later tests, which only read it."""
    if not kept:
        t = Tree(bands, sources=sources)
        with t:
            kept.update(tree=t, rc=t.go(), text=t.text, read=list(t.read))
    return kept['tree']


def clean_hour():
    """The same hour without the noisy subbands 59, 78 and 82 MHz: no refit, and the fit over all subbands is a measurement."""
    return full_hour(_CLEAN, [b for b in BANDS if b not in ('59MHz', '78MHz', '82MHz')])


def hour_with_bad_subbands():
    """The same hour with Tau A alone, which is below the noise floor at 59 and 82 MHz: measured without these two."""
    return full_hour(_BAD, sources=('Tau A',))


# =================================================================================================================================
def test_an_hour_with_four_subbands_missing():
    t = full_hour()
    assert _HOUR['rc'] == 0, _HOUR['text']
    assert names(_HOUR['read']) == BANDS, _HOUR['read']                           # each file once, in the hour's order
    r, bands = t.rec(), t.bands()
    assert r['status'] == 'measured' and r['n_measurements'] == 11 and list(bands) == list(CFG.instrument.ALL_SUBBANDS)
    assert r['subbands_without_solutions'] == MISSING and not r['refused_subbands']
    for b in MISSING:
        assert bands[b]['status'] == 'no solutions' and bands[b]['reason'] == f'no peel solutions saved for {b}'
        assert t.unit(b)['status'] == 'no-input' and b in _HOUR['text']
    # the evidence a later rule on removing solution files may rely on
    for b in BANDS:
        u = t.unit(b)
        m = u['meta']['measurement']
        with open(library()[b], 'rb') as f:
            sha = ds._sha256(f.read())
        assert u['status'] == 'done' and m['both_passed'] is True and set(m['reductions']) == set(stages.TOOLS), u
        assert (m['input']['sha256'], m['input']['path']) == (sha, t.path(b))
        assert m['input']['size'] == os.path.getsize(library()[b]) and u['meta']['phase1_run'] == RUN
        assert {o['class'] for o in u['outputs']} == {'peelqa_diffscale_reduced', 'peelqa_antresp_reduced'}
    # the reductions are the tools' own
    with t:
        pf = ds.read_peel_file(library()['55MHz'])
        for tool, name in ((ds, 'diffractive_scale'), (br, 'beam_response')):
            raw = tool.reduce_opened(pf, SCRATCH)[1]
            mine = os.path.join(t.hour, 'reduced', bands['55MHz']['reductions'][name]['file'])
            with np.load(io.BytesIO(raw)) as a, np.load(mine) as z:
                assert set(a.files) == set(z.files)
                for k in a.files:
                    assert k == 'provenance_json' or np.array_equal(a[k], z[k], equal_nan=a[k].dtype.kind in 'fc'), (name, k)
    # the hour's values are those of the tool's record, a refit without 78 and 82 MHz
    d = r['diffractive_scale']
    with open(os.path.join(t.hour, next(p['file'] for p in d['products'] if p['class'] == 'peelqa_diffscale_record'))) as f:
        tool = json.load(f)
    assert d['refit'] is True and d['status'] == tool['status'] == ds.MEASURED_CENSORED, d['status_text']
    assert d['headline'] == tool['headline'] and d['headline']['subbands_left_out'] == {'Cas A': ['78MHz', '82MHz']}
    assert d['headline']['left_out_reasons'] == {'Cas A': dict.fromkeys(['78MHz', '82MHz'], ds.BELOW_FLOOR)} and d['outer_antennas_missing'] == {}
    assert d['all_subbands']['r_diff_60MHz_m'] is None and d['all_subbands']['status'] == ds.NO_MEASUREMENT, d['all_subbands']
    assert sorted(s['band'] for s in tool['subbands']) == sorted(BANDS)
    b = r['beam_response']
    assert not b['refused'] and b['band_hours_used'] == 11 and len(b['products']) == 3, b
    assert sorted(t.files()) == sorted(r['files'] + [f'peelqa_{ITEM}.json']) and not t.superseded()
    u = t.unit('hour')
    assert u['status'] == 'done' and len(u['outputs']) == 8 and all(x['passed'] for x in u['tests']), u['tests']
    # without the noisy subbands: no refit, and the all-subband fit with its value at a fixed slope
    t = clean_hour()
    d = t.rec()['diffractive_scale']
    with open(glob.glob(os.path.join(t.hour, 'diffscale_*.json'))[0]) as f:
        c = json.load(f)['combined']
    assert _CLEAN['rc'] == 0 and d['refit'] is False and d['status'] == ds.MEASURED, d['status_text']
    assert d['all_subbands']['r_diff_60MHz_m'] == c['r_diff_60MHz_m'] is not None
    assert d['fixed_slope'] == {'beta': 1.89, **{f'r_diff_{f}MHz_m': c[f'r_diff_{f}MHz_fixed_beta_m'] for f in (23, 46, 60, 73)}}
    assert 0 < d['fixed_slope']['r_diff_23MHz_m'] < d['fixed_slope']['r_diff_46MHz_m'] < d['fixed_slope']['r_diff_73MHz_m'], d['fixed_slope']


def test_a_retry_measures_nothing_again():
    t = full_hour()
    with t:
        before, units = t.files(), {b: t.unit(b) for b in BANDS}
        first = t.rec()
        assert t.go() == 0 and t.read == [], t.text
        after = t.files()
        rec_name = f'peelqa_{ITEM}.json'
        assert {k: v for k, v in after.items() if k != rec_name} == {k: v for k, v in before.items() if k != rec_name}
        assert {b: t.unit(b) for b in BANDS} == units                              # the done records stay as they are
        r = t.rec()
        assert all(e['status'] == 'already measured' and e['both_passed'] and e['reason'].startswith('already measured 20')
                   for b, e in t.bands().items() if b in BANDS), t.bands()
        assert r['n_measurements'] == 11 and r['run_id'] != first['run_id'] and not t.superseded()
        for k in ('diffractive_scale', 'beam_response'):
            assert r[k]['reused'] is True and dict(r[k], reused=False) == first[k], k
        assert t.text.count('already measured') == 11, t.text


def test_a_subband_that_arrives_later_is_the_only_one_read():
    with Tree(FEW[:2]) as t:
        assert t.go() == 0 and names(t.read) == FEW[:2], t.text
        old, before = t.rec(), t.files()
        t.put(FEW[2:])
        assert t.go() == 0 and names(t.read) == FEW[2:], t.text
        r, after = t.rec(), t.files()
        assert [e['status'] for e in r['band_hours'] if e['subband'] in FEW] == ['already measured'] * 2 + ['measured']
        assert r['n_measurements'] == 3 and not r['diffractive_scale']['reused'] and not r['beam_response']['reused']
        for f in before:
            assert not f.startswith('reduced') or after[f] == before[f], f
        # the products of two subbands are aside, not deleted, and only those of three are in the hour's directory
        gone = {p['file'] for k in ('diffractive_scale', 'beam_response') for p in old[k]['products']} - set(r['files'])
        assert gone and gone <= set(t.superseded()), (gone, t.superseded())
        assert sorted(after) == sorted(r['files'] + [f'peelqa_{ITEM}.json'])
        assert len(glob.glob(os.path.join(t.hour, 'antresp*.npz'))) == 1            # one combined product, never a second row
        # the solution files removed: the measurement stays, and says so
        t.remove_solutions()
        assert t.go() == 0 and t.read == [], t.text
        r = t.rec()
        assert r['n_measurements'] == 3 and r['status'] == 'measured' and t.unit('50MHz')['status'] == 'done'
        assert all('removed since' in e['reason'] for e in r['band_hours'] if e['subband'] in FEW), r['band_hours']
        # the whole tree is gone (not mounted): the measurement stays too, and the tree is named
        os.rename(t.p1, t.p1 + '_away')
        assert t.go() == 2 and t.read == [], t.text
        r = t.rec()
        assert r['n_measurements'] == 3 and r['diffractive_scale']['products'] and r['status'] == 'measured', r['reason']
        assert all(f'{t.p1} does not exist' in e['reason'] for e in r['band_hours']), r['band_hours']


def test_what_is_measured_again():
    with Tree(FEW[:2]) as t, open(library()['55MHz'], 'rb') as f:
        raw = f.read()
        assert t.go() == 0 and t.superseded() == []
        assert t.go('--fresh') == 0 and names(t.read) == FEW[:2], t.text
        n = len(t.superseded())
        assert n >= 4, t.superseded()                                               # the reductions it replaced, kept
        t.write('55MHz', raw)                                                       # the same bytes, another file
        os.utime(t.path('55MHz'), ns=(1, 1))
        assert t.go() == 0 and names(t.read) == ['55MHz'], t.text
        t.p1, was = os.path.join(t.d, 'moved'), t.p1                                # the same files, in another tree
        os.rename(was, t.p1)
        CFG.peelqa.SOLUTIONS_ROOT = t.p1
        assert t.go() == 0 and t.read == [t.path(b) for b in FEW[:2]] and t.bands()['55MHz']['input']['path'] == t.path('55MHz'), t.text
        old = br.STEP_VERSION
        br.STEP_VERSION = old + ' (test)'
        try:
            assert t.go() == 0 and names(t.read) == FEW[:2], t.text
        finally:
            br.STEP_VERSION = old
        assert t.go() == 0 and names(t.read) == FEW[:2], t.text                     # and back
        p = os.path.join(t.hour, 'reduced', t.bands()['50MHz']['reductions']['beam_response']['file'])
        with open(p, 'r+b') as g:
            g.truncate(os.path.getsize(p) // 2)
        assert t.go() == 0 and names(t.read) == ['50MHz'], t.text
        assert t.rec()['n_measurements'] == 2 and t.go() == 0 and t.read == [], t.text
        r = t.rec()
        assert r['diffractive_scale']['reused'] and r['beam_response']['reused'], r
        with open(stages.hour_record_path(t.out, ITEM), 'w') as g:
            json.dump(dict(r, injected={'run': 'test'}), g)
        assert t.go() == 0 and not t.rec()['injected'] and not t.rec()['diffractive_scale']['reused'], t.text   # an injected run's fit
        # an injected run's products are never taken for the hour's, nor the hour's for an injected run's
        sel = stages.select_inputs(LST, DATE, CFG)[0]
        e = next(x for x in sel if x['subband'] == '50MHz')
        fake = type('R', (), dict(fresh=False, out_root=t.out))()
        held = stages.held_reductions(fake, f'{ITEM}.50MHz', e)
        assert set(held) == set(stages.TOOLS) and stages.already_measured(fake, e, held)
        act = stages.injected.active
        stages.injected.active = lambda: True
        try:
            assert stages.held_reductions(fake, f'{ITEM}.50MHz', e) == {}
        finally:
            stages.injected.active = act
        # a replaced file is never moved over one that is already aside
        fake.run_id = 'twice'
        for text in ('first', 'second'):
            with open(os.path.join(t.hour, 'x'), 'w') as g:
                g.write(text)
            try:
                stages._move_aside([os.path.join(t.hour, 'x')], t.hour, fake)
                assert text == 'first'
            except stages.record.Refusal as ex:
                assert text == 'second' and 'is not moved over it' in str(ex), ex
        with open(os.path.join(t.hour, 'superseded', 'twice', 'x')) as g:
            assert g.read() == 'first' and os.path.isfile(os.path.join(t.hour, 'x'))


def _value(html, title='subbands above 40 MHz'):
    """The scale at 46 MHz that the email's table shows, without its error; None = no table."""
    return _row(html, title)[3].split(' ')[0] if '<table' in html else None


def test_a_valid_measurement_outlives_its_solution_file():
    """The solution files removed, and then a new version of each tool: what cannot be measured again is kept, marked and shown."""
    with Tree(FEW) as t:
        assert t.go() == 0, t.text
        first, before = t.bands(), t.files()
        shown = _value(_mail(t.out, _chain()))
        assert float(shown.replace(',', '')) > 0
        t.remove_solutions()
        was = {'beam_response': br.STEP_VERSION, 'diffractive_scale': ds.REDUCE_STEP_VERSION}
        br.STEP_VERSION, ds.REDUCE_STEP_VERSION = (v + ' (test)' for v in was.values())
        try:
            for more in ((), ('--fresh',)):                                         # nothing to measure from: --fresh changes nothing
                assert t.go(*more) == 0 and t.read == [], t.text
                r = t.rec()
                assert r['n_measurements'] == 3 and r['status'] == 'measured', r['reason']
                assert r['diffractive_scale']['reused'] == (not more), 'the fit itself can be made again, and --fresh makes it'
                for b in FEW:
                    for name, v in was.items():
                        why = f'made by the older version {v}, now {v} (test) (the solution file has been removed since)'
                        assert t.bands()[b]['reductions'][name] == dict(first[b]['reductions'][name], kept=why), t.bands()[b]
                assert {k: v for k, v in t.files().items() if k.startswith('reduced')} == {
                    k: v for k, v in before.items() if k.startswith('reduced')}
                assert not any('educed' in f for f in t.superseded()), t.superseded()
                assert _passes('peelqa_hour_record', stages.hour_record_path(t.out, ITEM))
            html = _mail(t.out, _chain())
        finally:
            br.STEP_VERSION, ds.REDUCE_STEP_VERSION = was.values()
        assert '3 of 15 subbands measured' in html and _value(html) == shown, html
        day = first['55MHz']['reductions']['beam_response']['measured_utc'][:10]
        for words, v in (('the per-antenna amplitudes', br.STEP_VERSION.replace('beam_response', 'per-antenna amplitudes')),
                         ('the diffractive scale', ds.REDUCE_STEP_VERSION)):
            assert (f'Kept from an earlier measurement of {day}, {words} of 50MHz, 55MHz, 64MHz: made by the older version {v}, now {v} '
                    '(test) (the solution file has been removed since).') in html, html
        # with the versions back it is an ordinary earlier measurement
        assert t.go() == 0 and not any(x['kept'] for e in t.rec()['band_hours'] for x in e['reductions'].values())
        assert 'Kept from' not in _mail(t.out, _chain())
        # the reductions lost as well: what was made from them stands, marked, and the hour says what it lost
        fit, aside = t.rec()['diffractive_scale'], t.superseded()
        for f in list(t.files()):
            if f.startswith('reduced'):
                os.remove(os.path.join(t.hour, f))
        assert t.go() == 2 and t.rec()['n_measurements'] == 0, t.text
        for tool in ('diffractive_scale', 'beam_response'):
            assert t.rec()[tool]['kept'] == 'no reduction of any subband is left' and t.rec()[tool]['products'], t.rec()[tool]
        assert t.rec()['diffractive_scale']['products'] == fit['products'] and t.superseded() == aside
        assert _passes('peelqa_hour_record', stages.hour_record_path(t.out, ITEM))
        html = _mail(t.out, _chain())
        assert 'The values below are from the earlier fit' in html and _value(html) == shown, html
        assert 'no reduction of any subband is left' in html, html


def test_a_refused_attempt_replaces_nothing():
    """A new fit, or a new reduction, that is refused: the earlier one stays in the hour and is shown with its date."""
    with Tree(FEW) as t:
        assert t.go() == 0, t.text
        first, before = t.rec(), t.files()
        shown = _value(_mail(t.out, _chain()))
        assert float(shown.replace(',', '')) > 0
        fit, version = ds.fit_hour, ds.STEP_VERSION

        def refuse(*a, **k):
            raise ds.DiffScaleRefusal('no two subbands agree')
        ds.fit_hour, ds.STEP_VERSION = refuse, version + ' (test)'
        try:
            assert t.go() == 2 and t.read == [], t.text
            html = _mail(t.out, _chain('refused', rc=2))
        finally:
            ds.fit_hour, ds.STEP_VERSION = fit, version
        d = t.rec()['diffractive_scale']
        assert not t.superseded() and t.files().keys() == before.keys(), t.superseded()
        assert d['headline'] == first['diffractive_scale']['headline'] and d['kept'] == 'no two subbands agree', d
        assert 'Peel measurement failed</b>: the fit of the diffractive scale: no two subbands agree.' in html, html
        assert (f'<b>The values below are from the earlier fit</b>, of {d["made_utc"]}, made by the older version {version}.') in html \
            and _value(html) == shown and d['made_utc'] == first['diffractive_scale']['made_utc'], html
        assert _passes('peelqa_hour_record', stages.hour_record_path(t.out, ITEM))
        assert t.go() == 0 and t.rec()['diffractive_scale']['kept'] is None and t.rec()['reason'] == '', t.text

        # a fit that is made but fails its content tests never takes the earlier one's place
        def negative(*a, **k):
            r, dsts = fit(*a, **k)
            with open(dsts['record']) as f:
                x = json.load(f)
            x['headline']['r_diff_60MHz_m'] *= -1
            with open(dsts['record'], 'w') as f:
                json.dump(x, f)
            return r, dsts
        ds.fit_hour, kept = negative, t.files()
        try:
            assert t.go('--fresh') == 2, t.text
        finally:
            ds.fit_hour = fit
        d, h = t.rec()['diffractive_scale'], first['diffractive_scale']['headline']
        assert d['headline'] == h and 'peelqa_diffscale_record' in d['kept'], d
        assert {k: v for k, v in t.files().items() if k.startswith('diffscale')} == {
            k: v for k, v in kept.items() if k.startswith('diffscale')}, t.files()
        assert [f for f in glob.glob(os.path.join(t.hour, 'unproven', '*', '*')) if f.endswith('.json')], t.text
        now = {b: e['reductions']['diffractive_scale']['sha256'] for b, e in t.bands().items() if e['reductions']}
        assert now != d['input_sha256'] and _passes('peelqa_hour_record', stages.hour_record_path(t.out, ITEM))     # of the earlier ones
        assert t.go() == 0 and t.rec()['reason'] == '', t.text
        # a reduction
        reduce = ds.reduce_opened

        def noisy(pf, *a, **k):
            if pf['band'] == '55MHz':
                raise ds.DiffScaleRefusal('no snapshot solved')
            return reduce(pf, *a, **k)
        ds.reduce_opened = noisy
        try:
            assert t.go('--fresh') == 2 and names(t.read) == FEW, t.text
        finally:
            ds.reduce_opened = reduce
        e = t.bands()['55MHz']
        assert e['status'] == 'refused' and set(e['reductions']) == set(stages.TOOLS) and e['both_passed'], e
        x = e['reductions']['diffractive_scale']
        assert x['kept'] == 'a new measurement was refused' and e['reductions']['beam_response']['kept'] is None, e
        assert os.path.join('reduced', x['file']) in t.rec()['files'] and sorted(t.rec()['diffractive_scale']['input_sha256']) == FEW
        with open(glob.glob(os.path.join(t.hour, 'diffscale_*.json'))[0]) as f:
            left = [r['band'] for r in json.load(f)['refused_subbands']]
        assert '55MHz' not in left and not set(left) & set(FEW), left                # it is in the fit, by its earlier reduction
        html = _mail(t.out, _chain('refused', rc=2))
        assert 'Peel measurement of 55MHz failed: the diffractive scale: no snapshot solved.' in html, html
        assert 'the diffractive scale of 55MHz: a new measurement was refused.' in html and _value(html) == shown, html
        # without --fresh the earlier reduction stands: the same file, version and settings
        assert t.go() == 0 and t.read == [] and not t.bands()['55MHz']['reductions']['diffractive_scale']['kept'], t.text
        # an earlier fit that holds a subband excluded since does not stand in for one that is refused
        assert t.rec()['diffractive_scale']['headline']['r_diff_60MHz_m'] > 0
        t.exclude('55MHz')
        ds.fit_hour = refuse
        try:
            assert t.go() == 2 and t.read == [], t.text
        finally:
            ds.fit_hour = fit
        d = t.rec()['diffractive_scale']
        assert d['products'] == [] and d['refused'] == 'no two subbands agree' and 'headline' not in d, d
        assert any(f.startswith('diffscale_') for f in t.superseded()), t.superseded()
        assert _value(_mail(t.out, _chain('refused', rc=2))) is None


def _the_older_version_is_named(html, b):
    """Whether the email says of the block ``b``, whose version gave the scale at 60 and 150 MHz, that it is of an older version: once,
    with that version and its values at 60 MHz, and in every cell of a scale, never as a value that is missing."""
    h, a, x = b['headline'], b['all_subbands'], b['fixed_slope']

    def at_60(v, e=None):
        return f'{v:,.0f}' + (f' &plusmn; {e:,.0f}' if e else '') + (' (extrapolated)' if v > 2400 else '')
    said = (f'<b>This fit is of an older version</b>, {b["version"]}, which does not give the diffractive scale at 23, 46 and 73 MHz. '
            f'At 60 MHz it is, in m: subbands above 40 MHz, {at_60(h["r_diff_60MHz_m"], h["r_diff_60MHz_err_widened_jackknife_m"])}')
    limit = h.get('limit_beside_value')
    said += f'; &ge; {at_60(limit["r_diff_60MHz_lower_m"])}' if limit else ''
    said += (f'; all subbands, {at_60(a["r_diff_60MHz_m"], a["r_diff_60MHz_err_widened_jackknife_m"]) if a["r_diff_60MHz_m"] else "&ndash;"}; '
             f'all subbands, slope held at 1.89, {at_60(x["r_diff_60MHz_m"]) if x["r_diff_60MHz_m"] else "&ndash;"}.')
    assert html.count('This fit is of an older version') == 1 and said in html, (said, html)
    for title in ('subbands above 40 MHz', 'all subbands', 'all subbands, slope held'):
        assert _row(html, title)[2:5] == ['not given by the older version'] * 3, _row(html, title)
    assert '150 MHz' not in html
    return True


def test_a_record_of_version_1_9_is_named_or_refused():
    """Gregg 2026-12-27: version 1.9 (record schema 9) gave the scale at 60 and 150 MHz.  Its record of LST 08h 2024-12-24 is refused as a
    new product, and the block that the hour record keeps from it is read with its own frequencies: no fault, and the email names the
    version where a cell has no value."""
    with open(os.path.join(ROOT, 'tests', 'fixtures', 'diffractive_scale_record_schema9.json')) as f:
        old = json.load(f)
    r, d = old['record'], tempfile.mkdtemp(dir=SCRATCH)
    assert r['schema'] == 9 and r['code']['step_version'].startswith('diffractive_scale 1.9 ') and r['headline']['r_diff_150MHz_m'] > 0
    p = os.path.join(d, old['name'])
    with open(p, 'w') as f:
        json.dump(r, f)
    said = {t['name'].split('.')[-1]: t for t in validate.run('peelqa_diffscale_record', p, lst=r['lst'], date=r['date'])}['record_values']
    assert not said['passed'] and said['detail'] == f'schema 9, not {ds.RECORD_SCHEMA}', said
    block = stages.product_values('diffractive_scale', p)
    assert block['headline'] == r['headline'] and block['all_subbands'].get('r_diff_150MHz_m', 'absent') == r['combined'].get('r_diff_150MHz_m')
    assert block['fixed_slope'] == {'beta': 1.89, 'r_diff_60MHz_m': r['combined'].get('r_diff_60MHz_fixed_beta_m'),
                                    'r_diff_150MHz_m': r['combined'].get('r_diff_150MHz_fixed_beta_m')}, block['fixed_slope']
    assert not [k for part in ('headline', 'all_subbands', 'fixed_slope') for k in block[part] if '23MHz' in k or '46MHz' in k or '73MHz' in k]
    rec = copy.deepcopy(clean_hour().rec())
    b = rec['diffractive_scale'] = dict(rec['diffractive_scale'], **block, version=r['code']['step_version'])
    os.makedirs(os.path.join(d, LST, DATE))

    def mailed():
        with open(stages.hour_record_path(d, ITEM), 'w') as f:
            json.dump(rec, f)
        return _mail(d, _chain())
    html = mailed()
    assert b['headline']['limit_beside_value'] and _the_older_version_is_named(html, b)
    assert _row(html, 'subbands above 40 MHz')[-1] == 'not ranked: a refit', html
    # a lower limit of that version
    b['headline'].update({k: None for k in b['headline'] if k.startswith(('r_diff', 'beta', 'D1km'))}, fit=None, status=ds.LOWER_LIMIT,
                         lower_limit=b['headline']['limit_beside_value'], limit_beside_value=None, no_value_status=ds.NO_MEASUREMENT,
                         data_problem_subbands={})
    b.update(status=ds.LOWER_LIMIT)
    html = mailed()
    assert 'At 60 MHz it is, in m: subbands above 40 MHz, &ge; 12,119 (extrapolated); all subbands, ' in html, html
    assert _row(html, 'subbands above 40 MHz')[2:5] == ['not given by the older version'] * 3 and 'A lower limit, not a measurement' in html, html
    # a fit of this version says nothing of the kind
    assert 'older version' not in _mail(clean_hour().out, _chain())


def test_a_fit_of_version_1_8_outlives_a_refused_one():
    """Review 2026-12-26: the block of an hour record that version 1.8 wrote (record schema 8, without outer_antennas_missing) is read by
    its own rule.  On the real record of LST 03h 2024-12-22 and the block that version 1.8's code quoted from it: no fault, a fault
    when a value differs, and an attempt to fit the hour again that is refused leaves it in place."""
    with open(os.path.join(ROOT, 'tests', 'fixtures', 'diffractive_scale_record_schema8.json')) as f:
        old = json.load(f)
    assert old['record']['schema'] == 8 and old['step_version'].startswith('diffractive_scale 1.8 ') and 'outer_antennas_missing' not in old['block']
    with Tree(FEW) as t:
        assert t.go() == 0, t.text
        r = t.rec()
        d, p = r['diffractive_scale'], os.path.join(t.hour, old['name'])
        gone = {x['file'] for x in d['products']}
        for x in gone:
            os.remove(os.path.join(t.hour, x))
        with open(p, 'w') as f:
            json.dump(old['record'], f)
        product = dict(stages._file(p), **{'class': 'peelqa_diffscale_record', 'ctx': {'lst': LST, 'date': DATE}})
        kept = {k: d[k] for k in ('key', 'phase1_runs', 'made_utc', 'reused', 'refused', 'kept')}
        b = dict(kept, **old['block'], products=[product], version=old['step_version'], key='0' * 64)     # another version, another key
        assert stages.block_faults('diffractive_scale', b, t.hour) == []
        for change in (dict(refit=True), dict(subbands_missing=['82MHz']), dict(headline=dict(b['headline'], r_diff_60MHz_m=1.0))):
            assert stages.block_faults('diffractive_scale', dict(b, **change), t.hour) == [f'{next(iter(change))} is not that of {old["name"]}'], change
        r.update(diffractive_scale=b, files=sorted(set(r['files']) - gone | {old['name']}))
        with open(stages.hour_record_path(t.out, ITEM), 'w') as f:
            json.dump(r, f)
        fit = ds.fit_hour

        def refuse(*a, **k):
            raise ds.DiffScaleRefusal('no two subbands agree')
        ds.fit_hour = refuse
        try:
            assert t.go() == 2, t.text
        finally:
            ds.fit_hour = fit
        d = t.rec()['diffractive_scale']
        assert d['kept'] == 'no two subbands agree', (d['kept'], d['refused'], t.text)
        assert d['products'] == [product], (d['products'], product)
        assert d['headline'] == old['block']['headline'], d['headline']
        assert _passes('peelqa_hour_record', stages.hour_record_path(t.out, ITEM)) and not t.superseded()
        assert os.path.isfile(p) and _the_older_version_is_named(_mail(t.out, _chain('refused', rc=2)), b), t.text
        assert t.go() == 0 and t.rec()['diffractive_scale']['version'] == ds.STEP_VERSION and 'outer_antennas_missing' in t.rec()['diffractive_scale']


def test_a_truncated_file_is_refused_and_the_hour_is_fitted_from_the_others():
    with Tree(FEW) as t, open(library()['55MHz'], 'rb') as f:
        raw = f.read()
        t.write('55MHz', raw[:len(raw) // 2])
        assert t.go() == 2 and names(t.read) == FEW, t.text
        r, e = t.rec(), t.bands()['55MHz']
        assert e['status'] == 'refused' and 'not a readable npz' in e['reason'] and not e['both_passed'] and not e['reductions']
        assert r['status'] == 'measured' and r['n_measurements'] == 2 and list(r['refused_subbands']) == ['55MHz'], r['status']
        u = t.unit('55MHz')
        assert u['status'] == 'refused' and 'measurement' not in u['meta'] and not u['outputs'], u
        d = r['diffractive_scale']
        with open(os.path.join(t.hour, next(p['file'] for p in d['products'] if p['class'] == 'peelqa_diffscale_record'))) as g:
            fit = json.load(g)
        assert '55MHz' in fit['subbands_missing'], fit['subbands_missing']
        assert [(x['band'], x['input'], x['reason']) for x in fit['refused_subbands']] == [('55MHz', t.path('55MHz'), e['reason'])]
        # repaired: only it is read, and the refusal is gone from the record
        t.write('55MHz', raw)
        assert t.go() == 0 and names(t.read) == ['55MHz'], t.text
        r = t.rec()
        assert r['n_measurements'] == 3 and not r['refused_subbands'], r['refused_subbands']


def test_a_file_that_changes_while_it_is_read():
    with Tree(FEW[:2]) as t:
        reader = ds.read_peel_file

        def read(path):
            out = reader(path)
            if '55MHz' in path:
                with open(path, 'rb') as f:
                    raw = f.read()
                t.write('55MHz', raw + b' ')
            return out
        ds.read_peel_file = read
        try:
            assert t.go() == 2, t.text
        finally:
            ds.read_peel_file = reader
        e = t.bands()['55MHz']
        assert e['status'] == 'refused' and 'changed while it was read' in e['reason'], e
        assert not glob.glob(os.path.join(t.hour, 'reduced', '*55MHz*')) and t.rec()['n_measurements'] == 1


def test_one_of_the_two_measurements_refused():
    with Tree(FEW[:2]) as t:
        reduce = br.reduce_opened

        def refuse(pf, *a, **k):
            if pf['band'] == '55MHz':
                raise ds.DiffScaleRefusal('test refusal')
            return reduce(pf, *a, **k)
        br.reduce_opened = refuse
        try:
            assert t.go() == 2, t.text
        finally:
            br.reduce_opened = reduce
        r, e, u = t.rec(), t.bands()['55MHz'], t.unit('55MHz')
        assert e['reason'] == 'the per-antenna amplitudes: test refusal' and set(e['reductions']) == {'diffractive_scale'}, e
        assert e['both_passed'] is False and u['meta']['measurement']['both_passed'] is False and u['status'] == 'refused'
        # the half that was made counts in the diffractive scale, and never as a measured subband
        assert r['n_measurements'] == 1 and list(r['refused_subbands']) == ['55MHz'], r['refused_subbands']
        with open(glob.glob(os.path.join(t.hour, 'diffscale_*.json'))[0]) as f:
            assert [s['band'] for s in json.load(f)['subbands']] == FEW[:2]
        assert t.go() == 0 and names(t.read) == ['55MHz'] and t.rec()['n_measurements'] == 2, t.text
        # a reduction that fails its content test is refused too, and never takes the place of the earlier one
        good = {b: t.bands()[b]['reductions']['beam_response'] for b in FEW[:2]}

        def wrong(pf, out, **k):
            return reduce(dict(pf, sha256='f' * 64), out, **k)
        br.reduce_opened = wrong
        try:
            assert t.go('--fresh') == 2, t.text
        finally:
            br.reduce_opened = reduce
        for b in FEW[:2]:
            e, u = t.bands()[b], t.unit(b)
            assert e['status'] == 'refused' and 'reduced_values' in e['reason'] and u['status'] == 'refused', e
            assert e['reductions']['beam_response'] == dict(good[b], kept='a new measurement was refused') and e['both_passed'], e
            assert u['meta']['measurement']['both_passed'] is False and [o['class'] for o in u['outputs']] == ['peelqa_diffscale_reduced']
        assert t.rec()['n_measurements'] == 2 and _passes('peelqa_hour_record', stages.hour_record_path(t.out, ITEM))
        away = glob.glob(os.path.join(t.hour, 'unproven', '*', '*'))
        assert sorted(os.path.basename(p) for p in away) == sorted(x['file'] for x in good.values()), away


def test_two_runs_of_one_subband():
    def pick(t, band='55MHz'):
        with t:
            sel, where = stages.select_inputs(LST, DATE, CFG)
        e = next(x for x in sel if x['subband'] == band)
        return e['state'], (e['path'] or '').split(os.sep)[-4:-3], e['reason'], where
    # complementary runs: each subband has one, all are used
    t = Tree(FEW[:2])
    t.put(FEW[2:], RUN2)
    assert pick(t)[:3] == (None, [RUN], '') and pick(t, '64MHz')[:3] == (None, [RUN2], '')
    assert pick(t)[3]['phase1_runs'] == [RUN, RUN2]
    # no log: solutions in two runs, or a second run without solutions (it may have made the images), are refused
    t.put(['55MHz'], RUN2)
    st, path, why, _w = pick(t)
    assert st == 'refused' and path == [] and RUN in why and RUN2 in why and 'no Phase 2 log' in why, why
    t = Tree(FEW)
    os.makedirs(os.path.join(t.p1, LST, DATE, RUN2, '55MHz', 'I'))
    st, _p, why, _w = pick(t)
    assert st == 'refused' and RUN2 in why and pick(t, '50MHz')[0] is None, why
    # the log decides, whichever run is newer; the latest Science directory is the hour's
    t = Tree(FEW)
    t.put(FEW, RUN2)
    t.log({b: RUN2 for b in FEW}, 'Science_20241222_080000')
    t.log({b: RUN for b in FEW})
    assert pick(t)[:3] == (None, [RUN], '') and pick(t)[3]['phase2_log_names_runs'] is True
    t.log({b: RUN2 for b in FEW}, 'Science_20241224_080000')
    assert pick(t)[:3] == (None, [RUN2], '')
    # the run the log names has no solutions: said, and the other run's are never taken instead
    os.remove(t.path('55MHz', RUN2))
    st, path, why, _w = pick(t)
    assert st == 'no solutions' and RUN2 in why and f'{RUN} holds some' in why and path == [RUN2], (st, path, why)
    # a log without the subband
    t.log({'50MHz': RUN}, 'Science_20241225_080000')
    st, _p, why, _w = pick(t)
    assert st == 'refused' and 'names no Phase 1 run of 55MHz' in why, why
    assert pick(t, '69MHz')[:3:2] == ('no solutions', 'no peel solutions saved for 69MHz')
    # through the step: the subband without a choice is refused, the others are measured
    with Tree(FEW[:2]) as t:
        t.put(['55MHz'], RUN2)
        assert t.go() == 2 and names(t.read) == ['50MHz'], t.text
        assert t.rec()['n_measurements'] == 1 and 'in 2 Phase 1 runs' in t.rec()['refused_subbands']['55MHz']
    # measured, and then the log names another run, without solutions: the hour's images are not of the run that was measured
    with Tree(FEW[:2]) as t:
        assert t.go() == 0 and t.rec()['n_measurements'] == 2, t.text
        t.log({'50MHz': RUN, '55MHz': RUN2})
        assert t.go() == 0 and t.read == [], t.text
        e = t.bands()['55MHz']
        assert e['status'] == 'no solutions' and RUN2 in e['reason'] and not e['reductions'], e
        assert t.rec()['n_measurements'] == 1 and any('55MHz' in f for f in t.superseded()), t.superseded()
        t.log({b: RUN for b in FEW})
        assert t.go() == 0 and t.read == [t.path('55MHz')], t.text
        assert t.rec()['diffractive_scale']['products'] and t.rec()['beam_response']['products']
        # the log names the other run for every subband: neither the reductions nor the hour's fit and summary of the first run stand
        t.log({b: RUN2 for b in FEW})
        assert t.go() == 0 and t.read == [], t.text
        r = t.rec()
        assert r['status'] == 'no peel solutions saved' and r['files'] == [] and not r['reason'], r
        assert r['diffractive_scale'] is None and r['beam_response'] is None and not t.files().keys() - {f'peelqa_{ITEM}.json'}, t.files()
    # measured, and then a second run of the subband appears and no log says which made the images: refused, never 'already measured'
    with Tree(FEW[:2]) as t:
        assert t.go() == 0, t.text
        was = t.bands()['55MHz']['reductions']
        os.makedirs(os.path.dirname(t.path('55MHz', RUN2)))
        assert t.go() == 2 and t.read == [], t.text
        e = t.bands()['55MHz']
        assert e['status'] == 'refused' and RUN2 in e['reason'] and t.bands()['50MHz']['status'] == 'already measured', e
        assert e['reductions'] == {k: dict(v, kept='a new measurement was refused') for k, v in was.items()}, e


def test_an_hour_without_files_and_an_hour_of_bad_files():
    with Tree() as t:
        assert t.go() == 0 and t.read == [], t.text
        r = t.rec()
        assert r['status'] == 'no peel solutions saved' and r['n_measurements'] == 0 and not r['files'], r
        assert r['diffractive_scale'] is None and r['beam_response'] is None and r['reason'] == ''
        assert r['subbands_without_solutions'] == list(CFG.instrument.ALL_SUBBANDS)
        u = t.unit('hour')
        assert u['status'] == 'done' and u['meta']['n_measurements'] == 0 and u['meta']['status'] == r['status'], u['meta']
        assert all(t.unit(b)['status'] == 'no-input' for b in CFG.instrument.ALL_SUBBANDS)
        assert 'no peel solutions saved for 55MHz' in t.text, t.text
    with Tree() as t:
        t.write('50MHz', b'not an npz')
        assert t.go() == 2, t.text
        r = t.rec()
        assert r['status'] == 'refused' and '50MHz' in r['reason'] and t.unit('hour')['status'] == 'refused', r['reason']


def test_excluded_hours_are_measured_and_marked():
    def fitted(t):
        with open(glob.glob(os.path.join(t.hour, 'diffscale_*.json'))[0]) as f:
            return [s['band'] for s in json.load(f)['subbands']]
    with Tree(FEW) as t:
        t.exclude('55MHz')                                # one subband: its band-hour leaves both products, and the hour Full
        assert t.go() == 0, t.text
        r = t.rec()
        x = r['diffractive_scale']['exclusion']
        assert r['n_measurements'] == 3 and x['hour_excluded_full'] is True and x['excluded_subbands'] == ['55MHz'], x
        assert fitted(t) == ['50MHz', '64MHz'] == sorted(r['diffractive_scale']['input_sha256']), fitted(t)
        assert r['diffractive_scale']['subbands_excluded'] == ['55MHz'], r['diffractive_scale']['subbands_excluded']
        html = _mail(t.out, _chain())
        assert 'Left out of the fits, as excluded by data_decisions.csv: 55MHz.' in html, html
        assert 'excluded by data_decisions.csv</b>: measured, not ranked' in html and 'fit the hour again' not in html, html
        b = r['beam_response']
        assert b['band_hours_used'] == 2 and b['band_hours_excluded'] == 1 and not b['refused'], b
        # the exclusion lifted: the hour's products are made again, the reductions are not
        t.exclude()
        assert t.go() == 0 and t.read == [], t.text
        r = t.rec()
        assert r['diffractive_scale']['exclusion']['hour_excluded_full'] is False and not r['diffractive_scale']['reused']
        assert fitted(t) == FEW and r['diffractive_scale']['subbands_excluded'] == [], fitted(t)
        assert len(r['beam_response']['products']) == 3 and r['beam_response']['band_hours_used'] == 3
        # every measured subband excluded: neither product is made, which is no failure
        t.exclude(*FEW)
        assert t.go() == 0 and t.read == [], t.text
        for tool in ('diffractive_scale', 'beam_response'):
            b = t.rec()[tool]
            assert b['not_made'].startswith('every measured subband') and not b['products'] and not b['refused'], b
        assert not glob.glob(os.path.join(t.hour, 'antresp*')) and not glob.glob(os.path.join(t.hour, 'diffscale*'))
        assert len(t.superseded()) >= 8 and t.rec()['n_measurements'] == 3, t.superseded()
        html = _mail(t.out, _chain())
        assert 'No fit: every measured subband of the hour is excluded by data_decisions.csv.' in html, html
        assert '<table' not in html and 'failed' not in html, html


# =================================================================================================================================
def _key(argv):
    import argparse
    from exopipe.phase3.steps import peelqa as mod
    sp = argparse.ArgumentParser()
    mod.add_arguments(sp)
    cli._common(sp, mod)
    return cli._perhour_key('peelqa', sp, sp.parse_args(argv))


@contextlib.contextmanager
def _without_key():
    """The allowance table without the step's key."""
    was = CFG.paths.PRODUCTION_WRITES_ALLOWED
    CFG.paths.PRODUCTION_WRITES_ALLOWED = {k: v for k, v in was.items() if k != 'peelqa:epoch'}
    try:
        yield
    finally:
        CFG.paths.PRODUCTION_WRITES_ALLOWED = was


def test_the_place_in_the_chain_and_the_key():
    fin = [s[0] for s in runner.chain_finally('epoch')]
    assert fin == ['peelqa', 'notify'], fin                                         # before the email, which stays last
    assert not any('peelqa' in s for s in runner.chain_steps('epoch'))
    assert not any('peelqa' in n for n, _k, _t in cli.epoch_steps_not_allowed(ITEM))    # it never holds the email
    assert _key(['--epochs', ITEM]) == _key(['--epochs', ITEM, '--resume', '--out', '/x']) == 'peelqa:epoch'
    for more in (['--fresh'], ['--parity'], ['--injected']):
        assert _key(['--epochs', ITEM] + more) is None, more
    # the key opens the step's own root and nothing beside it; a command of another form carries no key and stays refused
    root = '/lustre/gh/main/phase3/peel_qa'
    assert CFG.paths.PEEL_QA_ROOT == root and CFG.paths.PRODUCTION_WRITES_ALLOWED['peelqa:epoch'] == (root,)
    assert cli._guard_out(root, 'peelqa:epoch', step) is None and cli._guard_out(f'{root}/{LST}/{DATE}', 'peelqa:epoch', step) is None
    for out, key in ((root, None), (os.path.dirname(root), 'peelqa:epoch'), (root + '_2', 'peelqa:epoch')):
        assert 'is under the production root' in (cli._guard_out(out, key, step) or ''), (out, key)
    # without the key the production root is closed: refused, nothing written
    text = io.StringIO()
    me = ['peelqa', '--epochs', ITEM, '--cores', 'none']
    with Tree() as t, _without_key(), contextlib.redirect_stdout(text), contextlib.redirect_stderr(text):
        assert cli.main(me) == 2 and cli.main(me + ['--fresh']) == 2
        # the chain's own form never re-points a path, a scratch run of another form does
        other = Tree(FEW[:1])
        assert cli.main(me + ['--out', t.out, '--set', f'peelqa.SOLUTIONS_ROOT={other.p1}']) == 2
        assert not os.path.exists(t.hour)
        CFG.peelqa.SOLUTIONS_ROOT = t.p1
        assert cli.main(me + ['--fresh', '--out', t.out, '--set', f'peelqa.SOLUTIONS_ROOT={other.p1}']) == 0
    assert text.getvalue().count('peelqa:epoch') >= 1 and t.rec()['n_measurements'] == 1, text.getvalue()
    # a dry run names the file of each subband and writes nothing
    with Tree(FEW[:1]) as t:
        assert t.go('--dry-run') == 0 and f'measure {t.path("50MHz")}' in t.text and not os.path.exists(t.hour), t.text


def test_the_root_the_step_reads():
    old = CFG.peelqa.SOLUTIONS_ROOT
    try:
        CFG.peelqa.SOLUTIONS_ROOT = None
        assert stages.solutions_root(CFG) == CFG.paths.PHASE1_ROOT
        CFG.peelqa.SOLUTIONS_ROOT = '/x'
        assert stages.solutions_root(CFG) == '/x'
    finally:
        CFG.peelqa.SOLUTIONS_ROOT = old


# =================================================================================================================================
def _passes(cls, path, **ctx):
    return all(t['passed'] for t in validate.run(cls, path, **ctx))


def test_the_content_tests_refuse():
    t = full_hour()
    d = os.path.join(SCRATCH, 'content')
    shutil.copytree(t.hour, d)
    r = t.rec()
    bands = {e['subband']: e for e in r['band_hours']}
    red = {n: os.path.join(d, 'reduced', x['file']) for n, x in bands['55MHz']['reductions'].items()}
    ctx = dict(band='55MHz', date=DATE, lst=LST, input_sha256=bands['55MHz']['input']['sha256'])

    def rewrite(path, **change):
        with np.load(path) as z:
            a = {k: z[k] for k in z.files}
        a.update({k: f(a[k]) for k, f in change.items()})
        p = os.path.join(SCRATCH, 'changed_' + os.path.basename(path))
        with open(p, 'wb') as f:
            np.savez(f, **a)
        return p
    for tool, cls, key in (('diffractive_scale', 'peelqa_diffscale_reduced', 'phasor'),
                           ('beam_response', 'peelqa_antresp_reduced', 'response')):
        assert _passes(cls, red[tool], **ctx)
        for k, v in (('band', '50MHz'), ('date', '2024-12-23'), ('lst', '04h'), ('input_sha256', '0' * 64)):
            assert not _passes(cls, red[tool], **dict(ctx, **{k: v})), (cls, k)
        assert not _passes(cls, rewrite(red[tool], **{key: lambda x: np.full_like(x, np.nan)}), **ctx), cls
    # right files with changed values: they still look like values, and are not the file recorded
    for tool, cls, key, axis in (('diffractive_scale', 'peelqa_diffscale_reduced', 'phasor', 1),
                                 ('beam_response', 'peelqa_antresp_reduced', 'response', 1)):
        have = dict(ctx, sha256=bands['55MHz']['reductions'][tool]['sha256'])
        assert _passes(cls, red[tool], **have), cls
        for change in (lambda x: x * x.dtype.type(10), lambda x: np.flip(x, axis)):
            p = rewrite(red[tool], **{key: change})
            assert _passes(cls, p, **ctx) and not _passes(cls, p, **have), cls
    p = rewrite(red['diffractive_scale'], n_valid=lambda x: x * np.array([1, 0])[:, None, None].astype(x.dtype))
    assert not _passes('peelqa_diffscale_reduced', p, **ctx)                        # one source solved, without one phasor
    p = rewrite(red['beam_response'], response=lambda x: np.where(np.arange(2)[:, None, None, None, None] == 0, x, np.nan))
    assert not _passes('peelqa_antresp_reduced', p, **ctx)                          # one source without values or a reason

    prods = {p['class']: p for k in ('diffractive_scale', 'beam_response') for p in r[k]['products']}
    rec = os.path.join(d, prods['peelqa_diffscale_record']['file'])
    with open(rec) as f:
        good = json.load(f)

    def record_with(change, **c):
        bad = copy.deepcopy(good)
        change(bad)
        p = os.path.join(SCRATCH, 'rec.json')
        with open(p, 'w') as f:
            json.dump(bad, f)
        return _passes('peelqa_diffscale_record', p, **dict(dict(lst=LST, date=DATE), **c))
    assert record_with(lambda b: None)
    h = good['headline']
    for change in (lambda b: b.update(schema=1), lambda b: b.update(status='fine'), lambda b: b['headline'].update(sources=[]),
                   lambda b: b['headline'].update(r_diff_60MHz_m=None), lambda b: b['headline'].update(r_diff_60MHz_m=-1.0),
                   # r_diff(23 MHz) < r_diff(46 MHz) < r_diff(60 MHz) < r_diff(73 MHz), and each of them there
                   *[lambda b, x=x, y=y: b['headline'].update({f'r_diff_{x}MHz_m': h[f'r_diff_{y}MHz_m'], f'r_diff_{y}MHz_m': h[f'r_diff_{x}MHz_m']})
                     for x, y in ((23, 46), (46, 60), (60, 73))],
                   lambda b: b['headline'].update(r_diff_46MHz_m=h['r_diff_23MHz_m']),
                   *[lambda b, x=x: b['headline'].update({f'r_diff_{x}MHz_m': None}) for x in (23, 46, 73)],
                   *[lambda b, x=x: b['headline'].pop(f'r_diff_{x}MHz_m') for x in (23, 46, 73)],
                   *[lambda b, x=x: b['headline'].update({f'r_diff_{x}MHz_err_widened_jackknife_m': -1.0}) for x in (23, 46, 60, 73)],
                   lambda b: b.update(status=ds.NO_MEASUREMENT), lambda b: b.update(lst='04h'),
                   lambda b: b['headline'].update(lower_limit=LIMIT),               # a measured hour has no limit
                   # this hour's status names a refit without the highest subbands, 78 and 82 MHz
                   lambda b: b.update(status=ds.MEASURED), lambda b: b['headline'].update(subbands_left_out={'Cas A': []}, left_out_reasons={'Cas A': {}}),
                   lambda b: b['headline'].update(subbands={'Cas A': BANDS[:ds.REFIT_MIN_SUBBANDS - 1]}),
                   lambda b: b['headline'].update(left_out_reasons={}), lambda b: b['headline']['left_out_reasons']['Cas A'].pop('82MHz')):
        assert not record_with(change)

    floor, outer = ds.BELOW_FLOOR, ds.OUTER_MISSING + ': no baselines of 1 km, the longest are 852 m'

    def bad_ones(b, n=ds.REFIT_MIN_SUBBANDS, **why):                                # and one without its bad subbands
        why = why or {'59MHz': floor, '82MHz': floor}
        b.update(status=ds.MEASURED_GOOD)
        b['headline'].update(subbands={'Cas A': BANDS[:n]}, subbands_left_out={'Cas A': list(why)}, left_out_reasons={'Cas A': why})
    off = {'73MHz': outer, '78MHz': outer, '82MHz': outer}
    for n, why, ok in ((7, {}, True), (6, {}, False), (7, dict.fromkeys(('55MHz', '59MHz', '82MHz'), floor), False), (5, off, True), (4, off, False),
                       (5, dict(off, **{'55MHz': floor, '59MHz': floor}), True), (5, dict(off, **dict.fromkeys(('50MHz', '55MHz', '59MHz'), floor)), False)):
        assert record_with(lambda b: bad_ones(b, n, **why)) is ok, (n, why)

    def uncertain(b, share=0.51, limit=LIMIT, why=None):                            # a value with a large error has the limit beside it
        b['headline'].update(r_diff_60MHz_err_widened_jackknife_m=share * h['r_diff_60MHz_m'], limit_beside_value=limit, no_limit_reason=why)
    assert h['limit_beside_value'] is None and record_with(uncertain) and record_with(lambda b: uncertain(b, 0.49, None))
    assert record_with(lambda b: uncertain(b, limit=None, why='no source is high enough'))
    for x in (dict(share=0.49), dict(limit=None), dict(limit=dict(LIMIT, r_diff_60MHz_lower_m=None)), dict(limit=dict(LIMIT, minutes_used=5.0))):
        assert not record_with(lambda b: uncertain(b, **x)), x

    def limited(b, **x):
        b.update(status=ds.LOWER_LIMIT)
        b['headline'].update({k: None for k in ds.HEADLINE_VALUES}, lower_limit=dict(LIMIT, **x))
    assert record_with(limited)
    # a limit is empty at the frequencies at which its bound on D(1 km) exceeds 1 rad^2, and at no other: 23 MHz from 0.147, 46 MHz from 0.588
    for bound, there, ok in ((0.14, (23, 46, 60, 73), True), (0.15, (46, 60, 73), True), (0.6, (60, 73), True), (0.15, (23, 46, 60, 73), False),
                             (0.14, (46, 60, 73), False), (0.6, (46, 60, 73), False), (0.58, (60, 73), False), (0.6, (60,), False)):
        scales = {f'r_diff_{f}MHz_lower_m': (f / 60 * 1000 * bound ** -0.5 if f in there else None) for f in (23, 46, 60, 73)}
        assert record_with(lambda b: limited(b, D1km_60MHz_vertical_upper_rad2=bound, **scales)) is ok, (bound, there)
    for change in (lambda b: limited(b, r_diff_60MHz_lower_m=None), lambda b: limited(b, r_diff_73MHz_lower_m=9e3),
                   lambda b: limited(b, r_diff_23MHz_lower_m=9e3), lambda b: (limited(b), b['headline']['lower_limit'].pop('r_diff_46MHz_lower_m')),
                   lambda b: limited(b, D1km_60MHz_vertical_upper_rad2=float('nan')), lambda b: limited(b, source=''),
                   lambda b: limited(b, D1km_60MHz_vertical_upper_rad2=ds.LIMIT_MAX_BOUND_RAD2 * 1.01),
                   lambda b: limited(b, minutes_used=ds.LIMIT_MIN_MINUTES - 0.1), lambda b: limited(b, minutes_used=None),
                   lambda b: (limited(b), b['headline'].update(lower_limit=None)), lambda b: (limited(b), b['headline'].update(h))):
        assert not record_with(change)
    assert not record_with(lambda b: None, date='2024-12-23')

    npz = os.path.join(d, prods['peelqa_antresp_combined']['file'])
    made = [e['reductions']['beam_response']['sha256'] for e in r['band_hours'] if e['reductions']]
    assert _passes('peelqa_antresp_combined', npz, inputs_sha256=made)
    assert not _passes('peelqa_antresp_combined', npz, inputs_sha256=made[1:])
    with np.load(npz) as z:
        value = next(k for k in z.files if k.endswith('__value'))
    p, have = rewrite(npz, **{value: lambda x: x * 10}), dict(inputs_sha256=made, sha256=prods['peelqa_antresp_combined']['sha256'])
    assert _passes('peelqa_antresp_combined', npz, **have) and not _passes('peelqa_antresp_combined', p, **have)
    for part in ('headline', 'fixed'):                                              # a fit record with another scale
        def larger(b, part=part):
            d = b['headline'] if part == 'headline' else b['combined']
            d.update({k: d[k] * 10 for k in d if k.startswith('r_diff_') and d[k]})
        assert record_with(larger) and not record_with(larger, sha256=prods['peelqa_diffscale_record']['sha256']), part

    table = os.path.join(d, next(p['file'] for p in r['diffractive_scale']['products'] if 'Sources' in p['file']))
    with open(table) as f:
        text = f.read()
    assert _passes('peelqa_table', table, columns=ds.SOURCE_COLUMNS) and not _passes('peelqa_table', table, columns=ds.DR_COLUMNS)
    lines = text.splitlines(True)
    for bad in (lines[1:], lines[:2], lines + ['1,2\n']):
        with open(os.path.join(SCRATCH, 't.csv'), 'w') as f:
            f.write(''.join(bad))
        assert not _passes('peelqa_table', os.path.join(SCRATCH, 't.csv')), bad[-1][:50]

    from matplotlib import image
    image.imsave(os.path.join(SCRATCH, 'flat.png'), np.ones((8, 8, 3)))
    assert _passes('peelqa_plot', os.path.join(d, prods['peelqa_plot']['file'])) and not _passes('peelqa_plot',
                                                                                             os.path.join(SCRATCH, 'flat.png'))
    # the hour record against the files it lists
    own = os.path.join(d, f'peelqa_{ITEM}.json')
    want = dict(subbands=list(CFG.instrument.ALL_SUBBANDS))
    assert _passes('peelqa_hour_record', own, **want) and not _passes('peelqa_hour_record', own, subbands=BANDS)

    def hour_with(change):
        bad = copy.deepcopy(r)
        change(bad)
        with open(own, 'w') as f:
            json.dump(bad, f)
        return _passes('peelqa_hour_record', own, **want)
    i = [e['subband'] for e in r['band_hours']].index('55MHz')
    assert hour_with(lambda b: None)
    d_, a_ = 'diffractive_scale', 'beam_response'

    def times_ten(b, part='headline', key='r_diff_60MHz_m'):
        b[d_][part][key] = 10 * (b[d_][part][key] or 1.0)
    for change in (lambda b: b.update(n_measurements=12), lambda b: b['band_hours'][i].update(both_passed=False),
                   lambda b: b['band_hours'][i]['reductions'][d_].update(input=None), lambda b: b['band_hours'][0].update(reason=''),
                   times_ten, lambda b: times_ten(b, 'headline', 'r_diff_60MHz_err_widened_jackknife_m'),
                   lambda b: times_ten(b, 'fixed_slope'), lambda b: times_ten(b, 'low_band_excess', 'ratio'),
                   lambda b: b[d_].update(refit=False), lambda b: b[d_].update(status_text='measured'),
                   lambda b: b[d_].update(subbands_excluded=['55MHz']), lambda b: b[a_].update(band_hours_used=12),
                   lambda b: b[d_]['input_sha256'].update({'55MHz': b[d_]['input_sha256']['50MHz']}),
                   lambda b: b[d_]['products'][0].update(sha256='0' * 64), lambda b: b[a_].update(products=[]),
                   lambda b: b['band_hours'][i]['reductions'][a_].update(size_bytes=1),
                   lambda b: b['band_hours'][i]['reductions']['beam_response'].update(sha256='0' * 64),
                   lambda b: b.update(date='2024-12-23'), lambda b: b.update(schema=99),
                   lambda b: b.update(files=b['files'][1:]), lambda b: b['files'].append('x.png')):
        assert not hour_with(change)

    def without_products(b, **said):                                                # a tool without products says why
        gone = {p['file'] for p in b[a_]['products']}
        b[a_].update(said, products=[])
        b.update(files=[f for f in b['files'] if f not in gone])
    assert not hour_with(without_products) and hour_with(lambda b: without_products(b, refused='a reason'))
    for f in (r['files'][0], prods['peelqa_plot']['file']):                         # a reduction, and a product of the hour
        os.rename(os.path.join(d, f), os.path.join(SCRATCH, 'away'))
        assert not hour_with(lambda b: None), f
        os.rename(os.path.join(SCRATCH, 'away'), os.path.join(d, f))
    assert hour_with(lambda b: None)
    # the record as it was, beside a fit record, a reduction and a combined product with other values under their names
    bad = copy.deepcopy(good)
    bad['headline']['r_diff_60MHz_m'] /= 10
    with open(rec, 'w') as f:
        json.dump(bad, f)
    assert not hour_with(lambda b: None)
    with open(rec, 'w') as f:
        json.dump(good, f, indent=1)                                                # the same values, not the same file
    assert not hour_with(lambda b: None)
    shutil.copy(os.path.join(t.hour, os.path.basename(rec)), rec)
    for path, change in ((red['beam_response'], dict(response=lambda x: np.flip(x, 1))), (npz, {value: lambda x: x * 10})):
        os.replace(rewrite(path, **change), path)
        assert not hour_with(lambda b: None), path
        shutil.copy(os.path.join(t.hour, os.path.relpath(path, d)), path)
    # reductions made again and listed as they are now: a fit and a combination of the earlier ones must say that they were kept
    for tool in (d_, a_):
        os.replace(rewrite(red[tool]), red[tool])

        def other_reduction(b, **said):
            b['band_hours'][i]['reductions'][tool].update(stages._file(red[tool]))
            b[tool].update(said)
        assert not hour_with(other_reduction) and hour_with(lambda b: other_reduction(b, kept='a reason')), tool
        shutil.copy(os.path.join(t.hour, os.path.relpath(red[tool], d)), red[tool])
    assert hour_with(lambda b: None)
    shutil.copy(red['beam_response'], os.path.join(d, 'reduced', 'antresp_other.npz'))   # one that the record does not list
    assert not hour_with(lambda b: None)


def test_a_retry_does_not_reuse_wrong_values():
    """An hour record, a fit record or a reduction whose values were changed: the retry makes them again, from the solution file
    only what a reduction needs."""
    with Tree(FEW) as t:
        assert t.go() == 0, t.text
        true, path = t.rec()['diffractive_scale'], stages.hour_record_path(t.out, ITEM)

        def damage(change, p=path):
            with open(p) as f:
                b = json.load(f)
            change(b)
            with open(p, 'w') as f:
                json.dump(b, f)
        fit = os.path.join(t.hour, next(p['file'] for p in true['products'] if p['class'] == 'peelqa_diffscale_record'))
        wrong = 10 * true['headline']['r_diff_60MHz_m']
        for change, p, other in ((lambda b: b['diffractive_scale']['headline'].update(r_diff_60MHz_m=wrong), path, True),
                                 (lambda b: b['headline'].update(r_diff_60MHz_m=wrong), fit, True),
                                 (lambda b: b['diffractive_scale']['products'].pop(), path, False)):       # a product lost from it
            damage(change, p)
            assert t.go() == 0 and t.read == [], t.text
            d = t.rec()['diffractive_scale']
            assert d['headline'] == true['headline'] and not d['reused'] and t.rec()['beam_response']['reused'] is other, d['reused']
            assert _passes('peelqa_hour_record', path) and len(d['products']) == len(true['products'])
        # a reduction with its antennas swapped is a reduction by its form, and not the one that was accepted
        p = os.path.join(t.hour, 'reduced', t.bands()['55MHz']['reductions']['beam_response']['file'])
        with np.load(p) as z:
            a = {k: z[k] for k in z.files}
        a['response'] = np.flip(a['response'], 1)
        with open(p, 'wb') as f:
            np.savez(f, **a)
        assert t.go() == 0 and names(t.read) == ['55MHz'], t.text
        assert t.rec()['diffractive_scale']['headline'] == true['headline'] and not t.rec()['beam_response']['reused']
        with np.load(p) as z:
            assert np.array_equal(z['response'], np.flip(a['response'], 1), equal_nan=True)


# =================================================================================================================================
def _chain(status='done', **entry):
    """A chain record whose closing steps hold one 'peelqa' entry (none with status None), as the driver writes it."""
    p = os.path.join(tempfile.mkdtemp(dir=SCRATCH), 'item.json')
    fin = [dict({'step': 0, 'name': 'peelqa', 'status': status, 'started': '2020-01-01T00:00:00Z', 'rc': 0}, **entry)] if status else []
    with open(p, 'w') as f:
        json.dump({'status': 'done', 'chain_status': 'done', 'steps': [], 'finally': fin + [{'step': 1, 'name': 'notify', 'status':
                                                                                          'running', 'started': 'x'}]}, f)
    return p


def _mail(root, chain, item=ITEM, out=None):
    old = CFG.paths.PEEL_QA_ROOT
    CFG.paths.PEEL_QA_ROOT = root
    try:
        return mail.report(item, CFG, chain, out or tempfile.mkdtemp(dir=SCRATCH))
    finally:
        CFG.paths.PEEL_QA_ROOT = old


# the lower limit of an hour's headline, as the tool writes it (ds._hour_limit)
LIMIT = {'source': 'Cas A', 'subband': '46MHz', 'elevation_mean_deg': 45.0, 'read_at_m': 1000.0, 'D1km_60MHz_vertical_with_noise_rad2': 0.005,
         'ln_err_widened_jackknife': 0.24, 'D1km_60MHz_vertical_upper_rad2': 0.00738, 'r_diff_60MHz_lower_m': 11640.0,
         'r_diff_23MHz_lower_m': 4462.0, 'r_diff_46MHz_lower_m': 8924.0, 'r_diff_73MHz_lower_m': 14162.0, 'minutes_used': 59.0, 'noise_60MHz_vertical_rad2': 0.001, 'r_diff_of_the_hour_confidence': 0.95,
         'sources_without_noise_value': []}


def _row(html, title):
    """The cells of the table row whose first cell starts with ``title``."""
    import re
    for row in re.findall(r'<tr[^>]*>(.*?)</tr>', html, re.S):
        c = [re.sub(r'<[^>]*>', '', x).strip() for x in re.findall(r'<td[^>]*>(.*?)</td>', row, re.S)]
        if c and c[0].startswith(title):
            return c
    raise AssertionError(f'no row {title!r} in {html}')


def test_the_email_of_a_measured_hour():
    t = full_hour()
    html = _mail(t.out, _chain())
    d = t.rec()['diffractive_scale']
    h = d['headline']
    assert '11 of 15 subbands measured' in html and 'No peel solutions saved for 18MHz, 27MHz, 32MHz, 46MHz.' in html, html
    assert '<b>This is a refit</b>' in html and 'The fit leaves out 78MHz, 82MHz for Cas A.' in html, html
    assert 'failed' not in html and 'could not be built' not in html and 'beam' not in html.lower() and 'antenna response' not in html
    assert f'Searched: <code>{t.p1}/{LST}/{DATE}</code> (Phase 1 run {RUN}).' in html, html
    c = _row(html, 'subbands above 40 MHz (refit without the highest)')
    assert c[1] == 'Cas A' and c[-1] == 'not ranked: a refit', c
    far = lambda r: ' (extrapolated)' if r > 2400 else ''                     # longer than the array      # noqa: E731
    for i, f in ((2, 23), (3, 46), (4, 73)):
        r, e = h[f'r_diff_{f}MHz_m'], h[f'r_diff_{f}MHz_err_widened_jackknife_m']
        assert c[i] == f'{r:,.0f} &plusmn; {e:,.0f}{far(r)}', (f, c)
    assert far(h['r_diff_73MHz_m']) and 'longer than the longest baselines (2.4 km)' in html, html
    assert c[5] == f'{h["beta"]:.2f} &plusmn; {h["beta_err_widened_jackknife"]:.2f}', c
    assert c[6].startswith(f'{h["D1km_60MHz_vertical_rad2"]:.2g}'), c
    assert 'The fit over all subbands gives no measurement.' in html and _row(html, 'all subbands')[1:] == ['&ndash;'] * 7, html
    # the scale at three frequencies of the band (Gregg 2026-12-27), no longer at 60 and 150 MHz; D(1 km) stays at 60 MHz
    import re
    head = [re.sub(r'<[^>]*>', '', x) for x in re.findall(r'<th[^>]*>(.*?)</th>', html, re.S)]
    assert head[2:7] == [f'diffractive scale, {f} MHz (m)' for f in (23, 46, 73)] + ['slope', 'D(1 km, 60 MHz) (rad\u00b2)'], head
    assert '150 MHz' not in html and 'It is given at 23, 46 and 73 MHz by the one fitted power law. At a frequency outside the subbands used, the '\
        'value or limit is carried outside the band it was fitted in: always at 23 MHz for the fit above 40 MHz, and at 73 MHz where the '\
        'subbands used end below it. ' in html, html
    assert 'Percentile: by the scale at 60 MHz, among the processed hours' in html, html
    # the hour without the noisy subbands: no refit, every fit has its values
    t = clean_hour()
    html, d = _mail(t.out, _chain()), t.rec()['diffractive_scale']
    a, x = d['all_subbands'], d['fixed_slope']
    assert 'refit' not in _row(html, 'subbands above 40 MHz')[0] and 'This is a refit' not in html and '8 of 15' in html, html
    assert _row(html, 'subbands above 40 MHz')[-1] == '50 (among 1 hours)'
    c = _row(html, 'all subbands')
    assert c[2].startswith(f'{a["r_diff_23MHz_m"]:,.0f} ') and c[-1] == '50 (among 1 hours)', c
    c = _row(html, 'all subbands, slope held at 1.89')
    assert c[2:6] == [f'{x[k]:,.0f}{far(x[k])}' for k in ('r_diff_23MHz_m', 'r_diff_46MHz_m', 'r_diff_73MHz_m')] + ['&ndash;'], c


def _population(t, scales):
    """A copy of the hour record per entry of ``scales`` ({item: (scale of every fit at 60 MHz, by which the hours are ranked, m; changes
    of the record)}) in a new root."""
    root = tempfile.mkdtemp(dir=SCRATCH)
    for item, (r60, change) in scales.items():
        r = copy.deepcopy(t.rec())
        lst, date = item.split('_')
        r.update(item=item, lst=lst, date=date)
        d = r['diffractive_scale']
        d.update(refit=False, status='measured', status_text='measured')
        for part in ('headline', 'all_subbands', 'fixed_slope'):
            d[part]['r_diff_60MHz_m'] = r60
        change(r)
        os.makedirs(os.path.join(root, lst, date))
        with open(stages.hour_record_path(root, item), 'w') as f:
            json.dump(r, f)
    return root


def test_the_low_band_excess_is_named_for_what_it_is():
    """Which subbands over which, and at which baselines (diffractive_scale.LOW_BAND_EXCESS_*)."""
    t = clean_hour()
    ratio = t.rec()['diffractive_scale']['low_band_excess']['ratio']
    html = _mail(t.out, _chain())
    assert (f'Low-band excess: {ratio:.1f}, the phase structure of Cas A at 18-32 MHz divided by that at 36-50 MHz, at baselines near '
            '100 m, each scaled to 60 MHz') in html, html
    assert (ds.LOW_BAND_EXCESS_LOW, ds.LOW_BAND_EXCESS_REFERENCE, ds.LOW_BAND_EXCESS_AT_M) == (
        ('18MHz', '23MHz', '27MHz', '32MHz'), ('36MHz', '41MHz', '46MHz', '50MHz'), 100.0)


def test_an_hour_excluded_after_it_was_measured():
    """data_decisions.csv is read when the email is made: an hour excluded since, as a whole or by a subband its fit holds, is
    neither ranked nor counted, and one readmitted is again. A fit that holds an excluded subband shows none of its values."""
    t = clean_hour()
    day = '2024-12-01'

    def with_18(r):
        r['diffractive_scale'].setdefault('input_sha256', {})['18MHz'] = '0' * 64
    hours = {f'{h:02d}h_{day}': (1000.0 * (h + 1), lambda r: None) for h in range(8)}
    root, out = _population(t, dict(hours, **{f'08h_{day}': (9000.0, with_18)})), tempfile.mkdtemp(dir=SCRATCH)
    was = CFG.paths.DATA_DECISIONS

    def html(lst, *rows):
        CFG.paths.DATA_DECISIONS = decisions_file(rows)
        try:
            return _mail(root, _chain(), f'{lst}_{day}', out)
        finally:
            CFG.paths.DATA_DECISIONS = was

    def cell(*a):
        return _row(html(*a), 'all subbands')[-1]
    assert cell('00h') == '94 (among 9 hours)' and cell('08h') == '6 (among 9 hours)', cell('00h')
    # as a whole; one subband (which excludes Full); one subband whose row leaves Full alone, as 18 MHz always does
    perband = f'{CFG.exclusions.PERBAND_TAG} test'
    for row in (('07h', 'Full', day), ('07h', '55MHz', day), ('07h', '55MHz', day, perband), ('08h', '18MHz', day)):
        assert cell('00h', row) == '94 (among 8 hours)', (row, cell('00h', row))
        text = html(row[0], row)
        assert '<b>This hour is excluded by data_decisions.csv</b>: measured, not ranked.' in text, text
        again = f'fit the hour again: <code>exopipe3 peelqa --epochs {row[0]}_{day}</code>'
        late = f'Excluded after the fit was made: {row[1]}. The fit still holds this data, so its values are not shown.'
        assert (late in text) == (again in text) == (row[1] != 'Full'), text
        if row[1] == 'Full':                        # no subband of the fit is excluded itself: the values, not ranked
            assert _row(text, 'all subbands')[-1] == 'not ranked: the hour is excluded', text
        else:                                       # the fit holds excluded data: no value, percentile, status or excess of it
            assert not any(x in text for x in ('<table', '&plusmn;', 'Status: ', 'Low-band excess', ' m)')), text
    # a row for a subband that the fit does not hold, and that leaves Full alone
    assert cell('07h', ('07h', '18MHz', day)) == cell('07h') == '17 (among 9 hours)', cell('07h')
    # readmitted after the fit had left it out: the hour is ranked, and what its fit lacks is said
    root = _population(t, {f'00h_{day}': (1000.0, lambda r: r['diffractive_scale'].update(subbands_excluded=['59MHz']))})
    text = html('00h')
    assert _row(text, 'all subbands')[-1] == '50 (among 1 hours)' and 'No longer excluded, and not in the fit: 59MHz.' in text, text
    # a list that cannot be read: the hour's values, no ranking, no guess
    CFG.paths.DATA_DECISIONS = os.path.join(SCRATCH, 'no_such_list.csv')
    try:
        text = _mail(root, _chain(), f'00h_{day}', out)
    finally:
        CFG.paths.DATA_DECISIONS = was
    c, shown = _row(text, 'all subbands'), t.rec()['diffractive_scale']['all_subbands']['r_diff_23MHz_m']
    assert c[2].startswith(f'{shown:,.0f} ') and c[-1] == 'not ranked: data_decisions.csv cannot be read', c
    assert '<b>data_decisions.csv cannot be read</b> (' in text and 'never proceed with an empty exclusion set' in text, text


def test_the_percentiles():
    t = clean_hour()

    def same(r):
        pass

    def refit(r):
        r['diffractive_scale'].update(refit=True)

    def injected(r):
        r['injected'] = {'any': 'thing'}

    def none(r):
        r['diffractive_scale'] = None
    hours = {f'{h:02d}h_2024-12-01': (1000.0 * (h + 1), same) for h in range(9)}     # 1 km (disturbed) to 9 km (calm)
    more = {'10h_2024-12-01': (50.0, refit), '11h_2024-12-01': (50.0, same), '12h_2024-12-01': (50.0, injected),
            '13h_2024-12-01': (50.0, none)}
    root, chain = _population(t, dict(hours, **more)), _chain()
    out = tempfile.mkdtemp(dir=SCRATCH)
    was, CFG.paths.DATA_DECISIONS = CFG.paths.DATA_DECISIONS, decisions_file([('11h', 'Full', '2024-12-01')])
    try:
        _percentiles(t, root, chain, out, hours, more)
    finally:
        CFG.paths.DATA_DECISIONS = was


def _percentiles(t, root, chain, out, hours, more):
    def cell(item, row='subbands above 40 MHz'):
        return _row(_mail(root, chain, item, out), row)[-1]
    # the smallest scale is the most disturbed hour: the highest percentile; the hour itself counts (midrank)
    assert cell('00h_2024-12-01') == '94 (among 9 hours)' and cell('08h_2024-12-01') == '6 (among 9 hours)', cell('00h_2024-12-01')
    assert cell('04h_2024-12-01') == '50 (among 9 hours)'
    # a refit has its own all-subband fit: that one is ranked and counts; excluded and injected hours never do
    assert cell('00h_2024-12-01', 'all subbands') == '85 (among 10 hours)', cell('00h_2024-12-01', 'all subbands')
    assert cell('10h_2024-12-01') == 'not ranked: a refit' and cell('10h_2024-12-01', 'all subbands') == '95 (among 10 hours)'
    assert cell('11h_2024-12-01') == cell('11h_2024-12-01', 'all subbands') == 'not ranked: the hour is excluded'
    assert cell('12h_2024-12-01') == 'not ranked: injected data'
    assert 'a refit is not ranked and not counted' in _mail(root, chain, '00h_2024-12-01', out)
    CFG.peelqa.REFITS_IN_AVERAGES_AND_PERCENTILES = True
    try:
        assert cell('00h_2024-12-01') == '85 (among 10 hours)' and cell('10h_2024-12-01') == '95 (among 10 hours)'
        assert 'not counted' not in _mail(root, chain, '00h_2024-12-01', out)
    finally:
        CFG.peelqa.REFITS_IN_AVERAGES_AND_PERCENTILES = False
    # the population file: an unchanged record is not read again, a changed one is, a removed one leaves
    path = os.path.join(out, 'notify', CFG.peelqa.POPULATION)
    with open(path) as f:
        assert set(json.load(f)) == set(hours) | set(more)
    read, reader = [], stages.read_hour_record
    stages.read_hour_record = lambda p: read.append(p) or reader(p)
    try:
        assert set(mail.population(root, path)) == set(hours) | set(more) and read == []
        p = stages.hour_record_path(root, '03h_2024-12-01')
        r = reader(p)
        r['diffractive_scale']['headline']['r_diff_60MHz_m'] = 123.0
        with open(p, 'w') as f:
            json.dump(r, f)
        os.remove(stages.hour_record_path(root, '05h_2024-12-01'))
        pop = mail.population(root, path)
        assert read == [p] and pop['03h_2024-12-01']['above_40MHz'] == 123.0 and '05h_2024-12-01' not in pop, read
        # a line of another format (without the subbands of the fit, for one) is made again, not read as it is
        del pop['03h_2024-12-01']['subbands']
        pop['03h_2024-12-01']['stamp'] = [os.stat(p).st_size, os.stat(p).st_mtime_ns]
        with open(path, 'w') as f:
            json.dump(pop, f)
        read.clear()
        assert mail.population(root, path)['03h_2024-12-01']['subbands'] == sorted(r['diffractive_scale']['input_sha256'])
        assert read == [p], read
    finally:
        stages.read_hour_record = reader


def test_the_email_never_says_beam():
    """The second measurement's failures reach the email, and the word beam does not: whatever refuses, and wherever."""
    def said(root, why, chain):
        html = _mail(root, chain)
        assert why in html and 'beam' not in html.lower(), html
    with Tree(FEW[:2]) as t:
        reduce, combine = br.reduce_opened, br.combine

        def refuse(pf, *a, **k):
            if pf['band'] == '55MHz':
                raise ds.DiffScaleRefusal('no core antenna solved')
            return reduce(pf, *a, **k)

        def disagree(*a, **k):
            raise ds.DiffScaleRefusal('the beam response of two nights, of beam_response 1.0, Beam')

        def fault(*a, **k):
            raise RuntimeError('beam response of 50MHz')
        try:
            br.reduce_opened = refuse                                               # a reduction
            assert t.go() == 2, t.text
            said(t.out, 'Peel measurement of 55MHz failed: the per-antenna amplitudes: no core antenna solved.', _chain('refused', rc=2))
            br.reduce_opened, br.combine = reduce, disagree                         # the hour's combination
            assert t.go() == 2, t.text
            said(t.out, 'Peel measurement failed</b>: the hour summary of the per-antenna amplitudes: the per-antenna amplitudes of two '
                        'nights, of per-antenna amplitudes 1.0, antenna pattern.', _chain('refused', rc=2))
            br.combine, br.reduce_opened = combine, fault                           # an unforeseen error: the unit's record
            try:
                t.go('--fresh')
                raise AssertionError('an unforeseen error must end the process')
            except RuntimeError:
                pass
            said(t.out, 'per-antenna amplitudes of 50MHz', _chain('error', rc=1, started=t.unit('50MHz')['started']))
        finally:
            br.reduce_opened, br.combine = reduce, combine
        section, mail._section = mail._section, lambda *a: {}['beam_response']      # a fault of the section itself
        try:
            said(t.out, 'this section could not be built (KeyError: &#x27;per-antenna amplitudes&#x27;)', _chain())
        finally:
            mail._section = section


def test_the_email_says_where_the_solutions_were_looked_for():
    # no Phase 1 run of the hour; then one, without solutions; then a log that names it, with another run holding solutions
    with Tree() as t:
        assert t.go() == 0
        nothing = 'No peel solutions saved for this hour, in any subband: nothing was measured.'
        html = _mail(t.out, _chain())
        assert f'<p>{nothing} Searched: <code>{t.p1}/{LST}/{DATE}</code> (no Phase 1 run of this hour there).</p>' in html, html
        os.makedirs(os.path.join(t.p1, LST, DATE, RUN, '55MHz'))
        assert t.go() == 0
        html = _mail(t.out, _chain())
        assert f'<p>{nothing} Searched: <code>{t.p1}/{LST}/{DATE}</code> (Phase 1 run {RUN}).</p>' in html, html
        t.put(['55MHz'], RUN2)
        t.log({b: RUN for b in CFG.instrument.ALL_SUBBANDS})
        assert t.go() == 0 and t.read == [], t.text
        html = _mail(t.out, _chain())
        assert 'Nothing was measured.' in html and nothing not in html and f'Phase 1 runs {RUN}, {RUN2}' in html, html
        assert f'No peel solutions saved for 55MHz in {RUN}, the Phase 1 run the hour&#x27;s images are from ({RUN2} holds some).' in html
        assert html.count(f'in {RUN}, the Phase 1 run') == 2, html                  # the 14 others in one sentence
    # a tree that is not there says nothing about the hour: a failure, never 'none saved'
    with Tree(FEW[:1]) as t:
        CFG.peelqa.SOLUTIONS_ROOT = os.path.join(t.d, 'no_such_tree')
        assert t.go() == 2 and t.read == [], t.text
        html = _mail(t.out, _chain('refused', rc=2))
        assert (f'Peel measurement failed</b>: no subband could be measured: the tree of peel solutions {t.d}/no_such_tree does not '
                'exist.') in html, html
        assert 'No peel solutions saved' not in html and '0 of 15 subbands measured' in html and html.count('does not exist') == 1, html
    # gone after a measurement: the run fails, and what was measured before stands and is shown
    with Tree(FEW) as t:
        assert t.go() == 0, t.text
        shown, was, tree = _value(_mail(t.out, _chain())), t.bands(), f'{t.d}/no_such_tree'
        CFG.peelqa.SOLUTIONS_ROOT = tree
        assert t.go() == 2 and t.read == [] and t.rec()['n_measurements'] == 3, t.text
        for b, e in t.bands().items():
            assert e['status'] == ('already measured' if b in FEW else 'refused') and f'{tree} does not exist' in e['reason'], e
            assert e['reductions'] == was[b]['reductions'], e
        html = _mail(t.out, _chain('refused', rc=2))
        assert _value(html) == shown and '3 of 15 subbands measured' in html and f'{tree} does not exist' in html, html


def test_the_email_names_what_stopped_the_run():
    """The step refused before its first unit (too little free space for its products): the reason, not an exit code."""
    from exopipe.phase3.core import space
    require, why = space.Gate.require, 'R-SPACE: 3.1 TB free under the Lustre quota, floor 5.0 TB'

    def full(self, *a, **k):
        raise record.Refusal(why + ' (test)')
    with Tree(FEW[:1]) as t:
        began = record.utcnow()
        space.Gate.require = full
        try:
            assert t.go() == 2 and t.read == [], t.text
        finally:
            space.Gate.require = require
        html = _mail(t.out, _chain('refused', rc=2, started=began))
        assert f'Peel measurement failed</b>: refused: {why} (test).' in html and 'exit code' not in html, html
        # of this hour, and of a run since the closing step began
        assert why not in _mail(t.out, _chain('refused', rc=2, started='2099-01-01T00:00:00Z'))
        assert why not in _mail(t.out, _chain('refused', rc=2, started=began), '04h_2024-12-22')
        assert t.go() == 0 and why not in _mail(t.out, _chain()), t.text


def test_the_email_dates_an_earlier_runs_values():
    """The chain record holds no entry of the step (a job submitted before it was a closing step; an email sent by hand)."""
    t = clean_hour()
    r = t.rec()
    for chain in (_chain(None), None):
        html = _mail(t.out, chain)
        assert f'<p>Measured in an earlier run, at {r["written_utc"]}. 8 of 15 subbands measured.' in html, html
        assert _value(html) == f'{r["diffractive_scale"]["headline"]["r_diff_46MHz_m"]:,.0f}', html
    assert 'in an earlier run' not in _mail(t.out, _chain())
    with Tree() as t:
        assert t.go() == 0
        html = _mail(t.out, _chain(None))
        assert f'<p>Looked for in an earlier run, at {t.rec()["written_utc"]}. No peel solutions saved for this hour' in html, html


def test_the_email_when_there_is_no_measurement():
    t = full_hour()
    empty = tempfile.mkdtemp(dir=SCRATCH)
    # without the allowance key, whatever the closing step's entry says about the refusal
    for chain in (_chain(None), _chain('refused', rc=2), None, os.path.join(SCRATCH, 'no_such.json')):
        with _without_key():
            html = _mail('/lustre/gh/main/phase3/peel_qa', chain)
        assert 'not switched on yet' in html and 'peelqa:epoch' in html and 'failed' not in html, html
    # switched on, and no record
    assert 'No measurement of this hour is recorded' in _mail(empty, _chain(None))
    # killed or failed, with or without the reason of a unit, before any record was written
    want = {('error', -9): 'killed by signal 9 (a process that needs more memory', ('error', 137): 'killed by signal 9',
            ('error', -15): 'killed by signal 15', ('error', 1): 'exit code 1', ('running', None): 'it did not finish',
            ('interrupted', 143): 'time limit of its job, or cancelled', ('refused', 2): 'exit code 2', ('done', 0): 'exit code 0'}
    for (st, rc), text in want.items():
        html = _mail(empty, _chain(st, rc=rc))
        assert '<b>Peel measurement failed</b>: ' in html and text in html, (st, rc, html)
    html = _mail(empty, _chain('error', rc=None, reason='2 closing jobs of this hour ended without finishing (out of memory, or a node '
                                                        'failure), 1 of them in this step'))
    assert '<b>Peel measurement failed</b>: 2 closing jobs of this hour ended without finishing' in html, html
    assert (f'It is not repeated by itself. To measure the hour by hand: <code>exopipe3 peelqa --epochs {ITEM}</code>.') in html, html
    # killed after an earlier run measured the hour: a failure, that names the earlier measurement and shows none of its values
    html = _mail(t.out, _chain('error', rc=-9, started='2099-01-01T00:00:00Z'))
    assert 'Peel measurement failed</b>: killed by signal 9' in html and 'An earlier measurement of this hour, of 20' in html, html
    assert '<table' not in html
    html = _mail(t.out, _chain('error', rc=-9))                                     # killed after it had written the record
    assert 'Peel measurement failed</b>: killed by signal 9' in html and '<table' not in html, html
    assert 'The record it wrote before it ended, of 20' in html and 'earlier measurement' not in html, html
    html = _mail(t.out, _chain('done', started='2099-01-01T00:00:00Z'))              # a 'done' that did not write the record
    assert 'Peel measurement failed' in html and '<table' not in html, html
    # an error of the hour's fit: the reason is the unit's
    with Tree(FEW[:1]) as s:
        fit = ds.fit_hour
        ds.fit_hour = lambda *a, **k: 1 / 0
        try:
            s.go()
            raise AssertionError('an unforeseen error must end the process with its traceback (exit code 1)')
        except ZeroDivisionError:
            pass
        finally:
            ds.fit_hour = fit
        html = _mail(s.out, _chain('error', rc=1))
        assert 'Peel measurement failed</b>: hour: ' in html and 'division by zero' in html and 'exit code' not in html, html
        # the next run is killed before it writes anything: the reason is its own, not the one the run before left
        html = _mail(s.out, _chain('error', rc=-9, started='2099-01-01T00:00:00Z'))
        assert 'Peel measurement failed</b>: killed by signal 9' in html and 'division by zero' not in html, html
        # a fit the tool refuses: the record says so, the exit code is 2
        def refuse(*a, **k):
            raise ds.DiffScaleRefusal('no <two> subbands agree')
        ds.fit_hour = refuse
        try:
            assert s.go() == 2, s.text
        finally:
            ds.fit_hour = fit
        html = _mail(s.out, _chain('refused', rc=2))
        assert 'Peel measurement failed</b>: the fit of the diffractive scale: no &lt;two&gt; subbands agree' in html, html
        assert '1 of 15 subbands measured' in html and '<table' not in html and 'earlier fit' not in html, html
        # the same fit is tried again, not remembered as refused
        assert s.go() == 0 and s.read == [] and s.rec()['diffractive_scale']['refused'] is None, s.text
        assert 'Already measured' not in _mail(s.out, _chain())
        assert s.go() == 0
        assert 'Already measured on 20' in _mail(s.out, _chain())
    # an hour without solutions is no failure
    with Tree() as s:
        assert s.go() == 0
        html = _mail(s.out, _chain())
        assert 'No peel solutions saved for this hour, in any subband' in html and 'failed' not in html, html
    # one bad file of three: the failure and its reason beside the values of the others
    with Tree(FEW[:2]) as s:
        s.write('64MHz', b'cut')
        s.exclude('50MHz')
        assert s.go() == 2
        html = _mail(s.out, _chain('refused', rc=2))
        assert 'Peel measurement of 64MHz failed: the solution file is not usable' in html and '2 of 15 subbands' in html, html
        assert 'excluded by data_decisions.csv</b>: measured, not ranked' in html, html
        assert _row(html, 'all subbands')[-1] in ('not ranked: the hour is excluded', '&ndash;'), html
        # a fault of the section is said in it and never raised
        p = stages.hour_record_path(s.out, ITEM)
        r = s.rec()
        del r['diffractive_scale']['headline']['fit']                               # what the section reads of a fit
        with open(p, 'w') as f:
            json.dump(r, f)
        html = _mail(s.out, _chain())
        assert "this section could not be built (KeyError: &#x27;fit&#x27;)" in html and html.startswith(mail.TITLE), html


def test_the_email_of_an_hour_that_gives_no_measurement():
    """The tool's 'no measurement' (here: every source removed from the fit) is told with its status and where the reasons are."""
    t = full_hour()
    rec = copy.deepcopy(t.rec())
    d = rec['diffractive_scale']
    for part in ('headline', 'all_subbands'):
        d[part].update({k: None for k in ds.HEADLINE_VALUES}, sources=[], status=ds.NO_MEASUREMENT)
    d['headline'].update(fit=None, subbands={}, subbands_left_out={})
    d.update(status=ds.NO_MEASUREMENT, status_text='no measurement', refit=False, fixed_slope=dict(
        {f'{q}_m': None for q in ds.SCALES}, beta=1.89))
    d['low_band_excess'] = {'ratio': None, 'reason': 'no source below 40 MHz'}
    root = tempfile.mkdtemp(dir=SCRATCH)
    os.makedirs(os.path.join(root, LST, DATE))
    with open(stages.hour_record_path(root, ITEM), 'w') as f:
        json.dump(rec, f)
    html = _mail(root, _chain())
    assert 'Status: no measurement.' in html and 'The reasons for each source are in <code>diffscale_' in html, html
    assert 'The fit over all subbands gives no measurement.' in html and 'not measured (no source below 40 MHz)' in html, html
    assert _row(html, 'subbands above 40 MHz')[1:] == ['&ndash;'] * 7 and 'refit</b>' not in html, html


def test_the_email_of_an_hour_with_bad_subbands():
    """A value from the good subbands is told as a refit: the bad subbands are named, each with what is wrong with it, and so are the
    subbands without the outer antennas, in an hour with a value and in one without.  It is not ranked and not counted, as the other
    refits: tested on the record that the step writes of such an hour."""
    t = hour_with_bad_subbands()
    rec = copy.deepcopy(t.rec())
    d = rec['diffractive_scale']
    assert _BAD['rc'] == 0 and d['status'] == ds.MEASURED_GOOD and d['headline']['subbands_left_out'] == {'Tau A': D.SCATTERED}, t.text
    assert d['refit'] is True and d['outer_antennas_missing'] == {} and len(d['headline']['subbands']['Tau A']) == 7, d
    own, clean = (dict(mail._entry(x), excluded=False) for x in (t.rec(), clean_hour().rec()))
    assert own['refit'] is True and own['above_40MHz'] == d['headline']['r_diff_60MHz_m'] > 0 and clean['refit'] is False, own
    assert mail.percentile('above_40MHz', own, {'x': own, 'y': clean}, False) == 'not ranked: a refit'
    assert mail.percentile('above_40MHz', clean, {'x': own, 'y': clean}, False).endswith('(among 1 hours)')
    html = _mail(t.out, _chain())
    assert ('<b>This is a refit</b>: measured, bad subbands left out. The fit leaves out 59MHz, 82MHz (D(1 km) is not above the noise floor) for '
            'Tau A.') in html and 'outer antennas' not in html, html
    c = _row(html, 'subbands above 40 MHz (refit without the bad)')
    assert c[1] == 'Tau A' and c[2].startswith(f'{d["headline"]["r_diff_23MHz_m"]:,.0f} ') and c[-1] == 'not ranked: a refit', c
    # the same hour without the outer antennas at 78 and 82 MHz
    outer = 'outer antennas missing: no baselines of 1 km, the longest are 852 m'
    text = 'measured, bad subbands left out (subbands above 40 MHz: Tau A 6, left out 59MHz, 78MHz, 82MHz)'
    d['headline'].update(subbands_left_out={'Tau A': ['59MHz', '78MHz', '82MHz']},
                         left_out_reasons={'Tau A': {'59MHz': ds.BELOW_FLOOR, '78MHz': outer, '82MHz': outer}})
    d.update(status_text=text, outer_antennas_missing={'78MHz': 852.4, '82MHz': 851.0})
    root = tempfile.mkdtemp(dir=SCRATCH)
    os.makedirs(os.path.join(root, LST, DATE))

    def mailed():
        with open(stages.hour_record_path(root, ITEM), 'w') as f:
            json.dump(rec, f)
        return _mail(root, _chain())
    html = mailed()
    assert ('<b>This is a refit</b>: measured, bad subbands left out. The fit leaves out 59MHz (D(1 km) is not above the noise floor), '
            f'78MHz, 82MHz ({outer}) for Tau A.') in html, html
    where = 'The outer antennas are missing at 78MHz, 82MHz: the longest baselines there are 852 m.'
    assert where in html and 'beam' not in html.lower(), html
    c = _row(html, 'subbands above 40 MHz (refit without the bad)')
    assert c[1] == 'Tau A' and c[2].startswith(f'{d["headline"]["r_diff_23MHz_m"]:,.0f} ') and c[-1] == 'not ranked: a refit', c
    d.update(status=ds.NO_MEASUREMENT, status_text='no measurement', refit=False)
    d['headline'].update({k: None for k in ds.HEADLINE_VALUES}, sources=[], status=ds.NO_MEASUREMENT, fit=None, subbands={}, subbands_left_out={})
    assert where in mailed()
    d.pop('outer_antennas_missing')                                                 # a record of an earlier version
    assert 'outer antennas are missing' not in mailed()


def test_the_email_of_a_value_with_a_large_error():
    """Where the error of the scale exceeds half of it, the lower limit stands beside the value, in the text and in the table; it takes the
    place of nothing, and the row is ranked as without it."""
    t = clean_hour()
    rec = copy.deepcopy(t.rec())
    h = rec['diffractive_scale']['headline']
    root = tempfile.mkdtemp(dir=SCRATCH)
    os.makedirs(os.path.join(root, LST, DATE))

    def mailed():
        with open(stages.hour_record_path(root, ITEM), 'w') as f:
            json.dump(rec, f)
        return _mail(root, _chain())
    plain = _row(mailed(), 'subbands above 40 MHz')
    assert h['limit_beside_value'] is None and '&ge;' not in ''.join(plain) and 'stands beside it' not in mailed(), plain
    h['limit_beside_value'] = LIMIT
    html = mailed()
    assert ('The error of the diffractive scale at 60 MHz is more than 50% of its value, so the lower limit stands beside it: at 60 MHz at least 11,640 m '
            'toward Cas A (95% confidence).') in html and 'A lower limit, not a measurement' not in html, html
    assert 'lies below this limit' not in html, html                # (the value is 44,918 m)
    c = _row(html, 'subbands above 40 MHz')
    assert c[2:5] == [p + f'; &ge; {x} (extrapolated)' for p, x in zip(plain[2:5], ('4,462', '8,924', '14,162'))], c
    assert c[:2] + c[5:] == plain[:2] + plain[5:] and '&ge;' not in ''.join(_row(html, 'all subbands')), c


def test_the_email_of_a_value_below_its_lower_limit():
    """Review 2026-12-26: where the lower limit beside a value is above the value, the email says so, with the source and elevation of
    each and whether the error of the value covers the difference.  On the real record of LST 08h 2024-12-24, through the block that
    the hour record quotes from it."""
    with open(os.path.join(ROOT, 'tests', 'fixtures', 'diffractive_scale_record_limit_above_value.json')) as f:
        real = json.load(f)
    root = tempfile.mkdtemp(dir=SCRATCH)
    p = os.path.join(root, real['name'])
    with open(p, 'w') as f:
        json.dump(real['record'], f)
    rec = copy.deepcopy(clean_hour().rec())
    rec['diffractive_scale'].update(stages.product_values('diffractive_scale', p))
    os.makedirs(os.path.join(root, LST, DATE))
    h, x = rec['diffractive_scale']['headline'], rec['diffractive_scale']['low_band_excess']

    def mailed():
        with open(stages.hour_record_path(root, ITEM), 'w') as f:
            json.dump(rec, f)
        return _mail(root, _chain())
    said = ('at 60 MHz at least 12,119 m toward Vir A (95% confidence). <b>The value lies below this limit</b>: at 60 MHz the value, 8,717 m, is from Cas A '
            '(mean elevation 13 deg), the limit, 12,119 m, from Vir A (mean elevation 31 deg); the error of the value, 6,727 m, covers the '
            'difference of 3,402 m.')
    html = mailed()
    assert said in html and html.count('lies below this limit') == 1, html
    # an error that does not cover the difference, by one meter
    err, h['r_diff_60MHz_err_widened_jackknife_m'] = h['r_diff_60MHz_err_widened_jackknife_m'], 3401.0
    html = mailed()
    assert 'the error of the value, 3,401 m, does not cover the difference of 3,402 m.' in html and ' m, covers' not in html, html
    h['r_diff_60MHz_err_widened_jackknife_m'] = err
    # a value from two sources: the record holds the elevation of the first alone; and of none where it has no low-band excess
    h['sources'] = ['Cas A', 'Tau A']
    html = mailed()
    assert ("is from Cas A (mean elevation 13 deg) and Tau A (elevation not in the hour's record), the limit, 12,119 m, from Vir A (mean "
            'elevation 31 deg);') in html, html
    h['sources'], x['source_elevation_deg'] = ['Cas A'], None
    html = mailed()
    assert "is from Cas A (elevation not in the hour's record), the limit, 12,119 m, from Vir A (mean elevation 31 deg);" in html, html
    # a limit at or below the value: beside it as before, without the sentence
    for limit in (h['r_diff_60MHz_m'], h['r_diff_60MHz_m'] - 1):
        h['limit_beside_value']['r_diff_60MHz_lower_m'] = limit
        html = mailed()
        assert f'stands beside it: at 60 MHz at least {limit:,.0f} m toward Vir A' in html and 'lies below this limit' not in html, html


def test_the_email_of_an_hour_with_a_lower_limit():
    """A lower limit is told as one, with its value, its source and the reason why there is no measurement; it is not ranked, and it is
    not among the hours that others are ranked with.  Scales longer than the array are marked, measured ones and limits."""
    t = full_hour()
    rec = copy.deepcopy(t.rec())
    d = rec['diffractive_scale']
    d['headline'].update({k: None for k in ds.HEADLINE_VALUES}, sources=[], status=ds.LOWER_LIMIT, fit=None, subbands={}, subbands_left_out={},
                         lower_limit=LIMIT, no_value_status=ds.NO_MEASUREMENT_DATA_PROBLEM, data_problem_subbands={'Cas A': ['59MHz']})
    d.update(status=ds.LOWER_LIMIT, status_text='lower limit: ...', refit=False)
    d['low_band_excess'] = {'ratio': None, 'reason': 'no source is admitted in the headline fit'}
    root = tempfile.mkdtemp(dir=SCRATCH)
    os.makedirs(os.path.join(root, LST, DATE))

    def mailed(**x):
        d['headline']['lower_limit'] = dict(LIMIT, **x) if x.get('source', LIMIT) else None
        with open(stages.hour_record_path(root, ITEM), 'w') as f:
            json.dump(rec, f)
        return _mail(root, _chain())
    # read inside 1 km, longer and shorter than the array, a source that could not be compared
    html = mailed(read_at_m=563.0, r_diff_60MHz_lower_m=2100.0, sources_without_noise_value=['Tau A'])
    assert 'read at 563 m, as the longer baselines are missing, and carried to 1 km with the steepest slope possible (2)' in html, html
    assert 'at least 2,100 m (95% confidence). It comes' in html and 'they have no XX - YY noise value: Tau A.' in html, html
    # no limit: the reason is in the hour's status
    d.update(status=ds.NO_MEASUREMENT, status_text='no measurement; no lower limit: Cas A, the least noisy source at 30 deg or higher, gives none')
    html = mailed(source=None)
    assert 'Status: no measurement; no lower limit: Cas A, the least noisy' in html and 'A lower limit, not' not in html, html
    d.update(status=ds.LOWER_LIMIT, status_text='lower limit: ...')
    html = mailed()
    assert ('<b>A lower limit, not a measurement</b>: toward Cas A (mean elevation 45 deg) this hour\'s own diffractive scale at 60 MHz was at '
            'least 11,640 m (95% confidence), extrapolated beyond the longest baselines (2.4 km). It comes from the phase structure function D at '
            '46MHz, 59 minutes of snapshots, read at 1 km, with its noise left in.') in html, html
    assert 'no measurement: data problem (failing: Cas A: 59MHz).' in html and 'the one exception is a constant contaminating signal' in html, html
    # the 95% belongs to the scale of the hour alone; the bound on D(1 km) is told with how often it held
    held = ds.LIMIT_CALIBRATION['held_expected_D1km']
    assert html.count('95%') == 1 and 'does not have that confidence' in html and (
        f'in {held["all"]:.0%} of the hours ({held["at_0.1_to_0.5_rad2"]:.0%} at 0.1 to 0.5 rad\u00b2)') in html, html
    assert f'rad\u00b2, {held["hours_of_30_minutes"]:.0%} with 30 minutes of an hour)' in mailed(minutes_used=35.0)
    assert _row(html, 'subbands above 40 MHz')[1:] == [
        'Cas A', '&ge; 4,462 (extrapolated)', '&ge; 8,924 (extrapolated)', '&ge; 14,162 (extrapolated)', '&ndash;', '&le; 0.0074',
        'not ranked: a lower limit'], html
    # a bound that allows no limit at the lowest frequency: the cell says so, and does not look like a value that is missing
    c = _row(mailed(r_diff_23MHz_lower_m=None, r_diff_46MHz_lower_m=1980.0), 'subbands above 40 MHz')
    assert c[2:4] == ['no lower limit: may be below 1 km', '&ge; 1,980'], c
    assert 'neither ranked nor counted' in html and '(2.4 km)' in html and 'beam' not in html.lower(), html
    e = mail._entry(rec)
    assert e['above_40MHz'] is None
    own, one = dict(mail._entry(t.rec()), excluded=False), {'x': dict(mail._entry(t.rec()), excluded=False)}
    assert mail.percentile('above_40MHz', own, dict(one, y=dict(e, excluded=False)), True) == mail.percentile('above_40MHz', own, one, True)
    # a measured value: marked only where it is longer than the array
    assert mail._scale({'r_diff_60MHz_m': 2100.0}, 60) == '2,100' and mail._scale({'r_diff_60MHz_m': 2500.0}, 60) == '2,500 (extrapolated)'
    assert mail._scale({'r_diff_73MHz_m': None}, 73) == '&ndash;' and mail._scale({'r_diff_60MHz_m': 2100.0}, 73) == mail.OLDER_CELL


def test_the_section_in_the_email_of_notify():
    """`notify` with the chain record of the hour: the section is in the email, and a fault of it never costs the email."""
    from exopipe.common import phase2_config
    from exopipe.phase2 import phase2_science_agg as agg
    from exopipe.phase3.lib.notify import qa, sources
    import test_email as E
    t = clean_hour()
    d = tempfile.mkdtemp(dir=SCRATCH)
    rd = E._run_dir(os.path.join(d, 'phase2'))
    item = '04h_2024-12-19'
    root = _population(t, {item: (4321.0, lambda r: None)})
    stubs = [(sources, 'targets', lambda item, C: ([], 'no target detections (stub)', [])),
             (sources, 'transients', lambda item, C, n: ([], 0, {}, [])), (qa, 'phase3_percentiles', lambda item, C: ('', [])),
             (qa, 'ionosphere_rank', lambda rd, item, C, out: ({}, [])), (agg, 'post_to_slack', lambda *a, **k: None),
             (phase2_config, 'SECRETS_FILE', os.path.join(d, 'no_secrets.json')), (CFG.paths, 'PHASE1_ROOT', os.path.join(d, 'phase1')),
             (CFG.notify, 'SEND', False), (CFG.paths, 'PEEL_QA_ROOT', root)]
    old = [(m, k, getattr(m, k)) for m, k, _ in stubs]

    def email(chain, out):
        text = io.StringIO()
        with contextlib.redirect_stdout(text), contextlib.redirect_stderr(text):
            rc = cli.main(['notify', '--epochs', item, '--phase2-run', rd, '--cores', 'none', '--chain-record', chain, '--out', out])
        assert rc == 0, text.getvalue()
        import email as em
        with open(os.path.join(out, 'notify', f'{item}.eml'), 'rb') as f:
            msg = em.message_from_bytes(f.read())
        return next(p.get_payload(decode=True).decode() for p in msg.walk() if p.get_content_type() == 'text/html')
    try:
        for m, k, v in stubs:
            setattr(m, k, v)
        html = email(_chain(), os.path.join(d, 'out1'))
        shown = t.rec()['diffractive_scale']['headline']['r_diff_23MHz_m']
        assert mail.TITLE.strip() in html and _row(html, 'subbands above 40 MHz')[2].startswith(f'{shown:,.0f} '), html
        assert os.path.isfile(os.path.join(d, 'out1', 'notify', CFG.peelqa.POPULATION))
        html = email(_chain('error', rc=-9, started='2099-01-01T00:00:00Z'), os.path.join(d, 'out2'))
        assert 'Peel measurement failed</b>: killed by signal 9' in html, html
        section, mail._section = mail._section, lambda *a: 1 / 0
        try:
            assert 'could not be built (ZeroDivisionError' in email(_chain(), os.path.join(d, 'out3'))
        finally:
            mail._section = section
    finally:
        for m, k, v in old:
            setattr(m, k, v)


def main():
    want = sys.argv[1:]
    tests = [(n, f) for n, f in globals().items() if n.startswith('test_') and callable(f) and (not want or n in want)]
    assert tests and len(tests) == (len(want) or len(tests)), f'no such test in {want}'
    for n, f in tests:
        t0 = time.time()
        f()
        print(f'  {n}: ok ({time.time() - t0:.0f} s)', flush=True)
    print(f'test_peelqa: {len(tests)} tests passed')


if __name__ == '__main__':
    try:
        main()
    finally:
        shutil.rmtree(SCRATCH, ignore_errors=True)
