#!/usr/bin/env python3
"""The engine step (exopipe/phase1/engine_step.py; design STEP5B_GPU_PHASE1_DESIGN_20261130.md R2-R5, approved 2026-12-27).
No GPU and no real engine: the stand-in engine, or a few lines of Python in its place, on the small plans of test_night_plan.

1. An attempt end to end: the engine's images in the attempt's own folder, records, nothing left on the node, no COMPLETED.json.
2. The configuration: every value that v2 decides replaces the template's, in the peel settings of single subbands too.
3. Refused before the engine starts: a changed table, two tables of one name, a switch that is on, no bad antennas, a cut flag file,
   a flag of the plan that the engine would ignore. A copied plan folder starts nothing.
4. The engine fails, runs too long or changes a table: no success, and none of its processes survives, even in another session.
5. Its files in /dev/shm go with it, those of a running engine stay. Its copies are checked: a short move is refused and the original stays; without the safe copies no process starts.
6. Sets stored as plain folders are staged by checked copy, after a look at the free space.
7. Folders of killed attempts are removed, those in use and anything else are not; a second attempt starts from nothing.
8. The GPU: free, locked, in use without its lock, missing. The real engine's command, environment and pinned checkouts.
9. Loading: one job of a node at a time, the turn passed on when the engine has read its sets; memory free in every bank before.
"""
import errno
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import textwrap
import threading
import time

import numpy as np
import pytest
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_night_plan import DATE, LST, RUN, Site, axis                                  # noqa: E402  (its small raw tree and plans)
from exopipe.common import exclusions                                             # noqa: E402
from exopipe.phase1 import engine_settings as ES, engine_step as EN               # noqa: E402
from exopipe.phase3.config import CFG                                             # noqa: E402
from exopipe.phase3.core import front                                             # noqa: E402

SB, REFUSED = '41MHz', exclusions.REFUSED_EXIT_CODE
IMAGE = f'I/deep/{SB}-I-Deep-Taper-Robust-0-image-20261028_062638.fits'


def tree(root):
    """{relative path: content} of every file under root"""
    out = {}
    for d, _, names in os.walk(root):
        for n in names:
            with open(os.path.join(d, n), 'rb') as f:
                out[os.path.relpath(os.path.join(d, n), root)] = f.read()
    return out


def alive(pid):
    try:
        with open(f'/proc/{pid}/stat') as f:
            return f.read().rsplit(')', 1)[1].split()[0] != 'Z'
    except (FileNotFoundError, ProcessLookupError):
        return False


class Bench(Site):
    def __init__(self, tmp_path, monkeypatch):
        super().__init__(tmp_path, monkeypatch)
        self.tmp, self.images, self.work = str(tmp_path), str(tmp_path / 'images'), str(tmp_path / 'work')
        self.dev_shm, self.shm = str(tmp_path / 'dev_shm'), str(tmp_path / 'dev_shm' / 'engine')
        os.makedirs(self.shm)
        monkeypatch.setattr(EN, 'DEV_SHM', self.dev_shm)
        monkeypatch.setattr(EN, 'SHM_ROOT', self.shm)
        monkeypatch.setattr(EN, 'MEMORY_BANKS', os.path.join(self.tmp, 'bank*'))
        self.banks(100, 100)
        monkeypatch.setattr(front, 'recorder_busy', lambda: (False, None))
        self.priors = []                                                         # what the starting map was asked for
        monkeypatch.setattr(EN.sky_prior, 'build', self.build_prior)
        self.source = os.path.join(self.tmp, 'archived', LST, DATE, 'Run_S', SB)
        for name in (IMAGE, IMAGE.replace('image', 'image-pbcorr'), 'V/deep/v.fits', 'snapshots/s.fits', 'snapshots_clean/20261028_062634_41MHz-Clean-Snapshot-image.fits', 'QA/q.json'):
            os.makedirs(os.path.dirname(os.path.join(self.source, name)), exist_ok=True)
            with open(os.path.join(self.source, name), 'w') as f:
                f.write(name * 100)

    def build_prior(self, *a, log, sha256):
        self.priors.append((a, sha256))
        return dict(dict.fromkeys(('map', 'unit_K', 'sky'), np.ones((2, 2))), meta={'band': a[0]})

    def fake(self, code):
        """A few lines of Python in the stand-in's place; conf and manifest are its arguments, work its work folder"""
        folder = os.path.join(self.tmp, 'fake')
        os.makedirs(os.path.join(folder, 'engine_standin'), exist_ok=True)
        for name in ('pipeline', 'cluster', 'subbands'):
            shutil.copyfile(os.path.join(EN.HERE, 'engine_standin', f'{name}.yaml'), os.path.join(folder, 'engine_standin', f'{name}.yaml'))
        shutil.copytree(os.path.join(EN.HERE, 'engine_sitecustomize'), os.path.join(folder, 'engine_sitecustomize'), dirs_exist_ok=True)
        text = os.path.join(folder, 'engine_sitecustomize', 'sitecustomize.py')
        with open(text) as f:
            s = f.read()
        with open(text, 'w') as f:                                               # the copy finds the repository's safe copies
            f.write(s.replace("os.path.dirname(os.path.abspath(__file__)), '..', '..', '_safe_copy.py'",
                              repr(os.path.join(os.path.dirname(EN.HERE), '_safe_copy.py'))))
        with open(os.path.join(folder, 'engine_standin', 'standin.py'), 'w') as f:
            f.write('import os, shutil, subprocess, sys, time, yaml\nsource, gpu, conf, band, batch, manifest = sys.argv[1:]\n'
                    "work = yaml.safe_load(open(conf + '/cluster.yaml'))['defaults']['work_root']\n" + textwrap.dedent(code))
        self.mp.setattr(EN, 'HERE', folder)

    def banks(self, *gib):
        """The node's memory banks, with so much free in each"""
        for n, free in enumerate(gib):
            with open(os.path.join(self.tmp, f'new{n}'), 'w') as f:
                f.write(f'Node {n} MemTotal:  263843840 kB\nNode {n} MemFree:   {int(free * 1024 ** 2)} kB\nNode {n} FilePages: 9 kB\n')
            os.replace(f.name, os.path.join(self.tmp, f'bank{n}'))

    def run(self, *extra, source=True):
        return EN.main(['--night', self.night(), '--subband', SB, '--out', self.images, '--work_root', self.work]
                       + (['--standin_source', self.source] if source else []) + list(extra))

    def archive(self, name):
        path = os.path.join(self.images, LST, DATE, RUN, SB, name)
        return json.load(open(path)) if os.path.exists(path) else None

    def attempt(self):
        """The folder of the last attempt and its record (None: the engine step ended before it)"""
        out = os.path.join(self.images, EN.ATTEMPTS_DIR, LST, DATE, RUN, SB, self.archive('ATTEMPT.json')['attempt_id'])
        path = os.path.join(out, EN.RUN_RECORD)
        return out, json.load(open(path)) if os.path.exists(path) else None

    def change_plan(self, change):
        path = os.path.join(os.path.dirname(self.night()), f'{SB}.json')
        plan, night = json.load(open(path)), json.load(open(self.night()))
        change(plan)
        with open(path, 'w') as f:
            json.dump(plan, f)
        with open(path, 'rb') as f:
            night['subbands'][SB]['sha256'] = hashlib.sha256(f.read()).hexdigest()
        with open(self.night(), 'w') as f:
            json.dump(night, f)

    def left_on_the_node(self):
        return [n for root in (self.work, self.shm) if os.path.isdir(root) for n in os.listdir(root) if n not in ('.lock', '.loading', 'cupy_cache')]

    def plain_archived_sets(self, n=4, flag_bytes=96):
        """n archived sets as folders with their real-time flags"""
        self.mp.setattr(ES, 'FLAGMETA_BYTES', 96)
        for p in self.sets(SB, n, channels=48):
            os.remove(p)
            os.makedirs(p[:-4] + '/SUB')
            for f in ('table.dat', 'SUB/table.f0'):
                with open(os.path.join(p[:-4], f), 'w') as h:
                    h.write(os.path.basename(p) + f)
            with open(p.replace('_averaged.ms.tar', '_flagmeta.bin'), 'wb') as h:
                h.write(os.path.basename(p)[:15].encode().ljust(flag_bytes, b'\0'))


@pytest.fixture
def bench(tmp_path, monkeypatch):
    b = Bench(tmp_path, monkeypatch)
    yield b
    assert b.left_on_the_node() == []                                            # after every attempt, however it ended


def test_an_attempt_end_to_end(bench):
    files = bench.sets(SB, 300)
    bench.plan((SB,))
    assert bench.run() == 0
    out, rec = bench.attempt()
    assert (rec['exit_status'], rec['sets'], rec['attempt_id'], rec.get('error')) == (0, 300, os.path.basename(out), None)
    assert rec['tables_after'] == {f'{s}.tab': EN.night_plan.table_sha256(bench.tables[s]) for s in ('bp', 'xy')}
    made = tree(os.path.join(out, LST, DATE, RUN, SB))
    prov = json.loads(made.pop('provenance.json'))
    assert len(made.pop('QA/.v3_channels.jsonl').splitlines()) == 1                             # the stand-in's counts of its one set
    kept = [made.pop(k) for k in list(made) if k.startswith('kept_hour/')]
    assert kept                                                                                 # its visibilities, which the configuration asks for
    assert set(json.loads(made.pop(f'QA/{SB}-summary.json'))) == {'products', 'recipe', 'qa', 'rejected'}        # the imager's record, the stand-in's own
    assert made == {k: v for k, v in tree(bench.source).items() if 'pbcorr' not in k}
    assert prov['peel']['residual_guard'] is True and prov['peel']['guard_uvmask'] is True and prov['bad_antennas'] == '10,33,40'
    assert open(os.path.join(out, 'manifest.txt')).read().split() == files
    assert os.listdir(os.path.join(bench.images, LST, DATE, RUN, SB)) == ['ATTEMPT.json']      # the gate does the rest
    first = out
    assert bench.run() == 0 and bench.attempt()[0] != first and os.path.exists(first)


def test_the_configuration_is_the_plan_s(bench):
    bench.sets(SB, 300)
    bench.plan((SB,))
    plan = EN.night_plan.load_plan(bench.night(), SB)
    template, folder = os.path.join(EN.HERE, 'engine_standin'), os.path.join(bench.tmp, 'conf')
    EN.write_config(plan, template, folder, '/o', '/w/a', '/s/a', 1, '/ttcalx')

    def leaves(d, at=()):
        return [x for k, v in d.items() for x in leaves(v, at + (k,))] if isinstance(d, dict) and d else [(at, d)]
    p = yaml.safe_load(open(f'{folder}/pipeline.yaml'))
    for name in ('pipeline', 'cluster'):
        old, new = (dict(leaves(yaml.safe_load(open(f'{d}/{name}.yaml')))) for d in (template, folder))
        assert [k for k in old if k in new and new[k] == old[k]] == []           # every value there is wrong on purpose
    assert (p['date'], p['lst_hours'], p['bands'], p['run_label'], p['output_root']) == (DATE, [1], [41], RUN, '/o')
    assert (p['chanbin'], p['batch_size'], p['max_retries'], p['cal']['badants']) == (4, 300, 0, '10,33,40')
    assert (p['cal']['bp'], p['cal']['xy'], p['cal']['unknown_gains']) == (bench.tables['bp'], bench.tables['xy'], 'flag')
    lines, known = plan['flags_before_peel']['line_channels'], plan['flags_before_peel']['known_bad_baselines']
    assert p['cal']['flags_before_peel'] == {
        'line_channels': {'list_sha256': lines['list_sha256'], 'channels': {41: lines['set_channels']}},
        'known_bad_baselines': {'list_sha256': known['list_sha256']}, 'realtime_flags': False} and len(known['list_sha256']) == 64
    want = {'maxiter': 5, 'residual_guard': True, 'guard_uvmask': True, 'flag_zero': True, 'peel_fast': False,
            'rfi': False, 'save_solutions': 'sky', 'ground_term_store': ''}
    assert p['peel'] == want and 'peel_overrides' not in p       # the template has some for 18 MHz
    assert p['v3']['hour_v_own_mean'] is False and p['v3']['keep_hour'] is True and p['v3']['spill_dirs'] == ['/w/a/spill'] and p['v3']['untar_to'] == '/s/a/untar'
    assert json.load(open(f'{folder}/plan.json')) == plan
    total, hour = p['batch_timeout_seconds'], p['hour_imaging'].pop('timeout_seconds')
    assert total == ES.TIMEOUT_S and 3600 <= hour <= total - 1800 - 300         # the engine refuses a longer hour (config.py: v3.hour_source=memory)
    assert p['hour_imaging'] == {'qa_max_over_median': 1.25, 'extra_args': [], 'env': {'CUPY_CACHE_DIR': '/w/cupy_cache',            # no starting map: no recipe
                                                             'TTCALX_MIN_BASELINE_M': f'{ES.MIN_BASELINE_M.get(SB, 0):g}',
                                                             'PYTHONPATH': f'{EN.HERE}/engine_sitecustomize:/ttcalx/python/ttcalx_imager/src'}}
    assert p['imaging']['gpu_env'] == {}                              # the template switches repeatable gridding on, here and for the hour
    s = yaml.safe_load(open(f'{folder}/subbands.yaml'))                # v2's grid for every subband, not the template's (it had 13 MHz at 0.037 deg)
    assert {f'{b}MHz': (s['tiers'][t]['pixels'], s['tiers'][t]['scale']) for b, t in s['bands'].items()} == EN.GRID
    assert len(EN.GRID) == 16 and EN.GRID['13MHz'] == EN.GRID['18MHz'] == (1507, 0.0767)


def test_the_starting_map_is_made_and_handed_over(bench):
    """From the plan's files, for the imager's own grid, field center and frequency; the engine finds it in its work folder"""
    files = bench.sets(SB, 300)
    bench.plan((SB,))
    assert bench.run() == 0
    (band, npix, scale, ra, dec, freq, first, last, maps, model), sums = bench.priors[0]
    assert len(bench.priors) == 1 and (band, npix, scale, ra, maps, model) == (SB, 2358, 0.049, 22.5, ES.SKY_MAPS, ES.SKY_MODEL)
    assert abs(dec - 37.2158492) < 1e-6 and abs(freq - axis(SB, 192)[0].mean()) < 1
    assert [t.replace('-', '').replace(':', '').replace('T', '_') for t in (first, last)] == [os.path.basename(f)[:15] for f in (files[0], files[-1])]
    assert sums == {n: hashlib.sha256(n.encode()).hexdigest() for n in ['41-AB-053-clean-map-v4-auto-astrom.fits', *EN.sky_prior.MODEL_FILES]}
    out, rec = bench.attempt()
    with open(f'{out}/config/pipeline.yaml') as f:
        args = yaml.safe_load(f)['hour_imaging']['extra_args']
    assert args[:2] == ['--recipe-prior', os.path.join(bench.work, rec['attempt_id'], 'prior.npz')] and not os.path.exists(args[1])


@pytest.mark.parametrize('meters, want', [({}, '0'), ({'46MHz': 7}, '0'), ({SB: 7, '46MHz': 6}, '7'), ({SB: 7.5}, '7.5')], ids=str)
def test_the_imager_gets_the_shortest_baseline_of_the_setting(bench, monkeypatch, meters, want):
    """In the environment that the engine, which reads the sets, and the hour imager share; the shell's own value never counts"""
    monkeypatch.setattr(ES, 'MIN_BASELINE_M', meters)
    monkeypatch.setenv('TTCALX_MIN_BASELINE_M', '12')
    bench.sets(SB, 300)
    bench.plan((SB,))
    assert bench.run() == 0
    with open(f'{bench.attempt()[0]}/config/pipeline.yaml') as f:
        conf = yaml.safe_load(f)
    assert conf['hour_imaging']['env']['TTCALX_MIN_BASELINE_M'] == want and len(conf['hour_imaging']['extra_args']) == 2
    assert 'TTCALX_MIN_BASELINE_M' not in (conf['imaging'].get('gpu_env') or {})


@pytest.mark.parametrize('meters', [{}, {SB: 7}], ids=str)
def test_a_subband_without_a_sky_map_is_imaged_without_the_recipe(bench, monkeypatch, meters):
    monkeypatch.setattr(ES, 'MIN_BASELINE_M', meters)
    bench.sets(SB, 300)
    bench.plan((SB,))
    bench.change_plan(lambda p: p.update(sky_prior=None))
    assert bench.run() == 0 and bench.priors == []
    with open(f'{bench.attempt()[0]}/config/pipeline.yaml') as f:
        assert yaml.safe_load(f)['hour_imaging']['extra_args'] == []


def test_no_engine_without_the_starting_map(bench, monkeypatch):
    """A map that cannot be used refuses the band-hour before any set is copied; one that changed after the plan, too"""
    bench.plain_archived_sets()
    bench.plan((SB,))

    def refuse(*a, **k):
        raise EN.sky_prior.Refused('blank pixels')
    with monkeypatch.context() as m:
        m.setattr(EN.sky_prior, 'build', refuse)
        m.setattr(EN, 'stage_sets', None)
        assert bench.run() == REFUSED
    assert 'no starting map for the imager: blank pixels' in bench.archive('REFUSED.json')['reason'] and bench.left_on_the_node() == []
    with open(bench.maps['lfsm_components.dat'], 'a') as f:
        f.write('.')
    assert bench.run() == REFUSED
    assert 'lfsm_components.dat changed after the plan' in bench.archive('REFUSED.json')['reason']


def test_the_turned_antennas_reach_the_configuration(bench):
    bench.sets(SB, 300)
    bench.plan((SB,))
    template = os.path.join(EN.HERE, 'engine_standin')
    for numbers in ([], [22, 349]):
        bench.change_plan(lambda p: p['stokes_v_without'].update(correlator_numbers=numbers))
        folder = os.path.join(bench.tmp, f'conf{len(numbers)}')
        EN.write_config(EN.night_plan.load_plan(bench.night(), SB), template, folder, '/o', '/w/a', '/s/a', 1, '/ttcalx')
        assert yaml.safe_load(open(f'{folder}/pipeline.yaml'))['imaging'].get('v_exclude_antennas', []) == numbers


def test_an_archived_night_s_flags_reach_the_configuration(bench):
    """The channels of the 48-channel sets, not those of the recording, and the real-time flags"""
    bench.plain_archived_sets()
    bench.plan((SB,))
    plan = EN.night_plan.load_plan(bench.night(), SB)
    EN.write_config(plan, os.path.join(EN.HERE, 'engine_standin'), f'{bench.tmp}/conf', '/o', '/w/a', '/s/a', 1, '/ttcalx')
    before, lines = yaml.safe_load(open(f'{bench.tmp}/conf/pipeline.yaml'))['cal']['flags_before_peel'], plan['flags_before_peel']['line_channels']
    assert before['realtime_flags'] is True
    assert before['line_channels']['channels'] == {41: sorted({c // 4 for c in lines['raw_channels']})} and max(lines['raw_channels']) > 47


@pytest.mark.parametrize('case', ['table changed', 'one name', 'switch on', 'zeros not flagged', 'emitter', 'no antennas', 'flags cut', 'sets deleted'])
def test_refused_before_the_engine_starts(bench, case):
    if case == 'flags cut':
        bench.plain_archived_sets(flag_bytes=95)
    else:
        files = bench.sets(SB, 300)
    if case == 'one name':
        other = os.path.join(bench.tmp, 'other', 'bp.tab')
        shutil.copytree(bench.tables['xy'], other)
        bench.tables['xy'] = other
    bench.plan((SB,))
    if case == 'table changed':
        with open(bench.tables['bp'] + '/table.dat', 'a') as f:
            f.write('x')
    elif case == 'switch on':
        bench.change_plan(lambda p: p['engine']['switches'].update(ground_term=True))
    elif case == 'zeros not flagged':                                            # a plan made before the setting was required
        bench.change_plan(lambda p: p['engine']['peel'].pop('flag_zero'))
    elif case == 'emitter':                                                      # an old plan does not name it: the template has it on
        bench.change_plan(lambda p: p['engine']['peel'].pop('rfi'))
    elif case == 'no antennas':
        bench.change_plan(lambda p: p['antennas'].update(bad_correlator_numbers=[]))
    elif case == 'sets deleted':                                                 # the recorders' folder keeps them for a day
        for f in files[:2]:
            os.remove(f)
    bench.fake('raise SystemExit("must not start")')
    assert bench.run() == REFUSED
    said = {'table changed': 'changed after the plan', 'one name': 'same name', 'switch on': 'ground_term is switched on',
            'zeros not flagged': 'flag_zero is not on in the plan', 'emitter': 'rfi is not off in the plan',
            'no antennas': 'no bad antenna', 'flags cut': 'do not have 96 bytes',
            'sets deleted': '2 of the 300 raw sets of the plan are not there any more, first '}[case]
    rec = bench.archive('REFUSED.json')
    assert said in rec['reason'] and rec['attempt_id'] == bench.archive('ATTEMPT.json')['attempt_id'] and rec['exit_code'] == REFUSED
    assert 'exit_status' not in (bench.attempt()[1] or {})


@pytest.mark.parametrize('what', ['EIO', 'ESHUTDOWN', 'EACCES', 'ENOTCONN', 'flags', 'root'])
def test_raw_data_that_cannot_be_read_are_a_wait_not_a_refusal(bench, monkeypatch, what):
    """Lustre answers with an error, or is not mounted: the sets may be there. (Deleted ones: 'sets deleted' above)"""
    if what == 'flags':
        bench.plain_archived_sets()
    files = bench.sets(SB, 300) if what != 'flags' else []
    bench.plan((SB,))
    sets = json.load(open(os.path.join(os.path.dirname(bench.night()), f'{SB}.json')))['sets']['files']
    raw, stat = os.path.abspath(os.path.join(sets[0], *['..'] * 4)), os.stat
    assert os.path.relpath(sets[0], raw).split(os.sep)[0] == SB
    if what == 'root':
        os.rename(raw, raw + '_away')
    else:
        bad = EN.night_plan.flagmeta_path(sets[1]) if what == 'flags' else sets[1]

        def broken(path, *a, **k):
            if path == bad:
                raise OSError(getattr(errno, what if what != 'flags' else 'EIO'), 'broken', path)
            return stat(path, *a, **k)
        monkeypatch.setattr(os, 'stat', broken)
    bench.fake('raise SystemExit("must not start")')
    status = bench.run()
    monkeypatch.undo() if what != 'root' else None
    assert status == os.EX_TEMPFAIL and bench.archive('REFUSED.json') is None
    assert 'cannot be read' in bench.attempt()[1]['error'] and bench.attempt()[1]['error'].startswith('NodeBusy: ')


def test_the_engine_s_own_failure_is_no_success(bench):
    bench.sets(SB, 300)
    bench.plan((SB,))
    bench.fake('print("no such luck"); sys.exit(5)')
    assert bench.run() == 1
    out, rec = bench.attempt()
    assert rec['exit_status'] == 5 and 'status 5' in rec['error'] and 'no such luck' in open(os.path.join(out, 'engine.log')).read()
    assert bench.archive('REFUSED.json') is None


@pytest.mark.parametrize('where', ['copy', 'original'])
def test_a_table_changed_during_the_run_refuses(bench, where):
    bench.sets(SB, 300)
    bench.plan((SB,))
    path = "work + '/_calcache/bp.tab/table.dat'" if where == 'copy' else repr(bench.tables['bp'] + '/table.dat')
    bench.fake(f"open({path}, 'a').write('x')")
    assert bench.run() == REFUSED
    assert ("engine's copy" if where == 'copy' else 'changed after the plan') in bench.archive('REFUSED.json')['reason']


@pytest.mark.parametrize('how', ['too long', 'leaves a process', 'step ended'])
def test_no_process_of_the_engine_survives(bench, monkeypatch, how):
    bench.sets(SB, 300)
    bench.plan((SB,))
    pids = os.path.join(bench.tmp, 'pids')
    bench.fake(f'''
        p = subprocess.Popen(['bash', '-c', 'trap "" TERM; while true; do sleep 0.2; done'], start_new_session=True)
        open({pids!r}, 'w').write(f'{{os.getpid()}} {{p.pid}}')
        time.sleep({0 if how == 'leaves a process' else 60})''')
    end = EN.end_descendants
    monkeypatch.setattr(EN, 'end_descendants', lambda: end(term_s=0.5))
    if how == 'too long':
        monkeypatch.setattr(ES, 'TIMEOUT_S', 2)
    if how == 'step ended':                                                      # what SIGTERM from the batch system does
        monkeypatch.setattr(subprocess.Popen, 'wait', lambda self, timeout=None: (time.sleep(2), sys.exit(143)))
        with pytest.raises(SystemExit):
            bench.run()
    else:
        assert bench.run() == (0 if how == 'leaves a process' else 1)
    with open(pids) as f:
        assert [alive(int(p)) for p in f.read().split()] == [False, False]
    assert {'too long': 'did not end within 2 s', 'step ended': 'SystemExit'}.get(how, '') in bench.attempt()[1].get('error', '')


def test_the_engine_s_shared_memory_is_freed(bench, monkeypatch):
    """A stopped engine cannot remove its own files; those of a running engine, of another program and unknown names stay"""
    bench.sets(SB, 300)
    bench.plan((SB,))
    monkeypatch.setattr(ES, 'TIMEOUT_S', 2)
    ended = subprocess.Popen(['true'])
    ended.wait()
    stay = [f'gsi3_{os.getpid()}_0_1', f'gsi_aof_{os.getpid()}_41_b0', f'gsi3_mem_{ended.pid}_{os.getpid()}.json', 'aoflag_gpu_1008',
            f'other_{ended.pid}', f'x_gsi3_{ended.pid}_0_1', f'gsi3_x{ended.pid}']
    for name in stay + [f'gsi3_{ended.pid}_0_7']:                                # the last: from an engine killed earlier
        open(os.path.join(bench.dev_shm, name), 'w').close()
    bench.fake(f'''
        shm, me = {bench.dev_shm!r}, os.getpid()
        assert not os.path.exists(f'{{shm}}/gsi3_{ended.pid}_0_7')
        os.makedirs(f'{{shm}}/gsi_aof_{{me}}_41_b0/slots'); os.makedirs(f'{{shm}}/gsi3_{{me}}_0_1.peelsol')
        for name in (f'gsi3_{{me}}_0_1', f'gsi3_{{me}}_1', f'gsi3_mem_{{os.getuid()}}_{{me}}.json', f'ttcalx_{{me}}_0f3a', f'gsi_aof_{{me}}_41_b0/amp.f32'):
            open(f'{{shm}}/{{name}}', 'w').write('x')
        print('made', flush=True)
        time.sleep(60)''')
    assert bench.run() == 1
    assert 'made' in open(os.path.join(bench.attempt()[0], 'engine.log')).read()
    assert sorted(os.listdir(bench.dev_shm)) == sorted(stay + ['engine'])


def test_the_engine_s_moves_are_checked(bench):
    bench.sets(SB, 300)
    bench.plan((SB,))
    bench.fake('''
        def rename(*a, **k): raise OSError(18, 'another file system')
        def half(src, dst, length=0): dst.write(src.read()[:50])
        os.rename, shutil.copyfileobj = rename, half                             # a copy cut short, as on lwacalim07 on 2026-11-20
        a, b = work + '/image.fits', os.path.dirname(manifest) + '/image.fits'
        open(a, 'w').write('x' * 100)
        try:
            shutil.move(a, b)
        except OSError as e:
            print('REFUSED', 'SHORT-COPY' in str(e), os.path.getsize(a), os.path.exists(b))''')
    assert bench.run() == 0
    assert open(os.path.join(bench.attempt()[0], 'engine.log')).read().split() == ['REFUSED', 'True', '100', 'False']


def test_no_process_without_the_safe_copies(tmp_path):
    os.makedirs(tmp_path / 'a' / 'b' / 'c')
    shutil.copyfile(os.path.join(EN.HERE, 'engine_sitecustomize', 'sitecustomize.py'), tmp_path / 'a' / 'b' / 'c' / 'sitecustomize.py')
    r = subprocess.run([sys.executable, '-c', 'print("started")'], env=dict(os.environ, PYTHONPATH=str(tmp_path / 'a' / 'b' / 'c')),
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    assert r.returncode == 97 and r.stdout == '' and 'does not start' in r.stderr


def test_plain_sets_are_staged_by_checked_copy(bench, monkeypatch):
    bench.plain_archived_sets()
    bench.plan((SB,))
    copy = os.path.join(bench.tmp, 'staged')
    bench.fake(f"shutil.copytree(work + '/sets', {copy!r}); print(open(manifest).read())")
    dropped, synced, drop, sync = [], [], os.posix_fadvise, os.fsync
    monkeypatch.setattr(os, 'posix_fadvise', lambda fd, *a: dropped.append(os.readlink(f'/proc/self/fd/{fd}')) or drop(fd, *a))
    monkeypatch.setattr(os, 'fsync', lambda fd: synced.append(os.readlink(f'/proc/self/fd/{fd}')) or sync(fd))
    assert bench.run() == 0
    files = EN.night_plan.load_plan(bench.night(), SB)['sets']['files']
    want = {f'{os.path.basename(f)}/{k}': v for f in files for k, v in tree(f).items()}
    for f in map(EN.night_plan.flagmeta_path, files):                            # the real-time flags beside their set
        with open(f, 'rb') as h:
            want[os.path.basename(f)] = h.read()
    assert len(files) == 4 and len(want) == 12 and tree(copy) == want
    copies = [p for p in dropped if p.startswith(os.path.realpath(bench.work))]
    assert len(dropped) == 24 and len(copies) == 12 and set(copies) <= set(synced)              # neither copy nor original is kept
    listed = open(os.path.join(bench.attempt()[0], 'engine.log')).read().split()
    assert [os.path.basename(p) for p in listed] == [os.path.basename(f) for f in files] and all(p.startswith(bench.work) for p in listed)
    usage = shutil.disk_usage(bench.tmp)
    monkeypatch.setattr(shutil, 'disk_usage', lambda p: usage._replace(free=10))
    assert bench.run() == 1 and 'GB needed for 4 sets' in bench.attempt()[1]['error']


def test_folders_of_killed_attempts_are_removed(bench):
    bench.sets(SB, 300)
    bench.plan((SB,))
    for name in ('killed', 'in_use'):
        os.makedirs(os.path.join(bench.work, name, '_calcache', 'bp.tab'))
        open(os.path.join(bench.work, name, EN.IN_USE), 'w').close()
    os.makedirs(os.path.join(bench.work, 'other'))
    with open(os.path.join(bench.work, 'in_use', EN.IN_USE)) as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        assert bench.run() == 0
        assert sorted(bench.left_on_the_node()) == ['in_use', 'other']
    shutil.rmtree(os.path.join(bench.work, 'other'))
    assert bench.run() == 0                                                      # and now 'in_use' goes: its lock is free


def test_the_engine_keeps_the_lock_of_its_folder(bench):
    """A step killed outright leaves its engine running: the folder's lock must still be held"""
    bench.sets(SB, 300)
    bench.plan((SB,))
    bench.fake('''
        fds = [os.readlink(f'/proc/self/fd/{n}') for n in os.listdir('/proc/self/fd') if os.path.exists(f'/proc/self/fd/{n}')]
        print(sum(f.endswith('/.in_use') for f in fds))''')
    assert bench.run() == 0
    assert open(os.path.join(bench.attempt()[0], 'engine.log')).read().split() == ['3']       # attempt, work, memory


def test_a_copied_plan_folder_starts_nothing(bench):
    bench.sets(SB, 300)
    bench.plan((SB,))
    here = os.path.dirname(bench.night())
    other = here.replace(f'{os.sep}{LST}{os.sep}', f'{os.sep}02h{os.sep}')
    shutil.copytree(here, other)
    bench.night = lambda: os.path.join(other, 'night_plan.json')
    assert bench.run() == 1 and not os.path.exists(bench.images)


def test_a_refusal_that_cannot_be_recorded_is_a_failure(bench, monkeypatch):
    os.makedirs(bench.raw, exist_ok=True)
    bench.plan((SB,))                                                            # no sets: the subband is refused in the plan
    assert bench.run() == REFUSED
    write = exclusions.write_refusal_record
    monkeypatch.setattr(exclusions, 'write_refusal_record',
                        lambda dirs, rec, name=None: write(dirs, rec, name=name) if name else ({}, {dirs[0]: 'OSError: no space'}))
    assert bench.run() == 1


def test_the_stand_in_never_writes_into_the_production_archive(bench, monkeypatch):
    bench.sets(SB, 300)
    bench.plan((SB,))
    for prod in (bench.images, os.path.dirname(bench.images), os.path.join(bench.images, 'below')):
        monkeypatch.setattr(CFG.paths, 'PHASE1_ROOT', prod)
        assert bench.run() == 1
        assert not os.path.exists(bench.images)


def test_no_free_gpu_is_a_wait_and_a_missing_one_a_failure(bench, monkeypatch):
    def attempt(*args, **kw):
        raise error
    bench.sets(SB, 300)
    bench.plan((SB,))
    monkeypatch.setattr(EN, 'run_attempt', attempt)
    for error, status in ((EN.NodeBusy('all taken'), 75), (EN.AttemptFailed('one is missing'), 1)):
        assert bench.run() == status and bench.archive('REFUSED.json') is None


def test_one_gpu(tmp_path, monkeypatch):
    from exopipe.phase3.lib.flow import steps_common as flow
    host, locks = flow.host(), {g: [str(tmp_path / f'gpu{g}.lock')] for g in (0, 1)}
    monkeypatch.setattr(CFG.site, 'GPU_LOCKS', {host: locks}, raising=False)
    monkeypatch.setattr(CFG.site, 'GPU_PCI_BUS', {host: {0: '00000000:21:00.0', 1: '00000000:01:00.0'}}, raising=False)
    smi = tmp_path / 'nvidia-smi'
    monkeypatch.setenv('PATH', f'{tmp_path}:{os.environ["PATH"]}')

    def shown(*rows):
        smi.write_text('#!/bin/sh\n' + ''.join(f'echo "{r}"\n' for r in rows))
        smi.chmod(0o755)

    def pick():
        with EN.one_gpu(0) as index:
            return index
    first, second = '0, 00000000:01:00.0, 5', '1, 00000000:21:00.0, 5'
    shown(first, second)
    assert pick() == 1                                                           # the site's GPU 0 is the driver's 1
    with EN.one_gpu(0) as a, EN.one_gpu(0) as b:
        assert (a, b) == (1, 0)
        seen = subprocess.run(['bash', '-c', 'ls -l /proc/$$/fd'], close_fds=False, stdout=subprocess.PIPE, universal_newlines=True).stdout
        assert [f'gpu{g}.lock' in seen for g in (0, 1)] == [True, True]          # an engine left alone keeps them locked
        with pytest.raises(EN.NodeBusy, match='no free GPU'):
            pick()
    shown(first, '1, 00000000:21:00.0, 5000')
    assert pick() == 0                                                           # in use without its lock
    shown(first)
    with pytest.raises(EN.AttemptFailed, match='00000000:21:00.0 of the site file is missing'):
        pick()
    shown(first, second)
    monkeypatch.setattr(CFG.site, 'GPU_LOCKS', {}, raising=False)
    with pytest.raises(EN.AttemptFailed, match='names no GPU lock'):                 # a wait would never end
        pick()
    monkeypatch.setattr(CFG.site, 'GPU_PCI_BUS', {}, raising=False)
    with pytest.raises(EN.AttemptFailed, match='names no GPU for'):
        pick()


def test_the_turn_to_load_ends_when_the_sets_are_read(bench, caplog):
    """The next job may load while this one images; until then the engine has the lock too, should its step be killed"""
    bench.sets(SB, 300)
    bench.plan((SB,))
    bench.fake(f'''
        import fcntl
        turn = {os.path.join(bench.shm, '.loading')!r}
        def free():
            with open(turn) as f:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return False
            return True
        assert not free() and turn in [os.path.realpath(f'/proc/self/fd/{{n}}') for n in os.listdir('/proc/self/fd')]
        print('phase=stage_ms elapsed=1 s\\n' * 9 + 'timing 41MHz batch0 phase=aoflag_', end='', flush=True)
        time.sleep(3)
        assert not free()
        print('pass1 elapsed=300.00 s n=300', flush=True)
        t0 = time.time()
        while not free():
            assert time.time() - t0 < 20
            time.sleep(0.1)''')
    assert bench.run() == 0 and bench.attempt()[1]['started_utc'] < bench.attempt()[1]['sets_read_utc']
    with open(os.path.join(EN.HERE, 'engine_standin', 'standin.py'), 'w') as f:  # one that never says so has the turn until its end
        f.write('import sys; sys.exit(5)')
    assert bench.run() == 1 and bench.run() == 1 and 'status 5' in bench.attempt()[1]['error']
    with open(os.path.join(EN.HERE, 'engine_standin', 'standin.py'), 'w') as f:
        f.write('')
    caplog.clear()
    assert bench.run() == 0 and 'sets_read_utc' not in bench.attempt()[1] and 'is not in the log' in caplog.text


def test_an_unreadable_log_does_not_end_the_engine(bench, monkeypatch):
    bench.sets(SB, 300)
    bench.plan((SB,))
    reads = []

    class Unreadable:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def read(self):
            reads.append(1)
            raise OSError(5, 'Input/output error')
    monkeypatch.setattr(EN, 'open', lambda path, mode='r', **kw: Unreadable() if (str(path).endswith('engine.log') and mode == 'r')
                        else open(path, mode, **kw), raising=False)
    assert bench.run() == 0 and reads


@pytest.fixture
def staged(monkeypatch):
    """The times at which sets were staged; waits look 20 times a second"""
    out, wait = [], EN.wait_until
    monkeypatch.setattr(EN, 'wait_until', lambda *a: wait(*a, pause_s=0.05))
    monkeypatch.setattr(EN, 'stage_sets', lambda plan, work: out.append(time.time()) or plan['sets']['files'])
    return out


@pytest.mark.parametrize('case, why', [
    ('another job loads', 'other jobs of this node were loading raw data'),
    ('packets were lost', 'must wait on this recording node: packets lost'),
    ('little memory', 'less than 4 GiB free for 0 s; free at the end, GiB per bank: 100.00, 3.90'),
    ('little memory after the GPU', 'free at the end, GiB per bank: 3.90, 100.00'),
    ('no bank', 'names no memory bank')])
def test_no_loading_beside_another_job_or_with_little_memory(bench, monkeypatch, staged, case, why):
    bench.sets(SB, 300)
    bench.plan((SB,))
    monkeypatch.setattr(ES, 'LOADING_WAIT_S', 0)
    monkeypatch.setattr(ES, 'MEMORY_WAIT_S', 0)
    with open(os.path.join(bench.shm, '.loading'), 'w') as other, monkeypatch.context() as m:
        m.setattr(front, 'recorder_busy', lambda: (False, ''))                   # recorders, and they lost nothing
        if case == 'another job loads':
            fcntl.flock(other, fcntl.LOCK_EX)
        elif case == 'little memory':
            bench.banks(100, 3.9)
        elif case == 'packets were lost':
            m.setattr(front, 'recorder_busy', lambda: (True, 'packets lost'))
        elif case == 'no bank':
            m.setattr(EN, 'MEMORY_BANKS', os.path.join(bench.tmp, 'none*'))
        else:
            stage = EN.stage_sets
            m.setattr(EN, 'stage_sets', lambda plan, work: bench.banks(3.9, 100) or stage(plan, work))
        assert bench.run() == (1 if case == 'no bank' else 75)
        out, rec = bench.attempt()
        assert not os.path.exists(os.path.join(out, 'engine.log')) and bench.archive('REFUSED.json') is None
        assert why in rec['error']
        assert len(staged) == (case == 'little memory after the GPU')            # staging is loading too
    bench.banks(3.9, 100)                                                        # a node without recorders does not wait for memory
    assert bench.run() == 0


def test_only_one_job_of_a_node_has_the_turn(bench, monkeypatch):
    monkeypatch.setattr(ES, 'LOADING_WAIT_S', 0)
    with EN.loading_turn() as pass_turn_on:
        with pytest.raises(EN.NodeBusy, match='were loading raw data'), EN.loading_turn():
            pass
        pass_turn_on()
        with EN.loading_turn():
            pass


def test_a_job_waits_for_its_turn_and_then_for_memory(bench, monkeypatch, staged):
    monkeypatch.setattr(front, 'recorder_busy', lambda: (False, ''))
    bench.sets(SB, 300)
    bench.plan((SB,))
    bench.banks(100, 1)
    came = []
    with open(os.path.join(bench.shm, '.loading'), 'w') as other:
        fcntl.flock(other, fcntl.LOCK_EX)
        for after, what in ((1.0, lambda: fcntl.flock(other, fcntl.LOCK_UN)), (2.0, lambda: bench.banks(100, 5))):
            threading.Timer(after, lambda what=what: came.append(time.time()) or what()).start()
        assert bench.run() == 0
    assert len(came) == 2 and staged[0] > came[1]


def test_the_real_engine_s_command_and_checkouts(bench, monkeypatch, tmp_path):
    def git(folder, *args):
        return subprocess.run(['git', '-C', folder, '-c', 'user.name=t', '-c', 'user.email=t'] + list(args), check=True,
                              stdout=subprocess.PIPE, universal_newlines=True).stdout.strip()
    repos = {}
    for name, files in (('gsi', {ES.WORKER: 'echo "$@"; env\n'}), ('ttcalx', {'a.jl': ''})):
        repos[name] = os.path.join(bench.tmp, name)
        for path, text in files.items():
            os.makedirs(os.path.dirname(os.path.join(repos[name], path)), exist_ok=True)
            with open(os.path.join(repos[name], path), 'w') as f:
                f.write(text)
        if name == 'gsi':
            shutil.copytree(os.path.join(EN.HERE, 'engine_standin'), os.path.join(repos[name], ES.TEMPLATE))
        git(repos[name], 'init', '-q')
        git(repos[name], 'add', '-A')
        git(repos[name], 'commit', '-q', '-m', 'x')
    monkeypatch.setattr(ES, 'GSI_COMMIT', git(repos['gsi'], 'rev-parse', 'HEAD'))
    monkeypatch.setattr(ES, 'TTCALX_COMMIT', git(repos['ttcalx'], 'rev-parse', 'HEAD'))
    monkeypatch.setattr(EN, 'one_gpu', lambda wait_s: EN.contextlib.nullcontext(1))
    bench.sets(SB, 300)
    bench.plan((SB,), engine='gsi')
    both = ('--gsi', repos['gsi'], '--ttcalx', repos['ttcalx'])
    for applied, ignored in (((), 'known_bad_baselines, line_channels'), (('line_channels', 'realtime_flags'), 'known_bad_baselines')):
        monkeypatch.setattr(ES, 'FLAGS_APPLIED', {k: k in applied for k in ES.FLAGS_APPLIED})
        assert bench.run(*both, source=False) == REFUSED                         # it would ignore a flag without a word
        assert bench.archive('REFUSED.json')['reason'].endswith(f': {ignored}')
    monkeypatch.setattr(ES, 'FLAGS_APPLIED', {'line_channels': True, 'known_bad_baselines': True, 'realtime_flags': False})
    monkeypatch.setattr(ES, 'V_EXCLUDE_APPLIED', False)
    bench.change_plan(lambda p: p['stokes_v_without'].update(correlator_numbers=[22]))
    assert bench.run(*both, source=False) == REFUSED and 'out of Stokes V' in bench.archive('REFUSED.json')['reason']
    monkeypatch.setattr(ES, 'V_EXCLUDE_APPLIED', True)
    assert bench.run(source=False) == 1 and bench.run(*both) == 1                # no checkouts; the stand-in for a real plan
    assert bench.run(*both, source=False) == 0
    out, rec = bench.attempt()
    lines = open(os.path.join(out, 'engine.log')).read().splitlines()
    assert lines[0].split() == ['1', f'{out}/config', '41', '0', f'{out}/manifest.txt']
    env = dict(x.split('=', 1) for x in lines[1:] if '=' in x)
    assert env['GSI_ALLOWED_LUSTRE_WRITE_ROOT'] == out and env['GSI_TASKSET_CPUS'] == ','.join(map(str, sorted(os.sched_getaffinity(0))))
    assert env['PYTHONPATH'] == os.path.join(EN.HERE, 'engine_sitecustomize') and env['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID'
    assert [env[f'GIT_CONFIG_{k}'] for k in ('COUNT', 'KEY_0', 'VALUE_0', 'KEY_1', 'VALUE_1')] == [            # another user may own them
        '2', 'safe.directory', repos['gsi'], 'safe.directory', repos['ttcalx']]
    assert os.path.dirname(env['PWD']) == bench.work and not os.path.exists(env['PWD'])          # CASA's log goes with the working files
    conf = yaml.safe_load(open(f'{out}/config/pipeline.yaml'))
    assert conf['env']['ttcalx'] == repos['ttcalx'] and conf['hour_imaging']['env']['PYTHONPATH'].split(':') == [
        env['PYTHONPATH'], repos['ttcalx'] + '/python/ttcalx_imager/src']            # the safe copies and the pinned imager
    with open(os.path.join(repos['ttcalx'], 'a.jl'), 'w') as f:
        f.write('changed')
    assert bench.run(*both, source=False) == REFUSED and 'with changed files' in bench.archive('REFUSED.json')['reason']
    git(repos['ttcalx'], 'commit', '-q', '-am', 'y')
    assert bench.run(*both, source=False) == REFUSED and 'not the planned' in bench.archive('REFUSED.json')['reason']


def test_without_casacore_the_step_with_the_gate_does_not_start(bench, monkeypatch, caplog):
    """The gate opens the kept hour with it: found out before the card has worked, and not as a refusal of the hour"""
    find = EN.importlib.util.find_spec
    monkeypatch.setattr(EN.importlib.util, 'find_spec', lambda name, *a: None if name == 'casacore' else find(name, *a))
    assert bench.run('--gate') == 1 and 'has no casacore' in caplog.text
    assert not os.path.exists(os.path.join(bench.images, LST, DATE, RUN, SB))


def test_no_switch_of_the_imager_comes_from_the_shell(monkeypatch):
    """The engine's settings hold them, and the gate looks for them there"""
    monkeypatch.setenv('TTCALX_NUFFT_EXACT', '1')
    monkeypatch.setenv('TTCALX_V5', '0')
    env = EN.engine_env('/o')
    assert not [k for k in env if k.startswith('TTCALX_')] and env['PATH'] == os.environ['PATH']


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
