#!/usr/bin/env python3
"""STANDING TEST - the per-hour publish allowance and the 10-minute size rule of the per-hour chain (data-free).

Ruling R-GREGG-20261214-PERHOUR-SIZE-RULE-EXTENSION-AND-PUBLISH-ALLOWANCE-APPROVED (Gregg 2026-12-14, "Both approved"):
  (2) the per-hour 10-minute and deep steps may write under production roots, each step only once its check passes: a step
      command of runner.CHAINS['epoch'] carries the allowance key '<step>:<tier>:epoch' (cli._perhour_key), and every
      production-root guard those steps reach asks CFG.run_writes_allowed(path) - the bare paths.PRODUCTION_WRITES when the
      run has no key, else that key's roots in paths.PRODUCTION_WRITES_ALLOWED (and its exact files under paths.OPS_ROOT in
      paths.PRODUCTION_WRITES_ALLOWED_OPS_FILES). No key is entered yet: each enters in its own pull request.
  (1) the per-hour appends of new nights to the 864 published 10-minute attempts run under production's size rule; since
      R-GREGG-20261217-TENMIN-RESEARCH-9-LSTS-UNDER-ENVELOPE-SIZE-RULE the rule is per LST (search_sublst.SIZE_RULE_BY_LST:
      envelope at the 9 re-searched LSTs, production's at the others) and the chain lines read the committed mapping.
Checks:
  1. the key: exactly the chain's deep and 10-minute step commands get one (the chain's own form; free arguments such as
     --resume, --workers, --set do not change it); the 10-second tier, a whole-cell run of the same step, another stage
     list, another run label, --fresh, --parity, --injected and `run` get none; an override of runner.CHAINS never makes a
     command a chain step (the key is read from the committed chain);
  2. as committed, no key is in the allowance: a per-hour run is refused exactly as before, by the --out guard and by every
     converted guard;
  3. with a key entered (in this test only): a write is allowed only under that key's roots, never for another key, never
     for a run without a key;
  4. paths.OPS_ROOT and paths.CLV15_ROOT are never writable through the roots, even when a key names them; under OPS_ROOT
     only an exact file of PRODUCTION_WRITES_ALLOWED_OPS_FILES (never a directory, a sibling, a file below it, OPS_ROOT
     itself, data_decisions.csv or the fix ledger) - the non-member nights list's L-5 rule opens with it, the deep install
     lock is created only so (an existing one is only flocked), the 10-minute merge log is appended only so; the deep
     search's gate G3 takes the production work, attempt and archive roots only when every one is open to the key;
  5. an injected run empties both maps and the key (in the step process and at a child's config load) and refuses;
  6. --parity is unchanged: no key, so every guard keeps the bare flag; a child process gets the key only through
     config.ALLOW_KEY_ENV, which cli.main sets for a chain step and clears in every other run;
  7. the size rule: no chain line overrides the 10-minute size rule (the three per-hour steps that read it - search,
     catalog, serve of the 10-minute tier - read search_sublst.SIZE_RULE_BY_LST as committed); the mapping is ruled: a
     production-root run overrides an entry only with --ruling-for (the ID a row of the ledger; the authority recorded),
     a keyed chain step never (cli.KEYED_GATE_KEYS), and the retired tier-wide key search_sublst.SIZE_RULE is no key;
  8. the photometry content tests under the per-hour photometry key: every setting they read (parsed from their source) is
     protected, names a path or is in cli.KEYED_GATE_KEYS, and a keyed --set of each refuses with exit 2; the two left open
     cannot empty or loosen a test (PHOT_TEST_OPEN says why).
Run:  python tests/test_perhour_allowance.py [test_name ...]
"""
import argparse
import ast
import contextlib
import csv
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
from unittest import mock

os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exopipe.phase3 import cli as CLI                     # noqa: E402
from exopipe.phase3.config import CFG, ALLOW_KEY_ENV, ConfigRefusal   # noqa: E402
from exopipe.phase3.core import injected, runner          # noqa: E402

RULING = 'R-GREGG-20261214-PERHOUR-SIZE-RULE-EXTENSION-AND-PUBLISH-ALLOWANCE-APPROVED'
ITEM = '10h_2026-12-12'
SCRATCH = os.environ.get('EXOPIPE3_TEST_SCRATCH') or tempfile.gettempdir()
# the in-scope chain steps (deep and 10-minute tiers) and the key each must carry, in chain order
WANT_KEYS = ['masters:deep:epoch', 'flow:deep:epoch', 'masters:deep:epoch', 'search:deep:epoch', 'photometry:deep:epoch',
             'catalog:deep:epoch', 'forced:deep:epoch', 'frames:sublst:epoch', 'flow:sublst:epoch', 'frames:sublst:epoch',
             'search:sublst:epoch', 'catalog:sublst:epoch', 'pages:deep:epoch', 'serve:deep:epoch', 'pages:sublst:epoch',
             'serve:sublst:epoch']


def parser_of(name):
    mod = importlib.import_module(f'exopipe.phase3.steps.{name}')
    sp = argparse.ArgumentParser(prog=f'exopipe3 {name}')
    mod.add_arguments(sp)
    CLI._common(sp, mod)
    return sp


def key_of(argv):
    """cli._perhour_key of one command line, parsed as cli.main parses it."""
    name, rest = argv[0], list(argv[1:])
    sp = parser_of(name)
    tail = []
    if name == 'run' and '--' in rest:
        i = rest.index('--')
        rest, tail = rest[:i], rest[i + 1:]
    args = sp.parse_args(rest)
    args.step_argv = tail
    return CLI._perhour_key(name, sp, args)


def backfill_key_of(argv):
    """cli._backfill_key of one command line, parsed as cli.main parses it."""
    name, rest = argv[0], list(argv[1:])
    sp = parser_of(name)
    args = sp.parse_args(rest)
    args.step_argv = []
    return CLI._backfill_key(name, sp, args)


def chain_commands(item=ITEM):
    return [[x.replace('{item}', item) for x in runner._subst_vars(a)] for a in runner.chain_steps('epoch')]


@contextlib.contextmanager
def allowance(roots=None, ops_files=None, key=None, committed=False):
    """The allowance maps and the run's key set for the block (the committed values restored after). The maps start from
    the committed entries that are not per-hour keys (the mechanics tested do not depend on which per-hour keys are
    entered), or, with ``committed``, from the committed maps as they are."""
    p = CFG.paths
    saved = (p.PRODUCTION_WRITES, p.PRODUCTION_WRITES_ALLOWED, p.PRODUCTION_WRITES_ALLOWED_OPS_FILES, CFG.allow_key,
             os.environ.get(ALLOW_KEY_ENV))
    try:
        assert p.PRODUCTION_WRITES is False
        keep = (lambda m: dict(m)) if committed else (lambda m: {k: v for k, v in m.items() if not k.endswith(':epoch')})
        p.PRODUCTION_WRITES_ALLOWED = dict(keep(saved[1]), **(roots or {}))
        p.PRODUCTION_WRITES_ALLOWED_OPS_FILES = dict(keep(saved[2]), **(ops_files or {}))
        CLI._set_allow_key(CFG, key)
        yield
    finally:
        p.PRODUCTION_WRITES, p.PRODUCTION_WRITES_ALLOWED, p.PRODUCTION_WRITES_ALLOWED_OPS_FILES, CFG.allow_key = saved[:4]
        if saved[4] is None:
            os.environ.pop(ALLOW_KEY_ENV, None)
        else:
            os.environ[ALLOW_KEY_ENV] = saved[4]


def refuses(fn, *a, **kw):
    """The refusal text of fn(*a, **kw) (a Refusal / RuntimeError raised, or a reason string returned), else None."""
    from exopipe.phase3.core.record import Refusal
    try:
        r = fn(*a, **kw)
    except (Refusal, RuntimeError) as e:
        return str(e)
    return r if isinstance(r, str) and r else None


# ---- the guards of the per-hour 10-minute and deep steps, each as fn(path) -> refusal text or None -------------------------

def g_out(path):                          # cli.main's --out guard, with the run's key as main passes it
    return CLI._guard_out(path, CFG.allow_key or 'search')


def g_frames_sublst(path):                # frames --tier sublst (lib/frames/tier_sublst.refuse_production_writes)
    from exopipe.phase3.lib.frames import tier_sublst as FT
    return refuses(FT.refuse_production_writes, [path])


def g_search_sublst(path):                # search --tier sublst --out (lib/search/tier_sublst.production_guard)
    from exopipe.phase3.lib.search import tier_sublst as ST
    return refuses(ST.production_guard, path, (CFG.paths.SUBLST_ROOT,), False)


def g_flow_lock(path):                    # flow: a GPU lock file that does not exist (lib/flow/steps_common._lock_creatable)
    from exopipe.phase3.lib.flow import steps_common as FC
    p = os.path.join(path, '.perhour_allowance_test_no_such.lock')
    assert not os.path.exists(p)
    return None if FC._lock_creatable(p) else 'refused'


def g_serve_register(path):               # serve G23 (lib/serve/register.guard; versions._guard calls it)
    from exopipe.phase3.lib.serve import register
    return refuses(register.guard, path, 'test')


def g_deep_inplace(path):                 # masters deep admit-prep / admit (lib/masters/deep_inplace.refuse_production_write)
    from exopipe.phase3.lib.masters import deep_inplace as IP
    return refuses(IP.refuse_production_write, path, 'test')


def g_search_deep(path):                  # search --tier deep gate G3 (lib/search/deep_step.gate_g3), its --out alone
    from exopipe.phase3.lib.search import deep_step as DS
    c = CFG
    keep = (c.search_run.PRODUCTION_WORK_ROOT, c.search_run.PRODUCTION_ATTEMPT_ROOT, c.paths.PHASE3_ARCHIVE_ROOT,
            c.archive.SEARCH_QUARANTINE_RECORDS_DIR)
    try:                                  # the search's own production roots: here the probed path, so only --out decides; the
        c.search_run.PRODUCTION_WORK_ROOT = c.search_run.PRODUCTION_ATTEMPT_ROOT = path          # archive and the records of
        c.paths.PHASE3_ARCHIVE_ROOT = os.path.join(path, 'archive')      # its quarantine beside it (an --out is never in them)
        c.archive.SEARCH_QUARANTINE_RECORDS_DIR = os.path.join(path, 'records', 'round')
        from exopipe.phase3.core.record import Refusal
        try:
            mode = DS.gate_g3(path)
        except Refusal as e:
            return str(e)
        assert mode == ('scratch' if DS.production_tree(path) is None and not CFG.paths.PRODUCTION_WRITES else 'production')
        return None
    finally:
        c.search_run.PRODUCTION_WORK_ROOT, c.search_run.PRODUCTION_ATTEMPT_ROOT, c.paths.PHASE3_ARCHIVE_ROOT, \
            c.archive.SEARCH_QUARANTINE_RECORDS_DIR = keep


def g_flow_admit(path):                   # flow --tier deep --stages admit: its flow directory (lib/flow/steps_deep)
    from exopipe.phase3.lib.flow import steps_deep as FD
    return refuses(FD.refuse_admit_flow_dir, 'test', path)


def g_gate_backfill(path):               # search --tier sublst --stages gate-backfill --gate-backfill-write (gate G3)
    from exopipe.phase3.lib.search import tier_sublst as ST
    return ST.gate_backfill_write_refusal(path)


def g_catalog_grouping(path):            # catalog --tier sublst --incremental: its grouping directory (lib/catalog/
    from exopipe.phase3.lib.catalog import incremental_sublst as CI      # incremental_sublst.grouping_write_refusal)
    return refuses(CI.grouping_write_refusal, path, CFG)


def g_catalog_heavy_lock(path):          # the catalog's heavy-stage lock that does not exist (lib/catalog/tier_sublst.
    from exopipe.phase3.lib.catalog import tier_sublst as CT             # heavy_lock_refusal)
    return refuses(CT.heavy_lock_refusal, os.path.join(path, 'no_such_sublst_heavy.lock'))


def g_phot_stage(path):                  # photometry --tier deep: its stage root, outside --out (lib/photometry/
    from exopipe.phase3.lib.photometry import steps_deep as PD           # steps_deep.stage_write_refusal)
    return refuses(PD.stage_write_refusal, path)


GUARDS = [g_out, g_frames_sublst, g_search_sublst, g_flow_lock, g_serve_register, g_deep_inplace, g_search_deep, g_flow_admit,
          g_gate_backfill, g_catalog_grouping, g_catalog_heavy_lock, g_phot_stage]
CAT = 'catalog:sublst:epoch'
PHOT = 'photometry:deep:epoch'
PHOT_ROOT = '/fast/gh/main/phase3/deep_forced/Run_P3S5'   # photometry.OUT_ROOT['deep'] / the chain's deep run
HEAVY_LOCK = '/fast/gh/main/phase3/sublst_heavy.lock'      # catalog tier_sublst Ctx.lock of a production night pass
# the guards of the deep admission's writes (masters admit-prep / admit, flow admit, build-stats,
# provisional-identity; the --out guard)
DEEP_GUARDS = [g_out, g_flow_lock, g_deep_inplace, g_flow_admit]


# ---- 1. the key ----------------------------------------------------------------------------------------------------------

def test_the_key_names_exactly_the_chain_steps():
    got = [k for k in (key_of(a) for a in chain_commands()) if k]
    assert got == WANT_KEYS, got
    for a in chain_commands():
        tier = a[a.index('--tier') + 1] if '--tier' in a else 'deep'
        k = key_of(a)
        if a[0] == 'archive' or tier == 'snapshot':
            assert k is None, (a, k)                        # the archive push keeps its class keys; no 10-second key
        else:
            assert k == f'{a[0]}:{tier}:epoch', (a, k)
            # free arguments change nothing
            assert key_of(a + ['--resume', '--workers', '3', '--cores', 'none', '--dry-run', '--set', 'runner.POLL_S=5',
                               '--out', '/x/y', '--work', '/x/w']) == k, a
            # the same step in another mode: no key
            assert key_of(a + ['--fresh']) is None, a
            assert key_of(a + ['--parity', '--out', '/x/y']) is None, a
            assert key_of(a + ['--injected', '--out', '/x/y']) is None, a
            i = a.index('--epochs')
            assert key_of(a[:i] + a[i + 2:]) is None, a      # no --epochs: not a per-hour run
            assert key_of(a[:i] + ['--epochs', '11h_2026-12-12'] + a[i + 2:]) == k, a   # any item
    # whole-cell (non-epoch) runs, other stage lists, other run labels, the 10-second tier: none
    for a in (['search', '--tier', 'sublst', '--cells', '10h_41MHz'], ['search', '--tier', 'sublst', '--lsts', '10h'],
              ['search', '--tier', 'sublst', '--epochs', ITEM, '--stages', 'publish'],
              ['search', '--tier', 'sublst', '--epochs', ITEM, '--from', 'publish'],
              ['search', '--tier', 'sublst', '--epochs', ITEM, '--scopes', '41MHz'],
              ['masters', '--tier', 'deep', '--stages', 'build', '--epochs', ITEM],
              ['masters', '--tier', 'deep', '--stages', 'admit-prep,admit', '--epochs', ITEM],
              ['frames', '--tier', 'sublst', '--stages', 'tree', '--epochs', ITEM],
              ['frames', '--tier', 'sublst', '--epochs', ITEM],
              ['catalog', '--tier', 'sublst', '--epochs', ITEM],
              ['photometry', '--tier', 'deep', '--run', 'P3S4', '--parent-dir', 'pass', '--epochs', ITEM],
              ['search', '--tier', 'snapshot', '--epochs', ITEM], ['frames', '--tier', 'snapshot', '--epochs', ITEM],
              ['run', 'submit', '--chain', 'epoch', '--items', ITEM]):
        assert key_of(a) is None, a


def test_a_deep_search_narrowed_to_some_of_the_hours_units_keeps_its_key():
    """A redo of the hour's refused deep units (cli.PERHOUR_NARROWING_ARGS): --cells / --scopes / --exclude-cells / --stokes
    on the deep search keep 'search:deep:epoch', since under --epochs they only narrow the item's LST's cells; any other
    change, and the same selection on the 10-minute tier (where --cells adds units), has no key."""
    base = ['search', '--tier', 'deep', '--epochs', ITEM]
    assert key_of(base) == 'search:deep:epoch'
    for extra in (['--cells', '10h_Full'], ['--cells', '10h_Full', '--stokes', 'I'], ['--stokes', 'V'],
                  ['--scopes', '41MHz'], ['--exclude-cells', '10h_Blue'], ['--cells', '10h_Full,10h_41MHz', '--cores', 'none']):
        assert key_of(base + extra) == 'search:deep:epoch', extra
    for extra in (['--cells', '10h_Full', '--fresh'], ['--cells', '10h_Full', '--parity', '--out', '/x/y'],
                  ['--lsts', '10h'], ['--cells', '10h_Full', '--stages', 'publish']):
        assert key_of(base + extra) is None, extra
    assert key_of(['search', '--tier', 'deep', '--cells', '10h_Full', '--stokes', 'I']) is None      # no --epochs
    # the plan under --epochs: a cell of another LST selects nothing; the item's LST's cells only narrow
    from exopipe.phase3.lib.search import deep_step as DS
    sp = parser_of('search')
    plan = lambda extra: [(i.cell, i.stokes) for i in DS.plan_items(sp.parse_args(base[1:] + extra), ['detect'])]
    whole = plan([])
    assert whole and all(c.startswith('10h_') for c, _s in whole), whole[:4]
    for extra in (['--cells', '10h_Full'], ['--cells', '10h_Full', '--stokes', 'I'], ['--scopes', '41MHz'],
                  ['--exclude-cells', '10h_Blue'], ['--cells', '11h_Full,10h_Red']):
        got = plan(extra)
        assert got and set(got) < set(whole), (extra, got)
    assert plan(['--cells', '11h_Full']) == []
    for extra in (['--cells', '10h_41MHz'], ['--scopes', '41MHz']):
        assert key_of(['search', '--tier', 'sublst', '--epochs', ITEM] + extra) is None, extra
    # no other step of the chain keeps its key under a unit selection
    n = 0
    for a in chain_commands():
        tier = a[a.index('--tier') + 1] if '--tier' in a else 'deep'
        if (a[0], tier) == ('search', 'deep') or key_of(a) is None:
            continue
        for extra in (['--cells', '10h_Full'], ['--stokes', 'I'], ['--scopes', 'Full'], ['--exclude-cells', '10h_Blue']):
            try:
                k = key_of(a + extra)
            except SystemExit:
                continue                                       # the step has no such argument
            n += 1
            assert k is None, (a, extra, k)
    assert n, 'no other keyed chain step takes a unit selection: the check checked nothing'

def test_an_override_of_the_chain_never_makes_a_command_a_chain_step():
    """cli.main reads the key before it applies --set / --config: a run that overrides runner.CHAINS gets the committed
    chain's answer (here: the --fresh search is no chain step, whatever the override says)."""
    argv = ['search', '--tier', 'sublst', '--epochs', ITEM, '--fresh', '--dry-run',
            '--set', "runner.CHAINS[epoch]=['search --tier sublst --epochs {item} --fresh']"]
    assert key_of(argv) is None
    code = ('import sys; from exopipe.phase3 import cli; from exopipe.phase3.config import CFG\n'
            'import exopipe.phase3.steps.search as S\n'
            'S.run = lambda args, run: print("KEY", repr(CFG.allow_key), repr(CFG.runner.CHAINS["epoch"][0])) or 0\n'
            f'sys.exit(cli.main({argv!r} + ["--cores", "none"]))\n')
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=300,
                       cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       env=dict(os.environ, NUMPY_MADVISE_HUGEPAGE='0'))
    line = [x for x in r.stdout.splitlines() if x.startswith('KEY')]
    assert line and line[0].startswith('KEY None') and '--fresh' in line[0], (r.returncode, r.stdout[-800:], r.stderr[-800:])


# the settings the photometry content tests read that are in cli.KEYED_GATE_KEYS (PR #267), each with a value that would empty
# or loosen a test
PHOT_TEST_GATES = {
    'photometry_measure.T4_FRAMES': '0', 'photometry_measure.T4_ROWS_PER_FRAME': '0', 'photometry_measure.N4_TARGETS': '0',
    'photometry_measure.N4_FRAMES': '0', 'photometry_measure.SHARDS[deep]': '0', 'photometry_frames.FL2_EXISTENCE_ROWS': '0',
    'photometry_measure.MIN_ELEVATION_DEG': "{'deep': {'I': 89.0, 'V': 89.0}}",
    'photometry_measure.ELEVATION_FUNCTION[deep]': 'formula',
    'photometry_frames.FL4_DIGEST_CELLS': '0', 'photometry_frames.FL5_THERMNOI_ROWS': '0',
    'photometry_frames.FRAMES_FILE': 'x.csv', 'photometry_frames.STAGED_FRAMES_FILE': 'x.csv',
    'photometry_frames.STAGE_LIST_FILE': 'x.txt', 'photometry_frames.REFUSED_RE': '^never$',
    'photometry.SNAPSHOT_BANDS': "('18MHz', 'Full')", 'photometry_campaign.STAGE1_DIR_FMT': 'x_{generation}',
    'photometry_evaluate.EVAL_DIR': "{'sb': 'x_{tag}', 'wb': 'y_{tag}'}", 'fitting.RADIO_SNR_FLOOR': '1.0e+9',
    'instrument.SUBBAND_BANDS': "{'Red': (), 'Green': (), 'Blue': ()}",
    # the site file's own hosts (none without one) stay in: an override that omits one refuses for that instead
    'site.NODE_LOCAL_ROOTS': repr(dict(CFG.site.NODE_LOCAL_ROOTS, x=('y',))),
    'site.SCRATCH_ROOT': repr(dict(CFG.site.SCRATCH_ROOT, x='y'))}
# the settings they read that stay open under a key: why none of them can empty or loosen a test
PHOT_TEST_OPEN = {
    'instrument.SUBBAND_FREQ_HZ': 'core/exclusions.py: the subband names a do-not-delete row may carry, which no photometry '
                                  'test asks; an exclusion row is matched by its own text and instrument.SUBBAND_BANDS',
    'photometry_evaluate.CONTENT_TEST_PROCS': 'how many processes recompute an evaluation, not what they compare'}
# two the step hands to the tests instead (lib/photometry/steps_deep.py): the shard count and the engine's refusal lines
PHOT_TEST_HANDED = ('photometry_measure.SHARDS', 'photometry_frames.REFUSED_RE')


def photometry_test_settings(sources=('lib/photometry/tests.py', 'core/exclusions.py')):
    """{'<section>.<KEY>': 'protected' | 'path' | 'gate' | 'open'} of every configuration key the photometry content tests read:
    parsed from the source, `<section>.<KEY>` through any chain (CFG.x.KEY, _cfg().x.KEY) or a local name of the section."""
    sections = CFG._sections
    assert not [x for x in sections if hasattr(sections[x], 'T')]
    keys, loose = set(PHOT_TEST_HANDED), []
    for src in sources:
        tree = ast.parse(open(os.path.join(os.path.dirname(CLI.__file__), src)).read())
        for top in tree.body:                               # a function, a class, or a module statement: its own local names
            local = {}
            for n in ast.walk(top):
                if isinstance(n, ast.Assign):               # x = c.section, or x, y = c.section, c.section
                    for t in n.targets:
                        pair = zip(t.elts, n.value.elts) if isinstance(t, ast.Tuple) and isinstance(n.value, ast.Tuple) \
                            else [(t, n.value)]
                        for a, v in pair:
                            if isinstance(a, ast.Name) and isinstance(v, ast.Attribute) and v.attr in sections:
                                local.setdefault(a.id, set()).add(v.attr)
                if isinstance(n, ast.Call) and getattr(n.func, 'id', '') == 'getattr':
                    loose.append('getattr, line %d of %s' % (n.lineno, src))
            for n in ast.walk(top):
                if not (isinstance(n, ast.Attribute) and n.attr.isupper() and isinstance(n.ctx, ast.Load)) or n.attr == 'T':
                    continue                                # .T is an array's transpose; no section has a key of that name
                b = n.value
                sec = {b.attr} if isinstance(b, ast.Attribute) else local.get(getattr(b, 'id', None), set())
                hit = {'%s.%s' % (x, n.attr) for x in sec if x in sections and hasattr(sections[x], n.attr)}
                if not hit:
                    loose.append(getattr(b, 'id', '?') + '.' + n.attr)
                keys |= hit
    assert loose == ['TC.TIER_RE'], loose                    # a constant of lib/photometry/tests_cutouts.py, no setting
    keys = {i for k in keys for i in (CFG.derived(k).inputs if CFG.derived(k) else (k,))}    # a computed setting: its inputs
    how = {}
    for k in keys:
        sec, name = k.split('.')
        # 'gate' first: with a site file the site settings of KEYED_GATE_KEYS name paths too
        how[k] = ('protected' if CFG.protected(k) else 'gate' if k in CLI.KEYED_GATE_KEYS
                  else 'path' if sec == 'paths' or CLI._names_a_path(getattr(sections[sec], name)) else 'open')
    return how


def test_every_setting_the_photometry_content_tests_read_is_closed_under_the_key():
    """PR #267 (a production key must not allow a run whose content test measures nothing): every configuration key the
    photometry content tests read is protected in every run, names a path, or is in cli.KEYED_GATE_KEYS; the ones left open are
    the two of PHOT_TEST_OPEN. A content test that reads a new setting fails here until the setting is placed."""
    how = photometry_test_settings()
    assert {k for k, v in how.items() if v == 'open'} == set(PHOT_TEST_OPEN), sorted(k for k, v in how.items() if v == 'open')
    assert {k for k, v in how.items() if v == 'gate'} == {k.split('[')[0] for k in PHOT_TEST_GATES}, how
    assert how['photometry_measure.PB_FLOOR'] == how['paths.DATA_DECISIONS'] == 'protected', how
    assert how['paths.COADD_SB_ROOT'] == 'path' and len(how) > 60, (len(how), how)


def test_a_keyed_run_never_repoints_a_path():
    """cli.main: a run holding an allowance key refuses a --set / --config override that re-points a path (any paths.* key,
    any value naming a path - the cell tree into the generation root the key also opens, the install lock to a private one;
    PR #237 review) with exit 2 before the step runs; a plain override passes; the same overrides pass for a command form
    without the key. The step is stubbed; every --out is scratch."""
    out = os.path.join(SCRATCH, 'perhour_allowance_repoint_out')
    admit = [a for a in chain_commands() if a[0] == 'masters' and 'admit' in a][0]
    backfill = ['masters', '--tier', 'deep', '--stages', 'build-stats', '--cells', '10h_Red']
    nokey = backfill + ['--fresh']
    common = ['--out', out, '--cores', 'none', '--dry-run']

    def run(argv, ledger=None):
        code = ('import sys; from exopipe.phase3 import cli; from exopipe.phase3.config import CFG\n'
                'import exopipe.phase3.steps.masters as S, exopipe.phase3.steps.search as T\n'
                'import exopipe.phase3.steps.catalog as K, exopipe.phase3.steps.pages as G\n'
                'import exopipe.phase3.steps.photometry as P\n'
                'S.run = T.run = K.run = G.run = P.run = lambda args, run: print("RAN", repr(CFG.allow_key)) or 0\n'
                + (f'CFG.paths.FIX_LEDGER = {ledger!r}\n' if ledger else '')    # a scratch ledger (CI has no clv15)
                + f'sys.exit(cli.main({argv!r}))\n')
        env = dict(os.environ, NUMPY_MADVISE_HUGEPAGE='0')
        env.pop(ALLOW_KEY_ENV, None)
        r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=300, env=env,
                           cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        return r.returncode, r.stdout + r.stderr
    assert key_of(admit) == 'masters:deep:epoch' and backfill_key_of(backfill) == 'masters:deep:build-stats'
    assert backfill_key_of(nokey) is None and key_of(nokey) is None
    repoint = (['--set', f'paths.COADD_SB_ROOT={CFG.masters.DEEP_GEN_ROOT}'],
               ['--set', f'catalog.INSTALL_LOCK={CFG.paths.COADD_SB_ROOT}/x.lock'])
    for form in (admit, backfill):
        for s in repoint:
            rc, txt = run(form + common + s)
            assert rc == 2 and 're-point a path' in txt and 'RAN' not in txt, (form, s, rc, txt[-600:])
        rc, txt = run(form + common + ['--set', 'runner.POLL_S=5'])
        assert rc == 0 and 'RAN' in txt, (form, rc, txt[-600:])
    for s in repoint:
        rc, txt = run(nokey + common + s)
        assert 're-point a path' not in txt and 'RAN None' in txt, (s, rc, txt[-600:])
    # the keys that choose where a run writes without naming a path (cli.KEYED_LOCATION_KEYS; PR #239 review: --set
    # search_sublst.ARM=BI kept the gate-backfill key and re-pointed its write into search_BI)
    gbf = ['search', '--tier', 'sublst', '--stages', 'gate-backfill', '--gate-backfill-write', '--cells', '10h_18MHz_I']
    assert backfill_key_of(gbf) == 'search:sublst:gate-backfill'
    for s in (['--set', 'search_sublst.ARM=BI'], ['--set', 'search_sublst.PUBLISH_SUBDIR=search_BI_retired_20260928_intable'],
              ['--set', 'search_sublst.RUN_LABEL=SLST{hh}BI'], ['--set', 'search.RUN_LABEL=P3S4']):
        rc, txt = run(gbf + common + s)
        assert rc == 2 and 're-point a path' in txt and 'RAN' not in txt, (s, rc, txt[-600:])
    rid = 'R-GREGG-20261214-PERHOUR-SIZE-RULE-EXTENSION-AND-PUBLISH-ALLOWANCE-APPROVED'
    os.makedirs(out, exist_ok=True)
    led = os.path.join(out, 'fix_ledger.csv')                  # the ruling's row only: the chain's --ruling-for, data-free
    with open(led, 'w', newline='') as f:
        f.write(f'date,fix_id,files,description,authorized_by,status\r\n2026-12-14T21:00Z,{rid},,test only,,done\r\n')
    rc, txt = run(gbf + common + ['--set', 'search_sublst.MIN_EPOCHS=4', '--ruling-for', f'search_sublst.MIN_EPOCHS={rid}'],
                  ledger=led)
    assert rc == 0 and "RAN 'search:sublst:gate-backfill'" in txt, (rc, txt[-600:])   # another search_sublst key: allowed
    rc, txt = run(gbf + common + ['--set', 'search_sublst.SIZE_RULE_BY_LST[10h]=envelope', '--ruling-for',
                                  f'search_sublst.SIZE_RULE_BY_LST={rid}'], ledger=led)
    assert rc == 2 and 'weaken a gate' in txt and 'RAN' not in txt, (rc, txt[-600:])   # the size rule of an LST: never keyed
    rc, txt = run(gbf[:-3] + ['--cells', '10h_18MHz_I'] + common + ['--set', 'search_sublst.ARM=BI'])   # no --gate-backfill-write
    assert 're-point a path' not in txt and 'RAN None' in txt, (rc, txt[-600:])                          # no key: not refused
    # PR #260 review: the frozen 10-minute rebuild's key with another arm, 19h name or label (another catalog directory
    # under the catalog root its key opens) refuses before the step; a plain catalog override keeps the key and runs
    reb = ['catalog', '--tier', 'sublst', '--stages', 'build,buildv', '--lsts', '10h']
    assert backfill_key_of(reb) == 'catalog:sublst:rebuild'
    for s in (['--set', 'catalog_sublst.ARM=A'], ['--set', 'catalog_sublst.SFX_19H_LEGACY=False'],
              ['--set', 'catalog_sublst.LABEL=SLST{hh}BI']):
        rc, txt = run(reb + common + s)
        assert rc == 2 and 're-point a path' in txt and 'RAN' not in txt, (s, rc, txt[-600:])
    rc, txt = run(reb + common + ['--set', 'catalog_sublst.PERTIE_SHARDS=5'])
    assert rc == 0 and "RAN 'catalog:sublst:rebuild'" in txt, (rc, txt[-600:])
    # the switch's all-nights rebuild key (preflight..veto): the search it reads is the committed one - pointing it at
    # the research search refuses (the switch promotes the research cells into the committed search first)
    alln = ['catalog', '--tier', 'sublst', '--stages', ALLNIGHTS_STAGES, '--lsts', '13h']
    assert backfill_key_of(alln) == 'catalog:sublst:allnights'
    for s in (['--set', 'catalog_sublst.SEARCH_DIR=/lustre/gh/main/tenmin_research_20261217/search_{arm}'],
              ['--set', 'catalog_sublst.CAT_ROOT=/data07/gh/phase3/sublst_catalogs_v2'],
              ['--set', 'catalog_sublst.ARM=A'], ['--set', 'catalog_sublst.SFX_19H_LEGACY=False']):
        rc, txt = run(alln + common + s)
        assert rc == 2 and 're-point a path' in txt and 'RAN' not in txt, (s, rc, txt[-600:])
    rc, txt = run(alln + common + ['--set', 'catalog_sublst.PERTIE_SHARDS=5', '--set', 'catalog_fitpos.NPROC[sublst]=5'])
    assert rc == 0 and "RAN 'catalog:sublst:allnights'" in txt, (rc, txt[-600:])
    tf = ['catalog', '--tier', 'sublst', '--stages', 'tablefilter', '--lsts', '10h']   # its table filter: the same
    assert backfill_key_of(tf) == 'catalog:sublst:tablefilter'
    rc, txt = run(tf + common + ['--set', 'catalog_sublst.ARM=A'])
    assert rc == 2 and 're-point a path' in txt and 'RAN' not in txt, (rc, txt[-600:])
    rc, txt = run(tf + common)
    assert rc == 0 and "RAN 'catalog:sublst:tablefilter'" in txt, (rc, txt[-600:])
    # the sub-LST pages' re-place key: the cumulative run's name (its coalescing slot; one entry of the dict) and the
    # frozen code tree refuse before the step; the page run's name (the placed run is named after it) is protected; a
    # plain override runs
    rep = ['pages', '--tier', 'sublst', '--sublst-catalog-frozen', '--lsts', '10h']
    assert backfill_key_of(rep) == 'pages:sublst:replace'
    for s in (['--set', 'pages_sublst.CODE_TREE=/x/frozen_tree'], ['--set', 'serve.RUN_NAME[sublst]=Run_SLST10B']):
        rc, txt = run(rep + common + s)
        assert rc == 2 and 're-point a path' in txt and 'RAN' not in txt, (s, rc, txt[-600:])
    rc, txt = run(rep + common + ['--set', 'pages.RUN_DIR[sublst]=Run_SLST11B'])
    assert rc == 2 and 'PROTECTED' in txt and 'RAN' not in txt, (rc, txt[-600:])
    rc, txt = run(rep + common + ['--set', 'runner.POLL_S=5'])
    assert rc == 0 and "RAN 'pages:sublst:replace'" in txt, (rc, txt[-600:])
    # PR-3 review: a keyed run never weakens a gate it was checked under or narrows what it places
    # (cli.KEYED_GATE_KEYS), without naming a path
    for s in (['--set', "pages_sublst.NIGHT_ALL_NIGHTS_FILES=('rejected.csv',)"],
              ['--set', "pages.PAGE_SETS[sublst]=('I_sb', 'I_wb')"], ['--set', 'pages_sublst.FRESH_RUN_DIR=False'],
              ['--set', 'pages_sublst.WIPE_CANDIDATES=False']):
        rc, txt = run(rep + common + s)
        assert rc == 2 and 'weaken a gate' in txt and 'RAN' not in txt, (s, rc, txt[-600:])
    rc, txt = run(rep[:-3] + ['--lsts', '10h'] + common + ['--set', 'pages_sublst.FRESH_RUN_DIR=False'])   # no key
    assert 'weaken a gate' not in txt and 'RAN None' in txt, (rc, txt[-600:])
    rc, txt = run(rep[:-3] + ['--lsts', '10h'] + common + ['--set', 'serve.RUN_NAME[sublst]=Run_SLST10B'])   # no key
    assert 're-point a path' not in txt and 'RAN None' in txt, (rc, txt[-600:])
    # the per-hour pages of a night: the same, and the earlier page runs it carries from (NIGHT_BASE_RUNS, a value
    # without '/'), the view's reference-tie table name (NIGHT_TIE) and the night directory never re-pointed
    night = ['pages', '--tier', 'sublst', '--epochs', ITEM]
    assert key_of(night) == 'pages:sublst:epoch'
    for s in (['--set', 'pages_sublst.NIGHT_BASE_RUNS=x'], ['--set', 'pages_sublst.NIGHT_TIE=x.csv'],
              ['--set', 'pages_sublst.NIGHT_DIR=/x/{lst}_{arm}/{night}'], ['--set', 'pages_sublst.CODE_TREE=/x/t'],
              ['--set', 'pages_sublst.NIGHT_OUT=/x/night_out']):
        rc, txt = run(night + common + s)
        assert rc == 2 and 're-point a path' in txt and 'RAN' not in txt, (s, rc, txt[-600:])
    # PR #264 review: the stages and index sets a keyed run runs, the stage-record chain and the staging space gate
    for s in (['--set', 'pages_sublst.WIPE_CANDIDATES=False'], ['--set', "pages.PAGE_SETS[sublst]=('I_sb',)"],
              ['--set', "pages.STAGES[sublst]=('prep', 'place')"], ['--set', 'pages.SUBLST_INDEX_ORDER=()'],
              ['--set', 'pages.REQUIRE_STAGE_RECORDS=False'], ['--set', 'pages_sublst.STAGING_MIN_FREE_BYTES=0'],
              ['--set', 'pages_sublst.STAGING_EST_BYTES=1'], ['--set', 'pages_sublst.STAGING_BLOCK_EST_BYTES=0'],
              ['--set', 'pages_sublst.STAGING_MASTER_EST_BYTES=0']):
        rc, txt = run(night + common + s)
        assert rc == 2 and 'weaken a gate' in txt and 'RAN' not in txt, (s, rc, txt[-600:])
    rc, txt = run(night + common + ['--set', 'runner.POLL_S=5'])
    assert rc == 0 and "RAN 'pages:sublst:epoch'" in txt, (rc, txt[-600:])
    rc, txt = run(night + ['--lsts', '10h'] + common + ['--set', 'pages_sublst.NIGHT_BASE_RUNS=x'])   # no key
    assert 're-point a path' not in txt and 'RAN None' in txt, (rc, txt[-600:])
    assert set(CLI.KEYED_LOCATION_KEYS) == {'search_sublst.ARM', 'search_sublst.PUBLISH_SUBDIR', 'search_sublst.RUN_LABEL',
                                            'search.RUN_LABEL', 'catalog_sublst.ARM', 'catalog_sublst.SFX_19H_LEGACY',
                                            'catalog_sublst.LABEL', 'serve.RUN_NAME', 'pages_sublst.CODE_TREE',
                                            'pages_sublst.NIGHT_BASE_RUNS', 'pages_sublst.NIGHT_TIE',
                                            'pages_sublst.NIGHT_OUT',
                                            'serve.SUBLST_BUILD_SUFFIX', 'serve.COALESCE_SLOT_DIR',
                                            'serve.SUBLST_LST_RUN', 'serve.SUBLST_LST_RUN_GLOB',
                                            'photometry_frames.SRC_RUN_DIR'}
    assert set(CLI.KEYED_GATE_KEYS) == {'pages_sublst.NIGHT_ALL_NIGHTS_FILES', 'pages_sublst.CODE_PINNED',
                                        'pages_sublst.SHARD_FAILURE', 'pages_sublst.FRESH_RUN_DIR',
                                        'pages_sublst.WIPE_CANDIDATES', 'pages.PAGE_SETS', 'pages.STAGES',
                                        'pages.SUBLST_INDEX_ORDER', 'pages.REQUIRE_STAGE_RECORDS',
                                        'pages_sublst.STAGING_MIN_FREE_BYTES', 'pages_sublst.STAGING_EST_BYTES',
                                        'pages_sublst.STAGING_BLOCK_EST_BYTES', 'pages_sublst.STAGING_MASTER_EST_BYTES',
                                        'search.STAGES', 'search_sublst.STAGES', 'search_fit.ON',
                                        'photometry.EPOCH_STAGES', 'search_sublst.SIZE_RULE_BY_LST',
                                        'catalog_sublst.AUDIT_RULINGS', 'catalog_sublst.AUDIT_APPROVED_REMOVALS'
                                        } | {k.split('[')[0] for k in PHOT_TEST_GATES}
    # PR #289 review: a keyed search never publishes without its fit or its content tests - the stage lists and the fit
    # switch refuse under the rebase key and the per-hour deep and 10-minute search keys; another override keeps the key
    rb = ['search', '--tier', 'deep', '--rebase-adopted', '--cells', '23h_Red']
    deep = [a for a in chain_commands() if a[:3] == ['search', '--tier', 'deep']][0]
    sub = [a for a in chain_commands() if a[:3] == ['search', '--tier', 'sublst']][0]
    assert (backfill_key_of(rb), key_of(deep), key_of(sub)) == ('search:deep:rebase', 'search:deep:epoch', 'search:sublst:epoch')
    for form in (rb, deep, sub):
        for s in (['--set', "search.STAGES=('preflight', 'detect', 'publish')"],
                  ['--set', "search_sublst.STAGES=('preflight', 'detect', 'publish')"], ['--set', 'search_fit.ON=False']):
            rc, txt = run(form + common + s, ledger=led)        # the 10-minute step's --ruling-for: the scratch ledger
            assert rc == 2 and 'weaken a gate' in txt and 'RAN' not in txt, (form, s, rc, txt[-600:])
        rc, txt = run(form + common + ['--set', 'runner.POLL_S=5'], ledger=led)
        assert rc == 0 and 'RAN' in txt and 'RAN None' not in txt, (form, rc, txt[-600:])
    # PR #267: the per-hour deep photometry never runs fewer stages than its set (until 2026-12-22 the first override kept the
    # key and ended with exit 0 without measuring); the same override without the key is a plain override
    phot = [a for a in chain_commands() if a[:3] == ['photometry', '--tier', 'deep']][0]
    assert key_of(phot) == PHOT
    narrow = (['--set', "photometry.EPOCH_STAGES[deep]=('frames', 'stage')"],
              ['--set', "photometry.EPOCH_STAGES={'deep': ('measure',), 'snapshot': ('measure',), 'sublst': ()}"])
    for s in narrow:
        rc, txt = run(phot + common + s)
        assert rc == 2 and 'weaken a gate' in txt and 'RAN' not in txt, (s, rc, txt[-600:])
        rc, txt = run(phot + ['--stages', 'frames'] + common + s)   # no key
        assert 'weaken a gate' not in txt and 'RAN None' in txt, (s, rc, txt[-600:])
    rc, txt = run(phot + common + ['--set', 'runner.POLL_S=5'])
    assert rc == 0 and "RAN 'photometry:deep:epoch'" in txt, (rc, txt[-600:])
    # PR #267: nor does it measure another run's frames: the run directory's name inside a published attempt names no path
    s = ['--set', 'photometry_frames.SRC_RUN_DIR=Run_{label}_old']
    rc, txt = run(phot + common + s)
    assert rc == 2 and 're-point a path' in txt and 'photometry_frames.SRC_RUN_DIR' in txt and 'RAN' not in txt, (rc, txt[-600:])
    rc, txt = run(phot + ['--stages', 'frames'] + common + s)       # no key
    assert 're-point a path' not in txt and 'RAN None' in txt, (rc, txt[-600:])
    # PR #267: nor does it empty or loosen its content tests: a --set of each setting they read refuses with exit 2 under the
    # key (without it, all of them together are plain overrides), as do the settings that are protected in every run and the
    # ones that name a path; an override FILE refuses alike
    for k, v in PHOT_TEST_GATES.items():
        rc, txt = run(phot + common + ['--set', f'{k}={v}'])
        why = 're-point a path' if k.startswith('site.') and getattr(CFG.site, k[5:]) else 'weaken a gate'  # with a site file
        assert rc == 2 and why in txt and k in txt and 'RAN' not in txt, (k, rc, txt[-600:])
    rc, txt = run(phot + ['--stages', 'frames'] + common + [x for k, v in PHOT_TEST_GATES.items() for x in ('--set', f'{k}={v}')])
    assert 'weaken a gate' not in txt and 'RAN None' in txt, (rc, txt[-600:])
    os.makedirs(SCRATCH, exist_ok=True)
    over = os.path.join(SCRATCH, 'photometry_test_gates.txt')
    with open(over, 'w') as f:
        f.write('photometry_measure.T4_FRAMES = 0\n')
    rc, txt = run(phot + common + ['--config', over])
    assert rc == 2 and 'weaken a gate' in txt and 'photometry_measure.T4_FRAMES' in txt and 'RAN' not in txt, (rc, txt[-600:])
    how = photometry_test_settings()
    for k in sorted(how):
        if how[k] in ('protected', 'path'):
            sec, name = k.split('.')
            v = 0 if how[k] == 'protected' else () if isinstance(getattr(getattr(CFG, sec), name), tuple) else '/x/y'
            rc, txt = run(phot + common + ['--set', f'{k}={v}'])
            assert rc == 2 and ('is PROTECTED' if how[k] == 'protected' else 're-point a path') in txt and 'RAN' not in txt, (
                k, how[k], rc, txt[-600:])
    # --out: a keyed run's records go where the chain's step writes them (its default) or into scratch, never into another
    # directory of the roots its key opens (here the cell tree)
    for form in (admit, backfill):
        rc, txt = run(form + ['--out', CFG.paths.COADD_SB_ROOT, '--cores', 'none', '--dry-run'])
        assert rc == 2 and "is not the step's own" in txt and 'RAN' not in txt, (form, rc, txt[-600:])


# ---- 2.-4. the guards ----------------------------------------------------------------------------------------------------

def _paths():
    sub = os.path.join(CFG.paths.SUBLST_ROOT, 'search_B', '10h_41MHz_I')
    tra = os.path.join(CFG.paths.TRANSIENTS_ROOT, 'sublst_nights', '10h_B', '2026-12-12')
    return sub, tra


def test_as_committed_only_the_entered_keys_open():
    """The per-hour keys entered so far, each after its scratch check (2026-12-14: frames, flow and search of the 10-minute
    tier; the deep admission's masters and flow keys, with the build-statistics backfill key; the 10-minute gate-population
    backfill key; 2026-12-17: the per-hour 10-minute catalog key catalog:sublst:epoch, and the sub-LST pages' re-place
    key, not yet their per-hour key, which follows the catalog's; the per-hour deep photometry key, checked on 2026-12-22;
    the peel measurements before the email, 2026-12-23),
    open only their own roots (and frames its one OPS file); every other key, and a run with none, is refused
    everywhere."""
    from exopipe.phase3.config import shared
    from exopipe.phase3.lib.masters import tier_sublst as MT
    entered = {k: v for k, v in CFG.paths.PRODUCTION_WRITES_ALLOWED.items() if k.endswith(':epoch')}
    cache = '/fast/gh/main/phase3/pb_window_cache'          # the stacker's PB window cache (lib/masters/pb_apply.py)
    deep = (CFG.paths.COADD_SB_ROOT, CFG.masters.DEEP_GEN_ROOT)
    assert entered == {'masters:deep:epoch': deep, 'flow:deep:epoch': deep,
                       'frames:sublst:epoch': (CFG.paths.SUBLST_ROOT, cache),
                       'flow:sublst:epoch': (CFG.paths.SUBLST_ROOT,),
                       'search:sublst:epoch': (CFG.paths.SUBLST_ROOT,),
                       CAT: (os.path.join(CFG.paths.TRANSIENTS_ROOT, 'sublst_nights'),
                             os.path.join(CFG.paths.TRANSIENTS_ROOT, 'grouping_sublst'), HEAVY_LOCK),
                       'pages:sublst:epoch': pages_roots() + (night_out(),),
                       # after the pass over all nights: a new night's forced fluxes, pages and served version
                       'forced:deep:epoch': (shared.DEEP_WORK, shared.DEEP_WRITER_LOCK),
                       'pages:deep:epoch': (shared.DEEP_WORK, shared.DEEP_WRITER_LOCK),
                       'serve:deep:epoch': (CFG.paths.TRANSIENTS_ROOT, shared.DEEP_VERSIONS, shared.DEEP_WRITER_LOCK,
                                            CFG.serve.TWO_PORT_DIR),
                       'search:deep:epoch': (os.path.dirname(CFG.search_run.COLLECT_ROOT), CFG.search_run.PRODUCTION_WORK_ROOT,
                                             CFG.search_run.PRODUCTION_ATTEMPT_ROOT, CFG.paths.PHASE3_ARCHIVE_ROOT,
                                             os.path.join(CFG.archive.RECORDS_ROOT, 'frame_quarantine')),
                       PHOT: (PHOT_ROOT,), 'peelqa:epoch': (CFG.paths.PEEL_QA_ROOT,)}, entered
    assert CFG.paths.PRODUCTION_WRITES_ALLOWED.get('masters:deep:build-stats') == deep
    assert CFG.paths.PRODUCTION_WRITES_ALLOWED.get('masters:deep:provisional-identity') == deep
    assert CFG.paths.PRODUCTION_WRITES_ALLOWED.get('pages:sublst:replace') == pages_roots()
    assert CFG.paths.PRODUCTION_WRITES_ALLOWED.get('search:sublst:gate-backfill') == (
        os.path.join(CFG.paths.SUBLST_ROOT, CFG.search_sublst.PUBLISH_SUBDIR.format(arm=CFG.search_sublst.ARM)),)
    assert CFG.search_sublst.ARM == 'B' and CFG.search_sublst.PUBLISH_SUBDIR == 'search_{arm}'
    chain_logs = tuple(os.path.join(CFG.paths.OPS_ROOT, f'sublst_catalog_chain_{x}.log')
                       for x in [f'{h:02d}h_B' for h in range(24) if h != 19] + ['B'])   # the frozen-state rebuild's
    assert CFG.paths.PRODUCTION_WRITES_ALLOWED_OPS_FILES == {
        'frames:sublst:epoch': (MT.nonmember_file(),), 'catalog:sublst:rebuild': chain_logs,
        'catalog:sublst:tablefilter': chain_logs}
    assert CFG.paths.PRODUCTION_WRITES_ALLOWED.get('catalog:sublst:rebuild') == (
        CFG.catalog_sublst.CAT_ROOT, os.path.join(os.path.dirname(CFG.catalog_sublst.CAT_ROOT), 'sublst_heavy.lock'))
    assert CFG.paths.PRODUCTION_WRITES_ALLOWED.get('catalog:sublst:tablefilter') == (
        CFG.catalog_sublst.CAT_ROOT, os.path.join(os.path.dirname(CFG.catalog_sublst.CAT_ROOT), 'sublst_heavy.lock'))
    assert 'paths.PRODUCTION_WRITES_ALLOWED_OPS_FILES' in __import__('exopipe.phase3.config.shared', fromlist=['x']).PROTECTED
    sub, tra = _paths()
    tenmin = {'frames:sublst:epoch', 'flow:sublst:epoch', 'search:sublst:epoch', 'search:sublst:gate-backfill'}
    admit = {'masters:deep:epoch', 'flow:deep:epoch', 'masters:deep:build-stats', 'masters:deep:provisional-identity'}
    cells = [os.path.join(CFG.paths.COADD_SB_ROOT, '10h_41MHz', d) for d in ('admit/flow', 'subtracted', 'coadd_final',
                                                                             'coadd_provisional')]
    gen = os.path.join(CFG.masters.DEEP_GEN_ROOT, '_records')
    pages = {'pages:sublst:replace', 'pages:sublst:epoch'}  # the re-place and the per-hour pages: the same roots
    placed = os.path.join(CFG.paths.TRANSIENTS_ROOT, 'Run_SLST10B')
    # serve:deep:epoch opens the served-run root itself, as serve:deep:switch does: test_the_added_nights_keys
    for key in [None] + sorted((set(WANT_KEYS) | pages) - {'serve:deep:epoch'}) + ['masters:deep:build-stats', 'masters:deep:provisional-identity',
                                                          'search:sublst:gate-backfill']:
        with allowance(key=key, committed=True):
            assert CFG.run_writes_allowed(sub) == (key in tenmin) and CFG.run_writes_allowed(tra) == (key == CAT), key
            for p in (placed, pages_roots()[-1], os.path.join(CFG.pages.PRODUCTION_OUT['sublst'], 'Run_SLST10B')):
                assert CFG.run_writes_allowed(p) == (key in pages), (key, p)
            in_night_out = os.path.join(night_out(), 'Run_SLST10B')
            assert CFG.run_writes_allowed(in_night_out) == (key == 'pages:sublst:epoch'), key
            assert (g_serve_register(placed) is None) == (key in pages), key
            grp = os.path.join(CFG.paths.TRANSIENTS_ROOT, 'grouping_sublst', '.night_items.lock')
            assert CFG.run_writes_allowed(grp) == CFG.run_writes_allowed(HEAVY_LOCK) == (key == CAT), key
            ep = os.path.join(PHOT_ROOT, 'epoch_' + ITEM)
            assert CFG.run_writes_allowed(ep) == (g_out(ep) is None) == (key == PHOT), key
            for p in (CFG.photometry.OUT_ROOT['deep'], os.path.join(CFG.photometry.OUT_ROOT['deep'], 'run3'),
                      os.path.join(CFG.photometry.OUT_ROOT['deep'], 'stage'), PHOT_ROOT + 'x',
                      os.path.join(CFG.photometry.OUT_ROOT['deep'], 'Run_P3S4', 'epoch_' + ITEM),
                      '/fast/gh/main/phase3/Run_P3S5', os.path.join(CFG.paths.TRANSIENTS_ROOT, 'Run_P3S5')):
                assert not CFG.run_writes_allowed(p), (key, p)
            for p in (os.path.join(CFG.paths.TRANSIENTS_ROOT, 'Run_SLSTB'), HEAVY_LOCK + '.x',
                      os.path.join(CFG.catalog_sublst.CAT_ROOT, 'catalog_10h_B'),     # the frozen all-nights state
                      os.path.join(CFG.paths.TRANSIENTS_ROOT, 'sublst_nights_x')):
                assert not CFG.run_writes_allowed(p), (key, p)
            assert CFG.run_writes_allowed(MT.nonmember_file()) == (key == 'frames:sublst:epoch'), key
            assert CFG.run_writes_allowed(os.path.join(cache, 'x.npy')) == (key == 'frames:sublst:epoch'), key
            assert CFG.run_writes_allowed(gen) == (key in admit), key
            for g in GUARDS:
                assert (g(sub) is None) == (key in tenmin), (key, g.__name__, sub)
                assert (g(tra) is None) == (key == CAT), (key, g.__name__, tra)
            for p in cells:
                assert CFG.run_writes_allowed(p) == (key in admit), (key, p)
                for g in DEEP_GUARDS:
                    assert (g(p) is None) == (key in admit), (key, g.__name__, p)
    # the gate-backfill key opens search_B alone: never another arm's tree, a retired tree or the frame trees (PR #239 review)
    with allowance(key='search:sublst:gate-backfill', committed=True):
        for d in ('search_BI/10h_41MHz_I', 'search_A/10h_41MHz_I', 'search_BI_retired_20260928_intable/10h_41MHz_I',
                  'search_Bx/10h_41MHz_I', '10h/10h_2026-12-12'):
            assert not CFG.run_writes_allowed(os.path.join(CFG.paths.SUBLST_ROOT, d)), d


def test_the_added_nights_keys():
    """The three per-hour steps after the deep catalog, as committed: the forced fluxes and the pages of an added night open the
    deep run's work directory and its writer lock alone; the serve opens also the versions, the served-run root and the two-port
    registry. None opens the unconverted run, the 10-minute catalogs' frozen state or a Master."""
    from exopipe.phase3.config import shared
    W, V, T = shared.DEEP_WORK, shared.DEEP_VERSIONS, CFG.paths.TRANSIENTS_ROOT
    both = [W, f'{W}/_nights/10h/2026-12-12/night_catflux.csv', f'{W}/_per_hour/pages/Run_P3S5', shared.DEEP_WRITER_LOCK]
    serve = [f'{V}/20270101T000000Z', f'{T}/_records/serve', f'{T}/review_hub/registry.json', f'{CFG.serve.TWO_PORT_DIR}/registry.json']
    never = ['/fast/gh/main/phase3/Run_P3S5', os.path.join(CFG.catalog_sublst.CAT_ROOT, 'catalog_10h_B'), PHOT_ROOT, V + 'x',
             os.path.join(CFG.paths.COADD_SB_ROOT, '10h_41MHz')]
    for key in ('forced:deep:epoch', 'pages:deep:epoch', 'serve:deep:epoch'):
        assert key in WANT_KEYS
        with allowance(key=key, committed=True):
            assert all(CFG.run_writes_allowed(p) for p in both), key
            assert {CFG.run_writes_allowed(p) for p in serve} == {key == 'serve:deep:epoch'}, key
            assert not any(CFG.run_writes_allowed(p) for p in never), key


def pages_roots():
    """The paths the sub-LST pages write, as the step derives them: --out (pages.PRODUCTION_OUT['sublst']), each
    placed run Run_SLST<hh>B (pages.RUN_DIR) and its versions root in the place target's directory
    (paths.TRANSIENTS_ROOT), and the cumulative run's coalescing slot (lib/serve/coalesce.slot_for of
    serve.RUN_NAME['sublst'])."""
    from exopipe.phase3.lib.serve import coalesce
    tra = CFG.paths.TRANSIENTS_ROOT
    runs = [os.path.join(tra, CFG.pages.RUN_DIR['sublst'].format(hh=f'{h:02d}')) for h in range(24)]
    return ((CFG.pages.PRODUCTION_OUT['sublst'],) + tuple(r + x for r in runs for x in ('', '.versions'))
            + (coalesce.slot_for(os.path.join(tra, CFG.serve.RUN_NAME['sublst'])).d,))


def night_out():
    """pages_sublst.NIGHT_OUT as the step derives it (lib/pages/tier_sublst.night_root): the pages of a night's page
    runs and staged catalog views, on the placed runs' file system (Fix A)."""
    return CFG.pages_sublst.NIGHT_OUT.format(transients_root=CFG.paths.TRANSIENTS_ROOT)


def test_the_sublst_pages_keys():
    """The sub-LST pages: the per-hour chain's `pages --tier sublst --epochs <item>` has the key
    'pages:sublst:epoch', and cli.PERHOUR_BACKFILLS `pages --tier sublst --sublst-catalog-frozen` over any --lsts,
    with the free arguments, the key 'pages:sublst:replace' (the one-time re-place from the frozen catalogs); another
    code tree (--legacy-root), stage list, place target, catalog directory or night directory, a set selection (--sets,
    --stokes: cli.BACKFILL_FIXED_ARGS; PR-3 review), --cells, --epochs, --parity or an injection does not. The
    re-place key opens exactly the paths the run writes: --out, each Run_SLST<hh>B and its versions root, the
    cumulative run's coalescing slot - never the cumulative run, its versions, the night or grouping directories, the
    transients root, a writer lock or a temporary pointer beside a run (switch writes it under the
    guard of the run itself). The per-hour key is entered after 'catalog:sublst:epoch', the chain step it reads, with
    the same roots (config shared._PAGES_SUBLST_ROOTS): the same stages and place, plus (Fix A of
    DECISION-20261218-PERHOUR-PAGES-HARDLINK-STAGING-PLACE-BY-INDEX-SUPERSESSION) pages_sublst.NIGHT_OUT, where a
    night's page runs and staged catalog views are written on the placed runs' file system; the re-place never writes
    it. The
    recovery form `pages --tier sublst --epochs newest` (F2) has the chain step's key: no new opening."""
    k = 'pages:sublst:replace'
    base = ['pages', '--tier', 'sublst', '--sublst-catalog-frozen']
    assert key_of(['pages', '--tier', 'sublst', '--epochs', ITEM]) == 'pages:sublst:epoch'
    assert 'pages:sublst:epoch' in WANT_KEYS
    # THE RECOVERY FORM (F2): `pages --tier sublst --epochs newest` is the chain line's shape, so its key is the chain
    # step's (no new opening); with another argument it has none
    assert key_of(['pages', '--tier', 'sublst', '--epochs', 'newest']) == 'pages:sublst:epoch'
    for a in (['--lsts', '10h'], ['--sublst-night-dir', '/x/n'], ['--sublst-base-runs', '/x/b'],
              ['--sublst-place-target', '/x/t']):
        assert key_of(['pages', '--tier', 'sublst', '--epochs', 'newest'] + a) is None, a
    for extra in (['--lsts', '10h'], ['--lsts', '00h,01h'], ['--lsts', '19h', '--out', '/x/y', '--dry-run'],
                  ['--lsts', '10h', '--set', 'runner.POLL_S=5', '--cores', 'none', '--resume']):
        assert backfill_key_of(base + extra) == k, extra
        assert key_of(base + extra) is None, extra                       # not a per-hour chain step
    for a in (base[:-1] + ['--lsts', '10h'], base + ['--lsts', '10h', '--legacy-root', 'ops=/x/exopipe_ops'],
              base + ['--lsts', '10h', '--stages', 'place'], base + ['--lsts', '10h', '--sublst-place-target', '/x/t'],
              base + ['--lsts', '10h', '--sublst-catalog-dir', '/x/c'], base + ['--sublst-night-dir', '/x/n'],
              base + ['--lsts', '10h', '--sublst-base-runs', '/x/b'], base + ['--epochs', ITEM],
              base + ['--parity', '--out', '/x/y'], base + ['--injected', '--out', '/x/y'],
              base + ['--lsts', '10h', '--stokes', 'I'], base + ['--lsts', '10h', '--stokes', 'I,V'],
              base + ['--lsts', '10h', '--sets', 'I_sb'], base + ['--lsts', '10h', '--cells', '10h_Red'],
              ['pages', '--tier', 'deep', '--sublst-catalog-frozen']):
        assert backfill_key_of(a) is None, a
    assert CLI.BACKFILL_FIXED_ARGS['pages:sublst:replace'] == ('cells', 'stokes')
    # the other backfills keep their unit selection free
    assert backfill_key_of(['catalog', '--tier', 'sublst', '--stages', 'tablefilter', '--lsts', '10h']) \
        == 'catalog:sublst:tablefilter'
    assert k not in WANT_KEYS and all(backfill_key_of(a) is None for a in chain_commands())
    tra = '/data07/gh/phase3/transients'                  # the literal paths, as entered
    want = (('/fast/gh/main/phase3/sublst_pages',)
            + tuple(f'{tra}/Run_SLST{h:02d}B{x}' for h in range(24) for x in ('', '.versions'))
            + (f'{tra}/Run_SLSTB.versions/.coalesce',))
    assert pages_roots() == want and len(want) == 50
    from exopipe.phase3.config import shared
    allowed = CFG.paths.PRODUCTION_WRITES_ALLOWED
    assert allowed.get(k) == shared._PAGES_SUBLST_ROOTS == want
    assert allowed.get('pages:sublst:epoch') == want + (f'{tra}/_sublst_pages_night',) == want + (night_out(),)
    assert 'pages:sublst:epoch' not in CFG.paths.PRODUCTION_WRITES_ALLOWED_OPS_FILES
    assert k not in CFG.paths.PRODUCTION_WRITES_ALLOWED_OPS_FILES
    for key, roots in ((k, None), ('pages:sublst:epoch', None)):           # both as committed
        with allowance(roots=roots, key=key, committed=True):
            for p in ('/fast/gh/main/phase3/sublst_pages/Run_SLST10B/candidates/x.png',
                      '/fast/gh/main/phase3/sublst_pages/_night/10h/catalog', f'{tra}/Run_SLST00B',
                      f'{tra}/Run_SLST23B/x', f'{tra}/Run_SLST19B.versions/20261217T000000Z-1/Run_SLST19B/x',
                      f'{tra}/Run_SLST10B.versions/.lock', f'{tra}/Run_SLSTB.versions/.coalesce/REQUESTED'):
                assert CFG.run_writes_allowed(p), (key, p)
            for p in (tra, f'{tra}/Run_SLSTB', f'{tra}/Run_SLSTB.versions', f'{tra}/Run_SLSTB.versions/x',
                      f'{tra}/Run_SLSTB.versions/.coalescex', f'{tra}/Run_SLST24B', f'{tra}/Run_SLST10BI',
                      f'{tra}/Run_SLST10B.versionsX', f'{tra}/.Run_SLST10B.versions.writer.lock',
                      f'{tra}/.Run_SLST10B.pointer.123', f'{tra}/sublst_nights/10h_B', f'{tra}/grouping_sublst',
                      f'{tra}/Run_P3S5', '/fast/gh/main/phase3/sublst_pages_x', '/fast/gh/main/phase3/sublst_catalogs',
                      CFG.paths.SUBLST_ROOT, os.path.join(CFG.paths.OPS_ROOT, 'sublst_cumulative.log')):
                assert not CFG.run_writes_allowed(p), (key, p)
            for p in (f'{tra}/_sublst_pages_night/Run_SLST10B/loo_masters/x.fits',
                      f'{tra}/_sublst_pages_night/_night/10h/catalog'):
                assert CFG.run_writes_allowed(p) == (key == 'pages:sublst:epoch'), (key, p)
            assert not CFG.run_writes_allowed(f'{tra}/_sublst_pages_nightx'), key
            assert g_out('/fast/gh/main/phase3/sublst_pages') is None and g_out(tra), key   # --out: the default only


def test_the_cell_record_backfill_keys():
    """cli.PERHOUR_BACKFILLS: `masters --tier deep --stages build-stats` (or provisional-identity) over any cell selection,
    with the free arguments, has the key 'masters:deep:<stage>'; --fresh (which replaces a record), another tree, another
    stage list, --epochs, --parity or an injection does not. The key is no chain step's."""
    for stage, other in (('build-stats', 'provisional-identity'), ('provisional-identity', 'build-stats')):
        k = f'masters:deep:{stage}'
        base = ['masters', '--tier', 'deep', '--stages', stage]
        assert backfill_key_of(base) == k
        for extra in (['--cells', '10h_*'], ['--lsts', '10h,11h'], ['--cells', '10h_Red', '--scopes', 'Red'],
                      ['--exclude-cells', '10h_Blue'], ['--out', '/x/y', '--work', '/x/w', '--resume', '--dry-run'],
                      ['--set', 'runner.POLL_S=5', '--cores', 'none']):
            assert backfill_key_of(base + extra) == k, extra
            assert key_of(base + extra) is None, extra                       # not a per-hour chain step
        for a in (base + ['--fresh'], base + ['--deep-installed-root', '/x/coadd_sb'],
                  ['masters', '--tier', 'deep', '--stages', f'{stage},admit-prep'],
                  ['masters', '--tier', 'deep', '--stages', f'{other},{stage}'],
                  ['masters', '--tier', 'deep', '--stages', 'admit-prep'], ['masters', '--tier', 'deep'],
                  base + ['--epochs', ITEM], base + ['--parity', '--out', '/x/y'], base + ['--injected', '--out', '/x/y'],
                  ['masters', '--tier', 'sublst'],
                  ['flow', '--tier', 'deep', '--stages', 'admit']):
            assert backfill_key_of(a) is None, a
        assert k not in WANT_KEYS and all(backfill_key_of(a) is None for a in chain_commands())


def test_the_tenmin_gate_backfill_key():
    """cli.PERHOUR_BACKFILLS: `search --tier sublst --stages gate-backfill --gate-backfill-write` over any cell selection, with
    the free arguments, has the key 'search:sublst:gate-backfill'; the report-only form (no --gate-backfill-write, which
    writes nothing under a production root), another arm, another stage list, --epochs, --parity or an injection does not.
    The key is no chain step's. A --set of the arm or the publish subdirectory keeps the form but is refused before the step
    (test_a_keyed_run_never_repoints_a_path), and the key's root is search_B alone (test_as_committed_only_the_entered_keys_open)."""
    k = 'search:sublst:gate-backfill'
    base = ['search', '--tier', 'sublst', '--stages', 'gate-backfill', '--gate-backfill-write']
    assert backfill_key_of(base) == k
    for extra in (['--cells', '10h_41MHz_I'], ['--lsts', '00h,01h'], ['--cells', '10h_*', '--workers', '4'],
                  ['--out', '/x/y', '--resume', '--dry-run'], ['--set', 'runner.POLL_S=5', '--cores', 'none']):
        assert backfill_key_of(base + extra) == k, extra
        assert key_of(base + extra) is None, extra                       # not a per-hour chain step
    for a in (base[:-1], base[:-1] + ['--cells', '10h_41MHz_I'], base + ['--sublst-arm', 'A'],
              base + ['--sublst-arm', 'B'],                              # an explicit arm is another form (no key)
              ['search', '--tier', 'sublst', '--stages', 'gate-backfill,preflight', '--gate-backfill-write'],
              base + ['--epochs', ITEM], base + ['--parity', '--out', '/x/y'], base + ['--injected', '--out', '/x/y'],
              ['search', '--tier', 'deep', '--stages', 'gate-backfill', '--gate-backfill-write'],
              ['search', '--tier', 'sublst', '--cells', '10h_41MHz_I']):
        assert backfill_key_of(a) is None, a
    assert k not in WANT_KEYS and all(backfill_key_of(a) is None for a in chain_commands())
    assert backfill_key_of(['masters', '--tier', 'deep', '--stages', 'build-stats']) == 'masters:deep:build-stats'


def test_the_tenmin_frozen_rebuild_key():
    """cli.PERHOUR_BACKFILLS: `catalog --tier sublst --stages build,buildv` over any --lsts, with the free arguments,
    has the key 'catalog:sublst:rebuild' (the one-time rebuild of the frozen 10-minute state's builds, FIRST_RUN step 4
    of lib/catalog/incremental_sublst); another stage list, a named grouping directory or arm, --epochs, --parity, an
    injection or the deep tier does not. The key is no chain step's; it opens the catalog root, the heavy lock and
    each LST's production chain log alone."""
    k = 'catalog:sublst:rebuild'
    base = ['catalog', '--tier', 'sublst', '--stages', 'build,buildv']
    assert backfill_key_of(base) == k
    for extra in (['--lsts', '10h'], ['--lsts', '10h', '--out', '/x/catalog_10h_B'],
                  ['--lsts', '19h', '--cores', 'none'],
                  ['--lsts', '00h', '--set', 'catalog_sublst.PERTIE_SHARDS=5', '--ruling-for', 'x.Y=R-1', '--resume']):
        assert backfill_key_of(base + extra) == k, extra
        assert key_of(base + extra) is None, extra                       # not a per-hour chain step
    for a in (['catalog', '--tier', 'sublst', '--stages', 'build'],
              ['catalog', '--tier', 'sublst', '--stages', 'group'],
              ['catalog', '--tier', 'sublst', '--stages', 'build,buildv,view'], base + ['--sublst-grouping', '/x/g'],
              base + ['--sublst-arm', 'B'], base + ['--epochs', ITEM], base + ['--parity', '--out', '/x/y'],
              base + ['--injected', '--out', '/x/y'],
              ['catalog', '--tier', 'sublst', '--incremental', '--epochs', ITEM],
              ['catalog', '--tier', 'deep', '--stages', 'build,buildv']):
        assert backfill_key_of(a) is None, a
    assert k not in WANT_KEYS and all(backfill_key_of(a) is None for a in chain_commands())
    lock = '/fast/gh/main/phase3/sublst_heavy.lock'
    assert CFG.paths.PRODUCTION_WRITES_ALLOWED.get(k) == (CFG.catalog_sublst.CAT_ROOT, lock)
    with allowance(key=k, committed=True):
        assert CFG.run_writes_allowed(os.path.join(CFG.catalog_sublst.CAT_ROOT, 'catalog_10h_B', 'x')) \
            and CFG.run_writes_allowed(lock)
        for p in (os.path.join(CFG.paths.TRANSIENTS_ROOT, 'grouping_sublst', 'x'), lock + '.x', CFG.paths.SUBLST_ROOT,
                  os.path.join(CFG.paths.TRANSIENTS_ROOT, 'Run_SLSTB'), os.path.join(CFG.paths.OPS_ROOT, 'x')):
            assert not CFG.run_writes_allowed(p), p
        # its exact ops files: each LST's production chain log (19h's suffix is 'B'), nothing else under OPS_ROOT
        ops = CFG.paths.OPS_ROOT
        logs = [os.path.join(ops, f'sublst_catalog_chain_{x}.log') for x in ('00h_B', '10h_B', '18h_B', '20h_B', 'B')]
        assert len(CFG.paths.PRODUCTION_WRITES_ALLOWED_OPS_FILES[k]) == 24
        assert all(CFG.run_writes_allowed(p) for p in logs), logs
        for p in ('sublst_catalog_chain_19h_B.log', 'sublst_catalog_chain_10h_BI.log', 'sublst_catalog_chain_A.log',
                  'sublst_parentcheck_10h.txt', 'sublst_nonmember_nights.txt', 'sublst_heavy.lock'):
            assert not CFG.run_writes_allowed(os.path.join(ops, p)), p
        # the run's guard (lib/catalog/tier_sublst.chain_log_refusal): a production pass refuses a chain log its key
        # does not name; a non-production pass (chain log under <out>/_side) never refuses
        from exopipe.phase3.lib.catalog import tier_sublst as T
        ctx = types.SimpleNamespace(prod=True, cfg=CFG, chain_log=logs[1])
        assert T.chain_log_refusal(ctx) is None
        ctx.chain_log = os.path.join(ops, 'sublst_catalog_chain_10h_BI.log')
        assert 'sublst_catalog_chain_10h_BI.log' in (T.chain_log_refusal(ctx) or '')
        ctx.prod = False
        assert T.chain_log_refusal(ctx) is None
    with allowance(key='search:sublst:epoch', committed=True):
        ctx = types.SimpleNamespace(prod=True, cfg=CFG, chain_log=logs[1])
        assert T.chain_log_refusal(ctx) and not CFG.run_writes_allowed(logs[1])


def test_the_tenmin_frozen_tablefilter_key():
    """cli.PERHOUR_BACKFILLS: `catalog --tier sublst --stages tablefilter` over any --lsts, with the free arguments, has
    the key 'catalog:sublst:tablefilter' (the existing table-filter stage on the rebuilt frozen 10-minute state, whose
    table_filter.csv and table_inputs.csv the v2 page re-place reads); any other stage list, --epochs or the deep tier
    does not. It opens the rebuild's roots and exact chain logs, nothing else."""
    k = 'catalog:sublst:tablefilter'
    base = ['catalog', '--tier', 'sublst', '--stages', 'tablefilter']
    for extra in ([], ['--lsts', '10h'], ['--lsts', '19h', '--out', '/x/catalog_B', '--cores', 'none'],
                  ['--lsts', '00h', '--set', 'catalog_sublst.PERTIE_SHARDS=5', '--ruling-for', 'x.Y=R-1', '--resume']):
        assert backfill_key_of(base + extra) == k, extra
        assert key_of(base + extra) is None, extra
    for a in (['catalog', '--tier', 'sublst', '--stages', 'tablefilter,record'],
              ['catalog', '--tier', 'sublst', '--stages', 'build,buildv,tablefilter'],
              base + ['--sublst-grouping', '/x/g'], base + ['--sublst-arm', 'B'], base + ['--epochs', ITEM],
              base + ['--parity', '--out', '/x/y'], base + ['--injected', '--out', '/x/y'],
              ['catalog', '--tier', 'deep', '--stages', 'tablefilter']):
        assert backfill_key_of(a) is None, a
    assert k not in WANT_KEYS and all(backfill_key_of(a) is None for a in chain_commands())
    assert CFG.paths.PRODUCTION_WRITES_ALLOWED.get(k) == CFG.paths.PRODUCTION_WRITES_ALLOWED['catalog:sublst:rebuild']
    assert CFG.paths.PRODUCTION_WRITES_ALLOWED_OPS_FILES[k] \
        == CFG.paths.PRODUCTION_WRITES_ALLOWED_OPS_FILES['catalog:sublst:rebuild']
    lock = '/fast/gh/main/phase3/sublst_heavy.lock'
    with allowance(key=k, committed=True):
        assert CFG.run_writes_allowed(os.path.join(CFG.catalog_sublst.CAT_ROOT, 'catalog_10h_B', 'table_filter.csv'))
        assert CFG.run_writes_allowed(lock)
        assert CFG.run_writes_allowed(os.path.join(CFG.paths.OPS_ROOT, 'sublst_catalog_chain_10h_B.log'))
        for p in (os.path.join(CFG.paths.TRANSIENTS_ROOT, 'grouping_sublst', 'x'), CFG.paths.SUBLST_ROOT,
                  os.path.join(CFG.paths.TRANSIENTS_ROOT, 'Run_SLST10B'), os.path.join(CFG.paths.OPS_ROOT, 'x')):
            assert not CFG.run_writes_allowed(p), p


ALLNIGHTS_STAGES = 'preflight,merge,tier-rules,tie-pulsars,conform,fitpos,select,tie,veto'
# the roots and exact ops files the switch's all-nights key will enter with (config/shared.py, the planned keys' map;
# docs/specs/tenmin_switch.md): the catalog root, the heavy lock, the window tie's scratch default; each LST's chain log
# and parents-check file
ALLNIGHTS_ROOTS = ('/fast/gh/main/phase3/sublst_catalogs', '/fast/gh/main/phase3/sublst_heavy.lock',
                   '/fast/gh/main/phase3/sublst_pertie_scratch')
ALLNIGHTS_OPS = tuple(f'/lustre/gh/main/exopipe_ops/sublst_catalog_chain_{x}.log'
                      for x in [f'{h:02d}h_B' for h in range(24) if h != 19] + ['B']) \
    + tuple(f'/lustre/gh/main/exopipe_ops/sublst_parentcheck_{h:02d}h.txt' for h in range(24))


def test_the_tenmin_place_key():
    """cli.PERHOUR_BACKFILLS: `catalog --tier sublst --stages place` over any --lsts, with --place-staged and --place-control
    free, has the key 'catalog:sublst:place' (the 10-minute switch puts a staged build in production's place, runbook step
    5); a cell or scope selection, another stage with it, a night pass, --epochs, --parity, an injection or another tier does
    not. Not entered. Under its root it opens the catalog root and nothing else, and its journal is under that root."""
    from exopipe.phase3.lib.catalog import place_staged as P
    k = P.ALLOW_KEY
    assert k == 'catalog:sublst:place' and CLI.BACKFILL_KEY_FREE_ARGS[k] == ('place_staged', 'place_control')
    base = ['catalog', '--tier', 'sublst', '--stages', 'place']
    for extra in ([], ['--lsts', '13h', '--place-staged', '/x/catalog_13h_B'],
                  ['--lsts', '19h', '--place-staged', '/x/catalog_B', '--place-control', '/y/catalog_20h_B=/x/catalog_20h_B', '--cores', 'none']):
        assert backfill_key_of(base + extra) == k and key_of(base + extra) is None, extra
    for a in (base[:-1] + ['place,veto'], base[:-1] + [ALLNIGHTS_STAGES], base[:3], base + ['--cells', '13h_18MHz_I'],
              base + ['--stokes', 'V'], base + ['--sublst-night', '2026-12-12', '--sublst-frozen-from', '/x/c'],
              base + ['--sublst-arm', 'B'], base + ['--sublst-noise-from', '/x/c'], base + ['--epochs', ITEM],
              base + ['--parity', '--out', '/x/y'], base + ['--injected', '--out', '/x/y'],
              ['catalog', '--tier', 'deep', '--stages', 'place']):
        assert backfill_key_of(a) != k, a
    assert k not in WANT_KEYS and k not in CFG.paths.PRODUCTION_WRITES_ALLOWED \
        and k not in CFG.paths.PRODUCTION_WRITES_ALLOWED_OPS_FILES
    root = CFG.catalog_sublst.CAT_ROOT
    with allowance(roots={k: (root,)}, key=k):
        assert CFG.run_writes_allowed(P.layout('13h')['J']) and CFG.run_writes_allowed(os.path.join(root, 'state_B', 'x'))
        for p in (CFG.paths.SUBLST_ROOT, os.path.join(CFG.paths.TRANSIENTS_ROOT, 'Run_SLST13B'), ALLNIGHTS_ROOTS[1],
                  P.layout('13h')['old'], os.path.join(CFG.paths.OPS_ROOT, 'x')):
            assert not CFG.run_writes_allowed(p), p


def test_the_tenmin_allnights_key():
    """cli.PERHOUR_BACKFILLS: `catalog --tier sublst --stages preflight,...,veto` (the stages named exactly) over any
    --lsts, with the free arguments, has the key 'catalog:sublst:allnights' (the 10-minute switch's all-nights rebuild,
    FIRST_RUN step 1, in place); --until veto, another stage list, a night pass, an arm, --epochs, --parity, an injection
    or the deep tier does not. Not entered (it enters after its check). Under its roots it opens the catalog root, the
    heavy lock, the tie's scratch default and the exact ops files, nothing else; the parents check's file refuses unless
    the key names it (pcheck_refusal); the catalog directory is written only from absent (allnights_out_refusal)."""
    from exopipe.phase3.lib.catalog import tier_sublst as T
    k = T.ALLNIGHTS_KEY
    assert k == 'catalog:sublst:allnights' and CLI.BACKFILL_KEY_FREE_ARGS[k] == ('sublst_noise_from',)
    base = ['catalog', '--tier', 'sublst', '--stages', ALLNIGHTS_STAGES]
    for extra in ([], ['--lsts', '13h'], ['--lsts', '19h', '--out', '/x/catalog_B', '--cores', 'none'],
                  ['--lsts', '23h', '--set', 'catalog_sublst.PERTIE_SHARDS=5', '--ruling-for', 'x.Y=R-1', '--resume'],
                  ['--lsts', '13h', '--sublst-noise-from', '/x/catalog_13h_B']):      # the recorded noise values that judge it
        assert backfill_key_of(base + extra) == k, extra
        assert key_of(base + extra) is None, extra
    for a in (['catalog', '--tier', 'sublst', '--until', 'veto'],
              ['catalog', '--tier', 'sublst', '--from', 'preflight', '--until', 'veto'],
              ['catalog', '--tier', 'sublst', '--stages', ALLNIGHTS_STAGES.replace(',veto', '')],
              ['catalog', '--tier', 'sublst', '--stages', ALLNIGHTS_STAGES + ',build'],
              ['catalog', '--tier', 'sublst', '--stages', 'veto,' + ALLNIGHTS_STAGES.replace(',veto', '')],
              base + ['--sublst-night', '2026-12-12', '--sublst-frozen-from', '/x/c'], base + ['--sublst-arm', 'B'],
              base + ['--sublst-frozen-from', '/x/c'],                    # of the catalog directories, the noise's only
              base + ['--sublst-grouping', '/x/g'], base + ['--epochs', ITEM], base + ['--parity', '--out', '/x/y'],
              base + ['--injected', '--out', '/x/y'], ['catalog', '--tier', 'deep', '--stages', ALLNIGHTS_STAGES]):
        assert backfill_key_of(a) is None, a
    assert k not in WANT_KEYS and all(backfill_key_of(a) is None for a in chain_commands())
    assert k not in CFG.paths.PRODUCTION_WRITES_ALLOWED and k not in CFG.paths.PRODUCTION_WRITES_ALLOWED_OPS_FILES
    assert ALLNIGHTS_ROOTS[0] == CFG.catalog_sublst.CAT_ROOT
    ops = CFG.paths.OPS_ROOT
    cat = os.path.join(CFG.catalog_sublst.CAT_ROOT, 'catalog_13h_B')
    with allowance(roots={k: ALLNIGHTS_ROOTS}, ops_files={k: ALLNIGHTS_OPS}, key=k):
        for p in (os.path.join(cat, 'master_catalog.csv'), os.path.join(CFG.catalog_sublst.CAT_ROOT, 'collect_13h_B', 'x'),
                  os.path.join(CFG.catalog_sublst.CAT_ROOT, 'state_B', 'x'), ALLNIGHTS_ROOTS[1],
                  os.path.join(ALLNIGHTS_ROOTS[2], 'pertie_13h_x'),
                  os.path.join(ops, 'sublst_catalog_chain_13h_B.log'), os.path.join(ops, 'sublst_catalog_chain_B.log'),
                  os.path.join(ops, 'sublst_parentcheck_13h.txt'), os.path.join(ops, 'sublst_parentcheck_19h.txt')):
            assert CFG.run_writes_allowed(p), p
        for p in (os.path.join(CFG.paths.TRANSIENTS_ROOT, 'grouping_sublst', 'x'), CFG.paths.SUBLST_ROOT,
                  os.path.join(CFG.paths.SUBLST_ROOT, 'search_B', '13h_18MHz_I'), ALLNIGHTS_ROOTS[1] + '.x',
                  os.path.join(CFG.paths.TRANSIENTS_ROOT, 'Run_SLST13B'), '/fast/gh/main/phase3/sublst_tie/work/x',
                  os.path.join(ops, 'x'), os.path.join(ops, 'sublst_parentcheck_13h_B.txt'),
                  os.path.join(ops, 'sublst_catalog_chain_19h_B.log'), os.path.join(ops, 'sublst_search_state_B', 'x')):
            assert not CFG.run_writes_allowed(p), p
        # the parents check's file under OPS_ROOT: refused unless named; a run without preflight or a non-production
        # pass never refuses
        ctx = types.SimpleNamespace(prod=True, cfg=CFG, pcheck_txt=os.path.join(ops, 'sublst_parentcheck_13h.txt'))
        assert T.pcheck_refusal(ctx, ['preflight', 'merge']) is None
        ctx.pcheck_txt = os.path.join(ops, 'sublst_parentcheck_13h_B.txt')
        assert 'sublst_parentcheck_13h_B.txt' in (T.pcheck_refusal(ctx, ['preflight']) or '')
        assert T.pcheck_refusal(ctx, ['merge', 'tier-rules']) is None
        ctx.prod = False
        assert T.pcheck_refusal(ctx, ['preflight']) is None
    with allowance(key='catalog:sublst:rebuild', committed=True):         # the builds' key names no parents-check file
        ctx = types.SimpleNamespace(prod=True, cfg=CFG, pcheck_txt=os.path.join(ops, 'sublst_parentcheck_13h.txt'))
        assert T.pcheck_refusal(ctx, ['preflight']) and T.pcheck_refusal(ctx, ['build', 'buildv']) is None
    # the catalog directory only from absent: absent, empty, or every unit record written under this key (a resumed
    # keyed run); an earlier generation (a record of another key or none, files without records) refuses
    root = os.path.join(SCRATCH, 'perhour_allowance_allnights_out')
    shutil.rmtree(root, ignore_errors=True)
    U = os.path.join(root, 'catalog_13h_B')

    def rec(name, key):
        os.makedirs(os.path.join(U, '_records', 'catalog'), exist_ok=True)
        with open(os.path.join(U, '_records', 'catalog', name), 'w') as f:
            json.dump(dict(status='done', **({'allow_key': key} if key else {})), f)
    with allowance(key=k):
        ctx = types.SimpleNamespace(prod=True, cfg=CFG, U=U)
        assert T.allnights_out_refusal(ctx) is None                     # absent
        os.makedirs(U)
        assert T.allnights_out_refusal(ctx) is None                     # empty
        rec('13h_B.preflight.json', k)
        rec('13h_B.merge.json', k)
        with open(os.path.join(U, 'master_catalog.csv'), 'w') as f:
            f.write('x\n')
        assert T.allnights_out_refusal(ctx) is None                     # a resumed keyed run
        rec('13h_B.build.json', 'catalog:sublst:rebuild')
        why = T.allnights_out_refusal(ctx)
        assert why and 'earlier generation' in why and '13h_B.build.json' in why and 'quarantine' in why, why
        rec('13h_B.build.json', None)
        assert 'earlier generation' in (T.allnights_out_refusal(ctx) or '')
        shutil.rmtree(os.path.join(U, '_records'))
        why = T.allnights_out_refusal(ctx)                              # files and no record at all
        assert why and 'no unit record' in why and 'master_catalog.csv' in why, why
        ctx.prod = False
        assert T.allnights_out_refusal(ctx) is None                     # a non-production pass: its own --out
    with allowance(key='catalog:sublst:rebuild', committed=True):       # the builds' key builds over its directory
        assert T.allnights_out_refusal(types.SimpleNamespace(prod=True, cfg=CFG, U=U)) is None
    shutil.rmtree(root, ignore_errors=True)


def test_the_tenmin_omit_splice_key():
    """cli.PERHOUR_BACKFILLS: `catalog --tier sublst --stages omit --omit-splice` over --lsts and --omit-lst-dir (free for
    this key only: cli.BACKFILL_KEY_FREE_ARGS; the stage checks every value under the key), with the free arguments, has the
    key 'catalog:sublst:omit-splice' (the 10-minute switch's re-rate, lib/catalog/deep_omission.splice_tenmin); without
    --omit-splice, with --omit-refusals, --cells, --stokes or --exclude-cells, another stage list, --epochs, --parity, an
    injection or the snapshot tier it has none, and --omit-lst-dir makes no other command keyed. Its production location is
    <TRANSIENTS_ROOT>/deep_omission_sublst_B_switch (the stage's default_out with --omit-splice; without it the pinned
    tables' directory, unchanged). Not entered (it enters after its check); under its planned root it opens that directory
    alone - never the pinned tables', the grouping's or a night's."""
    from exopipe.phase3.lib.catalog import deep_omission as DO
    from exopipe.phase3.steps import catalog as step
    k = DO.SPLICE_KEY
    assert k == 'catalog:sublst:omit-splice' and CLI.BACKFILL_KEY_FREE_ARGS[k] == ('omit_lst_dir',)
    assert all('omit_lst_dir' not in v for k_, v in CLI.BACKFILL_KEY_FREE_ARGS.items() if k_ != k)
    base = ['catalog', '--tier', 'sublst', '--stages', 'omit', '--omit-splice']
    for extra in ([], ['--lsts', '13h,14h'], ['--lsts', '23h', '--omit-lst-dir', '23h=/x/catalog_23h_B',
                                              '--omit-lst-dir', '19h=/x/catalog_B'],
                  ['--lsts', '13h', '--cores', 'none', '--set', 'catalog_omission.READ_WORKERS=5', '--resume'],
                  ['--lsts', '13h', '--out', '/x/y']):
        assert backfill_key_of(base + extra) == k, extra
        assert key_of(base + extra) is None, extra                       # not a per-hour chain step
    for a in (['catalog', '--tier', 'sublst', '--stages', 'omit', '--lsts', '13h'],
              ['catalog', '--tier', 'sublst', '--stages', 'omit', '--lsts', '13h', '--omit-lst-dir', '13h=/x/c'],
              base + ['--omit-refusals', '/x/r'], base + ['--cells', '13h_18MHz'], base + ['--stokes', 'I'],
              base + ['--exclude-cells', '13h_18MHz'], ['catalog', '--tier', 'sublst', '--stages', 'omit,group', '--omit-splice'],
              base + ['--epochs', ITEM], base + ['--parity', '--out', '/x/y'], base + ['--injected', '--out', '/x/y'],
              ['catalog', '--tier', 'snapshot', '--stages', 'omit', '--omit-splice'],
              ['catalog', '--tier', 'sublst', '--stages', 'build,buildv', '--omit-lst-dir', '13h=/x/c'],
              ['catalog', '--tier', 'sublst', '--stages', ALLNIGHTS_STAGES, '--omit-lst-dir', '13h=/x/c']):
        assert backfill_key_of(a) is None, a
    assert k not in WANT_KEYS and all(backfill_key_of(a) is None for a in chain_commands())
    assert k not in CFG.paths.PRODUCTION_WRITES_ALLOWED and k not in CFG.paths.PRODUCTION_WRITES_ALLOWED_OPS_FILES
    sp = parser_of('catalog')
    U = os.path.join(CFG.paths.TRANSIENTS_ROOT, DO.SPLICE_DIR)
    assert step.default_out(sp.parse_args(base[1:] + ['--lsts', '13h'])) == U == \
        '/data07/gh/phase3/transients/deep_omission_sublst_B_switch'
    assert step.default_out(sp.parse_args(['--tier', 'sublst', '--stages', 'omit', '--lsts', '13h'])) == \
        os.path.join(CFG.paths.TRANSIENTS_ROOT, 'deep_omission')
    with allowance(roots={k: (U,)}, key=k):
        assert CFG.run_writes_allowed(os.path.join(U, 'deep_omission.csv')) and \
            CFG.run_writes_allowed(os.path.join(U, DO.SPLICE_RERATED, 'deep_omission.csv')) and g_out(U) is None
        for p in (os.path.join(CFG.paths.TRANSIENTS_ROOT, 'deep_omission', 'x'), U + '_x',
                  os.path.join(CFG.paths.TRANSIENTS_ROOT, 'grouping_sublst', 'x'),
                  os.path.join(CFG.paths.TRANSIENTS_ROOT, 'sublst_nights', '23h_B', '2026-12-08', 'x'),
                  os.path.join(CFG.paths.TRANSIENTS_ROOT, 'deep_omission_sublst_B_20261212', 'x'),
                  os.path.join(CFG.paths.OPS_ROOT, 'x')):
            assert not CFG.run_writes_allowed(p), p
        assert g_out(os.path.join(CFG.paths.TRANSIENTS_ROOT, 'deep_omission'))


def test_the_tenmin_regroup_key():
    """cli.PERHOUR_BACKFILLS: `catalog --tier sublst --stages group --group-mode regroup` with --group-omission,
    --group-lst-dir and --group-night-dir (free for this key only: cli.BACKFILL_KEY_FREE_ARGS; the stage checks every value
    under the key, grouping_stage.regroup_key_refusal), with the free arguments, has the key 'catalog:sublst:regroup' (the
    10-minute switch's regroup on the splice table); without --group-mode regroup (another mode, none), with --lsts, --cells,
    --stokes, --group-stokes, --group-input, --group-new-state, another stage list, --epochs, --parity, an injection or the
    snapshot tier it has none, and the three arguments make no other command keyed. Its production location is the grouping
    directory (the stage's default_out). Not entered (it enters after its check); under its planned root it opens that
    directory alone - never the splice's, the pinned tables', a night's or a catalog directory."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    from exopipe.phase3.steps import catalog as step
    k = GS.REGROUP_KEY
    assert k == 'catalog:sublst:regroup' and CLI.BACKFILL_KEY_FREE_ARGS[k] == ('group_omission', 'group_lst_dir',
                                                                               'group_night_dir')
    assert all(not set(v) & {'group_omission', 'group_lst_dir', 'group_night_dir'}
               for k_, v in CLI.BACKFILL_KEY_FREE_ARGS.items() if k_ != k)
    base = ['catalog', '--tier', 'sublst', '--stages', 'group', '--group-mode', 'regroup']
    free = ['--group-omission', '/x/deep_omission_sublst_B_switch', '--group-lst-dir', '00h=/x/catalog_00h_B',
            '--group-lst-dir', '19h=/x/catalog_B', '--group-night-dir', '23h=/x/2026-12-10']
    for extra in ([], free, free + ['--cores', 'none', '--set', 'catalog_grouping.REPEAT_RUNGS=multiples-level'],
                  free + ['--out', '/x/y', '--resume']):
        assert backfill_key_of(base + extra) == k, extra
        assert key_of(base + extra) is None, extra
    g = ['catalog', '--tier', 'sublst', '--stages', 'group']
    for a in (g + free, g + ['--group-mode', 'incremental'] + free, g + ['--group-mode', 'batch'] + free,
              base + free + ['--lsts', '13h'], base + free + ['--cells', '13h_18MHz'], base + free + ['--stokes', 'I'],
              base + free + ['--group-stokes', 'I'], base + free + ['--group-input', '/x/frozen'],
              base + free + ['--group-new-state'], ['catalog', '--tier', 'sublst', '--stages', 'omit,group', '--group-mode',
                                                    'regroup'] + free,
              base + free + ['--epochs', ITEM], base + free + ['--parity', '--out', '/x/y'],
              base + free + ['--injected', '--out', '/x/y'],
              ['catalog', '--tier', 'snapshot', '--stages', 'group', '--group-mode', 'regroup'],
              ['catalog', '--tier', 'sublst', '--stages', 'build,buildv', '--group-omission', '/x/o'],
              ['catalog', '--tier', 'sublst', '--stages', 'omit', '--omit-splice', '--group-lst-dir', '13h=/x/c'],
              ['catalog', '--tier', 'sublst', '--stages', ALLNIGHTS_STAGES, '--group-night-dir', '13h=/x/c']):
        assert backfill_key_of(a) is None, a
    assert k not in WANT_KEYS and all(backfill_key_of(a) is None for a in chain_commands())
    assert k not in CFG.paths.PRODUCTION_WRITES_ALLOWED and k not in CFG.paths.PRODUCTION_WRITES_ALLOWED_OPS_FILES
    U = GS.sublst_dir()
    assert step.default_out(parser_of('catalog').parse_args(base[1:] + free)) == U == \
        '/data07/gh/phase3/transients/grouping_sublst'
    with allowance(roots={k: (U,)}, key=k):
        assert CFG.run_writes_allowed(os.path.join(U, 'grouping_I', 'detections.csv')) and \
            CFG.run_writes_allowed(os.path.join(U, '_records', 'catalog', 'replaced', 'x.json')) and g_out(U) is None
        for p in (os.path.join(CFG.paths.TRANSIENTS_ROOT, 'deep_omission_sublst_B_switch', 'x'), U + '_x',
                  os.path.join(CFG.paths.TRANSIENTS_ROOT, 'deep_omission', 'x'),
                  os.path.join(CFG.paths.TRANSIENTS_ROOT, 'sublst_nights', '23h_B', '2026-12-08', 'x'),
                  os.path.join(CFG.catalog_sublst.CAT_ROOT, 'catalog_13h_B', 'x'), os.path.join(CFG.paths.OPS_ROOT, 'x')):
            assert not CFG.run_writes_allowed(p), p


def test_a_write_is_allowed_only_under_the_keys_roots():
    sub, tra = _paths()
    k = 'search:sublst:epoch'
    with allowance(roots={k: (CFG.paths.SUBLST_ROOT,)}, key=k):
        assert CFG.run_writes_allowed(sub) and not CFG.run_writes_allowed(tra)
        for g in GUARDS:
            assert g(sub) is None, g.__name__
            assert g(tra), g.__name__
    for other in (None, 'catalog:sublst:epoch', 'search:deep:epoch', 'search', 'frames:sublst:epoch'):
        with allowance(roots={k: (CFG.paths.SUBLST_ROOT,)}, key=other):
            assert not CFG.run_writes_allowed(sub), other
            for g in GUARDS:
                assert g(sub), (other, g.__name__)


def test_a_non_epoch_run_of_the_same_step_still_refuses():
    """The key comes only from the command: a whole-cell search of the same tier gets none, so with the key entered the
    same paths still refuse for it."""
    sub, _tra = _paths()
    k = 'search:sublst:epoch'
    assert key_of(['search', '--tier', 'sublst', '--cells', '10h_41MHz']) is None
    with allowance(roots={k: (CFG.paths.SUBLST_ROOT,)}, key=key_of(['search', '--tier', 'sublst', '--cells', '10h_41MHz'])):
        for g in GUARDS:
            assert g(sub), g.__name__


def test_ops_and_clv15_never_except_the_exact_files():
    from exopipe.phase3.lib.masters import sublst_nonmember as NM
    from exopipe.phase3.lib.masters import tier_sublst as MT
    ops, clv = CFG.paths.OPS_ROOT, CFG.paths.CLV15_ROOT
    nights = MT.nonmember_file()
    assert os.path.dirname(nights) == ops.rstrip('/'), nights
    k = 'frames:sublst:epoch'
    probe = [os.path.join(ops, 'x'), nights, os.path.join(clv, 'x'), CFG.paths.DATA_DECISIONS, CFG.paths.FIX_LEDGER, ops, clv]
    # roots that name OPS_ROOT or CLV15_ROOT (or a production tree inside OPS_ROOT) open nothing under them
    with allowance(roots={k: (ops, clv, os.path.join(ops, 'sublst_search_state_B'))}, key=k):
        for p in probe + [os.path.join(ops, 'sublst_search_state_B', 'done')]:
            assert not CFG.run_writes_allowed(p), p
    # an exact file opens that file only
    with allowance(roots={k: (CFG.paths.SUBLST_ROOT,)}, ops_files={k: (nights,)}, key=k):
        assert CFG.run_writes_allowed(nights)
        for p in (os.path.join(ops, 'x'), nights + '.bak', os.path.join(nights, 'x'), ops, os.path.join(clv, 'x'),
                  CFG.paths.DATA_DECISIONS, CFG.paths.FIX_LEDGER):
            assert not CFG.run_writes_allowed(p), p
        assert NM.write_refusal(nights, CFG.paths.SUBLST_ROOT) is None          # L-5 opens for the production run
        assert NM.write_refusal(nights, os.path.join(SCRATCH, 'scratch_out'))   # never for a scratch run
        assert NM.write_refusal(os.path.join(ops, 'x'), CFG.paths.SUBLST_ROOT)
    with allowance(roots={k: (CFG.paths.SUBLST_ROOT,)}, ops_files={k: (nights,)}, key='search:sublst:epoch'):
        assert not CFG.run_writes_allowed(nights)                             # another key: not its file
        assert NM.write_refusal(nights, CFG.paths.SUBLST_ROOT)
    with allowance(roots={k: (CFG.paths.SUBLST_ROOT,)}, key=k):
        assert NM.write_refusal(nights, CFG.paths.SUBLST_ROOT)                  # the file not named: refused, as before
    # what can never be named: OPS_ROOT itself, a directory under it, the ledger and data_decisions (under CLV15); a
    # scratch OPS_ROOT holds a real directory (the cluster's and CI's OPS_ROOT differ)
    with allowance(ops_files={k: (ops, CFG.paths.DATA_DECISIONS, CFG.paths.FIX_LEDGER)}, key=k):
        for p in (ops, CFG.paths.DATA_DECISIONS, CFG.paths.FIX_LEDGER):
            assert not CFG.run_writes_allowed(p), p
    tmp = tempfile.mkdtemp(prefix='perhour_ops_', dir=SCRATCH)
    saved = CFG.paths.OPS_ROOT
    try:
        CFG.paths.OPS_ROOT = tmp
        d, f = os.path.join(tmp, 'jobs'), os.path.join(tmp, 'list.txt')
        os.makedirs(d)
        with allowance(ops_files={k: (tmp, d, f)}, key=k):
            assert CFG.run_writes_allowed(f)
            for p in (tmp, d, os.path.join(d, 'x'), os.path.join(tmp, 'other.txt')):
                assert not CFG.run_writes_allowed(p), p
    finally:
        CFG.paths.OPS_ROOT = saved
        shutil.rmtree(tmp, ignore_errors=True)


def test_the_deep_search_uses_production_roots_only_when_all_are_open():
    """Gate G3 of the deep search: a --out opened by the key takes the production work, attempt and archive roots and the
    records directory of the archive's frame quarantine - every one open to the key, else refused (never a production --out
    with scratch attempts, never an archive whose frames cannot be quarantined); no key: refused as before; a scratch --out:
    the run's own roots."""
    from exopipe.phase3.lib.search import deep_step as DS
    from exopipe.phase3.lib.archive import quarantine as Q
    c = CFG
    out = c.search_run.COLLECT_ROOT.format(host='lwacalim07')
    k = 'search:deep:epoch'
    assert DS.production_tree(out) and DS.gate_g3(os.path.join(SCRATCH, 'own_out')) == 'scratch'
    roots = (os.path.dirname(out), c.search_run.PRODUCTION_WORK_ROOT, c.search_run.PRODUCTION_ATTEMPT_ROOT)
    with allowance(roots={k: roots}, key=k):                      # the archive root not open: refused
        why = refuses(DS.gate_g3, out)
        assert why and why != 'production' and c.paths.PHASE3_ARCHIVE_ROOT in why, why
    with allowance(roots={k: roots + (c.paths.PHASE3_ARCHIVE_ROOT,)}, key=k):      # its quarantine's records not open: refused
        why = refuses(DS.gate_g3, out)
        assert why and Q.records_root() in why and c.paths.PHASE3_ARCHIVE_ROOT not in why, why
        assert DS.gate_g3(out, archive=False) == 'production'          # a run that never writes the archive needs neither
    every = roots + (c.paths.PHASE3_ARCHIVE_ROOT, Q.records_root())
    arch = c.paths.PHASE3_ARCHIVE_ROOT                            # the one directory of every round's records and the launch file
    assert Q.records_root() == os.path.dirname(Q.K.expand(c.archive_quarantine.LAUNCH_EPOCH_FILE)) \
        == os.path.dirname(Q.round_records_dir(arch, 'Run_A')) == os.path.dirname(Q.round_records_dir(arch, 'Run_B'))
    with allowance(roots={k: every}, key=k):
        assert DS.gate_g3(out) == 'production'
    for other in (None, 'search:sublst:epoch'):
        with allowance(roots={k: every}, key=other):
            assert 'gate G3' in (refuses(DS.gate_g3, out) or ''), other


def test_the_deep_search_keys_as_entered():
    """The committed per-hour deep search key opens exactly the five roots gate G3 needs (collect, work, staged attempts,
    archive, the records directory of the archive's frame quarantine), so a production --out is 'production' under it and refused under any other key; the overlays are under the
    collect root but only read. The launch key 'archive:search_deep' opens the launch file's directory alone: never
    archive.RECORDS_ROOT's other directories, the archive, or the collect root."""
    from exopipe.phase3.lib.search import deep_step as DS
    from exopipe.phase3.lib.archive import quarantine as Q
    from exopipe.phase3.lib.archive import common as K
    c = CFG
    out = c.search_run.COLLECT_ROOT.format(host='lwacalim07')
    k = 'search:deep:epoch'
    assert os.path.dirname(c.search_run.COLLECT_ROOT) == '/lustre/gh/main/phase3_collect'
    assert c.search_run.ADOPT_ROOT.startswith(os.path.dirname(c.search_run.COLLECT_ROOT) + '/')
    with allowance(key=k, committed=True):
        assert DS.gate_g3(out) == 'production'
        for p in (out, c.search_run.PRODUCTION_WORK_ROOT + '/x', c.search_run.PRODUCTION_ATTEMPT_ROOT + '/x',
                  os.path.join(c.paths.PHASE3_ARCHIVE_ROOT, '10h', '2026-12-12'),
                  Q.round_records_dir(c.paths.PHASE3_ARCHIVE_ROOT, '20261215')):
            assert c.run_writes_allowed(p), p
        for p in (c.paths.SUBLST_ROOT, c.paths.COADD_SB_ROOT, c.masters.DEEP_GEN_ROOT, c.archive.RECORDS_ROOT,
                  '/fast/gh/main/phase3/Run_P3S5', '/fast/gh/main/phase3/p3s5_staging', os.path.join(c.paths.OPS_ROOT, 'x')):
            assert not c.run_writes_allowed(p), p
    for other in (None, 'search:sublst:epoch', 'search:deep:adopt', 'masters:deep:epoch', 'search:deep:rebase'):
        with allowance(key=other, committed=True):
            assert 'gate G3' in (refuses(DS.gate_g3, out) or ''), other
    lf = K.expand(c.archive_quarantine.LAUNCH_EPOCH_FILE)
    assert c.paths.PRODUCTION_WRITES_ALLOWED.get(Q.ALLOW_KEY) == (os.path.dirname(lf),)
    assert os.path.dirname(lf) == os.path.join(c.archive.RECORDS_ROOT, 'frame_quarantine')
    assert c.writes_allowed(Q.ALLOW_KEY, lf)
    for p in (os.path.join(c.archive.RECORDS_ROOT, 'x'), os.path.join(c.paths.PHASE3_ARCHIVE_ROOT, 'x'), out,
              c.archive.RECORDS_ROOT + '/frame_quarantine_x'):
        assert not c.writes_allowed(Q.ALLOW_KEY, p), p


def test_the_deep_photometry_key():
    """The per-hour deep photometry key (photometry:deep:epoch, checked in a sandbox on 2026-12-22): the chain's command carries
    it; its --out (default_out: photometry.OUT_ROOT['deep']/Run_P3S5/epoch_<item>) lies under the key's one root and
    passes the --out guard under that key only; another deep run's command (--run P3S4) gets no key, and its --out is
    not opened; the stage root (outside --out) refuses under a production root the key does not open (production's own
    stage directory, the deep run), where the stage unit itself then refuses before it copies or creates anything, and passes in
    scratch; a keyed run writes no bytecode (steps/photometry.keyed_no_bytecode, called before the step's first gate), and a
    run without a key is unchanged."""
    from exopipe.phase3.steps import photometry as P
    from exopipe.phase3.lib.photometry import steps_deep as PD
    lines = [a for a in chain_commands() if a[0] == 'photometry' and a[a.index('--tier') + 1] == 'deep']
    assert len(lines) == 1 and key_of(lines[0]) == PHOT, lines
    out = P.default_out(parser_of('photometry').parse_args(lines[0][1:]))
    assert out == os.path.join(CFG.photometry.OUT_ROOT['deep'], 'Run_P3S5', 'epoch_' + ITEM), out
    assert out.startswith(PHOT_ROOT + '/') and CFG.production_root_of(out) == '/fast/gh/main/phase3', out
    other = ['photometry', '--tier', 'deep', '--run', 'P3S4', '--parent-dir', 'pass', '--epochs', ITEM]
    assert key_of(other) is None
    out4 = P.default_out(parser_of('photometry').parse_args(other[1:]))
    prod_stages = (os.path.join(CFG.photometry.OUT_ROOT['deep'], 'stage'), '/fast/gh/main/phase3/Run_P3S5/w')
    scratch_stage = os.path.join(SCRATCH, CFG.photometry_frames.STAGE_SUBDIR)
    with allowance(key=PHOT, committed=True):
        assert CLI._guard_out(out, PHOT, P) is None and CLI._guard_out(out4, PHOT, P), out4
        for stg in prod_stages:
            assert 'S-ROOT' in (PD.stage_write_refusal(stg) or ''), stg
        assert PD.stage_write_refusal(scratch_stage) is None
        assert PD.stage_write_refusal(os.path.join(PHOT_ROOT, 'w', CFG.photometry_frames.STAGE_SUBDIR)) is None
    for k in (None, 'search:deep:epoch', 'forced:deep:epoch', 'catalog:deep:epoch'):
        with allowance(key=k, committed=True):
            assert CLI._guard_out(out, k or 'photometry', P), k
            assert 'S-ROOT' in (PD.stage_write_refusal(os.path.join(PHOT_ROOT, 'w')) or ''), k
            assert PD.stage_write_refusal(scratch_stage) is None, k
    # the stage unit under the key: a frame whose directory only another node reads, the stage root under a production root the
    # key does not open - refused (S-ROOT) with nothing written and no copy started; in scratch the copy starts
    from exopipe.phase3.core.record import Run
    box = tempfile.mkdtemp(prefix='phot_stage_', dir=SCRATCH)
    fl, gone = os.path.join(box, 'frames_in.csv'), '/data07/phot_allowance_test_not_there/frame.fits'
    cols = CFG.photometry_frames.FRAME_LIST_COLUMNS
    with open(fl, 'w', newline='') as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerow(dict(dict.fromkeys(cols, ''), lst='10h', band='46MHz', date='2026-12-12', stokes='I', path=gone))
    copies, real = [], (PD.copy_from, PD.holder_of)
    PD.copy_from, PD.holder_of = (lambda host, lst, dst, u, run: copies.append(dst)), (lambda p: 'lwacalim07')
    try:
        for i, (stg, code, n) in enumerate(((prod_stages[0], 'S-ROOT', 0), (os.path.join(box, 'stage'), 'S-STAGE', 1))):
            with allowance(key=PHOT, committed=True):
                r = Run('photometry', ['test'], os.path.join(box, 'out%d' % i), CFG)
                u, = PD.stage_stage(r, argparse.Namespace(frames=fl, stage_root=stg, work=None))
            assert u.status == 'refused' and u.reason.startswith(code) and len(copies) == n, (stg, u.status, u.reason, copies)
        assert not os.path.exists(os.path.join(box, 'out0', CFG.photometry_frames.STAGE_LIST_FILE))
    finally:
        PD.copy_from, PD.holder_of = real
        shutil.rmtree(box, ignore_errors=True)
    saved = (os.environ.get('PYTHONDONTWRITEBYTECODE'), sys.dont_write_bytecode)
    try:
        os.environ.pop('PYTHONDONTWRITEBYTECODE', None)
        sys.dont_write_bytecode = False
        with allowance(key=None, committed=True):
            assert P.keyed_no_bytecode() is False
            assert 'PYTHONDONTWRITEBYTECODE' not in os.environ and sys.dont_write_bytecode is False
        with allowance(key=PHOT, committed=True):
            assert P.keyed_no_bytecode() is True
            assert os.environ.get('PYTHONDONTWRITEBYTECODE') == '1' and sys.dont_write_bytecode is True
        # the step calls it, before its first gate (which this stand-in ends the run at)
        from exopipe.phase3.lib.photometry import steps_common as PK
        seen, gate = [], PK.gate_tier

        def stop(*a):
            seen.append((os.environ.get('PYTHONDONTWRITEBYTECODE'), sys.dont_write_bytecode))
            raise KeyboardInterrupt
        PK.gate_tier = stop
        try:
            for k in (None, PHOT):
                os.environ.pop('PYTHONDONTWRITEBYTECODE', None)
                sys.dont_write_bytecode = False
                with allowance(key=k, committed=True):
                    try:
                        P.run(parser_of('photometry').parse_args(lines[0][1:]), None)
                    except KeyboardInterrupt:
                        pass
        finally:
            PK.gate_tier = gate
        assert seen == [(None, False), ('1', True)], seen
    finally:
        if saved[0] is None:
            os.environ.pop('PYTHONDONTWRITEBYTECODE', None)
        else:
            os.environ['PYTHONDONTWRITEBYTECODE'] = saved[0]
        sys.dont_write_bytecode = saved[1]


def test_the_deep_rebase_key():
    """cli.PERHOUR_BACKFILLS: `search --tier deep --rebase-adopted` over any --cells / --lsts / --scopes / --stokes selection,
    with the free arguments, has the key 'search:deep:rebase' (lib/search/deep_step.REBASE_KEY); --epochs, --nights,
    --replay-attempt, --fresh, --deep-keep-work, another stage list, --parity or an injection does not, nor the deep search
    without --rebase-adopted. The key is no chain step's. As committed it opens the per-hour deep search's roots WITHOUT the
    archive: gate G3 of a rebase (archive=False: its engine never writes the archive) is 'production' under it, the same
    gate asking for the archive is refused, and the archive root is never writable to it."""
    from exopipe.phase3.lib.search import deep_step as DS
    c = CFG
    k = 'search:deep:rebase'
    base = ['search', '--tier', 'deep', '--rebase-adopted']
    assert DS.REBASE_KEY == k and backfill_key_of(base) == k
    for extra in (['--cells', '11h_Full'], ['--cells', '11h_Full,23h_Red', '--stokes', 'I'], ['--lsts', '11h', '--stokes', 'V'],
                  ['--cells', '11h_*', '--scopes', 'Red', '--exclude-cells', '11h_Blue'],
                  ['--out', '/x/y', '--work', '/x/w', '--dry-run'], ['--set', 'runner.POLL_S=5', '--cores', 'none']):
        assert backfill_key_of(base + extra) == k, extra
        assert key_of(base + extra) is None, extra                       # not a per-hour chain step
    for a in (base + ['--epochs', ITEM], base + ['--nights', '2026-12-12'], base + ['--replay-attempt', 'published'],
              base + ['--fresh'], base + ['--deep-keep-work'], base + ['--stages', 'detect,publish'],
              base + ['--parity', '--out', '/x/y'], base + ['--injected', '--out', '/x/y'],
              ['search', '--tier', 'deep', '--cells', '11h_Full'], ['search', '--tier', 'sublst', '--cells', '10h_41MHz_I']):
        assert backfill_key_of(a) is None, a
    assert k not in WANT_KEYS and all(backfill_key_of(a) is None for a in chain_commands())
    out = c.search_run.COLLECT_ROOT.format(host='lwacalim07')
    roots = (os.path.dirname(c.search_run.COLLECT_ROOT), c.search_run.PRODUCTION_WORK_ROOT, c.search_run.PRODUCTION_ATTEMPT_ROOT)
    assert c.paths.PRODUCTION_WRITES_ALLOWED.get(k) == roots, c.paths.PRODUCTION_WRITES_ALLOWED.get(k)
    with allowance(key=k, committed=True):
        assert DS.gate_g3(out, archive=False) == 'production'
        why = refuses(DS.gate_g3, out)
        assert why and 'gate G3' in why and c.paths.PHASE3_ARCHIVE_ROOT in why, why
        for p in (out, c.search_run.PRODUCTION_WORK_ROOT + '/x', c.search_run.PRODUCTION_ATTEMPT_ROOT + '/x'):
            assert c.run_writes_allowed(p), p
        for p in (c.paths.PHASE3_ARCHIVE_ROOT, os.path.join(c.paths.PHASE3_ARCHIVE_ROOT, '11h', '2026-12-12'),
                  c.paths.SUBLST_ROOT, c.paths.COADD_SB_ROOT, c.archive.RECORDS_ROOT, os.path.join(c.paths.OPS_ROOT, 'x')):
            assert not c.run_writes_allowed(p), p
    for other in (None, 'search:sublst:epoch', 'search:deep:adopt'):
        with allowance(key=other, committed=True):
            assert 'gate G3' in (refuses(DS.gate_g3, out, archive=False) or ''), other


# the deep switch's commands (cli.PERHOUR_BACKFILLS), in run order, then the switch back and the new search of two cells
SWITCH_FORMS = {
    'serve:deep:convert': ['serve', '--tier', 'deep', '--run', 'P3S5', '--stages', 'convert'],
    'catalog:deep:rejudge': ['catalog', '--tier', 'deep', '--run', 'P3S5', '--group-new-state'],
    'forced:deep:rejudge': ['forced', '--tier', 'deep', '--run', 'P3S5'],
    'catalog:deep:union': ['catalog', '--tier', 'deep', '--run', 'P3S5', '--from', 'union'],
    'pages:deep:rebuild': ['pages', '--tier', 'deep', '--run', 'P3S5', '--deep-parent-dir', 'pass'],
    'serve:deep:switch': ['serve', '--tier', 'deep', '--run', 'P3S5'],
    'serve:deep:switch-to': ['serve', '--tier', 'deep', '--run', 'P3S5', '--switch-to', '20261222T120000Z'],
    'serve:deep:restore-pages': ['serve', '--tier', 'deep', '--run', 'P3S5', '--stages', 'restore-pages'],
    'search:deep:pulsar-cells': ['search', '--tier', 'deep', '--cells', '09h_32MHz,23h_32MHz', '--stokes', 'I', '--fresh']}


def test_the_deep_switch_keys():
    """cli.PERHOUR_BACKFILLS, the deep switch: each command has its own key and only as the whole command - with the free
    arguments (--work, --dry-run, --resume, the workers and cores), never with a unit selection, --set, --config, --ruling-for,
    another --out, stage list or run, --epochs, --parity or an injection. --switch-to counts by its presence, whichever version
    it names, and never opens the plain switch's key. The new search of the two cells with an older pulsar record: those two
    cells, Stokes I, --fresh, nothing wider or narrower. No key is a chain step's; one not entered opens no path."""
    assert set(SWITCH_FORMS) <= set(CLI.PERHOUR_BACKFILLS) and not set(SWITCH_FORMS) & set(WANT_KEYS)
    assert {k: v for k, v in CLI.BACKFILL_FIXED_ARGS.items() if ':sublst:' not in k} == {
        k: CLI.DEEP_SWITCH_FIXED for k in SWITCH_FORMS}
    assert all(':sublst:' in k for k in CLI.BACKFILL_KEY_FREE_ARGS)
    assert CLI.BACKFILL_PRESENCE_ARGS == {k: ('switch_to',) for k in ('serve:deep:switch-to', 'serve:sublst:switch-to')}
    for k, form in SWITCH_FORMS.items():
        assert backfill_key_of(form) == k, (k, backfill_key_of(form))
        assert key_of(form) is None, k                                                    # not a per-hour chain step
        for extra in (['--work', '/x/w'], ['--dry-run'], ['--resume'], ['--cores', 'none', '--workers', '3']):
            assert backfill_key_of(form + extra) == k, (k, extra)
        for extra in (['--set', 'runner.POLL_S=5'], ['--config', '/x/c.yaml'], ['--ruling-for', 'serve.PAGES=x'],
                      ['--out', '/x/y'], ['--epochs', ITEM], ['--parity', '--out', '/x/y'], ['--injected', '--out', '/x/y']):
            assert backfill_key_of(form + extra) is None, (k, extra)
        if form[0] != 'search':
            for extra in (['--run', 'P3S4'], ['--fresh'], ['--stokes', 'I'], ['--stages', 'verify'], ['--lsts', '09h']):
                if form[0] == 'forced' and extra[0] == '--lsts':
                    extra = ['--cells', '09h_32MHz']                                      # forced has no --lsts
                assert backfill_key_of(form + extra) is None, (k, extra)
        for extra in {'catalog': (['--exclude-cells', '09h_32MHz'],),                          # the steps that have these
                      'search': (['--exclude-cells', '09h_32MHz'], ['--scopes', '32MHz'])}.get(form[0], ()):
            assert backfill_key_of(form + extra) is None, (k, extra)
    serve, back = SWITCH_FORMS['serve:deep:switch'], SWITCH_FORMS['serve:deep:switch-to']
    assert backfill_key_of(serve + ['--switch-to', '20261001T000000Z-adopted']) == 'serve:deep:switch-to'
    only = {k: v for k, v in CLI.PERHOUR_BACKFILLS.items() if k != 'serve:deep:switch'}
    with mock.patch.object(CLI, 'PERHOUR_BACKFILLS', only):
        assert backfill_key_of(serve) is None, 'the plain switch under the key of --switch-to'
    for extra in (['--stages', 'publish'], ['--from', 'hub'], ['--until', 'publish'], ['--no-hub'], ['--port-offset', '1'],
                  ['--retire-plan', '/x/p.csv']):
        assert backfill_key_of(serve + extra) is None and backfill_key_of(back + extra) is None, extra
    for a in (['pages', '--tier', 'deep', '--run', 'P3S5'],                               # no parent snapshot: refused in pages
              ['pages', '--tier', 'deep', '--run', 'P3S5', '--deep-parent-dir', '/x/parents'],     # another snapshot
              ['catalog', '--tier', 'deep', '--run', 'P3S5'],                             # the grouping state not built new
              ['catalog', '--tier', 'deep', '--run', 'P3S5', '--group-new-state', '--from', 'union'],
              ['catalog', '--tier', 'deep', '--run', 'P3S5', '--from', 'conform'],
              ['catalog', '--tier', 'deep', '--run', 'P3S5', '--group-new-state', '--omit-lst-dir', '09h=/x'],
              ['forced', '--tier', 'deep', '--run', 'P3S5', '--stages', 'panels'],
              ['pages', '--tier', 'deep', '--run', 'P3S5', '--sets', 'I'],
              ['pages', '--tier', 'deep', '--run', 'P3S5', '--only-pages', 'x'],
              ['serve', '--tier', 'sublst'], ['serve', '--tier', 'deep', '--run', 'P3S5', '--stages', 'convert,publish']):
        assert backfill_key_of(a) is None, a
    fresh = ['search', '--tier', 'deep', '--fresh']
    for a in (fresh, fresh + ['--cells', '09h_32MHz,23h_32MHz'], fresh + ['--cells', '09h_32MHz', '--stokes', 'I'],
              fresh + ['--cells', '09h_32MHz,23h_32MHz', '--stokes', 'V'], fresh + ['--cells', '09h_*,23h_*', '--stokes', 'I'],
              fresh + ['--cells', '09h_32MHz,23h_32MHz,10h_32MHz', '--stokes', 'I'],
              fresh + ['--cells', '09h_32MHz,23h_32MHz', '--stokes', 'I', '--lsts', '10h'],
              ['search', '--tier', 'deep', '--cells', '09h_32MHz,23h_32MHz', '--stokes', 'I']):
        assert backfill_key_of(a) is None, a
    runs = ('/fast/gh/main/phase3/Run_P3S5', '/fast/gh/main/phase3/Run_P3S5.versions/work/Run_P3S5',
            os.path.join(CFG.paths.TRANSIENTS_ROOT, 'Run_P3S5'), CFG.serve.TWO_PORT_DIR, CFG.paths.PHASE3_ARCHIVE_ROOT)
    for k in SWITCH_FORMS:
        if k in CFG.paths.PRODUCTION_WRITES_ALLOWED:
            continue
        with allowance(key=k, committed=True):
            for p in runs:
                assert not CFG.run_writes_allowed(p), (k, p)


def keys_for(name, sp, args):
    """every key a parsed command has: each form of cli.PERHOUR_BACKFILLS asked alone (so an earlier one hides no later one),
    the per-hour chain's and the audit's"""
    out = {CLI._perhour_key(name, sp, args), CLI._audit_key(name, args)}
    for k, v in CLI.PERHOUR_BACKFILLS.items():
        with mock.patch.object(CLI, 'PERHOUR_BACKFILLS', {k: v}):
            out.add(CLI._backfill_key(name, sp, args))
    return out - {None}


def test_a_command_has_one_key_and_never_another_tiers():
    """Over every form of cli.PERHOUR_BACKFILLS (the 10-minute switch's and the deep switch's among them), every command of
    the per-hour chain and the audit's form: one key, of the command's own step and tier. Every argument of a form is set to
    another value in turn: a free one keeps the key, any other leaves no key. And no command at all can match two forms: each
    two forms of one step differ in an argument that is free for neither."""
    forms = CLI.PERHOUR_BACKFILLS
    assert {'search:sublst:promote', 'catalog:sublst:allnights', 'catalog:sublst:omit-splice', 'catalog:sublst:regroup'} \
        | set(SWITCH_FORMS) <= set(forms)
    parsers = {n: parser_of(n) for n in {step for step, _form in forms.values()} | {a[0] for a in chain_commands()}}

    def parsed(name, form):
        a = parsers[name].parse_args(list(form))
        a.step_argv = []
        return a

    def free_of(k):
        return set(CLI.BACKFILL_FREE_ARGS) - set(CLI.BACKFILL_FIXED_ARGS.get(k, ())) | set(CLI.BACKFILL_KEY_FREE_ARGS.get(k, ()))
    n_args, turned = 0, []
    for k, (step, form) in forms.items():
        sp, args = parsers[step], parsed(step, form)
        assert k.split(':')[:2] == [step, args.tier] and keys_for(step, sp, args) == {k}, (k, keys_for(step, sp, args))
        free, shown = free_of(k), CLI.BACKFILL_PRESENCE_ARGS.get(k, ())
        for a in vars(args):
            if a in ('epochs', 'step_argv'):
                continue
            other = parsed(step, form)
            setattr(other, a, 'another value')
            got = keys_for(step, sp, other)
            if got != ({k} if a in free or a in shown else set()):
                turned.append((k, a, sorted(got)))
            n_args += 1
        for t in {'deep', 'sublst', 'snapshot'} - {args.tier}:              # the same command of another tier
            other = parsed(step, form)
            other.tier = t
            assert all(x.split(':')[1] == t for x in keys_for(step, sp, other)), (k, t, keys_for(step, sp, other))
        other = parsed(step, form)
        other.epochs = ITEM
        assert not keys_for(step, sp, other) & set(forms), (k, 'with --epochs')
    # the arguments that make a command another keyed one: --switch-to, and --audit beside --stages (an audit has stages of its
    # own and refuses the names of another pass: audit_sublst.run)
    assert sorted(turned) == [(f'catalog:sublst:{x}', 'audit', ['catalog:sublst:audit']) for x in (
        'allnights', 'place', 'rebuild', 'tablefilter')] + [('serve:deep:switch', 'switch_to', ['serve:deep:switch-to'])], turned
    assert n_args > 500, n_args
    for k1, (step, f1) in forms.items():
        for k2, (step2, f2) in forms.items():
            if k1 < k2 and step == step2:
                a1, a2 = vars(parsed(step, f1)), vars(parsed(step, f2))
                shown = CLI.BACKFILL_PRESENCE_ARGS.get(k1, ()) + CLI.BACKFILL_PRESENCE_ARGS.get(k2, ())
                assert any((a1[a] is not None) != (a2[a] is not None) if a in shown else a1[a] != a2[a]
                           for a in set(a1) - free_of(k1) - free_of(k2)), (k1, k2, 'one command can match both')
    for argv in chain_commands():
        args = parsed(argv[0], argv[1:])
        want = key_of(argv)
        assert keys_for(argv[0], parsers[argv[0]], args) == ({want} if want else set()), argv
        assert want is None or want in ('peelqa:epoch',) or want.split(':')[1] == args.tier, (want, argv)
    assert keys_for('catalog', parsers['catalog'], parsed('catalog', ['--tier', 'sublst', '--audit', 'A1'])) == \
        {'catalog:sublst:audit'}


def test_a_publish_key_needs_its_way_back():
    """config.shared.check_way_back, at every load of the configuration (paths.VALIDATE): a key that publishes the deep run
    or its pages is entered only beside the two commands of its way back, --switch-to and --stages restore-pages, each with its
    roots; and the commands a publish prints (lib/serve/retired.rollback) are exactly those two, open where they write."""
    import shlex
    import types
    from exopipe.phase3.config import ConfigRefusal, shared
    from exopipe.phase3.lib.serve import register, retired
    from exopipe.phase3.core.record import Refusal
    back = dict(shared.DEEP_WAY_BACK_ROOTS)
    assert set(shared.DEEP_PUBLISH_KEYS) >= {'serve:deep:epoch', 'pages:deep:epoch', 'serve:deep:switch'}
    assert not set(shared.DEEP_PUBLISH_KEYS) & set(back) and set(back) | {'serve:deep:switch'} <= set(CLI.PERHOUR_BACKFILLS)

    def loads(entries):
        """The refusal of the configuration with exactly these keys entered, else None (CFG.validate: every check of a load)."""
        saved = CFG.paths.PRODUCTION_WRITES_ALLOWED
        try:
            CFG.paths.PRODUCTION_WRITES_ALLOWED = entries
            CFG.validate()
        except ConfigRefusal as e:
            return str(e)
        finally:
            CFG.paths.PRODUCTION_WRITES_ALLOWED = saved
    sublst = dict(shared.SUBLST_WAY_BACK_ROOTS)                        # the sub-LST cumulative's: one command, four roots
    assert set(shared.SUBLST_PUBLISH_KEYS) == {'serve:sublst:replace', 'serve:sublst:epoch'} and set(sublst) == {
        'serve:sublst:switch-to'} and set(sublst['serve:sublst:switch-to']) < set(shared._SERVE_SUBLST_ROOTS)
    for k in shared.SUBLST_PUBLISH_KEYS:
        roots = sublst['serve:sublst:switch-to']
        for less in ({}, {'serve:sublst:switch-to': roots[:3]}, {'serve:sublst:switch-to': ()}, back):
            assert f'{k} is entered without its way back: serve:sublst:switch-to must open' in (
                loads(dict(less, **{k: shared._SERVE_SUBLST_ROOTS})) or ''), (k, less)
        assert loads(dict(sublst, **{k: shared._SERVE_SUBLST_ROOTS})) is None, k
    assert loads(sublst) is None
    for k in shared.DEEP_PUBLISH_KEYS:
        pub = {k: (CFG.paths.TRANSIENTS_ROOT,)}
        why = loads(pub) or ''
        assert f'paths.PRODUCTION_WRITES_ALLOWED: {k} is entered without its way back: ' + ', '.join(back) in why, (k, why)
        for b in back:
            rest = {x: r for x, r in back.items() if x != b}
            for less in (rest, dict(rest, **{b: back[b][:1]}), dict(rest, **{b: ()})):           # not entered, or not every root
                why = loads(dict(pub, **less)) or ''
                assert f'without its way back: {b} must open {b}: {", ".join(back[b])}' in why, (k, b, why)
        assert loads(dict(pub, **back)) is None, k
    assert loads(back) is None and loads({'serve:deep:convert': ('/x',), 'catalog:deep:rejudge': ('/x',)}) is None
    assert loads(CFG.paths.PRODUCTION_WRITES_ALLOWED) is None, 'the committed configuration'
    plan, prev = types.SimpleNamespace(label='P3S5', parity=False), types.SimpleNamespace(vid='20261222T120000Z-adopted', run='/x')
    with mock.patch.object(retired, 'applies', lambda parity: True), mock.patch.object(retired, 'fork_files', lambda R: ['x']):
        printed = [shlex.split(c) for c in retired.rollback(plan, prev)]
    assert [c[0] for c in printed] == ['exopipe3'] * 2 and [backfill_key_of(c[1:]) for c in printed] == list(back), printed
    V = '/fast/gh/main/phase3/Run_P3S5.versions'       # where the pointer Run_P3S5 leads once the run is versioned (a guard resolves it)
    writes = {'serve:deep:switch-to': (f'{V}/20261222T120000Z/Run_P3S5', f'{V}/{CFG.serve.COALESCE_SLOT_DIR}',
                                       os.path.join(CFG.paths.TRANSIENTS_ROOT, '_records', 'serve')),
              'serve:deep:restore-pages': (os.path.join(CFG.serve.TWO_PORT_DIR, CFG.serve.TWO_PORT_REGISTERED),
                                           os.path.join(CFG.paths.TRANSIENTS_ROOT, '_records', 'serve'))}
    entered = [k for k in shared.DEEP_PUBLISH_KEYS if k in CFG.paths.PRODUCTION_WRITES_ALLOWED]
    for b, paths in writes.items():
        for roots in [back] + ([{}] if entered else []):              # once a publish key is entered: as committed, too
            with allowance(roots=roots, key=b, committed=True):
                for p in paths:
                    register.guard(p, 'the way back at')
        with allowance(roots=back, key='serve:deep:epoch', committed=True):            # another command's key opens neither
            for p in paths:
                try:
                    register.guard(p, 'the way back at')
                except Refusal as e:
                    assert 'G23' in str(e)
                else:
                    assert entered, (b, p)


def test_the_install_lock_and_the_merge_log_under_ops():
    """The two other paths under paths.OPS_ROOT the per-hour steps reach: the deep install lock (admit) is only flocked
    when it exists and created only when the run may write it (an exact OPS file); the 10-minute cumulative build appends
    to production's merge log only when the run may write it."""
    import inspect
    from exopipe.phase3.lib.masters import admit_stages as AS, deep_inplace as IP
    from exopipe.phase3.lib.serve import sublst_build as SB
    from exopipe.phase3.core.record import Refusal
    tmp = tempfile.mkdtemp(prefix='perhour_lease_', dir=SCRATCH)
    k = 'masters:deep:epoch'
    old = IP.is_production_path, CFG.catalog.INSTALL_LOCK, CFG.paths.OPS_ROOT
    try:
        root = os.path.join(tmp, 'coadd_sb')
        cd = os.path.join(root, '04h_50MHz')
        os.makedirs(cd)
        IP.is_production_path = lambda p: root if os.path.abspath(p).startswith(root + '/') else None
        CFG.catalog.INSTALL_LOCK, CFG.paths.OPS_ROOT = '{ops_root}/.install.lock', os.path.join(tmp, 'ops')
        os.makedirs(CFG.paths.OPS_ROOT)
        lock = os.path.join(CFG.paths.OPS_ROOT, '.install.lock')
        for key, files in ((None, {}), (k, {}), ('search:deep:epoch', {k: (lock,)})):
            with allowance(ops_files=files, key=key):
                try:
                    AS.install_lease(cd, lambda m: None)
                    raise AssertionError(f'a missing install lock was created ({key})')
                except Refusal as e:
                    assert 'does not exist' in str(e), e
            assert not os.path.exists(lock)
        with allowance(ops_files={k: (lock,)}, key=k):            # an exact OPS file of the key: created
            fd = AS.install_lease(cd, lambda m: None)
            os.close(fd)
        assert os.path.exists(lock)
        with allowance(key=None):                                 # an existing lock: flocked by any run, as before
            os.close(AS.install_lease(cd, lambda m: None))
    finally:
        IP.is_production_path, CFG.catalog.INSTALL_LOCK, CFG.paths.OPS_ROOT = old
        shutil.rmtree(tmp, ignore_errors=True)
    src = inspect.getsource(SB)
    i = src.index("log = os.path.join(scripts.ops_root(), 'sublst_cumulative.log')")
    j = src.index('if not plan.parity and not _CFG().run_writes_allowed(log):', i)
    assert j < src.index("scripts.run('sublst_cumulative'", i) and j < src.index('remove_stale_build(B)', i)
    log = os.path.join(CFG.paths.OPS_ROOT, 'sublst_cumulative.log')
    with allowance(key='serve:sublst:epoch'):
        assert not CFG.run_writes_allowed(log)
    with allowance(ops_files={'serve:sublst:epoch': (log,)}, key='serve:sublst:epoch'):
        assert CFG.run_writes_allowed(log) and not CFG.run_writes_allowed(log + '.1')


# ---- 5. injected ----------------------------------------------------------------------------------------------------------

def test_an_injected_run_refuses():
    sub, _tra = _paths()
    k = 'search:sublst:epoch'
    nights = os.path.join(CFG.paths.OPS_ROOT, 'sublst_nonmember_nights.txt')
    act = injected.active
    with allowance(roots={k: (CFG.paths.SUBLST_ROOT,)}, ops_files={k: (nights,)}, key=k):
        try:
            injected.active = lambda environ=None: True
            assert injected.force_no_production_writes(CFG)
            assert CFG.paths.PRODUCTION_WRITES_ALLOWED == {} and CFG.paths.PRODUCTION_WRITES_ALLOWED_OPS_FILES == {}
            assert CFG.allow_key is None and not CFG.writes_allowed(k, sub) and not CFG.writes_allowed(k, nights)
            for g in GUARDS:
                assert g(sub), g.__name__
        finally:
            injected.active = act
    # a child's config load: an inherited injected flag drops an inherited key; no flag keeps it
    code = 'from exopipe.phase3.config import CFG; print("KEY", repr(CFG.allow_key))'
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base = {x: v for x, v in os.environ.items() if x not in (injected.ENV, ALLOW_KEY_ENV)}
    for env, want in (({ALLOW_KEY_ENV: k}, repr(k)), ({ALLOW_KEY_ENV: k, injected.ENV: 'test'}, 'None'), ({}, 'None')):
        r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=300, cwd=root,
                           env=dict(base, NUMPY_MADVISE_HUGEPAGE='0', **env))
        assert f'KEY {want}' in r.stdout, (env, r.stdout[-400:], r.stderr[-800:])


# ---- 6. parity, children -----------------------------------------------------------------------------------------------

def test_parity_is_unchanged_and_children_follow_the_parent():
    for a in chain_commands():
        if key_of(a):
            assert key_of(a + ['--parity', '--out', os.path.join(SCRATCH, 'p')]) is None, a
    with allowance(key='search:sublst:epoch'):
        assert os.environ.get(ALLOW_KEY_ENV) == 'search:sublst:epoch'
        CLI._set_allow_key(CFG, None)                       # every run without a key clears what a parent set
        assert ALLOW_KEY_ENV not in os.environ and CFG.allow_key is None
        CLI._set_allow_key(CFG, CLI._perhour_key('search', parser_of('search'), parser_of('search').parse_args(
            ['--tier', 'sublst', '--epochs', ITEM, '--parity', '--out', os.path.join(SCRATCH, 'p')])))
        assert ALLOW_KEY_ENV not in os.environ and CFG.allow_key is None
        # without a key every guard is the bare flag, as before this change
        for g in GUARDS:
            assert g(_paths()[0]), g.__name__
        CFG.paths.PRODUCTION_WRITES = True
        try:
            for g in GUARDS:
                assert g(_paths()[0]) is None, g.__name__
        finally:
            CFG.paths.PRODUCTION_WRITES = False


# ---- 7. the size rule -------------------------------------------------------------------------------------------------------

def test_the_ten_minute_size_rule_of_the_chain():
    chain = chain_commands()
    assert not [a for a in chain if any('SIZE_RULE' in x for x in a)], 'a chain line overrides the 10-minute size rule'
    lines = [a for a in chain if a[0] in ('search', 'catalog', 'serve') and '--tier' in a and a[a.index('--tier') + 1] == 'sublst']
    assert [a[0] for a in lines] == ['search', 'catalog', 'serve'], lines      # the three per-hour steps that read it
    assert '--ruling-for' not in sum(lines, []), lines
    assert CFG.ruled('search_sublst.SIZE_RULE_BY_LST') == (
        'R-GREGG-20261217-TENMIN-RESEARCH-9-LSTS-UNDER-ENVELOPE-SIZE-RULE', RULING,
        'R-GREGG-20261022-ALL-APPROVED-SIZE-GATE-READMISSION-SUBAGENTS'), CFG.ruled('search_sublst.SIZE_RULE_BY_LST')
    assert not hasattr(CFG.search_sublst, 'SIZE_RULE') and CFG.ruled('search_sublst.SIZE_RULE') is None
    # CFG.authorize: an entry of the mapping is overridden on a production-root run only with a ruling; the run record carries it
    from exopipe.phase3.core import record
    tmp = tempfile.mkdtemp(prefix='perhour_allow_', dir=SCRATCH)
    real = CFG.paths.FIX_LEDGER
    try:
        if not os.path.exists(real):                          # CI: a ledger with the one row (the cluster reads the real one)
            led = os.path.join(tmp, 'fix_ledger.csv')
            with open(led, 'w', newline='') as f:
                w = csv.writer(f, lineterminator='\r\n')
                w.writerow(['date', 'fix_id', 'files', 'description', 'authorized_by', 'status'])
                w.writerow(['2026-12-14T07:08Z', RULING, 'x', 'x', 'Gregg', 'RULED'])
            CFG.paths.FIX_LEDGER = led
        prod = CFG.paths.SUBLST_ROOT
        rulings = [f'search_sublst.SIZE_RULE_BY_LST={RULING}']
        ent = 'search_sublst.SIZE_RULE_BY_LST[13h]=production'
        try:
            CFG.authorize([], out=prod)
            try:
                CFG.apply_override_strings([ent])
                raise AssertionError('a production-root run overrode the ruled size rule of an LST without its ruling')
            except ConfigRefusal as e:
                assert 'carries a ruling' in str(e), e
            assert CFG.search_sublst.SIZE_RULE_BY_LST['13h'] == 'envelope'
            try:
                CFG.apply_override_strings(['search_sublst.SIZE_RULE=production'])
                raise AssertionError('the retired tier-wide key was accepted')
            except (ConfigRefusal, KeyError, AttributeError) as e:
                assert 'SIZE_RULE' in str(e), e
            CFG.authorize(rulings, out=prod)
            CFG.apply_override_strings([ent])
            assert CFG.search_sublst.SIZE_RULE_BY_LST['13h'] == 'production'
            assert CFG.search_sublst.SIZE_RULE_BY_LST['14h'] == 'envelope', 'one entry changed'
            ro = CFG.ruled_overrides()
            assert [o['authority'] for o in ro] == [f'ruling:{RULING}'] and ro[0]['key'].startswith(
                'search_sublst.SIZE_RULE_BY_LST'), ro
            run = record.Run('search', ['exopipe3', 'search', '--tier', 'sublst', '--set', ent], tmp, CFG, dry_run=True)
            h = run.header()
            assert h['ruled_overrides'] == ro and [o[0] for o in h['config_overrides']] == [ent.split('=')[0]] and \
                h['config_overrides'][0][4] == f'ruling:{RULING}', h['config_overrides']
            try:
                CFG.authorize(['search_sublst.SIZE_RULE_BY_LST=R-NO-SUCH-ROW-20261214'], out=prod)
                raise AssertionError('an unknown ledger ID was accepted')
            except ConfigRefusal as e:
                assert 'no row' in str(e), e
        finally:
            CFG.reset()
            CFG.authorize([], out=None)
    finally:
        CFG.paths.FIX_LEDGER = real
        shutil.rmtree(tmp, ignore_errors=True)
    if os.path.exists(real):                                   # the cluster: the real ledger holds the row
        from exopipe.phase3.core import ledger
        for rid in CFG.ruled('search_sublst.SIZE_RULE_BY_LST'):
            assert ledger.has_id(rid, real), f'{rid} is not a row of {real}'


TESTS = [test_the_key_names_exactly_the_chain_steps,
         test_a_deep_search_narrowed_to_some_of_the_hours_units_keeps_its_key,
         test_an_override_of_the_chain_never_makes_a_command_a_chain_step,
         test_as_committed_only_the_entered_keys_open, test_the_added_nights_keys, test_the_cell_record_backfill_keys, test_the_tenmin_gate_backfill_key,
         test_a_keyed_run_never_repoints_a_path,
         # defined since the sub-LST pages and 10-minute frozen-state keys but missing from this list (never run by CI)
         test_the_sublst_pages_keys, test_the_tenmin_frozen_rebuild_key, test_the_tenmin_frozen_tablefilter_key,
         test_a_write_is_allowed_only_under_the_keys_roots,
         test_a_non_epoch_run_of_the_same_step_still_refuses, test_ops_and_clv15_never_except_the_exact_files,
         test_the_deep_search_uses_production_roots_only_when_all_are_open, test_the_deep_search_keys_as_entered,
         test_the_deep_photometry_key,
         test_the_deep_rebase_key,
         test_the_deep_switch_keys, test_a_command_has_one_key_and_never_another_tiers,
         test_a_publish_key_needs_its_way_back,
         test_the_install_lock_and_the_merge_log_under_ops,
         test_an_injected_run_refuses, test_parity_is_unchanged_and_children_follow_the_parent,
         test_the_ten_minute_size_rule_of_the_chain, test_the_tenmin_allnights_key, test_the_tenmin_omit_splice_key,
         test_the_tenmin_regroup_key,
         test_every_setting_the_photometry_content_tests_read_is_closed_under_the_key]


def main():
    want = set(sys.argv[1:])
    failed = 0
    run = [t for t in TESTS if not want or t.__name__ in want]
    for t in run:
        try:
            t()
            print(f'PASS  {t.__name__}', flush=True)
        except Exception as e:                 # noqa: BLE001 (a failing test is reported, the others still run)
            failed += 1
            import traceback
            traceback.print_exc()
            print(f'FAIL  {t.__name__}: {type(e).__name__}: {e}', flush=True)
    print(f'{len(run) - failed}/{len(run)} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
