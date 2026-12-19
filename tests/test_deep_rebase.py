#!/usr/bin/env python3
"""STANDING TEST - `search --tier deep --rebase-adopted`: a per-hour deep chain re-run onto its adopted base (data-free).

Route C of the exact-elevation design (lib/search/deep_step.run_rebase): every night the current published attempt of a
cell and Stokes holds beyond its adopted archived base is appended again, in the chain's original order and grouping, onto
that base (its overlay laid again), under this code; the result is published once. Allowance key 'search:deep:rebase'
(cli.PERHOUR_BACKFILLS; paths.PRODUCTION_WRITES_ALLOWED: the per-hour deep search's roots without the archive).
Checks:
  1. deep_step.rebase_chain reads the chain from the register (the last row current): one line of strictly growing night
     sets in register order; a redo (the same nights published again: a rebase published into the register) takes the
     earlier one's place; an attempt of another base or of a line the current one left is skipped; two lines both inside
     the current attempt, a step with fewer nights than the one registered before it, a register row without its
     directory, a current attempt that is not adopted or whose adoption.json is not its overlay's byte for byte, an
     adopted night appended, a base night missing from the current attempt, or no register row refuse; the current attempt
     holding the adopted nights only is NoInput; an adopted night without an image row in the base is accepted;
  2. the first step's exemption from preflight's superseded check (deep_step.base_superseded_refusal, which preflight
     calls): granted only on an exact match (rebase_base_refusal) - another directory of the same name, a chain register
     whose current attempt moved, a base no register supersedes, an --out register naming another current attempt, a
     changed overlay, or another adoption.json refuse; every later step, and any append that is not a rebase, keeps the
     superseded check;
  3. the publish refuses a chain register whose current attempt changed after planning (rebase_head_moved), and so does
     register_row under the register's lock when the chain register is the one appended to (the register unchanged);
  4. deep_step.rebase_frames: a frame equal to its archived copy pixel for pixel passes; one pixel, a data type, an HDU
     count, a missing archived copy, a frame without PRODNAME or a night without a frame fails;
  5. the archive is never written: archive_write(ctx) is False for a rebase, the engine environment then carries
     P3_ARCHIVE_WRITE=0 (the real engine_env), and stage_detect refuses a rebase step whose environment would write;
  6. run_rebase end to end (preflight faked around the real gate helper, the engine child faked): the appends re-run in the
     chain's order, the first onto the archived base, each later one onto the step before as published privately under the
     work tmp; the archive check passes; one attempt published, one register row; its records byte-identical to the chain's
     current attempt's (the frame-noise record but for its attempt column); the archive, the chain, the base and the
     overlay unchanged; the private steps removed; a frame unequal to its archived copy, or a register head moved during the
     run, refuses with nothing published (the private steps removed); published into the chain register itself, the next plan reads the rebased
     attempt as a redo of the last step;
  7. the wiring: plan_items (one 'rebase' unit per cell and Stokes, never with --epochs, --nights or --replay-attempt),
     run (gate G3 without the archive root, no --resume, the chain register of the default --out), the cell lock taken
     for a rebase unit as for the per-hour append.
The allowance key itself: tests/test_perhour_allowance.py (test_the_deep_rebase_key).
NOT covered here: the real engine child and the real preflight (co-adds, masters and flows; the scratch check of the pull
request runs them on real chains).
Run:  python tests/test_deep_rebase.py [test_name ...]
"""
import contextlib
import csv
import fcntl
import inspect
import json
import os
import shutil
import sys
import tempfile
import time

os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np                                          # noqa: E402
from astropy.io import fits                                 # noqa: E402

import test_deep_adopted as TA                              # noqa: E402  (its fixtures: the archived attempt, the overlay)
from exopipe.phase3 import cli as CLI                       # noqa: E402
from exopipe.phase3.config import CFG                       # noqa: E402
from exopipe.phase3.core import legacy, record              # noqa: E402
from exopipe.phase3.core.record import NoInput, Refusal     # noqa: E402
from exopipe.phase3.lib.search import deep_step as DS, removal_rules as RR, tests as T   # noqa: E402

S = TA.S                                                    # one state for both modules' fixtures
CELL, LST, SCOPE, LABEL = TA.CELL, TA.LST, TA.SCOPE, TA.LABEL
D1, D2, D3, D4 = TA.D1, TA.D2, TA.D3, TA.D4
D5 = '2025-02-12'
STAGES = ['preflight', 'detect', 'publish']


# ---- fixtures ----------------------------------------------------------------------------------------------------------------
def world(name):
    """A fresh production layout: a collect root (search_run.COLLECT_ROOTS), the chain register's --out under it
    (<label>_collect_chainnode, as COLLECT_ROOT) and the production register (search_run.REGISTER, absolute here) that lists
    the archived bases, as paths.OPS_ROOT's does."""
    w = os.path.join(S['W'], 'worlds', name)
    lab = CFG.search_run.COLLECT_LABEL
    d = dict(root=w, collect=os.path.join(w, 'collect'), reg=os.path.join(w, 'collect', f'{lab}_collect_chainnode'),
             basenode=os.path.join(w, 'collect', f'{lab}_collect_basenode'), ops=os.path.join(w, 'ops', 'published_{stokes}.csv'),
             out=os.path.join(w, 'rebase_out'))
    for p in (os.path.join(d['reg'], 'attempts'), os.path.join(d['basenode'], 'attempts'), os.path.dirname(d['ops']), d['out']):
        os.makedirs(p)
    CFG.search_run.COLLECT_ROOTS = (d['collect'],)
    CFG.search_run.REGISTER = d['ops']                      # os.path.join(OPS_ROOT, an absolute path) = that path
    S['world'] = d
    return d


def _row(path, tag, host):
    with open(path, 'a') as fh:
        fh.write(f'{CELL},{host},{tag}\n')


def base(tag, nights=(D1, D2), adopted=None):
    """The archived base (test_deep_adopted.archived) in the base node's collect root, its overlay, its production
    register row."""
    a = TA.archived(f'{CELL}_I_{tag}', nights=nights)
    d = os.path.join(S['world']['basenode'], 'attempts', os.path.basename(a))
    shutil.move(a, d)
    ov = TA.overlay(d, nights=adopted or nights)
    _row(S['world']['ops'].format(stokes='I'), tag, 'basenode')
    return d, ov


def attempt(tag, nights, ov, rules='adopted', register=True):
    """A step attempt of the chain as the register lists it (records only): its image rows, the record and adoption.json
    it carries (from the overlay; rules other than 'adopted': its own record and no adoption)."""
    d = os.path.join(S['world']['reg'], 'attempts', f'{CELL}_I_{tag}')
    TA._csv(os.path.join(d, 'transients', f'Run_{LABEL}', 'v_deep_images.csv'), T.GIMG_COLS, [TA._gimg(n) for n in nights])
    if rules == 'adopted':
        for k in (RR.RULES_RECORD, RR.ADOPTION_RECORD):
            shutil.copy2(os.path.join(ov, k), os.path.join(d, k))
    else:
        RR.write_attempt_rules(d, rules)
    if register:
        _row(os.path.join(S['world']['reg'], 'published_I.csv'), tag, 'chainnode')
    return d


def refusal(fn, *a, **kw):
    try:
        r = fn(*a, **kw)
    except (Refusal, NoInput) as e:
        return type(e).__name__, str(e)
    return None, r


@contextlib.contextmanager
def kept(path):
    """The file's bytes restored after the block."""
    b = open(path, 'rb').read() if os.path.exists(path) else None
    try:
        yield
    finally:
        if b is None:
            if os.path.exists(path):
                os.remove(path)
        else:
            with open(path, 'wb') as fh:
                fh.write(b)


def prodname(night):
    return f'Red_I_deep_test_LST{LST}_{night.replace("-", "")}.fits'


def archived_frame(night):
    c = CFG
    return os.path.join(c.paths.PHASE3_ARCHIVE_ROOT, LST, night, c.paths.ARCHIVE_RUN, SCOPE, 'I', 'deep', prodname(night))


def write_frame(path, night, data=None, name=True):
    h = fits.Header()
    h['IMGRMS'] = TA.RMS.get(night, 0.01)
    if name:
        h['PRODNAME'] = prodname(night)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fits.writeto(path, np.arange(64, dtype=np.float32).reshape(8, 8) * h['IMGRMS'] if data is None else data, h,
                 overwrite=True)


def engine(target, args=(), **kw):
    """The engine child, faked (test_deep_adopted.fake_engine: the night's rows appended to the attempt's records), with the
    night's residual frame carrying its PRODNAME; the archive copy written as the engine writes it unless its environment
    says P3_ARCHIVE_WRITE=0. ``S['during']``: a hook called with the night first (a register moved during the run)."""
    spec = json.load(open(args[1]))
    night = spec['included_dates'][0]
    env = kw.get('env') or {}
    S['engine_log'].append((night, env.get('P3_ARCHIVE_WRITE'), os.path.basename(kw['cwd'])))
    if S.get('during'):
        S['during'](night)
    time.sleep(1.1)                                          # attempt directories are named by the second
    r = TA.fake_engine(target, args, **kw)
    write_frame(T.frame_path(kw['cwd'], spec['label'], LST, SCOPE, night, 'I'), night)
    if env.get('P3_ARCHIVE_WRITE') != '0':
        write_frame(archived_frame(night), night)
    return r


def engine_env(parent, attempt_, *a, archive_write=None, **k):
    """engine_env faked: the rules, the staging root, and P3_ARCHIVE_WRITE=0 when archive_write is False (as the real one;
    test_a_rebase_never_writes_the_archive checks the real one)."""
    env = {RR.RULES_ENV: CFG.search_detect.REMOVAL_RULES, RR.ELEV_EPOCH_ENV: 'frame', 'P3_STAGING_ROOT': attempt_}
    if archive_write is False and not S.get('env_ignores_archive_write'):
        env['P3_ARCHIVE_WRITE'] = '0'
    return env


def preflight(item, ctx, u=None, fix=False, resume_probe=False):
    """preflight faked for a step of a rebase: the base's checks the real one makes for an append - the superseded check
    through the real deep_step.base_superseded_refusal (a source check: test_the_first_step_exemption_is_exact), the overlay
    and the rules pair, a night already searched - and what stage_detect needs."""
    b = item.base
    f = dict(notes=[], gates=[], label=ctx['label'], base=os.path.join(S['W'], 'coadd', CELL))
    S['preflights'].append((item.step, b, list(item.dates)))
    why = DS.base_superseded_refusal(b, item, ctx, f)
    if why:
        raise Refusal(why)
    ov, why = DS.adopt_overlay(b)
    if why:
        raise Refusal(why)
    why = DS.base_rules_refusal(b, 'once-in-search', overlay=ov)
    if why:
        raise Refusal(why)
    if set(item.dates) & {r['date'] for r in DS._image_rows(b, ctx['label'], item.stokes)}:
        raise Refusal(f'{item.dates} already searched in {b}')
    f.update(base_attempt=b, adopt_overlay=ov)
    return f


def chain_step(prev, night, ov=None):
    """One per-hour append of the chain (the real stage_detect and stage_publish, the faked engine writing the archive), its
    register row in the chain register."""
    ctx = S['ctx']
    old, ctx['out'] = ctx['out'], S['world']['reg']
    try:
        u, f = TA.detect(prev, night, ov, 'chain')
        it = DS.Item(CELL, 'I', 'incremental', dates=[night], base=prev)
        pub = DS.stage_publish(u, it, ctx, f)
        DS.register_row(S['world']['reg'], it, f['att_tag'])
    finally:
        ctx['out'] = old
    return pub


def chain(name, tag):
    """A world whose chain is the archived base (D1, D2) + D3 + D4, appended by the per-hour path."""
    w = world(name)
    b, ov = base(tag)
    s1 = chain_step(b, D3, ov)
    s2 = chain_step(s1, D4)
    w.update(base=b, ov=ov, s1=s1, s2=s2)
    return w


def rebase_ctx(out, **kw):
    return dict(S['ctx'], out=out, rebase=True, rebase_out=S['world']['reg'], dry_run=False, keep_work=False, **kw)


def rebase(out, name, **kw):
    """run_rebase of (CELL, I) into ``out``: (unit, the refusal or None)."""
    os.makedirs(out, exist_ok=True)
    u = S['run'].unit(f'{name}_{len(S["units"])}')
    S['units'].append(u)
    S['engine_log'].clear()
    S['preflights'].clear()
    ctx = rebase_ctx(out, **kw)
    try:
        DS.run_rebase(u, DS.Item(CELL, 'I', 'rebase'), STAGES, ctx)
    except Refusal as e:
        return u, ctx, str(e)
    return u, ctx, None


def tree(d):
    return TA.tree_sha1(d) if os.path.isdir(d) else {}


# ---- 1. the chain -----------------------------------------------------------------------------------------------------------
def test_rebase_chain_reads_one_line_in_register_order():
    w = world('line')
    b, ov = base('20261120T000000')
    attempt('20261121T000000', [D1, D2], ov, rules='once-in-search')         # an earlier search of the cell: skipped
    t1 = attempt('20261201T000000', [D1, D2, D3], ov)
    t2 = attempt('20261202T000000', [D1, D2, D3, D4], ov)
    p = DS.rebase_chain(CELL, 'I', w['reg'], LABEL)
    assert (p['groups'], p['chain'], p['current'], p['current_tag'], p['base'], p['overlay']) == (
        [[D3], [D4]], [t1, t2], t2, '20261202T000000', b, ov), p
    assert p['adoption_sha1'] == RR.file_sha1(os.path.join(ov, RR.ADOPTION_RECORD)) and p['register_out'] == w['reg']
    t2b = attempt('20261203T000000', [D1, D2, D3, D4], ov)                   # the last step's nights published again (a
    p = DS.rebase_chain(CELL, 'I', w['reg'], LABEL)                          # rebase into this register): a redo
    assert p['groups'] == [[D3], [D4]] and p['chain'] == [t1, t2b] and p['current'] == t2b, p
    w = world('line2')                                       # a step of a line the current one left, a two-night step
    b, ov = base('20261120T010000')
    t1 = attempt('20261201T010000', [D1, D2, D3], ov)
    attempt('20261201T020000', [D1, D2, D3, D5], ov)         # rolled back: D5 is not in the current attempt
    t3 = attempt('20261201T030000', [D1, D2, D3, D4, '2025-02-13'], ov)
    p = DS.rebase_chain(CELL, 'I', w['reg'], LABEL)
    assert p['groups'] == [[D3], [D4, '2025-02-13']] and p['chain'] == [t1, t3], p
    w = world('no_image_row')                                # an adopted night without an image row (08h 50MHz I 2024-12-27)
    b, ov = base('20261120T020000', nights=(D1,), adopted=(D1, D2))
    t1 = attempt('20261201T040000', [D1, D3], ov)
    p = DS.rebase_chain(CELL, 'I', w['reg'], LABEL)
    assert p['groups'] == [[D3]] and p['chain'] == [t1], p


def test_rebase_chain_refuses_what_it_cannot_read_as_one_line():
    def no(name, needle, setup, kind='Refusal'):
        w = world(name)
        setup(w)
        k, why = refusal(DS.rebase_chain, CELL, 'I', w['reg'], LABEL)
        assert k == kind and needle in why, (name, k, why)
    tags = iter(f'202611{d:02d}T030000' for d in range(1, 30))

    def two_lines(w):
        b, ov = base(next(tags))
        attempt('20261205T000000', [D1, D2, D3], ov)
        attempt('20261205T010000', [D1, D2, D4], ov)
        attempt('20261205T020000', [D1, D2, D3, D4], ov)
    no('two_lines', 'neither contains the other', two_lines)

    def rolled_back(w):
        b, ov = base(next(tags))
        attempt('20261205T000000', [D1, D2, D3], ov)
        attempt('20261205T010000', [D1, D2, D3, D4], ov)
        attempt('20261205T020000', [D1, D2, D3], ov)          # step 1 again after step 2, then step 2 again
        attempt('20261205T030000', [D1, D2, D3, D4], ov)
    no('rolled_back', 'holds fewer nights than', rolled_back)

    def missing(w):
        b, ov = base(next(tags))
        attempt('20261205T000000', [D1, D2, D3], ov)
        _row(os.path.join(w['reg'], 'published_I.csv'), '20261205T010000', 'chainnode')
        attempt('20261205T020000', [D1, D2, D3, D4], ov)
    no('missing_dir', 'which is not at', missing)

    def not_adopted(w):
        b, ov = base(next(tags))
        attempt('20261205T000000', [D1, D2, D3], ov, rules='once-in-search')
    no('not_adopted', 'not an append chain on an adopted base', not_adopted)

    def other_bytes(w):
        b, ov = base(next(tags))
        d = attempt('20261205T000000', [D1, D2, D3], ov)
        ad = json.load(open(os.path.join(d, RR.ADOPTION_RECORD)))
        with open(os.path.join(d, RR.ADOPTION_RECORD), 'w') as fh:        # the same record, other bytes
            json.dump(ad, fh, indent=1)
    no('other_bytes', 'not its overlay', other_bytes)

    def adopted_appended(w):
        b, ov = base(next(tags), nights=(D1,), adopted=(D1, D2))
        attempt('20261205T000000', [D1, D2, D3], ov)
    no('adopted_appended', 'an adopted night is never appended', adopted_appended)

    def base_night_missing(w):
        b, ov = base(next(tags))
        attempt('20261205T000000', [D1, D3], ov)
    no('base_night_missing', 'does not hold every adopted night', base_night_missing)

    no('no_row', 'no row in the chain register', lambda w: base(next(tags)))

    def nothing_appended(w):
        b, ov = base(next(tags))
        attempt('20261205T000000', [D1, D2], ov)
    no('nothing_appended', 'nothing to rebase', nothing_appended, kind='NoInput')


# ---- 2. the first step's exemption ------------------------------------------------------------------------------------------
def test_the_first_step_exemption_is_exact():
    w = world('exempt')
    b, ov = base('20261122T000000')
    attempt('20261206T000000', [D1, D2, D3], ov)
    t2 = attempt('20261206T010000', [D1, D2, D3, D4], ov)
    plan = DS.rebase_chain(CELL, 'I', w['reg'], LABEL)

    def step(k, base_=b, p=plan):
        it = DS.Item(CELL, 'I', 'incremental', dates=[D3], base=base_)
        it.rebase, it.step = p, k
        return it
    ctx = dict(out=os.path.join(w['root'], 'scratch_out'), label=LABEL)
    os.makedirs(ctx['out'])
    assert DS.rebase_base_refusal(b, step(0), ctx) is None
    f = dict(gates=[])
    assert DS.base_superseded_refusal(b, step(0), ctx, f) is None and len(f['gates']) == 1 and f['gates'][0][1] is True, f
    assert DS.base_superseded_refusal(b, step(0), dict(ctx, out=w['reg']), dict(gates=[])) is None   # --out the chain's own
    # every later step and every append that is not a rebase keeps the superseded check (the chain register as --out)
    why = DS.base_superseded_refusal(b, step(1), dict(ctx, out=w['reg']), dict(gates=[]))
    assert why and 'is superseded' in why and t2 in why, why
    plain = DS.Item(CELL, 'I', 'incremental', dates=[D3], base=b)
    why = DS.base_superseded_refusal(b, plain, dict(ctx, out=w['reg']), dict(gates=[]))
    assert why and 'is superseded' in why, why
    src = inspect.getsource(S['real_preflight'])           # preflight's only superseded check is the helper's
    assert 'why = base_superseded_refusal(b, item, ctx, f)' in src and 'superseded_by(' not in src, 'preflight'

    def no(needle, *a):
        f = dict(gates=[])
        why = DS.base_superseded_refusal(*a, f)
        assert why and needle in why and '--rebase-adopted' in why and f['gates'][0][1] is False, (needle, why)
    other = os.path.join(w['root'], 'elsewhere', os.path.basename(b))   # another directory of the same name
    shutil.copytree(b, other, symlinks=True)
    no('is not the planned adopted base', other, step(0), ctx)
    reg = os.path.join(w['reg'], 'published_I.csv')
    with kept(reg):                                         # the chain register moved on after planning
        attempt('20261206T020000', [D1, D2, D3, D4, D5], ov)
        no('superseding', b, step(0), ctx)
    with kept(w['ops'].format(stokes='I')):                 # no register lists the base: nothing supersedes it
        open(w['ops'].format(stokes='I'), 'w').close()
        no('has nothing superseding', b, step(0), ctx)
    o2 = os.path.join(w['root'], 'out2')                    # an --out register whose current attempt is another one
    os.makedirs(os.path.join(o2, 'attempts', f'{CELL}_I_20261207T000000'))
    _row(os.path.join(o2, 'published_I.csv'), '20261207T000000', 'x')
    no('the register of --out', b, step(0), dict(ctx, out=o2))
    fnp = os.path.join(ov, 'transients', f'Run_{LABEL}', RR.FRAME_NOISE)
    with kept(fnp):                                          # the overlay changed after planning
        with open(fnp, 'a') as fh:
            fh.write('x\n')
        no('its overlay is not the planned', b, step(0), ctx)
    no('is not the adoption.json the chain carries', b, step(0, p=dict(plan, adoption_sha1='0' * 40)), ctx)
    assert DS.base_superseded_refusal(b, step(0), ctx, dict(gates=[])) is None     # all restored: exact again


# ---- 3. the register head ----------------------------------------------------------------------------------------------------
def test_the_publish_refuses_a_moved_register_head():
    w = world('head')
    b, ov = base('20261123T000000')
    attempt('20261208T000000', [D1, D2, D3], ov)
    attempt('20261208T010000', [D1, D2, D3, D4], ov)
    plan = DS.rebase_chain(CELL, 'I', w['reg'], LABEL)
    it = DS.Item(CELL, 'I', 'incremental', dates=[D4], base='/x')
    it.rebase, it.step = plan, 1
    assert DS.rebase_head_moved(it) is None
    reg = os.path.join(w['reg'], 'published_I.csv')
    attempt('20261208T020000', [D1, D2, D3, D4, D5], ov)   # the per-hour search appended meanwhile
    why = DS.rebase_head_moved(it)
    assert why and '20261208T020000' in why and 'REFUSING the publish' in why, why
    before = open(reg).read()
    k, why = refusal(DS.register_row, w['reg'], it, '20261219T000000', dest='/x/attempts/a')
    assert k == 'Refusal' and 'has no row' in why and '/x/attempts/a.unregistered' in why and open(reg).read() == before, why
    lk = open(reg + '.lock', 'a')                            # the register's lock released after the refusal
    fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
    fcntl.flock(lk, fcntl.LOCK_UN)
    lk.close()
    os.makedirs(os.path.join(w['root'], 'other_out'))
    DS.register_row(os.path.join(w['root'], 'other_out'), it, '20261219T000000')   # another register: no head check
    assert open(os.path.join(w['root'], 'other_out', 'published_I.csv')).read().endswith(',20261219T000000\n')
    it.rebase = dict(plan, current_tag='20261208T020000')   # planned from the head: appended
    DS.register_row(w['reg'], it, '20261219T000001', dest='/x')
    assert open(reg).read().splitlines()[-1] == f'{CELL},{DS._host()},20261219T000001'
    src = inspect.getsource(DS.after_detect)
    assert src.index('why = rebase_head_moved(item)') < src.index('dest = stage_publish(u, item, ctx, f, sides=copies)')
    assert 'register_row(ctx[\'out\'], item, f[\'att_tag\'], dest=dest)' in src


# ---- 4. the archive check ---------------------------------------------------------------------------------------------------
def test_rebase_frames_compares_pixel_for_pixel():
    att = os.path.join(S['W'], 'frames_att')
    for n in (D3, D4):
        write_frame(T.frame_path(att, LABEL, LST, SCOPE, n, 'I'), n)
        write_frame(archived_frame(n), n)
    got = DS.rebase_frames(att, CELL, 'I', [D3, D4], LABEL)
    assert [(x[0], x[3]) for x in got] == [(D3, True), (D4, True)] and got[0][2] == archived_frame(D3), got
    a = archived_frame(D4)
    with kept(a):
        d = np.arange(64, dtype=np.float32).reshape(8, 8) * TA.RMS[D4]
        d[3, 5] += 1e-7
        write_frame(a, D4, data=d)
        x = DS.rebase_frames(att, CELL, 'I', [D4], LABEL)[0]
        assert not x[3] and '1 of 64 pixel(s) differ' in x[4], x
        write_frame(a, D4, data=(np.arange(64).reshape(8, 8) * TA.RMS[D4]).astype(np.float64))
        x = DS.rebase_frames(att, CELL, 'I', [D4], LABEL)[0]
        assert not x[3] and 'f8' in x[4], x
        write_frame(a, D4)
        fits.append(a, np.zeros((2, 2), np.float32))           # an extension HDU more than the frame
        x = DS.rebase_frames(att, CELL, 'I', [D4], LABEL)[0]
        assert not x[3] and 'HDUs' in x[4], x
        os.remove(a)
        x = DS.rebase_frames(att, CELL, 'I', [D4], LABEL)[0]
        assert not x[3] and x[4] == 'no archived frame', x
    nan = np.arange(64, dtype=np.float32).reshape(8, 8)
    nan[0, 0] = np.nan                                       # a NaN where both have one: equal
    write_frame(T.frame_path(att, LABEL, LST, SCOPE, D3, 'I'), D3, data=nan)
    with kept(archived_frame(D3)):
        write_frame(archived_frame(D3), D3, data=nan.copy())
        assert DS.rebase_frames(att, CELL, 'I', [D3], LABEL)[0][3]
    write_frame(T.frame_path(att, LABEL, LST, SCOPE, D4, 'I'), D4, name=False)
    x = DS.rebase_frames(att, CELL, 'I', [D4], LABEL)[0]
    assert not x[3] and x[4] == 'no PRODNAME', x
    x = DS.rebase_frames(att, CELL, 'I', [D5], LABEL)
    assert len(x) == 1 and not x[0][3] and 'no frame of the night' in x[0][4], x
    src = inspect.getsource(DS.rebase_frames)
    assert 'memmap=False' in src and 'mmap' not in src.replace('memmap=False', ''), 'ordinary reads only'


# ---- 5. the archive is never written ----------------------------------------------------------------------------------------
def test_a_rebase_never_writes_the_archive():
    assert CFG.search_inputs.ARCHIVE_WRITE is True
    assert DS.archive_write({}) is True and DS.archive_write(dict(rebase=False)) is True
    assert DS.archive_write(dict(rebase=True)) is False
    real, interp = S['real_engine_env'], legacy.interpreter
    legacy.interpreter = lambda name: f'/x/python_{name}'     # the site file's interpreters (none in CI)
    try:
        env = real('/x/coadd', '/x/att', '/x/flow', 'P3S5', '/x/arch', '/x/tmp', archive_write=False)
        assert env.get('P3_ARCHIVE_WRITE') == '0' and 'P3_ARCHIVE_RECORD' not in env, env.get('P3_ARCHIVE_WRITE')
        env = real('/x/coadd', '/x/att', '/x/flow', 'P3S5', '/x/arch', '/x/tmp')
        assert 'P3_ARCHIVE_WRITE' not in env, env.get('P3_ARCHIVE_WRITE')
    finally:
        legacy.interpreter = interp
    world('never_writes')
    b, ov = base('20261124T000000')
    calls = S['calls']
    S['env_ignores_archive_write'] = True                    # an engine environment that would write the archive
    try:
        u = S['run'].unit('never_writes')
        f = dict(base=os.path.join(S['W'], 'coadd', CELL), base_attempt=b, adopt_overlay=ov)
        k, why = refusal(DS.stage_detect, u, DS.Item(CELL, 'I', 'incremental', dates=[D3]), dict(S['ctx'], rebase=True), f)
    finally:
        S.pop('env_ignores_archive_write')
    assert k == 'Refusal' and 'P3_ARCHIVE_WRITE' in why and S['calls'] == calls, (k, why)
    src = inspect.getsource(DS.stage_detect)
    assert 'aw = archive_write(ctx)' in src and 'archive_write=aw)' in src
    assert 'gate_g3(out, archive=not rebase)' in inspect.getsource(DS.run)


# ---- 6. run_rebase end to end -----------------------------------------------------------------------------------------------
def test_run_rebase_end_to_end():
    w = chain('e2e', '20261125T000000')
    reg = os.path.join(w['reg'], 'published_I.csv')
    arch = os.path.join(CFG.paths.PHASE3_ARCHIVE_ROOT, LST)
    before = dict(arch=tree(arch), reg=open(reg).read(), base=tree(w['base']), ov=tree(w['ov']), s1=tree(w['s1']),
                  s2=tree(w['s2']))
    assert len([x for x in before['arch'] if x.endswith('.fits')]) == 2, before['arch']
    out = os.path.join(w['root'], 'out_ok')
    verifies = len(S['verified'])
    u, ctx, why = rebase(out, 'e2e')
    assert why is None, why
    rb = u.meta['rebase']
    assert [(n, aw) for n, aw, _a in S['engine_log']] == [(D3, '0'), (D4, '0')], S['engine_log']
    inter = os.path.join(ctx['tmp'], 'rebase')
    assert S['preflights'][0] == (0, w['base'], [D3]), S['preflights']
    assert S['preflights'][1][0] == 1 and S['preflights'][1][1].startswith(inter + '/') and S['preflights'][1][2] == [D4]
    assert len(S['verified']) == verifies + 1, 'the intermediate step was not verified'
    pub = rb['published']
    assert os.listdir(os.path.join(out, 'attempts')) == [os.path.basename(pub)], os.listdir(os.path.join(out, 'attempts'))
    assert open(os.path.join(out, 'published_I.csv')).read().splitlines() == [
        f'{CELL},{DS._host()},{os.path.basename(pub).rsplit("_", 1)[1]}']
    assert rb['groups'] == [[D3], [D4]] and rb['chain'] == [w['s1'], w['s2']] and rb['current'] == w['s2']
    assert [x[3] for x in rb['archive_frames']] == [True, True], rb['archive_frames']
    assert any(t['name'] == 'search.rebase_frames_equal_archive' and t['passed'] and t['value'] == 2 for t in u.tests)
    after = dict(arch=tree(arch), reg=open(reg).read(), base=tree(w['base']), ov=tree(w['ov']), s1=tree(w['s1']),
                 s2=tree(w['s2']))
    assert after == before, [k for k in before if before[k] != after[k]]
    rp, rc = (os.path.join(x, 'transients', f'Run_{LABEL}') for x in (pub, w['s2']))
    for n in ('v_deep_images.csv', 'v_deep_ledger.csv', 'search_table_record.csv', 'master_catalog.csv'):
        assert RR.file_sha1(os.path.join(rp, n)) == RR.file_sha1(os.path.join(rc, n)), n
    fa, fb = (list(csv.reader(open(os.path.join(x, RR.FRAME_NOISE)))) for x in (rp, rc))
    assert [r[:-1] for r in fa] == [r[:-1] for r in fb] and len(fa) == 5, (fa, fb)   # the attempt column names each its own
    for k in (RR.RULES_RECORD, RR.ADOPTION_RECORD):
        assert RR.file_sha1(os.path.join(pub, k)) == RR.file_sha1(os.path.join(w['ov'], k)), k
    assert RR.attempt_rules(pub) == {'rules': 'adopted', 'version': RR.ADOPTED_VERSION}
    for n in (D3, D4):
        p = T.frame_path(pub, LABEL, LST, SCOPE, n, 'I')
        assert RR.file_sha1(p) == RR.file_sha1(T.frame_path(w['s2'], LABEL, LST, SCOPE, n, 'I')), n
    assert not os.listdir(inter), os.listdir(inter)          # the private steps removed
    assert not os.path.exists(rb['steps'][0]['staged']), rb['steps'][0]['staged']
    print(f'      {os.path.basename(w["s2"])} = {os.path.basename(w["base"])} + {rb["groups"]}: rebased to '
          f'{os.path.basename(pub)}, engine {S["engine_log"]}, 2 of 2 frames equal their archived copy; records '
          f'byte-identical; archive, chain register, base, overlay and chain attempts unchanged', flush=True)


def test_a_rebase_refuses_an_unequal_frame_or_a_moved_head_publishing_nothing():
    w = chain('e2e_refusals', '20261126T000000')
    reg = os.path.join(w['reg'], 'published_I.csv')
    a = archived_frame(D3)
    with kept(a):
        d = np.arange(64, dtype=np.float32).reshape(8, 8) * TA.RMS[D3]
        d[7, 7] = 99.0
        write_frame(a, D3, data=d)
        out = os.path.join(w['root'], 'out_frame')
        u, ctx, why = rebase(out, 'frame')
    assert why and 'not their archived copy pixel for pixel' in why and D3 in why, why
    assert not os.path.isdir(os.path.join(out, 'attempts')) or not os.listdir(os.path.join(out, 'attempts'))
    assert not os.path.exists(os.path.join(out, 'published_I.csv'))
    assert any(t['name'] == 'search.rebase_frames_equal_archive' and not t['passed'] for t in u.tests)
    st = u.meta['rebase']['steps']
    assert not os.listdir(os.path.join(ctx['tmp'], 'rebase')) and not os.path.exists(st[0]['staged']), 'private steps kept'
    with kept(reg):
        S['during'] = lambda night: night == D4 and _row(reg, os.path.basename(w['s1']).rsplit('_', 1)[1], 'chainnode')
        try:
            out = os.path.join(w['root'], 'out_head')
            u, ctx, why = rebase(out, 'head')
        finally:
            S.pop('during')
    assert why and 'REFUSING the publish' in why, why
    assert not os.listdir(os.path.join(ctx['tmp'], 'rebase')), 'private steps kept'
    assert not os.path.isdir(os.path.join(out, 'attempts')) or not os.listdir(os.path.join(out, 'attempts'))
    assert not os.path.exists(os.path.join(out, 'published_I.csv'))
    u, ctx, why = rebase(w['reg'], 'into_chain')            # production's layout: --out is the chain register's
    assert why is None, why
    pub = u.meta['rebase']['published']
    assert open(reg).read().splitlines()[-1].endswith(os.path.basename(pub).rsplit('_', 1)[1])
    p = DS.rebase_chain(CELL, 'I', w['reg'], LABEL)          # the next plan: the rebased attempt, a redo of the last step
    assert p['current'] == pub and p['chain'] == [w['s1'], pub] and p['groups'] == [[D3], [D4]], p


# ---- 7. the wiring ----------------------------------------------------------------------------------------------------------
def test_the_wiring():
    class A:
        stokes = 'I,V'; cells = '12h_Red'; lsts = None; epochs = None; nights = None; scopes = None; exclude_cells = None
        replay_attempt = None; rebase_adopted = True
    it = DS.plan_items(A, list(CFG.search.STAGES))
    assert [(i.name, i.mode, i.rebase, i.step) for i in it] == [('12h_Red_V_rebase', 'rebase', None, None),
                                                               ('12h_Red_I_rebase', 'rebase', None, None)], [i.name for i in it]
    for k, v in (('epochs', '12h_2025-05-10'), ('nights', '2025-05-10'), ('replay_attempt', 'published')):
        B = type('B', (A,), {k: v})
        try:
            DS.plan_items(B, list(CFG.search.STAGES))
            raise AssertionError(f'--rebase-adopted with --{k} accepted')
        except ValueError as e:
            assert '--rebase-adopted' in str(e), e
    src = inspect.getsource(DS.run)
    for s in ("if rebase and run.resume:\n        raise Refusal('--rebase-adopted with --resume", 'rebase_out=default_out(args) if rebase else None',
              "it.mode not in ('replay', 'rebase')", 'with cell_lock(ctx, it):\n                run_unit(u, it, stages, ctx)'):
        assert s in src, s
    assert "if item.mode == 'rebase':" in inspect.getsource(DS.run_unit)
    ctx = dict(dry_run=False, flow_root=os.path.join(S['W'], 'lockroot'))
    os.makedirs(ctx['flow_root'])
    with DS.cell_lock(ctx, DS.Item(CELL, 'I', 'rebase')):   # the per-hour append's lock: <flow root>/.<cell>.search.lock
        with open(os.path.join(ctx['flow_root'], f'.{CELL}.search.lock'), 'a') as fh:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                raise AssertionError('a rebase unit took no cell lock')
            except BlockingIOError:
                pass
    assert DS.REBASE_KEY == 'search:deep:rebase' and CLI.PERHOUR_BACKFILLS[DS.REBASE_KEY] == (
        'search', ('--tier', 'deep', '--rebase-adopted'))


TESTS = [test_rebase_chain_reads_one_line_in_register_order, test_rebase_chain_refuses_what_it_cannot_read_as_one_line,
         test_the_first_step_exemption_is_exact, test_the_publish_refuses_a_moved_register_head,
         test_rebase_frames_compares_pixel_for_pixel, test_a_rebase_never_writes_the_archive, test_run_rebase_end_to_end,
         test_a_rebase_refuses_an_unequal_frame_or_a_moved_head_publishing_nothing, test_the_wiring]


def main():
    want = set(sys.argv[1:])
    run = [t for t in TESTS if not want or t.__name__ in want]
    W = tempfile.mkdtemp(prefix='exopipe3_deep_rebase_', dir=os.environ.get('EXOPIPE3_TEST_SCRATCH') or None)
    S.update(W=W, ADOPT=os.path.join(W, 'adopt'), calls=0, units=[], engine_log=[], preflights=[], verified=[])
    S['ctx'] = dict(attempts=os.path.join(W, 'stage', 'attempts'), tmp=os.path.join(W, 'stage', 'tmp'),
                    flow_root=os.path.join(W, 'flow'), archive_root=os.path.join(W, 'archive_mirror'), label=LABEL,
                    out=os.path.join(W, 'out'), launch=(1795737600.0, '20261127'))
    for d in (S['ctx']['attempts'], S['ctx']['tmp'], S['ctx']['flow_root'], S['ADOPT']):
        os.makedirs(d)
    sr, pa = CFG.search_run, CFG.paths
    saved = (legacy.run, DS.engine_env, DS.engine_tmpdir, DS.preflight, DS.add_inputs, DS.stage_verify,
             sr.COLLECT_ROOTS, sr.REGISTER, pa.PHASE3_ARCHIVE_ROOT)
    S['real_engine_env'], S['real_preflight'] = DS.engine_env, DS.preflight
    legacy.run = engine
    DS.engine_env = engine_env
    DS.engine_tmpdir = lambda root, tag: tempfile.mkdtemp(prefix='e3_', dir=W)
    DS.preflight = preflight
    DS.add_inputs = lambda u, item, f: None
    DS.stage_verify = lambda u, item, ctx, f, outs, sides, raise_on_fail=True: S['verified'].append(f['attempt']) or {}
    failed = 0
    try:
        CFG.authorize(out=W)
        CFG.set('search_run.ADOPT_ROOT', S['ADOPT'])
        pa.PHASE3_ARCHIVE_ROOT = os.path.join(W, 'archive_prod')
        S['run'] = record.Run('search', ['test'], os.path.join(W, 'run_out'), CFG, dry_run=True)
        for t in run:
            try:
                t()
                print(f'PASS  {t.__name__}', flush=True)
            except Exception as e:             # noqa: BLE001 (a failing test is reported, the others still run)
                failed += 1
                import traceback
                traceback.print_exc()
                print(f'FAIL  {t.__name__}: {type(e).__name__}: {e}', flush=True)
    finally:
        (legacy.run, DS.engine_env, DS.engine_tmpdir, DS.preflight, DS.add_inputs, DS.stage_verify,
         sr.COLLECT_ROOTS, sr.REGISTER, pa.PHASE3_ARCHIVE_ROOT) = saved
        CFG.reset()
        shutil.rmtree(W, ignore_errors=True)
    print(f'{len(run) - failed}/{len(run)} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
