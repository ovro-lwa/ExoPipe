#!/usr/bin/env python3
"""STANDING TEST - option B, step 1: a deep append onto an adopted archived attempt (data-free).

Ruling R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED ("B approved."); design plan/designs/
OPTION_B_DEEP_ADOPT_DESIGN_DRAFT_20261214.md, sections (a), (b) and (d) step 1. A published production attempt is adopted,
not re-searched: its adoption overlay (search_run.ADOPT_ROOT/<attempt name>/: search_rules.json 'adopted' b02-3d,
adoption.json, reproduction.json, transients/Run_<label>/ records) is laid into the copy the first append makes; the
nights appended are searched under 'once-in-search'; the archived attempt is never written, the overlay never rewritten.
Checks:
  1. removal_rules.attempt_rules reads 'adopted' at b02-3d only with an adoption.json beside it (none, a malformed one, or
     another version refuses); SEARCH_RULES (the config's values) is unchanged - 'adopted' is a recorded value only;
  2. deep_step.base_rules_refusal: an adopted base (or a production base with its overlay) takes an append under
     {once-in-search, b02-3d} only; a production base without an overlay refuses naming the adopt stage; an adopted base
     at another rules version refuses (re-adopt); an overlay on a base with its own record refuses;
  3. deep_step.adopt_overlay: none -> none; an overlay naming another attempt, a changed overlay file, a changed archived
     record or an overlay that is a symbolic link refuses;
  4. the first append (deep_step.stage_detect with the engine child faked, then stage_publish): the overlay laid into the
     copy byte for byte, the attempt's record the BASE's 'adopted' (not the engine's 'once-in-search'), the frame-noise
     growth check run, the content tests passing - search_table_record applied 0 on the adopted nights, 1 on the appended
     one; the archived attempt and the overlay byte-identical before and after (sha1 of every file); the publish carries
     the adoption;
  5. a second append onto the published adopted attempt (no overlay any more): the record stays 'adopted', applied per night;
  6. the search_table_record content test fails applied 1 on an adopted night, 0 on an appended night, and an 'adopted'
     attempt without its adoption.json;
  7. a symbolic link where the append writes (a record file the engine appends to; a residual-frame directory, also on a
     base that is not adopted) refuses before the engine starts, the link's target unchanged;
  8. an archived attempt changed after the adoption refuses at the copy (and adopt_overlay asks to re-adopt);
  9. an append onto an adopted base after RULES_VERSION moved on refuses before the engine starts.
NOT covered here: the preflight end to end (it needs a deep cell's co-adds, masters and the register: deep_step.preflight
calls adopt_overlay and base_rules_refusal, which are tested at function level, plus a source check of its call), and the
real engine child (deep_search.py, faked by a function that appends one night's rows as the engine's writers do).
Run:  python tests/test_deep_adopted.py [test_name ...]
"""
import csv
import inspect
import json
import os
import shutil
import sys
import tempfile
import time

os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exopipe.phase3.config import CFG                      # noqa: E402
from exopipe.phase3.core import legacy, record, validate   # noqa: E402
from exopipe.phase3.core.legacy import LegacyResult        # noqa: E402
from exopipe.phase3.core.record import Refusal             # noqa: E402
from exopipe.phase3.lib.search import deep_step as DS, gate_population as GP, removal_rules as RR, tests as T   # noqa: E402

CELL, LST, SCOPE, LABEL = '10h_Red', '10h', 'Red', 'P3S5'
ATT = f'{CELL}_I_20261112T024207'                  # the archived attempt (named as the published ones)
D1, D2 = '2025-01-04', '2025-01-05'                # its nights (adopted)
D3, D4 = '2025-02-10', '2025-02-11'                # the nights appended (first, second append)
RMS = {D1: 0.0125, D2: 0.013, D3: 0.012, D4: 0.0115}
S = {}                                             # the run's state: W (scratch), ADOPT, ctx, the engine calls, the first append


# ---- fixtures ----------------------------------------------------------------------------------------------------------------
def _csv(p, header, rows):
    """Append ``rows`` to ``p``, its header first when the file is new (the engine's writers' rule)."""
    os.makedirs(os.path.dirname(p), exist_ok=True)
    new = not os.path.exists(p)
    with open(p, 'a', newline='') as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(header)
        w.writerows(rows)


def _frame(path, rms):
    import numpy as np
    from astropy.io import fits
    os.makedirs(os.path.dirname(path), exist_ok=True)
    h = fits.Header()
    h['IMGRMS'] = rms
    fits.writeto(path, np.zeros((8, 8), np.float32), h, overwrite=True)


def _gled(date, px, py, veto='', final=1):
    g = dict.fromkeys(T.GLED_COLS, '')
    g.update(lst=LST, scope=SCOPE, stokes='I', date=date, pix_x=px, pix_y=py, snr=8.0, final=final, veto_reason=veto,
             morph_pass=1)
    return [g[c] for c in T.GLED_COLS]


def _str(date, px, py, cut, applied):
    return [LST, SCOPE, 'I', date, '', '', px, py, 8.0, int(cut), 'table: parent S=40.0 Jy at 0.8 beams' if cut else '',
            RMS[date], 0.15, applied]


def _cat(date, i):
    r = dict.fromkeys(T.CAT_FIELDS, '')
    r.update(cand_id=f'ID_{LST}_{date}_{SCOPE}_{i:04d}', lst=LST, date=date, band=SCOPE, stokes='I', cadence='deep', snr=8.0)
    return [r[c] for c in T.CAT_FIELDS]


def _gimg(date):
    return [LST, SCOPE, 'I', date, 3, 2, '', 2, 1, 4, 25.0]


def _fn(date, admitted, population, attempt):
    return [LST, SCOPE, 'I', date, repr(RMS[date]), admitted, population, '', '', '', attempt]


def archived(name=ATT, nights=(D1, D2)):
    """A published production attempt (no search_rules.json): its records with the table verdicts recorded (applied 0), a
    beam refusal, the sigma stack, the residual frames with IMGRMS, the cell log."""
    a = os.path.join(S['W'], 'archive', 'attempts', name)
    rd = os.path.join(a, 'transients', f'Run_{LABEL}')
    _csv(os.path.join(rd, 'master_catalog.csv'), T.CAT_FIELDS, [_cat(D1, 0)])
    _csv(os.path.join(rd, 'v_deep_ledger.csv'), T.GLED_COLS, [_gled(D1, 10, 11), _gled(D1, 12, 13, 'mstruct_I', 0),
                                                              _gled(D2, 20, 21)])
    _csv(os.path.join(rd, 'v_deep_images.csv'), T.GIMG_COLS, [_gimg(d) for d in nights])
    _csv(os.path.join(rd, 'search_table_record.csv'), T.STR_COLS, [_str(D1, 10, 11, 0, 0), _str(D1, 12, 13, 1, 0)])
    os.makedirs(os.path.join(rd, 'refusals'))
    with open(os.path.join(rd, 'refusals', f'{CELL}_beam_excluded.csv'), 'w') as fh:
        fh.write(f'{LST},{SCOPE},2024-12-28,1.62,1.5,{name.rsplit("_", 1)[1]}\n')
    _frame(os.path.join(rd, 'sigstack', f'{CELL}_I_sigstack.fits'), 0.01)
    for d in nights:
        _frame(T.frame_path(a, LABEL, LST, SCOPE, d, 'I'), RMS[d])
    with open(os.path.join(a, f'{CELL}.log'), 'w') as fh:
        fh.write('the archived search\n')
    return a


def overlay(a, names=None, nights=(D1, D2)):
    """The adoption overlay of ``a`` at ADOPT_ROOT/<its name> (what the adopt stage writes, step 2): the record 'adopted',
    the reproduction, the frame noise, the frozen beam population, the data_decisions refusals, adoption.json last.
    ``names``: the archived attempt its adoption.json names (default ``a``)."""
    name = os.path.basename(a)
    ov = os.path.join(S['ADOPT'], name)
    rd = os.path.join(ov, 'transients', f'Run_{LABEL}')
    os.makedirs(os.path.join(rd, 'refusals'))
    with open(os.path.join(ov, RR.RULES_RECORD), 'w') as fh:
        json.dump({'rules': 'adopted', 'version': RR.ADOPTED_VERSION}, fh)
    with open(os.path.join(ov, RR.REPRODUCTION_RECORD), 'w') as fh:
        json.dump({'comparisons': 'test fixture'}, fh)
    _csv(os.path.join(rd, RR.FRAME_NOISE), RR.FRAME_NOISE_COLS, [_fn(d, 1, 1, name) for d in nights])
    _csv(os.path.join(rd, GP.FILE), GP.COLS, [GP.row(LST, SCOPE, 'beam', list(nights), 9.5, 1.5, 2, 'applied', 'backfill', name)])
    with open(os.path.join(rd, 'refusals', f'{CELL}_datadecisions_excluded.csv'), 'w') as fh:
        fh.write(f'{LST},{SCOPE},2024-12-30,{name}\n')
    ad = dict(archived_attempt=names or a, archived_sha1={k: RR.file_sha1(p) for k, p in RR.archived_records(a).items()},
              overlay=ov, overlay_sha1={k: RR.file_sha1(os.path.join(ov, k)) for k in RR.overlay_files(ov)},
              adopted_nights={'I': list(nights)}, code_commit='0123abcd', reproduction={'compared': len(nights)})
    with open(os.path.join(ov, RR.ADOPTION_RECORD), 'w') as fh:
        json.dump(ad, fh)
    return ov


def tree_sha1(d):
    """{relative path: sha1, or ('link', target)} of every entry below ``d`` that is not a directory (links included)."""
    out = {}
    for dp, dns, fns in os.walk(d):
        for n in fns + [x for x in dns if os.path.islink(os.path.join(dp, x))]:
            p = os.path.join(dp, n)
            out[os.path.relpath(p, d)] = ('link', os.readlink(p)) if os.path.islink(p) else RR.file_sha1(p)
    return out


def fake_engine(target, args=(), **kw):
    """The engine child, faked: appends its night's rows to the records in the attempt (cwd) as the engine's writers do -
    the catalog, the gate ledger (one 'table' veto, one final), the image ledger, the table record (applied 1: searched
    under 'once-in-search'), the frame noise - and writes the night's frame; then a done result."""
    spec = json.load(open(args[1]))
    att, night = kw['cwd'], spec['included_dates'][0]
    rd = os.path.join(att, 'transients', f'Run_{spec["label"]}')
    S['calls'] += 1
    _csv(os.path.join(rd, 'master_catalog.csv'), T.CAT_FIELDS, [_cat(night, 0)])
    _csv(os.path.join(rd, 'v_deep_ledger.csv'), T.GLED_COLS, [_gled(night, 30, 31, 'table', 0), _gled(night, 32, 33)])
    _csv(os.path.join(rd, 'v_deep_images.csv'), T.GIMG_COLS, [_gimg(night)])
    _csv(os.path.join(rd, 'search_table_record.csv'), T.STR_COLS, [_str(night, 30, 31, 1, 1), _str(night, 32, 33, 0, 1)])
    _csv(os.path.join(rd, RR.FRAME_NOISE), RR.FRAME_NOISE_COLS, [_fn(night, 1, 0, os.path.basename(att))])
    _frame(T.frame_path(att, spec['label'], LST, SCOPE, night, 'I'), RMS[night])
    with open(kw['log'], 'a') as fh:
        fh.write('fake engine\n')
    with open(spec['result'], 'w') as fh:
        json.dump({'status': 'done'}, fh)
    return LegacyResult(0, kw['log'], '', {}, False, '', 0.0, [])


def detect(base, night, ov=None, name='u'):
    """stage_detect of an append of ``night`` onto ``base`` with what preflight resolved (its overlay ``ov``)."""
    time.sleep(1.1)                              # attempt directories are named by the second
    u = S['run'].unit(f'{name}_{len(S["units"])}')
    S['units'].append(u)
    f = dict(base=os.path.join(S['W'], 'coadd', CELL), base_attempt=base, adopt_overlay=ov)
    DS.stage_detect(u, DS.Item(CELL, 'I', 'incremental', dates=[night]), S['ctx'], f)
    return u, f


def content(cls, path, **ctx):
    rs = validate.run(cls, path, **ctx)
    return all(r['passed'] for r in rs), '; '.join(f"{r['name']}={r['passed']}:{str(r['detail'])[:300]}" for r in rs)


def first_append():
    """The first append onto the adopted ATT (preflight's resolution, stage_detect, stage_publish), once per run."""
    if 'first' in S:
        return S['first']
    a = archived()
    ov = overlay(a)
    before = (tree_sha1(a), tree_sha1(ov))
    got, why = DS.adopt_overlay(a)               # what preflight resolves and gates
    assert (got, why) == (ov, None), (got, why)
    assert DS.base_rules_refusal(a, 'once-in-search', overlay=got) is None
    calls = S['calls']
    u, f = detect(a, D3, ov, 'first')
    assert S['calls'] == calls + 1, 'the engine child did not run'
    staged = f['attempt']
    pub = DS.stage_publish(u, DS.Item(CELL, 'I', 'incremental', dates=[D3]), S['ctx'], f)
    S['first'] = dict(a=a, ov=ov, before=before, after=(tree_sha1(a), tree_sha1(ov)), u=u, f=f, staged=staged, pub=pub)
    return S['first']


# ---- tests ---------------------------------------------------------------------------------------------------------------
def test_attempt_rules_reads_adopted_only_with_its_adoption():
    assert RR.SEARCH_RULES == ('once-in-search', 'production'), RR.SEARCH_RULES
    assert RR.RECORD_VALUES == RR.SEARCH_RULES + ('adopted',)
    try:
        RR.search_rules('adopted')
        raise AssertionError("'adopted' accepted as a config value")
    except RuntimeError:
        pass
    d = os.path.join(S['W'], 'rules_only')
    os.makedirs(d)
    with open(os.path.join(d, RR.RULES_RECORD), 'w') as fh:
        json.dump({'rules': 'adopted', 'version': RR.ADOPTED_VERSION}, fh)
    try:
        RR.attempt_rules(d)
        raise AssertionError("'adopted' accepted without adoption.json")
    except RuntimeError as e:
        assert f'no {RR.ADOPTION_RECORD}' in str(e) and 'REFUSING' in str(e), e
    with open(os.path.join(d, RR.ADOPTION_RECORD), 'w') as fh:
        json.dump({'archived_attempt': '/x'}, fh)
    try:
        RR.attempt_rules(d)
        raise AssertionError('a malformed adoption.json accepted')
    except RuntimeError as e:
        assert 'not an adoption record' in str(e), e
    ov = overlay(archived(f'{CELL}_I_20261101T000000'))
    assert RR.attempt_rules(ov) == {'rules': 'adopted', 'version': 'b02-3d'}
    with open(os.path.join(ov, RR.RULES_RECORD), 'w') as fh:     # this test's own overlay: rewritten to another version
        json.dump({'rules': 'adopted', 'version': 'b02-3c'}, fh)
    try:
        RR.attempt_rules(ov)
        raise AssertionError("'adopted' accepted at another version")
    except RuntimeError as e:
        assert "adopted at rules version 'b02-3c'" in str(e) and '--stages adopt' in str(e), e


def test_base_rules_refusal_takes_one_pair_onto_an_adopted_base():
    a = archived(f'{CELL}_I_20261102T000000')
    ov = overlay(a)
    assert DS.base_rules_refusal(a, 'once-in-search', overlay=ov) is None
    w = DS.base_rules_refusal(a, 'production', overlay=ov)
    assert w and 'once-in-search only' in w, w
    w = DS.base_rules_refusal(ov, 'production')                 # an attempt whose own record is 'adopted'
    assert w and 'once-in-search only' in w, w
    assert DS.base_rules_refusal(ov, 'once-in-search') is None
    p = archived(f'{CELL}_I_20261103T000000')                   # a production base without an overlay
    w = DS.base_rules_refusal(p, 'once-in-search')
    assert w and 'adopt it first' in w and DS.ADOPT_STAGE in w and '--set' not in w and '--fresh' not in w, w
    assert os.path.join(S['ADOPT'], os.path.basename(p)) in w, w
    assert DS.base_rules_refusal(p, 'production') is None       # production onto production: unchanged
    old = RR.RULES_VERSION
    RR.RULES_VERSION = 'b02-test-next'
    try:
        w = DS.base_rules_refusal(a, 'once-in-search', overlay=ov)
    finally:
        RR.RULES_VERSION = old
    assert w and 're-adopt' in w and DS.ADOPT_STAGE in w, w
    o = os.path.join(S['W'], 'own_record')                      # an overlay onto a base with its own record
    shutil.copytree(a, o)
    RR.write_attempt_rules(o, 'once-in-search')
    w = DS.base_rules_refusal(o, 'once-in-search', overlay=ov)
    assert w and 'an overlay adopts an archived production attempt only' in w, w
    src = inspect.getsource(DS.preflight)                       # preflight resolves the overlay and gates the pair with it
    assert 'adopt_overlay(b)' in src and 'base_rules_refusal(b, rules, overlay=ov)' in src and "f['adopt_overlay'] = ov" in src


def test_adopt_overlay_refuses_another_attempt_or_a_changed_one():
    a = archived(f'{CELL}_I_20261104T000000')
    assert DS.adopt_overlay(a) == (None, None)                  # no overlay
    other = archived(f'{CELL}_I_20261105T000000')
    overlay(a, names=other)                                     # its adoption.json names another archived attempt
    ov, why = DS.adopt_overlay(a)
    assert ov is None and why and 'names the archived attempt' in why and other in why, why
    b = archived(f'{CELL}_I_20261106T000000')
    ovb = overlay(b)
    with open(os.path.join(ovb, 'transients', f'Run_{LABEL}', RR.FRAME_NOISE), 'a') as fh:   # an overlay file rewritten
        fh.write(f'{LST},{SCOPE},I,2025-01-09,0.01,1,1,,,,x\n')
    ov, why = DS.adopt_overlay(b)
    assert ov is None and why and 'written once' in why and 'sha1' in why, why
    c = archived(f'{CELL}_I_20261107T000000')
    real = overlay(c)
    shutil.move(real, real + '.real')                           # the overlay as a link to a directory
    os.symlink(real + '.real', real)
    ov, why = DS.adopt_overlay(c)
    assert ov is None and why and 'symbolic link' in why, why


def test_first_append_lays_the_overlay_writes_adopted_and_keeps_the_archive():
    r = first_append()
    st, ov, u = r['staged'], r['ov'], r['u']
    assert r['before'] == r['after'], 'the archived attempt or its overlay changed: ' + str(
        sorted(k for k in set(r['before'][0]) | set(r['after'][0]) if r['before'][0].get(k) != r['after'][0].get(k))
        + sorted(k for k in set(r['before'][1]) | set(r['after'][1]) if r['before'][1].get(k) != r['after'][1].get(k)))
    assert len(r['before'][0]) == 9 and len(r['before'][1]) == 6, (len(r['before'][0]), len(r['before'][1]))   # every file of each
    assert u.meta['removal_rules'] == {'rules': 'adopted', 'version': 'b02-3d'}, u.meta['removal_rules']
    assert u.meta['adoption']['laid'] == RR.overlay_files(ov) and u.meta['adoption']['overlay'] == ov
    for dest in (st, r['pub']):                                 # the staged copy, then the published attempt
        assert RR.attempt_rules(dest) == {'rules': 'adopted', 'version': 'b02-3d'}
        for k in RR.overlay_files(ov):
            if k.endswith(RR.FRAME_NOISE):                      # the engine appended the new night's frame to it
                continue
            assert DS._same_bytes(os.path.join(ov, k), os.path.join(dest, k)), f'{dest}: {k} differs from the overlay'
        rd = os.path.join(dest, 'transients', f'Run_{LABEL}')
        fn = open(os.path.join(rd, RR.FRAME_NOISE)).read()
        assert fn.startswith(open(os.path.join(ov, 'transients', f'Run_{LABEL}', RR.FRAME_NOISE)).read()), 'frame noise'
        ok, det = content('search_table_record', os.path.join(rd, 'search_table_record.csv'))
        assert ok and '4 verdicts' in det and '2 applied' in det and '2 on adopted nights' in det, det
        rows = list(csv.DictReader(open(os.path.join(rd, 'search_table_record.csv'))))
        assert {(x['date'], x['applied']) for x in rows} == {(D1, '0'), (D3, '1')}, rows
        ok, det = content('frame_noise', os.path.join(rd, RR.FRAME_NOISE))
        assert ok and '3 frames (3 found)' in det, det
        ok, det = content('gate_population', os.path.join(rd, GP.FILE), cell=CELL)
        assert ok, det
    assert u.meta['frame_noise']['rows'] == 3 and u.meta['frame_noise']['population'] == 2, u.meta['frame_noise']
    print(f'      archived attempt: {len(r["before"][0])} files, sha1 of each identical before and after; overlay: '
          f'{len(r["before"][1])} files identical; staged {os.path.basename(st)}: record {u.meta["removal_rules"]}, '
          f'{len(u.meta["adoption"]["laid"])} overlay files laid; published {r["pub"]}', flush=True)


def test_second_append_onto_the_published_adopted_attempt_stays_adopted():
    r = first_append()
    base = r['pub']
    assert DS.adopt_overlay(base) == (None, None)               # the overlay is the archived attempt's only
    assert DS.base_rules_refusal(base, 'once-in-search') is None
    before = tree_sha1(base)
    u, f = detect(base, D4, None, 'second')
    assert tree_sha1(base) == before, 'the base of the second append changed'
    assert u.meta['removal_rules'] == {'rules': 'adopted', 'version': 'b02-3d'} and 'adoption' not in u.meta
    for k in (RR.RULES_RECORD, RR.ADOPTION_RECORD, RR.REPRODUCTION_RECORD):
        assert DS._same_bytes(os.path.join(r['ov'], k), os.path.join(f['attempt'], k)), k
    p = os.path.join(f['attempt'], 'transients', f'Run_{LABEL}', 'search_table_record.csv')
    ok, det = content('search_table_record', p)
    assert ok and '6 verdicts' in det and '4 applied' in det and '2 on adopted nights' in det, det
    assert {(x['date'], x['applied']) for x in csv.DictReader(open(p))} == {(D1, '0'), (D3, '1'), (D4, '1')}


def test_the_content_test_applies_per_night():
    r = first_append()
    for night, row_px, to, words in ((D1, '12', '1', 'an adopted night'), (D3, '30', '0', 'a night appended')):
        d = os.path.join(S['W'], 'neg', f'{night}_{to}', 'attempts', os.path.basename(r['pub']))
        shutil.copytree(r['pub'], d)
        p = os.path.join(d, 'transients', f'Run_{LABEL}', 'search_table_record.csv')
        rows = list(csv.DictReader(open(p)))
        for x in rows:
            if x['date'] == night and x['pix_x'] == row_px:
                x['applied'] = to
        with open(p, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=T.STR_COLS)
            w.writeheader()
            w.writerows(rows)
        ok, det = content('search_table_record', p)
        assert not ok and words in det, det
    d = os.path.join(S['W'], 'neg', 'no_adoption', 'attempts', os.path.basename(r['pub']))
    shutil.copytree(r['pub'], d)
    os.remove(os.path.join(d, RR.ADOPTION_RECORD))
    ok, det = content('search_table_record', os.path.join(d, 'transients', f'Run_{LABEL}', 'search_table_record.csv'))
    assert not ok and f'no {RR.ADOPTION_RECORD}' in det, det


def test_a_symbolic_link_where_the_append_writes_refuses_before_the_engine():
    # a record the engine appends to, a link in the archived attempt (an adopted base: the adoption hashes through it)
    a = archived(f'{CELL}_I_20261108T000000')
    rd = os.path.join(a, 'transients', f'Run_{LABEL}')
    tgt = os.path.join(S['W'], 'elsewhere', 'v_deep_images.csv')
    os.makedirs(os.path.dirname(tgt))
    shutil.move(os.path.join(rd, 'v_deep_images.csv'), tgt)
    os.symlink(tgt, os.path.join(rd, 'v_deep_images.csv'))
    ov = overlay(a)
    got, why = DS.adopt_overlay(a)
    assert (got, why) == (ov, None), why
    before, calls = RR.file_sha1(tgt), S['calls']
    try:
        detect(a, D3, ov, 'link_file')
        raise AssertionError('an append through a symbolic link was not refused')
    except Refusal as e:
        assert 'symbolic links' in str(e) and 'v_deep_images.csv' in str(e), e
    assert S['calls'] == calls and RR.file_sha1(tgt) == before
    # a residual-frame directory that is a link, on a base that is not adopted (the check holds for every append)
    b = archived(f'{CELL}_I_20261109T000000')
    RR.write_attempt_rules(b, 'once-in-search')
    fd = os.path.dirname(T.frame_path(b, LABEL, LST, SCOPE, D1, 'I'))
    shutil.move(fd, fd + '.real')
    os.symlink(fd + '.real', fd)
    before = tree_sha1(fd + '.real')
    try:
        detect(b, D3, None, 'link_dir')
        raise AssertionError('an append through a linked frame directory was not refused')
    except Refusal as e:
        assert 'symbolic links' in str(e) and os.path.join('iresid', CELL) in str(e), e
    assert S['calls'] == calls and tree_sha1(fd + '.real') == before


def test_an_archive_changed_after_the_adoption_refuses():
    a = archived(f'{CELL}_I_20261110T000000')
    ov = overlay(a)
    assert DS.adopt_overlay(a) == (ov, None)                    # preflight passed ...
    with open(os.path.join(a, 'transients', f'Run_{LABEL}', 'master_catalog.csv'), 'a') as fh:   # ... then the archive moved
        fh.write(','.join(str(x) for x in _cat(D2, 1)) + '\n')
    calls = S['calls']
    try:
        detect(a, D3, ov, 'changed')
        raise AssertionError('a changed archived attempt was not refused')
    except Refusal as e:
        assert 'differs from its adoption' in str(e) and 'master_catalog.csv' in str(e), e
    assert S['calls'] == calls
    ov2, why = DS.adopt_overlay(a)
    assert ov2 is None and why and 're-adopt' in why, why


def test_an_append_after_the_rules_moved_on_refuses():
    a = archived(f'{CELL}_I_20261111T000000')
    ov = overlay(a)
    calls = S['calls']
    old = RR.RULES_VERSION
    RR.RULES_VERSION = 'b02-test-next'
    try:
        detect(a, D3, ov, 'moved')
        raise AssertionError('an append under another rules version was not refused')
    except Refusal as e:
        assert 'an append onto the adopted' in str(e) and 'b02-test-next' in str(e), e
    finally:
        RR.RULES_VERSION = old
    assert S['calls'] == calls


TESTS = [test_attempt_rules_reads_adopted_only_with_its_adoption, test_base_rules_refusal_takes_one_pair_onto_an_adopted_base,
         test_adopt_overlay_refuses_another_attempt_or_a_changed_one,
         test_first_append_lays_the_overlay_writes_adopted_and_keeps_the_archive,
         test_second_append_onto_the_published_adopted_attempt_stays_adopted, test_the_content_test_applies_per_night,
         test_a_symbolic_link_where_the_append_writes_refuses_before_the_engine,
         test_an_archive_changed_after_the_adoption_refuses, test_an_append_after_the_rules_moved_on_refuses]


def main():
    want = set(sys.argv[1:])
    run = [t for t in TESTS if not want or t.__name__ in want]
    W = tempfile.mkdtemp(prefix='exopipe3_deep_adopted_', dir=os.environ.get('EXOPIPE3_TEST_SCRATCH') or None)
    S.update(W=W, ADOPT=os.path.join(W, 'adopt'), calls=0, units=[])
    S['ctx'] = dict(attempts=os.path.join(W, 'stage', 'attempts'), tmp=os.path.join(W, 'stage', 'tmp'),
                    flow_root=os.path.join(W, 'flow'), archive_root=os.path.join(W, 'archive_mirror'), label=LABEL,
                    out=os.path.join(W, 'out'), launch=(1795737600.0, '20261127'))
    for d in (S['ctx']['attempts'], S['ctx']['tmp'], S['ctx']['flow_root'], S['ADOPT']):
        os.makedirs(d)
    real = (legacy.run, DS.engine_env, DS.engine_tmpdir)
    legacy.run = fake_engine
    DS.engine_env = lambda parent, attempt, *a, **k: {RR.RULES_ENV: CFG.search_detect.REMOVAL_RULES,
                                                      RR.ELEV_EPOCH_ENV: 'frame', 'P3_STAGING_ROOT': attempt}
    DS.engine_tmpdir = lambda root, tag: tempfile.mkdtemp(prefix='e3_', dir=W)
    failed = 0
    try:
        CFG.authorize(out=W)
        CFG.set('search_run.ADOPT_ROOT', S['ADOPT'])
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
        legacy.run, DS.engine_env, DS.engine_tmpdir = real
        CFG.reset()
        shutil.rmtree(W, ignore_errors=True)
    print(f'{len(run) - failed}/{len(run)} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
