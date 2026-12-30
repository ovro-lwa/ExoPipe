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
     {once-in-search, b02-3d} only; a production base without an overlay refuses naming both routes (the adopt stage, or
     re-search the cell when its adoption refuses); an adopted base at another rules version refuses (a new adoption
     design or a whole-cell re-search); an overlay on a base with its own record refuses;
  3. deep_step.adopt_overlay: none -> none; an overlay naming another attempt or another overlay directory, a changed
     overlay file, a changed archived record or an overlay that is a symbolic link refuses;
  4. the first append (deep_step.stage_detect with the engine child faked, then stage_publish): the overlay laid into the
     copy byte for byte, the attempt's record the BASE's 'adopted' (not the engine's 'once-in-search'), the frame-noise
     growth check run, the content tests passing - search_table_record applied 0 on the adopted nights, 1 on the appended
     one; the archived attempt and the overlay byte-identical before and after (sha1 of every file); the staged copy shares
     no inode with the archive (whose first frame is a hard link); the publish carries the adoption;
  5. a second append onto the published adopted attempt (no overlay any more): the record stays 'adopted', applied per night;
  6. the search_table_record content test fails applied 1 on an adopted night, 0 on an appended night, and an 'adopted'
     attempt without its adoption.json; it compares nights on the date part (adopted nights and record dates in the
     night-and-hour form YYYY-MM-DDTHH pass; another form refuses); it and the table_pulsar_decisions test refuse an
     adoption with no night of the rows' Stokes (removal_rules.adopted_of; read_adoption asks for a night of any
     Stokes);
  7. a symbolic link where the append writes (a record file the engine appends to; a residual-frame directory, also on a
     base that is not adopted) refuses before the engine starts, the link's target unchanged;
  8. an archived attempt changed after the adoption refuses at the copy (and adopt_overlay names the whole-cell re-search);
  9. an append onto an adopted base after RULES_VERSION moved on refuses before the engine starts;
 10. an overlay refusal row tagged newer or older than the archived attempt's newest search tag (gate_population.
     newest_search_tag; the fixture's refusal tags differ from its directory tag, as production's do) refuses; with the
     right tag the archive's search-tier rows are still the ones gate_population.carried_refusals carries; an archived
     attempt with no refusal row (no newest search tag): rows tagged with its directory's own tag are laid, any other
     tag refuses (adopt.refusal_row_tag; the step 2 contract (1));
 11. a symbolic link at <cell>.base.log or <cell>.inc.log in the archive refuses, its target unchanged;
 12-17. one test per check of the lay, each the only check that catches its case: the overlay never replaces an archived
     file; a laid file's sha1 is adoption.json's (an overlay rewritten just before its lay); lay_overlay reads adoption.json
     again (another attempt or overlay named after preflight); a file outside the design's list; the archive checked before
     the copy (changed after preflight, changed back as copied); the copy checked before the lay (the archive as adopted,
     its copy not);
 18. lay_overlay at function level, for the checks stage_detect's earlier ones shadow: an overlay file added after preflight,
     a linked directory in the copy, a file laid as a link, adoption.json rewritten after the lay read it.
 19. the published deep gate-ledger header (GLED_COLS_V1 + the size rule's columns, 36; the engine writes the 10 table
     columns between them, 46): preflight's header gate (tier_sublst.append_header_refusal, a source check of its call)
     passes it and refuses the headers the engine would refuse; stage_detect upgrades the STAGED copy after the overlay is
     laid (each archived row's values under their own names, the table columns empty) and the engine's own _append_locked
     appends the night under its 46 columns; the archived attempt and the overlay unchanged (the scratch first-hour check
     of 10h 2026-12-12, 2026-12-15: every append refused at the engine's _append_locked after its work). A row whose
     field count is not the header's: the gate refuses it in the same read, and stage_detect's upgrade refuses it before
     the engine (archive and overlay unchanged).
 20. a REAL published deep base (10h 18 MHz V) upgraded in a copy: every value kept by name, the table columns empty,
     stage_verify's 'gate_ledger' test passing (skipped where the attempt is not reachable).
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


def search_tag(name):
    """The engine's search tag of a fixture attempt: its directory's UTC tag plus 25 s, as production's refusal rows are tagged
    with the search's own clock, not the directory's (10h_Red_I_20261112T024207's rows read 20261112T024232)."""
    t = name.rsplit('_', 1)[1]
    return f'{t[:-2]}{(int(t[-2:]) + 25) % 60:02d}'


OLD_TAG = '20261001T000000'                        # an earlier search's refusal rows (older than every fixture's search tag)


def archived(name=ATT, nights=(D1, D2)):
    """A published production attempt (no search_rules.json): its records with the table verdicts recorded (applied 0), the
    beam and search-tier refusals under its search tag (search_tag) and one search-tier row of an earlier search, the sigma
    stack, the residual frames with IMGRMS (the first one a hard link, as the archive's frames are), the cell log."""
    a = os.path.join(S['W'], 'archive', 'attempts', name)
    rd = os.path.join(a, 'transients', f'Run_{LABEL}')
    _csv(os.path.join(rd, 'master_catalog.csv'), T.CAT_FIELDS, [_cat(D1, 0)])
    _csv(os.path.join(rd, 'v_deep_ledger.csv'), T.GLED_COLS, [_gled(D1, 10, 11), _gled(D1, 12, 13, 'mstruct_I', 0),
                                                              _gled(D2, 20, 21)])
    _csv(os.path.join(rd, 'v_deep_images.csv'), T.GIMG_COLS, [_gimg(d) for d in nights])
    _csv(os.path.join(rd, 'search_table_record.csv'), T.STR_COLS, [_str(D1, 10, 11, 0, 0), _str(D1, 12, 13, 1, 0)])
    os.makedirs(os.path.join(rd, 'refusals'))
    with open(os.path.join(rd, 'refusals', f'{CELL}_beam_excluded.csv'), 'w') as fh:
        fh.write(f'{LST},{SCOPE},2024-12-28,1.62,1.5,{search_tag(name)}\n')
    with open(os.path.join(rd, 'refusals', f'{CELL}_searchtier_excluded.csv'), 'w') as fh:
        fh.write(f'{LST},{SCOPE},2025-01-07,I,700.0,471.7,ratio2xmedian,{OLD_TAG}\n'
                 f'{LST},{SCOPE},2025-01-06,I,649.5,471.7,ratio2xmedian,{search_tag(name)}\n')
    _frame(os.path.join(rd, 'sigstack', f'{CELL}_I_sigstack.fits'), 0.01)
    for i, d in enumerate(nights):
        fp = T.frame_path(a, LABEL, LST, SCOPE, d, 'I')
        if i:
            _frame(fp, RMS[d])
            continue
        src = os.path.join(S['W'], 'archive_run', name, os.path.basename(fp))   # the archive's own copy of the frame
        _frame(src, RMS[d])
        os.makedirs(os.path.dirname(fp), exist_ok=True)
        os.link(src, fp)
    with open(os.path.join(a, f'{CELL}.log'), 'w') as fh:
        fh.write('the archived search\n')
    return a


def overlay(a, names=None, nights=(D1, D2), rtag=None, extra=None, ov_named=None):
    """The adoption overlay of ``a`` at ADOPT_ROOT/<its name> (what the adopt stage writes, step 2): the record 'adopted',
    the reproduction, the frame noise, the frozen beam population, the data_decisions refusals (tagged ``rtag``, default
    the archived attempt's newest search tag computed the engine's way), adoption.json last. ``names``: the archived
    attempt its adoption.json names (default ``a``); ``ov_named``: the overlay it names (default its own); ``extra``:
    {relative path: text} of further files, listed in adoption.json."""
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
    if rtag is None:
        rtag = GP.newest_search_tag(os.path.join(a, 'transients', f'Run_{LABEL}', 'refusals'), CELL)
    with open(os.path.join(rd, 'refusals', f'{CELL}_datadecisions_excluded.csv'), 'w') as fh:
        fh.write(f'{LST},{SCOPE},2024-12-30,{rtag}\n')
    for k, text in (extra or {}).items():
        os.makedirs(os.path.dirname(os.path.join(ov, k)), exist_ok=True)
        with open(os.path.join(ov, k), 'w') as fh:
            fh.write(text)
    ad = dict(archived_attempt=names or a, archived_sha1={k: RR.file_sha1(p) for k, p in RR.archived_records(a).items()},
              overlay=ov_named or ov, overlay_sha1={k: RR.file_sha1(os.path.join(ov, k)) for k in RR.overlay_files(ov)},
              adopted_nights={'I': list(nights)}, code_commit='0123abcd', reproduction={'compared': len(nights)})
    with open(os.path.join(ov, RR.ADOPTION_RECORD), 'w') as fh:
        json.dump(ad, fh)
    return ov


def inodes(d):
    """{(device, inode)} of every regular file below ``d``."""
    out = set()
    for dp, _dns, fns in os.walk(d):
        for n in fns:
            st = os.lstat(os.path.join(dp, n))
            out.add((st.st_dev, st.st_ino))
    return out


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
    led = os.path.join(rd, 'v_deep_ledger.csv')
    if 'gled_append' in S:                       # test 19: the engine's own writer, under its columns of the size rule
        S['gled_append'](led, night)
    else:
        _csv(led, T.GLED_COLS, [_gled(night, 30, 31, 'table', 0), _gled(night, 32, 33)])
    _csv(os.path.join(rd, 'v_deep_images.csv'), T.GIMG_COLS, [_gimg(night)])
    _csv(os.path.join(rd, 'search_table_record.csv'), T.STR_COLS, [_str(night, 30, 31, 1, 1), _str(night, 32, 33, 0, 1)])
    _csv(os.path.join(rd, RR.FRAME_NOISE), RR.FRAME_NOISE_COLS, [_fn(night, 1, 0, os.path.basename(att))])
    _frame(T.frame_path(att, spec['label'], LST, SCOPE, night, 'I'), RMS[night])
    with open(kw['log'], 'a') as fh:
        fh.write('fake engine\n')
    with open(spec['result'], 'w') as fh:
        json.dump({'status': 'done'}, fh)
    return LegacyResult(0, kw['log'], '', {}, False, '', 0.0, [])


def detect(base, night, ov=None, name='u', **more):
    """stage_detect of an append of ``night`` (or a list of nights) onto ``base`` with what preflight resolved (its overlay ``ov``;
    without ``admitted`` every night is admitted)."""
    nights = [night] if isinstance(night, str) else list(night)
    time.sleep(1.1)                              # attempt directories are named by the second
    u = S['run'].unit(f'{name}_{len(S["units"])}')
    S['units'].append(u)
    f = dict(dict(admitted=nights), base=os.path.join(S['W'], 'coadd', CELL), base_attempt=base, adopt_overlay=ov, **more)
    DS.stage_detect(u, DS.Item(CELL, 'I', 'incremental', dates=nights), S['ctx'], f)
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
    arch_inodes = inodes(a) | inodes(os.path.join(S['W'], 'archive_run', ATT))   # the hard link's other name included
    got, why = DS.adopt_overlay(a)               # what preflight resolves and gates
    assert (got, why) == (ov, None), (got, why)
    assert DS.base_rules_refusal(a, 'once-in-search', overlay=got) is None
    calls = S['calls']
    u, f = detect(a, D3, ov, 'first')
    assert S['calls'] == calls + 1, 'the engine child did not run'
    staged = f['attempt']
    pub = DS.stage_publish(u, DS.Item(CELL, 'I', 'incremental', dates=[D3]), S['ctx'], f)
    S['first'] = dict(a=a, ov=ov, before=before, after=(tree_sha1(a), tree_sha1(ov)), u=u, f=f, staged=staged, pub=pub,
                      arch_inodes=arch_inodes, staged_inodes=inodes(staged))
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
        assert ("adopted at rules version 'b02-3c'" in str(e) and 'new adoption design' in str(e)
                and 'whole-cell re-search' in str(e)), e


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
    assert (w and 'adopt it' in w and DS.ADOPT_STAGE in w and 'when its adoption refuses, re-search the cell (--fresh)' in w
            and '--set' not in w), w
    assert os.path.join(S['ADOPT'], os.path.basename(p)) in w, w
    assert DS.base_rules_refusal(p, 'production') is None       # production onto production: unchanged
    old = RR.RULES_VERSION
    RR.RULES_VERSION = 'b02-test-next'
    try:
        w = DS.base_rules_refusal(a, 'once-in-search', overlay=ov)
    finally:
        RR.RULES_VERSION = old
    assert w and 'new adoption design' in w and 'whole-cell re-search (--fresh)' in w and DS.ADOPT_STAGE not in w, w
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
    e = archived(f'{CELL}_I_20261104T010000')
    overlay(e, ov_named=os.path.join(S['ADOPT'], 'elsewhere'))   # its adoption.json names another overlay directory
    ov, why = DS.adopt_overlay(e)
    assert ov is None and why and 'records its overlay as' in why and 'elsewhere' in why, why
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
    assert len(r['before'][0]) == 10 and len(r['before'][1]) == 6, (len(r['before'][0]), len(r['before'][1]))   # every file of each
    assert os.stat(T.frame_path(r['a'], LABEL, LST, SCOPE, D1, 'I')).st_nlink == 2      # the archive's frame: a hard link
    shared = r['arch_inodes'] & r['staged_inodes']
    assert not shared, f'the staged copy shares {len(shared)} inode(s) with the archived attempt'
    assert u.meta['removal_rules'] == {'rules': 'adopted', 'version': 'b02-3d'}, u.meta['removal_rules']
    assert u.meta['adoption']['laid'] == RR.overlay_files(ov) and u.meta['adoption']['overlay'] == ov
    for dest in (st, r['pub']):                                 # the staged copy, then the published attempt
        assert RR.attempt_rules(dest) == {'rules': 'adopted', 'version': 'b02-3d'}
        for k in RR.overlay_files(ov):
            if k.endswith(RR.FRAME_NOISE):                      # the engine appended the new night's frame to it
                continue
            assert RR.file_sha1(os.path.join(dest, k)) == RR.file_sha1(os.path.join(ov, k)), f'{dest}: {k} differs'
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
          f'{len(u.meta["adoption"]["laid"])} overlay files laid; {len(r["staged_inodes"])} staged files, 0 inodes shared with '
          f'the archive ({len(r["arch_inodes"])}); published {r["pub"]}', flush=True)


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
        assert RR.file_sha1(os.path.join(r['ov'], k)) == RR.file_sha1(os.path.join(f['attempt'], k)), k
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
    # the records' date forms (lib/search/tests._DATE: a night, or a night and hour): nights compared on the date part
    d = os.path.join(S['W'], 'neg', 'hour_form', 'attempts', os.path.basename(r['pub']))
    shutil.copytree(r['pub'], d)
    pa = os.path.join(d, RR.ADOPTION_RECORD)
    ad = json.load(open(pa))
    ad['adopted_nights'] = {'I': [f'{D1}T03', f'{D2}T03']}
    with open(pa, 'w') as fh:
        json.dump(ad, fh)
    for n, cols in (('search_table_record.csv', T.STR_COLS), ('v_deep_ledger.csv', T.GLED_COLS)):   # the row and its ledger row
        q = os.path.join(d, 'transients', f'Run_{LABEL}', n)
        rows = list(csv.DictReader(open(q)))
        for x in rows:
            if x['date'] == D1 and x['pix_x'] == '12':
                x['date'] = f'{D1}T04'                         # in the night-and-hour form, another hour of D1
        with open(q, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    p = os.path.join(d, 'transients', f'Run_{LABEL}', 'search_table_record.csv')
    ok, det = content('search_table_record', p)
    assert ok and '2 on adopted nights' in det, det
    ad['adopted_nights'] = {'I': [f'{D1}T0300']}                # not a date form of the records
    with open(pa, 'w') as fh:
        json.dump(ad, fh)
    try:
        RR.read_adoption(d)
        raise AssertionError('adopted_nights in a form the records do not use accepted')
    except RuntimeError as e:
        assert 'adopted_nights' in str(e), e


def test_an_adoption_without_a_night_of_the_stokes_refuses_in_the_content_tests():
    """Both content tests that tell adopted nights apart (search_table_record, table_pulsar_decisions) refuse an
    adoption with no night of the rows' Stokes (removal_rules.adopted_of): read_adoption asks only for a night of some
    Stokes, and an empty set would read every night as appended."""
    r = first_append()
    d = os.path.join(S['W'], 'neg', 'other_stokes', 'attempts', os.path.basename(r['pub']))
    shutil.copytree(r['pub'], d)
    pa = os.path.join(d, RR.ADOPTION_RECORD)
    ad = json.load(open(pa))
    ad['adopted_nights'] = {'V': [D1, D2]}                      # a night of V only: the attempt and its rows are I
    with open(pa, 'w') as fh:
        json.dump(ad, fh)
    RR.read_adoption(d)                                         # the record itself is accepted
    rd = os.path.join(d, 'transients', f'Run_{LABEL}')
    ok, det = content('search_table_record', os.path.join(rd, 'search_table_record.csv'))
    assert not ok and 'adopts no night of Stokes I' in det, det
    led = next(x for x in csv.DictReader(open(os.path.join(rd, 'v_deep_ledger.csv'))) if x['date'] == D1)
    tpd = os.path.join(rd, RR.TABLE_PULSAR)
    with open(tpd, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(T.TPD_COLS)
        w.writerow([LST, SCOPE, 'I', D1, '', '', led['pix_x'], led['pix_y'], 0, 'ATNF pulsar PSR JTEST is the parent'])
    ok, det = content('table_pulsar_decisions', tpd)
    assert not ok and 'adopts no night of Stokes I' in det, det
    ad['adopted_nights'] = {'V': [D1], 'I': [D1, D2]}           # with the I nights: that problem is gone
    with open(pa, 'w') as fh:
        json.dump(ad, fh)
    for cls, p in (('search_table_record', os.path.join(rd, 'search_table_record.csv')),
                   ('table_pulsar_decisions', tpd)):
        ok, det = content(cls, p)
        assert 'adopts no night' not in det, (cls, det)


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
    assert ov2 is None and why and 'never written' in why and '--fresh' in why, why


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


def refused(base, ov, name, *needles):
    """detect onto ``base`` with its overlay ``ov`` must refuse before the engine starts, naming every one of ``needles``."""
    calls = S['calls']
    try:
        detect(base, D3, ov, name)
    except Refusal as e:
        assert all(n in str(e) for n in needles), (needles, str(e))
        assert S['calls'] == calls, 'the engine child ran'
        return str(e)
    raise AssertionError(f'{name}: not refused (wanted {needles})')


def test_overlay_refusal_rows_carry_the_archived_newest_search_tag():
    rel = os.path.join('transients', f'Run_{LABEL}', 'refusals', f'{CELL}_datadecisions_excluded.csv')
    for i, (rtag, kind) in enumerate((('20261114T000000', 'newer'), (OLD_TAG, 'older'))):
        a = archived(f'{CELL}_I_2026111{3 + i}T000000')
        want = search_tag(os.path.basename(a))
        assert GP.newest_search_tag(os.path.join(a, 'transients', f'Run_{LABEL}', 'refusals'), CELL) == want
        ov = overlay(a, rtag=rtag)
        assert DS.adopt_overlay(a) == (ov, None)                # preflight passes: the overlay is as adopted
        before = tree_sha1(a)
        refused(a, ov, f'tag_{kind}', rel, f"row tag(s) ['{rtag}']", f'newest search tag is {want}')
        assert tree_sha1(a) == before
    # the right tag (the first append): the archive's search-tier rows under its newest tag are still the ones carried
    r = first_append()
    later = '20261214T000000'
    for dest in (r['staged'], r['pub']):
        refdir = os.path.join(dest, 'transients', f'Run_{LABEL}', 'refusals')
        assert GP.newest_search_tag(refdir, CELL) == search_tag(ATT)
        got = GP.carried_refusals(refdir, CELL, 'searchtier', lambda d: True, later)
        assert got == [[LST, SCOPE, '2025-01-06', 'I', '649.5', '471.7', 'ratio2xmedian', later]], got
        assert GP.carried_refusals(refdir, CELL, 'datadecisions', lambda d: True, later) == [
            [LST, SCOPE, '2024-12-30', later]]
    # why: the same refusal files with the overlay's row one second newer carry none of the archive's rows
    demo = os.path.join(S['W'], 'carry_demo')
    shutil.copytree(os.path.join(r['staged'], 'transients', f'Run_{LABEL}', 'refusals'), demo)
    with open(os.path.join(demo, f'{CELL}_datadecisions_excluded.csv'), 'w') as fh:
        fh.write(f'{LST},{SCOPE},2024-12-30,{search_tag(ATT)[:-2]}{int(search_tag(ATT)[-2:]) + 1:02d}\n')
    assert GP.carried_refusals(demo, CELL, 'searchtier', lambda d: True, later) == []


def test_overlay_rows_of_an_archive_without_refusal_rows_carry_its_directory_tag():
    """Step 2 contract (1): an archived attempt with no refusal row has no newest search tag; the overlay's rows then carry
    the archived directory's own tag (adopt.refusal_row_tag) - laid; any other tag refuses, naming the directory's."""
    for i, (rtag, ok) in enumerate((('20261130T000000', True), (search_tag(f'{CELL}_I_20261201T000000'), False))):
        name = f'{CELL}_I_' + ('20261130T000000', '20261201T000000')[i]
        a = archived(name)
        for g in ('beam', 'searchtier'):
            os.remove(os.path.join(a, 'transients', f'Run_{LABEL}', 'refusals', f'{CELL}_{g}_excluded.csv'))
        assert GP.newest_search_tag(os.path.join(a, 'transients', f'Run_{LABEL}', 'refusals'), CELL) is None
        ov = overlay(a, rtag=rtag)
        assert DS.adopt_overlay(a) == (ov, None)
        before = tree_sha1(a)
        if ok:
            calls = S['calls']
            u, f = detect(a, D3, ov, 'dirtag_ok')
            assert S['calls'] == calls + 1, 'the engine child did not run'
            got = os.path.join(f['attempt'], 'transients', f'Run_{LABEL}', 'refusals', f'{CELL}_datadecisions_excluded.csv')
            assert open(got).read().strip().endswith(',20261130T000000'), open(got).read()
        else:
            refused(a, ov, 'dirtag_other', f"row tag(s) ['{rtag}']", 'its directory\'s own tag', name[-15:])
        assert tree_sha1(a) == before


def test_a_linked_base_or_append_log_in_the_archive_refuses_before_the_engine():
    for i, n in enumerate((f'{CELL}.base.log', f'{CELL}.inc.log')):
        a = archived(f'{CELL}_I_2026111{5 + i}T000000')
        tgt = os.path.join(S['W'], f'elsewhere_log{i}', n)
        os.makedirs(os.path.dirname(tgt))
        with open(tgt, 'w') as fh:
            fh.write('not the archive\n')
        os.symlink(tgt, os.path.join(a, n))                     # copytree(symlinks=True) copies the link as a link
        ov = overlay(a)
        assert DS.adopt_overlay(a) == (ov, None)
        before = RR.file_sha1(tgt)
        refused(a, ov, f'link_log{i}', 'symbolic links', n)
        assert RR.file_sha1(tgt) == before, f'{n}: written through the link'


def test_an_overlay_never_replaces_an_archived_file():
    a = archived(f'{CELL}_I_20261117T000000')
    _csv(os.path.join(a, 'transients', f'Run_{LABEL}', GP.FILE), GP.COLS,   # the archive has its own (not a checksummed record)
         [GP.row(LST, SCOPE, 'beam', [D1], 9.0, 1.5, 2, 'applied', 'search', os.path.basename(a))])
    ov = overlay(a)
    assert DS.adopt_overlay(a) == (ov, None)
    before = tree_sha1(a)
    refused(a, ov, 'replaces', 'never replaces', GP.FILE)
    assert tree_sha1(a) == before


def test_a_laid_file_is_compared_with_the_sha1_adoption_recorded():
    a = archived(f'{CELL}_I_20261118T000000')
    ov = overlay(a)
    assert DS.adopt_overlay(a) == (ov, None)
    src = os.path.join(ov, 'transients', f'Run_{LABEL}', RR.FRAME_NOISE)
    real = shutil.copyfile

    def late(s_, d_, *args, **kw):                              # the overlay rewritten after the checks, just before its lay
        if os.path.abspath(s_) == src:
            with open(src, 'a') as fh:
                fh.write(f'{LST},{SCOPE},I,2025-01-09,0.01,1,1,,,,x\n')
        return real(s_, d_, *args, **kw)
    shutil.copyfile = late
    try:
        refused(a, ov, 'late', 'not as adopted', RR.FRAME_NOISE, f'recorded in {RR.ADOPTION_RECORD}')
    finally:
        shutil.copyfile = real


def test_lay_overlay_reads_the_adoption_again():
    other = archived(f'{CELL}_I_20261119T000000')
    for i, (key, val) in enumerate((('archived_attempt', other), ('overlay', os.path.join(S['ADOPT'], 'elsewhere2')))):
        a = archived(f'{CELL}_I_2026112{i}T000000')
        ov = overlay(a)
        assert DS.adopt_overlay(a) == (ov, None)                # preflight passed ...
        p = os.path.join(ov, RR.ADOPTION_RECORD)
        ad = json.load(open(p))
        ad[key] = val                                           # ... then adoption.json names another attempt or overlay
        with open(p, 'w') as fh:
            json.dump(ad, fh)
        refused(a, ov, f'reread{i}', 'an overlay adopts exactly one attempt', val)


def test_an_overlay_file_outside_the_design_list_refuses():
    a = archived(f'{CELL}_I_20261122T000000')
    extra = os.path.join('transients', f'Run_{LABEL}', 'extra.csv')
    ov = overlay(a, extra={extra: 'x\n'})                       # listed in adoption.json: the overlay is as adopted
    assert DS.adopt_overlay(a) == (ov, None)
    refused(a, ov, 'extra', 'not among the files an overlay may hold', extra)


def test_the_archive_is_checked_before_the_copy():
    """Only the check before the copy catches it: the archive changed after preflight, then changed back as it is copied."""
    a = archived(f'{CELL}_I_20261123T000000')
    ov = overlay(a)
    assert DS.adopt_overlay(a) == (ov, None)
    p = os.path.join(a, 'transients', f'Run_{LABEL}', 'master_catalog.csv')
    orig = open(p, 'rb').read()
    with open(p, 'a') as fh:
        fh.write(','.join(str(x) for x in _cat(D2, 1)) + '\n')
    real = shutil.copytree

    def back(s_, d_, *args, **kw):                              # (copytree calls itself for each subdirectory)
        if os.path.abspath(s_) == a:
            with open(p, 'wb') as fh:
                fh.write(orig)
        return real(s_, d_, *args, **kw)
    shutil.copytree = back
    try:
        refused(a, ov, 'precopy', f'{CELL} I: the archived attempt {a} differs from its adoption', 'master_catalog.csv')
    finally:
        shutil.copytree = real


def test_the_copy_is_checked_before_the_overlay_is_laid():
    """Only the check on the copy catches it: the archive as adopted, its copy not."""
    a = archived(f'{CELL}_I_20261124T000000')
    ov = overlay(a)
    assert DS.adopt_overlay(a) == (ov, None)
    before = tree_sha1(a)
    real = shutil.copytree

    def bad_copy(s_, d_, *args, **kw):                          # (copytree calls itself for each subdirectory)
        out = real(s_, d_, *args, **kw)
        if os.path.abspath(s_) == a:
            with open(os.path.join(d_, 'transients', f'Run_{LABEL}', 'master_catalog.csv'), 'a') as fh:
                fh.write(','.join(str(x) for x in _cat(D2, 1)) + '\n')
        return out
    shutil.copytree = bad_copy
    try:
        refused(a, ov, 'oncopy', 'the copy', f'of the archived attempt {a} differs from its adoption', 'master_catalog.csv')
    finally:
        shutil.copytree = real
    assert tree_sha1(a) == before


def test_lay_overlay_refuses_a_changed_overlay_a_linked_directory_or_a_laid_link():
    """At function level (deep_step.lay_overlay on a copy made here): the checks stage_detect's earlier ones shadow."""
    def case(i, needle, prep=None, patch=None):
        a = archived(f'{CELL}_I_2026112{5 + i}T000000')
        ov = overlay(a)
        assert DS.adopt_overlay(a) == (ov, None)
        st = os.path.join(S['W'], 'fn_stage', os.path.basename(a))
        shutil.copytree(a, st, symlinks=True)
        if prep:
            prep(a, ov, st)
        real = shutil.copyfile
        if patch:
            shutil.copyfile = lambda s_, d_, *args, **kw: patch(real, ov, s_, d_, *args, **kw)
        try:
            DS.lay_overlay(ov, st, LABEL, CELL, a)
            raise AssertionError(f'case {i}: not refused (wanted {needle!r})')
        except Refusal as e:
            assert needle in str(e), (needle, str(e))
        finally:
            shutil.copyfile = real

    def added(a, ov, st):                         # (i) a file the overlay gained after preflight (in the design's list)
        _csv(os.path.join(ov, 'transients', f'Run_{LABEL}', RR.TABLE_PULSAR), RR.TABLE_PULSAR_COLS, [])
    case(0, f'differs from its {RR.ADOPTION_RECORD}', prep=added)

    def linked(a, ov, st):                        # (ii) the copy's run directory a link (append_links refuses it first)
        rd = os.path.join(st, 'transients', f'Run_{LABEL}')
        shutil.move(rd, st + '_run')                # outside the copy: only the link check sees it
        os.symlink(st + '_run', rd)
    case(1, 'are symbolic links', prep=linked)

    def as_link(real, ov, s_, d_, *args, **kw):   # (iii) a file laid as a link to the overlay
        if os.path.abspath(s_) == os.path.join(ov, RR.REPRODUCTION_RECORD):
            return os.symlink(s_, d_)
        return real(s_, d_, *args, **kw)
    case(2, f'{RR.REPRODUCTION_RECORD}: a symbolic link', patch=as_link)

    def rewritten(real, ov, s_, d_, *args, **kw):   # (iv) adoption.json rewritten after lay_overlay read it
        if os.path.abspath(s_) == os.path.join(ov, RR.ADOPTION_RECORD):
            ad = json.load(open(s_))
            ad['code_commit'] = 'fedcba98'
            with open(s_, 'w') as fh:
                json.dump(ad, fh)
        return real(s_, d_, *args, **kw)
    case(3, 'not the adoption record read at the lay', patch=rewritten)


def _engine_append():
    """deep_search._append_locked compiled from the engine's source alone (importing the engine reads the site
    configuration), as tests/test_search_sublst_perhour_seed.py does."""
    import ast
    import fcntl
    src = os.path.join(os.path.dirname(os.path.abspath(DS.__file__)), 'deep_search.py')
    fn = [n for n in ast.parse(open(src).read()).body if isinstance(n, ast.FunctionDef) and n.name == '_append_locked']
    assert len(fn) == 1, f'_append_locked: {len(fn)} definitions in {src}'
    ns = dict(csv=csv, fcntl=fcntl, os=os)
    exec(compile(ast.Module(body=fn, type_ignores=[]), src, 'exec'), ns)
    return ns['_append_locked']


def test_the_published_deep_ledger_header_is_upgraded_in_the_staged_copy():
    import types
    from exopipe.phase3.lib.search import size_rule as SZ, tier_sublst as TS
    old = list(T.GLED_COLS_V1) + list(T.GLED_COLS_SIZE)                  # every published deep attempt's gate ledger (36)
    new = list(T.GLED_COLS) + list(T.GLED_COLS_SIZE)                     # the engine's under the envelope rule (46)
    assert len(old) == 36 and len(new) == 46 and new[:len(old)] != old    # the table columns inserted: not a prefix
    size = dict(size_rule='envelope:size_envelope_deep.json:e184ac13f6eb', size_snr='8.0', size_thr='1.5', axis_thr='2.0', size_excess='0.41', axis_excess='0.3',
                size_verdict='point-like', size_role='gate')

    def envelope_attempt(name, header):
        a = archived(name)
        rd = os.path.join(a, 'transients', f'Run_{LABEL}')
        p = os.path.join(rd, 'v_deep_ledger.csv')
        rows = [dict(r, **size) for r in csv.DictReader(open(p, newline=''))]
        with open(p, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows([r[c] for c in header] for r in rows)
        src = os.path.join(S['W'], 'size_record_' + name)
        os.makedirs(src)
        SZ.write_run_record(src, types.SimpleNamespace(source='/nowhere/size_envelope_deep.json',
                                                       md5='e184ac13f6eb0123456789abcdef0123', full_band='off'))
        shutil.copy2(os.path.join(src, SZ.RUN_RECORD), os.path.join(rd, SZ.RUN_RECORD))
        return a, rd, p

    # the gate refuses what the engine would refuse: the size-rule-1 columns, two columns swapped
    for i, header in enumerate((list(T.GLED_COLS_V1) + list(T.GLED_COLS_SIZE_V1),
                                [old[1], old[0]] + old[2:])):
        a, rd, p = envelope_attempt(f'{CELL}_I_20261112T0243{i:02d}', header)
        why = TS.append_header_refusal(rd)
        assert why and 'v_deep_ledger.csv' in why and '--fresh' in why, (header[:3], why)
    # a row whose field count is not the header's (a truncated line; a blank line counts): refused by the gate in the same
    # read, and by the upgrade itself in stage_detect (the staged copy is not upgraded, the engine never runs)
    a, rd, p = envelope_attempt(f'{CELL}_I_20261112T024320', old)
    with open(p, 'a', newline='') as fh:
        fh.write('03h,78MHz,I\r\n')
    why = TS.append_header_refusal(rd)
    assert why and '1 row(s) whose field count' in why and f'line {len(open(p).read().splitlines())}' in why, why
    ov = overlay(a)
    before = (tree_sha1(a), tree_sha1(ov))
    ran = []
    S['gled_append'] = lambda led, night: ran.append(night)
    try:
        detect(a, D3, ov, 'badrow')
        raise AssertionError('stage_detect upgraded a ledger with a short row')
    except Refusal as e:
        assert 'field count' in str(e) and not ran, (str(e)[:200], ran)
    finally:
        S.pop('gled_append')
    assert (tree_sha1(a), tree_sha1(ov)) == before, 'the archived attempt or its overlay changed (bad row)'
    # preflight's order is read from its source: a real preflight needs a real cell (tests/test_search-deep.py
    # test_preflight_review); the gate's own refusals above are what it raises
    src = inspect.getsource(DS.preflight)
    assert 0 < src.index('base_size_refusal(') < src.index('append_header_refusal('), 'preflight: no header gate after the size rule'
    src = inspect.getsource(DS.stage_detect)
    assert src.index('lay_overlay(') < src.index('upgrade_seeded_headers(') < src.index('legacy.run('), \
        'stage_detect: the header upgrade is not after the lay and before the engine'

    a, rd, p = envelope_attempt(f'{CELL}_I_20261112T024310', old)
    ov = overlay(a)
    assert TS.append_header_refusal(rd) is None, TS.append_header_refusal(rd)
    archived_rows = list(csv.DictReader(open(p, newline='')))
    before = (tree_sha1(a), tree_sha1(ov))
    append = _engine_append()

    def gled_append(led, night):                 # the engine's writer: refuses a header that does not describe its rows
        g = dict(zip(T.GLED_COLS, _gled(night, 32, 33)), table_note='kept', table_key='03h|78MHz', **size)
        append(led, new, [[g.get(c, '') for c in new]])
    S['gled_append'] = gled_append
    try:
        u, f = detect(a, D3, ov, 'hdr')
    finally:
        S.pop('gled_append')
    led = os.path.join(f['attempt'], 'transients', f'Run_{LABEL}', 'v_deep_ledger.csv')
    assert u.meta['header_upgrade'] == [('v_deep_ledger.csv', 36, 46, len(archived_rows))], u.meta['header_upgrade']
    assert next(csv.reader(open(led, newline=''))) == new
    got = list(csv.DictReader(open(led, newline='')))
    assert len(got) == len(archived_rows) + 1, (len(got), len(archived_rows))
    for o, n in zip(archived_rows, got):
        assert all(n[c] == o[c] for c in old), [c for c in old if n[c] != o[c]]
        assert all(n[c] == '' for c in T.GLED_COLS_TABLE), {c: n[c] for c in T.GLED_COLS_TABLE}
    assert (got[-1]['date'], got[-1]['table_note'], got[-1]['size_role'], got[-1]['size_excess']) == (D3, 'kept', 'gate', '0.41')
    assert (tree_sha1(a), tree_sha1(ov)) == before, 'the archived attempt or its overlay changed'
    assert next(csv.reader(open(p, newline=''))) == old                   # the archived ledger keeps its 36 columns
    print(f'      staged {os.path.basename(f["attempt"])}: {u.meta["header_upgrade"]}; {len(archived_rows)} archived rows kept '
          f'by name, the night appended by the engine\'s writer under {len(new)} columns; archive and overlay unchanged',
          flush=True)


def test_the_nights_own_old_refusals_leave_the_staged_copy():
    """A base whose earlier search wrote the appended night down as refused: its rows are gone before the engine starts, every
    other row stays, the base and its overlay are not touched. Rows of an older search that the engine would then carry on
    refuse, those of a night left out (excluded, or refused by Phase 2) do not."""
    a = archived(f'{CELL}_I_20261112T024330')
    ref = os.path.join('transients', f'Run_{LABEL}', 'refusals')
    tag = GP.newest_search_tag(os.path.join(a, ref), CELL)
    beam, own = os.path.join(a, ref, f'{CELL}_beam_excluded.csv'), os.path.join(a, ref, f'{CELL}_stale_input_excluded.csv')
    lst, band = CELL.split('_')
    with open(own, 'w') as fh:
        fh.write(f'{lst},{band},{D3},not a constituent,{tag}\n')
    with open(beam, 'a') as fh:
        fh.write(f'{lst},{band},{D3},1.90,1.5,{tag}\n')
    ov = overlay(a)
    before = (tree_sha1(a), tree_sha1(ov))
    lines = open(beam).read().splitlines(True)
    seen, real = {}, legacy.run

    def engine(target, args=(), **kw):                     # what the engine finds when it starts
        d = os.path.join(kw['cwd'], ref)
        seen.update({n: open(os.path.join(d, n)).read() for n in os.listdir(d)})
        return real(target, args, **kw)
    legacy.run = engine
    try:
        u, f = detect(a, D3, ov, 'ownref')
    finally:
        legacy.run = real
    assert u.meta['own_refusals_dropped'] == {'stale_input': 1, 'beam': 1}, u.meta.get('own_refusals_dropped')
    assert f'{CELL}_stale_input_excluded.csv' not in seen
    assert seen[f'{CELL}_beam_excluded.csv'] == ''.join(lines[:-1]) and D3 in lines[-1]
    assert f'{CELL}_datadecisions_excluded.csv' in seen and f'{CELL}_searchtier_excluded.csv' in seen
    assert (tree_sha1(a), tree_sha1(ov)) == before, 'the archived attempt or its overlay changed'
    b = archived(f'{CELL}_I_20261112T024340')
    for n in os.listdir(os.path.join(b, ref)):
        os.remove(os.path.join(b, ref, n))
    with open(os.path.join(b, ref, f'{CELL}_stale_input_excluded.csv'), 'w') as fh:
        fh.write(f'{lst},{band},{D1},not a constituent,20260101T000000\n{lst},{band},{D3},not a constituent,{tag}\n')
    calls = S['calls']
    try:
        detect(b, D3, None, 'older', dates_i=[D1, D2, D3], admitted=[D1, D2, D3])
        raise AssertionError('an older search left as the newest was accepted')
    except Refusal as e:
        assert D1 in str(e) and '20260101T000000' in str(e) and S['calls'] == calls, str(e)[:200]
    u, _f = detect(b, D3, None, 'leftout', dates_i=[D1, D2, D3], admitted=[D2, D3])
    assert u.meta['own_refusals_dropped'] == {'stale_input': 1}
    # two nights listed, one of them not admitted (no product, or refused by Phase 2): that one keeps its refusal
    c = archived(f'{CELL}_I_20261112T024350')
    ph2 = os.path.join(c, ref, f'{CELL}_phase2_excluded.csv')
    with open(os.path.join(c, ref, f'{CELL}_stale_input_excluded.csv'), 'w') as fh:
        fh.write(f'{lst},{band},{D1},not a constituent,{tag}\n{lst},{band},{D3},not a constituent,{tag}\n')
    with open(ph2, 'w') as fh:
        fh.write(f'{lst},{band},{D1},refused by Phase 2,{tag}\n')
    u, f = detect(c, [D1, D3], None, 'mixed', dates_i=[D1, D2, D3], admitted=[D2, D3])
    assert u.meta['own_refusals_dropped'] == {'stale_input': 1}, u.meta.get('own_refusals_dropped')
    left = [open(os.path.join(f['attempt'], ref, os.path.basename(p))).read() for p in (own, ph2)]
    assert left == [f'{lst},{band},{D1},not a constituent,{tag}\n', open(ph2).read()], left


def test_a_real_published_base_upgraded_passes_the_ledger_test():
    """stage_verify's 'gate_ledger' test on the upgraded copy of a REAL published deep base (10h 18 MHz V, the base of the
    scratch first-hour check): the records copied with plain reads to the test scratch, upgraded, every archived value kept
    under its own column name, the 10 table columns empty, the test passing (the review of 2026-12-15 ran it on all 912).
    Skipped where the published attempt is not reachable."""
    import glob as _glob
    from exopipe.phase3.lib.search import tier_sublst as TS
    name = '10h_18MHz_V_20261107T043417'                 # its published attempt on 2026-12-15
    hits = _glob.glob(os.path.join(CFG.search_run.COLLECT_ROOT.format(host='*'), 'attempts', name, 'transients', 'Run_P3S5'))
    if len(hits) != 1:
        print(f'      skip: the published attempt {name} is not reachable here ({len(hits)} found)', flush=True)
        return
    dst = os.path.join(S['W'], 'real_base', name, 'transients', 'Run_P3S5')
    os.makedirs(os.path.join(dst, 'refusals'))
    files = ['v_deep_ledger.csv', 'master_catalog.csv', 'size_rule.json', 'v_deep_images.csv', 'search_table_record.csv']
    if os.path.isdir(os.path.join(hits[0], 'refusals')):
        files += [os.path.join('refusals', x) for x in sorted(os.listdir(os.path.join(hits[0], 'refusals')))]
    for fn in files:
        src = os.path.join(hits[0], fn)
        if os.path.isfile(src):
            with open(src, 'rb') as fi:
                b = fi.read()
            assert len(b) == os.path.getsize(src), f'short read {src}'
            with open(os.path.join(dst, fn), 'wb') as fo:
                fo.write(b)
    led = os.path.join(dst, 'v_deep_ledger.csv')
    old = list(csv.DictReader(open(led, newline='')))
    done = TS.upgrade_seeded_headers(dst)
    assert done == [('v_deep_ledger.csv', 36, 46, len(old))], done
    new = list(csv.DictReader(open(led, newline='')))
    assert len(new) == len(old) and all(all(n[c] == v for c, v in o.items()) for o, n in zip(old, new))
    assert all(n[c] == '' for n in new for c in T.GLED_COLS_TABLE)
    ok, why = content('gate_ledger', led, stokes='V', cell='10h_18MHz', tier='deep')
    assert ok, why
    print(f'      {name}: {len(old)} rows upgraded 36 -> 46 by name; gate_ledger passes', flush=True)


TESTS = [test_a_real_published_base_upgraded_passes_the_ledger_test, test_attempt_rules_reads_adopted_only_with_its_adoption, test_base_rules_refusal_takes_one_pair_onto_an_adopted_base,
         test_adopt_overlay_refuses_another_attempt_or_a_changed_one,
         test_first_append_lays_the_overlay_writes_adopted_and_keeps_the_archive,
         test_second_append_onto_the_published_adopted_attempt_stays_adopted, test_the_content_test_applies_per_night,
         test_an_adoption_without_a_night_of_the_stokes_refuses_in_the_content_tests,
         test_a_symbolic_link_where_the_append_writes_refuses_before_the_engine,
         test_an_archive_changed_after_the_adoption_refuses, test_an_append_after_the_rules_moved_on_refuses,
         test_overlay_refusal_rows_carry_the_archived_newest_search_tag,
         test_overlay_rows_of_an_archive_without_refusal_rows_carry_its_directory_tag,
         test_a_linked_base_or_append_log_in_the_archive_refuses_before_the_engine,
         test_an_overlay_never_replaces_an_archived_file, test_a_laid_file_is_compared_with_the_sha1_adoption_recorded,
         test_lay_overlay_reads_the_adoption_again, test_an_overlay_file_outside_the_design_list_refuses,
         test_the_archive_is_checked_before_the_copy, test_the_copy_is_checked_before_the_overlay_is_laid,
         test_lay_overlay_refuses_a_changed_overlay_a_linked_directory_or_a_laid_link,
         test_the_nights_own_old_refusals_leave_the_staged_copy,
         test_the_published_deep_ledger_header_is_upgraded_in_the_staged_copy]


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
                                                      RR.ELEV_EPOCH_ENV: 'frame', 'P3_STAGING_ROOT': attempt,
                                                      RR.ELEV_FUNCTION_ENV: CFG.catalog_conform.DEEP_ELEV_FUNCTION}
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
