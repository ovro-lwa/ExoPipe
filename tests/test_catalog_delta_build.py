#!/usr/bin/env python3
"""Tests of exopipe/phase3/lib/catalog/delta_build.py: the file work of a night's delta build of the 10-minute catalog (the
delta build directory and the stage's content test). Synthetic tables only; the builder itself is tested in
tests/test_catalog_frozen_builder.py. Run: python3 tests/test_catalog_delta_build.py"""
import glob
import hashlib
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from exopipe.phase3.lib.catalog import conform_inputs as CI   # noqa: E402
from exopipe.phase3.lib.catalog import delta_build as DB   # noqa: E402

T = '/tmp/exopipe3_tests_catalog_delta_build'
N = [0, 0]
HEAD = 'cand_id,lst,band,date,snr,note'


def check(name, ok, detail=''):
    N[0] += 1
    N[1] += bool(ok)
    print(('PASS  ' if ok else 'FAIL  ') + name + ('' if ok else f'  [{detail}]'), flush=True)


def put(path, lines, term='\n'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        f.write(term.join(lines) + term)


def raw(path):
    with open(path, 'rb') as f:
        return f.read()


def refusal(fn, *a, **k):
    try:
        fn(*a, **k)
    except DB.DeltaRefusal as e:
        return str(e)
    return ''


def row(c, note='x'):
    return f'{c},05h,46MHz,{c.split("_")[1]},7.50,{note}'


def world(root):
    """An all-nights catalog directory A and two night directories N1, N2 (keys V_sb and I_sb; I_wb only in a night)."""
    A, N1, N2 = f'{root}/A', f'{root}/N1', f'{root}/N2'
    put(f'{A}/selected_V_sb.csv', [HEAD, row('V1_2030-01-02T00_b'), row('V1_2030-01-01T00_a', '"q,1"')])
    put(f'{A}/selected_I_sb.csv', [HEAD, row('I1_2030-01-01T00_a')])
    put(f'{A}/v_deep_images.csv', ['lst,scope,date', '05h,46MHz,2030-01-01T00'])
    put(f'{A}/pertie/pertie_detections.csv', ['cand_id,sys', 'V1_2030-01-02T00_b,1.0', 'V1_2030-01-01T00_a,1.1',
                                              'I1_2030-01-01T00_a,1.2'])
    put(f'{A}/leakveto/leakveto_05h_46MHz_V.csv', ['cand_id,veto', 'V1_2030-01-02T00_b,', 'V1_2030-01-01T00_a,'])
    put(f'{N1}/selected_V_sb.csv', [HEAD, row('V1_2030-01-05T03_z'), row('V1_2030-01-05T01_y')])
    put(f'{N1}/pertie/pertie_detections.csv', ['cand_id,sys', 'V1_2030-01-05T03_z,2.0', 'V1_2030-01-05T01_y,2.1'])
    put(f'{N1}/leakveto/leakveto_05h_46MHz_V.csv', ['cand_id,veto', 'V1_2030-01-05T03_z,leak', 'V1_2030-01-05T01_y,'])
    put(f'{N2}/selected_V_sb.csv', [HEAD, row('V1_2030-01-04T02_w')])
    put(f'{N2}/selected_I_sb.csv', [HEAD, row('I1_2030-01-04T02_w')])
    put(f'{N2}/pertie_detections.csv', ['cand_id,sys', 'V1_2030-01-04T02_w,3.0', 'I1_2030-01-04T02_w,3.1'])
    put(f'{N2}/leakveto/leakveto_05h_50MHz_V.csv', ['cand_id,veto', 'V1_2030-01-04T02_w,'])
    return A, N1, N2


def test_merge():
    A, N1, N2 = world(f'{T}/m')
    r = DB.merge(f'{A}/selected_V_sb.csv', [f'{N1}/selected_V_sb.csv', f'{N2}/selected_V_sb.csv'], f'{T}/m/o1.csv', 'selected')
    DB.merge(f'{A}/selected_V_sb.csv', [f'{N2}/selected_V_sb.csv', f'{N1}/selected_V_sb.csv'], f'{T}/m/o2.csv', 'selected')
    lines = raw(f'{T}/m/o1.csv').decode().split('\n')
    check('merge: the all-nights rows keep their bytes and their order, the header is written once',
          '\n'.join(lines[:3]) + '\n' == raw(f'{A}/selected_V_sb.csv').decode(), lines[:3])
    check('merge: the appended rows follow sorted by cand_id',
          [ln.split(',')[0] for ln in lines[3:6]] == ['V1_2030-01-04T02_w', 'V1_2030-01-05T01_y', 'V1_2030-01-05T03_z'], lines[3:])
    check('merge: the result does not depend on the order of the night tables', raw(f'{T}/m/o1.csv') == raw(f'{T}/m/o2.csv'))
    check('merge: it reports the rows per table and the appended detections',
          r['base'] == 2 and sorted(r['nights'].values()) == [1, 2] and len(r['appended']) == 3, r)
    check('merge: no partial file is left', not os.path.exists(f'{T}/m/o1.csv.part'))
    put(f'{T}/m/crlf.csv', [HEAD, row('V1_2030-01-01T00_a')], term='\r\n')
    DB.merge(f'{T}/m/crlf.csv', [f'{N2}/selected_V_sb.csv'], f'{T}/m/o3.csv', 'selected')
    check('merge: a table with CRLF line ends stays CRLF', raw(f'{T}/m/o3.csv').count(b'\r\n') == 3
          and raw(f'{T}/m/o3.csv').count(b'\n') == 3, raw(f'{T}/m/o3.csv'))
    put(f'{T}/m/other_head.csv', [HEAD + ',more', row('V1_2030-01-09T00_h') + ',1'])
    msg = refusal(DB.merge, f'{A}/selected_V_sb.csv', [f'{T}/m/other_head.csv'], f'{T}/m/o4.csv', 'selected')
    check('merge: a night table with another header refuses', 'header' in msg and msg.endswith('REFUSING'), msg)
    check('merge: a refusal writes nothing', not os.path.exists(f'{T}/m/o4.csv'))
    put(f'{T}/m/again.csv', [HEAD, row('V1_2030-01-02T00_b')])
    msg = refusal(DB.merge, f'{A}/selected_V_sb.csv', [f'{T}/m/again.csv'], f'{T}/m/o5.csv', 'selected')
    check('merge: a detection that is already in the all-nights table refuses (a night is appended once)',
          'V1_2030-01-02T00_b' in msg and 'appended once' in msg, msg)
    msg = refusal(DB.merge, f'{A}/selected_V_sb.csv', [f'{N1}/selected_V_sb.csv', f'{N1}/selected_V_sb.csv'], f'{T}/m/o6.csv', 's')
    check('merge: the same night table twice refuses', 'appended once' in msg, msg)
    put(f'{T}/m/multi.csv', [HEAD, 'V1_2030-01-08T00_m,05h,46MHz,d,7.5,"two', 'lines"'])
    msg = refusal(DB.merge, f'{A}/selected_V_sb.csv', [f'{T}/m/multi.csv'], f'{T}/m/o7.csv', 'selected')
    check('merge: a field that spans lines refuses', 'spans lines' in msg, msg)
    put(f'{T}/m/short.csv', [HEAD, 'V1_2030-01-08T00_s,05h'])
    msg = refusal(DB.merge, f'{A}/selected_V_sb.csv', [f'{T}/m/short.csv'], f'{T}/m/o8.csv', 'selected')
    check('merge: a line with another number of fields refuses', 'number of fields' in msg, msg)
    put(f'{T}/m/noid.csv', ['a,b', '1,2'])
    check('merge: a table without a cand_id column refuses', 'cand_id' in refusal(DB.merge, f'{T}/m/noid.csv', [], f'{T}/m/o9.csv', 's'))
    open(f'{T}/m/empty.csv', 'w').close()
    check('merge: an empty table refuses', 'empty' in refusal(DB.merge, f'{T}/m/empty.csv', [], f'{T}/m/o10.csv', 's'))


def test_assemble():
    A, N1, N2 = world(f'{T}/a')
    B = f'{T}/a/build'
    os.makedirs(f'{B}/stale')
    r = DB.assemble(B, A, [N1, N2], ('V_sb', 'I_sb', 'V_wb', 'I_wb'), 'noveto')
    check('assemble: an existing build directory is replaced', not os.path.exists(f'{B}/stale'))
    check('assemble: one selected file per key of the all-nights directory; a key no directory holds is left out',
          sorted(r['selected']) == ['I_sb', 'V_sb'] and sorted(os.listdir(B)) == ['pertie', 'selected_I_sb.csv',
                                                                                 'selected_V_sb.csv', 'v_deep_images.csv'],
          os.listdir(B))
    check('assemble: the selected rows are the all-nights rows plus every night\'s',
          r['selected']['V_sb']['base'] == 2 and len(r['selected']['V_sb']['appended']) == 3
          and r['selected']['I_sb']['appended'] == ['I1_2030-01-04T02_w'], r['selected'])
    check('assemble: the image table is the all-nights table, byte for byte',
          raw(f'{B}/v_deep_images.csv') == raw(f'{A}/v_deep_images.csv'))
    check('assemble: the window-tie table holds the all-nights rows and the nights\' (either layout of a directory)',
          r['pertie']['base'] == 3 and len(r['pertie']['appended']) == 4, r['pertie'])
    check('assemble: the build without the leak veto gets no leak-veto tables', not os.path.exists(f'{B}/leakveto')
          and r['leakveto'] == {} and r['vetoed'] == [])
    B2 = f'{T}/a/build2'
    r2 = DB.assemble(B2, A, [N2, N1], ('V_sb', 'I_sb'), 'noveto')
    same = all(raw(f'{B}/{x}') == raw(f'{B2}/{x}') for x in ('selected_V_sb.csv', 'selected_I_sb.csv',
                                                            'pertie/pertie_detections.csv'))
    check('assemble: the build directory does not depend on the order of the night directories', same and r2['pertie']['base'] == 3)
    Bv = f'{T}/a/buildv'
    rv = DB.assemble(Bv, A, [N1, N2], ('V_sb', 'I_sb'), 'veto')
    check('assemble (veto): the leak-veto tables are merged per file, a cell only a night has included',
          sorted(os.listdir(f'{Bv}/leakveto')) == ['leakveto_05h_46MHz_V.csv', 'leakveto_05h_50MHz_V.csv']
          and rv['leakveto']['leakveto_05h_46MHz_V.csv']['base'] == 2
          and rv['leakveto']['leakveto_05h_46MHz_V.csv']['appended'] == ['V1_2030-01-05T01_y', 'V1_2030-01-05T03_z'], rv['leakveto'])
    check('assemble (veto): it reports the detections the merged tables veto', rv['vetoed'] == ['V1_2030-01-05T03_z'], rv['vetoed'])
    shutil.rmtree(f'{A}/leakveto')
    msg = refusal(DB.assemble, f'{T}/a/b3', A, [N1], ('V_sb',), 'veto')
    check('assemble (veto): an all-nights directory without leak-veto tables refuses', 'leak-veto' in msg, msg)
    msg = refusal(DB.assemble, f'{T}/a/b4', A, [N1, N1], ('V_sb',), 'noveto')
    check('assemble: a night directory named twice refuses', 'twice' in msg, msg)
    msg = refusal(DB.assemble, f'{T}/a/b5', A, [A], ('V_sb',), 'noveto')
    check('assemble: the all-nights directory as a night directory refuses', 'named as a night' in msg, msg)
    put(f'{N1}/selected_I_wb.csv', [HEAD, row('I1_2030-01-05T03_wb')])
    msg = refusal(DB.assemble, f'{T}/a/b6', A, [N1], ('V_sb', 'I_wb'), 'noveto')
    check('assemble: night rows of a key the all-nights build made no catalog for refuse',
          'selected_I_wb.csv' in msg and 'build all nights again' in msg, msg)
    put(f'{N1}/selected_I_wb.csv', [HEAD])
    check('assemble: a night table of such a key with no row is passed over',
          sorted(DB.assemble(f'{T}/a/b7', A, [N1], ('V_sb', 'I_wb'), 'noveto')['selected']) == ['V_sb'])
    os.remove(f'{A}/v_deep_images.csv')
    check('assemble: a missing all-nights image table refuses',
          'image table' in refusal(DB.assemble, f'{T}/a/b8', A, [N1], ('V_sb',), 'noveto'))
    put(f'{A}/v_deep_images.csv', ['lst,scope,date'])
    shutil.rmtree(f'{N1}/pertie')
    check('assemble: a night directory without a window-tie table refuses',
          'window-tie' in refusal(DB.assemble, f'{T}/a/b9', A, [N1], ('V_sb',), 'noveto'))


def catalog(d, touched, masters, members, removed=(), record=True, dropped=None, omission=False, held=None):
    """A delta catalog directory: touched = [(band, source)], masters = [(band, source)], members = [(band, source, cand)];
    dropped: the cand_ids the record names as dropped by the deep omission (None: the record holds no omission key);
    omission: the record's omission as written (None: null, as the builder writes it without one; a dict: the builder's
    Omission.summary), in place of ``dropped``."""
    os.makedirs(d, exist_ok=True)
    if record:
        om = ({} if dropped is None else dict(omission=dict(path='deep_omission.csv', dropped=len(dropped),
                                                            dropped_cand_ids=sorted(dropped))))
        if omission is not False:
            om = dict(omission=omission)
        if held is not None:
            om['held'] = {c: ['46MHz', '2026-12-10', 'source below 7 sigma', 'per-hour delta of 10h 2026-12-10', 'GTI-0'] for c in held}
        with open(f'{d}/builder_delta.json', 'w') as f:
            json.dump(dict(new_detections=2, touched=[dict(identity_id=f'GTI-{i}', kind='new', sources=[[b, s, 1]])
                                                      for i, (b, s) in enumerate(touched)], **om), f)
    for band in sorted({b for b, _s in masters} | {b for b, _s, _c in members}):
        put(f'{d}/{band}_sources_master.csv', ['source_id,best_snr'] + [f'{s},8.0' for b, s in masters if b == band])
        put(f'{d}/{band}_source_members.csv', ['source_id,cand_id'] + [f'{s},{c}' for b, s, c in members if b == band])
    if removed:
        put(f'{d}/46MHz_sigma_stack_singleton_removed.csv', ['cand_id,why'] + [f'{c},single' for c in removed])


def test_content():
    D = f'{T}/c'
    catalog(f'{D}/ok', [('46MHz', 'J1'), ('50MHz', 'J2')], [('46MHz', 'J1'), ('50MHz', 'J2')],
            [('46MHz', 'J1', 'n1'), ('46MHz', 'J1', 'old1'), ('50MHz', 'J2', 'n2'), ('46MHz', 'J9', 'n4')], removed=['n3'])
    ok, detail, c = DB.content_test(f'{D}/ok', ['n1', 'n2', 'n3', 'n4'])
    check('content test: members of a delta source, a removed table and a source removed before the master table all count',
          ok and c['night_members'] == 3 and c['night_removed'] == 1 and c['sources'] == 2 and c['in_neither'] == 0, detail)
    ok, detail, c = DB.content_test(f'{D}/ok', ['n1', 'n2', 'n3', 'n4', 'n5'])
    check('content test: a selected detection of the night in neither a source nor a removed table fails',
          not ok and c['in_neither'] == 1 and 'n5' in detail, detail)
    ok, detail, c = DB.content_test(f'{D}/ok', ['n1', 'n2', 'n3', 'n4', 'n5'], vetoed=['n5'])
    check('content test (veto): a leak-vetoed detection of the night is a member of no source and passes',
          ok and c['night_vetoed'] == 1, detail)
    ok, detail, c = DB.content_test(f'{D}/ok', ['n1', 'n2'], vetoed=['n2'])
    check('content test (veto): a leak-vetoed detection that is a member fails', not ok and c['vetoed_but_member'] == 1, detail)
    # one delta holds every appended night: what an earlier night's delta removed is in no source and no removed table
    catalog(f'{D}/held', [('46MHz', 'J1')], [('46MHz', 'J1')], [('46MHz', 'J1', 'n1')], held=['n8'])
    catalog(f'{D}/heldm', [('46MHz', 'J1')], [('46MHz', 'J1')], [('46MHz', 'J1', 'n1')], held=['n1'])
    ok, detail, c = DB.content_test(f'{D}/held', ['n1', 'n8'], held=['n8', 'n9', 'n1'])
    check("content test: a detection an earlier night's delta removed, named so by the stage and by the record, passes and is "
          'counted; one the build judged again as before is a member',
          ok and c['held'] == 1 and '1 were removed by the delta of an earlier night' in detail, detail)
    for what, d, cands, h, want in (('that only the record names', 'held', ['n1', 'n8'], (), 'in_neither'),
                                    ('that only the stage names', 'held', ['n1', 'n9'], ['n9'], 'in_neither'),
                                    ('that is a member of a source', 'heldm', ['n1'], ['n1'], 'held_but_member')):
        ok, detail, c = DB.content_test(f'{D}/{d}', cands, held=h)
        check(f'content test: an earlier removal {what} fails', not ok and c[want] == 1, detail)
    catalog(f'{D}/untouched', [('46MHz', 'J1')], [('46MHz', 'J1'), ('46MHz', 'J7')], [('46MHz', 'J1', 'n1')])
    ok, detail, c = DB.content_test(f'{D}/untouched', ['n1'])
    check('content test: a source of no touched identity in a delta fails', not ok and c['untouched_sources'] == 1
          and '46MHz J7' in detail, detail)
    catalog(f'{D}/two', [('46MHz', 'J1'), ('46MHz', 'J2')], [('46MHz', 'J1'), ('46MHz', 'J2')],
            [('46MHz', 'J1', 'n1'), ('46MHz', 'J2', 'n1')])
    ok, detail, c = DB.content_test(f'{D}/two', ['n1'])
    check('content test: a detection that is a member of two sources fails', not ok and c['in_two_sources'] == 1, detail)
    catalog(f'{D}/norec', [], [('46MHz', 'J1')], [('46MHz', 'J1', 'n1')], record=False)
    ok, detail, c = DB.content_test(f'{D}/norec', ['n1'])
    check('content test: a catalog directory without the delta record fails', not ok and 'builder_delta.json' in detail, detail)
    catalog(f'{D}/empty', [], [], [])
    ok, detail, c = DB.content_test(f'{D}/empty', [])
    check('content test: a delta without a touched identity and a night without a selected detection pass', ok and c['sources'] == 0, detail)


def test_content_omitted():
    """The night's detections in OMIT cells of the deep omission (dropped by the runner before the builder: in no catalog
    table) count as accounted for when they are members of no source and the delta record names exactly them as dropped."""
    D = f'{T}/co'
    src = ([('46MHz', 'J1'), ('50MHz', 'J2')], [('46MHz', 'J1'), ('50MHz', 'J2')],
           [('46MHz', 'J1', 'n1'), ('46MHz', 'J1', 'old1'), ('50MHz', 'J2', 'n2')])
    catalog(f'{D}/om', *src, removed=['n3'], dropped=['n5', 'n6', 'old7'])
    ok, detail, c = DB.content_test(f'{D}/om', ['n1', 'n2', 'n3', 'n5', 'n6'], omitted=['n5', 'n6'])
    check('content test: OMIT-cell detections the record names as dropped, members of no source, pass (an all-nights row the '
          'record also names is not the night\'s)',
          ok and c['night_omitted'] == 2 and c['in_neither'] == 0 and c['omission_mismatch'] == 0
          and '2 are in OMIT cells of the deep omission' in detail, detail)
    ok, detail, c = DB.content_test(f'{D}/om', ['n1', 'n2', 'n3', 'n5', 'n6'])
    check('content test: the same detections without the stage\'s omitted set fail (in neither, and the record names them '
          'as dropped while the stage reads no OMIT cell)',
          not ok and c['in_neither'] == 2 and c['omission_mismatch'] == 2 and "in no OMIT cell ['n5', 'n6']" in detail, detail)
    catalog(f'{D}/member', *src, removed=['n3'], dropped=['n1', 'n5'])
    ok, detail, c = DB.content_test(f'{D}/member', ['n1', 'n2', 'n3', 'n5'], omitted=['n1', 'n5'])
    check('content test: an OMIT-cell detection that is a member of a source fails (record and stage agree on it)',
          not ok and c['omitted_but_member'] == 1 and c['omission_mismatch'] == 0 and c['in_neither'] == 0
          and "OMIT-cell detections that are members ['n1']" in detail, detail)
    catalog(f'{D}/undecided', *src, removed=['n3'], dropped=['n2'])
    ok, detail, c = DB.content_test(f'{D}/undecided', ['n1', 'n2', 'n3'])
    check('content test: a detection the delta record names as dropped while the stage reads no OMIT cell for it fails, '
          'even when it is a member of a source',
          not ok and c['omission_mismatch'] == 1 and c['in_neither'] == 0 and c['omitted_but_member'] == 0
          and "in no OMIT cell ['n2']" in detail, detail)
    catalog(f'{D}/half', *src, removed=['n3'], dropped=['n5'])
    ok, detail, c = DB.content_test(f'{D}/half', ['n1', 'n2', 'n3', 'n5', 'n6'], omitted=['n5', 'n6'])
    check('content test: an OMIT-cell detection the delta record does not name as dropped fails',
          not ok and c['omission_mismatch'] == 1 and c['in_neither'] == 0
          and "does not name as dropped ['n6']" in detail, detail)
    catalog(f'{D}/norecom', *src, removed=['n3'])
    ok, detail, c = DB.content_test(f'{D}/norecom', ['n1', 'n2', 'n3', 'n5'], omitted=['n5'])
    check('content test: a delta record without an omission while the stage reads an OMIT-cell detection fails',
          not ok and c['omission_mismatch'] == 1, detail)
    ok, detail, c = DB.content_test(f'{D}/norecom', ['n1', 'n2', 'n3'])
    check('content test: without OMIT cells and without a recorded omission the counts are zero and the test passes',
          ok and c['night_omitted'] == 0 and c['omission_mismatch'] == 0 and c['omitted_but_member'] == 0, detail)
    catalog(f'{D}/veto', *src, removed=['n3'], dropped=['n6'])
    ok, detail, c = DB.content_test(f'{D}/veto', ['n1', 'n2', 'n3', 'n5', 'n6'], vetoed=['n5'], omitted=['n6'])
    check('content test (veto build): a leak-vetoed detection and an OMIT-cell detection, each in no source, pass together',
          ok and c['night_vetoed'] == 1 and c['night_omitted'] == 1 and c['in_neither'] == 0, detail)
    ok, detail, c = DB.content_test(f'{D}/veto', ['n1', 'n2', 'n3', 'n6'], vetoed=['n2'], omitted=['n6'])
    check('content test (veto build): a leak-vetoed member still fails with an OMIT-cell detection beside it',
          not ok and c['vetoed_but_member'] == 1 and c['night_omitted'] == 1 and c['omission_mismatch'] == 0, detail)
    # the builder never reads an OMIT row: an OMIT-cell detection in a removed table was read by the builder
    catalog(f'{D}/omrem', *src, removed=['n3'], dropped=['n3'])
    ok, detail, c = DB.content_test(f'{D}/omrem', ['n1', 'n2', 'n3'], omitted=['n3'])
    check('content test: an OMIT-cell detection in a removed table fails (record and stage agree on it)',
          not ok and c['omitted_but_removed'] == 1 and c['omission_mismatch'] == 0 and c['omitted_but_member'] == 0
          and c['in_neither'] == 0 and "OMIT-cell detections in a removed table ['n3']" in detail, detail)
    ok, detail, c = DB.content_test(f'{D}/omrem', ['n1', 'n2', 'n3'])
    check('content test: a detection the delta record names as dropped that is in a removed table and in no OMIT cell fails',
          not ok and c['omission_mismatch'] == 1 and c['omitted_but_removed'] == 0 and c['in_neither'] == 0
          and "in no OMIT cell ['n3']" in detail, detail)
    catalog(f'{D}/omboth', *src, removed=['n1', 'n3'], dropped=['n1'])
    ok, detail, c = DB.content_test(f'{D}/omboth', ['n1', 'n2', 'n3'], omitted=['n1'])
    check('content test: an OMIT-cell detection that is a member AND in a removed table counts as both',
          not ok and c['omitted_but_member'] == 1 and c['omitted_but_removed'] == 1 and c['omission_mismatch'] == 0, detail)
    # the builder writes "omission": null when it ran without one (wraps/builder_grouping.py, the delta record)
    catalog(f'{D}/null', *src, removed=['n3'], omission=None)
    ok, detail, c = DB.content_test(f'{D}/null', ['n1', 'n2', 'n3'])
    check('content test: a delta record with "omission": null and no OMIT-cell detection passes (no stage table given)',
          ok and c['omission_mismatch'] == 0 and c['night_omitted'] == 0 and c['omission_table_differs'] == 0, detail)
    ok, detail, c = DB.content_test(f'{D}/null', ['n1', 'n2', 'n3', 'n5'], omitted=['n5'])
    check('content test: a delta record with "omission": null fails when the stage reads an OMIT-cell detection',
          not ok and c['omission_mismatch'] == 1 and c['in_neither'] == 0, detail)


def omission_table(path, rows, rate):
    """A real deep-omission decision table (deep_omission.csv) and its coverage record (wraps/builder_grouping.write_cells):
    rows = [(lst, band, night, stokes, verdict, reason)], rate = {(lst, band, night, stokes): number of detections}."""
    from exopipe.phase3.lib.catalog.wraps import builder_grouping as BG
    put(path, ['lst,band,night,stokes,verdict,reason'] + [','.join(r) for r in rows])
    BG.write_cells(path, rate)
    return BG.Omission(path)


OM_ROWS = [('23h', 'Blue', '2030-01-05', 'V', 'OMIT', 'wideband-member: 73MHz ABSENT this night'),
           ('23h', 'Blue', '2030-01-01', 'V', 'OMIT', 'wideband-member: 73MHz ABSENT this night')]
OM_RATE = {('23h', 'Blue', '2030-01-05', 'V'): 2, ('23h', 'Red', '2030-01-05', 'V'): 1, ('23h', 'Blue', '2030-01-01', 'V'): 1,
           ('23h', 'Red', '2030-01-01', 'V'): 1, ('23h', 'Blue', '2030-01-05', 'I'): 1}


def test_key_content_test():
    """delta_build.key_content_test, the stage's one call per hour and key (tier_sublst._build_delta, both tags), on a REAL
    deep omission (decision table + coverage record) and a catalog directory whose record holds the builder's own
    Omission.summary of the rows wraps/builder_grouping.omission_input dropped from the build's input."""
    from exopipe.phase3.lib.catalog.wraps import builder_grouping as BG
    S = f'{T}/kc'
    om = omission_table(f'{S}/omit/deep_omission.csv', OM_ROWS, OM_RATE)
    A1, A2 = 'V1_23h_2030-01-01T00_Red_0001', 'V1_23h_2030-01-01T01_Blue_0002'          # all-nights rows (A2: OMIT cell)
    n1, n2, n3 = 'V1_23h_2030-01-05T02_Blue_0063', 'V1_23h_2030-01-05T03_Blue_0064', 'V1_23h_2030-01-05T04_Red_0065'
    sel = f'{S}/build/selected_V_wb.csv'
    put(sel, ['cand_id,lst,band,date,stokes,snr', f'{A1},23h,Red,2030-01-01T00,V,7', f'{A2},23h,Blue,2030-01-01T01,V,7',
              f'{n1},23h,Blue,2030-01-05T02,V,7', f'{n2},23h,Blue,2030-01-05T03,V,7', f'{n3},23h,Red,2030-01-05T04,V,7'])
    _p, gone = BG.omission_input(sel, f'{S}/cat_ok', om)
    summ = om.summary(gone)
    check('key content test fixture: the builder wrap drops the night\'s two OMIT rows and the all-nights OMIT row',
          sorted(summ['dropped_cand_ids']) == sorted([A2, n1, n2]), summ['dropped_cand_ids'])
    src = ([('73MHz', 'J1')], [('73MHz', 'J1')], [('73MHz', 'J1', A1), ('73MHz', 'J1', n3)])
    night = [n1, n2, n3]
    catalog(f'{S}/cat_ok', *src, omission=summ)
    ok, detail, c = DB.key_content_test(f'{S}/cat_ok', sel, night, om)
    check('key content test: the night\'s OMIT-cell detections, dropped by the builder under the stage\'s table and in no '
          'source, pass',
          ok and c['night_omitted'] == 2 and c['night_members'] == 1 and c['omission_mismatch'] == 0
          and c['omission_table_differs'] == 0 and c['omission_refused'] == 0
          and '2 are in OMIT cells of the deep omission' in detail, detail)
    ok, detail, c = DB.key_content_test(f'{S}/cat_ok', sel, night, om, vetoed=[n3])
    check('key content test (veto build): the vetoed list reaches the test (a vetoed member fails)',
          not ok and c['vetoed_but_member'] == 1 and c['night_omitted'] == 2, detail)
    om2 = omission_table(f'{S}/other/deep_omission.csv', [r[:5] + ('another reason',) for r in OM_ROWS], OM_RATE)
    ok, detail, c = DB.key_content_test(f'{S}/cat_ok', sel, night, om2)
    check('key content test: a delta record whose omission is another table (same verdicts, other bytes) fails',
          not ok and c['omission_table_differs'] == 1 and c['omission_mismatch'] == 0 and c['night_omitted'] == 2
          and 'is not the table the stage read' in detail and om2.path in detail, detail)
    # the table check compares CONTENT (Omission.same: the sha256 of the decision table and of its coverage record), never
    # the path: the grouping's recorded table path changes with every item while its bytes stay the same
    mv = f'{S}/moved/deep_omission.csv'
    os.makedirs(os.path.dirname(mv), exist_ok=True)
    shutil.copyfile(om.path, mv)
    shutil.copyfile(om.cells_path, BG.cells_path(mv))
    omc = BG.Omission(mv)
    catalog(f'{S}/cat_moved', *src, omission=omc.summary(gone))
    ok, detail, c = DB.key_content_test(f'{S}/cat_moved', sel, night, om)
    check('key content test: a record naming the same decision table and coverage record bytes at another path passes '
          '(content, not path)',
          ok and omc.path != om.path and (omc.sha256, omc.cells_sha256) == (om.sha256, om.cells_sha256)
          and c['omission_table_differs'] == 0 and c['night_omitted'] == 2, detail)
    catalog(f'{S}/cat_samepath', *src, omission=dict(summ, path=om2.path, cells_path=om2.cells_path))
    ok, detail, c = DB.key_content_test(f'{S}/cat_samepath', sel, night, om2)
    check('key content test: a record naming the stage\'s table path with other bytes (the table rewritten after the build) '
          'fails',
          not ok and c['omission_table_differs'] == 1 and c['omission_mismatch'] == 0 and c['night_omitted'] == 2
          and 'is not the table the stage read' in detail, detail)
    omr = omission_table(f'{S}/cov2/deep_omission.csv', OM_ROWS, {**OM_RATE, ('23h', 'Red', '2030-01-07', 'V'): 1})
    catalog(f'{S}/cat_cells', *src, omission=dict(omr.summary(gone), path=om.path, cells_path=om.cells_path))
    ok, detail, c = DB.key_content_test(f'{S}/cat_cells', sel, night, om)
    check('key content test: a record naming the stage\'s decision table (same path, same sha256) with another coverage '
          'record fails',
          not ok and omr.sha256 == om.sha256 and omr.cells_sha256 != om.cells_sha256
          and c['omission_table_differs'] == 1 and c['omission_mismatch'] == 0 and c['night_omitted'] == 2
          and 'is not the table the stage read' in detail and omr.cells_sha256[:12] in detail, detail)
    catalog(f'{S}/cat_null', *src, omission=None)
    ok, detail, c = DB.key_content_test(f'{S}/cat_null', sel, night, om)
    check('key content test: a delta record with "omission": null fails (the builder ran without the stage\'s table)',
          not ok and c['omission_table_differs'] == 1 and c['omission_mismatch'] == 2, detail)
    catalog(f'{S}/cat_extra', *src, omission=dict(summ, dropped_cand_ids=sorted(summ['dropped_cand_ids'] + [n3])))
    ok, detail, c = DB.key_content_test(f'{S}/cat_extra', sel, night, om)
    check('key content test: a record naming a kept night detection as dropped fails as a mismatch, not by trusting the '
          'record (the stage\'s own reading decides what is omitted)',
          not ok and c['omission_mismatch'] == 1 and c['night_omitted'] == 2 and c['omitted_but_member'] == 0
          and f"in no OMIT cell ['{n3}']" in detail, detail)
    catalog(f'{S}/cat_short', *src, omission=dict(summ, dropped_cand_ids=sorted([A2, n1])))
    ok, detail, c = DB.key_content_test(f'{S}/cat_short', sel, night, om)
    check('key content test: a record that leaves out a night OMIT-cell detection fails',
          not ok and c['omission_mismatch'] == 1 and f"does not name as dropped ['{n2}']" in detail, detail)
    ok, detail, c = DB.key_content_test(f'{S}/cat_ok', sel, [n3], om)
    check('key content test: the record\'s drops of other nights\' rows are not the night\'s (a night without OMIT-cell '
          'detections passes)', ok and c['night_omitted'] == 0 and c['omission_mismatch'] == 0, detail)
    n4 = 'V1_23h_2030-01-09T01_Blue_0070'
    sel_unc = f'{S}/build_unc/selected_V_wb.csv'
    put(sel_unc, ['cand_id,lst,band,date,stokes,snr', f'{n1},23h,Blue,2030-01-05T02,V,7', f'{n4},23h,Blue,2030-01-09T01,V,7'])
    ok, detail, c = DB.key_content_test(f'{S}/cat_ok', sel_unc, [n1, n4], om)
    check('key content test: a night detection of a cell the table does not decide fails with the S-G28 refusal (fail '
          'closed, never a pass)',
          not ok and detail.startswith('S-G28') and 'no verdict' in detail and '2030-01-09' in detail
          and c.get('omission_refused') == 1, detail)
    sel_bad = f'{S}/build_bad/selected_V_wb.csv'
    put(sel_bad, ['cand_id,lst,band,date,stokes,snr', f'{n1},23h,Blue,2030-01-05T02,V,7', 'oddname,23h,Blue,2030-01-05T02,V,7'])
    ok, detail, c = DB.key_content_test(f'{S}/cat_ok', sel_bad, [n1, 'oddname'], om)
    check('key content test: a night detection whose cand_id names no cell fails with the S-G28 refusal',
          not ok and detail.startswith('S-G28') and 'does not name' in detail and c.get('omission_refused') == 1, detail)
    ok, detail, c = DB.key_content_test(f'{S}/cat_ok', sel_unc, [n1], om)
    check('key content test: an undecided cell of a row outside the night\'s detections is not read', ok, detail)


def test_omitted_in_parity():
    """grouping_stage.omitted_in (the stage's reading) drops exactly what wraps/builder_grouping.omission_input (the
    builder's wrap) drops, on a REAL deep omission: an empty Stokes (the cand_id's letter), a row Stokes other than the
    cand_id's letter (the row's wins), no Stokes column, a kept cell and an all-nights OMIT row."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    from exopipe.phase3.lib.catalog.wraps import builder_grouping as BG
    S = f'{T}/parity'
    om = omission_table(f'{S}/omit/deep_omission.csv', OM_ROWS, OM_RATE)
    v1, v2 = 'V1_23h_2030-01-05T02_Blue_0001', 'V1_23h_2030-01-05T03_Blue_0002'
    i3, v4, v5 = 'I1_23h_2030-01-05T03_Blue_0003', 'V1_23h_2030-01-05T04_Red_0004', 'V1_23h_2030-01-01T00_Blue_0005'
    cases = {
        'with_stokes': (['cand_id,lst,band,date,stokes', f'{v1},23h,Blue,2030-01-05T02,V', f'{v2},23h,Blue,2030-01-05T03,',
                         f'{i3},23h,Blue,2030-01-05T03,V', f'{v4},23h,Red,2030-01-05T04,V', f'{v5},23h,Blue,2030-01-01T00,V'],
                        {v1, v2, i3, v5}),
        'no_stokes_column': (['cand_id,lst,band,date', f'{v1},23h,Blue,2030-01-05T02', f'{i3},23h,Blue,2030-01-05T03',
                              f'{v4},23h,Red,2030-01-05T04'], {v1}),
    }
    for name, (lines, want) in cases.items():
        sel = f'{S}/{name}/selected_V_wb.csv'
        put(sel, lines)
        ids = [ln.split(',')[0] for ln in lines[1:]]
        _p, gone = BG.omission_input(sel, f'{S}/{name}/source_catalogs_noveto_V_wb', om)
        builder = {r['cand_id'] for r in gone}
        night = {c for c in ids if '2030-01-05' in c}
        check(f'omitted_in parity ({name}): the stage reads exactly the builder\'s drop, over all rows and over the night\'s',
              builder == want and GS.omitted_in(sel, ids, om) == builder
              and GS.omitted_in(sel, night, om) == builder & night, (sorted(builder), sorted(want)))


def test_omitted_in():
    """grouping_stage.omitted_in: the stage's own reading of the deep omission over the build's input (the test GS.covers
    applies): only detections of the given set, only rows of OMIT cells; an undecided cell or a cand_id naming no cell
    refuses."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    bg = GS._bg()

    class Om:
        def __init__(self, omit, uncovered=(), bad=()):
            self.omit, self.unc, self.bad, self.calls = set(omit), set(uncovered), set(bad), []

        def omitted(self, cand_id, stokes=None, lst=None):
            self.calls.append((cand_id, stokes, lst))
            if cand_id in self.bad:
                raise bg.Refused(f'{cand_id!r} does not name its (LST, night, band) - REFUSING')
            if cand_id in self.unc:
                raise bg.Uncovered((lst, 'Blue', '2030-01-05', stokes))
            return (lst, 'Blue', '2030-01-05', stokes) if cand_id in self.omit else None

        def uncovered(self, cells, what):
            return bg.Refused(f'{len(cells)} cell(s) of {what} have no verdict - REFUSING')
    sel = f'{T}/oi/selected_V_wb.csv'
    put(sel, ['cand_id,lst,band,date,stokes', 'V1_a,23h,Blue,2030-01-01T00,V', 'V1_n5,23h,Blue,2030-01-05T02,V',
              'V1_n6,23h,Blue,2030-01-05T03,V', 'V1_n7,23h,Blue,2030-01-05T04,V'])
    om = Om(['V1_a', 'V1_n5', 'V1_n6'])
    got = GS.omitted_in(sel, ['V1_n5', 'V1_n7', 'V1_nx'], om)
    check('omitted_in: the given detections whose rows lie in OMIT cells, read with the row\'s Stokes and LST; an all-nights '
          'row outside the set and a detection without a row are not counted',
          got == {'V1_n5'} and sorted(c for c, _s, _l in om.calls) == ['V1_n5', 'V1_n7']
          and all(st == 'V' and l == '23h' for _c, st, l in om.calls), (got, om.calls))
    check('omitted_in: no omission, no OMIT-cell detection', GS.omitted_in(sel, ['V1_n5'], None) == set())

    def refused(*a):
        try:
            GS.omitted_in(*a)
        except GS.StageRefusal as e:
            return str(e)
        return ''
    msg = refused(sel, ['V1_n5', 'V1_n6'], Om(['V1_n5'], uncovered=['V1_n6']))
    check('omitted_in: a detection of a cell the table does not decide refuses (S-G28, fail closed)',
          msg.startswith('S-G28') and 'no verdict' in msg, msg)
    msg = refused(sel, ['V1_n5'], Om([], bad=['V1_n5']))
    check('omitted_in: a cand_id that names no cell refuses (S-G28)', msg.startswith('S-G28') and 'does not name' in msg, msg)


def test_own_delta():
    """tier_sublst._own_delta: a night's delta directory of a key is replaced (or removed) only when empty, finished
    (builder_delta.json) or left by a failed pass (the started marker); anything else refuses."""
    from exopipe.phase3.lib.catalog import tier_sublst as TS
    from exopipe.phase3.core.record import Refusal
    base = f'{T}/own'
    def verdict(files):
        d = f'{base}/{len(files)}_{"_".join(f.strip(".") for f in files)}'
        os.makedirs(d)
        for f in files:
            put(f'{d}/{f}', ['x'])
        try:
            TS._own_delta(d, 'I_wb', 'noveto')
        except Refusal as e:
            return str(e)
        return ''
    check('own delta: an empty directory, a finished delta and a failed pass\'s are this stage\'s own',
          verdict([]) == '' and verdict([DB.DELTA_RECORD, 'Red_source_members.csv']) == ''
          and verdict([TS.DELTA_STARTED, 'Red_source_members.csv']) == '')
    check('own delta: a directory with other files only refuses', 'not replaced' in verdict(['Red_source_members.csv']))


def test_recorded_inputs():
    """grouping_stage.recorded_inputs: what the latest done grouping run was assembled from (the nights a delta build appends)."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    G = f'{T}/g'
    table = f'{G}/grouping_V/{GS.DETECTIONS}'
    put(table, ['cand_id,identity_id', 'c1,GTI-1'])

    def record(name, finished, status='done', nights=(('05h', '/n/1'), ('06h', '/n/2')), inp=None, sha=None, stokes=('V',)):
        os.makedirs(f'{G}/_records/catalog', exist_ok=True)
        meta = dict(stage=GS.STAGE, stokes=list(stokes), input={'05h': '/all/05h'} if inp is None else inp,
                    tables={'V': dict(path=table, sha1=sha or GS.table_digest(table))})
        if nights:
            meta['input_nights'] = [list(x) for x in nights]
        with open(f'{G}/_records/catalog/{name}.json', 'w') as f:
            json.dump(dict(status=status, finished=finished, meta=meta), f)
    record('a', '2030-01-01T00:00:00Z', nights=())
    runs, nd = GS.recorded_inputs(G, 'V')
    check('recorded inputs: an all-nights grouping run names its all-nights directories and no night',
          runs == {'05h': '/all/05h'} and nd == [], (runs, nd))
    record('b', '2030-01-02T00:00:00Z')
    runs, nd = GS.recorded_inputs(G, 'V')
    check('recorded inputs: the LATEST run counts, with the nights it was run with', nd == [('05h', '/n/1'), ('06h', '/n/2')], nd)
    check('recorded inputs: the table and sha1 are those of the same record', GS.recorded_table(G, 'V') == (table, GS.table_digest(table)))
    r3 = GS.recorded_inputs(G, 'V', with_table=True)
    check('recorded inputs: with_table gives the nights and the table of one read of the record',
          r3 == (runs, nd, (table, GS.table_digest(table))), r3)
    record('c', '2030-01-03T00:00:00Z', inp='/a/direct/input.csv')
    check('recorded inputs: a run on a direct input names no LST directory', GS.recorded_inputs(G, 'V')[0] == {})

    def refused(fn):
        try:
            fn(G, 'V')
        except GS.StageRefusal as e:
            return str(e)
        return ''
    record('d', '2030-01-04T00:00:00Z', status='refused')
    check('recorded inputs: a latest run that did not end done refuses', 'REFUSING' in refused(GS.recorded_inputs))
    record('e', '2030-01-05T00:00:00Z', sha='0' * 40)
    check('recorded inputs: a table changed since its run refuses', 'changed since' in refused(GS.recorded_inputs))
    check('recorded inputs: no record of the Stokes refuses',
          'no record' in (lambda: refused(lambda g, s_: GS.recorded_inputs(g, 'I')))())


# ---- the catalog view of an LST hour (design 2.3a, stages 1 and 2) -----------------------------------------------------
GHEAD = 'cand_id,identity_id,identity_name,multiples_id,multiples_name,lst,date,multiple,multiplicity,stokes,band'
SV = 'rank,source_id,identity_id,band,best_cand_id,best_snr,review_dir,note'
MS = 'source_id,identity_id,band,best_cand_id,best_snr,review_dir,note'


def grouping(path, rows):
    """rows: (cand_id, identity_id, identity_name, multiples_id[, lst (05h)[, band (46MHz)]]); Stokes V"""
    put(path, [GHEAD] + [f'{r[0]},{r[1]},{r[2]},{r[3]},{r[3]}n,{r[4] if len(r) > 4 else "05h"},2030-01-01T00,0,1,V,'
                         f'{r[5] if len(r) > 5 else "46MHz"}' for r in rows])
    return DB.read_grouping(path)


def digests(g):
    from exopipe.phase3.lib.catalog.wraps import builder_grouping as BG
    T, mg = g[0], g[1]
    return {c: [T[c]['identity_id'], BG.group_digest_of(mg[T[c]['multiples_id']])] for c in T}


def src(name, ident, cand, snr, rank='', note='x'):
    rev = f'candidates/46MHz/{rank}_46MHz_{name}' if rank else ''
    return ((f'{rank},' if rank is not None else '') + f'{name},{name},46MHz,{cand},{snr},{rev},{note}')


def view_world(root):
    """An all-nights catalog directory A of one key under the table OLD, and a delta D of a night under the table NEW: the
    night adds n1 (a new identity G6, tied in S/N with two earlier sources) and n2 (joins G3, which is renamed J0003 -> J0033);
    G2 shares G3's multiples-level group, so it is regrouped. G1, G4, G5 (a removed singleton) and G7 are untouched."""
    A, D = f'{root}/A/source_catalogs_noveto_V_sb', f'{root}/N/source_catalogs_noveto_V_sb'
    old = [('c1', 'G1', 'J0001', 'M1'), ('c2', 'G2', 'J0002', 'M2'), ('c3', 'G3', 'J0003', 'M2'), ('c4', 'G4', 'J0004', 'M4'),
           ('c5', 'G5', 'J0005', 'M5'), ('c7', 'G7', 'J0007', 'M7')]
    new = [r if r[0] != 'c3' else ('c3', 'G3', 'J0033', 'M2') for r in old] + [('n1', 'G6', 'J0006', 'M6'), ('n2', 'G3', 'J0033', 'M2')]
    gold, gnew = grouping(f'{root}/old/detections.csv', old), grouping(f'{root}/new/detections.csv', new)
    put(f'{A}/46MHz_sources_survivors.csv', [SV, src('J0001', 'G1', 'c1', '12.00', 'rank0001', '"q,1"'),
                                             src('J0002', 'G2', 'c2', '9.50', 'rank0002'), src('J0007', 'G7', 'c7', '9.50', 'rank0003'),
                                             src('J0003', 'G3', 'c3', '8.00', 'rank0004')], term='\r\n')
    put(f'{A}/46MHz_sources_master.csv', [MS, src('J0001', 'G1', 'c1', '12.00', 'rank0001', '"q,1"')[9:],
                                          src('J0002', 'G2', 'c2', '9.50', 'rank0002')[9:], src('J0007', 'G7', 'c7', '9.50', 'rank0003')[9:],
                                          src('J0003', 'G3', 'c3', '8.00', 'rank0004')[9:], src('J0004', 'G4', 'c4', '6.00', None)],
        term='\r\n')
    put(f'{A}/46MHz_source_members.csv', ['source_id,band,cand_id', 'J0001,46MHz,c1', 'J0002,46MHz,c2', 'J0007,46MHz,c7',
                                          'J0003,46MHz,c3', 'J0004,46MHz,c4'], term='\r\n')
    put(f'{A}/46MHz_sigma_stack_singleton_removed.csv', ['cand_id,lst', 'c5,05h'], term='\r\n')
    put(f'{A}/E_params.json', ['{"frozen": 1}'])
    # c5 is vetoed in the all-nights build too: a delta never vetoes a detection the all-nights build kept
    # (Frozen._prepare refuses that state), so the fixture is one the builder can write
    put(f'{A}/builder_frozen.json', [json.dumps(dict(version=2, grouping_table=dict(path=f'{root}/old/detections.csv', sha1=gold[2]),
                                                     rows={c: v for c, v in digests(gold).items() if c != 'c5'},
                                                     vetoed=['c5']))])
    put(f'{A}/grouping_table.json', [json.dumps(dict(table=f'{root}/old/detections.csv', table_sha1=gold[2], tier='10min',
                                                     frozen_record_sha256=hashlib.sha256(raw(f'{A}/builder_frozen.json')).hexdigest()))])
    put(f'{D}/46MHz_sources_survivors.csv', [SV, src('J0002', 'G2', 'c2', '9.50', ''), src('J0033', 'G3', 'n2', '10.00', ''),
                                             src('J0006', 'G6', 'n1', '9.50', '')], term='\r\n')
    put(f'{D}/46MHz_sources_master.csv', [MS, src('J0002', 'G2', 'c2', '9.50', None), src('J0033', 'G3', 'n2', '10.00', None),
                                          src('J0006', 'G6', 'n1', '9.50', None)], term='\r\n')
    put(f'{D}/46MHz_source_members.csv', ['source_id,band,cand_id', 'J0002,46MHz,c2', 'J0033,46MHz,c3', 'J0033,46MHz,n2',
                                          'J0006,46MHz,n1'], term='\r\n')
    put(f'{D}/46MHz_sigma_stack_singleton_removed.csv', ['cand_id,lst'], term='\r\n')
    put(f'{D}/grouping_table.json', [json.dumps(dict(table=f'{root}/new/detections.csv', table_sha1=gnew[2], tier='10min'))])
    touched = [dict(identity_id='G2', identity_name='J0002', replaces=[['46MHz', 'J0002']], sources=[['46MHz', 'J0002', 1]]),
               dict(identity_id='G3', identity_name='J0033', replaces=[['46MHz', 'J0003']], sources=[['46MHz', 'J0033', 1]]),
               dict(identity_id='G6', identity_name='J0006', replaces=[], sources=[['46MHz', 'J0006', 1]])]
    dl = dict(version=2, grouping_table=dict(path=f'{root}/new/detections.csv', sha1=gnew[2]), touched=touched,
              frozen_record_sha1=DB._sha1(f'{A}/builder_frozen.json'),
              rows={c: v for c, v in digests(gnew).items() if c not in ('c5',)}, vetoed=['c5'])
    put(f'{D}/builder_delta.json', [json.dumps(dl)])
    return A, D, gold, gnew, dl


def csvrows(path):
    import csv
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def test_view():
    R = f'{T}/view'
    A, D, gold, gnew, dl = view_world(R)
    told, tnew = f'{R}/old/detections.csv', f'{R}/new/detections.csv'
    frz = f'{A}/builder_frozen.json'
    # the certificate
    c_own = DB.certificate(frz, gold, told, lst='05h', key='V_sb')
    check('certificate: a build under its own table is untouched', c_own['ok'] is True and c_own['differing'] == 0
          and c_own['detections'] == 5 and c_own['table_to']['sha1'] == gold[2] and len(c_own['table_to']['sha256']) == 64
          and c_own['lst'] == '05h' and c_own['key'] == 'V_sb' and c_own['record_sha1'] == DB._sha1(frz), c_own)
    c_new = DB.certificate(frz, gnew, tnew)
    check('certificate: a regroup of the hour\'s detections is not ok (the renamed identity and its group\'s other identity)',
          c_new['ok'] is False and c_new['differing'] == 2 and {e[0] for e in c_new['examples']} == {'c2', 'c3'}, c_new)
    gone = grouping(f'{R}/gone/detections.csv', [('c1', 'G1', 'J0001', 'M1')])
    c = DB.certificate(frz, gone, f'{R}/gone/detections.csv')
    check('certificate: a detection missing from the table is not ok', c['ok'] is False and c['differing'] == 4, c)
    moved = grouping(f'{R}/moved/detections.csv', [('c1', 'G9', 'J0001', 'M1')] + [r for r in
                     [('c2', 'G2', 'J0002', 'M2'), ('c3', 'G3', 'J0003', 'M2'), ('c4', 'G4', 'J0004', 'M4'),
                      ('c5', 'G5', 'J0005', 'M5'), ('c7', 'G7', 'J0007', 'M7')]])
    c = DB.certificate(frz, moved, f'{R}/moved/detections.csv')
    check('certificate: a detection under another identity is not ok', c['ok'] is False and c['examples'][0][0] == 'c1'
          and 'G1 -> G9' in c['examples'][0][1], c)
    put(f'{R}/norows.json', [json.dumps(dict(version=2))])
    c = DB.certificate(f'{R}/norows.json', gold, told)
    check('certificate: a record without per-detection grouping is not ok', c['ok'] is False and 'rows' in c.get('why', ''), c)
    c_dl = DB.certificate(f'{D}/builder_delta.json', gnew, tnew)
    check('certificate: a delta record under the table it was built with is untouched', c_dl['ok'] is True and c_dl['detections'] == 7, c_dl)
    # a view without a delta
    V0 = f'{R}/V0'
    rec = DB.view_catalog(V0, A, None, gold, told, cert=c_own)
    frz = DB._sha1(f'{A}/builder_frozen.json')
    check('view without a delta: the record names the all-nights build it stands on (the frozen record\'s sha1)',
          rec['frozen_record_sha1'] == frz and json.load(open(f'{V0}/catalog_view.json'))['frozen_record_sha1'] == frz, rec)
    names = sorted(n for n in os.listdir(A) if n.endswith('.csv'))
    check('view without a delta: every table byte-identical to the all-nights table (the builder\'s order and numbering)',
          all(raw(f'{V0}/{n}') == raw(f'{A}/{n}') for n in names) and len(names) == 4)
    prov = json.load(open(f'{V0}/grouping_table.json'))
    check('view without a delta: the provenance names the table and carries the certificate; the record says certificate',
          prov['table_sha1'] == gold[2] and prov['view']['kind'] == 'certificate' and prov['view']['certificate']['ok'] is True
          and rec['kind'] == 'certificate' and rec['rows_replaced'] == 0 and raw(f'{V0}/E_params.json') == raw(f'{A}/E_params.json')
          and prov['tier'] == '10min' and not os.path.exists(f'{V0}/builder_frozen.json'), prov)
    ok, detail, counts = DB.view_test(V0, A, None, gold)
    check('view without a delta: content test passes', ok and counts['survivors'] == 4, detail)
    for what, cert in (('no certificate', None), ('a certificate that is not ok', c_new), ('a certificate for another table', c_own),
                       ('a certificate of another record', dict(c_own, table_to=dict(sha1=gnew[2]), record_sha1='0' * 40))):
        why = refusal(DB.view_catalog, f'{R}/Vx', A, None, gnew, tnew, cert=cert)
        check(f'view without a delta: {what} refuses', 'REFUSING' in why and not os.path.exists(f'{R}/Vx'), why)
    # the view with the night's delta
    V1 = f'{R}/V1'
    rec = DB.view_catalog(V1, A, D, gnew, tnew)
    check('view: the record names the all-nights build the delta stands on (the frozen record\'s sha1)',
          rec['frozen_record_sha1'] == frz and json.load(open(f'{V1}/catalog_view.json'))['frozen_record_sha1'] == frz, rec)
    sv = csvrows(f'{V1}/46MHz_sources_survivors.csv')
    check('view: survivors in falling |best S/N|; equal values keep the all-nights order, delta rows after them',
          [r['source_id'] for r in sv] == ['J0001', 'J0033', 'J0007', 'J0002', 'J0006'], [r['source_id'] for r in sv])
    check('view: ranks count from 1 and review_dir is the builder\'s form',
          [r['rank'] for r in sv] == [f'rank000{n}' for n in range(1, 6)]
          and all(r['review_dir'] == f'candidates/46MHz/{r["rank"]}_46MHz_{r["source_id"]}' for r in sv))
    check('view: an untouched row keeps every other value (a quoted field too)', sv[0]['note'] == 'q,1' and sv[2]['best_cand_id'] == 'c7'
          and b'"q,1"' in raw(f'{V1}/46MHz_sources_survivors.csv') and raw(f'{V1}/46MHz_sources_survivors.csv').count(b'\r\n') == 6)
    ms = csvrows(f'{V1}/46MHz_sources_master.csv')
    rev = {r['source_id']: r['review_dir'] for r in sv}
    check('view: the master table holds every source once, with its survivors row\'s review_dir or none',
          [r['source_id'] for r in ms] == ['J0001', 'J0033', 'J0007', 'J0002', 'J0006', 'J0004']
          and all(r['review_dir'] == rev.get(r['source_id'], '') for r in ms), ms)
    mem = sorted((r['source_id'], r['cand_id']) for r in csvrows(f'{V1}/46MHz_source_members.csv'))
    check('view: member rows of the replaced sources are gone, the delta\'s are in',
          mem == [('J0001', 'c1'), ('J0002', 'c2'), ('J0004', 'c4'), ('J0006', 'n1'), ('J0007', 'c7'), ('J0033', 'c3'), ('J0033', 'n2')], mem)
    check('view: a detection-keyed removed table keeps the rows of untouched identities',
          [r['cand_id'] for r in csvrows(f'{V1}/46MHz_sigma_stack_singleton_removed.csv')] == ['c5'])
    prov = json.load(open(f'{V1}/grouping_table.json'))
    check('view: the record and the provenance name the present table and the delta',
          rec['kind'] == 'delta' and rec['touched_identities'] == 3 and rec['sources_replaced'] == 2 and rec['rows_delta'] == 10
          and prov['table_sha1'] == gnew[2] and prov['view']['kind'] == 'delta'
          and prov['view']['delta_record_sha1'] == DB._sha1(f'{D}/builder_delta.json')
          and json.load(open(f'{V1}/catalog_view.json'))['grouping_table']['sha256'] == gnew[3], rec)
    ok, detail, counts = DB.view_test(V1, A, D, gnew)
    check('view: content test passes', ok and counts['survivors'] == 5 and counts['rows_from_delta'] == 10, detail)
    # the view's own per-detection record, and the cumulative's test of a directory built under another table (standing)
    def sha256(p):
        return hashlib.sha256(raw(p)).hexdigest()
    v0, v1 = json.load(open(f'{V0}/builder_view.json')), json.load(open(f'{V1}/builder_view.json'))
    check('view record: a certificate view holds the all-nights record\'s rows and vetoed, a delta view the delta record\'s',
          v0['rows'] == {c: v for c, v in digests(gold).items() if c != 'c5'} and v0['vetoed'] == ['c5'] and v0['kind'] == 'certificate' and v1['rows'] == dl['rows']
          and v1['vetoed'] == ['c5'] and v1['kind'] == 'delta' and v1['grouping_table']['sha1'] == gnew[2]
          and v1['source_record']['sha1'] == DB._sha1(f'{D}/builder_delta.json'), (v0, v1))
    # review 51 F4: the view record carries its source record's detections removed before the builder (none: an empty map)
    D2 = f'{R}/N2/source_catalogs_noveto_V_sb'
    shutil.rmtree(D2, ignore_errors=True)
    shutil.copytree(D, D2)
    put(f'{D2}/builder_delta.json', [json.dumps(dict(dl, removed={'x9': 'selected_all_ephem_removed.csv: moon 0.1 deg'}))])
    DB.view_catalog(f'{R}/V2', A, D2, gnew, tnew)
    v2 = json.load(open(f'{R}/V2/builder_view.json'))
    check('review 51 F4: the view record carries the source record\'s removed-before-builder map ({} when it has none)',
          v0['removed'] == {} == v1['removed'] and v2['removed'] == {'x9': 'selected_all_ephem_removed.csv: moon 0.1 deg'},
          (v0.get('removed'), v1.get('removed'), v2.get('removed')))
    put(f'{D2}/builder_delta.json', [json.dumps(dict(dl, removed=['x9']))])
    why = refusal(DB.view_catalog, f'{R}/V3', A, D2, gnew, tnew)
    check('review 51 F4: ... and refuses one that is not a mapping', 'not a mapping' in why and 'REFUSING' in why, why)
    cv1 = json.load(open(f'{V1}/catalog_view.json'))
    check('view record: catalog_view.json and the provenance name its sha256; the all-nights binding is not carried',
          cv1['view_record']['sha256'] == sha256(f'{V1}/builder_view.json') == prov['view']['record_sha256']
          and cv1['view_record']['detections'] == 7 and cv1['view_record']['vetoed'] == 1
          and 'frozen_record_sha256' not in json.load(open(f'{V0}/grouping_table.json')), cv1)
    s1 = DB.standing(V1, gnew, tnew, '05h', 'V_sb')
    check('standing: a view stands under its own table (record bound by sha256, populations equal)',
          s1['ok'] is True and s1['record'] == 'builder_view.json' and s1['record_sha256'] == sha256(f'{V1}/builder_view.json')
          and s1['record_detections'] == 8 == s1['table_detections'] and s1['only_in_table'] == 0 == s1['only_in_record'], s1)
    s0 = DB.standing(A, gold, told, '05h', 'V_sb')
    check('standing: an all-nights directory stands by its builder_frozen.json',
          s0['ok'] is True and s0['record'] == 'builder_frozen.json' and s0['manifest'] == 'grouping_table.json'
          and s0['record_detections'] == 6 == s0['table_detections'], s0)
    rows8 = [(c, r['identity_id'], r['identity_name'], r['multiples_id']) for c, r in gnew[0].items()]

    def under(name, rows, cat=None, key='V_sb'):
        t = f'{R}/{name}/detections.csv'
        return DB.standing(cat or V1, grouping(t, rows), t, '05h', key)
    s = under('otherhour', rows8 + [('x1', 'G8', 'J0008', 'M8', '06h'), ('x3', 'G10', 'J0010', 'M10', '05h', 'Red')])
    check('standing: a later table that gained detections of another hour and of the other band class leaves the view standing',
          s['ok'] is True and s['table_from']['sha1'] == gnew[2] and s['table_to']['sha1'] != gnew[2]
          and s['table_detections'] == 8, s)
    s = under('samehour', rows8 + [('x2', 'G9', 'J0009', 'M9')])
    check('standing: a table that gained a detection of the hour and key does not (a new night needs its delta)',
          s['ok'] is False and s['only_in_table'] == 1 and s['only_in_record'] == 0 and s['regrouped'] == 0
          and 'x2' in s['why'] and 'of the present table\'s 9 detection(s)' in s['why'], s)
    s = under('lost', [r for r in rows8 if r[0] != 'n1'])
    check('standing: a table that lost a detection of the record does not',
          s['ok'] is False and s['only_in_record'] == 1 and s['only_in_table'] == 0 and s['regrouped'] == 1 and 'n1' in s['why'], s)
    s = under('lostveto', [r for r in rows8 if r[0] != 'c5'])
    check('standing: a table that lost a VETOED detection of the record does not (the populations must be equal)',
          s['ok'] is False and s['only_in_record'] == 1 and s['regrouped'] == 0 and 'c5' in s['why'], s)
    s = under('regrouped', [r if r[0] != 'c1' else ('c1', 'G9', 'J0001', 'M1') for r in rows8])
    check('standing: a regrouped detection does not', s['ok'] is False and s['regrouped'] == 1 and s['only_in_table'] == 0
          and 'c1' in s['why'], s)
    s = DB.standing(V1, gnew, tnew, '05h', 'V_wb')
    check('standing: the record of a subband directory does not stand as a wideband one',
          s['ok'] is False and s['table_detections'] == 0 and s['only_in_record'] == 8, s)
    W = f'{R}/Wforged'
    shutil.rmtree(W, ignore_errors=True)
    shutil.copytree(V1, W)
    t9 = f'{R}/samehour/detections.csv'
    g9 = DB.read_grouping(t9)
    put(f'{W}/builder_view.json', [json.dumps(dict(v1, rows=dict(digests(g9)), vetoed=[]))])
    s = DB.standing(W, g9, t9, '05h', 'V_sb')
    check('standing: a record put into the directory afterwards (not the one catalog_view.json names) does not pass',
          s['ok'] is False and 'is not the record' in s['why'], s)
    os.remove(f'{W}/builder_view.json')
    s = DB.standing(W, gnew, tnew, '05h', 'V_sb')
    check('standing: a view without its record does not pass', s['ok'] is False and 'missing or unreadable' in s['why'], s)
    W = f'{R}/Wunbound'
    shutil.rmtree(W, ignore_errors=True)
    shutil.copytree(A, W)
    put(f'{W}/grouping_table.json', [json.dumps(dict(table=told, table_sha1=gold[2], tier='10min'))])
    s = DB.standing(W, gold, told, '05h', 'V_sb')
    check('standing: an all-nights directory whose provenance names no sha256 of its record does not pass',
          s['ok'] is False and 'names no sha256' in s['why'], s)
    # the content test catches a view that is not the merge
    def tamper(name, fn, what):
        W = f'{R}/W'
        shutil.rmtree(W, ignore_errors=True)
        shutil.copytree(V1, W)
        lines = raw(f'{W}/{name}').decode().split('\r\n')
        with open(f'{W}/{name}', 'w', newline='') as f:
            f.write('\r\n'.join(fn(lines)))
        ok, detail, _c = DB.view_test(W, A, D, gnew)
        check(f'view content test: {what} fails', not ok and 'FAILED' in detail, detail)
    tamper('46MHz_sources_survivors.csv', lambda L: [L[0], L[1].replace('12.00', '13.00')] + L[2:], 'a changed value of an untouched row')
    tamper('46MHz_sources_survivors.csv', lambda L: L[:2] + L[3:], 'a missing row')
    tamper('46MHz_sources_survivors.csv', lambda L: [L[0], L[2], L[1]] + L[3:], 'rows out of S/N order')
    tamper('46MHz_sources_master.csv', lambda L: [L[0], L[1].replace('rank0001', 'rank0009')] + L[2:], 'a master review_dir that is not the survivors row\'s')
    tamper('46MHz_source_members.csv', lambda L: L[:-1] + ['J0001,46MHz,n2', ''], 'a member detection in two rows')
    # refusals of the merge
    def world2(edit):
        R2 = f'{T}/view2'
        shutil.rmtree(R2, ignore_errors=True)
        A2, D2, go, gn, dl2 = view_world(R2)
        edit(A2, D2, dl2, R2)
        return refusal(DB.view_catalog, f'{R2}/V', A2, D2, DB.read_grouping(f'{R2}/new/detections.csv'), f'{R2}/new/detections.csv')

    def redelta(D2, dl2):
        put(f'{D2}/builder_delta.json', [json.dumps(dl2)])
    why = world2(lambda A2, D2, dl2, R2: redelta(D2, dict(dl2, grouping_table=dict(path='x', sha1='0' * 40))))
    check('view: a delta built with another grouping table refuses', 'build the delta again' in why, why)
    why = world2(lambda A2, D2, dl2, R2: redelta(D2, {k: v for k, v in dl2.items() if k != 'vetoed'}))
    check('view: a delta record without its vetoed detections refuses (the view could not carry its own record)',
          'no vetoed detections' in why and 'REFUSING' in why, why)
    why = world2(lambda A2, D2, dl2, R2: put(f'{A2}/builder_frozen.json', ['{"version": 2, "rows": {}}']))
    check('view: a delta that does not stand on this all-nights build refuses', 'does not stand on' in why, why)
    why = world2(lambda A2, D2, dl2, R2: put(f'{D2}/46MHz_source_members.csv', ['source_id,band,cand_id', 'J0001,46MHz,c1'], term='\r\n'))
    check('view: a delta row of an untouched identity refuses', 'of no touched identity' in why, why)
    why = world2(lambda A2, D2, dl2, R2: put(f'{D2}/46MHz_source_members.csv', ['source_id,band,cand_id,extra'], term='\r\n'))
    check('view: a delta table with another header refuses', 'header differs' in why, why)
    why = world2(lambda A2, D2, dl2, R2: redelta(D2, dict(dl2, touched=[dict(t, replaces=[]) for t in dl2['touched']])))
    check('view: replaced sources that are not the ones the delta record names refuse', 'not the ones the delta' in why, why)
    why = world2(lambda A2, D2, dl2, R2: put(f'{A2}/46MHz_sigma_stack_singleton_removed.csv', ['cand_id,lst', 'c5,05h', 'zz,05h'], term='\r\n'))
    check('view: an all-nights detection that the grouping table does not hold refuses', 'stale' in why, why)
    why = world2(lambda A2, D2, dl2, R2: put(f'{A2}/46MHz_sigma_stack_singleton_removed.csv', ['cand_id,lst', '"c5",05h'], term='\r\n'))
    check('view: a table that would not be written back to the same bytes refuses', 'same bytes' in why, why)
    why = world2(lambda A2, D2, dl2, R2: put(f'{A2}/46MHz_notes.csv', ['source,text', 'a,b']))
    check('view: a table without a detection column refuses', 'cannot place by detection' in why, why)
    why = world2(lambda A2, D2, dl2, R2: os.remove(f'{D2}/builder_delta.json'))
    check('view: a delta directory without its record refuses', 'not a delta build' in why, why)


# ---- the state of an hour, its view root and the pass's index (design 2.3a, stages 1 and 2) ------------------------------
SEL = 'cand_id,lst,band,snr'
IMG = 'lst,scope,stokes,date,n_final'
OLD_ROWS = [('c1', 'G1', 'J0001', 'M1'), ('c2', 'G2', 'J0002', 'M2'), ('c3', 'G3', 'J0003', 'M2'), ('c4', 'G4', 'J0004', 'M4'),
            ('c5', 'G5', 'J0005', 'M5'), ('c7', 'G7', 'J0007', 'M7')]


def conform_read(d, det, frames, stage='conform'):
    """<d>/pertie/conform_inputs as conform_inputs.record leaves it (the two tables and SHA256SUMS) and <d>/catalogs.log with
    the stage header and the read line p3s2_conform.py logs (naming the chain's working copy, as production's do)."""
    ci = f'{d}/pertie/conform_inputs'
    put(f'{ci}/pertie_detections.csv', det)
    put(f'{ci}/pertie_frames.csv', frames)
    with open(f'{ci}/SHA256SUMS', 'w') as f:
        f.write(''.join(f'{CI.sha256_file(f"{ci}/{n}")}  {n}\n' for n in CI.FILES))
    put(f'{d}/catalogs.log', [f'2030-01-05T00:00:00Z CATALOGS B {stage} 05h', 'conform: pulsar step',
                              f'{CI.READ}/fast/work/pertie/conform_inputs/pertie_detections.csv sha256 '
                              f'{CI.sums(ci)["pertie_detections.csv"]}'])


CF_HEAD, FR_HEAD = 'cand_id,sys', 'cand_id,ts,member'


def hour_world(root):
    """view_world plus the directory-level tables of the hour: the all-nights directory <root>/A (selected rows, window-tie
    table, image table, detection table, localizations) and the night directory <root>/N (its two selected rows)."""
    A, D, gold, gnew, dl = view_world(root)
    F, Nd = f'{root}/A', f'{root}/N'
    put(f'{F}/selected_V_sb.csv', [SEL] + [f'{c},05h,46MHz,7.5' for c in ('c1', 'c2', 'c3', 'c4', 'c5', 'c7')])
    put(f'{F}/selected_V_wb.csv', [SEL])
    put(f'{F}/pertie/pertie_detections.csv', ['cand_id,sys'] + [f'{c},1.0' for c in ('c1', 'c2', 'c3', 'c4', 'c5', 'c7')])
    put(f'{F}/v_deep_images.csv', [IMG, '05h,46MHz,V,2030-01-01T00,3', '05h,46MHz,V,2030-01-02T00,3'])
    put(f'{F}/master_catalog.csv', [SEL] + [f'{c},05h,46MHz,7.5' for c in ('c1', 'c2', 'c3', 'c4', 'c5', 'c7')])
    put(f'{F}/localizations_noveto/localizations.csv', ['identity_id,ra,dec', 'J0001,1.0,1.0', 'J0002,2.0,2.0', 'J0003,3.0,3.0',
                                                        'J0007,7.0,7.0'], term='\r\n')
    put(f'{F}/localizations_noveto/localization_offsets.csv', ['cand_id,identity_id,sep', 'c1,J0001,0.1', 'c2,J0002,0.2',
                                                               'c3,J0003,0.3', 'c7,J0007,0.7'], term='\r\n')
    put(f'{Nd}/selected_V_sb.csv', [SEL, 'n2,05h,46MHz,10.0', 'n1,05h,46MHz,9.5'])
    put(f'{Nd}/pertie/pertie_detections.csv', ['cand_id,sys', 'n2,2.0', 'n1,2.1'])
    put(f'{Nd}/v_deep_images.csv', [IMG, '05h,46MHz,V,2030-01-05T01,2', '05h,46MHz,V,2030-01-05T00,2'])
    put(f'{Nd}/master_catalog.csv', [SEL, 'n2,05h,46MHz,10.0', 'n1,05h,46MHz,9.5'])
    # the conformance reads (the rows near pulsars at the conformance: a subset of the final window-tie table)
    conform_read(F, [CF_HEAD, 'c3,1.3', 'c1,1.0'], [FR_HEAD, 'c3,t1,a', 'c1,t2,b', 'c1,t1,a'])
    conform_read(Nd, [CF_HEAD, 'n2,2.0', 'n1,2.1'], [FR_HEAD, 'n2,t6,b', 'n2,t5,a', 'n1,t5,a'])
    return F, Nd, D, gold, gnew


def test_hour():
    R = f'{T}/hour'
    F, Nd, D, gold, gnew = hour_world(R)
    told, tnew = f'{R}/old/detections.csv', f'{R}/new/detections.csv'
    keys = ('V_sb', 'V_wb', 'I_sb')
    # what a build reads, without writing
    inp0, inp = DB.inputs(F, [], keys, 'noveto'), DB.inputs(F, [Nd], keys, 'noveto')
    asm = DB.assemble(f'{R}/B', F, [Nd], keys, 'noveto')
    check('inputs: the digest of what a build would read is the digest of the build directory assemble writes, nothing written',
          inp['V_sb']['digest'] == asm['digest']['V_sb'] and sorted(inp) == ['V_sb', 'V_wb'] and not os.path.exists(f'{F}/_side')
          and inp['V_sb']['appended'] == ['n1', 'n2'] and inp['V_sb']['base'] == 6 and inp['V_wb']['appended'] == [], inp)
    check('inputs: the digest changes with the appended nights, and with the build tag',
          inp0['V_sb']['digest'] != inp['V_sb']['digest'] and len(inp['V_sb']['digest']) == 40
          and inp['V_sb']['digest'] != inp['V_wb']['digest'])
    put(f'{R}/N3/selected_V_sb.csv', [SEL])
    put(f'{R}/N3/pertie/pertie_detections.csv', ['cand_id,sys', 'x9,1.0'])
    check('inputs: a night that adds only a window-tie row changes the digest (the build reads the whole table)',
          DB.inputs(F, [Nd, f'{R}/N3'], keys, 'noveto')['V_sb']['digest'] != inp['V_sb']['digest'])
    # the state of a key
    st = DB.key_state('05h', 'V_sb', 'noveto', F, inp0['V_sb'], [], gold, told)
    check('state: no appended row and the all-nights build certified untouched = all-nights',
          st['kind'] == 'all-nights' and st['certificate']['ok'] is True and st['record'].endswith('builder_frozen.json')
          and st['record_sha1'] == DB._sha1(st['record']) and st['appended'] == 0, st)
    st = DB.key_state('05h', 'V_sb', 'noveto', F, inp0['V_sb'], [], gnew, tnew)
    check('state: no appended row but a regrouped identity = a build is owed', st['kind'] == 'build' and 'not untouched' in st['why'], st)
    st = DB.key_state('05h', 'V_sb', 'noveto', F, inp['V_sb'], [D], gnew, tnew)
    check('state: appended rows and a delta without the record of what it read = a build is owed',
          st['kind'] == 'build' and '2 appended selected row(s)' in st['why'], st)
    DB.write_inputs(D, '05h', 'V_sb', 'noveto', F, [Nd], inp['V_sb']['digest'])
    st = DB.key_state('05h', 'V_sb', 'noveto', F, inp['V_sb'], [f'{R}/nowhere', D], gnew, tnew)
    check('state: a delta that read exactly this input, stands on this all-nights build and is certified = delta',
          st['kind'] == 'delta' and st['dir'] == D and st['certificate']['ok'] is True
          and st['record_sha1'] == DB._sha1(f'{D}/builder_delta.json'), st)
    keep = raw(f'{D}/builder_delta.json')                 # review 51 F1: a delta written before it recorded `vetoed`
    old_dl = json.loads(keep.decode())
    old_dl.pop('vetoed', None)
    put(f'{D}/builder_delta.json', [json.dumps(old_dl)])
    st = DB.key_state('05h', 'V_sb', 'noveto', F, inp['V_sb'], [D], gnew, tnew)
    check('state: a delta without its vetoed detections (view_catalog refuses it) does not stand = a build is owed',
          st['kind'] == 'build', st)
    with open(f'{D}/builder_delta.json', 'wb') as f:
        f.write(keep)
    check('state: a delta of another input, key or tag does not stand',
          DB.key_state('05h', 'V_sb', 'noveto', F, inp0['V_sb'], [D], gnew, tnew)['kind'] == 'build'
          and DB.key_state('05h', 'V_sb', 'veto', F, inp['V_sb'], [D], gnew, tnew)['kind'] == 'no-record'
          and DB.key_state('06h', 'V_sb', 'noveto', F, inp['V_sb'], [D], gnew, tnew)['kind'] == 'build')
    later = grouping(f'{R}/later/detections.csv', [r if r[0] != 'c3' else ('c3', 'G3', 'J0033', 'M2') for r in OLD_ROWS]
                     + [('n1', 'G6', 'J0006', 'M6'), ('n2', 'G3', 'J0033', 'M2'), ('z9', 'G99', 'J0099', 'M99')])
    moved = grouping(f'{R}/moved2/detections.csv', [r if r[0] != 'c3' else ('c3', 'G3', 'J0033', 'M2') for r in OLD_ROWS]
                     + [('n1', 'G6', 'J0006', 'M6'), ('n2', 'G7', 'J0007', 'M7')])
    stl = DB.key_state('05h', 'V_sb', 'noveto', F, inp['V_sb'], [D], later, f'{R}/later/detections.csv')
    check('state: under a later table that leaves the hour\'s detections as they were, the delta still stands',
          stl['kind'] == 'delta' and stl['certificate']['table_to']['sha1'] == later[2] != gnew[2], stl)
    check('state: under a later table that regroups one of its detections, a build is owed',
          DB.key_state('05h', 'V_sb', 'noveto', F, inp['V_sb'], [D], moved, f'{R}/moved2/detections.csv')['kind'] == 'build')
    check('state: a key without rows and without a catalog is empty; a key with a catalog but no frozen record cannot be certified',
          DB.key_state('05h', 'V_wb', 'noveto', F, inp['V_wb'], [], gnew, tnew)['kind'] == 'empty'
          and 'build all nights' in DB.key_state('05h', 'V_sb', 'veto', F, inp['V_sb'], [], gnew, tnew)['why'])
    why = refusal(DB.view_catalog, f'{R}/Vl', f'{F}/source_catalogs_noveto_V_sb', D, later, f'{R}/later/detections.csv')
    check('view: a delta built under an earlier table refuses without a certificate', 'no certificate' in why, why)
    rec = DB.view_catalog(f'{R}/Vl', f'{F}/source_catalogs_noveto_V_sb', D, later, f'{R}/later/detections.csv',
                          cert=stl['certificate'])
    DB.view_catalog(f'{R}/Vn', f'{F}/source_catalogs_noveto_V_sb', D, gnew, tnew)
    same = sorted(n for n in os.listdir(f'{R}/Vn') if n.endswith('.csv'))
    check('view: with the certificate it is, table for table, the view under the delta\'s own table',
          rec['kind'] == 'delta' and len(same) >= 4 and sorted(n for n in os.listdir(f'{R}/Vl') if n.endswith('.csv')) == same
          and all(raw(f'{R}/Vl/{n}') == raw(f'{R}/Vn/{n}') for n in same)
          and rec['certificate']['table_to']['sha1'] == later[2]
          and DB.view_test(f'{R}/Vl', f'{F}/source_catalogs_noveto_V_sb', D, later)[0], same)
    # the view root
    st = DB.key_state('05h', 'V_sb', 'noveto', F, inp['V_sb'], [D], gnew, tnew)
    states = {('noveto', 'V_sb'): st}
    root = f'{R}/views/05h'
    os.makedirs(f'{root}/stale')
    why = refusal(DB.view_root, root, '05h', F, [Nd], {('noveto', 'V_sb'): dict(st, kind='build')}, {'V': (gnew, tnew)},
                  ('noveto',), keys, 'B', None)
    check('view root: a state that does not stand refuses and leaves the directory as it was',
          'build is owed' in why and os.path.isdir(f'{root}/stale'), why)
    rec = DB.view_root(root, '05h', F, [Nd], states, {'V': (gnew, tnew)}, ('noveto',), keys, 'B', f'{R}/no_tie/tie_members.csv')
    check('view root: the catalogs of every standing key, content-tested; an earlier root is replaced',
          rec['catalogs']['noveto_V_sb']['kind'] == 'delta' and rec['catalogs']['noveto_V_sb']['survivors'] == 5
          and os.path.exists(f'{root}/source_catalogs_noveto_V_sb/catalog_view.json') and not os.path.exists(f'{root}/stale'), rec)
    sel = raw(f'{root}/selected_V_sb.csv').decode().split('\n')
    check('view root: the selected rows, the window-tie table and the detection table are the all-nights rows then the nights\'',
          [ln.split(',')[0] for ln in sel[1:9]] == ['c1', 'c2', 'c3', 'c4', 'c5', 'c7', 'n1', 'n2']
          and raw(f'{root}/pertie/pertie_detections.csv').count(b'\n') == 9 and raw(f'{root}/master_catalog.csv').count(b'\n') == 9
          and rec['detections'] == dict(base=6, appended=2) and rec['selected']['V_sb'] == dict(base=6, appended=2), sel)
    img = raw(f'{root}/v_deep_images.csv').decode().split('\n')
    check('view root: the image table gains the nights\' windows, sorted, after the all-nights rows',
          [ln.split(',')[3] for ln in img[1:5]] == ['2030-01-01T00', '2030-01-02T00', '2030-01-05T00', '2030-01-05T01']
          and rec['images'] == dict(base=2, appended=2), img)
    # the view root's own conformance read (DECISION-20261114-PR50-VIEW-ROOT-RECORDS-ITS-OWN-CONFORMANCE-READ)
    ci = f'{root}/pertie/conform_inputs'
    cd, cf = raw(f'{ci}/pertie_detections.csv').decode(), raw(f'{ci}/pertie_frames.csv').decode()
    check('view conform: the merged window-tie table = the all-nights read\'s lines, then the night\'s sorted by cand_id',
          cd == 'cand_id,sys\nc3,1.3\nc1,1.0\nn1,2.1\nn2,2.0\n' and rec['conform']['tables']['pertie_detections.csv']
          == dict(base=2, appended=2), cd)
    check('view conform: the merged frame table keeps a detection\'s lines together and in their order',
          cf == 'cand_id,ts,member\nc3,t1,a\nc1,t2,b\nc1,t1,a\nn1,t5,a\nn2,t6,b\nn2,t5,a\n'
          and rec['conform']['tables']['pertie_frames.csv'] == dict(base=3, appended=3), cf)
    lg = raw(f'{root}/catalogs.log').decode().split('\n')
    check('view conform: SHA256SUMS verifies; the log holds the view header, provenance lines and ONE read line naming the '
          'merged copy, which every reader\'s check passes',
          CI.verify(ci) == '' and lg[0].endswith('Z CATALOGS B view 05h (the view root\'s conformance read: the keyed merge of 2 '
                                                 'verified reads)')
          and sum(ln.startswith(CI.READ) for ln in lg) == 1
          and lg[3] == f'{CI.READ}{ci}/pertie_detections.csv sha256 {CI.sha256_file(ci + "/pertie_detections.csv")}'
          and lg[1].startswith(f'view: verified read of {F}: pertie_detections.csv sha256 ') and lg[2].startswith(f'view: verified read of {Nd}')
          and CI.check(f'{root}/pertie', f'{root}/catalogs.log')[0] and DB.conform_test(root, F, [Nd])[0], lg)
    hv = json.load(open(f'{root}/hour_view.json'))
    check('view conform: hour_view.json records the sources by checksum, the counts and the test',
          [x['dir'] for x in hv['conform']['sources']] == [F, Nd] and hv['conform']['sources'][1]['reads'] == 1
          and hv['conform']['sources'][0]['sha256'] == CI.sums(f'{F}/pertie/conform_inputs')
          and hv['conform']['sha256'] == CI.sums(ci) and 'conformance inputs verified (1 reads' in hv['conform']['detail'], hv['conform'])
    check('view tie: no tie table = none in the root, recorded as absent',
          hv['tie'] == dict(source=f'{R}/no_tie/tie_members.csv', absent=True) and not os.path.exists(f'{root}/tie_members.csv'))
    # its content test, negative controls (each on a copy of the root)
    def cf_tamper(fn):
        c = f'{R}/cf_copy'
        shutil.rmtree(c, ignore_errors=True)
        shutil.copytree(root, c)
        fn(c)
        return DB.conform_test(c, F, [Nd])
    def resum(c):
        with open(f'{c}/pertie/conform_inputs/SHA256SUMS', 'w') as f:
            f.write(''.join(f'{CI.sha256_file(f"{c}/pertie/conform_inputs/{n}")}  {n}\n' for n in CI.FILES))
        h = CI.sums(f'{c}/pertie/conform_inputs')['pertie_detections.csv']
        put(f'{c}/catalogs.log', ['2030-01-05T00:00:00Z CATALOGS B view 05h', f'{CI.READ}{c}/pertie/conform_inputs/pertie_detections.csv sha256 {h}'])
    def swap(c, n, i, j):
        ls = raw(f'{c}/pertie/conform_inputs/{n}').decode().split('\n')
        ls[i], ls[j] = ls[j], ls[i]
        open(f'{c}/pertie/conform_inputs/{n}', 'w').write('\n'.join(ls))
        resum(c)
    cases = [('two night groups out of cand_id order', lambda c: swap(c, 'pertie_frames.csv', 4, 5), 'cand_id order'),
             ('a detection\'s lines out of their order', lambda c: swap(c, 'pertie_frames.csv', 5, 6), 'in their order'),
             ('the all-nights lines reordered', lambda c: swap(c, 'pertie_detections.csv', 1, 2), 'all-nights lines'),
             ('a night line lost', lambda c: (open(f'{c}/pertie/conform_inputs/pertie_detections.csv', 'w').write(cd[:-len('n2,2.0\n')]),
                                              resum(c)), 'each once'),
             ('a SHA256SUMS that does not verify', lambda c: (resum(c), open(f'{c}/pertie/conform_inputs/SHA256SUMS', 'w').write(
                 f'{"0" * 64}  pertie_frames.csv\n')), 'does not verify'),
             ('a second read line', lambda c: open(f'{c}/catalogs.log', 'a').write(f'{CI.READ}/x/conform_inputs/pertie_detections.csv sha256 0\n'),
              '2 current read line(s)')]
    for name, fn, want in cases:
        ok, why = cf_tamper(fn)
        check(f'view conform test: {name} fails it', not ok and want in why, why)
    check('view conform test: the untouched copy passes (control)', cf_tamper(lambda c: resum(c))[0])
    shutil.rmtree(f'{R}/cf_copy')
    # a source read that does not verify, or that names a detection twice across sources, refuses the root
    keep_log = raw(f'{Nd}/catalogs.log')
    open(f'{Nd}/catalogs.log', 'ab').write(f'{CI.READ}/fast/work/pertie/conform_inputs/pertie_detections.csv sha256 {"0" * 64}\n'.encode())
    why = refusal(DB.view_root, f'{R}/vr_bad', '05h', F, [Nd], states, {'V': (gnew, tnew)}, ('noveto',), keys, 'B', None)
    check('view conform: a night whose logged read differs from its recorded copy refuses the root',
          f'{Nd}: its conformance read does not verify (logged sha256' in why, why)
    open(f'{Nd}/catalogs.log', 'wb').write(keep_log[:keep_log.index(CI.READ.encode())])
    why = refusal(DB.view_root, f'{R}/vr_bad', '05h', F, [Nd], states, {'V': (gnew, tnew)}, ('noveto',), keys, 'B', None)
    check('view conform: a night without a read line refuses the root', "no 'conform: window-tie table read' line" in why, why)
    open(f'{Nd}/catalogs.log', 'wb').write(keep_log)
    keep_ci = {n: raw(f'{Nd}/pertie/conform_inputs/{n}') for n in os.listdir(f'{Nd}/pertie/conform_inputs')}
    conform_read(Nd, [CF_HEAD, 'n2,2.0', 'c1,2.1'], [FR_HEAD, 'n2,t6,b'])
    why = refusal(DB.view_root, f'{R}/vr_bad', '05h', F, [Nd], states, {'V': (gnew, tnew)}, ('noveto',), keys, 'B', None)
    check('view conform: a night read naming a detection of the all-nights read refuses the root',
          'detection c1 of' in why and 'is already in' in why, why)
    for n, b in keep_ci.items():
        open(f'{Nd}/pertie/conform_inputs/{n}', 'wb').write(b)
    open(f'{Nd}/catalogs.log', 'wb').write(keep_log)
    # the selection before its split by key (the cumulative product reads each hour's)
    check('view root: no directory holds selected_all.csv = none in the root',
          rec['selected_all'] is None and not os.path.exists(f'{root}/selected_all.csv'), rec['selected_all'])
    put(f'{F}/selected_all.csv', [SEL] + [f'{c},05h,46MHz,7.5' for c in ('c1', 'c2', 'c3', 'c4', 'c5', 'c7')])
    r2, two, gr = f'{R}/views_sa/05h', ('V_sb', 'V_wb'), {'V': (gnew, tnew)}
    why = refusal(DB.view_root, r2, '05h', F, [Nd], states, gr, ('noveto',), two, 'B', None)
    check('view root: a night directory without selected_all.csv refuses when the all-nights directory holds one',
          'holds no selected_all.csv (the all-nights directory' in why, why)
    put(f'{Nd}/selected_all.csv', [SEL, 'n2,05h,46MHz,10.0', 'n1,05h,46MHz,9.5'])
    rec2 = DB.view_root(r2, '05h', F, [Nd], states, gr, ('noveto',), two, 'B', None)
    sa = raw(f'{r2}/selected_all.csv').decode().split('\n')
    check('view root: selected_all.csv = the all-nights rows then the nights\', the detections of the keyed tables',
          [ln.split(',')[0] for ln in sa[1:9]] == ['c1', 'c2', 'c3', 'c4', 'c5', 'c7', 'n1', 'n2'] and sa[9:] == ['']
          and rec2['selected_all'] == dict(base=6, appended=2, outside_keys=0)
          and json.load(open(f'{r2}/hour_view.json'))['selected_all'] == rec2['selected_all'], rec2['selected_all'])
    put(f'{Nd}/selected_all.csv', [SEL, 'n2,05h,46MHz,10.0'])
    why = refusal(DB.view_root, r2, '05h', F, [Nd], states, gr, ('noveto',), two, 'B', None)
    check('view root: a keyed selected row that selected_all.csv lacks refuses', "1 keyed row(s) not in it, e.g. ['n1']" in why, why)
    put(f'{Nd}/selected_all.csv', [SEL, 'n2,05h,46MHz,10.0', 'n1,05h,46MHz,9.5', 'n9,05h,46MHz,8.0'])
    why = refusal(DB.view_root, r2, '05h', F, [Nd], states, gr, ('noveto',), two, 'B', None)
    check('view root: a selected_all.csv row in no keyed table refuses when every key has a table',
          "1 of its rows in no keyed table, e.g. ['n9']" in why, why)
    rec3 = DB.view_root(r2, '05h', F, [Nd], states, gr, ('noveto',), keys, 'B', None)
    check('view root: with a key that has no table the rows outside the keyed tables are counted',
          rec3['selected_all'] == dict(base=6, appended=3, outside_keys=1), rec3['selected_all'])
    os.remove(f'{F}/selected_all.csv')
    why = refusal(DB.view_root, r2, '05h', F, [Nd], states, gr, ('noveto',), two, 'B', None)
    check('view root: a night directory with selected_all.csv on an all-nights directory without one refuses',
          'holds no selected_all.csv but the night directory' in why, why)
    os.remove(f'{Nd}/selected_all.csv')
    keep_det = raw(f'{Nd}/master_catalog.csv')
    os.remove(f'{Nd}/master_catalog.csv')
    why = refusal(DB.view_root, r2, '05h', F, [Nd], states, gr, ('noveto',), two, 'B', None)
    check('view root: a night directory without the detection (or image) table the all-nights directory holds refuses',
          'holds no master_catalog.csv (the all-nights directory' in why, why)
    open(f'{Nd}/master_catalog.csv', 'wb').write(keep_det)
    shutil.rmtree(f'{R}/views_sa')
    dg = DB.state_digest(states)
    check('view root: it is not complete before its localizations', rec['complete'] is False and not DB.root_stands(root, dg)
          and rec['state_digest'] == dg)
    # the localizations of the touched names
    side, names, n = DB.loc_side(root, 'noveto', 'source_catalogs_noveto_[IV]_[sw]b')
    sv = csvrows(f'{side}/source_catalogs_noveto_V_sb/46MHz_sources_survivors.csv')
    check('localizations: the side directory holds the survivors rows of the touched and replaced names and their member table',
          names == ['J0002', 'J0003', 'J0006', 'J0033'] and n == 3 and sorted(r['source_id'] for r in sv) == ['J0002', 'J0006', 'J0033']
          and raw(f'{side}/source_catalogs_noveto_V_sb/46MHz_source_members.csv') == raw(f'{root}/source_catalogs_noveto_V_sb/46MHz_source_members.csv'), names)
    put(f'{side}/out/localizations.csv', ['identity_id,ra,dec', 'J0002,2.5,2.5', 'J0006,6.0,6.0', 'J0033,3.3,3.3'], term='\r\n')
    put(f'{side}/out/localization_offsets.csv', ['cand_id,identity_id,sep', 'c2,J0002,0.25', 'n1,J0006,0.6', 'n2,J0033,0.9',
                                                 'c3,J0033,0.8'], term='\r\n')
    lm = DB.loc_merge(root, 'noveto', names, f'{F}/localizations_noveto', f'{side}/out', 'source_catalogs_noveto_[IV]_[sw]b')
    lo = raw(f'{root}/localizations_noveto/localizations.csv').decode().split('\r\n')
    of = raw(f'{root}/localizations_noveto/localization_offsets.csv').decode().split('\r\n')
    check('localizations: untouched names keep their all-nights rows byte for byte, touched names get the new rows, a replaced '
          'name is gone, in the script\'s order',
          lo[1:6] == ['J0001,1.0,1.0', 'J0002,2.5,2.5', 'J0006,6.0,6.0', 'J0007,7.0,7.0', 'J0033,3.3,3.3']
          and of[1:7] == ['c1,J0001,0.1', 'c2,J0002,0.25', 'n1,J0006,0.6', 'c7,J0007,0.7', 'n2,J0033,0.9', 'c3,J0033,0.8']
          and lm['localizations.csv'] == dict(kept=2, new=3, dropped=2, identities=5), (lo, of, lm))
    put(f'{R}/stray/localizations.csv', ['identity_id,ra,dec', 'J0001,9,9'], term='\r\n')
    why = refusal(DB.loc_merge, root, 'noveto', names, f'{F}/localizations_noveto', f'{R}/stray', 'source_catalogs_noveto_[IV]_[sw]b')
    check('localizations: a computed row of a name that was not asked for refuses', 'not asked for' in why, why)
    put(f'{R}/deadloc/localizations.csv', ['identity_id,ra,dec', 'J0001,1.0,1.0', 'J0555,5,5'], term='\r\n')
    why = refusal(DB.loc_merge, root, 'noveto', names, f'{R}/deadloc', f'{side}/out', 'source_catalogs_noveto_[IV]_[sw]b')
    check('localizations: an all-nights row of a name that is no survivor of the view refuses', 'no survivors of the view' in why, why)
    put(f'{R}/headloc/localizations.csv', ['identity_id,ra,dec,more', 'J0002,2,2,2'], term='\r\n')
    why = refusal(DB.loc_merge, root, 'noveto', names, f'{F}/localizations_noveto', f'{R}/headloc', 'source_catalogs_noveto_[IV]_[sw]b')
    check('localizations: a header that differs from the all-nights table\'s refuses', 'header' in why, why)
    DB.finish_root(root, {'noveto': lm})
    check('view root: complete after its localizations, and standing for exactly its states',
          DB.root_stands(root, dg) and not DB.root_stands(root, '0' * 40) and not DB.root_stands(f'{R}/nowhere', dg)
          and json.load(open(f'{root}/hour_view.json'))['localizations']['noveto']['localizations.csv']['new'] == 3)
    cvs = sorted(glob.glob(f'{root}/source_catalogs_*_*/catalog_view.json'))   # review 51 F2: a root without view records
    keep = raw(cvs[0])
    cv = json.loads(keep.decode())
    cv.pop('view_record', None)
    put(cvs[0], [json.dumps(cv)])
    check('view root: a root whose catalog directory names no view record (written before it) is not carried',
          cvs and not DB.root_stands(root, dg), cvs)
    with open(cvs[0], 'wb') as f:
        f.write(keep)
    check('view root: ... and stands again with it', DB.root_stands(root, dg))
    # the night pages take the root as it is (lib/pages/night.stage_catalog, the contract of PR 50): the conformance files are the
    # view's own, and the staged read passes the check every reader makes
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.pages import night as PN
    S = CFG.pages_sublst
    stg = PN.stage_catalog(f'{R}/staging', root, S.NIGHT_ALL_NIGHTS_FILES, S.NIGHT_CONFORM_FILES)
    check('night pages: the root is staged with its own conformance read, never the all-nights one, which passes the check',
          all(n in stg['view'] and os.path.realpath(f'{R}/staging/{n}') == os.path.realpath(f'{root}/{n}') for n in S.NIGHT_CONFORM_FILES)
          and not any(n.startswith('pertie/conform_inputs') for n in stg['carried'])
          and CI.check(f'{R}/staging/pertie', f'{R}/staging/catalogs.log')[0], stg)
    shutil.rmtree(f'{R}/staging')
    # carrying an earlier root: it must stand, be made from the same image / detection / selection tables, and pass view_test
    idg, gv = DB.view_inputs_digest(F, [Nd], None), {'V': gnew}
    ok0, why0 = DB.root_carries(root, dg, idg, states, gv)
    check('carry: a complete root of these states, made from the same tables, whose catalogs pass view_test again, is carried',
          ok0 and rec['inputs_digest'] == idg, why0)
    ok1, why1 = DB.root_carries(root, dg, '0' * 40, states, gv)
    check('carry: a root made from another image, detection or selection table is not carried', not ok1 and 'other image' in why1,
          why1)
    img_n = f'{Nd}/v_deep_images.csv'
    keep_img = raw(img_n)
    open(img_n, 'wb').write(keep_img + keep_img.split(b'\n')[1] + b'\n')
    check('carry: a night image table that changed changes the inputs digest', DB.view_inputs_digest(F, [Nd], None) != idg)
    open(img_n, 'wb').write(keep_img)
    sums_n = f'{Nd}/pertie/conform_inputs/SHA256SUMS'
    keep_sums = raw(sums_n)
    open(sums_n, 'ab').write(b'\n')
    check('carry: a night conformance read that changed changes the inputs digest', DB.view_inputs_digest(F, [Nd], None) != idg)
    open(sums_n, 'wb').write(keep_sums)
    put(f'{R}/tie_x/tie_members.csv', ['cand_id,stokes,band,snr'])
    check('carry: a reference-tie table appearing changes the inputs digest', DB.view_inputs_digest(F, [Nd], f'{R}/tie_x/tie_members.csv') != idg
          and DB.view_inputs_digest(F, [Nd], f'{R}/no_tie/tie_members.csv') == idg)
    mp = f'{root}/pertie/conform_inputs/pertie_frames.csv'
    keep_m = raw(mp)
    open(mp, 'ab').write(b'n2,t7,c\n')
    ok3, why3 = DB.root_carries(root, dg, idg, states, gv)
    check('carry: a root whose conformance read changed after it was made is not carried', not ok3 and 'conformance read' in why3, why3)
    open(mp, 'wb').write(keep_m)
    put(f'{root}/tie_members.csv', ['cand_id,stokes,band,snr'])
    ok4, why4 = DB.root_carries(root, dg, idg, states, gv)
    check('carry: a root holding a tie table it recorded as absent is not carried', not ok4 and 'tie_members.csv' in why4, why4)
    hvp, keep_hv = f'{root}/hour_view.json', raw(f'{root}/hour_view.json')
    hvj = json.loads(keep_hv)
    hvj['tie'] = dict(source='x', sha256='0' * 64, rows=0)
    DB._dump(hvp, hvj)
    ok5, why5 = DB.root_carries(root, dg, idg, states, gv)
    check('carry: a root whose tie table is not the one it recorded is not carried', not ok5 and 'tie_members.csv' in why5, why5)
    open(hvp, 'wb').write(keep_hv)
    os.remove(f'{root}/tie_members.csv')
    check('carry: restored, the root is carried again (control)', DB.root_carries(root, dg, idg, states, gv)[0])
    vp = f'{root}/source_catalogs_noveto_V_sb/46MHz_sources_survivors.csv'
    keep_v = raw(vp)
    lines = keep_v.split(b'\n')
    open(vp, 'wb').write(b'\n'.join(lines[:-2] + lines[-1:]))      # one row lost after the root was made complete
    ok2, why2 = DB.root_carries(root, dg, idg, states, gv)
    check('carry: a complete root whose catalog lost a row is not carried (its flag alone never carries it)',
          not ok2 and DB.root_stands(root, dg) and 'noveto_V_sb' in why2, why2)
    open(vp, 'wb').write(keep_v)
    # the index of a pass
    e = dict(kind='view', root=root, keys={'noveto_V_sb': dict(kind='delta', dir=D)})
    DB._dump(f'{R}/p1/hour_views.json', dict(written='2030-01-05T00:00:00Z', hours={'05h': e}))
    DB._dump(f'{R}/p2/hour_views.json', dict(written='2030-01-06T00:00:00Z', hours={
        '05h': dict(kind='view', root=f'{R}/views2/05h', keys={'noveto_V_sb': dict(kind='delta', dir=f'{R}/D2')}),
        '06h': dict(kind='all-nights', root=f'{R}/F06', keys={'noveto_V_sb': dict(kind='all-nights', dir=None)})}))
    ix = DB.read_indexes([f'{R}/p1', f'{R}/p2', f'{R}/p1', f'{R}/p0'])
    check('index: the night directories that hold an index, newest written first, each once',
          [d for d, _i in ix] == [f'{R}/p2', f'{R}/p1'])
    check('index: the delta directories and view roots earlier passes listed for an hour, newest first; an all-nights hour '
          'lists none',
          DB.index_candidates(ix, '05h', 'noveto', 'V_sb') == [f'{R}/D2', D] and DB.index_roots(ix, '05h') == [f'{R}/views2/05h', root]
          and DB.index_candidates(ix, '06h', 'noveto', 'V_sb') == [] and DB.index_roots(ix, '06h') == []
          and DB.index_candidates(ix, '05h', 'veto', 'V_sb') == [])
    # the image-table merge
    put(f'{R}/img_dup.csv', [IMG, '05h,46MHz,V,2030-01-02T00,9'])
    why = refusal(DB.merge_keyed, f'{F}/v_deep_images.csv', [f'{R}/img_dup.csv'], f'{R}/img_o.csv', DB.IMAGE_KEY, 'image table')
    check('image table: a window that an earlier table lists refuses', 'already in' in why and not os.path.exists(f'{R}/img_o.csv'), why)
    put(f'{R}/img_head.csv', [IMG + ',more', '05h,46MHz,V,2030-01-09T00,9,1'])
    why = refusal(DB.merge_keyed, f'{F}/v_deep_images.csv', [f'{R}/img_head.csv'], f'{R}/img_o.csv', DB.IMAGE_KEY, 'image table')
    check('image table: a night table with another header refuses', 'header' in why, why)


def test_view_tie():
    """view_tie: the all-nights build's reference-tie table, tested against the all-nights selection, copied byte for byte."""
    R = f'{T}/tie'
    F, root = f'{R}/F', f'{R}/root'
    sh = 'cand_id,lst,date,band,stokes,snr,ra'
    put(f'{F}/selected_all.csv', [sh, 'c1,05h,2030-01-01,46MHz,V,7.50,1.0', 'c2,05h,2030-01-01,46MHz,V,8.00,2.0',
                                  'c3,05h,2030-01-02,50MHz,I,9.10,3.0'])
    th = 'source_id,cand_id,stokes,band,night,k,ra,dec,snr,n_frames'
    good = [th, 'J1,c1,V,46MHz,2030-01-01,0,1.01,0,7.50,3', 'J3,c3,I,50MHz,2030-01-02,0,3.02,0,9.10,"2"']
    put(f'{R}/t/tie_members.csv', good, term='\r\n')
    os.makedirs(root)
    r = DB.view_tie(root, f'{R}/t/tie_members.csv', F, ('V_sb',))
    check('tie: a table of the build is copied byte for byte (fitted positions may differ from the selected rows)',
          raw(f'{root}/tie_members.csv') == raw(f'{R}/t/tie_members.csv')
          and r == dict(source=f'{R}/t/tie_members.csv', sha256=DB._sha256(f'{R}/t/tie_members.csv'), rows=2), r)
    cases = [('a detection outside the all-nights selection', good + ['J9,c9,V,46MHz,2030-01-01,0,9,0,7.00,1'], '1 not in its selection'),
             ('a row whose S/N differs from its selected row (another build)', [th, 'J1,c1,V,46MHz,2030-01-01,0,1.01,0,7.5,3'],
              '1 whose stokes/band/snr differ'),
             ('a row whose Stokes differs', [th, 'J1,c1,I,46MHz,2030-01-01,0,1.01,0,7.50,3'], '1 whose stokes/band/snr differ'),
             ('a detection named twice', good + [good[1]], '1 detection(s) named twice'),
             ('a table without the band column', ['source_id,cand_id,stokes,snr', 'J1,c1,V,7.50'], 'lacks one of the columns')]
    for name, lines, want in cases:
        put(f'{R}/bad/tie_members.csv', lines)
        why = refusal(DB.view_tie, f'{R}/r_{len(name)}', f'{R}/bad/tie_members.csv', F, ('V_sb',))
        check(f'tie: {name} refuses', want in why and not os.path.exists(f'{R}/r_{len(name)}/tie_members.csv'), why)
    check('tie: no table = absent, nothing written', DB.view_tie(f'{R}/r0', None, F, ()) == dict(source=None, absent=True)
          and DB.view_tie(f'{R}/r0', f'{R}/none.csv', F, ())['absent'] and not os.path.exists(f'{R}/r0'))
    os.remove(f'{F}/selected_all.csv')
    put(f'{F}/selected_V_sb.csv', [sh, 'c1,05h,2030-01-01,46MHz,V,7.50,1.0'])
    put(f'{F}/selected_I_sb.csv', [sh, 'c3,05h,2030-01-02,50MHz,I,9.10,3.0'])
    check('tie: without selected_all.csv the selected tables of the keys are the selection',
          DB.view_tie(root, f'{R}/t/tie_members.csv', F, ('V_sb', 'I_sb'))['rows'] == 2
          and '1 not in its selection' in refusal(DB.view_tie, root, f'{R}/t/tie_members.csv', F, ('V_sb',)))


def main():
    t0 = time.time()
    shutil.rmtree(T, ignore_errors=True)
    os.makedirs(T)
    test_merge()
    test_assemble()
    test_content()
    test_content_omitted()
    test_omitted_in()
    test_key_content_test()
    test_omitted_in_parity()
    test_own_delta()
    test_recorded_inputs()
    test_view()
    test_hour()
    test_view_tie()
    print(f'\n{N[1]} of {N[0]} checks passed in {time.time() - t0:.0f} s')
    if N[1] == N[0]:
        shutil.rmtree(T, ignore_errors=True)
    sys.exit(0 if N[1] == N[0] else 1)


if __name__ == '__main__':
    main()
