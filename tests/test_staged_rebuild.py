#!/usr/bin/env python3
"""The content test that compares a rebuilt 10-minute catalog directory with the staged build of the same LST
(lib/catalog/tests_sublst.staged_rebuild_equal; docs/specs/tenmin_switch.md): two builds that differ only in where and when
they ran pass; one changed value, name, link or file fails and is named. Standard library, a scratch directory of its own.
"""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from exopipe.phase3.core import validate                      # noqa: E402
from exopipe.phase3.lib.catalog import tests_sublst as TS     # noqa: E402

CAND = 'I1_19h_2025-04-14T00_18MHz_0000'
FITS = 'pertie/pertie_frame_fits.csv'


def write(root, rel, text):
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w', newline='') as f:
        f.write(text)


def build(root, utc, seconds, scratch):
    """One catalog directory as the stage veto leaves it, its paths under ``root`` and its times ``utc``."""
    att = f'{root}/collect_B/attempts'
    write(root, 'master_catalog.csv', f'cand_id,snr,snr\n{CAND},8.1,8.1\n')
    write(root, 'v_deep_ledger.csv', 'cell,n\n19h_18MHz,3\n')
    write(root, 'merge_provenance.csv', f'cell,stokes,attempt_dir,merged_utc\n19h_18MHz,I,{att}/19h_18MHz_I_x,{utc}\n')
    write(root, 'refusals_provenance.csv', f'cell,gate,rows,tag_written,source_attempts\n19h_18MHz,beam,2,20261218T191406,'
                                           f'{att}/19h_18MHz_I_x;{att}/19h_18MHz_I_y\n')
    write(root, 'fit_positions_record.csv', f'cand_id,frame,cutout,pos_ra\n{CAND},{root}/iresid/19h_18MHz/t_18MHz.fits,'
                                            f'{root}/candidates/{CAND}/{CAND}_resid.fits,357.5\n')
    write(root, 'fit_positions_summary.json', json.dumps(dict(catalogue=root, out=f'{root}/master_catalog.csv', rows=1,
                                                              seconds=seconds)))
    write(root, 'pertie/pertie_frame_fits.csv', f'image,ref_ra,ref_dec,status,dx_arcmin\n'
          f'{scratch}/pertie_frames_{seconds}/19h_a.fits,278.8,-4.4,ok,0.51\n')
    write(root, 'pertie/pertie.log', f'{utc} start {root}\n')
    write(root, 'catalogs.log', f'{utc} CATALOG {root}\n')
    write(root, 'leakveto.err', f'{utc}\n')
    write(root, 'leakveto/leakveto_19h_18MHz_I.csv', f'cand_id,verdict\n{CAND},keep\n')
    write(root, '_records/catalog/19h_B.merge.json', json.dumps(dict(utc=utc)))
    write(root, f'candidates/{CAND}/{CAND}_resid.fits', 'pixels')
    write(root, 'collect_B/attempts/19h_18MHz_I_x/iresid/19h_18MHz/t_18MHz.fits', 'frame')
    os.makedirs(f'{root}/iresid')
    os.symlink(f'{att}/19h_18MHz_I_x/iresid/19h_18MHz', f'{root}/iresid/19h_18MHz')


def edit(root, rel, old, new):
    p = os.path.join(root, rel)
    s = open(p, newline='').read()
    assert s.count(old) == 1, (rel, old)
    open(p, 'w', newline='').write(s.replace(old, new))


def fits(root, change):
    """The window tie's fit log rewritten: ``change`` maps its lines (header first) to new ones."""
    with open(os.path.join(root, FITS)) as f:
        lines = change(f.read().splitlines())
    write(root, FITS, '\n'.join(lines) + '\n')


def relink(root):
    p = f'{root}/iresid/19h_18MHz'
    t = os.readlink(p)
    os.unlink(p)
    os.symlink(t[:-len('18MHz')] + '23MHz', p)


def link_to_file(root):
    os.unlink(f'{root}/iresid/19h_18MHz')
    write(root, 'iresid/19h_18MHz', 'a file')


# (what is changed in the rebuilt directory, how, the text the failure must hold)
FAIL = [
    ('a value of a table without paths', lambda r: edit(r, 'master_catalog.csv', '8.1,8.1', '8.1,8.2'),
     'master_catalog.csv: bytes differ'),
    ('a value beside a path column', lambda r: edit(r, 'fit_positions_record.csv', '357.5', '357.6'), 'column pos_ra'),
    ('the last name of a path', lambda r: edit(r, 'merge_provenance.csv', '19h_18MHz_I_x', '19h_18MHz_I_z'),
     'column attempt_dir'),
    ('one of two paths in a field', lambda r: edit(r, 'refusals_provenance.csv', 'I_y', 'I_w'), 'column source_attempts'),
    ('a frame name of the window tie', lambda r: edit(r, FITS, '19h_a.fits', '19h_b.fits'),
     '1 of 1 distinct rows only in the staged build, 1 of 1 only in the rebuilt one'),
    ('a fit status of the window tie', lambda r: edit(r, FITS, ',ok', ',failed'),
     "e.g. ('19h_a.fits', '278.8', '-4.4', 'ok', '0.51')"),
    ('a fit value of the window tie', lambda r: edit(r, FITS, '0.51', '0.52'), '1 of 1 distinct rows only in the staged build'),
    ('a reference position of the window tie', lambda r: edit(r, FITS, '278.8', '278.9'),
     '1 of 1 distinct rows only in the staged'),
    ('a repeated window-tie fit with another value',
     lambda r: fits(r, lambda x: x + [x[1].replace('/s2/', '/s3/').replace('0.51', '0.52')]),
     "the rebuilt build holds two fits of ('19h_a.fits', '278.8', '-4.4') with different values"),
    ('a window-tie fit more', lambda r: fits(r, lambda x: x + ['/s3/19h_c.fits,278.8,-4.4,ok,0.51']),
     '0 of 1 distinct rows only in the staged build, 1 of 2 only in the rebuilt one'),
    ('a window-tie fit less', lambda r: fits(r, lambda x: x[:1]),
     '1 of 1 distinct rows only in the staged build, 0 of 0 only in the rebuilt one'),
    ('a field more in a window-tie fit', lambda r: edit(r, FITS, '0.51', '0.51,1'), '1 of 1 distinct rows only'),
    ('another column name in the window-tie fits', lambda r: edit(r, FITS, 'status', 'state'),
     f'{FITS}: 1 rows of 5 columns against 1 rows of 5'),
    ('a row more', lambda r: edit(r, 'merge_provenance.csv', '19h_18MHz,I,', '19h_23MHz,I,a/b,c\n19h_18MHz,I,'),
     '1 rows of 4 columns against 2 rows'),
    ('a field more in a row', lambda r: edit(r, 'fit_positions_record.csv', '357.5', '357.5,1'), 'row 1: 4 fields against 5'),
    ('a verdict of a veto table', lambda r: edit(r, 'leakveto/leakveto_19h_18MHz_I.csv', ',keep', ',veto'),
     'leakveto/leakveto_19h_18MHz_I.csv: bytes differ'),
    ('a count of the fit summary', lambda r: edit(r, 'fit_positions_summary.json', '"rows": 1', '"rows": 2'), "key(s) ['rows']"),
    ('a file more', lambda r: write(r, 'refusals/19h_18MHz_beam_excluded.csv', 'x\n'),
     'refusals/19h_18MHz_beam_excluded.csv: only in the rebuilt directory'),
    ('a file less', lambda r: os.unlink(f'{r}/v_deep_ledger.csv'), 'v_deep_ledger.csv: only in the staged directory'),
    ('a candidate image', lambda r: edit(r, f'candidates/{CAND}/{CAND}_resid.fits', 'pixels', 'pixelz'),
     '_resid.fits: bytes differ'),
    ('a link to another cell', relink, 'iresid/19h_18MHz: a link to 19h_18MHz in the staged build, to 19h_23MHz'),
    ('a file in place of a link', link_to_file, 'iresid/19h_18MHz: a link in the staged build, a file'),
]


def main():
    top = tempfile.mkdtemp(prefix='staged_rebuild_', dir=os.environ.get('EXOPIPE3_TEST_SCRATCH'))
    a = f'{top}/staged/catalog_B'
    build(a, '20261222T070248Z', 254.4, f'{top}/s1')
    n = 0
    b = f'{top}/same/catalog_B'
    build(b, '20261223T010203Z', 199.0, f'{top}/s2')
    res = [r for r in validate.run('staged_rebuild', b, staged=a) if r]
    assert res and 'staged_rebuild_equal' in str(res), res
    ok, seen, why = TS.staged_rebuild_equal(b, staged=a)
    assert ok and seen == 11, (seen, why)          # 10 files and 1 link; the logs and the unit records are not compared
    n += 1
    # production's script keeps the fits of an earlier run in the same directory under that run's scratch path
    b = f'{top}/rerun/catalog_B'
    build(b, '20261223T010203Z', 199.0, f'{top}/s2')
    fits(b, lambda x: x + [x[1].replace('/s2/', '/s3/')])
    ok, seen, why = TS.staged_rebuild_equal(b, staged=a)
    assert ok and seen == 11, (seen, why)
    n += 1
    # another reference of the same frame is another fit, and one build's own contradiction fails also when both hold it
    more = lambda x: x + ['/s3/19h_a.fits,279.1,-4.4,ok,0.60']
    two = lambda x: x + [x[1].replace('0.51', '0.52')]
    for change, good, text in ((more, True, '0 differ'), (two, False, 'the staged build holds two fits of')):
        p, q = f'{top}/both{n}a/catalog_B', f'{top}/both{n}b/catalog_B'
        for d, s in ((p, 's1'), (q, 's2')):
            build(d, '20261222T070248Z', 254.4, f'{top}/{s}')
            fits(d, change)
        ok, _seen, why = TS.staged_rebuild_equal(q, staged=p)
        assert ok == good and text in why, (ok, why)
        n += 1
    # a fit log without the columns that name a fit cannot be judged
    p, q = f'{top}/nokey_a/catalog_B', f'{top}/nokey_b/catalog_B'
    for d in (p, q):
        build(d, '20261222T070248Z', 254.4, f'{top}/s1')
        edit(d, FITS, 'ref_ra', 'ra')
    ok, _seen, why = TS.staged_rebuild_equal(q, staged=p)
    assert not ok and "no column(s) ['ref_ra']" in why, (ok, why)
    n += 1
    for what, change, text in FAIL:
        b = f'{top}/{n}/catalog_B'
        build(b, '20261223T010203Z', 199.0, f'{top}/s2')
        change(b)
        ok, _seen, why = TS.staged_rebuild_equal(b, staged=a)
        assert not ok and '1 differ - ' in why and text in why, (what, ok, why)
        n += 1
    for ctx, text in (({}, 'no staged build'), (dict(staged=f'{top}/absent'), 'no staged build'),
                      (dict(staged=b), 'is the staged build itself')):
        ok, _seen, why = TS.staged_rebuild_equal(b, **ctx)
        assert not ok and text in why, (ctx, ok, why)
        n += 1
    print(f'ALL {n} CASES PASSED (scratch {top})')


if __name__ == '__main__':
    main()
