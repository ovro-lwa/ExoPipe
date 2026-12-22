#!/usr/bin/env python3
"""STANDING TEST - option B, step 2: the adopt stage (lib/search/adopt.py; deep_step --stages adopt) on fixtures (data-free).

Ruling R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED ("B approved."); design plan/designs/
OPTION_B_DEEP_ADOPT_DESIGN_DRAFT_20261214.md, sections (a) and (b), (d) step 2. The fixture is a published production attempt
of 10h_18MHz in one Stokes, built as the engine writes one: ten searched nights with residual frames (IMGRMS, BMAJ, the time
block, a celestial WCS), a night the beam gate refused (no frame; data_decisions excludes it now), for Stokes V a night the V
noise rule refused (a frame, a zero image-ledger row), the gate ledger, the image ledger, the table record (applied 0), the
refusal records under the engine's search tag; the cell's products (names only); the table's inputs faked (gate_inputs'
parents and phase centre, parent_curve_table.removals: a deterministic note per position, one position naming a pulsar).
Checks:
  1. accepted (V and I): the overlay holds the design's files; frame_noise one row per archived frame (the refused V night
     admitted 0), the beam row the population as recorded (the night excluded now left out), the v_sanity row, the
     datadecisions row under the archive's newest search tag, the pulsar decision, reproduction.json both medians; every
     content test passes on it (adoption, frame_noise, gate_population, table_pulsar_decisions, refusal_record); written
     at search_run.ADOPT_ROOT, step 1's preflight (deep_step.adopt_overlay, base_rules_refusal) takes it; the archive is
     byte-identical before and after;
  2. every refusal kind of adopt.reconstruct, each on the one fixture change that causes it (adopt.KINDS);
  3. the content test 'adoption' recomputes each comparison: one overlay change per comparison (the overlay's sha1s
     re-recorded, so only that comparison sees it) fails it, naming that comparison;
  4. the table comparison takes a recorded position within its 5-decimal rounding, and nothing further;
  5. the stage (deep_step.run --stages adopt): report only by default into <out>/adopt/<name>/, the same bytes as the
     reconstruction, an earlier report replaced, nothing at ADOPT_ROOT, no temporary sibling left; a refused unit writes
     nothing; a failed content test writes nothing; --adopt-write refuses without the key, with the key not entered in
     paths.PRODUCTION_WRITES_ALLOWED, from a dirty tree, with a frozen rule overridden; with the key entered it writes the
     overlay once - a second write refuses (written once); --adopt-write without --stages adopt and adopt with another stage
     refuse; cli._backfill_key gives the key only to `search --tier deep --stages adopt --adopt-write` (cli.PERHOUR_BACKFILLS).
Run:  python tests/test_deep_adopt_stage.py [test_name ...]
"""
import argparse
import csv
import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np

os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exopipe.phase3.config import CFG                      # noqa: E402
from exopipe.phase3.core import exclusions, record, validate   # noqa: E402
from exopipe.phase3.core.record import Refusal             # noqa: E402
from exopipe.phase3.lib.search import adopt as AD, admitted as ADS, deep_step as DS, gate_population as GP   # noqa: E402
from exopipe.phase3.lib.search import removal_rules as RR, tests as T, wideband_admission as WBA   # noqa: E402

CELL, LST, SCOPE, LABEL = '10h_18MHz', '10h', '18MHz', 'P3S5'
NIGHTS = [f'2021-01-{i:02d}' for i in range(1, 11)]   # the searched nights: each with a frame
SKIPV = NIGHTS[9]                                     # Stokes V: refused by the V noise rule (a frame, a zero image row)
BEAMREF = '2021-01-11'                                # refused by the beam gate (no frame); data_decisions excludes it now
AREA = dict({d: round(0.100 + 0.002 * i, 3) for i, d in enumerate(NIGHTS)}, **{BEAMREF: 0.40})
RMS = {'V': dict({d: round(0.20 + 0.01 * i, 2) for i, d in enumerate(NIGHTS)}, **{SKIPV: 2.0}),
       'I': {d: round(0.90 + 0.01 * i, 2) for i, d in enumerate(NIGHTS)}}
PIX = [(2, 3, '1', ''), (5, 3, '1', ''), (1, 1, '0', 'mstruct')]   # (pix_x, pix_y, final, veto) on every searched night
PSR_NIGHT, PSR_PIX = NIGHTS[2], (6, 6)                # a final whose table note names a pulsar
BEAM_DEG = 0.39
_now = time.time()
TAG = time.strftime('%Y%m%dT%H%M%S', time.gmtime(_now + 2 * 86400))     # after every fixture product's change time
STAG = time.strftime('%Y%m%dT%H%M%S', time.gmtime(_now + 2 * 86400 + 11))   # the engine's search tag: its own clock
OLD_TAG, OLD_STAG = '20201112T024207', '20201112T024218'                  # before them: the 'changed-since' fixture
S = {}                                                # W, ADOPT, EXCL (data_decisions now), the patched callables


# ---- fixtures ----------------------------------------------------------------------------------------------------------------
def _wcs_header(d, rms, imgrms=True):
    from astropy.io import fits
    h = fits.Header()
    for k, v in (('CTYPE1', 'RA---SIN'), ('CTYPE2', 'DEC--SIN'), ('CRVAL1', 157.5), ('CRVAL2', 37.2), ('CRPIX1', 4.5),
                 ('CRPIX2', 4.5), ('CDELT1', -0.05), ('CDELT2', 0.05), ('CUNIT1', 'deg'), ('CUNIT2', 'deg'),
                 ('BMAJ', BEAM_DEG), ('DATE-OBS', f'{d}T09:00:00'), ('DATE-END', f'{d}T10:00:00')):
        h[k] = v
    if imgrms:
        h['IMGRMS'] = rms
    return h


def sky(px, py):
    """The pixel's sky position on the fixture's grid, as the search evaluates it (conform_check.sky)."""
    from astropy.wcs import WCS
    from exopipe.phase3.lib.catalog import conform_check as CC
    return CC.sky({'wcs': WCS(_wcs_header(NIGHTS[0], 1.0)).celestial}, {'pix_x': px, 'pix_y': py})


class FakeG:
    @staticmethod
    def parents(lst, scope):
        return np.array([[157.5, 37.2, 50.0]])

    @staticmethod
    def phase_centre(lst, scope):
        return (157.5, 37.2)


class FakePCT:
    """parent_curve_table.removals, faked: the pulsar's position kept with a note naming it; east of the phase centre cut;
    each note carrying the noise it was given (S = 5 Jy / noise), so a comparison at another noise differs."""
    @staticmethod
    def removals(stokes, band, parents, frame_rms_jy, beam_deg, ra, dec, elev=None, phase_centre=None, **kw):
        psr = sky(*PSR_PIX)
        cut, note = [], []
        for a, b in zip(ra, dec):
            if abs(a - psr[0]) < 1e-4 and abs(b - psr[1]) < 1e-4:
                cut.append(False)
                note.append(f'table-exempt: ATNF pulsar PSR J1030+3712 is the parent (would remove: table: parent '
                            f'S={5.0 / frame_rms_jy:.0f})')
            elif a > 157.5:
                cut.append(True)
                note.append(f'table: parent S={5.0 / frame_rms_jy:.0f} at 0.50 bw < 1.25 (fixture)')
            else:
                cut.append(False)
                note.append('')
        return np.array(cut, bool), note


def _csv(p, header, rows):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w', newline='') as fh:
        w = csv.writer(fh)
        if header:
            w.writerow(header)
        w.writerows(rows)


def _finals(st, d):
    return [(px, py) for px, py, fin, _v in PIX if fin == '1'] + ([PSR_PIX] if d == PSR_NIGHT else [])


def make(case, st='V', tag=TAG, stag=STAG, no_v=(), v_after_tag=False):
    """A published production attempt of (CELL, ``st``) and the cell's products under W/<case>/; {att, rd, cd, name}.
    ``no_v``: nights without a V product (Stokes V: no frame and no row of their own; the search tier refused their I - their
    place in the population); ``v_after_tag``: the attempt tagged after the I products were made and before the V ones."""
    base = os.path.join(S['W'], case)
    cd = os.path.join(base, 'coadd', CELL)
    os.makedirs(os.path.join(cd, 'subtracted'))
    _csv(os.path.join(cd, 'coadd_final', 'weights.csv'), ['date', 'in_master'], [[d, 1] for d in NIGHTS])   # the master
    for d in NIGHTS + [BEAMREF]:
        open(os.path.join(cd, 'subtracted', f'{d}_I_sub_{SCOPE}.fits'), 'w').close()
    if v_after_tag:
        time.sleep(1.5)
        t = time.time()
        tag, stag = (time.strftime('%Y%m%dT%H%M%S', time.gmtime(t + x)) for x in (0, 11))
        time.sleep(1.5)
    for d in NIGHTS:
        if d not in no_v:
            open(os.path.join(cd, 'subtracted', f'{d}_V_sub_{SCOPE}.fits'), 'w').close()
    name = f'{CELL}_{st}_{tag}'
    att = os.path.join(base, 'archive', 'attempts', name)
    rd = os.path.join(att, 'transients', f'Run_{LABEL}')
    rms = RMS[st]
    searched = [d for d in NIGHTS if not (st == 'V' and d == SKIPV)]
    led, cat, strr, img = [], [], [], []
    for d in NIGHTS:
        if st == 'V' and d in no_v:
            continue
        if d not in searched:
            img.append([LST, SCOPE, st, d, 0, 0, 0, 0, 0, 0, 25.0])      # a skipped frame's row (deep_search.py)
            continue
        rows = PIX + ([(PSR_PIX[0], PSR_PIX[1], '1', '')] if d == PSR_NIGHT else [])
        for k, (px, py, fin, veto) in enumerate(rows):
            ra, dec = sky(px, py)
            snr = 7.0 + 0.1 * k
            g = dict.fromkeys(T.GLED_COLS, '')
            g.update(lst=LST, scope=SCOPE, stokes=st, date=d, ra=ra, dec=dec, pix_x=px, pix_y=py, snr=snr,
                     peak_jy=round(rms[d] * snr * (1 + 0.01 * k), 6), global_snr=snr, final=fin, veto_reason=veto, morph_pass=1)
            led.append([g[c] for c in T.GLED_COLS])
            if fin == '1':
                c = dict.fromkeys(T.CAT_FIELDS, '')
                c.update(cand_id=f'ID_{LST}_{d}_{SCOPE}_{k:04d}', lst=LST, date=d, band=SCOPE, stokes=st, cadence='deep', snr=snr)
                cat.append([c[x] for x in T.CAT_FIELDS])
                cut, note = FakePCT.removals(st, SCOPE, None, rms[d], BEAM_DEG, [ra], [dec])
                strr.append([LST, SCOPE, st, d, ra, dec, px, py, snr, int(cut[0]), note[0], repr(rms[d]), BEAM_DEG, 0])
        img.append([LST, SCOPE, st, d, len(rows), len(rows), 2, 2, len(_finals(st, d)), len(rows), 25.0])
    _csv(os.path.join(rd, 'master_catalog.csv'), T.CAT_FIELDS, cat)
    _csv(os.path.join(rd, 'v_deep_ledger.csv'), T.GLED_COLS, led)
    _csv(os.path.join(rd, 'v_deep_images.csv'), T.GIMG_COLS, img)
    _csv(os.path.join(rd, 'search_table_record.csv'), T.STR_COLS, strr)
    pop = sorted(AREA[d] for d in NIGHTS + [BEAMREF])
    _csv(os.path.join(rd, 'refusals', f'{CELL}_beam_excluded.csv'), None,
         [[LST, SCOPE, BEAMREF, f'{AREA[BEAMREF] / pop[len(pop) // 2]:.2f}', '1.5', stag]])
    if st == 'V':
        vf = sorted(v for d, v in rms.items() if d not in no_v)
        _csv(os.path.join(rd, 'refusals', f'{CELL}_sanity_V_excluded.csv'), None,
             [[LST, SCOPE, SKIPV, f'{rms[SKIPV] * 1e3:.1f}', f'{vf[len(vf) // 2] * 1e3:.1f}', stag]])
    if no_v:
        _csv(os.path.join(rd, 'refusals', f'{CELL}_searchtier_excluded.csv'), None,
             [[LST, SCOPE, d, 'I', '900.0', '400.0', 'ratio2xmedian', stag] for d in sorted(no_v)])
    from astropy.io import fits
    for d in NIGHTS:
        if st == 'V' and d in no_v:
            continue
        fp = T.frame_path(att, LABEL, LST, SCOPE, d, st)
        os.makedirs(os.path.dirname(fp), exist_ok=True)
        fits.writeto(fp, np.zeros((8, 8), np.float32), _wcs_header(d, rms[d]))
    return dict(att=att, rd=rd, cd=cd, name=name, st=st)


def recon(fx, **kw):
    a = dict(admitted=set(), excluded=lambda d: d in S['EXCL'], beam_area=AREA.get, adopt_root=S['ADOPT'],
             code_commit='0123abcd', factor=1.5, min_nights=5, sanity_x=3.0, sanity_min=5, elev_epoch='frame-mid', G=FakeG,
             PCT=FakePCT)
    a.update(kw)
    return AD.reconstruct(fx['att'], CELL, fx['st'], fx['cd'], **a)


def refused(fx, kind, *needles, **kw):
    """adopt.reconstruct on ``fx`` refuses with ``kind``, its words naming each of ``needles``."""
    try:
        recon(fx, **kw)
    except AD.Refused as e:
        assert e.kind == kind and all(n in str(e) for n in needles), (kind, needles, e.kind, str(e))
        return str(e)
    raise AssertionError(f'not refused (wanted {kind}: {needles})')


def tree_sha1(d):
    out = {}
    for dp, _dns, fns in os.walk(d):
        for n in fns:
            p = os.path.join(dp, n)
            out[os.path.relpath(p, d)] = RR.file_sha1(p)
    return out


def write_overlay(fx, root=None, files=None):
    files = files or recon(fx)[0]
    ov = os.path.join(root or os.path.join(S['W'], 'reports', os.path.basename(os.path.dirname(os.path.dirname(fx['att'])))),
                      fx['name'])
    AD.write_files(ov, files)
    return ov


def content(cls, path, **ctx):
    rs = validate.run(cls, path, **ctx)
    return bool(rs) and all(r['passed'] for r in rs), '; '.join(f"{r['name']}={r['passed']}:{str(r['detail'])[:400]}" for r in rs)


def all_content(ov, fx):
    rdr = os.path.join(ov, 'transients', f'Run_{LABEL}')
    plan = [('adoption', ov, dict(cell_dir=fx['cd'])), ('frame_noise', os.path.join(rdr, RR.FRAME_NOISE), {}),
            ('gate_population', os.path.join(rdr, GP.FILE), dict(cell=CELL))]
    if os.path.exists(os.path.join(rdr, RR.TABLE_PULSAR)):
        plan.append(('table_pulsar_decisions', os.path.join(rdr, RR.TABLE_PULSAR), {}))
    dd = os.path.join(rdr, 'refusals', f'{CELL}_datadecisions_excluded.csv')
    if os.path.exists(dd):
        plan.append(('refusal_record', dd, {}))
    return [(cls,) + content(cls, p, **ctx) for cls, p, ctx in plan]


def rows(p):
    with open(p, newline='') as fh:
        return list(csv.DictReader(fh))


def headerless(p):
    with open(p, newline='') as fh:
        return [r for r in csv.reader(fh) if r]


# ---- 1. accepted ------------------------------------------------------------------------------------------------------------
def test_accepted_overlay_holds_the_design_files_and_passes_every_content_test():
    for st in ('V', 'I'):
        fx = make(f'accept_{st}', st)
        before = tree_sha1(fx['att'])
        files, rep = recon(fx)
        assert tree_sha1(fx['att']) == before, 'the archive changed'
        rdr = os.path.join('transients', f'Run_{LABEL}')
        want = {RR.RULES_RECORD, RR.ADOPTION_RECORD, RR.REPRODUCTION_RECORD, os.path.join(rdr, RR.FRAME_NOISE),
                os.path.join(rdr, GP.FILE), os.path.join(rdr, RR.TABLE_PULSAR),
                os.path.join(rdr, 'refusals', f'{CELL}_datadecisions_excluded.csv')}
        assert set(files) == want and want <= DS.overlay_allowed(LABEL, CELL), sorted(files)
        ov = write_overlay(fx)
        fn = rows(os.path.join(ov, rdr, RR.FRAME_NOISE))
        assert [r['date'] for r in fn] == NIGHTS and all(r['noise_jy'] == repr(RMS[st][r['date']]) for r in fn), fn
        adm = {r['date'] for r in fn if r['admitted'] == '1'}
        assert adm == (set(NIGHTS) - {SKIPV} if st == 'V' else set(NIGHTS)), adm
        assert {r['date'] for r in fn if r['population'] == '1'} == adm
        gp = rows(os.path.join(ov, rdr, GP.FILE))
        beam = [r for r in gp if r['gate'] == 'beam']
        assert len(beam) == 1 and beam[0]['nights'].split(';') == sorted(NIGHTS + [BEAMREF]) and beam[0]['n'] == '11' \
            and float(beam[0]['median']) == sorted(AREA[d] for d in NIGHTS + [BEAMREF])[5] and beam[0]['basis'] == 'backfill' \
            and beam[0]['attempt'] == TAG, beam      # BEAMREF (excluded now) kept, as searched (the ruling); the first run's tag
        vs = [r for r in gp if r['gate'] == 'v_sanity']
        if st == 'V':
            assert len(vs) == 1 and vs[0]['n'] == '10' and float(vs[0]['median']) == 0.25 and vs[0]['outcome'] == 'applied', vs
            assert {r['vsanmed_jy'] for r in fn} == {'0.25'} and {r['vsanity_x'] for r in fn} == {'3.0'}
        else:
            assert not vs and {r['vsanmed_jy'] for r in fn} == {''}
        assert headerless(os.path.join(ov, rdr, 'refusals', f'{CELL}_datadecisions_excluded.csv')) == [[LST, SCOPE, BEAMREF, STAG]]
        tpd = rows(os.path.join(ov, rdr, RR.TABLE_PULSAR))
        assert [(r['date'], r['pix_x'], r['pix_y'], r['cut']) for r in tpd] == [(PSR_NIGHT, '6', '6', '0')], tpd
        rp = json.load(open(os.path.join(ov, RR.REPRODUCTION_RECORD)))
        assert rp['beam']['n_as_searched'] == rp['beam']['n_recorded'] == 11 and rp['beam']['dropped'] == [] \
            and rp['beam']['excluded_now'] == [BEAMREF] and rp['admission']['excluded_now'] == [] \
            and rp['beam']['median_as_searched'] == rp['beam']['median_recorded'] == 0.11, rp['beam']
        assert rp['population_drops_excluded'] is False and rp['excluded_now_with_rows'] == {'frames': [], 'catalog': []} \
            and 'R-GREGG-20261214-FROZEN-STATISTICS-KEEP-NIGHTS-EXCLUDED-SINCE-AS-BUILT' in rp['population_rule']
        assert st == 'I' or rp['v_sanity']['excluded_now'] == [], rp['v_sanity']
        assert json.load(open(os.path.join(ov, RR.ADOPTION_RECORD)))['reproduction']['excluded_now_in_population'] == [BEAMREF]
        ad = RR.read_adoption(ov)
        assert ad['archived_attempt'] == fx['att'] and ad['overlay'] == os.path.join(S['ADOPT'], fx['name']) \
            and ad['adopted_nights'] == {st: NIGHTS} and RR.overlay_mismatches(ad, ov) == [] \
            and RR.adoption_mismatches(ad, fx['att']) == [] and RR.attempt_rules(ov) == {'rules': 'adopted',
                                                                                         'version': RR.ADOPTED_VERSION}
        res = all_content(ov, fx)
        assert len(res) == 5 and all(ok for _c, ok, _d in res), res
        # at ADOPT_ROOT, step 1's preflight takes it
        ov2 = write_overlay(fx, S['ADOPT'])
        try:
            assert DS.adopt_overlay(fx['att']) == (ov2, None), DS.adopt_overlay(fx['att'])
            assert DS.base_rules_refusal(fx['att'], 'once-in-search', overlay=ov2) is None
        finally:
            shutil.rmtree(ov2)
        assert tree_sha1(fx['att']) == before, 'the archive changed'


# ---- 2. every refusal kind of the reconstruction ------------------------------------------------------------------------------
def _edit_rows(p, fn, header=True):
    with open(p, newline='') as fh:
        rr = list(csv.reader(fh))
    out = rr[:1] + [x for x in (fn(r) for r in rr[1:]) if x is not None] if header else [x for x in map(fn, rr) if x is not None]
    with open(p, 'w', newline='') as fh:
        csv.writer(fh).writerows(out)


def _col(name, cols):
    return cols.index(name)


def test_record_refusals():
    fx = make('rec_two_runs')
    os.makedirs(os.path.join(fx['att'], 'transients', 'Run_OTHER'))
    refused(fx, 'record', '2 transients/Run_* directories')
    fx = make('rec_rules')
    with open(os.path.join(fx['att'], RR.RULES_RECORD), 'w') as fh:
        json.dump({'rules': 'once-in-search', 'version': 'b02-3d'}, fh)
    refused(fx, 'record', 'an overlay adopts an archived production attempt only')
    fx = make('rec_rules_unreadable')                         # the attempt's rules cannot be told (removal_rules.attempt_rules)
    with open(os.path.join(fx['att'], RR.RULES_RECORD), 'w') as fh:
        json.dump(['production'], fh)
    refused(fx, 'record', 'not a search rules record')
    fx = make('rec_overlay_file')
    open(os.path.join(fx['rd'], RR.FRAME_NOISE), 'w').close()
    refused(fx, 'record', 'already holds', RR.FRAME_NOISE)
    fx = make('rec_no_img')
    os.remove(os.path.join(fx['rd'], 'v_deep_images.csv'))
    refused(fx, 'record', 'no v_deep_images.csv')
    fx = make('rec_no_str')                                   # written only with rows (deep_search._append_locked): no verdict
    os.remove(os.path.join(fx['rd'], 'search_table_record.csv'))
    files, rep_ = recon(fx)
    assert rep_['table']['rows'] == 0 and rep_['frames']['table_record_rows'] == 0, rep_['table']
    ok, why = content('adoption', write_overlay(fx, os.path.join(S['W'], 'no_str')), cell_dir=fx['cd'])
    assert ok and '0 table verdicts reproduced' in why, why
    fx = make('rec_str_header')
    _edit_rows(os.path.join(fx['rd'], 'search_table_record.csv'), lambda r: r, header=True)
    with open(os.path.join(fx['rd'], 'search_table_record.csv')) as fh:
        txt = fh.read()
    with open(os.path.join(fx['rd'], 'search_table_record.csv'), 'w') as fh:
        fh.write(txt.replace('frame_rms_jy', 'frame_rms', 1))
    refused(fx, 'record', 'search_table_record.csv: header')
    fx = make('rec_str_stokes')
    _edit_rows(os.path.join(fx['rd'], 'search_table_record.csv'), lambda r: r[:2] + ['I'] + r[3:] if r[3] == NIGHTS[0] else r)
    refused(fx, 'record', 'holds rows of', "('10h', '18MHz', 'I')")
    fx = make('rec_dd_tag', tag='notatag')
    for p in (os.path.join(fx['rd'], 'refusals', f'{CELL}_beam_excluded.csv'),
              os.path.join(fx['rd'], 'refusals', f'{CELL}_sanity_V_excluded.csv')):
        os.remove(p)
    refused(fx, 'record', 'no attempt tag')                  # the backfill's (no tag at all); kind kept


def test_frames_refusals():
    fx = make('fr_none')
    shutil.rmtree(os.path.dirname(T.frame_path(fx['att'], LABEL, LST, SCOPE, NIGHTS[0], 'V')))
    refused(fx, 'frames', 'no archived vresid frame')
    fx = make('fr_imgrms')
    from astropy.io import fits
    fits.writeto(T.frame_path(fx['att'], LABEL, LST, SCOPE, NIGHTS[1], 'V'), np.zeros((8, 8), np.float32),
                 _wcs_header(NIGHTS[1], 0, imgrms=False), overwrite=True)
    refused(fx, 'frames', 'no IMGRMS card', NIGHTS[1])
    fx = make('fr_str_noframe')
    os.remove(T.frame_path(fx['att'], LABEL, LST, SCOPE, NIGHTS[3], 'V'))
    refused(fx, 'frames', 'without an archived frame', NIGHTS[3])
    fx = make('fr_str_rms')
    i = _col('frame_rms_jy', T.STR_COLS)
    _edit_rows(os.path.join(fx['rd'], 'search_table_record.csv'),
               lambda r: r[:i] + [repr(float(r[i]) + 1e-4)] + r[i + 1:] if r[3] == NIGHTS[4] else r)
    refused(fx, 'frames', 'recorded table frame_rms_jy is not the frame\'s IMGRMS', NIGHTS[4])
    fx = make('fr_no_wcs')                                   # the pulsar decisions need the final's frame position
    h = _wcs_header(PSR_NIGHT, RMS['V'][PSR_NIGHT])
    h['CTYPE1'], h['CTYPE2'] = 'FREQ', 'STOKES'
    fits.writeto(T.frame_path(fx['att'], LABEL, LST, SCOPE, PSR_NIGHT, 'V'), np.zeros((8, 8), np.float32), h, overwrite=True)
    refused(fx, 'frames', 'the frame gives no position', PSR_NIGHT)


def test_admission_refusals():
    fx = make('adm_img_noframe')
    _edit_rows(os.path.join(fx['rd'], 'v_deep_images.csv'), lambda r: r)
    with open(os.path.join(fx['rd'], 'v_deep_images.csv'), 'a', newline='') as fh:
        csv.writer(fh).writerow([LST, SCOPE, 'V', '2021-02-01', 1, 1, 1, 1, 1, 1, 25.0])
    refused(fx, 'admission', 'image-ledger night(s) [\'2021-02-01\'] without an archived frame')
    fx = make('adm_led_noimg')
    _edit_rows(os.path.join(fx['rd'], 'v_deep_images.csv'), lambda r: None if r[3] == NIGHTS[5] else r)
    refused(fx, 'admission', 'gate-ledger rows of night(s)', NIGHTS[5])
    fx = make('adm_skip_counted')
    _edit_rows(os.path.join(fx['rd'], 'v_deep_images.csv'), lambda r: r[:4] + ['3'] + r[5:] if r[3] == SKIPV else r)
    refused(fx, 'admission', 'refused from the V search', SKIPV, 'counts candidates')


def test_skipped_nights_are_this_stokes_under_the_newest_search_tag():
    """A search-tier row of the other Stokes, or a daytime row of an earlier search, skips no night of this Stokes' search:
    the night stays admitted (adopt.skipped_nights)."""
    fx = make('skip_scope')
    with open(os.path.join(fx['rd'], 'refusals', f'{CELL}_searchtier_excluded.csv'), 'w') as fh:
        fh.write(f'{LST},{SCOPE},{NIGHTS[3]},I,900.0,400.0,ratio2xmedian,{STAG}\n')
    with open(os.path.join(fx['rd'], 'refusals', f'{CELL}_daytime_excluded.csv'), 'w') as fh:
        fh.write(f'{LST},{SCOPE},{NIGHTS[4]},V,Sun up,{TAG}\n')     # an earlier search's row (TAG < STAG)
    files, rep_ = recon(fx)
    fn = list(csv.DictReader(files[os.path.join('transients', f'Run_{LABEL}', RR.FRAME_NOISE)].decode().splitlines()))
    adm = {r['date'] for r in fn if r['admitted'] == '1'}
    assert {NIGHTS[3], NIGHTS[4]} <= adm and SKIPV not in adm and rep_['admission']['skipped'] == {SKIPV: ['sanity_V']}, \
        (sorted(adm), rep_['admission'])


def test_a_night_removed_before_the_beam_gate_is_out_of_its_population():
    """A night the search tier recorded and the input-provenance gate then removed (deep_search: search tier, then
    stale_input, then the beam gate; production 02h 50/55/78 MHz I, 2025-01-01) has no frame and is not in the beam
    population: accepted, the residuals the survivors."""
    for st in ('I', 'V'):
        fx = make(f'pre_stale_{st}', st=st)
        d = '2021-01-12'
        for s_ in ('I', 'V'):
            open(os.path.join(fx['cd'], 'subtracted', f'{d}_{s_}_sub_{SCOPE}.fits'), 'w').close()
        with open(os.path.join(fx['rd'], 'refusals', f'{CELL}_searchtier_excluded.csv'), 'a') as fh:
            fh.write(f'{LST},{SCOPE},{d},I,900.0,400.0,ratio2xmedian,{STAG}\n')
        with open(os.path.join(fx['rd'], 'refusals', f'{CELL}_stale_input_excluded.csv'), 'w') as fh:
            fh.write(f'{LST},{SCOPE},{d},"V product unreadable",{STAG}\n')
        files, rep_ = recon(fx)
        assert d not in rep_['beam']['areas_deg2'] and rep_['beam']['n_as_searched'] == 11 \
            and rep_['backfill']['resid']['n'] == rep_['backfill']['resid']['survivors'] == 10, (st, rep_['beam'], rep_['backfill'])


def test_datadecisions_rows_of_an_archive_without_refusal_rows_carry_its_directory_tag():
    """No refusal row in the archive (no newest search tag): the overlay's datadecisions rows carry the archived directory's
    own tag (adopt.refusal_row_tag; deep_step.lay_overlay accepts exactly it), and the content test passes."""
    fx = make('dd_dirtag', st='I')
    os.remove(os.path.join(fx['rd'], 'refusals', f'{CELL}_beam_excluded.csv'))   # BEAMREF: excluded now, placed by that
    assert GP.newest_search_tag(os.path.join(fx['rd'], 'refusals'), CELL) is None
    files, rep_ = recon(fx)
    dd = files[os.path.join('transients', f'Run_{LABEL}', 'refusals', f'{CELL}_datadecisions_excluded.csv')].decode()
    assert rep_['datadecisions']['tag'] == TAG and dd == f'{LST},{SCOPE},{BEAMREF},{TAG}\r\n', (rep_['datadecisions'], dd)
    ok, why = content('adoption', write_overlay(fx, os.path.join(S['W'], 'dd_dirtag_ov'), files), cell_dir=fx['cd'])
    assert ok, why


def test_v_products_pinned_and_a_night_without_one_is_no_survivor_frame():
    fx = make('vprod_after', v_after_tag=True)               # the V products changed after the attempt's first run
    refused(fx, 'changed-since', f'{NIGHTS[0]}_V_sub_{SCOPE}.fits')
    fx = make('vprod_none', no_v={NIGHTS[7]})                # placed by its I search-tier row; no V product: no V frame
    files, rep_ = recon(fx)
    assert rep_['backfill']['resid'] == dict(rep_['backfill']['resid'], n=9, survivors=10), rep_['backfill']['resid']
    assert json.loads(files[RR.ADOPTION_RECORD])['adopted_nights'] == {'V': [d for d in NIGHTS if d != NIGHTS[7]]}


def test_backfill_refusals_keep_their_kind():
    fx = make('bf_unplaced')
    open(os.path.join(fx['cd'], 'subtracted', f'2021-01-20_I_sub_{SCOPE}.fits'), 'w').close()
    refused(fx, 'unplaced', '2021-01-20', 'do not place')
    fx = make('bf_changed', tag=OLD_TAG, stag=OLD_STAG)    # products changed (here: made) after the attempt's first run
    refused(fx, 'changed-since', 'changed after the attempt\'s first run', OLD_TAG)
    fx = make('bf_ctime', tag=OLD_TAG, stag=OLD_STAG)     # mtimes set back before it: the inode change (ctime) still counts
    for e in os.scandir(os.path.join(fx['cd'], 'subtracted')):
        os.utime(e.path, (1.5e9, 1.5e9))                     # 2017
    refused(fx, 'changed-since', 'changed after the attempt\'s first run', 'ctime')
    fx = make('bf_membership')
    p = T.frame_path(fx['att'], LABEL, LST, SCOPE, BEAMREF, 'V')
    shutil.copy2(T.frame_path(fx['att'], LABEL, LST, SCOPE, NIGHTS[0], 'V'), p)
    refused(fx, 'membership', 'are not the beam gate\'s survivors', BEAMREF)
    fx = make('bf_no_beam')
    refused(fx, 'no-beam', 'no readable beam', NIGHTS[6], beam_area=lambda d: None if d == NIGHTS[6] else AREA[d])
    fx = make('bf_ambiguous')
    _edit_rows(os.path.join(fx['rd'], 'refusals', f'{CELL}_beam_excluded.csv'),
               lambda r: r[:3] + [f'{float(r[3]) + 0.5:.2f}'] + r[4:], header=False)
    refused(fx, 'ambiguous-population', 'an ambiguous population', 're-search the one cell')
    fx = make('bf_two_readings')                             # an admitted night, equal areas: both readings reproduce
    _edit_rows(os.path.join(fx['rd'], 'refusals', f'{CELL}_beam_excluded.csv'), lambda r: r[:3] + ['4.00'] + r[4:],
               header=False)
    refused(fx, 'ambiguous-population', 'both readings', 'cannot be told', admitted={NIGHTS[0]},
            beam_area=lambda d: 0.4 if d == BEAMREF else 0.1)
    fx = make('bf_mismatch')                                 # the areas now refuse another night too
    refused(fx, 'population-mismatch', 'does not reproduce the attempt\'s beam refusals', NIGHTS[0],
            beam_area=lambda d: 0.30 if d == NIGHTS[0] else AREA[d])
    fx = make('bf_below')
    refused(fx, 'below-minimum-with-refusals', 'below the minimum 50', min_nights=50)


def test_population_thinned_refusals():
    """Reachable only with ADOPT_POPULATION_DROPS_EXCLUDED = True (ruled False: R-GREGG-20261214-FROZEN-STATISTICS-KEEP-
    NIGHTS-EXCLUDED-SINCE-AS-BUILT); the switch's other side stays tested."""
    was = AD.ADOPT_POPULATION_DROPS_EXCLUDED
    AD.ADOPT_POPULATION_DROPS_EXCLUDED = True
    try:
        _population_thinned_refusals()
    finally:
        AD.ADOPT_POPULATION_DROPS_EXCLUDED = was
    fx = make('thin_kept')                                   # as ruled: the same nights excluded now are kept, accepted
    files = recon(fx, excluded=lambda d: d in {BEAMREF} | set(NIGHTS[:6]))[0]
    rp = json.loads(files[RR.REPRODUCTION_RECORD])
    assert rp['beam']['excluded_now'] == sorted({BEAMREF} | set(NIGHTS[:6])) and rp['beam']['n_recorded'] == 11 \
        and rp['beam']['outcome_recorded'] == 'applied', rp['beam']


def _population_thinned_refusals():
    fx = make('thin_beam')                                   # 4 of the 10 recorded nights excluded now: below the minimum
    refused(fx, 'population-thinned', 'the beam population recorded', excluded=lambda d: d in {BEAMREF} | set(NIGHTS[:6]))
    fx = make('thin_v_outcome')                              # the V population recorded below sanity_min, the beam's not
    refused(fx, 'population-thinned', 'the V noise rule\'s population recorded', sanity_min=8,
            excluded=lambda d: d in {BEAMREF} | set(NIGHTS[:3]))
    fx = make('thin_v_admitted')                             # a night admitted under the median as searched, above it recorded
    hi = NIGHTS[8]
    from astropy.io import fits
    fits.writeto(T.frame_path(fx['att'], LABEL, LST, SCOPE, hi, 'V'), np.zeros((8, 8), np.float32), _wcs_header(hi, 0.7),
                 overwrite=True)
    i = _col('frame_rms_jy', T.STR_COLS)
    _edit_rows(os.path.join(fx['rd'], 'search_table_record.csv'),
               lambda r: r[:i] + ['0.7'] + r[i + 1:] if r[3] == hi else r)
    _edit_rows(os.path.join(fx['rd'], 'search_table_record.csv'),
               lambda r: r[:10] + [FakePCT.removals('V', SCOPE, None, 0.7, BEAM_DEG, [float(r[4])], [float(r[5])])[1][0]]
               + r[11:] if r[3] == hi else r)
    refused(fx, 'population-thinned', 'above 3 x the recorded V median', hi,
            excluded=lambda d: d in {BEAMREF} | set(NIGHTS[5:8]))


def test_v_noise_rule_table_and_archive_refusals():
    fx = make('vrule')
    _edit_rows(os.path.join(fx['rd'], 'refusals', f'{CELL}_sanity_V_excluded.csv'),
               lambda r: r[:4] + ['260.0'] + r[5:], header=False)
    refused(fx, 'v-noise-rule', 'does not reproduce', SKIPV)
    fx = make('tbl_verdict')
    _edit_rows(os.path.join(fx['rd'], 'search_table_record.csv'),
               lambda r: r[:9] + [str(1 - int(r[9]))] + r[10:] if r[3] == NIGHTS[1] and r[6] == '2' else r)
    refused(fx, 'table', 'the table does not give again', NIGHTS[1])
    fx = make('tbl_applied')
    _edit_rows(os.path.join(fx['rd'], 'search_table_record.csv'), lambda r: r[:13] + ['1'] if r[3] == NIGHTS[1] else r)
    refused(fx, 'table', "applied ['1']")
    fx = make('tbl_noise')
    i = _col('global_snr', T.GLED_COLS)
    _edit_rows(os.path.join(fx['rd'], 'v_deep_ledger.csv'), lambda r: r[:i] + ['0'] + r[i + 1:])
    refused(fx, 'table-noise', 'no usable table noise')
    fx = make('arch_changed')
    real, calls = AD.archive_sha1, []

    def changing(att):
        calls.append(att)
        got = real(att)
        return dict(got, **{'x': 'changed'}) if len(calls) > 1 else got
    AD.archive_sha1 = changing
    try:
        refused(fx, 'archive-changed', 'changed during the adoption')
    finally:
        AD.archive_sha1 = real


def test_every_kind_of_the_reconstruction_is_exercised():
    """adopt.KINDS: the reconstruction's kinds are those above; 'content-test', 'written-once' and 'allowance' are the stage's
    (test_stage_*)."""
    src = open(AD.__file__).read() + open(GP.__file__).read()
    stage = open(DS.__file__).read()
    for k in AD.KINDS:
        assert (f"'{k}'" in src) or (f"[{k}]" in stage), k


# ---- 3. the content test recomputes each comparison ---------------------------------------------------------------------------
def _resha(ov):
    p = os.path.join(ov, RR.ADOPTION_RECORD)
    ad = json.load(open(p))
    ad['overlay_sha1'] = {k: RR.file_sha1(os.path.join(ov, k)) for k in RR.overlay_files(ov) if k != RR.ADOPTION_RECORD}
    with open(p, 'w') as fh:
        json.dump(ad, fh)


def _tampered(fx, tag, rel, fn, header=True):
    ov = write_overlay(fx, os.path.join(S['W'], 'tampered', tag))
    p = os.path.join(ov, rel)
    if fn is None:
        os.remove(p)
    elif rel.endswith('.json'):
        d = json.load(open(p))
        fn(d)
        with open(p, 'w') as fh:
            json.dump(d, fh)
    else:
        _edit_rows(p, fn, header=header)
    _resha(ov)
    return ov


def test_the_adoption_content_test_recomputes_each_comparison():
    fx = make('ct')
    files = recon(fx)[0]
    rdr = os.path.join('transients', f'Run_{LABEL}')
    fnp, gpp, tpp = (os.path.join(rdr, x) for x in (RR.FRAME_NOISE, GP.FILE, RR.TABLE_PULSAR))
    ddp = os.path.join(rdr, 'refusals', f'{CELL}_datadecisions_excluded.csv')
    fc = RR.FRAME_NOISE_COLS
    cases = [
        ('noise', fnp, lambda r: r[:4] + ['0.5'] + r[5:] if r[3] == NIGHTS[0] else r, True, 'noise_jy != the frame\'s IMGRMS'),
        ('population', fnp, lambda r: r[:6] + ['0'] + r[7:] if r[3] == NIGHTS[1] else r, True, 'admitted / population'),
        ('tblnoise', fnp, lambda r: r[:7] + ['0.3'] + r[8:], True, 'tblnoise_jy not the derivation statistic'),
        ('vsanmed', fnp, lambda r: r[:8] + ['0.26'] + r[9:], True, 'vsanmed_jy / vsanity_x'),
        ('beam', gpp, lambda r: r[:4] + ['0.111'] + r[5:] if r[2] == 'beam' else r, True, 'the beam row'),
        ('vsanity', gpp, lambda r: r[:4] + ['0.26'] + r[5:] if r[2] == 'v_sanity' else r, True, 'the v_sanity row'),
        ('pulsar', tpp, lambda r: r[:8] + ['1'] + r[9:], True, 'table_pulsar_decisions.csv'),
        ('datadecisions', ddp, lambda r: r[:2] + ['2021-01-12'] + r[3:], False, 'the datadecisions rows'),
        ('rowtag', ddp, lambda r: r[:3] + [TAG], False, 'row tag(s)'),
        ('reproduction', RR.REPRODUCTION_RECORD, lambda d: d.update(population_drops_excluded=True), True, 'reproduction.json'),
        ('excluded_now', RR.REPRODUCTION_RECORD, lambda d: d['beam'].update(excluded_now=[]), True, 'nights excluded now of the'),
        ('xframes', RR.REPRODUCTION_RECORD, lambda d: d['excluded_now_with_rows'].update(frames=[NIGHTS[0]]), True,
         'the frames of nights excluded now'),
        ('fn_stokes', fnp, lambda r: r[:2] + ['I'] + r[3:] if r[3] == NIGHTS[0] else r, True, 'distinct nights of V'),
        ('rules', RR.RULES_RECORD, lambda d: d.update(version='b02-3c'), True, 'adopted at rules version'),
        ('rules_other', RR.RULES_RECORD, lambda d: d.update(rules='once-in-search', version='b02-3d'), True, 'not adopted at'),
    ]
    assert fc[4] == 'noise_jy' and fc[6] == 'population' and fc[7] == 'tblnoise_jy' and fc[8] == 'vsanmed_jy'
    ok, why = content('adoption', write_overlay(fx, os.path.join(S['W'], 'tampered', 'none'), files), cell_dir=fx['cd'])
    assert ok, why
    for tag, rel, fn, header, needle in cases:
        ov = _tampered(fx, tag, rel, fn, header)
        ok, why = content('adoption', ov, cell_dir=fx['cd'])
        assert not ok and needle in why and 'overlay:' not in why, (tag, why)
    for tag, fn, needle in (('named', lambda d: d.update(overlay='/elsewhere/' + fx['name']), 'names the overlay'),
                            ('nights', lambda d: d['adopted_nights']['V'].pop(), 'adopted nights'),
                            ('stokes', lambda d: d.update(adopted_nights={'I': d['adopted_nights']['V']}),
                             "(one Stokes, the attempt's)")):
        ov = write_overlay(fx, os.path.join(S['W'], 'tampered', tag))
        p = os.path.join(ov, RR.ADOPTION_RECORD)
        d = json.load(open(p))
        fn(d)
        with open(p, 'w') as fh:
            json.dump(d, fh)
        ok, why = content('adoption', ov, cell_dir=fx['cd'])
        assert not ok and needle in why, (tag, why)
    ov = _tampered(fx, 'missing', gpp, None)
    ok, why = content('adoption', ov, cell_dir=fx['cd'])
    assert not ok and 'missing' in why and GP.FILE in why, why
    fi = make('ct_vrow_i', st='I')                         # a v_sanity row in a Stokes I overlay
    ov = write_overlay(fi, os.path.join(S['W'], 'tampered', 'vrow_i'))
    with open(os.path.join(ov, gpp), newline='') as fh:
        rr = list(csv.reader(fh))
    assert len(rr) == 2 and rr[1][2] == 'beam', rr
    with open(os.path.join(ov, gpp), 'w', newline='') as fh:
        csv.writer(fh).writerows(rr + [rr[1][:2] + ['v_sanity'] + rr[1][3:]])
    _resha(ov)
    ok, why = content('adoption', ov, cell_dir=fi['cd'])
    assert not ok and 'a v_sanity row in a Stokes I overlay' in why, why
    ok, why = content('adoption', write_overlay(fx, os.path.join(S['W'], 'tampered', 'nocell')), cell_dir=fx['cd'] + '_gone')
    assert not ok and 'are not readable here' in why, why
    ov = write_overlay(fx, os.path.join(S['W'], 'tampered', 'extra'))
    with open(os.path.join(ov, 'notes.txt'), 'w') as fh:
        fh.write('x')
    _resha(ov)
    ok, why = content('adoption', ov, cell_dir=fx['cd'])
    assert not ok and 'overlay files not allowed' in why, why
    ov = write_overlay(fx, os.path.join(S['W'], 'tampered', 'unsha'))     # a file changed after adoption.json recorded it
    _edit_rows(os.path.join(ov, fnp), lambda r: r)
    with open(os.path.join(ov, fnp), 'a') as fh:
        fh.write('\n')
    ok, why = content('adoption', ov, cell_dir=fx['cd'])
    assert not ok and 'overlay:' in why, why
    ov = write_overlay(fx, os.path.join(S['W'], 'tampered', 'archive'))   # the archive changed after the adoption
    with open(os.path.join(fx['rd'], 'refusals', f'{CELL}_wbmember_excluded.csv'), 'w') as fh:
        fh.write(f'{LST},{SCOPE},2021-01-15,V,x,y,{STAG}\n')
    ok, why = content('adoption', ov, cell_dir=fx['cd'])
    assert not ok and 'archive:' in why, why
    # the archive's own records, recomputed (each also an archive mismatch): a table verdict, a V noise-rule row
    for tag, rel, fn, needle in (
            ('str', 'search_table_record.csv', lambda r: r[:9] + [str(1 - int(r[9]))] + r[10:] if r[3] == NIGHTS[1] and r[6] == '2'
             else r, 'table verdicts not given again'),
            ('sanv', os.path.join('refusals', f'{CELL}_sanity_V_excluded.csv'), lambda r: r[:4] + ['260.0'] + r[5:],
             'does not reproduce the sanity_V'),
            ('str_rms', 'search_table_record.csv', lambda r: r[:11] + [repr(float(r[11]) + 1e-4)] + r[12:] if r[3] == NIGHTS[1]
             else r, 'frame_rms_jy not the frame\'s IMGRMS'),
            ('beamrow', os.path.join('refusals', f'{CELL}_beam_excluded.csv'), lambda r: r[:3] + ['9.99'] + r[4:],
             'the beam reconstruction refuses')):
        fa = make(f'ct_arch_{tag}')
        ov = write_overlay(fa, os.path.join(S['W'], 'tampered', f'arch_{tag}'))
        _edit_rows(os.path.join(fa['rd'], rel), fn, header=tag.startswith('str'))
        ok, why = content('adoption', ov, cell_dir=fa['cd'])
        assert not ok and needle in why and 'archive:' in why, (tag, why)
    # the frames, recomputed: a frame's IMGRMS no longer the overlay's (the archived frame rewritten)
    fx2 = make('ct_frame')
    ov = write_overlay(fx2, os.path.join(S['W'], 'tampered', 'frame'))
    from astropy.io import fits
    fits.writeto(T.frame_path(fx2['att'], LABEL, LST, SCOPE, NIGHTS[2], 'V'), np.zeros((8, 8), np.float32),
                 _wcs_header(NIGHTS[2], 0.2201), overwrite=True)
    ok, why = content('adoption', ov, cell_dir=fx2['cd'])
    assert not ok and 'noise_jy != the frame\'s IMGRMS' in why, why


# ---- 4. the table comparison within the position's rounding --------------------------------------------------------------
def test_table_comparison_within_the_recorded_position_rounding_only():
    class Fine:
        @staticmethod
        def removals(stokes, band, parents, frame_rms_jy, beam_deg, ra, dec, elev=None, phase_centre=None, **kw):
            return np.ones(len(ra), bool), [f'sep {(a - 157.123444) * 1e6:.0f}' for a in ra]
    row = dict(lst=LST, scope=SCOPE, stokes='V', date=NIGHTS[0], ra='157.12345', dec='37.20000', verdict='1',
               frame_rms_jy='0.2', beam_deg='0.39')
    within = []
    assert AD.table_verdict_misses([dict(row, note='sep 6')], LST, SCOPE, FakeG, Fine, within=within) == [] and not within
    assert AD.table_verdict_misses([dict(row, note='sep 11')], LST, SCOPE, FakeG, Fine, within=within) == [] \
        and len(within) == 1                                # +5e-6 deg: inside the rounding cell's edge
    miss = AD.table_verdict_misses([dict(row, note='sep 21')], LST, SCOPE, FakeG, Fine)
    assert len(miss) == 1, miss                              # +1.5e-5 deg: outside it
    miss = AD.table_verdict_misses([dict(row, note='sep 6', verdict='0')], LST, SCOPE, FakeG, Fine)
    assert len(miss) == 1, miss                              # the verdict never within anything


# ---- 5. the stage -------------------------------------------------------------------------------------------------------------
def search_parser():
    import importlib
    from exopipe.phase3 import cli
    mod = importlib.import_module('exopipe.phase3.steps.search')
    sp = argparse.ArgumentParser(prog='exopipe3 search')
    mod.add_arguments(sp)
    cli._common(sp, mod)
    return sp


def parsed(argv):
    return search_parser().parse_args(argv)


def key_of(name, argv):
    """The allowance key cli.main gives `exopipe3 <name> <argv>` among the one-time keys (cli._backfill_key), parsed by the
    search step's parser."""
    from exopipe.phase3 import cli
    sp = search_parser()
    return cli._backfill_key(name, sp, sp.parse_args(argv))


def stage(fx, case, write=False, commit='0123abcd', extra=(), run_reconstruct=None, dry_run=False, resolve=None, what='adopt'):
    """deep_step.run of `search --tier deep --stages <what> --cells CELL --stokes <S>` (cli.main's allowance key set as it sets
    it) on the fixture: (return code or the Refusal, the run, its out)."""
    from exopipe.phase3 import cli
    out = os.path.join(S['W'], case, 'out')
    argv = (['--tier', 'deep', '--stages', what, '--cells', CELL, '--stokes', fx['st'], '--out', out, '--cores', 'none']
            + (['--adopt-write'] if write else []) + list(extra))
    args = parsed(argv)
    cli._set_allow_key(CFG, key_of('search', argv))
    run = record.Run('search', ['test'], out, CFG, dry_run=dry_run)
    run.commit = commit
    real = (DS.resolve_published, DS.roots_table, AD.reconstruct)
    DS.resolve_published = resolve or (lambda cell, st, o: fx['att'] if (cell, st) == (CELL, fx['st']) else None)
    DS.roots_table = lambda *a, **k: {CELL: os.path.dirname(fx['cd'])}
    if run_reconstruct:
        AD.reconstruct = run_reconstruct
    try:
        try:
            rc = DS.run(args, run)
        except Refusal as e:
            rc = e
    finally:
        DS.resolve_published, DS.roots_table, AD.reconstruct = real
        cli._set_allow_key(CFG, None)
    return rc, run, out


def _unit(run):
    assert len(run.units) == 1, [u.name for u in run.units]
    return run.units[0]


def _no_tmp(d):
    return not os.path.isdir(d) or not [n for n in os.listdir(d) if '.tmp-' in n]


def test_stage_report_only_writes_the_reconstruction_under_out_and_replaces_an_earlier_report():
    fx = make('st_report')
    for w in (False, True):     # --dry-run: the reconstruction only, nothing written (no output: no-input, as gate_backfill's)
        rc, run, out = stage(fx, f'st_dry_{int(w)}', write=w, dry_run=True)
        u = _unit(run)
        assert rc == 0 and u.status == 'no-input' and u.meta['adopt']['kind'] == 'accepted' \
            and any('dry run' in str(n) for n in u.notes) and not os.path.exists(os.path.join(out, 'adopt')) and not os.path.exists(os.path.join(S['ADOPT'], fx['name'])), \
            (w, rc, u.status, getattr(u, 'reason', ''))
    rc, run, out = stage(fx, 'st_report')
    u = _unit(run)
    dst = os.path.join(out, 'adopt', fx['name'])
    assert rc == 0 and u.status == 'done', (rc, u.status, getattr(u, 'reason', ''))
    files = recon(fx, elev_function=CFG.catalog_conform.DEEP_ELEV_FUNCTION)[0]   # the stage's prefilter floor function (its version key)
    got = {k: open(os.path.join(dst, k), 'rb').read() for k in RR.overlay_files(dst)}
    adj = lambda b: b.replace(b'"code_commit": "0123abcd"', b'"code_commit": "X"')   # the same commit by construction
    assert {k: adj(v) for k, v in got.items()} == {k: adj(v) for k, v in files.items()}, sorted(set(got) ^ set(files))
    assert not os.path.exists(os.path.join(S['ADOPT'], fx['name'])) and _no_tmp(os.path.dirname(dst))
    ino = os.stat(os.path.join(dst, RR.ADOPTION_RECORD)).st_ino
    with open(os.path.join(dst, 'stale.txt'), 'w') as fh:
        fh.write('an earlier report')
    rc, run, out = stage(fx, 'st_report')
    assert rc == 0 and _unit(run).status == 'done' and not os.path.exists(os.path.join(dst, 'stale.txt')), rc
    assert os.stat(os.path.join(dst, RR.ADOPTION_RECORD)).st_ino != ino and _no_tmp(os.path.dirname(dst))
    res = all_content(dst, fx)
    assert all(ok for _c, ok, _d in res), res


def test_a_night_admitted_after_the_attempt_is_set_aside_by_every_caller():
    """gate_population.backfill_attempt tells such a night by its admissions.csv row: the adopt stage, the gate-backfill stage
    and the adoption content test hand it the rows (admitted.nights), and reproduction.json names the night. With an admission
    before the attempt, and with the night alone, the population cannot be told: refused."""
    new, st = '2021-01-20', lambda t: time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t))
    fx = make('adm_since', st='I', v_after_tag=True)          # the attempt tagged now, the new night's product made after it
    open(os.path.join(fx['cd'], 'subtracted', f'{new}_I_sub_{SCOPE}.fits'), 'w').close()
    refused(fx, 'ambiguous-population', new, 'cannot be tested', admitted={new})
    was, area = ADS.nights, dict(AREA)
    try:
        AREA[new] = 0.11
        for t, ok in ((time.time() + 3600, True), (time.time() - 86400, False)):
            ADS.nights = lambda *a, **k: ({new: dict(date=new, utc=st(t))}, {})
            rc, run, out = stage(fx, f'adm_since_adopt_{int(ok)}')
            u = _unit(run)
            dst = os.path.join(out, 'adopt', fx['name'])
            if ok:
                assert rc == 0 and u.status == 'done', (rc, u.status, getattr(u, 'reason', ''))
                with open(os.path.join(dst, RR.REPRODUCTION_RECORD)) as fh:
                    b = json.load(fh)['backfill']
                assert b['admitted_never_searched'] == [new] and b['admitted_reading'] == 'either (the same row)', b
                done = dst
            else:
                assert u.status == 'refused' and u.meta['adopt']['kind'] == 'ambiguous-population' and new in u.reason, \
                    (rc, u.status, getattr(u, 'reason', ''))
            res = dict((c, (k, d)) for c, k, d in all_content(done, fx))
            assert res['adoption'][0] is ok and (ok or new in res['adoption'][1]), (ok, res)
            rc, run, out = stage(fx, f'adm_since_backfill_{int(ok)}', what='gate-backfill')
            u = _unit(run)
            assert u.status == ('done' if ok else 'refused') and (ok or new in u.reason) \
                and u.meta['gate_backfill'].get('admitted_never_searched', []) == ([new] if ok else []), (ok, u.status, u.meta)
    finally:
        ADS.nights = was
        AREA.clear()
        AREA.update(area)


def test_stage_refused_reconstruction_or_content_test_writes_nothing():
    fx = make('st_refused')
    _edit_rows(os.path.join(fx['rd'], 'refusals', f'{CELL}_sanity_V_excluded.csv'),
               lambda r: r[:4] + ['260.0'] + r[5:], header=False)
    rc, run, out = stage(fx, 'st_refused')
    u = _unit(run)
    assert rc == 2 and u.status == 'refused' and u.meta['adopt']['kind'] == 'v-noise-rule', (rc, u.status, u.meta)
    assert not os.path.exists(os.path.join(out, 'adopt', fx['name'])) and _no_tmp(os.path.join(out, 'adopt'))
    fx = make('st_content')
    real = AD.reconstruct

    def corrupt(*a, **k):
        files, rep = real(*a, **k)
        rel = os.path.join('transients', f'Run_{LABEL}', RR.FRAME_NOISE)
        files[rel] = files[rel].replace(repr(RMS['V'][NIGHTS[0]]).encode(), b'0.5', 1)
        return files, rep
    rc, run, out = stage(fx, 'st_content', run_reconstruct=corrupt)
    u = _unit(run)
    assert rc == 2 and u.status == 'refused' and '[content-test]' in str(getattr(u, 'reason', '') or u.meta), \
        (rc, u.status, getattr(u, 'reason', ''))
    assert not os.path.exists(os.path.join(out, 'adopt', fx['name'])) and _no_tmp(os.path.join(out, 'adopt'))


def test_stage_write_needs_the_entered_key_a_clean_tree_no_override_and_writes_once():
    fx = make('st_write')
    dst = os.path.join(S['ADOPT'], fx['name'])
    rc, run, _o = stage(fx, 'st_write_nokey', write=True, extra=['--parity'])   # a parity run carries no key
    assert isinstance(rc, Refusal) and 'need the allowance key' in str(rc) and not os.path.exists(dst), rc
    rc, run, _o = stage(fx, 'st_write_notentered', write=True)     # the key, entered for the committed ADOPT_ROOT only: not this root
    assert isinstance(rc, Refusal) and "'search:deep:adopt'" in str(rc) and not os.path.exists(dst), rc
    allowed = CFG.paths.PRODUCTION_WRITES_ALLOWED
    CFG.paths.PRODUCTION_WRITES_ALLOWED = dict(allowed, **{AD.ALLOW_KEY: (S['ADOPT'],)})
    try:
        rc, run, _o = stage(fx, 'st_write_dirty', write=True, commit='0123abcd-dirty')
        assert isinstance(rc, Refusal) and 'dirty or unknown tree' in str(rc) and not os.path.exists(dst), rc
        ovr = CFG.overrides
        CFG.overrides = list(ovr) + [('search_detect.SANITY_X', 3.5, 'test')]
        try:
            rc, run, _o = stage(fx, 'st_write_override', write=True)
        finally:
            CFG.overrides = ovr
        assert isinstance(rc, Refusal) and 'overridden' in str(rc) and not os.path.exists(dst), rc
        real_dev = DS.comparison_deviations
        DS.comparison_deviations = lambda: ['search_detect.BEAM_GATE_ON=False']
        try:
            rc, run, _o = stage(fx, 'st_write_comparison', write=True)
        finally:
            DS.comparison_deviations = real_dev
        assert isinstance(rc, Refusal) and 'COMPARISON key(s) off' in str(rc) and not os.path.exists(dst), rc
        rc, run, _o = stage(fx, 'st_write_ok', write=True)
        assert rc == 0 and _unit(run).status == 'done' and os.path.isdir(dst) and _no_tmp(S['ADOPT']), rc
        res = all_content(dst, fx)
        assert all(ok for _c, ok, _d in res), res
        assert DS.adopt_overlay(fx['att']) == (dst, None)
        before = tree_sha1(dst)

        def _never(*a, **k):
            raise AssertionError('the reconstruction ran')
        rc, run, _o = stage(fx, 'st_write_again', write=True, run_reconstruct=_never)   # refused before reconstructing
        u = _unit(run)
        assert rc == 2 and u.status == 'refused' and '[written-once]' in str(getattr(u, 'reason', '')) \
            and 'exists - REFUSED' in str(getattr(u, 'reason', '')), (rc, u.status, getattr(u, 'reason', ''))
        assert tree_sha1(dst) == before
        # checked again at the rename: an overlay that appeared, or an allowance withdrawn, during the run
        shutil.rmtree(dst)
        real_rc = AD.reconstruct

        def _then(fn):
            def rc_(*a, **k):
                out_ = real_rc(*a, **k)
                fn()
                return out_
            return rc_
        rc, run, _o = stage(fx, 'st_write_appeared', write=True, run_reconstruct=_then(lambda: os.makedirs(dst)))
        u = _unit(run)
        assert rc == 2 and u.status == 'refused' and 'appeared during the run' in str(getattr(u, 'reason', '')) \
            and os.listdir(dst) == [] and _no_tmp(S['ADOPT']), (rc, u.status, getattr(u, 'reason', ''))
        os.rmdir(dst)
        keyed = CFG.paths.PRODUCTION_WRITES_ALLOWED

        def _withdraw():
            CFG.paths.PRODUCTION_WRITES_ALLOWED = allowed
        try:
            rc, run, _o = stage(fx, 'st_write_withdrawn', write=True, run_reconstruct=_then(_withdraw))
        finally:
            CFG.paths.PRODUCTION_WRITES_ALLOWED = keyed
        u = _unit(run)
        assert rc == 2 and u.status == 'refused' and '[allowance]' in str(getattr(u, 'reason', '')) \
            and not os.path.lexists(dst) and _no_tmp(S['ADOPT']), (rc, u.status, getattr(u, 'reason', ''))
    finally:
        CFG.paths.PRODUCTION_WRITES_ALLOWED = allowed
        shutil.rmtree(dst, ignore_errors=True)


def test_stage_switches_and_the_cli_key():
    from exopipe.phase3 import cli
    fx = make('st_switch')
    out = os.path.join(S['W'], 'st_switch', 'out')
    for argv, needle in ((['--stages', 'preflight', '--adopt-write'], '--adopt-write is a switch of --stages adopt only'),
                         (['--stages', 'adopt,preflight'], '--stages adopt runs alone')):
        args = parsed(['--tier', 'deep', '--cells', CELL, '--out', out, '--cores', 'none'] + argv)
        try:
            DS.run(args, record.Run('search', ['test'], out, CFG, dry_run=True))
            raise AssertionError(f'{argv}: not refused')
        except Refusal as e:
            assert needle in str(e), (argv, str(e))
    args = parsed(['--tier', 'deep', '--cells', CELL, '--out', out, '--cores', 'none', '--stages', 'adopt', '--nights',
                   NIGHTS[0]])
    try:
        DS.run(args, record.Run('search', ['test'], out, CFG, dry_run=True))
        raise AssertionError('--nights: not refused')
    except Refusal as e:
        assert 'adopts the published attempt of a whole cell' in str(e), str(e)
    base = ['--tier', 'deep', '--cells', CELL, '--out', out]
    assert key_of('search', base + ['--stages', 'adopt', '--adopt-write']) == AD.ALLOW_KEY
    assert key_of('search', base + ['--stages', 'adopt', '--adopt-write', '--stokes', 'I']) == AD.ALLOW_KEY   # a unit selection
    for argv in (base + ['--stages', 'adopt'], base + ['--stages', 'adopt,preflight', '--adopt-write'],
                 ['--tier', 'snapshot', '--cells', CELL, '--out', out, '--stages', 'adopt', '--adopt-write'],
                 base + ['--stages', 'adopt', '--adopt-write', '--parity'],
                 base + ['--stages', 'adopt', '--adopt-write', '--nights', NIGHTS[0]]):
        assert key_of('search', argv) is None, argv
    assert key_of('catalog', base + ['--stages', 'adopt', '--adopt-write']) is None
    # entered by option B step 3, for the committed search_run.ADOPT_ROOT alone (no archived attempt's root)
    assert CFG.paths.PRODUCTION_WRITES_ALLOWED[AD.ALLOW_KEY] == (S['REAL_ADOPT'],) == ('/lustre/gh/main/phase3_collect/p3s5_adopt',), \
        CFG.paths.PRODUCTION_WRITES_ALLOWED[AD.ALLOW_KEY]
    assert not any(r.rstrip('/') in CFG.paths.PRODUCTION_WRITES_ALLOWED[AD.ALLOW_KEY] for r in S['REAL_COLLECT'])
    del fx


def test_pulsar_decisions_follow_the_engines_b02_prefilters():
    """PR 242 review: the engine's two B-02 prefilters run before the table (deep_search.py, I and V alike) - a final below
    the elevation floor at its frame's own mid-time, or on the master's Jupiter track, gets no pulsar decision; the
    reconstruction lists it in reproduction.json pulsar_decisions.prefiltered (reason 'elevation' / 'jupiter-track:<night>');
    the adoption content test recomputes both and fails an overlay whose list differs; a master without weights.csv (no
    track) refuses 'jupiter-track'."""
    fx = make('b02_pre', st='I')
    nfin = sum(1 for r in RR.read_ledger(fx['rd']) if r.get('final') == '1')
    files, rep = recon(fx)
    assert rep['pulsar_decisions']['prefiltered'] == [] and rep['pulsar_decisions']['named'] == 1 \
        and rep['pulsar_decisions']['finals'] == nfin, rep['pulsar_decisions']
    ov_default = write_overlay(fx, os.path.join(S['W'], 'b02_default'), files)
    cc = CFG.catalog_conform
    floor = cc.DEEP_ELEV_FLOOR_DEG
    cc.DEEP_ELEV_FLOOR_DEG = 89.99                      # every final below the floor
    try:
        files, rep = recon(fx)
        pre = rep['pulsar_decisions']['prefiltered']
        assert rep['pulsar_decisions']['named'] == 0 and len(pre) == nfin and {x[3] for x in pre} == {'elevation'} \
            and [PSR_NIGHT, PSR_PIX[0], PSR_PIX[1], 'elevation'] in pre, rep['pulsar_decisions']
        ov = write_overlay(fx, os.path.join(S['W'], 'b02_floor'), files)
        res = all_content(ov, fx)
        assert all(ok for _c, ok, _d in res), res
        ok, why = content('adoption', ov_default, cell_dir=fx['cd'])   # an overlay made without the prefilter
        assert not ok and 'prefiltered' in why and 'table_pulsar_decisions.csv' in why, why
    finally:
        cc.DEEP_ELEV_FLOOR_DEG = floor
    psr = sky(*PSR_PIX)
    real_jt = RR.jupiter_track
    RR.jupiter_track = lambda lst, wp, nights=None, skipped=None: [(psr[0], psr[1], NIGHTS[4])]
    try:
        files, rep = recon(fx)
        pre = rep['pulsar_decisions']['prefiltered']
        assert rep['pulsar_decisions']['named'] == 0 and rep['pulsar_decisions']['jupiter_track_points'] == 1 \
            and [PSR_NIGHT, PSR_PIX[0], PSR_PIX[1], f'jupiter-track:{NIGHTS[4]}'] in pre \
            and {x[3] for x in pre} == {f'jupiter-track:{NIGHTS[4]}'}, rep['pulsar_decisions']
        ov = write_overlay(fx, os.path.join(S['W'], 'b02_jtrack'), files)
        res = all_content(ov, fx)
        assert all(ok for _c, ok, _d in res), res
        ok, why = content('adoption', ov_default, cell_dir=fx['cd'])
        assert not ok and 'prefiltered' in why, why
    finally:
        RR.jupiter_track = real_jt
    os.remove(os.path.join(fx['cd'], 'coadd_final', 'weights.csv'))
    refused(fx, 'jupiter-track', "Jupiter track has no position", 'every night')


def test_a_table_key_below_the_clamp_limit_refuses_the_adoption():
    """removal_rules.TableKeyRefused of the pulsar decisions (a kept final whose formula elevation is below what the lowest
    table band takes, DECISION-20261222-DEEP-BRIGHT-SOURCE-TABLE-BAND-KEY-CLAMPED-LIKE-TENMIN) is a 'table' refusal with its
    words; another RuntimeError stays a 'frames' refusal. The key itself: tests/test_deep_table_key_clamp.py."""
    fx = make('b02_key', st='I')
    real = AD.pulsar_decisions
    try:
        for exc, kind in ((RR.TableKeyRefused, 'table'), (RuntimeError, 'frames')):
            def raises(*a, **k):
                raise exc('1 row(s) below the limit')
            AD.pulsar_decisions = raises
            refused(fx, kind, '1 row(s) below the limit')
    finally:
        AD.pulsar_decisions = real


def test_the_prefilter_records_its_elevation_function():
    """The exact-elevation design 2026-12-19, section 3: the elevation prefilter of the pulsar decisions is version-keyed. A
    reconstruction under 'exact-altaz' (catalog_conform.DEEP_ELEV_FUNCTION, the adopt stage's) prefilters on the exact
    elevation at the frame mid-time and records reproduction.json pulsar_decisions.elevation 'exact-altaz'; one under
    'formula' (every overlay written before 2026-12-19) records no key. The adoption content test re-tests each overlay with
    ITS recorded function, so both pass: with the floor set between the pulsar final's two elevations, the two overlays
    prefilter it differently."""
    fx = make('b02_ver', st='I')
    psr = sky(*PSR_PIX)
    ft = (f'{PSR_NIGHT}T09:00:00', f'{PSR_NIGHT}T10:00:00')             # the fixture frame's DATE-OBS / DATE-END
    el = {fn: RR.deep_elevation(LST, psr[0], psr[1], epoch='frame-mid', frame_time=ft, function=fn)[0]
          for fn in ('formula', 'exact-altaz')}
    assert abs(el['formula'] - el['exact-altaz']) > 0.01, el
    cc = CFG.catalog_conform
    floor = cc.DEEP_ELEV_FLOOR_DEG
    cc.DEEP_ELEV_FLOOR_DEG = (el['formula'] + el['exact-altaz']) / 2.0       # the pulsar final: one function below, one above
    try:
        got = {}
        for fn in ('formula', 'exact-altaz'):
            files, rep = recon(fx, elev_function=fn)
            pd = rep['pulsar_decisions']
            below = el[fn] < cc.DEEP_ELEV_FLOOR_DEG
            assert ([PSR_NIGHT, PSR_PIX[0], PSR_PIX[1], 'elevation'] in pd['prefiltered']) == below, (fn, el, pd)
            assert pd['named'] == (0 if below else 1), (fn, pd)
            assert pd.get('elevation') == (None if fn == 'formula' else fn), (fn, pd)
            rec = json.loads(files[RR.REPRODUCTION_RECORD].decode())['pulsar_decisions']
            assert rec.get('elevation') == pd.get('elevation'), rec
            assert rec.get('table_clamp_min_deg') == (None if fn == 'formula' else cc.DEEP_TABLE_CLAMP_MIN_DEG), (fn, rec)
            ov = write_overlay(fx, os.path.join(S['W'], 'b02_ver_' + fn), files)
            res = all_content(ov, fx)
            assert all(ok for _c, ok, _d in res), (fn, res)
            got[fn] = below
        assert got['formula'] != got['exact-altaz'], got
    finally:
        cc.DEEP_ELEV_FLOOR_DEG = floor


def test_a_write_adopts_the_production_registers_attempt_only():
    """PR 242 review: a report resolves this --out's register first; --adopt-write resolves from the production register only
    (resolve_published(out=None)) and refuses an attempt outside search_run.COLLECT_ROOTS (a link into them counts by its
    target) before reconstructing."""
    sr, pa = CFG.search_run, CFG.paths
    keep = (pa.OPS_ROOT, sr.REGISTER, sr.COLLECT_ROOTS, sr.COLLECT_LABEL)
    base = os.path.join(S['W'], 'resolve')
    out, ops, coll = (os.path.join(base, x) for x in ('out', 'ops', 'collect'))
    scratch = os.path.join(out, 'attempts', f'{CELL}_V_{TAG}')
    prod = os.path.join(coll, 'lbl_collect_lwacalim07', 'attempts', f'{CELL}_V_{OLD_TAG}')
    link = os.path.join(coll, 'lbl_collect_lwacalim07', 'attempts', f'{CELL}_V_{STAG}')
    for d in (scratch, prod):
        os.makedirs(d)
    os.symlink(scratch, link)
    _csv(os.path.join(out, 'published_V.csv'), None, [[CELL, 'lwacalim07', TAG]])
    _csv(os.path.join(ops, 'reg', 'published_V.csv'), None, [[CELL, 'lwacalim07', OLD_TAG]])
    try:
        pa.OPS_ROOT, sr.REGISTER, sr.COLLECT_ROOTS, sr.COLLECT_LABEL = ops, 'reg/published_{stokes}.csv', (coll,), 'lbl'
        assert DS.resolve_published(CELL, 'V', out) == scratch
        assert DS.resolve_published(CELL, 'V', None) == prod
        assert DS.production_attempt(prod) and not DS.production_attempt(scratch) and not DS.production_attempt(link)
    finally:
        pa.OPS_ROOT, sr.REGISTER, sr.COLLECT_ROOTS, sr.COLLECT_LABEL = keep
    fx = make('st_write_register')
    dst = os.path.join(S['ADOPT'], fx['name'])
    seen = []

    def res(cell, st, o):
        seen.append(o)
        return fx['att'] if (cell, st) == (CELL, fx['st']) else None

    def _never(*a, **k):
        raise AssertionError('the reconstruction ran')
    allowed = pa.PRODUCTION_WRITES_ALLOWED
    pa.PRODUCTION_WRITES_ALLOWED = dict(allowed, **{AD.ALLOW_KEY: (S['ADOPT'],)})
    try:
        rc, run, o = stage(fx, 'st_register_report', resolve=res)
        assert rc == 0 and seen == [o], (rc, seen, o)
        del seen[:]
        sr.COLLECT_ROOTS = (os.path.join(S['W'], 'elsewhere'),)
        rc, run, _o = stage(fx, 'st_register_write', write=True, resolve=res, run_reconstruct=_never)
        u = _unit(run)
        assert seen == [None] and rc == 2 and u.status == 'refused' and '[allowance]' in str(getattr(u, 'reason', '')) \
            and 'COLLECT_ROOTS' in str(getattr(u, 'reason', '')) and not os.path.lexists(dst), (seen, rc, getattr(u, 'reason', ''))
    finally:
        pa.PRODUCTION_WRITES_ALLOWED = allowed
        sr.COLLECT_ROOTS = keep[2]
        shutil.rmtree(dst, ignore_errors=True)


def test_the_adoption_content_test_checks_the_admission_on_every_image_row():
    """PR 242 review (MINOR 2): the adoption content test recomputes the stage's three admission refusals over the archive -
    an image-ledger row of a night without a frame (a skipped night's too), a refused night's image-ledger row counting
    candidates, a gate-ledger row of a night not searched; each archive change, made after the overlay, fails it by name."""
    def _edit(path, fn):
        with open(path, newline='') as fh:
            rd = list(csv.DictReader(fh))
            cols = list(rd[0].keys())
        rd = fn(rd)
        with open(path, 'w', newline='') as fh:
            w = csv.DictWriter(fh, cols, lineterminator='\n')
            w.writeheader()
            w.writerows(rd)

    def _set(d_, **kv):
        return lambda rows_: [dict(r, **kv) if r['date'] == d_ else r for r in rows_]
    cases = (('adm_nz', 'v_deep_images.csv', _set(SKIPV, n_final='1'), f"counts candidates ['{SKIPV}']"),
             ('adm_nofr', 'v_deep_images.csv', lambda rows_: rows_ + [dict(rows_[-1], date='2021-01-12')],
              "without an archived frame ['2021-01-12']"),
             ('adm_lnofr', 'v_deep_ledger.csv', lambda rows_: rows_ + [dict(rows_[0], date=SKIPV)],
              f"not searched ['{SKIPV}']"))
    for case, fname, fn, needle in cases:
        fx = make(case)                                          # Stokes V: SKIPV refused by the V noise rule
        ov = write_overlay(fx, os.path.join(S['W'], case + '_ov'))
        ok, why = content('adoption', ov, cell_dir=fx['cd'])
        assert ok, why
        _edit(os.path.join(fx['rd'], fname), fn)
        ok, why = content('adoption', ov, cell_dir=fx['cd'])
        assert not ok and 'admission: ' in why and needle in why, (case, why)


TESTS = [test_accepted_overlay_holds_the_design_files_and_passes_every_content_test, test_record_refusals,
         test_frames_refusals, test_admission_refusals, test_skipped_nights_are_this_stokes_under_the_newest_search_tag,
         test_a_night_removed_before_the_beam_gate_is_out_of_its_population,
         test_datadecisions_rows_of_an_archive_without_refusal_rows_carry_its_directory_tag,
         test_v_products_pinned_and_a_night_without_one_is_no_survivor_frame, test_backfill_refusals_keep_their_kind,
         test_population_thinned_refusals, test_v_noise_rule_table_and_archive_refusals,
         test_every_kind_of_the_reconstruction_is_exercised, test_the_adoption_content_test_recomputes_each_comparison,
         test_table_comparison_within_the_recorded_position_rounding_only,
         test_stage_report_only_writes_the_reconstruction_under_out_and_replaces_an_earlier_report,
         test_a_night_admitted_after_the_attempt_is_set_aside_by_every_caller,
         test_stage_refused_reconstruction_or_content_test_writes_nothing,
         test_stage_write_needs_the_entered_key_a_clean_tree_no_override_and_writes_once, test_stage_switches_and_the_cli_key,
         test_pulsar_decisions_follow_the_engines_b02_prefilters, test_a_table_key_below_the_clamp_limit_refuses_the_adoption,
         test_the_prefilter_records_its_elevation_function,
         test_a_write_adopts_the_production_registers_attempt_only,
         test_the_adoption_content_test_checks_the_admission_on_every_image_row]


class _Excl:
    def is_excluded(self, lst, scope, d):
        return lst == LST and scope == SCOPE and d in S['EXCL']


def main():
    want = set(sys.argv[1:])
    run = [t for t in TESTS if not want or t.__name__ in want]
    W = tempfile.mkdtemp(prefix='exopipe3_deep_adopt_stage_', dir=os.environ.get('EXOPIPE3_TEST_SCRATCH') or None)
    S.update(W=W, ADOPT=os.path.join(W, 'adopt'), EXCL={BEAMREF})
    os.makedirs(S['ADOPT'])
    real = (exclusions.load, WBA.beam_area, AD.table_inputs, ADS.nights)
    exclusions.load = lambda *a, **k: _Excl()
    WBA.beam_area = lambda cd, scope, lst, d: AREA.get(d)
    AD.table_inputs = lambda: (FakeG, FakePCT)
    ADS.nights = lambda *a, **k: ({}, {})
    import warnings
    from astropy.wcs import FITSFixedWarning
    warnings.simplefilter('ignore', FITSFixedWarning)     # the fixture frames' DATE-OBS / DATE-END, completed by astropy
    failed = 0
    real_roots = CFG.search_run.COLLECT_ROOTS
    S.update(REAL_ADOPT=CFG.search_run.ADOPT_ROOT, REAL_COLLECT=tuple(real_roots))
    try:
        CFG.authorize(out=W)
        CFG.set('search_run.ADOPT_ROOT', S['ADOPT'])
        CFG.search_run.COLLECT_ROOTS = (W,)             # the fixture's published attempts (deep_step.production_attempt)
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
        exclusions.load, WBA.beam_area, AD.table_inputs, ADS.nights = real
        CFG.search_run.COLLECT_ROOTS = real_roots
        CFG.reset()
        shutil.rmtree(W, ignore_errors=True)
    print(f'{len(run) - failed}/{len(run)} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
