#!/usr/bin/env python3
"""The ported 10-s / 1-minute snapshot engine (exopipe/phase3/lib/snapshot_engine/; Gregg 2026-11-11: the faster snapshot code
lands in the refactor): its speed-ups change no product (REVIEW.md item 8).

The acceptance of every speed-up is a PARITY RUN ON REAL HOURS against the pinned production files and the fleet's shipped
products (exopipe_ops/refactor_20261012/plan/STAGE_MAP_20261111.md section 8). These tests are the standing, data-free guard of
the same property on synthetic inputs, so CI catches a change that breaks it:

  1. row medians: _nanmedian_rows equals np.nanmedian(a, axis=1), value for value and dtype for dtype, on NaN-free rows, sparse
     NaNs, all-NaN rows (the first row included: numpy's result dtype depends on it), infinities, signed zeros, ties, odd and
     short rows, float32 and float64;
  2. detect(): every DETECT_THREADS value gives the candidate rows, the per-image noise rows, the admitted flags and the flood
     record of the serial loop, on a cube with sources, a blank frame, a frame without a noise estimate, noise outliers and a
     flooded frame; Stokes I and V;
  3. highpass_blocks(): identical bytes for every DETECT_THREADS value;
  4. admission_table(): identical rows and flags for every DETECT_THREADS value (the night rule is stubbed: no ephemeris here);
  5. the cutout target lists: the default lists are production's three (HWJ, 10 pc, LPT since clv15 6e4febe); a missing
     DEFAULT list refuses (production skipped it: a copy of the engine without the lists wrote the planets only), in _targets()
     and in check_default_lists(), which the searches call before any work;
  6. the wideband accumulation: the per-instant order (P3_SNAP_GROUP_THREADS > 0) gives the cubes, weight sums, member counts
     and member rows of production's loop, bit for bit, for several chunk sizes and thread counts, with screens, NaN regions,
     refused and unmatched frames, a blank frame and a frame on the wrong grid, members with and without a flux factor
     FSAPPLD; with and without a Full group. In both orders a member's weight is 1/(F rms^2) (clv15 1985fc8: the wideband is
     the ruling's sum(w_x x) / sum(w_x F) in frame units, recomputed from the frames), F = 1 without the card, and a factor
     that is not positive and finite refuses; the member-cube reader of the wideband cutout regeneration copies the cube's
     FSAPPLD into every frame header;
  7. write_cutouts(): the same cutout cubes and tables for every DETECT_THREADS value (fixed targets on and off the frame edge);
  8. the frame movies: a subband's binned cube is the same for every P3_SNAP_MOVIE_THREADS value;
  9. the flowed-frame cube writer: the cube and the NaN mask it hands to the compression, the blank flags and the frame count
     are those of the earlier form (frames stacked, then one whole-cube mask) on frames with NaN borders, infinities, an
     all-NaN frame and a mostly-NaN frame (the writer was changed 2026-11-12 to fill one cube frame by frame: memory only);
 10. the cube's dither seed comes from the data: comp_hdu asks for DITHER_SEED_CHECKSUM (any astropy); under astropy >= 5.3
     two writes and two rescales of the same input are identical byte for byte, and rescale's in-place division stores the
     bytes of the earlier form;
 11. cluster only (the clv15 repository present): every ported file's pinned blob is the blob of the pin commit, and the files
     production has changed since the pin are listed in ONE failure that names what to port, together with every cutout
     sample list (clv15 Hot_Warm_Jupiters.csv, 10pc.csv, LPTs.csv) whose sha1 is not the one photometry.SAMPLE_SHA1 pins.
     Without clv15 this prints UNTESTED-PRODUCTION and does not fail;
 12. clv15 0cac4e9 (Gregg 2026-12-11 ruling item 12): planet_position is computed at the frame's own UTC minute (HH:MM:00) and
     cached per (body, minute), for both time formats, so the positions of a cube's frames do not depend on the order a process
     meets them in; two minutes of one 10-minute bucket are two entries;
 13. clv15 dcc2471: the light-curve extract of an excluded cell-band exits 3 before it reads anything or creates its output
     directory (the light-curve module imports unported clv15 modules, so its extract is executed from source with stubs);
 14. clv15 8b4139f (one frame per integration): write refuses a stage holding two frames of one DATE-OBS and leaves no cube,
     verify fails a cube holding one twice, and so does the content test snapshot_cube.
Run: python tests/test_snapshot_engine.py   (or under pytest). On the cluster run it ALSO under the engine's own interpreter
(site PYTHON['py36'], numpy 1.19.2): numpy's result dtype for an all-NaN first row differs between numpy versions, and a row
median with the wrong rule is caught only where the engine actually runs (mutation-checked 2026-11-11: results applied out
of order, a refused frame left admitted, the wrong dtype rule - each fails here).
"""
import hashlib
import importlib
import os
import subprocess
import sys
import tempfile
import warnings

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(REPO, 'exopipe', 'phase3', 'lib', 'snapshot_engine')
sys.path.insert(0, REPO)

_IMPORT_ERROR = None
try:
    import numpy as np
    sys.path.insert(0, ENGINE)                 # the engine files are scripts that import each other by name, as in clv15
    import phase3_snapshot_search as SS
    import phase3_snapshot_cutouts as SC
    import phase3_snapshot_group_search as GS
    import phase3_snapshot_cube as CU
    from exopipe.phase3.lib import snapshot_engine as PIN
except Exception as e:                                    # pragma: no cover
    _IMPORT_ERROR = f'{e.__class__.__name__}: {e}'


def _nanmedian_rows():
    """The function from the light-curve module, without importing the module (it imports two unported clv15 modules)."""
    src = open(os.path.join(ENGINE, 'phase3_snapshot_lightcurves.py')).read()
    start, end = src.index('def _nanmedian_rows_fast(a):'), src.index('\ndef git_hash')
    ns = {'np': np}
    exec(src[start:end], ns)
    assert ns['_fast_median_ok']() is True, f'the fast row median is switched off under numpy {np.__version__} (its probe differs)'
    return ns['_nanmedian_rows']


def _same(x, y):
    return x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()


def test_row_medians_equal_numpy():
    f = _nanmedian_rows()
    rng = np.random.RandomState(7)
    k = 1656                                             # the engine's stamp: 41 x 41 minus the central 5 x 5
    cases = []
    for dt in (np.float32, np.float64):
        a = rng.standard_normal((400, k)).astype(dt)
        cases.append(('no NaN', a))
        b = a.copy(); b[rng.rand(*b.shape) < 0.001] = np.nan
        cases.append(('sparse NaN', b))
        c = a.copy(); c[5] = np.nan; c[17, :800] = np.nan; c[30, 1:] = np.nan; c[31, :-1] = np.nan
        cases.append(('all-NaN row inside; odd and even counts', c))
        d = a.copy(); d[0] = np.nan; d[9, ::2] = np.nan
        cases.append(('first row all NaN', d))
        e = a.copy(); e[:, :] = np.nan
        cases.append(('everything NaN', e))
        g = a.copy(); g[3, 10] = np.inf; g[4, 11] = -np.inf; g[6, :3] = -0.0; g[7] = 0.0; g[8, :828] = -0.0; g[8, 828:] = 0.0
        cases.append(('infinities and signed zeros', g))
        cases.append(('ties', np.round(a * 3).astype(dt)))
        cases.append(('odd row length', a[:, :1655].copy()))
        m = a[:, :599].copy(); m[2, 5] = np.nan
        cases.append(('short rows (numpy small path)', m))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            med = np.nanmedian(d, axis=1)
        cases.append(('deviations from a first-row-NaN median', np.abs(d - med[:, None])))
    bad = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for name, a in cases:
            if not _same(np.nanmedian(a, axis=1), f(a)):
                bad.append(f'{name} ({a.dtype})')
    assert not bad, f'_nanmedian_rows differs from np.nanmedian on: {bad}'


def _cube(stokes):
    """A small cube with what detect() branches on: point sources, a blank (non-admitted) frame, an all-NaN frame (no noise
    estimate), two noisy frames (noise outliers), one frame full of sources (flood) and NaN borders."""
    rng = np.random.RandomState(11 if stokes == 'I' else 12)
    nt, ny, nx = 48, 160, 160
    cube = rng.standard_normal((nt, ny, nx)).astype(np.float32)
    cube[:, :6, :] = np.nan; cube[:, :, -6:] = np.nan
    for t, y, x, amp in ((3, 40, 50, 9.0), (3, 90, 120, -8.0), (10, 70, 70, 12.0), (11, 70, 71, 11.0), (30, 100, 30, 7.5)):
        cube[t, y - 1:y + 2, x - 1:x + 2] += np.float32(amp)
    cube[20] = np.nan                                     # no noise estimate
    cube[25] *= np.float32(6.0); cube[26] *= np.float32(5.0)      # noise outliers
    ys, xs = np.mgrid[20:140:8, 20:140:8]
    cube[40, ys, xs] += np.float32(15.0)                  # flood
    admitted = np.ones(nt, dtype=bool); admitted[7] = False
    meta = [{'ts': '20241219_06%02d%02d' % (t // 6, (t % 6) * 10), 'date_obs': '2024-12-19T06:%02d:%02d.0' % (t // 6, (t % 6) * 10)}
            for t in range(nt)]
    stats = admitted.copy(); stats[20] = False             # the engine keeps blank frames out of the hour median (stats_ok)
    model = SS.chunked_median(cube[stats])
    mask = np.ones((ny, nx), dtype=bool); mask[:10] = False
    masks = [mask, mask.copy()]
    bin_of = np.array([0] * (nt // 2) + [1] * (nt - nt // 2))
    return cube, model, admitted, meta, masks, bin_of


def _detect(threads, stokes):
    SS.DETECT_THREADS = threads
    try:
        cube, model, admitted, meta, masks, bin_of = _cube(stokes)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            cands, rows, adm, info = SS.detect(cube, model, admitted, meta, 5.0, stokes, masks, bin_of, flood_min_abs=20)
        return repr(cands), repr([list(r.items()) for r in rows]), adm.tobytes(), repr(sorted(info.items()))
    finally:
        SS.DETECT_THREADS = 1


def test_detect_is_the_serial_loop_for_every_thread_count():
    for stokes in ('I', 'V'):
        ref = _detect(1, stokes)
        assert 'no-noise-estimate' in ref[1] and 'noise-outlier' in ref[1] and "'flood'" in ref[1] and "'admission'" in ref[1], \
            f'the synthetic cube no longer exercises every refusal ({stokes})'
        assert len(ref[0]) > 100, 'no candidates in the synthetic cube'
        for n in (2, 3, 8):
            got = _detect(n, stokes)
            for what, a, b in zip(('candidates', 'noise rows', 'admitted', 'flood record'), ref, got):
                assert a == b, f'detect() with DETECT_THREADS={n} differs from the serial loop in {what} (Stokes {stokes})'


def test_highpass_is_identical_for_every_thread_count():
    rng = np.random.RandomState(3)
    blocks = rng.standard_normal((9, 200, 200)).astype(np.float32)
    blocks[:, :15, :] = np.nan; blocks[4] = np.nan; blocks[6, 50:60, 50:60] = np.nan
    SS.DETECT_THREADS = 1
    ref = SS.highpass_blocks(blocks)
    try:
        for n in (2, 4):
            SS.DETECT_THREADS = n
            assert ref.tobytes() == SS.highpass_blocks(blocks).tobytes(), f'highpass_blocks differs with DETECT_THREADS={n}'
    finally:
        SS.DETECT_THREADS = 1


def test_admission_is_identical_for_every_thread_count():
    rng = np.random.RandomState(5)
    v = rng.standard_normal((30, 120, 120)).astype(np.float32)
    v[4] *= np.float32(8.0); v[9] = np.nan
    meta = [{'ts': '20241219_0600%02d' % t, 'date_obs': '', 'bmaj': 0.4 + (0.5 if t == 12 else 0.0), 'bmin': 0.3} for t in range(30)]
    keep = SS.night_verdict, SS.sun_state
    SS.night_verdict = lambda ts, lst, date, sb: 'sun-up' if ts.endswith('03') else ''      # no ephemeris in a data-free test
    SS.sun_state = lambda ts: (-30.0, 'night', 0.0)
    try:
        out = []
        for n in (1, 2, 6):
            SS.DETECT_THREADS = n
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                rows, adm, vrms = SS.admission_table(v, None, meta, ctx=('04h', '2024-12-19', '18MHz'))
            out.append((repr([list(r.items()) for r in rows]), adm.tobytes(), vrms.tobytes()))
        assert out[0] == out[1] == out[2], 'admission_table differs between DETECT_THREADS values'
        assert "('beam_refused', 1)" in out[0][0] and "'sun-up'" in out[0][0] and "('rms_outlier', 1)" in out[0][0]
    finally:
        SS.night_verdict, SS.sun_state = keep
        SS.DETECT_THREADS = 1


def test_a_missing_default_target_list_refuses():
    keep = SC.SAMPLES_DIR, SC._TARGETS, os.environ.pop('P3_SNAP_CUTOUT_SAMPLES', None)
    with tempfile.TemporaryDirectory() as d:
        try:
            SC.SAMPLES_DIR, SC._TARGETS = d, None
            try:
                SC._targets()
            except RuntimeError as e:
                assert 'REFUSED' in str(e) and 'P3_SNAP_SAMPLES_DIR' in str(e)
            else:
                raise AssertionError('a missing default target list was skipped instead of refused')
            # the default lists are production's three (clv15 6e4febe, 2026-11-18: LPT added)
            assert tuple(SC.SAMPLES) == (('HWJ', 'Hot_Warm_Jupiters.csv'), ('10pc', '10pc.csv'), ('LPT', 'LPTs.csv')), SC.SAMPLES
            for fn in ('Hot_Warm_Jupiters.csv', '10pc.csv'):          # the LPT list still missing: refused, by its name
                with open(os.path.join(d, fn), 'w') as f:
                    f.write('name,ra,dec\nA,10.0,20.0\n')
            SC._TARGETS = None
            try:
                SC._targets()
            except RuntimeError as e:
                assert 'REFUSED' in str(e) and 'LPTs.csv' in str(e) and '(LPT)' in str(e), str(e)
            else:
                raise AssertionError('a missing LPT list was skipped instead of refused')
            with open(os.path.join(d, 'LPTs.csv'), 'w') as f:           # production's LPT columns
                f.write('common_name,ra_current,dec_current\nL,12.0,22.0\n')
            SC._TARGETS = None                                           # all three present: read, no refusal
            assert [(t[0], t[1]) for t in SC._targets()] == [('HWJ', 'A'), ('10pc', 'A'), ('LPT', 'L')], SC._targets()
        finally:
            SC.SAMPLES_DIR, SC._TARGETS = keep[0], keep[1]
            if keep[2] is not None:
                os.environ['P3_SNAP_CUTOUT_SAMPLES'] = keep[2]


# each subband's frame header (k = its index in the world): None (a reader without headers), no FSAPPLD card (a frame-unit
# member: F = 1), or a rescaled cube's factor FSAPPLD = F, as _FlowCubeFrames copies it into every frame header (clv15 1985fc8)
_ACCUM_FS = {0: None, 1: {}, 2: 0.32, 3: 0.79, 4: 1.04, 5: 0.83, 6: 1.21}


def _accum_world(full):
    """Synthetic member frames for accumulate(): two groups on different grids (or one grid and a Full group); the members carry
    the headers of _ACCUM_FS."""
    rng = np.random.RandomState(21)
    nt = 30
    red, green = list(GS.GROUPS['Red']), list(GS.GROUPS['Green'])[:2]
    # frames of 80 px or more: central_rms needs 1,000 finite pixels in the central quarter (smaller frames are all dropped)
    shape_of = {sb: (80, 80) for sb in red}
    shape_of.update({sb: ((80, 80) if full else (96, 96)) for sb in green})
    frames, sb_frames, sb_match, sb_adm, sb_screens, sb_dsec, hdrs = {}, {}, {}, {}, {}, {}, {}
    for k, sb in enumerate(red + green):
        fl = []
        for j in range(nt):
            key = '%s:%d' % (sb, j)
            d = rng.standard_normal(shape_of[sb]).astype(np.float32) * np.float32(1.0 + 0.3 * k)
            d[:3, :] = np.nan
            if (k + j) % 11 == 0:
                d[38:42, 38:42] = np.nan
            frames[key] = d
            fl.append(('20241219_06%02d%02d' % (j // 6, (j % 6) * 10 + k % 3), key))
        frames['%s:%d' % (sb, 4)] = np.full(shape_of[sb], np.nan, np.float32) if k == 1 else frames['%s:%d' % (sb, 4)]   # blank
        if k == 2:
            frames['%s:%d' % (sb, 9)] = rng.standard_normal((12, 12)).astype(np.float32)                                # wrong grid
        sb_frames[sb] = fl
        fs = _ACCUM_FS[k]
        for _, key in fl:
            hdrs[key] = fs if fs is None or isinstance(fs, dict) else {'FSAPPLD': fs}
        m = np.arange(nt)
        m[(np.arange(nt) + k) % 13 == 0] = -1                                    # unmatched instants
        sb_match[sb] = m
        sb_adm[sb] = {} if k == 3 else {ts: (j + k) % 7 != 0 for j, (ts, _) in enumerate(fl)}       # {} = every frame eligible
        sx = (rng.standard_normal(shape_of[sb]) * 0.3).astype(np.float32) if k % 2 else np.zeros(shape_of[sb], np.float32)
        sb_screens[sb] = (sx, np.zeros(shape_of[sb], np.float32))
        sb_dsec[sb] = (np.arange(nt, dtype=float), {key: 'dob-' + key for _, key in fl})
    group_of = {sb: g for g, sbs in GS.GROUPS.items() for sb in sbs}
    grid_of = {'Red': (80, 80), 'Green': (80, 80) if full else (96, 96)}
    if full:
        grid_of['Full'] = (80, 80)
    ref_list = sb_frames[red[0]]
    return dict(nt=nt, frames=frames, hdrs=hdrs, sb_frames=sb_frames, sb_match=sb_match, sb_adm=sb_adm, sb_screens=sb_screens,
                grid_of=grid_of, group_of=group_of, ref_list=ref_list, sb_dsec=sb_dsec, ref_dob=sb_dsec[red[0]][1])


def _accumulate(w, full, per_instant, threads, chunk):
    cubes = {g: np.zeros((w['nt'],) + w['grid_of'][g], dtype=np.float32) for g in w['grid_of']}
    wsums = {g: np.zeros(w['nt'], dtype=np.float64) for g in w['grid_of']}
    nsubs = {g: np.zeros(w['nt'], dtype=int) for g in w['grid_of']}
    keep = GS.read_frame, GS.GROUP_THREADS, GS.log.level
    GS.read_frame = lambda key: (w['frames'][key], w['hdrs'][key])
    GS.GROUP_THREADS = threads
    GS.log.setLevel(100)                                         # the wrong-grid warning is expected
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            rows = GS.accumulate(w['nt'], w['sb_frames'], w['sb_match'], w['sb_adm'], w['sb_screens'], w['grid_of'], w['group_of'],
                                 full, w['ref_list'], w['sb_dsec'], w['ref_dob'], cubes, wsums, nsubs, 8, chunk, 0.0, per_instant)
    finally:
        GS.read_frame, GS.GROUP_THREADS = keep[0], keep[1]
        GS.log.setLevel(keep[2])
    return ([(g, cubes[g].tobytes(), wsums[g].tobytes(), nsubs[g].tobytes()) for g in sorted(cubes)], rows)


def test_wideband_accumulation_per_instant_equals_production_loop():
    for full in (False, True):
        w = _accum_world(full)
        ref = _accumulate(w, full, False, 0, 24)
        counts = np.frombuffer(ref[0][-1][3], dtype=int)             # Red's member count per instant
        assert len(ref[1]) > 100 and counts.min() < counts.max() <= 5, 'the synthetic frames no longer drop members at some instants'
        for chunk in (7, 24, 10 ** 6):
            for threads in (1, 3, 8):
                got = _accumulate(w, full, True, threads, chunk)
                prod = ref if chunk == 24 else _accumulate(w, full, False, 0, chunk)
                assert got[0] == prod[0], f'cubes / weight sums / member counts differ (Full {full}, chunk {chunk}, threads {threads})'
                assert got[1] == prod[1], f'member rows differ or are in another order (Full {full}, chunk {chunk}, threads {threads})'


def test_wideband_weights_on_rescaled_members():
    """clv15 1985fc8 (R-GREGG-20261118-WIDEBAND-WEIGHTS-ON-RESCALED-CUBES-KEEP-RULING): a member whose frame header carries
    FSAPPLD = F (a rescaled cube: pixels y = x / F) is weighted 1/(F rms_y^2), so the wideband (cube / weight sum) is the
    ruling's form sum(w_x x) / sum(w_x F) with x = F y and w_x = 1/rms_x^2, recomputed here from the frames; a member without
    the card or without a header has F = 1 (weight 1/rms^2, as before); a factor that is not positive and finite refuses.
    Both orders (production's loop and the per-instant speed-up)."""
    w = _accum_world(False)
    key_of = {(sb, ts): key for sb, fl in w['sb_frames'].items() for ts, key in fl}
    t_of = {ts: t for t, (ts, _) in enumerate(w['ref_list'])}
    k_of = {sb: k for k, sb in enumerate(w['sb_frames'])}
    for per_instant, threads in ((False, 0), (True, 3)):
        packed, rows = _accumulate(w, False, per_instant, threads, 24)
        arr = {g: (np.frombuffer(c, np.float32).reshape((w['nt'],) + w['grid_of'][g]), np.frombuffer(s, np.float64))
               for g, c, s, _ in packed}
        members, moved = {}, 0
        for g, ref_ts, sb, mts, _, _, wgt in rows:
            key = key_of[(sb, mts)]
            fs = (w['hdrs'][key] or {}).get('FSAPPLD', 1.0)
            dw = GS.dewarp_frame(w['frames'][key], *w['sb_screens'][sb])
            rms_y = GS.central_rms(dw)
            assert abs(wgt * fs * rms_y ** 2 - 1.0) < 1e-12, f'{sb} weight {wgt} is not 1/(F rms^2), F {fs}'
            if fs != 1.0:
                moved += abs(wgt * rms_y ** 2 - 1.0) > 1e-3        # the superseded weight 1/rms_y^2 differs
            else:
                assert wgt == 1.0 / rms_y ** 2, f'{sb} (F = 1) weight changed from 1/rms^2'
            members.setdefault((g, t_of[ref_ts]), []).append((dw, fs))
        assert moved > 50 and {k_of[sb] for _, _, sb, *_ in rows} >= set(_ACCUM_FS), 'the world no longer exercises the factors'
        worst = 0.0
        for (g, t), mem in members.items():
            num, den = np.zeros(w['grid_of'][g], np.float64), 0.0
            for dw, fs in mem:
                x = dw * np.float32(fs)                                # frame units
                wx = 1.0 / GS.central_rms(x) ** 2
                num += np.nan_to_num(x, nan=0.0) * wx
                den += wx * fs
            ref = num / den
            got = arr[g][0][t] / np.float32(arr[g][1][t])
            tol = 64 * np.finfo(np.float32).eps * float(np.max(np.abs(ref)))
            worst = max(worst, float(np.max(np.abs(got - ref))) / tol)
        assert len(members) > 20 and worst < 1, f'the wideband is not the ruling form (worst {worst:.2f} of the float32 tolerance)'
        for bad in (0.0, -0.5, float('nan'), float('inf'), 'abc', None):        # not a positive number: refused by name
            w2 = dict(w, hdrs=dict(w['hdrs']))
            for key in [key for sb, fl in w['sb_frames'].items() if k_of[sb] == 3 for _, key in fl]:
                w2['hdrs'][key] = {'FSAPPLD': bad}
            try:
                _accumulate(w2, False, per_instant, threads, 24)
            except RuntimeError as e:
                sb3 = [sb for sb in w['sb_frames'] if k_of[sb] == 3][0]
                assert 'FSAPPLD %r is not a positive factor - REFUSING' % bad in str(e) and sb3 in str(e), str(e)
            else:
                raise AssertionError(f'FSAPPLD {bad} was accepted (per_instant {per_instant})')


def test_member_cube_reader_carries_the_factor():
    """clv15 1985fc8: the member-cube reader of the wideband cutout regeneration (_FlowCubeFrames) copies the cube's primary
    FSAPPLD into every frame header it returns, so accumulate() weights rescaled members by 1/(F rms^2); a cube without the card
    leaves the frame headers without it (F = 1). Review of PR 151 (refusals only, production overwrote): a frame header that
    already carries the cube's factor is copied as before; one that carries another factor, or one that is not a number,
    refuses naming both values."""
    from astropy.io import fits
    with tempfile.TemporaryDirectory() as d:
        cell = '04h_2024-12-19'
        os.makedirs(os.path.join(d, cell))
        own_of = {'27MHz': 0.32 * (1 + 1e-12), '32MHz': 0.5, '36MHz': 'abc'}      # the frame headers' own FSAPPLD (frame 1)
        for sb, fs in (('18MHz', 0.32), ('23MHz', None), ('27MHz', 0.32), ('32MHz', 0.32), ('36MHz', 0.32)):
            ts = ['20241219_0600%02d' % (10 * i) for i in range(3)]
            hdr = [fits.Card('DATE-OBS', '2024-12-19T06:00:%02d.0' % (10 * i)).image.rstrip() for i in range(3)]
            if sb in own_of:
                hdr[1] += '\n' + fits.Card('FSAPPLD', own_of[sb]).image.rstrip()
            ph = fits.PrimaryHDU()
            if fs is not None:
                ph.header['FSAPPLD'] = fs
            tab = fits.BinTableHDU.from_columns([fits.Column(name='ts', format='20A', array=ts),
                                                 fits.Column(name='header', format='200A', array=hdr)], name='FRAME_TABLE')
            fits.HDUList([ph, fits.ImageHDU(np.zeros((3, 4, 4), np.float32), name='FRAMES'), tab]).writeto(
                os.path.join(d, cell, '%s_%s_I_flowcube.fits' % (cell, sb)))
        src = GS._FlowCubeFrames('04h', '2024-12-19', ['18MHz', '23MHz', '27MHz', '32MHz', '36MHz'], 'I')
        src.root = d
        for sb, theirs in (('32MHz', 0.5), ('36MHz', 'abc')):
            try:
                src.discover('04h', '2024-12-19', sb)
            except RuntimeError as e:
                assert ('REFUSING' in str(e) and '20241219_060010' in str(e) and repr(theirs) in str(e) and '0.32' in str(e)), str(e)
            else:
                raise AssertionError(f'{sb}: a frame header FSAPPLD {theirs!r} against the cube\'s 0.32 was overwritten, not refused')
        for sb, want in (('18MHz', 0.32), ('23MHz', None), ('27MHz', 0.32)):
            keys = [k for _, k in src.discover('04h', '2024-12-19', sb)['I']]
            assert len(keys) == 3, keys
            for k in keys:
                frame, h = src.read(k)
                assert frame.shape == (4, 4) and str(h['DATE-OBS']).startswith('2024-12-19T06:00:')
                assert h.get('FSAPPLD') == want, f'{sb} frame header FSAPPLD {h.get("FSAPPLD")!r}, the cube says {want!r}'


def _cutout_tree(threads, root, lists):
    from astropy.io import fits
    rng = np.random.RandomState(31)
    nt, n = 9, 256
    hdr = fits.Header()
    for k, v in (('NAXIS', 2), ('NAXIS1', n), ('NAXIS2', n), ('CTYPE1', 'RA---SIN'), ('CTYPE2', 'DEC--SIN'), ('CRVAL1', 60.0),
                 ('CRVAL2', 37.24), ('CRPIX1', n / 2 + 0.5), ('CRPIX2', n / 2 + 0.5), ('CDELT1', -0.25), ('CDELT2', 0.25),
                 ('BMAJ', 0.45), ('BMIN', 0.33), ('BPA', 10.0)):
        hdr[k] = v
    cube = rng.standard_normal((nt, n, n)).astype(np.float32); cube[:, :20, :] = np.nan
    model = np.median(cube, axis=0).astype(np.float32)
    meta = [{'ts': '20241219_0600%02d' % (t * 6), 'date_obs': '2024-12-19T06:00:%02d.0' % (t * 6)} for t in range(nt)]
    admitted = np.ones(nt, dtype=bool); admitted[3] = False
    screen = np.zeros((n, n), np.float32)
    keep = os.environ.get('P3_SNAP_CUTOUT_SAMPLES'), SC._TARGETS, SS.DETECT_THREADS, SS.lst_deg_at
    os.environ['P3_SNAP_CUTOUT_SAMPLES'] = 'T=' + lists
    SC._TARGETS, SS.DETECT_THREADS = None, threads
    SS.lst_deg_at = lambda sec: 60.0                               # the field is at the zenith at the cell's mid-time
    try:
        nw = SC.write_cutouts(cube, model, meta, admitted, hdr, screen, screen, '04h', '2024-12-19', '18MHz', 'I',
                              noise_rows=[{'ts': m['ts'], 'global_rms_jyb': '1.0'} for m in meta], root=root)
    finally:
        SC._TARGETS, SS.DETECT_THREADS, SS.lst_deg_at = keep[1], keep[2], keep[3]
        if keep[0] is None:
            os.environ.pop('P3_SNAP_CUTOUT_SAMPLES', None)
        else:
            os.environ['P3_SNAP_CUTOUT_SAMPLES'] = keep[0]
    out = {}
    for d, _, fs in os.walk(root):
        for f in fs:
            with fits.open(os.path.join(d, f), memmap=False) as h:
                cards = [repr(c) for c in h[0].header.cards if c.keyword != 'DATE-CRE']
                out[os.path.relpath(os.path.join(d, f), root)] = (h[0].data.tobytes(), cards, h[1].data.tobytes(), repr(h[1].columns))
    return nw, out


def test_cutouts_are_identical_for_every_thread_count():
    with tempfile.TemporaryDirectory() as d:
        lists = os.path.join(d, 'targets.csv')
        with open(lists, 'w') as f:
            f.write('name,ra,dec\n')
            for i in range(11):                                   # inside the frame, near its edges, and far outside it
                f.write('obj%d,%.3f,%.3f\n' % (i, 60.0 + (i - 5) * 6.5, 37.24 + ((i * 7) % 11 - 5) * 5.0))
            f.write('far,200.0,-40.0\n')
        ref = _cutout_tree(1, os.path.join(d, 'r1'), lists)
        assert ref[0] >= 5 and len(ref[1]) == ref[0], f'the synthetic targets no longer give cutouts ({ref[0]})'
        for n in (2, 4, 16):
            got = _cutout_tree(n, os.path.join(d, 'r%d' % n), lists)
            assert got[0] == ref[0] and sorted(got[1]) == sorted(ref[1]), f'other cutout files with DETECT_THREADS={n}'
            for k in ref[1]:
                assert got[1][k] == ref[1][k], f'cutout {k} differs with DETECT_THREADS={n}'


def test_check_default_lists_refuses_before_any_work():
    keep = SC.SAMPLES_DIR, os.environ.pop('P3_SNAP_CUTOUT_SAMPLES', None)
    with tempfile.TemporaryDirectory() as d:
        try:
            SC.SAMPLES_DIR = d
            with open(os.path.join(d, 'Hot_Warm_Jupiters.csv'), 'w') as f:
                f.write('name,ra,dec\nA,10.0,20.0\n')
            try:
                SC.check_default_lists()
            except RuntimeError as e:
                assert 'REFUSED' in str(e) and '10pc.csv' in str(e)
            else:
                raise AssertionError('one default list missing: check_default_lists did not refuse')
            with open(os.path.join(d, '10pc.csv'), 'w') as f:
                f.write('name,ra,dec\nB,11.0,21.0\n')
            try:
                SC.check_default_lists()
            except RuntimeError as e:
                assert 'REFUSED' in str(e) and 'LPTs.csv' in str(e)
            else:
                raise AssertionError('the LPT list missing: check_default_lists did not refuse')
            with open(os.path.join(d, 'LPTs.csv'), 'w') as f:
                f.write('common_name,ra_current,dec_current\nL,12.0,22.0\n')
            SC.check_default_lists()                               # all three present: no refusal
            os.environ['P3_SNAP_CUTOUT_SAMPLES'] = 'X=/nonexistent/list.csv'
            SC.check_default_lists()                               # an ad-hoc set is not checked here, as before
        finally:
            SC.SAMPLES_DIR = keep[0]
            os.environ.pop('P3_SNAP_CUTOUT_SAMPLES', None)
            if keep[1] is not None:
                os.environ['P3_SNAP_CUTOUT_SAMPLES'] = keep[1]


def test_movie_frames_binned_identically_for_every_thread_count():
    from astropy.io import fits
    try:
        import phase3_snapshot_frame_movie as FM
    except Exception as e:                                         # matplotlib missing: reported, not failed
        print(f'UNTESTED-IMPORT: phase3_snapshot_frame_movie ({e.__class__.__name__}: {e})')
        return
    rng = np.random.RandomState(41)
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, '18MHz'))
        for j in range(14):
            h = fits.Header(); h['DATE-OBS'] = '2024-12-19T06:%02d:%02d.000' % (j // 6, (j % 6) * 10)
            x = rng.standard_normal((64, 64)).astype(np.float32); x[:5] = np.nan
            fits.writeto(os.path.join(d, '18MHz', '18MHz-Clean-Snapshot-20241219_06%02d%02d-image_flowed.fits' % (j // 6, (j % 6) * 10)), x, h)
        keep = FM.a, FM.MOVIE_THREADS
        try:
            FM.a = FM.parse_args(['04h_2024-12-19', os.path.join(d, 'out'), '--frames-root', d, '--size', '32'])
            out = []
            for n in (1, 2, 5):
                FM.MOVIE_THREADS = n
                ts, cube = FM.load_staged('18MHz')
                out.append((ts, cube.shape, cube.tobytes()))
            assert out[0] == out[1] == out[2], 'load_staged differs between P3_SNAP_MOVIE_THREADS values'
            assert out[0][1] == (14, 32, 32)
        finally:
            FM.a, FM.MOVIE_THREADS = keep


def test_cube_writer_arrays_equal_the_stacked_form():
    """phase3_snapshot_cube.write fills ONE preallocated cube and one int16 mask frame by frame (2026-11-12, memory only). The
    arrays it hands to the two compressed HDUs, the blank flags of FRAME_TABLE and NFRAMES must be those of the earlier form:
    cube = np.stack(frames); mask = ~np.isfinite(cube); cube[mask] = 0; MASK = mask.astype(int16);
    blank = no finite pixel, or fewer than half finite. The lossy compression of FRAMES is replaced by a plain image HDU here
    (it needs astropy >= 5.3 and seeds its dither from the clock); the MASK goes through the writer's own lossless RICE."""
    import argparse
    from astropy.io import fits
    rng = np.random.RandomState(20261112)
    ny, nx, n = 12, 16, 6
    frames = [rng.normal(0, 1, (ny, nx)).astype(np.float32) for _ in range(n)]
    frames[0][:] = np.nan                                   # a blank instant
    frames[1][:2, :] = np.nan; frames[1][:, :3] = np.nan    # a NaN border
    frames[2].flat[:int(0.6 * ny * nx)] = np.nan            # mostly NaN: blank by the half rule
    frames[3][4, 5] = np.inf; frames[3][7, 9] = -np.inf     # infinities are not finite: stored 0, masked
    frames[5][::2, ::3] = np.nan                            # scattered NaN, exactly one third: not blank
    with tempfile.TemporaryDirectory() as d:
        stage, flows, out = os.path.join(d, 'stage'), os.path.join(d, 'flows'), os.path.join(d, 'out')
        os.makedirs(stage); os.makedirs(flows)
        for k, f in enumerate(frames):
            ts = '20241219_0400%02d' % (10 * k)
            raw = os.path.join(stage, '18MHz-Clean-Snapshot-%s-image.fits' % ts)
            open(raw, 'wb').write(b'raw frame %d' % k)
            h = fits.Header()
            h['DATE-OBS'] = '2024-12-19T04:00:%02d' % (10 * k)
            if k:
                h['FLOWREF'] = 'I_deep_Taper_R0_18MHz.fits'
                h['FLOWED'] = (True, 'registered to the master')
            fits.writeto(raw[:-5] + '_flowed.fits', f.reshape(1, 1, ny, nx) if k % 2 else f, h)   # 4-D and 2-D frames
            if k in (1, 3, 4):
                fl = rng.normal(0, 2, (3, 4, 2)).astype(np.float16)
                if k == 3:
                    fl[0, 0, 0] = np.nan
                np.save(os.path.join(flows, 'flow_18MHz_%s.npy' % ts), fl)
        got = {}

        def plain(fits_, cube, header, quant):
            got['cube'] = cube
            return fits_.ImageHDU(data=cube, header=header, name='FRAMES')
        keep, CU.comp_hdu = CU.comp_hdu, plain
        try:
            path = CU.write(argparse.Namespace(stage=stage, cell='04h_2024-12-19', subband='18MHz', stokes='I', flows=flows,
                                               out=out, quant=CU.QUANT))
        finally:
            CU.comp_hdu = keep
        ref = np.stack(frames)
        mask = ~np.isfinite(ref)
        ref[mask] = 0.0
        blank = [(not np.isfinite(f).any()) or (np.isfinite(f).mean() < 0.5) for f in frames]
        assert blank == [True, False, True, False, False, False], blank
        assert _same(got['cube'], ref), 'the cube handed to the compression differs from the stacked form'
        with fits.open(path) as hl:
            assert [h.name for h in hl] == ['PRIMARY', 'FRAMES', 'MASK', 'FLOW', 'FRAME_TABLE'], [h.name for h in hl]
            assert hl[0].header['NFRAMES'] == n
            fr = np.asarray(hl['FRAMES'].data)
            assert fr.dtype.kind == 'f' and fr.dtype.itemsize == 4 and np.array_equal(fr, ref), 'FRAMES differs from the stacked form'
            mk = np.asarray(hl['MASK'].data)
            assert mk.dtype.kind == 'i' and mk.dtype.itemsize == 2 and np.array_equal(mk, mask.astype(np.int16)), 'MASK differs'
            assert int(mk.sum()) == int(mask.sum()) > 0
            t = hl['FRAME_TABLE'].data
            assert [bool(b) for b in t['blank']] == blank, list(t['blank'])
            assert [bool(b) for b in t['has_flow']] == [k in (1, 3, 4) for k in range(n)]
            assert hl['FLOW'].data.shape == (n, 3, 4, 2)


def test_cube_holds_one_frame_per_integration():
    """Two Phase 1 runs of an hour give one integration two file-name times and one DATE-OBS (66 archived cubes held both,
    2026-12-24). write refuses such a stage; verify and the content test snapshot_cube fail such a cube; the same stage and
    cube with distinct DATE-OBS pass all three."""
    import argparse
    import contextlib
    import io
    from astropy.io import fits
    from exopipe.phase3.lib.frames import tests_snapshot as TS
    rng = np.random.RandomState(20261224)
    cell, n = '04h_2024-12-19', 4

    def stage(d, dobs):
        os.makedirs(d)
        for k, dob in enumerate(dobs):
            raw = os.path.join(d, '18MHz-Clean-Snapshot-20241219_0400%02d-image.fits' % (10 * k))
            open(raw, 'wb').write(b'raw frame')
            h = fits.Header()
            h['DATE-OBS'], h['FLOWREF'] = dob, 'I_deep_Taper_R0_18MHz.fits'
            h['FLOWED'] = (True, 'registered to the master')
            fits.writeto(raw[:-5] + '_flowed.fits', rng.normal(0, 1, (12, 16)).astype(np.float32), h)

    def write(d, out):
        return CU.write(argparse.Namespace(stage=d, cell=cell, subband='18MHz', stokes='I', flows=os.path.join(d, 'flows'),
                                           out=out, quant=CU.QUANT))

    def verify(cube, d):
        o = io.StringIO()
        try:
            with contextlib.redirect_stdout(o):
                CU.verify(argparse.Namespace(cube=cube, stage=d))
        except SystemExit as e:
            return e.code, o.getvalue()
        return None, o.getvalue()
    good = ['2024-12-19T04:00:%02d.9' % (10 * k) for k in range(n)]
    twice = good[:2] + [good[1]] + good[3:]
    keep, CU.comp_hdu = CU.comp_hdu, (lambda f, cube, header, quant: f.ImageHDU(data=cube, header=header, name='FRAMES'))
    try:
        with tempfile.TemporaryDirectory() as d:
            sg, sd, out = os.path.join(d, 'good'), os.path.join(d, 'twice'), os.path.join(d, 'out')
            stage(sg, good); stage(sd, twice)
            try:
                write(sd, os.path.join(d, 'out_twice'))
            except SystemExit as e:
                assert 'REFUSED' in str(e.code) and 'same integration' in str(e.code) and twice[2] in str(e.code), e.code
            else:
                raise AssertionError('write took two frames of one integration')
            left = [f for _, _, fs in os.walk(os.path.join(d, 'out_twice')) for f in fs]
            assert not left, f'the refused write left {left}'
            cube = write(sg, out)
            rc, o = verify(cube, sg)
            assert rc == 0 and 'mismatches=0' in o, (rc, o)
            msgs = TS._cube_checks(cube)[0]
            assert not any('integration' in m for m in msgs), msgs
            # the same cube holding frame 1's integration twice (its FRAME_TABLE header and the staged frame agree, so the
            # repeat is the only fault verify can find)
            b = open(cube, 'rb').read()
            assert b.count(good[2].encode()) == 1, 'the DATE-OBS of frame 2 is not once in the file'
            open(cube, 'wb').write(b.replace(good[2].encode(), good[1].encode()))
            fits.setval(os.path.join(sg, '18MHz-Clean-Snapshot-20241219_040020-image_flowed.fits'), 'DATE-OBS', value=good[1])
            rc, o = verify(cube, sg)
            assert rc == 1 and 'HELD TWICE' in o and 'mismatches=1' in o, (rc, o)
            msgs = TS._cube_checks(cube)[0]
            assert any('1 integration(s) held more than once' in m and good[1] in m for m in msgs), msgs
    finally:
        CU.comp_hdu = keep


def test_cube_dither_seed_comes_from_the_data():
    """The lossy compression of FRAMES takes the seed of its dither from the data, not from the clock (2026-11-12, ledger
    R-GREGG-20261112-CUBE-DITHER-SEED-FROM-THE-DATA), so the same frames give the same cube, byte for byte.
    (a) under any astropy: comp_hdu asks CompImageHDU for dither_seed = DITHER_SEED_CHECKSUM, with the tiling and
        quantization it always asked for;
    (b) under astropy >= 5.3 (the writer's interpreter; comp_hdu refuses under an older one): write() twice and rescale()
        twice give the same ZDITHER0 and the same decoded pixels bit for bit, and FRAMES data units identical byte for byte
        when no frame is blank; rescale(), which divides the cube in place frame by frame (memory only), stores what the
        earlier form comp_hdu(old / F) stored; its MASK is the source's.
        A BLANK frame (all zeros, not quantizable) is stored losslessly through Python's gzip, whose header holds the time
        of day: with one, two writes a second apart differ in those header bytes and nowhere else (astropy 6.1.7, measured
        2026-11-12), so the bytes are compared only for the cube without a blank frame.
    Under an older astropy (b) is NOT run, and the test says so."""
    import argparse
    import astropy
    from astropy.io import fits
    from astropy.io.fits.hdu.compressed import DITHER_SEED_CHECKSUM, DITHER_SEED_CLOCK
    assert DITHER_SEED_CHECKSUM != DITHER_SEED_CLOCK
    seen = {}

    class _Fits(object):                 # stands in for astropy.io.fits: keeps what comp_hdu asks of CompImageHDU
        @staticmethod
        def CompImageHDU(**kw):
            seen.update(kw)
            return 'hdu'
    version = astropy.__version__
    astropy.__version__ = '6.1.7'        # comp_hdu refuses under astropy < 5.3; what it asks for does not depend on it
    try:
        assert CU.comp_hdu(_Fits, np.zeros((2, 3, 4), np.float32), fits.Header(), 8.0) == 'hdu'
    finally:
        astropy.__version__ = version
    assert seen.get('dither_seed') == DITHER_SEED_CHECKSUM, 'comp_hdu does not ask for the data-derived dither seed'
    assert (seen.get('quantize_method'), seen.get('quantize_level'), seen.get('tile_shape'), seen.get('compression_type')) \
        == (1, 8.0, (1, 3, 4), 'RICE_1'), seen
    if tuple(int(x) for x in version.split('.')[:2]) < (5, 3):
        print(f'      NOT RUN under astropy {version} (< 5.3): the byte comparison of two real writes and two real rescales')
        return
    from scipy.ndimage import gaussian_filter
    rng = np.random.RandomState(20261113)
    ny, nx, n = 96, 128, 5
    # smooth frames, as the sky's are (beam >> pixel): rescale's own content test allows 0.05 of a frame's noise
    frames = [gaussian_filter(rng.normal(0, 1, (ny, nx)), 3).astype(np.float32) for _ in range(n)]
    frames[2][:5, :] = np.nan

    def unit(path, name):                # the data unit of one HDU as stored in the file, and its ZDITHER0
        with fits.open(path, disable_image_compression=True) as hl:
            h = hl[name]
            off, size, z = h._data_offset, h._data_size, h.header.get('ZDITHER0')
        with open(path, 'rb') as fh:
            fh.seek(off)
            return fh.read(size), z

    def pixels(path):                    # the decoded FRAMES pixels
        with fits.open(path) as hl:
            return np.asarray(hl['FRAMES'].data, dtype=np.float32).tobytes()
    with tempfile.TemporaryDirectory() as d:
        for first_blank in (False, True):          # a blank first instant: the seed's tile is all zeros
            stage = os.path.join(d, 'stage%d' % first_blank)
            os.makedirs(stage)
            for k, f in enumerate(frames):
                ts = '20241219_0400%02d' % (10 * k)
                raw = os.path.join(stage, '18MHz-Clean-Snapshot-%s-image.fits' % ts)
                open(raw, 'wb').write(b'raw frame %d' % k)
                fits.writeto(raw[:-5] + '_flowed.fits', np.full_like(f, np.nan) if (first_blank and k == 0) else f)
            tag = 'b%d' % first_blank
            w = [CU.write(argparse.Namespace(stage=stage, cell='04h_2024-12-19', subband='18MHz', stokes='I', flows=None,
                                             out=os.path.join(d, tag + o), quant=CU.QUANT)) for o in ('w1', 'w2')]
            (b1, z1), (b2, z2) = unit(w[0], 'FRAMES'), unit(w[1], 'FRAMES')
            assert z1 == z2 and 1 <= int(z1) <= 10000, (z1, z2)
            assert first_blank is False or int(z1) == 1, z1
            assert pixels(w[0]) == pixels(w[1]), 'two writes of the same frames differ in their decoded pixels'
            assert len(b1) > 0 and (first_blank or b1 == b2), 'two writes of the same frames differ in the FRAMES data unit'
            noise = os.path.join(d, tag + 'noise')         # the search's noise tables: rescale stamps IMGRMS/THERMNOI from them
            os.makedirs(noise)
            for st in ('I', 'V'):
                with open(os.path.join(noise, 'noise_18MHz_%s_median.csv' % st), 'w') as fh:
                    fh.write('ts,admitted\n' + ''.join('20241219_0400%02d,1\n' % (10 * k) for k in range(n)))
            for o in ('r1', 'r2'):
                CU.rescale(argparse.Namespace(cube=w[0], fluxscal=0.75, out=os.path.join(d, tag + o), noise_dir=noise))
            r1, r2 = (os.path.join(d, tag + o, os.path.basename(w[0])) for o in ('r1', 'r2'))
            assert unit(r1, 'FRAMES')[1] == unit(r2, 'FRAMES')[1] and pixels(r1) == pixels(r2), \
                'two rescales of the same cube differ in ZDITHER0 or in their decoded pixels'
            assert first_blank or unit(r1, 'FRAMES') == unit(r2, 'FRAMES'), 'two rescales differ in the FRAMES data unit'
            assert pixels(r1) != pixels(w[0])
            assert unit(r1, 'MASK')[0] == unit(w[0], 'MASK')[0], 'the rescaled MASK is not the source MASK'
            with fits.open(w[0]) as hl:
                old = np.asarray(hl['FRAMES'].data, dtype=np.float32)
                ch = hl['FRAMES'].header.copy()
            for k in [k for k in ch if k.startswith('Z') or k in ('XTENSION', 'PCOUNT', 'GCOUNT', 'TFIELDS', 'TTYPE1', 'TFORM1')]:
                del ch[k]
            ref = os.path.join(d, tag + 'ref.fits')
            fits.HDUList([fits.PrimaryHDU(), CU.comp_hdu(fits, old / np.float32(0.75), ch, CU.QUANT)]).writeto(ref)
            assert pixels(ref) == pixels(r1) and (first_blank or unit(ref, 'FRAMES')[0] == unit(r1, 'FRAMES')[0]), \
                'rescale in place differs from the earlier form comp_hdu(old / F)'
            with fits.open(r1) as hl:
                assert abs(hl[0].header['FSAPPLD'] - 0.75) < 1e-12 and hl[0].header['NFRAMES'] == n


def test_planet_position_per_minute_independent_of_order():
    """12: the frame's own minute, cached per (body, minute); the same positions whatever order the frames come in."""
    from astropy.coordinates import EarthLocation, SkyCoord, get_body
    from astropy.time import Time
    import astropy.units as u
    from astropy.utils import iers
    # a date inside astropy's bundled IERS-B table and no download: the exact comparisons below never see the table switch.
    # The order makes the 10-minute rule order-dependent here: forward meets 06:50 first in the 06:5x bucket, reverse 06:59
    ts = ['20220926_065054', '20220926_065004', '20220926T065554', '20220926_065954', '20220926_070004']
    saved, auto = dict(SC._EPH), iers.conf.auto_download
    iers.conf.auto_download = False
    try:
        SC._EPH.clear()
        fwd = [SC.planet_position('jupiter', t) for t in ts]
        keys = set(SC._EPH)
        SC._EPH.clear()
        rev = [SC.planet_position('jupiter', t) for t in reversed(ts)][::-1]
        loc = EarthLocation(lat=37.2398 * u.deg, lon=-118.2817 * u.deg, height=1183.0 * u.m)
        ref = []                                   # the position at the frame minute, under the same IERS setting
        for t in ts:
            b = get_body('jupiter', Time('%s-%s-%sT%s:%s:00' % (t[0:4], t[4:6], t[6:8], t[9:11], t[11:13]), format='isot',
                                         scale='utc'), loc)
            c = SkyCoord(b.ra, b.dec)
            ref.append((float(c.ra.deg), float(c.dec.deg)))
    finally:
        SC._EPH.clear(); SC._EPH.update(saved)
        iers.conf.auto_download = auto
    assert fwd == rev, f'planet positions depend on the order of the frames: {fwd} vs {rev}'
    assert keys == {('jupiter', '202209260650'), ('jupiter', '202209260659'), ('jupiter', '202209260655'),
                    ('jupiter', '202209260700')}, sorted(keys)
    assert fwd[0] == fwd[1] and fwd[0] != fwd[3], 'one minute must share a position and two minutes of one 10-minute bucket not'
    for t, p, q in zip(ts, fwd, ref):
        assert p == q, f'{t}: {p} is not the position at the frame minute {q}'


def test_lightcurves_refuse_an_excluded_cell_band():
    """13: extract() of an excluded cell-band exits 3 before any read and writes nothing; a band not excluded goes on."""
    src = open(os.path.join(ENGINE, 'phase3_snapshot_lightcurves.py')).read()
    start = src.index('def extract(cell, sb,')
    end = src.index('\ndef ', start + 10)
    calls = []

    class _SS:
        DATA_DECISIONS = '/stub/data_decisions.csv'

        @staticmethod
        def excluded_subbands(lst, date):
            calls.append((lst, date))
            return {'41MHz'}

        @staticmethod
        def phase2_refused(lst, date):
            return {'50MHz': 'flux-scale test: made here'}

    class _Read(Exception):
        pass

    def _load_rows(*a, **k):
        raise _Read('load_rows')

    import csv as _csv, time as _time
    ns = {'SS': _SS, 'load_rows': _load_rows, 'os': os, 'csv': _csv, 'time': _time, 'np': np}
    exec(src[start:end], ns)
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, 'out')
        try:
            ns['extract']('06h_2025-01-07', '41MHz', d, d, d, d, d, out)
            raise AssertionError('an excluded cell-band was not refused')
        except SystemExit as e:
            assert e.code == 3, f'exit {e.code}, expected 3'
        assert not os.path.exists(out), 'the refused extract created its output directory'
        assert calls == [('06h', '2025-01-07')], calls
        try:
            ns['extract']('06h_2025-01-07', '50MHz', d, d, d, d, d, out)
            raise AssertionError('a cell-band that Phase 2 refused was not refused')
        except SystemExit as e:
            assert e.code == 3 and not os.path.exists(out), (e.code, 'the refused extract created its output directory')
        try:
            ns['extract']('06h_2025-01-07', '46MHz', d, d, d, d, d, out)
            raise AssertionError('load_rows was not reached for a band not excluded')
        except _Read:
            pass


def test_production_pin():
    """Cluster only. The pin is honest (each blob is the pin commit's) and production's later changes to a ported file are
    reported in one failure that names them: moving the pin is a port round."""
    repo = PIN.CLV15_REPO
    if not os.path.isdir(os.path.join(repo, '.git')):
        print(f'UNTESTED-PRODUCTION: {repo} is not here - the pin is checked on the cluster')
        return

    def git(*a):
        return subprocess.run(['git', '-C', repo] + list(a), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              universal_newlines=True).stdout.strip()
    wrong = [f for f, b in PIN.PIN_BLOBS.items() if git('rev-parse', f'{PIN.PIN_COMMIT}:{f}') != b]
    assert not wrong, f'PIN_BLOBS does not match clv15 {PIN.PIN_COMMIT[:7]} for: {wrong}'
    missing = [f for f in PIN.PIN_BLOBS if not os.path.exists(os.path.join(ENGINE, f))]
    assert not missing, f'pinned files missing from lib/snapshot_engine/: {missing}'
    drift = []
    for f, b in sorted(PIN.PIN_BLOBS.items()):
        live = git('hash-object', f)
        if live and live != b:
            n = len(git('log', '--oneline', f'{PIN.PIN_COMMIT}..HEAD', '--', f).splitlines())
            drift.append(f'{f} ({n} commit(s) since the pin{"" if n else "; uncommitted change"})')
    # the sample lists the cutouts read from clv15 (SC.SAMPLES) are inputs, not code: each must be the file the v2 photometry
    # config pins (photometry.SAMPLE_FILES / SAMPLE_SHA1, which the photometry step's PHOT-SAMPLE-PIN gate also checks)
    from exopipe.phase3.config.steps.photometry import photometry as PH
    for tag, fn in SC.SAMPLES:
        if PH.SAMPLE_FILES.get(tag) != fn or tag not in PH.SAMPLE_SHA1:
            drift.append(f'sample list {fn} ({tag}): photometry.SAMPLE_FILES pins {PH.SAMPLE_FILES.get(tag)!r}')
            continue
        p = os.path.join(repo, fn)
        h = hashlib.sha1(open(p, 'rb').read()).hexdigest() if os.path.exists(p) else 'missing'
        if h != PH.SAMPLE_SHA1[tag]:
            drift.append(f'sample list {fn} ({tag}: sha1 {h[:12]}, photometry.SAMPLE_SHA1 {PH.SAMPLE_SHA1[tag][:12]})')
    assert not drift, ('production changed ported engine files or sample lists since the pin (clv15 %s): %s - port them and '
                       'move the pin (a changed list: update photometry.SAMPLE_SHA1 once the list is accepted)'
                       % (PIN.PIN_COMMIT[:7], '; '.join(drift)))


TESTS = [test_row_medians_equal_numpy, test_detect_is_the_serial_loop_for_every_thread_count,
         test_highpass_is_identical_for_every_thread_count, test_admission_is_identical_for_every_thread_count,
         test_a_missing_default_target_list_refuses, test_check_default_lists_refuses_before_any_work,
         test_wideband_accumulation_per_instant_equals_production_loop, test_wideband_weights_on_rescaled_members,
         test_member_cube_reader_carries_the_factor,
         test_cutouts_are_identical_for_every_thread_count,
         test_movie_frames_binned_identically_for_every_thread_count, test_cube_writer_arrays_equal_the_stacked_form,
         test_cube_holds_one_frame_per_integration, test_cube_dither_seed_comes_from_the_data, test_planet_position_per_minute_independent_of_order,
         test_lightcurves_refuse_an_excluded_cell_band, test_production_pin]


def main():
    if _IMPORT_ERROR is not None:
        print(f'UNTESTED-IMPORT: cannot import dependencies in this interpreter ({_IMPORT_ERROR}) - run under the pipeline env')
        return 1
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f'PASS  {t.__name__}')
        except Exception as e:
            failed += 1
            print(f'FAIL  {t.__name__}: {e.__class__.__name__}: {str(e)[:400]}')
    print(f'{len(TESTS) - failed}/{len(TESTS)} passed (numpy {np.__version__})')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
