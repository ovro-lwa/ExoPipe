"""The night's own frequency of a sub-LST 10-minute stack built before 2026-12-11, read the stack chain's way.

Gregg approved on 2026-12-11 that subband stacks carry the night's own subband frequency, recorded by the stack
chain, and wideband stacks the weighted mean of their member subbands' frequencies, using the stack's own weights
(item 2 of the ruling R-GREGG-20261211-RECOMMENDATIONS-APPROVED-SUBLST-FREQ-ARCHIVE-RESTAMP-BEAM-13MHZ-EXACT-ZERO).
Stacks built since then carry the cards (RESTFRQ, FREQAXIS, FREQSRC; products.carry_frequency) and the search reads
them (deep_search._residual_frequency, step 1). A stack built before then carries none, and the search refused the
whole cell (fallbacks.SUBLST_FRAME_FREQUENCY_FALLBACK, ruled 'refuse'). Its window files are not rewritten (the 12-11
ruling left subband files as they are); this module reads the same values from the same sources as the stack chain,
at search time:

- SUBBAND (clv15 phase3_sublst_stack.night_own_frequency): the night's ARCHIVED Phase-1 10-s frames named in the flow
  cube's FRAME_TABLE (source_file), located under <frame root>/<lst>/<date>/<run>/<sb>/snapshots{,_clean}/
  <name>{.fz,.fs,} (the runs of the cube's P1RUN card, else every Run_*; a name in several runs: the cell's pinned
  run, else the run whose frame carries the recorded header, phase3_snapshot_cube._same_frame); each frame's
  products.own_frequency; all inside the subband (cfg.SUBBAND_FREQ_HZ lo..hi) and agreeing (relative 1e-9). FREQSRC =
  the first frame read. The rows read: every 60th NON-BLANK frame and the last one. The chain samples the frames
  passing its blank, beam and night gates (every 60th and the last); the search cannot re-derive the beam and night
  gates, so it samples the larger non-blank set. Every sampled frame must agree, so the value is the chain's unless
  the night's Phase-1 run changed inside the night - which refuses here, as in the chain.
- WIDEBAND (clv15 phase3_sublst_wideband.py): F = sum(W x f) / sum(W), f each member's own frequency as above (from
  its I and V cubes, which must agree, relative 1e-9), W the window's own weights. The window records W only to 4
  significant digits (WBWGTS), which moves a plain weighted mean by up to ~700 Hz (members span ~14 MHz), but it
  records WBFREQ = sum(W x c) / sum(W) at full precision, c = the members' configured centers (cfg.SUBBAND_FREQ_HZ).
  So, as the 12-11 archive restamp of the wideband 10-minute frames (exopipe_ops/freq_restamp_20261211/
  tenmin_targets_20261211.py): F = WBFREQ + sum(w x (f - c)), w = WBWGTS renormalized to sum 1; the 4-digit
  rounding then enters only through the spread of the offsets f - c about their mean (offsets about -12 kHz, spread
  about 0.6 kHz: an error of about 0.01 Hz). RESTFRQ and FREQAXIS by the same formula; FREQSRC = the
  wideband window's name, as the chain writes it. Refused when WBFREQ is not the WBWGTS-weighted mean of the
  configured centers within the rounding.
Checked 2026-12-17 against the restamp's targets (plan_tenmin.csv) on 40 wideband windows of 18 LSTs, Red/Green/Blue,
I and V: identical (0.0000 Hz), FREQSRC equal.

Every failure raises products.OwnFrequencyRefused (never cfg's band center in its place). Reads never memory-map.
"""
import os

_CACHE = {}
SAMPLE_EVERY = 60          # the stack chain's sampling (phase3_sublst_stack.py: _ok[::60] and the last)


def _cube_path(lst, date, sb, stokes):
    from exopipe.phase3.config import CFG
    return os.path.join(CFG.paths.SNAPSHOT_CUBES_ROOT, f'{lst}_{date}', f'{lst}_{date}_{sb}_{stokes}_flowcube.fits')


def _frame_table(path):
    """(primary header, source_file list, header list, blank list) of a flow cube's FRAME_TABLE (no memory map)."""
    from astropy.io import fits
    with fits.open(path, memmap=False) as h:
        prim = h[0].header.copy()
        t = h['FRAME_TABLE'].data
        names = [(x if isinstance(x, str) else x.decode()).strip() for x in t['source_file']]
        hdrs = [(x if isinstance(x, str) else x.decode()) for x in t['header']]
        blank = [bool(x) for x in t['blank']] if 'blank' in t.columns.names else [False] * len(names)
    return prim, names, hdrs, blank


def sample_rows(blank):
    """The rows read: every SAMPLE_EVERY-th non-blank row and the last non-blank row (module docstring)."""
    ok = [i for i, b in enumerate(blank) if not b]
    return sorted(set(ok[::SAMPLE_EVERY]) | ({ok[-1]} if ok else set()))


def night_subband_frequency(lst, date, sb, stokes):
    """{'RESTFRQ', 'CRVAL3', 'FREQSRC'} of the night <lst>_<date> in subband ``sb`` from its ``stokes`` flow cube
    (module docstring, SUBBAND). OwnFrequencyRefused when the cube, a frame or a value is missing, outside the subband,
    found in more than one run, or when the frames disagree."""
    key = (lst, date, sb, stokes)
    if key in _CACHE:
        return _CACHE[key]
    import glob
    from collections import OrderedDict
    from astropy.io import fits
    from exopipe.common import phase2_config as pcfg
    from exopipe.phase3.core import inputs, products as prod
    from exopipe.phase3.lib.snapshot_engine import phase3_snapshot_cube as C
    what = f'{lst} {date} {sb} {stokes}'
    cube = _cube_path(lst, date, sb, stokes)
    if not os.path.isfile(cube):
        raise prod.OwnFrequencyRefused(f'{what}: no flow cube {cube} - the night\'s own frequency cannot be read '
                                       '(no cfg band center)')
    try:
        prim, names, hdrs, blank = _frame_table(cube)
    except (OSError, KeyError, ValueError) as e:
        raise prod.OwnFrequencyRefused(f'{what}: flow cube {cube} unreadable ({e.__class__.__name__}: {e})') from None
    rows = sample_rows(blank)
    if not rows:
        raise prod.OwnFrequencyRefused(f'{what}: flow cube {cube} has no non-blank frame')
    night = os.path.join(inputs.frame_root(lst, date), lst, date)
    p1 = str(prim.get('P1RUN') or '').strip()
    runs = ([r.split(':')[0].strip() for r in p1.split(';') if r.strip()] if p1 else
            sorted(os.path.basename(d) for d in glob.glob(os.path.join(night, 'Run_*'))))
    pin = inputs.phase1_run_pin(lst, date)
    lo, hi = pcfg.SUBBAND_FREQ_HZ[sb]['lo'], pcfg.SUBBAND_FREQ_HZ[sb]['hi']
    got = []
    for i in rows:
        hits = OrderedDict()
        for r in runs:
            for sub in ('snapshots', 'snapshots_clean'):
                for ext in ('.fz', '.fs', ''):
                    p = os.path.join(night, r, sb, sub, names[i] + ext)
                    if r not in hits and os.path.isfile(p):
                        hits[r] = p
        if len(hits) > 1 and pin in hits:
            hits = OrderedDict([(pin, hits[pin])])
        elif len(hits) > 1:
            rec = fits.Header.fromstring(hdrs[i], sep='\n')
            hits = OrderedDict((r, p) for r, p in hits.items() if C._same_frame(p, rec))
        if len(hits) != 1:
            raise prod.OwnFrequencyRefused(f'{what}: archived frame {names[i]} found in {len(hits)} runs of {night} '
                                           f'(runs {",".join(runs) or "-"}) - not one')
        p = next(iter(hits.values()))
        try:
            with fits.open(p, memmap=False) as hd:            # never memory-map (Gregg 2026-11-17)
                h = hd[1].header if len(hd) > 1 else hd[0].header
            f = prod.own_frequency(h, p)
        except OSError as e:
            raise prod.OwnFrequencyRefused(f'{what}: archived frame {p} unreadable ({e})') from None
        if not (lo <= f['RESTFRQ'] <= hi and lo <= f['CRVAL3'] <= hi):
            raise prod.OwnFrequencyRefused(f'{what}: {p} has RESTFRQ {f["RESTFRQ"]!r}, frequency axis {f["CRVAL3"]!r} '
                                           f'[Hz] - not inside {sb}\'s band {lo:.0f}..{hi:.0f} Hz')
        got.append(f)
    for g in got[1:]:
        if any(abs(g[k] - got[0][k]) > 1e-9 * abs(got[0][k]) for k in ('RESTFRQ', 'CRVAL3')):
            raise prod.OwnFrequencyRefused(f'{what}: its archived frames disagree ({got[0]["FREQSRC"]} '
                                           f'{got[0]["RESTFRQ"]:.3f}/{got[0]["CRVAL3"]:.3f} Hz vs {g["FREQSRC"]} '
                                           f'{g["RESTFRQ"]:.3f}/{g["CRVAL3"]:.3f} Hz)')
    _CACHE[key] = dict(got[0], n_read=len(got), cube=os.path.basename(cube))
    return _CACHE[key]


def stack_frequency(lst, date, scope, stokes, hs, what):
    """products.own_frequency's dict for the 10-minute residual of the night <lst>_<date> (window header ``hs``) in
    ``scope``: a subband's night_subband_frequency, or a wideband window's W-weighted member mean (module docstring)."""
    from exopipe.phase3.core import products as prod
    memb = str(hs.get('WBMEMB') or '').strip()
    if not memb:
        f = night_subband_frequency(lst, date, scope, stokes)
        return {'RESTFRQ': f['RESTFRQ'], 'CRVAL3': f['CRVAL3'], 'FREQSRC': f['FREQSRC']}
    bands = [b.strip() for b in memb.split(',')]
    try:
        w = [float(x) for x in str(hs.get('WBWGTS') or '').split(',')]
    except ValueError:
        w = []
    if len(w) != len(bands) or not all(x > 0 for x in w):
        raise prod.OwnFrequencyRefused(f'{what}: WBMEMB {memb!r} and WBWGTS {hs.get("WBWGTS")!r} do not pair one '
                                       'positive weight with each member')
    own = []
    for b in bands:
        fi, fv = (night_subband_frequency(lst, date, b, s) for s in ('I', 'V'))
        if any(abs(fi[k] - fv[k]) > 1e-9 * abs(fi[k]) for k in ('RESTFRQ', 'CRVAL3')):
            raise prod.OwnFrequencyRefused(f'{what}: member {b} I and V own frequencies disagree '
                                           f'({fi["RESTFRQ"]!r} vs {fv["RESTFRQ"]!r} Hz)')
        own.append(fi)
    from exopipe.common import phase2_config as pcfg
    sw = sum(w)
    w = [x / sw for x in w]
    c = [float(pcfg.SUBBAND_FREQ_HZ[b]['center']) for b in bands]
    try:
        wbf = float(hs['WBFREQ'])
    except (KeyError, TypeError, ValueError):
        raise prod.OwnFrequencyRefused(f'{what}: wideband window without a WBFREQ card') from None
    cm = sum(x * y for x, y in zip(w, c))
    if abs(cm - wbf) > len(w) * 5e-5 * max(abs(y - sum(c) / len(c)) for y in c) + 1.0:
        raise prod.OwnFrequencyRefused(f'{what}: WBFREQ {wbf!r} is not the WBWGTS-weighted mean of the members\' '
                                       f'configured centers ({cm!r} Hz) within the 4-digit rounding - not a '
                                       'pre-2026-12-11 window')
    win = hs.get('LSTWIN')
    if win is None:
        raise prod.OwnFrequencyRefused(f'{what}: wideband window without LSTWIN - its window name cannot be formed')
    return {'RESTFRQ': wbf + sum(x * (o['RESTFRQ'] - y) for x, o, y in zip(w, own, c)),
            'CRVAL3': wbf + sum(x * (o['CRVAL3'] - y) for x, o, y in zip(w, own, c)),
            'FREQSRC': f'sublst_{lst}_{date}_{scope}_{stokes}_w{int(win)}.fits'}
