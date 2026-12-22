"""Per-Stokes, per-band bright-parent exclusion TABLE R(S) (R-2D-GATE-PER-POLARIZATION-PER-BAND-DEEP,
Gregg 2026-09-05; validated CARD_DEEP_2D_VALIDATION_20260905). The chain and the publish pass both
consume exopipe/common/parent_curve_tables.json: for key deep_<Stokes>_<band>, a list of
[S_lo, S_hi, R_beam_widths]; a candidate is removed when a parent of brightness S in [S_lo, S_hi)
lies within R beam widths. S = parent peak flux / the cell's frame global rms. No power-law
extrapolation: brightness beyond the last bin uses the last bin's radius (held constant); below the
faintest bin with an entry nothing is removed. Gregg 2026-09-06: removal of REPEATING sources by
this curve is fine (it catches the FPs of the repeating class); sigma_stack removal is not."""
import json, os
import numpy as np
from scipy.spatial import cKDTree
_TABLES = None
PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))), 'common', 'parent_curve_tables.json')
def tables():
    global _TABLES
    if _TABLES is None:
        _TABLES = json.load(open(PATH))['tables']
        # SUB-LST TABLES (Gregg 2026-09-27: derived for the cube-based sub-LST chain, with elevation bands) live in their
        # own file, named by P3_TABLE_EXTRA and merged here; a named file that is missing REFUSES.  Unset = unchanged.
        _extra = os.environ.get('P3_TABLE_EXTRA', '')
        if _extra:
            if not os.path.exists(_extra):
                raise RuntimeError(f'[table] P3_TABLE_EXTRA={_extra} does not exist - REFUSING')
            _TABLES = dict(_TABLES); _TABLES.update(json.load(open(_extra))['tables'])
    return _TABLES
_RECORD_ONLY_SAID = set()
DEEP_V_FAINT_S = 20.0   # Gregg 2026-09-28 - see table_for
def table_for(stokes, band):
    """The table for THIS cadence (P3_CADENCE: deep default, or 10min). Contract step 74 (Gregg 2026-09-09 (d),
    2026-09-11 (c)): at 10 minutes the deep-calibrated table is NEVER applied (it over-excludes 10-15 per cent of
    bright I injections at that cadence); a missing 10-minute table REFUSES unless P3_TABLE_RECORD_ONLY=1 declares
    a record-only pass (the first production pass and the battery, whose tables are derived from the harvest
    afterwards and re-gated offline) - then nothing is removed and the choice is printed once per band."""
    cad = os.environ.get('P3_CADENCE', 'deep')
    key = f"{os.environ.get('P3_TABLE_PREFIX') or cad}_{stokes}_{band}"   # P3_TABLE_PREFIX=sublst (2026-09-27); unset = cadence
    rec = tables().get(key)
    if rec:
        tab = [tuple(t) for t in rec['table']]
        # DEEP STOKES V FAINT-PARENT ENTRIES DROPPED (Gregg 2026-09-28: "Drop them for now ... We can always revisit if my
        # labeling of data later motivates it"): bins for Stokes I parents at or below 20x the V noise (bins ending <= 20)
        # are not applied. Leakage of a few per cent cannot turn such a parent into a 5-sigma V candidate, and a zone around
        # a faint I source removes real circularly polarised emitters that are themselves faint I sources. Deep only (the
        # 10-minute tables drop them at their own re-derivation, 2026-09-26); the derived table file is left intact.
        if key.startswith('deep_V_') or key.startswith('deep_V-multi_'):   # 2026-10-08: the multiples tables too (as removals)
            tab = [t for t in tab if t[1] > DEEP_V_FAINT_S]
        return tab
    if cad == 'deep':
        return []
    if os.environ.get('P3_TABLE_RECORD_ONLY') == '1':
        if key not in _RECORD_ONLY_SAID:
            _RECORD_ONLY_SAID.add(key)
            print(f'  [table] {key}: no 10-minute table - RECORD-ONLY pass (P3_TABLE_RECORD_ONLY=1): nothing removed; '
                  f'the table is derived from this harvest and applied offline', flush=True)
        return []
    raise RuntimeError(f'[table] {key}: no 10-minute bright-parent table and P3_TABLE_RECORD_ONLY is not set - '
                       f'REFUSING (contract step 74: the deep table is never applied at 10 minutes)')
def _uv(ra, dec):
    r, d = np.radians(ra), np.radians(dec)
    return np.stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)], -1)
# CROSS-MATCH EXEMPTION (Gregg 2026-09-06 ~11:1x UT, 'Agreed - implement the cross-match exemption'): the
# table is a sky-area cut for the BLIND search; a position of a standing cross-match sample (Hot/Warm
# Jupiters, 10 pc, 25 pc, flare/UCD, ATNF pulsars, Sydney stars) inside a parent's exclusion zone is NOT
# removed - it is kept with the note 'table-exempt: xm <sample>:<name>' and judged by the cross-match
# E statistic and forced photometry instead. Radius: one beam FWHM of the cell. P3_TABLE_XM_EXEMPT=0 disables.
_XM = None
_XM_SAMPLES = ('Hot_Warm_Jupiters', '10pc', '25pc', 'flare_ucd', 'pulsars_atnf', 'sydney_stars')
_XM_DIR = '/lustre/gh/main/clv15'
def _xm_targets():
    global _XM
    if _XM is None:
        import csv
        pts, names = [], []
        for smp in _XM_SAMPLES:
            fp = os.path.join(_XM_DIR, f'{smp}.csv')
            if not os.path.exists(fp):
                continue
            with open(fp, encoding='utf-8-sig') as fh:
                for r in csv.DictReader(fh):
                    try:
                        pts.append((float(r['ra_current']), float(r['dec_current']))); names.append(f"{smp}:{r.get('common_name', '')}")
                    except (KeyError, TypeError, ValueError):
                        continue
        arr = np.asarray(pts, float).reshape(-1, 2)
        _XM = (cKDTree(_uv(arr[:, 0], arr[:, 1])) if len(arr) else None, names)
    return _XM
def xm_exempt(ra, dec, beam_deg):
    """(mask, names) of candidate positions within one beam FWHM of a standing-sample target."""
    ra = np.atleast_1d(np.asarray(ra, float)); dec = np.atleast_1d(np.asarray(dec, float))
    m = np.zeros(len(ra), bool); nm = [''] * len(ra)
    if os.environ.get('P3_TABLE_XM_EXEMPT', '1') == '0' or not (beam_deg and beam_deg > 0):
        return m, nm
    tree, names = _xm_targets()
    if tree is None:
        return m, nm
    chord = 2 * np.sin(np.radians(beam_deg) / 2)
    pos = _uv(ra, dec)
    d, i = tree.query(pos, k=1, distance_upper_bound=chord)
    for j in np.where(np.isfinite(d))[0]:
        m[j] = True; nm[j] = names[int(i[j])]
        # 2026-09-27 TIE FIX: the same star sits at an IDENTICAL position in several samples (10 pc stars are also 25 pc
        # rows), and k=1 returned whichever copy the tree yielded - so rebuilding Hot_Warm_Jupiters.csv (2026-09-26)
        # silently flipped Struve 2398 A and Gaia DR3 2091177593123254016 from their 10 pc copy (exempting) to their
        # 25 pc copy (not exempting). Among targets at the nearest distance, an exempting sample wins; a farther target
        # never displaces the nearest one (that would widen the 2026-09-20 rule).
        ties = [k for k in tree.query_ball_point(pos[j], d[j] + 1e-9)
                if names[k].split(':', 1)[0] in XM_EXEMPT_SAMPLES]
        if ties:
            nm[j] = names[ties[0]]
    return m, nm
import re as _re_mod
_re_S = _re_mod.compile(r'parent S=(\d+)')
# Gregg 2026-09-28: "No need to have the bright source exemption for any sample aside from pulsars" - the HWJ and 10 pc
# exemptions of 2026-09-20 are withdrawn (those samples are measured by forced photometry instead); pulsars keep their
# own exemption below. Cross-matches are still NOTED on the removal ('NOT exempting').
XM_EXEMPT_SAMPLES = set()
XM_EXEMPT_MAX_S = 20.0                              # Gregg 2026-09-20: master source must be below 20 sigma
ELEV_BANDS = [tuple(float(x) for x in b.split('-')) for b in os.environ.get('P3_TABLE_ELEV_BANDS', '25-35,35-50,50-90').split(',')]


def _lm(ra, dec, pc):
    """(N, 3) direction cosines (l, m, 0) about the image phase centre pc = (RA, Dec) deg: the SIN image plane, where a
    native pixel is |CDELT| and the beam has one size at every elevation (2026-09-30, Gregg "go on step 1")."""
    r, d = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float)); r0, d0 = np.radians(pc[0]), np.radians(pc[1])
    l = np.cos(d) * np.sin(r - r0); m = np.sin(d) * np.cos(d0) - np.cos(d) * np.sin(d0) * np.cos(r - r0)
    return np.stack([l, m, np.zeros_like(l)], -1)


def table_metric(key):
    """The distance a table was DERIVED in, recorded on the installed table: 'sky' (great-circle angle; every table installed
    before 2026-09-30, and any record without the field) or 'image-pixel' (direction cosines about the image phase centre).
    The gate measures in the same distance or refuses."""
    return (tables().get(key) or {}).get('metric', 'sky')


def _metric_fns(metric, phase_centre):
    if metric == 'sky':
        return _uv, (lambda d_: 2 * np.arcsin(np.clip(d_ / 2, 0, 1)) * 180 / np.pi)
    if metric == 'image-pixel':
        if phase_centre is None:
            raise RuntimeError('[table] table derived in the image-pixel metric but no image phase centre given - REFUSING')
        return (lambda r_, d_: _lm(r_, d_, phase_centre)), (lambda d_: np.degrees(d_))
    raise RuntimeError(f'[table] unknown table metric {metric!r} - REFUSING')


def _bands(el, n):
    """The elevation band ('el25-35', ...) of each of n candidates by the elevation el (deg), 'all' outside every band."""
    el = np.atleast_1d(np.asarray(el, float))
    lab = np.array(['all'] * n, dtype=object)
    for lo, hi in ELEV_BANDS:
        lab[(el >= lo) & (el < hi)] = 'el%g-%g' % (lo, hi)
    return lab


def removals(stokes, band, parents_radec_flux, frame_rms_jy, beam_deg, ra, dec, elev=None, _tab=None, phase_centre=None,
             _metric=None, band_elev=None):
    """(removed: bool array, note: list[str]) for candidate positions ra/dec (deg).
    parents_radec_flux: array (N,3) of RA, Dec, peak flux (Jy) of the cell's I master catalog.
    ELEVATION BANDS (Gregg 2026-09-27, sub-LST: 25-35, 35-50, >50 deg): with P3_TABLE_ELEV=1 and elev (deg, one per
    candidate) given, each candidate uses the table <prefix>_<Stokes>_<band>_el<lo>-<hi> of its elevation band when
    that table was installed, else the all-elevation table (the install step leaves out an elevation table that
    measured no bin above the 20-candidate excess guard - the fallback Gregg approved).  Default: unchanged.
    band_elev (deg, one per candidate): the elevation that chooses the band when it is not elev (removal_rules.
    deep_table_key); elev stays the candidate's own for the pulsar test below.  None: elev.
    DISTANCE METRIC (2026-09-30): each table carries the metric it was derived in (table_metric); an 'image-pixel' table
    measures separations in direction cosines about phase_centre (the caller's image phase centre, REFUSED when absent);
    'sky' tables are unchanged.  The pulsar and cross-match exemptions stay in sky angle (they compare catalogue
    positions)."""
    ra = np.atleast_1d(np.asarray(ra, float)); dec = np.atleast_1d(np.asarray(dec, float))
    # 2026-10-07 (rulings audit): ON BY DEFAULT for every caller that passes an elevation (the deep search and the deep conformance -
    # Gregg 2026-10-04 "Yes on 1", 2026-10-06 "2. yes"); it needed P3_TABLE_ELEV=1 set by hand, so a default run silently dropped the
    # ruling. P3_TABLE_ELEV=0 turns it off for a comparison run only. The 10-minute conformance computes an elevation only when the
    # variable is set explicitly, so the snapshot / sub-LST behaviour is unchanged.
    if _tab is None and elev is not None and os.environ.get('P3_TABLE_ELEV', '1') == '1':
        elev = np.atleast_1d(np.asarray(elev, float))
        cut = np.zeros(len(ra), bool); note = [''] * len(ra)
        pre = os.environ.get('P3_TABLE_PREFIX') or os.environ.get('P3_CADENCE', 'deep')
        base = table_for(stokes, band); base_metric = table_metric(f'{pre}_{stokes}_{band}')
        lab = _bands(elev if band_elev is None else band_elev, len(ra))
        for L in sorted(set(lab)):
            idx = np.where(lab == L)[0]
            rec = tables().get(f'{pre}_{stokes}_{band}_{L}') if L != 'all' else None
            tab = [tuple(t) for t in rec['table']] if rec else base
            if rec and f'{pre}_{stokes}'.startswith('deep_V'):   # the 2026-09-28 deep V faint-parent drop, as table_for (2026-10-06)
                tab = [t for t in tab if t[1] > DEEP_V_FAINT_S]
            # 2026-10-13 (refactor chat M16, verified): the candidates' elevations go into the per-band call, so the pulsar 'must be
            # the parent' test (R-...-PULSAR-MUST-BE-THE-PARENT, Gregg 2026-09-28) uses each candidate's own systematic, not the
            # 30-deg fallback (_tab is set here, so the call does not split by elevation again)
            c_, n_ = removals(stokes, band, parents_radec_flux, frame_rms_jy, beam_deg, ra[idx], dec[idx], elev=elev[idx], _tab=tab,
                              phase_centre=phase_centre, _metric=(rec.get('metric', 'sky') if rec else base_metric))
            for j, cj, nj in zip(idx, c_, n_):
                cut[j] = bool(cj); note[j] = (f'[{L if rec else "all-elevation"}] ' + nj) if nj else ''
        return cut, note
    cut = np.zeros(len(ra), bool); note = [''] * len(ra)
    tab = _tab if _tab is not None else table_for(stokes, band)
    if _metric is None:
        _metric = table_metric(f"{os.environ.get('P3_TABLE_PREFIX') or os.environ.get('P3_CADENCE', 'deep')}_{stokes}_{band}")
    _to, _ang = _metric_fns(_metric, phase_centre)
    par = np.asarray(parents_radec_flux, float).reshape(-1, 3)
    # 2026-09-20 INCIDENT FIX (Gregg's 3C 219 / 3C 327 cases): PyBDSF parent lists carry Gaussians with NaN positions;
    # a cKDTree built on points containing NaN returns WRONG nearest neighbours silently, so every flux bin holding such a
    # row missed its real parents and the gate let candidates on bright sources through. Non-finite parents cannot be
    # used and are dropped here; the count is exposed for the caller's log.
    _fin = np.isfinite(par).all(axis=1)
    removals.n_nonfinite_parents = int((~_fin).sum())
    par = par[_fin]
    if not tab or not len(par) or not (frame_rms_jy and frame_rms_jy > 0) or not (beam_deg and beam_deg > 0):
        return cut, note
    S = par[:, 2] / frame_rms_jy
    okc = np.isfinite(ra) & np.isfinite(dec)
    pos = _uv(np.where(okc, ra, 0.0), np.where(okc, dec, 0.0))
    posm = _to(np.where(okc, ra, 0.0), np.where(okc, dec, 0.0))      # the table's own distance (= pos for 'sky')
    s_top = max(t[1] for t in tab)
    for s_lo, s_hi, R in tab:
        m = (S >= s_lo) & ((S < s_hi) if s_hi < s_top else np.ones(len(S), bool))
        if not m.any():
            continue
        d, i = cKDTree(_to(par[m, 0], par[m, 1])).query(posm, k=1)
        sep_bw = _ang(d) / beam_deg
        hit = (sep_bw < R) & okc
        _unit = 'bw' if _metric == 'sky' else 'bw (image-pixel)'
        for j in np.where(hit & ~cut)[0]:
            note[j] = f'table: parent S={S[m][i[j]]:.0f} at {sep_bw[j]:.2f} {_unit} < {R:.2f} (bin {s_lo:g}-{s_hi:g})'
        cut |= hit
    # R-XMATCH-EXEMPT-HWJ-10PC-ONLY-BELOW-20SIGMA (Gregg 2026-09-20, 'Proposed replacement approved'): a cross-match can
    # exempt a candidate from the table only when the parent that triggered the cut is below 20 sigma (S < 20, parent peak
    # over the frame rms) and only for the Hot/Warm Jupiter and 10 pc samples. Supersedes R-XMATCH-SAMPLE-POSITIONS-EXEMPT-
    # FROM-TABLE (2026-09-06: any of six samples, any parent brightness).
    xm, xn = xm_exempt(ra, dec, beam_deg)
    _S_hit = np.full(len(ra), np.nan)
    for j in np.where(cut)[0]:
        _m = _re_S.search(note[j]); _S_hit[j] = float(_m.group(1)) if _m else np.nan
    for j in np.where(cut & xm)[0]:
        _smp = xn[j].split(':', 1)[0]
        if _smp in XM_EXEMPT_SAMPLES and np.isfinite(_S_hit[j]) and _S_hit[j] < XM_EXEMPT_MAX_S:
            note[j] = f'table-exempt: xm {xn[j]}, parent S={_S_hit[j]:.0f} < {XM_EXEMPT_MAX_S:g} (would remove: {note[j]})'; cut[j] = False
        else:
            note[j] = f'{note[j]}; xm {xn[j]} NOT exempting (only pulsars exempt, Gregg 2026-09-28)'
    # PULSARS ARE KEPT (Gregg 2026-09-24: parent scintillation and intrinsic parent variability may be excluded, "although
    # pulsars in the latter category are welcome to include"). A candidate the table would remove is kept when an ATNF
    # pulsar lies within one beam of the target image - at ANY parent brightness, since the pulsar is the parent. Searched
    # separately from xm_exempt, which reports only the nearest standing-sample target.
    # TIGHTENED (Gregg 2026-09-28, "Makes sense", on ledger CORRECTION-10H-ONSOURCE-PULSAR-ASSOCIATIONS-MOSTLY-SPURIOUS: at
    # 10h the 1-beam test kept 234 detections of which only B0950+08's 74 were the pulsar - the rest sat on unrelated Master
    # sources 10-31 arcmin from a pulsar). The exemption now requires that the pulsar IS the parent: EVERY Master source
    # whose zone removes the candidate must agree with the pulsar's position at the association operating point,
    # separation <= K_PSR x sigma_parent, sigma_parent = hypot(0.42 x beam / max(S, 5), systematic) (Gregg's method; the
    # systematic from p3s3_astrom.sys_arcmin at the candidate's elevation, or the lowest-elevation value when not given -
    # the setting most generous to a pulsar). The candidate itself must still lie within 1 beam of the pulsar.
    if cut.any():
        pt, pn = _psr_targets()
        if pt is not None:
            chord = 2 * np.sin(np.radians(beam_deg) / 2)
            _el = None if elev is None else np.atleast_1d(np.asarray(elev, float))
            for j in np.where(cut & okc)[0]:
                k = pt.query_ball_point(pos[j], chord)
                if not k:
                    continue
                trig = _triggering_parents(tab, par, S, posm[j], beam_deg, *((_to, _ang) if _metric != 'sky' else ()))
                psr_uv = _psr_uv()[k]
                ok_all, worst = True, 0.0
                sysd = _sys_arcmin(band, None if _el is None or j >= len(_el) else _el[j])
                for (tra, tdec, tS) in trig:
                    sig = np.hypot(0.42 * beam_deg * 60.0 / max(tS, 5.0), sysd)
                    sep = np.degrees(2 * np.arcsin(np.clip(np.linalg.norm(psr_uv - _uv(np.array([tra]), np.array([tdec]))[0], axis=1) / 2, 0, 1))).min() * 60.0
                    worst = max(worst, sep / (K_PSR * sig))
                    ok_all &= sep <= K_PSR * sig
                if trig and ok_all:
                    note[j] = f'table-exempt: ATNF pulsar {pn[k[0]]} is the parent (every triggering parent within {K_PSR} sigma of it; Gregg 2026-09-24/28; would remove: {note[j]})'
                    cut[j] = False
                else:
                    note[j] = f'{note[j]}; ATNF pulsar {pn[k[0]]} within 1 beam NOT exempting: a triggering parent is not the pulsar ({worst:.1f} x the {K_PSR}-sigma radius; Gregg 2026-09-28)'
    return cut, note


K_PSR = 3.034          # the association operating point (99th percentile of the Rayleigh distribution)


def table_inputs(stokes, band, parents_radec_flux, frame_rms_jy, beam_deg, ra, dec, elev=None, phase_centre=None,
                 band_elev=None):
    """What the table measured at each candidate, for the gate ledger (2026-10-17; Gregg: "I may ask for the parameters of the
    bright source table to be applied as a tunable filter"; "It would obviously be most expedient if all the information to
    do any additional removal/filtering was fully available to you *without* any redo of the search!"). One dict per
    candidate, the table chosen exactly as removals chooses it (the candidate's elevation-band table when installed, else the
    all-elevation one, by band_elev when given; the same metric, flux bins and deep-V faint-parent drop):
      table_key          the table applied;
      table_margin       min over the table's flux bins of (separation to that bin's nearest parent) / (the bin's radius), in
                         the table's own metric. removals cuts exactly when it is < 1, before the cross-match and pulsar
                         exemptions (which its note records); a filter that scales every radius by k removes when < k;
      table_parent_S, table_parent_sep_bw, table_R, table_bin   the binding bin: its nearest parent's S (peak / frame rms) and
                         separation (beam widths), the bin's radius and its S range;
      table_frame_rms_jy the frame rms the S values are relative to.
    Values are None where removals evaluates nothing (no table, no finite parent, no rms or beam, a non-finite position)."""
    ra = np.atleast_1d(np.asarray(ra, float)); dec = np.atleast_1d(np.asarray(dec, float))
    n = len(ra)
    rms = float(frame_rms_jy) if frame_rms_jy and frame_rms_jy > 0 else None
    out = [dict(table_key='', table_margin=None, table_parent_S=None, table_parent_sep_bw=None, table_R=None, table_bin='',
                table_frame_rms_jy=rms) for _ in range(n)]
    pre = os.environ.get('P3_TABLE_PREFIX') or os.environ.get('P3_CADENCE', 'deep')
    base_key = f'{pre}_{stokes}_{band}'
    groups = [(np.arange(n), base_key, None)]                  # (candidate indices, key, installed band-table record or None)
    if elev is not None and os.environ.get('P3_TABLE_ELEV', '1') == '1':
        lab = _bands(elev if band_elev is None else band_elev, n)
        groups = []
        for L in sorted(set(lab)):
            rec = tables().get(f'{base_key}_{L}') if L != 'all' else None
            groups.append((np.where(lab == L)[0], f'{base_key}_{L}' if rec else base_key, rec))
    par = np.asarray(parents_radec_flux, float).reshape(-1, 3)
    par = par[np.isfinite(par).all(axis=1)]
    if not len(par) or rms is None or not (beam_deg and beam_deg > 0):
        return out
    S = par[:, 2] / rms
    for idx, key, rec in groups:
        if not len(idx):
            continue
        if rec:
            tab = [tuple(t) for t in rec['table']]
            if f'{pre}_{stokes}'.startswith('deep_V'):        # as removals: the 2026-09-28 deep V faint-parent drop
                tab = [t for t in tab if t[1] > DEEP_V_FAINT_S]
            metric = rec.get('metric', 'sky')
        else:
            tab, metric = table_for(stokes, band), table_metric(base_key)
        for j in idx:
            out[j]['table_key'] = key
        if not tab:
            continue
        _to, _ang = _metric_fns(metric, phase_centre)
        r_, d_ = ra[idx], dec[idx]
        okc = np.isfinite(r_) & np.isfinite(d_)
        posm = _to(np.where(okc, r_, 0.0), np.where(okc, d_, 0.0))
        s_top = max(t[1] for t in tab)
        best = np.full(len(idx), np.inf)
        bS, bsep, bR = (np.full(len(idx), np.nan) for _ in range(3))
        bbin = [''] * len(idx)
        for s_lo, s_hi, R in tab:
            m = (S >= s_lo) & ((S < s_hi) if s_hi < s_top else np.ones(len(S), bool))
            if not m.any():
                continue
            dd, ii = cKDTree(_to(par[m, 0], par[m, 1])).query(posm, k=1)
            sep_bw = _ang(dd) / beam_deg
            ratio = sep_bw / R
            upd = okc & (ratio < best)
            best[upd], bS[upd], bsep[upd], bR[upd] = ratio[upd], S[m][ii[upd]], sep_bw[upd], R
            for k in np.where(upd)[0]:
                bbin[k] = f'{s_lo:g}-{s_hi:g}'
        for k, j in enumerate(idx):
            if np.isfinite(best[k]):
                out[j].update(table_margin=round(float(best[k]), 4), table_parent_S=round(float(bS[k]), 1),
                              table_parent_sep_bw=round(float(bsep[k]), 3), table_R=round(float(bR[k]), 3), table_bin=bbin[k])
    return out


def _sys_arcmin(band, el):
    import sys as _sys
    if '/lustre/gh/main/exopipe_ops' not in _sys.path:
        _sys.path.insert(0, '/lustre/gh/main/exopipe_ops')
    import p3s3_astrom as _A
    return float(_A.sys_arcmin(band, 30.0 if el is None or not np.isfinite(el) else float(el)))


def _triggering_parents(tab, par, S, p_uv, beam_deg, _to=None, _ang=None):
    """[(ra, dec, S)] of every parent whose table zone contains the position (p_uv: the position in the table's metric,
    a unit vector for 'sky'; _to/_ang: that metric's position and distance functions, default sky)."""
    _to = _to or _uv
    _ang = _ang or (lambda d_: np.degrees(2 * np.arcsin(np.clip(d_ / 2, 0, 1))))
    out = []
    if not tab or not len(par):
        return out
    s_top = max(t[1] for t in tab)
    for s_lo, s_hi, R in tab:
        m = (S >= s_lo) & ((S < s_hi) if s_hi < s_top else np.ones(len(S), bool))
        if not m.any():
            continue
        pm = par[m]; sm = S[m]
        sep_bw = _ang(np.linalg.norm(_to(pm[:, 0], pm[:, 1]) - p_uv, axis=1)) / beam_deg
        for i in np.where(sep_bw < R)[0]:
            out.append((float(pm[i, 0]), float(pm[i, 1]), float(sm[i])))
    return out


_PSR_UV = None
def _psr_uv():
    global _PSR_UV
    if _PSR_UV is None:
        pt, _ = _psr_targets()
        _PSR_UV = np.asarray(pt.data) if pt is not None else np.zeros((0, 3))
    return _PSR_UV


_PSR = None
def _psr_targets():
    """(cKDTree of unit vectors, names) of the ATNF pulsar sample (clv15/pulsars_atnf.csv)."""
    global _PSR
    if _PSR is None:
        import csv
        fp = os.path.join(_XM_DIR, 'pulsars_atnf.csv')
        pts, names = [], []
        if os.path.exists(fp):
            for r in csv.DictReader(open(fp)):
                try:
                    pts.append((float(r['ra_current']), float(r['dec_current']))); names.append(r['common_name'])
                except (KeyError, ValueError):
                    pass
        _PSR = (cKDTree(_uv(np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))), names) if pts else (None, [])
    return _PSR
