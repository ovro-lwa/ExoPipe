#!/usr/bin/env python3
"""
phase3_deep.py — production DEEP transient search (wideband + subband).

Per (lst, scope): reuse B's deep co-add masters (coadd_final/) and B's
flux-scaled + flow-aligned deep epochs (subtracted/{date}_{I,V}_clean). Apply
the VALIDATED ×2-upflow refinement (the one step B's stored residuals skip —
it removes the sub-pixel-misalignment dipoles, the dominant FP class) against
the master, direct-subtract, striation-clean -> residual; then the production
I/V identification -> morphology veto -> survey catalog. No co-add, no
flux-scaling, no native subtraction is redone — only the ×2 refine + detect.

I = direct + sigma_stack + veto;  V = signed ±V + 20×I rule, SAME ×2 flow as I.
"""
from exopipe.phase3.config import coadd_root
from exopipe.phase3.core import placement
import os, sys, glob, re, subprocess, time, csv, fcntl
_ARGV = list(sys.argv)        # captured before lab imports that reset sys.argv
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from exopipe.phase3.lib.masters.coadd import apply_flow_field, build_striation_model
from exopipe.phase3.lib.search import parent_curve_table as _PCT
from exopipe.phase3.lib.search import wideband_admission as _WBA
from exopipe.phase3.lib.search.identification import (build_sigma_stack, run_identification_i,
                             run_identification_v, STRIATION_WINDOW_DEG)
from exopipe.phase3.core.residuals import fft_upsample2, fft_decimate2, write_up_fits
from exopipe.phase3.core.fitting import fit_empirical_beam
from exopipe.phase3.phase3_tenmin import _det_header
from exopipe.phase3.lib.search import veto as pv
from exopipe.phase3.lib.search import candidates as pc
from exopipe.phase3.lib.search import search_v as sv2
from astropy.coordinates import SkyCoord as _SC
_ATEAM_COORDS = _SC([sv2.CONFIG['A_TEAM'][k]['coord'].ra.deg
                     for k in sv2.CONFIG['A_TEAM']],
                    [sv2.CONFIG['A_TEAM'][k]['coord'].dec.deg
                     for k in sv2.CONFIG['A_TEAM']], unit='deg')
from scipy.ndimage import uniform_filter
from astropy.time import Time
from astropy.coordinates import get_body, SkyCoord
from exopipe.phase3.lib.masters.coadd import OVRO_LOC, load_exclusions, is_excluded, refuse_archive_frequency_rewrite

# ── FINAL V-deep search inventory (Gregg 2026-06-30; minimal veto, no silent gates) ──
# Applied IN-ORDER, all enforced by construction here (no hand-run side scripts):
#   masks: horizon / A-team / <20deg elevation (NOT searched -> excluded, not "missed")
#   BDSF extraction at CANDIDATE_SIGMA (=5)
#   WRITE FLOOR: local-SNR >= 5  (retain >=5sigma for repeaters/cross-match)
#   drop two-stage-QA outlier epochs   (ledger problem 9)
#   mstruct gate: |local_snr| >= 5*max(mstruct,1) on the destriped deep V master  -- the
#       SOLE structure veto; carries the FP rejection (veto-ROC 2026-06-30)
#   morphology veto (apply_veto: bilobe/ghost + axis-ratio/size) -- helps Green, ~free in Red
#   Jupiter ephemeris veto, Red + Full 5deg (mstruct can't catch a moving source)
# REMOVED 2026-06-30 (veto-ROC): the 20x I-leakage rule -- zero marginal FP value over
#   mstruct at high mult, severe injection loss at low mult (Red 20x: 103 inj lost / cell).
#   run_identification_v(i_leakage_mult=None) => OFF.
# NOT A GATE: corrupt-epoch count is RECORDED per row (n_v_epoch), never dropped (Gregg
#   2026-06-30 reverted the old drop). sstack is QUOTED (info-only), not gated.
SIGMA_MSTRUCT = 5.0
STRIATION_WINDOW_BEAMS = 8.0   # R-STRIATION-WINDOW-APPROVED-8BEAMS (2026-08-25)
JUPITER_VETO_DEG = {'Red': 5.0, 'Green': 0.5, 'Blue': 0.5, 'Full': 5.0}
# A-team veto stage: historical 2.0 deg / 5 sources kept for reference;
# the RATIFIED table (PHASE3_ARCHITECTURE.md §10.1 Card 6, 2026-08-11) is ONE
# six-source list (adds Her A — absent by omission, not ruling), V radius
# 3.0 deg / I radius 5.0 deg, strictly DOWNSTREAM of mstruct (G-03: no
# pre-detection blank). The V redo path (G-09, Gregg 2026-08-21) uses the
# ratified table below.
ATEAM_VETO_DEG = 2.0
ATEAM_VETO_DEG_V = 3.0
ATEAM_VETO_DEG_I = 5.0        # Card 6 ratified table; I downstream veto landed 2026-09-04
# Gaussian-fit SIZE removal above 8 sigma (Gregg 2026-09-04: 2.5 beams; Card 9
# allowance: fitted FWHM minus its 1-sigma uncertainty, against the EPOCH's own
# beam major axis from its Stage-1 product header). 2.0-2.5 beams flagged only.
# TIGHTENED 2026-09-08 (Gregg approved) from 2.5 after FIX-DEEP-V-SIZE-UNITS: the old floor
# was loose because Stokes V's fitted sizes were inflated by sec(zenith angle) (the SIN-projection
# units bug) and the constant is shared by both Stokes. With units correct, real unresolved field
# sources sit at p99 = 1.45 beams and every known real transient at 0.76-1.31.
SIZE_FLOOR_BEAMS = float(os.environ.get('P3_SIZE_FLOOR_BEAMS', '1.5'))
SIZE_FLAG_BEAMS = 1.3
SANITY_I_X = float(os.environ.get('P3_SANITY_I_X', '3.0'))   # I-only search sanity gate (Gregg 2026-09-05)
# WAVE2 B-30 (Gregg 2026-10-14, R-GREGG-20261014-REFACTOR-DECISIONS-LIST-RECOMMENDATIONS: the refactor chat's recommendation): the
# cell-median gates' minimum counts, named (production's literal 5 each; config search_detect / search_sublst); a gate skipped
# for want of them is COUNTED in the unit record (fallbacks.SEARCH_GATE_SKIP_FALLBACK), never refused (Gregg 2026-09-11 "Waive
# the floor. I want a complete Masters set")
SANITY_MIN_NIGHTS = int(os.environ.get('P3_SANITY_MIN_NIGHTS', '5'))      # the I (qa3) and V (frame rms) sanity gates
SEARCH_TIER_MIN = int(os.environ.get('P3_SEARCH_TIER_MIN', '5'))          # the search-tier gate, per Stokes (frames at 10 min)
BEAM_GATE_MIN_NIGHTS = int(os.environ.get('P3_BEAM_GATE_MIN_NIGHTS', '5'))   # the search's beam gate


def _same_state_refused_v(base):
    """B-03 (a), same-state (WAVE2): the nights whose V input the masters build refused, from the cell's record
    <base>/refusals_input.csv (lib/masters/input_resolver.py): such a night has no V epoch / residual by rule, so its I search
    is not refused for the missing V product. Empty when the cell has no record (production: nothing is refused)."""
    p = os.path.join(base, 'refusals_input.csv')
    if not os.path.exists(p):
        return set()
    with open(p, newline='') as f:
        return {r['date'] for r in csv.DictReader(f) if r.get('product') == 'V'}


def _enough(n, need, what, count=True, perhour=False):
    """WAVE2 B-30: True when a cell-median gate has its minimum count ``need``; else the skip is counted (never refused) -
    ``count`` False: the gate guards no search of this unit (another Stokes' gate in a one-Stokes unit), nothing counted.
    ``perhour`` (a deep append, included_dates): the skip is counted under its own key, fallbacks.SEARCH_GATE_SKIP_PERHOUR_FALLBACK."""
    if n >= need:
        return True
    if not count:
        return False
    from exopipe.phase3.core import fallback
    if perhour:                                    # PER-HOUR: the base's recorded population is below the minimum
        fallback.site('fallbacks.SEARCH_GATE_SKIP_PERHOUR_FALLBACK', f'{what}: {n} (needs {need}) - the gate is skipped (an append; '
                      f'the population its base recorded)', n=1)
        return False
    fallback.site('fallbacks.SEARCH_GATE_SKIP_FALLBACK', f'{what}: {n} (needs {need}) - the gate is skipped', n=1)
    return False
ROWLINE_MIN = 5                                              # I finals on one pixel row +/-1 -> all removed (Gregg 2026-09-05)


def rowline_drop(finals, removed, min_n=None):
    """The ROW-LINE veto (Gregg 2026-09-05, ratified; Stokes I and V each on its own): the indices of ``finals`` (one Stokes,
    one epoch) within +/-1 pixel row of a row that holds ``min_n`` (ROWLINE_MIN) or more of the epoch's detections.
    The line is COUNTED IN PRODUCTION'S ORDER (Gregg 2026-12-18, option (d), "All approved.": "as production did", archived
    and new nights sharing one count): production's search ran its row line after its own gates (morphology, mstruct, size,
    the Jupiter / Moon / A-team vetoes, V's v110) and BEFORE the rules the v2 search runs inside it that production ran later
    (the elevation floor and the Jupiter track - B-02 - and the bright-source table, in its catalog step). The count is over
    the finals AND ``removed``: the epoch's detections the elevation floor, the Jupiter track or the table removed (a V one
    only when v110 keeps it, as production judged it before its line). Which rules run is unchanged: a removal keeps its
    rule's verdict, and only finals are removed by the line. Where none of those rules removes anything (the table record-
    only and no B-02 rules: deep under production's rules, the 10-minute cadence's sub-LST tier) the count is the finals'."""
    min_n = ROWLINE_MIN if min_n is None else min_n
    ys = np.array([int(c['pix_y']) for c in list(finals) + list(removed)], int)
    drop = set()
    if len(ys) >= min_n:
        for y in set(ys.tolist()):
            m = np.where(np.abs(ys - y) <= 1)[0]
            if len(m) >= min_n:
                drop.update(i for i in m.tolist() if i < len(finals))
    return drop


AXIS_REMOVE = float(os.environ.get('P3_AXIS_REMOVE', '1.5'))   # Gregg 2026-09-05, tightened 09-08 (same reasoning)
AXIS_FLAG = 1.3
SIZE_SNR_GATE = 8.0
# Flood keying for the I 2-D curve (R-IVETO-FLOOD-CURVE-RATIFIED 2026-08-31):
# a night is a flood night when its post-mstruct I candidate count exceeds the
# 90th percentile of its band x tier population. Reference population frozen
# 2026-09-04 from the P3S2 run's v_deep_images.csv (n_after_morph, I rows,
# duplicates removed; wb=wideband deep, sb=subband deep): re-derive from P3S3
# after its Stage 2 and record the change. Blue p90 = 1 is degenerate (any
# night with >= 2 post-mstruct candidates keys the flood curve) - reported.
# RETIRED 2026-09-05/06 with the flood-night curve it keyed, and unused since; the measured per-Stokes
# per-band table replaced it. Kept only as the record of the calibrated deep values. Gregg 2026-09-13 on
# the 10-minute tier: "there is no threshold until we review battery results."
FLOOD_P90_POSTMSTRUCT = {('Red', 'wb'): 8, ('Green', 'wb'): 9, ('Blue', 'wb'): 1,
                         ('Full', 'wb'): 8, ('Red', 'sb'): 3, ('Green', 'sb'): 2,
                         ('Blue', 'sb'): 1}
_BAND_CLASS = {'18': 'Red', '23': 'Red', '27': 'Red', '32': 'Red', '36': 'Red',
               '41': 'Green', '46': 'Green', '50': 'Green', '55': 'Green',
               '59': 'Green', '64': 'Blue', '69': 'Blue', '73': 'Blue',
               '78': 'Blue', '82': 'Blue'}
_ATEAM6_COORDS = _SC(
    ['23h23m24s', '19h59m28s', '05h34m31s', '12h30m49s', '09h18m05.7s',
     '16h51m08.15s'],
    ['+58d48m54s', '+40d44m02s', '+22d00m52s', '+12d23m28s', '-12d05m44s',
     '+04d59m33.3s'])   # Cas A, Cyg A, Tau A, Vir A, Hya A, Her A
# Moon ephemeris removal veto, 15 arcmin, per-epoch evaluation MANDATORY
# (Card 7c RATIFIED 2026-08-11; the Moon moves ~0.5 deg/hr). All bands, deep.
MOON_VETO_DEG = 0.25
MAX_V_PER_EPOCH = 10        # threshold for the n_v_epoch HIGH-COUNT flag (NOT a drop)

# ── V-PARITY GATE LEDGER (Gregg 2026-07-11: "record everything for posterity") ──
# Mirrors the Stokes-I i_deep_ledger/i_deep_images pattern: EVERY identified
# >=5sigma candidate gets a ledger row with each gate's verdict (vetoed
# candidates were previously discarded); plus one per-image row of counts at
# each gate. Appended with an fcntl lock (parallel cells), into the run root
# next to master_catalog.csv. Cells searched before 2026-07-11 ~18:30 UTC
# predate this and have no rows (see run-root README_gate_ledger.txt).
GLED_COLS = ['lst', 'scope', 'stokes', 'date', 'ra', 'dec', 'pix_x', 'pix_y',
             'snr', 'peak_jy', 'morph_pass', 'veto_reason',
             'mstruct', 'mstruct_raw', 'pass_mstruct', 'sstack',
             'jupiter_deg', 'jupiter_veto', 'final', 'n_v_epoch', 'moon_deg',
             # 2026-09-04 additions (audit R-14, R-09, size ruling, I A-team):
             'global_snr', 'size_beams', 'size_flag', 'nearest_ateam',
             'fp_prediction',
             # 2026-09-08: the axis gate's own quantity and the size fit's 1-sigma, so a
             # removal can be re-adjudicated from the ledger without re-searching the cell
             'axis_norm', 'size_err_beams']
GLED_COLS_V1 = list(GLED_COLS)   # the 28 columns of every ledger written before 2026-10-17 (Run_P3S5 and earlier)
# 2026-10-17 (Gregg: "It would obviously be most expedient if all the information to do any additional removal/filtering was
# fully available to you *without* any redo of the search!"; "I may ask for the parameters of the bright source table to be
# applied as a tunable filter"): the bright-parent table's inputs on every row the table judged - the nearest parent
# (parent_jy, parent_off_beams, sky angle), the note of a cut, and parent_curve_table.table_inputs (the table applied, the
# binding bin's parent S and separation, its radius and S range, the margin = min over bins of separation / radius, which is
# < 1 exactly where the table cuts before its exemptions, and the frame rms S is relative to). Appended, so a reader by
# column position is unaffected; _append_locked refuses to append rows to a ledger written with another header.
GLED_COLS_TABLE = ['parent_jy', 'parent_off_beams', 'table_note', 'table_key', 'table_margin', 'table_parent_S',
                   'table_parent_sep_bw', 'table_R', 'table_bin', 'table_frame_rms_jy']
GLED_COLS = GLED_COLS_V1 + GLED_COLS_TABLE
_GLED_FP = GLED_COLS.index('fp_prediction')    # a V row the elevation floor / Jupiter track removed: its v110 verdict (row line)
from exopipe.phase3.lib.search.size_rule import GLED_COLS_SIZE   # WAVE2 SIZE-RULE: the size / axis rule's columns, written after GLED_COLS
_GLED_EXTRA = ()                                                # WAVE2 SIZE-RULE: by run_deep_cell - GLED_COLS_SIZE under 'envelope'
GIMG_COLS = ['lst', 'scope', 'stokes', 'date', 'n_ident5', 'n_after_morph',
             'n_after_mstruct', 'n_after_jupiter', 'n_final',
             'n_raw_floor', 'elev_min_deg']   # 2026-09-04: raw >=floor count; elevation gate
# P3_GATE_LEDGER_ONLY=1: write ONLY the gate-ledger CSVs, skip master_catalog
# + candidate cutouts. Used by the posterity BACKFILL over already-searched
# cells (Gregg 2026-07-11) so re-runs never duplicate catalog rows.
GATE_LEDGER_ONLY = os.environ.get('P3_GATE_LEDGER_ONLY', '') == '1'


def _elev_floor(stokes):
    """The elevation floor (deg) the detection mask of this Stokes actually used - recorded per night in v_deep_images.csv
    elev_min_deg (2026-10-07: it was a literal 20.0 whatever the floor was)."""
    if stokes == 'I':
        from exopipe.phase3.lib.search import search_i as _sitm
        return float(_sitm.CONFIG['MIN_ELEVATION'])
    return float(sv2.CONFIG['MIN_ELEVATION'])


# SEARCH-TIME TABLE RECORD-ONLY IN DEEP (2026-10-18, the refactor chat under Gregg's delegation R-GREGG-20261016-REFACTOR-
# DECIDES-BY-GOALS; deep chat ledger FINDING-DEEP-TABLE-APPLIED-TWICE-WITH-DIFFERENT-INPUTS-PULSAR-EXEMPTION-PUBLISH-ONLY): the
# table was derived with the cell-median frame rms and the night's target beam, which the publish pass (p3s2_conform) applies,
# with the pulsar exemption; the search applied it a second time with other inputs (this epoch's rms, the master's empirical
# beam) and no exemption. In deep the search's verdict is RECORDED (search_table_record.csv: verdict, note, inputs) and removes
# nothing; conform applies the table once. Other cadences unchanged.
STR_COLS = ['lst', 'scope', 'stokes', 'date', 'ra', 'dec', 'pix_x', 'pix_y', 'snr', 'verdict', 'note', 'frame_rms_jy', 'beam_deg',
            'applied']
# WAVE2 B-02 (step 3b, search_detect.REMOVAL_RULES 'once-in-search'): there the search IS the table's one application, with the
# inputs it was derived with (the table noise of the cell's admitted nights, the frame's BMAJ; the pulsar decisions in
# table_pulsar_decisions.csv) and no publish step applies it - each verdict is recorded with those inputs and applied = 1


def _str_row(lst, scope, stokes, d, c, verdict, note, rms, beam, applied):
    g = _gled_row(lst, scope, stokes, d, c, 1)
    return g[:9] + [int(bool(verdict)), note or '', rms, beam, int(bool(applied))]


def _append_locked(path, cols, rows):
    """Lock-serialized CSV append (same pattern as phase3_i_deep)."""
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lk = open(path + '.lock', 'w')
    fcntl.flock(lk, fcntl.LOCK_EX)
    try:
        new = not os.path.exists(path)
        if not new:
            # 2026-10-17: rows are appended only under their own header - a ledger written with another column set (an
            # older run resumed by newer code) is REFUSED, never extended with rows its header does not describe
            with open(path, newline='') as fh0:
                have = next(csv.reader(fh0), None)
            if have is not None and have != list(cols):
                raise RuntimeError(f'{path}: header has {len(have)} columns, these rows {len(cols)} ({cols[-1]!r} last) - '
                                   f'REFUSING to append rows the header does not describe')
        with open(path, 'a', newline='') as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(cols)
            w.writerows(rows)
    finally:
        fcntl.flock(lk, fcntl.LOCK_UN)
        lk.close()


# THE REFUSAL FILES' COLUMNS (2026-10-17, the deep chat's removal inventory: refusals/*.csv carry no header row). The files stay
# header-less - lib/catalog/conform_check and the ops readers index them by position - and refusals/COLUMNS.csv names each
# file's columns, in the order deep_search writes them (units as written: rms in mJy).
REFUSAL_COLUMNS = (
    ('_datadecisions_excluded.csv', 'lst,scope,date,attempt'),
    ('_phase2_excluded.csv', 'lst,scope,date,reason,attempt'),
    ('_nightimage_excluded.csv', 'lst,scope,date,attempt'),
    ('_epochgate_excluded.csv', 'lst,scope,date,attempt'),
    ('_sanity_I_excluded.csv', 'lst,scope,date,qa3_rms_mjy,cell_median_qa3_rms_mjy,attempt'),
    ('_sanity_excluded.csv', 'lst,scope,date,qa3_rms_mjy,cell_median_qa3_rms_mjy,attempt'),
    ('_searchtier_excluded.csv', 'lst,scope,date,stokes,stage1_rms,threshold,rule,attempt'),   # rule 'ratio2xmedian' since 2026-10-30
                                                                             # (production 702dd68); rows written before have no rule
                                                                             # column (7) - the attempt tag is the last column in both
    ('_wbmember_excluded.csv', 'lst,scope,date,stokes,member,reason,attempt'),   # R-GREGG-20261023-WIDEBAND-MEMBER-SEARCH-ADMISSION: one row per (member or image, reason)
    ('_stale_input_excluded.csv', 'lst,scope,date,why,attempt'),
    ('_beam_excluded.csv', 'lst,scope,date,beam_area_over_cell_median,threshold,attempt'),
    ('_sanity_V_excluded.csv', 'lst,scope,date,v_rms_mjy,cell_median_v_rms_mjy,attempt'),
    ('_daytime_excluded.csv', 'lst,scope,date,stokes,reason,attempt'),
    ('_extraction_I_excluded.csv', 'lst,scope,date,stokes,reason,attempt,utc'),
    ('_extraction_V_excluded.csv', 'lst,scope,date,stokes,reason,attempt,utc'),
)


def _refusal_columns(refdir):
    """Write <refdir>/COLUMNS.csv (file name suffix, its columns) once; an existing one is left as it is."""
    p = os.path.join(refdir, 'COLUMNS.csv')
    if os.path.exists(p):
        return
    tmp = f'{p}.part{os.getpid()}'
    with open(tmp, 'w', newline='') as fh:
        w = csv.writer(fh, lineterminator='\n')
        w.writerow(['file_suffix', 'columns'])
        w.writerows(REFUSAL_COLUMNS)
    os.replace(tmp, p)


def _table_and_inputs(cands, stokes, band, *args, **kw):
    """parent_curve_table.removals(stokes, band, *args, **kw), unchanged, and its inputs at each candidate
    (parent_curve_table.table_inputs, the same arguments) set on the candidate dicts for the gate ledger (2026-10-17)."""
    cut, note = _PCT.removals(stokes, band, *args, **kw)
    for c_, ti in zip(cands, _PCT.table_inputs(stokes, band, *args, **kw)):
        c_.update(ti)
    return cut, note


def _gled_row(lst, scope, stokes, d, c, morph_pass, reason='', pass_ms='',
              jup_veto='', final=0):
    snr = c.get('local_snr', c.get('snr', ''))
    ra = dec = ''
    if c.get('ra') is not None:
        ra, dec = round(float(c['ra']), 5), round(float(c['dec']), 5)
    elif c.get('coord') is not None:
        ra = round(float(c['coord'].ra.deg), 5)
        dec = round(float(c['coord'].dec.deg), 5)
    return [lst, scope, stokes, d, ra, dec,
            int(c.get('pix_x', -1)), int(c.get('pix_y', -1)),
            round(float(snr), 2) if snr != '' else '',
            round(float(c.get('flux', c.get('peak_jy', 0))), 3),
            int(morph_pass), reason,
            c.get('mstruct', ''), c.get('mstruct_raw', ''), pass_ms,
            c.get('sstack', ''), c.get('jupiter_deg', ''), jup_veto,
            int(final), c.get('n_v_epoch', ''), c.get('moon_deg', ''),
            (round(float(c['global_snr']), 2) if c.get('global_snr') not in (None, '') else ''),
            c.get('size_beams', ''), c.get('size_flag', ''),
            c.get('nearest_ateam', ''), c.get('fp_prediction', ''),
            c.get('axis_norm', ''), c.get('size_err_beams', '')] + \
        ['' if c.get(k) is None else c.get(k) for k in GLED_COLS_TABLE] + (   # WAVE2 SIZE-RULE: + the rule's columns
            [c.get(k, '') for k in _GLED_EXTRA])                                # WAVE2 SIZE-RULE: ('production': none)


def _master_structure_map(vm, bpix, win_beams=4.0, valid=None, report=None):
    """Local rms of the V master normalized to clean-sky (>=1). Inlined from
    combined_transient_list (which imports phase3_deep, so can't import back).

    valid : imaged-pixel mask. MUST BE SUPPLIED whenever `vm` is a DIFFERENCED array
        (problem-ledger P12, Gregg-approved 2026-08-18). The running-median striation
        model reproduces its input EXACTLY on ~0.8% of pixels, so inferring validity
        from `vm != 0` on a difference reads those pixels as unimaged and hands them
        the floor value 1.0 — which sets the gate to its weakest possible setting at
        precisely the positions the gate exists to protect. The default reproduces the
        historical behaviour and is correct only when `vm` is a master.
    report : optional dict; receives 'n_invalid' so callers can verify that the map
        agrees with the master about which pixels are imaged.
    """
    if not np.isfinite(bpix) or bpix <= 0:   # empirical-beam fit can return NaN (13h/14h Blue/Full)
        bpix = 7.0
    if valid is None:
        valid = np.isfinite(vm) & (vm != 0)
    if report is not None:
        report['n_invalid'] = int((~valid).sum())
    w = max(int(win_beams * bpix), 5)
    vf = np.where(valid, vm, 0.0); m1 = uniform_filter(vf, w); m2 = uniform_filter(vf * vf, w)
    locrms = np.sqrt(np.maximum(m2 - m1 * m1, 0)); n = locrms.shape[0]; q = n // 4
    cen = locrms[q:3 * q, q:3 * q]; sky = np.median(cen[cen > 0]) if np.any(cen > 0) else 1.0
    m = locrms / max(sky, 1e-9); m[~valid] = 1.0; return np.maximum(m, 1.0)


def _mstruct_validity_guard(report, vmask, mp, tag):
    """REFUSE (CLAUDE.md §3) if a structure map disagrees with its master about which
    pixels are imaged. Trips the moment the `valid=` argument is dropped again, which
    is how problem-ledger P12 went unnoticed: 0.6-1.0% of imaged pixels were silently
    reclassified as blank sky and handed the gate floor."""
    n_master = int((~vmask).sum())
    n_map = int(report.get('n_invalid', -1))
    if n_map != n_master:
        raise RuntimeError(
            f'[mstruct-{tag}] VALIDITY GUARD REFUSED for {mp}: the structure map treats '
            f'{n_map:,} pixels as unimaged but the master has {n_master:,}. Validity must '
            f'come from the master, never be inferred from a differenced array (P12).')


def _mstruct_maps(master_V, mVp, beam):
    """(destriped, raw) mstruct from the deep V master — Gregg's validated gate.
    Falls back to raw if destriping fails (raw alone already separates sidelobes from
    real transients in validation).

    Validity comes from the MASTER for both maps (problem-ledger P12)."""
    if not np.isfinite(beam) or beam <= 0:
        from exopipe.phase3.core import fallback      # WAVE2 B-30
        fallback.site('fallbacks.SEARCH_BEAM_FALLBACK', f'{mVp}: beam {beam} not finite / positive - the master structure '
                      f'map would use 7 pixels')
        beam = 7.0
    vmask = np.isfinite(master_V) & (master_V != 0)
    raw = _master_structure_map(master_V, beam, valid=vmask)
    try:
        vh = fits.getheader(mVp); mwcs = WCS(vh).celestial
        _hm, _am, iwm, _ot, _ac, _el = sv2.make_masks(vh, master_V.shape, fits_path=mVp)
        sm, _ = build_striation_model(master_V, mwcs, iwm,
                                      ra_window_beams=STRIATION_WINDOW_BEAMS, beam_pix=beam)
    except Exception as e:
        print(f'    [mstruct] destripe failed ({e}); using raw mstruct')
        from exopipe.phase3.core import fallback      # WAVE2 B-30
        fallback.site('fallbacks.SEARCH_MSTRUCT_DESTRIPE_FALLBACK', f'{mVp}: destriping the master failed ({e}) - the raw '
                      f'master structure map would gate the search')
        return raw, raw
    dif = master_V - sm
    n_leak = int((vmask & (dif == 0)).sum())
    if n_leak:
        print(f'    [mstruct] P12: {n_leak:,} imaged pixels '
              f'({100.0 * n_leak / max(int(vmask.sum()), 1):.2f}%) are reproduced exactly '
              f'by the striation model; validity taken from the master')
    rep = {}
    destriped = _master_structure_map(dif, beam, valid=vmask, report=rep)
    _mstruct_validity_guard(rep, vmask, mVp, 'V')
    return destriped, raw


def _qa_outlier_dates(lst, scope):
    """Dates the two-stage QA flagged outlier==True — must NOT be searched (problem 9)."""
    p = f'{coadd_root()}/{lst}_{scope}/residuals_provisional.csv'
    if not os.path.exists(p):
        return set()
    return {r['date'] for r in csv.DictReader(open(p))
            if str(r.get('outlier')).strip().lower() == 'true'}


def _jupiter_skycoord(date):
    """Apparent ra/dec of Jupiter (strip distance -> avoids the separation(get_body)
    barycentric-parallax inflation)."""
    jb = get_body('jupiter', Time(date + ' 00:00:00', scale='utc'), OVRO_LOC)
    return SkyCoord(jb.ra, jb.dec)


def _eph_mode():
    """search_detect / search_sublst.EPHEMERIS_TIME as the search step passed it (EXOPIPE3_EPHEMERIS_TIME: deep_step.engine_env,
    tier_sublst.engine_env); a process no step started takes the ruled default. An unknown value REFUSES (a typo never selects
    production's DATE-OBS). WAVE2 B-30."""
    from exopipe.phase3.lib.search.deep_step import EPHEMERIS_TIMES
    v = os.environ.get('EXOPIPE3_EPHEMERIS_TIME')
    if v is None:
        from exopipe.phase3.config import CFG
        v = CFG.search_detect.EPHEMERIS_TIME
    if v not in EPHEMERIS_TIMES:
        raise RuntimeError(f'EXOPIPE3_EPHEMERIS_TIME = {v!r} is not one of {EPHEMERIS_TIMES} - REFUSING')
    return v


def _eph_time(base, date, scope, ot):
    """The time of the epoch's ephemerides - its Jupiter / Moon vetoes and its candidates' body labels (WAVE2 B-30 (a), Gregg
    2026-10-13: "ephemerides at frame mid-time"): ruled 'frame-mid' = the frame's own mid-time (search_v.frame_mid_time of its
    I subtracted header, whose DATE-OBS is ``ot``); production 'date-obs' = ``ot`` (Card 7a). The frame headers keep
    DATE-OBS = ot (_det_header). A frame whose mid-time cannot be read is the EPHEMERIS_TIME site (DATE-OBS under 'fallback')."""
    if _eph_mode() == 'date-obs':
        return ot
    p = f'{base}/subtracted/{date}_I_sub_{scope}.fits'
    try:
        return sv2.frame_mid_time(fits.getheader(p)).isot
    except Exception as e:
        from exopipe.phase3.core import fallback      # WAVE2 B-30
        fallback.site('fallbacks.SEARCH_EPHEMERIS_TIME_FALLBACK', f'{date}: the frame mid-time of {p} cannot be read '
                      f'({type(e).__name__}: {e}) - its ephemerides would be at DATE-OBS {ot}')
        return ot


def _body_skycoord(body, obs_time_str, date):
    """Apparent ra/dec of a solar-system body at the EPOCH's own observation
    time (Card 7a RATIFIED 2026-08-11: per-epoch obs_time for ALL ephemeris
    evaluations; the fixed-00:00 convention is retired on this path). Falls
    back to 00:00 UTC of the date only when the epoch header carries no
    DATE-OBS. Distance stripped -> avoids the separation(get_body)
    barycentric-parallax inflation."""
    _eph_fb = None if obs_time_str else 'no epoch time'
    try:
        t = Time(obs_time_str, scale='utc') if obs_time_str else \
            Time(date + ' 00:00:00', scale='utc')
    except Exception:
        _eph_fb = f'epoch time {obs_time_str!r} unparsable'
        t = Time(date + ' 00:00:00', scale='utc')
    if _eph_fb:
        from exopipe.phase3.core import fallback      # WAVE2 B-30
        fallback.site('fallbacks.SEARCH_EPHEMERIS_TIME_FALLBACK', f'{body} on {date}: {_eph_fb} - its position would be '
                      f'taken at {date} 00:00 UTC')
    b = get_body(body, t, OVRO_LOC)
    return SkyCoord(b.ra, b.dec)

# GC-PRE-3 (Gregg 2026-08-12): flow-align script is the repo's own copy
# (exopipe/phase2/align_images.py, byte-identical to the frozen clv15
# original) — never execute frozen-tree code from the production path.
# Shelled into py310_orca (JAX), never imported.
ALIGN = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
                     'phase2', 'align_images.py')
WORKROOT = os.environ.get('P3_FLOW_ROOT', '/data07/gh/phase3/deep')   # moved off /fast (NVMe too small; was filling it)
COADD_ROOT = os.environ.get('P3_COADD_ROOT')   # NO default (Gregg 2026-09-04); use coadd_root() at point of use
MIN_EPOCHS = int(os.environ.get('P3_MIN_EPOCHS', '3'))   # Gregg 2026-09-11: 3 for this run (was 5); thin 00h cells searched
# DEEP (2026-10-07, rulings audit): Gregg's 2026-09-11 "Lower MIN_EPOCHS to 3 for this run" was scoped to that run (ledger: "a later
# run reverts to 5 unless re-ruled") and was never reverted. The deep cadence is back at 5 (on 2026-10-07 every searched deep cell had
# 5 or more nights, so nothing changes today); the 10-minute cadence keeps MIN_EPOCHS (the snapshot / sub-LST chat's).
# GREGG 2026-10-11, verbatim: "The deep search needs at least 5?! Thats nonsense and not something I would have ratified. If theres
# a Master, you only need 1 night to do a search." - the deep cadence searches any cell with one or more epochs (the 5 was a rider of
# the search design, never a ruled threshold: FINDING-THIN-CELLS-POLICY-SKIPPED-BY-MIN-EPOCHS-5-AFTER-FLOOR-WAIVER-FOR-GREGG).
DEEP_MIN_EPOCHS = int(os.environ.get('P3_DEEP_MIN_EPOCHS', '1'))
NPROC_RESID = int(os.environ.get('DEEP_NPROC_RESID', '6'))   # epoch-parallel residual build
# SPEED-UP 2026-11-11 (identical products): threads for the per-frame reads of the gates. 1 = the serial loops as they were.
SEARCH_THREADS = max(1, int(os.environ.get('DEEP_SEARCH_THREADS', '1')))


def _in_order(fn, items, nthreads):
    """[fn(x) for x in items], computed on nthreads threads, returned in the order of items. fn must not print or write
    (the caller applies the results in order, so messages and records keep the serial order)."""
    items = list(items)
    if nthreads <= 1 or len(items) < 2:
        return [fn(x) for x in items]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=nthreads) as ex:
        return list(ex.map(fn, items))


def _unmeasured_searched(dates, skip, resid, unm_qa3, unm_tier):
    """WAVE2 B-30: {Stokes: [epochs]} that will be searched although the sanity / search-tier gates could not measure them
    (``unm_qa3``: epochs without a qa3 rms in weights.csv; ``unm_tier``: (epoch, Stokes) without a stage-1 rms). ``skip`` /
    ``resid``: per-Stokes refused epochs / built residuals. An epoch a gate refused (gone from ``dates``, or in ``skip``) or
    without a frame for that Stokes (no residual) is not searched, so it is never named."""
    return {st: sorted(d for d in dates if d not in skip[st] and d in resid[st] and (d in unm_qa3 or (d, st) in unm_tier))
            for st in ('I', 'V')}


_ZAP_COUNTED = set()   # WAVE2 B-30: files whose zapped pixels this process has counted (streaming re-reads an epoch at every use)


def _read(p):
    """The file's pixels, nothing else: no message, no record (safe on a reader thread; _zap does the rest in the caller)."""
    return fits.getdata(p).squeeze().astype(float)


def _load(p):
    return _zap(_read(p), p)


def _zap(a, p):
    # zap non-finite + corrupt pixels (real sky is << 1e4 Jy/beam; some B
    # co-adds carry a single garbage pixel ~1e26 that breaks the beam fit)
    a[~np.isfinite(a)] = 0.0
    if p not in _ZAP_COUNTED and (np.abs(a) > 1.0e6).any():
        _ZAP_COUNTED.add(p)                            # WAVE2 B-30: once per file
        from exopipe.phase3.core import fallback      # WAVE2 B-30 (a per-item drop: counted)
        fallback.site('fallbacks.SEARCH_ZAP_PIXELS_FALLBACK', f'{p}: pixel(s) above 1e6 Jy/beam zapped to 0',
                      n=int((np.abs(a) > 1.0e6).sum()))
    a[np.abs(a) > 1.0e6] = 0.0   # zap garbage pixels; well above any real source
    return a                     # (Cyg A ~1.7e4 Jy at low freq is kept)


def pick_i_master(base, scope):
    """Path of a SANE deep I master for flow-reference / beam / co-located-I use.
    Prefers Taper_R0; falls back to Taper_R075 when the R0 co-add is corrupt
    (13h Blue/Full + 14h Full: the Phase-2 wideband I Taper_R0 stacks themselves
    are garbage at ~1e20-1e30, so the R0 master cannot be rebuilt — 2026-07-02).
    Sanity = >=10% of finite pixels survive the 1e6 garbage zap."""
    for var in ('R0', 'R075'):
        p = f'{base}/coadd_final/I_deep_Taper_{var}_{scope}.fits'
        if not os.path.exists(p):
            continue
        a = _load(p)
        if (a != 0).sum() >= 0.1 * a.size:
            if var != 'R0':
                print(f'    [pick_i_master] Taper_R0 corrupt/absent -> using Taper_{var}')
            return p
    return None


def _epoch_time(base, date, scope):
    try:
        return fits.getheader(
            f'{base}/subtracted/{date}_I_sub_{scope}.fits').get('DATE-OBS')
    except Exception:
        return None


def _batch_flows(cell_work, mup, items):
    """Per-cell-serialised wrapper around _batch_flows_unlocked.

    RACE FIXED 2026-09-07 (INCIDENT-FLOW-CACHE-TRUNCATED-BY-CONCURRENT-STOKES): the search
    fleet claims cells PER STOKES (claims_I/<cell> and claims_V/<cell> are separate), so one
    node can search the same cell in Stokes I and Stokes V at the same time, and both share
    cell_work. Both could see a flow file missing, both launch the GPU batch, and both write
    the same ep_*_flow.npy - a reader then got a partially written file and np.load raised
    "cannot reshape array of size 0 into shape (6244,6244,2)" (07h 82MHz on lwacalim02).
    The lock covers compute AND load, so a reader never sees a half-written cache."""
    os.makedirs(cell_work, exist_ok=True)
    with open(f'{cell_work}/.flow.lock', 'w') as _lk:
        fcntl.flock(_lk, fcntl.LOCK_EX)
        try:
            return _batch_flows_unlocked(cell_work, mup, items)
        finally:
            fcntl.flock(_lk, fcntl.LOCK_UN)


def _batch_flows_unlocked(cell_work, mup, items):
    """items=[(date, ep_up_path)] -> {date: ×2 flow}, via align_images.py
    (py310_orca GPU). Cached on disk; only missing pairs are recomputed."""
    pairs = []
    for date, ep_up in items:
        fb = os.path.splitext(os.path.basename(ep_up))[0]
        if not os.path.exists(f'{cell_work}/{fb}_flow.npy'):
            pairs.append(f'{ep_up} {mup} {cell_work}')
    if pairs:
        pp = f'{cell_work}/flow_pairs_{os.getpid()}.txt'   # v2026-09-07: was a fixed name, overwritten by the other Stokes' worker
        with open(pp, 'w') as fh:
            fh.write('\n'.join(pairs) + '\n')
        env = {**os.environ,
               'XLA_FLAGS': '--xla_gpu_enable_command_buffer=',  # no CUDA graphs (OOM on ×2)
               'XLA_PYTHON_CLIENT_PREALLOCATE': 'false',
               # 0.5 (not 0.9) so 2 cells can share a GPU under batch parallelism;
               # the ×2 Brox flow fits in ~half a 16 GB A4000.
               'XLA_PYTHON_CLIENT_MEM_FRACTION': os.environ.get('DEEP_XLA_MEMFRAC', '0.5')}
        # ABSOLUTE env python, never ambient `conda run` (2026-08-31: in
        # non-interactive shells `conda` resolved to /opt/miniconda3, whose
        # STALE py310_orca lacks image_plane_correction — every t2b fleet
        # cell died at this call while interactive tests passed; two condas,
        # two same-named envs). Override via P3_FLOW_PYTHON if the install
        # moves.
        flow_py = os.environ.get(
            'P3_FLOW_PYTHON', '/opt/devel/pipeline/envs/py310_orca/bin/python')
        # 2026-09-13: ONE flow batch per node at a time (flock on a node-local lock file; the GPU aborted with
        # rc=-6 when several searches ran their flow batches together). Serialisation only - no numeric change.
        _lock = os.environ.get('P3_FLOW_LOCK', '/fast/gh/main/phase3/.flow_batch.lock')   # node-global (one GPU per node): every search family shares it
        r = subprocess.run(['flock', '-w', '86400', _lock, flow_py, ALIGN,
                            '--pairs', pp, '--no_qa', '--save_flow'],
                           capture_output=True, text=True, env=env)
        if r.returncode not in (0, 2):
            # REFUSAL (2026-08-22, after 17 wideband + 9 subband cell-bands
            # were marked done with ZERO searched epochs): a crashed flow
            # batch (GPU OOM etc.) must FAIL the cell, never degrade to
            # 'only 0 flows — skip' with exit 0. Gates refuse, they do not
            # silently no-op (CLAUDE.md §3).
            print(f'    flow batch rc={r.returncode}: {r.stderr[-400:]}\n'
                  f'    flow batch stdout tail: {r.stdout[-600:]}', flush=True)
            raise RuntimeError(f'flow batch failed rc={r.returncode} '
                               f'(see log above); cell must be rerun')
    flows = _Lazy() if _STREAM else {}
    for date, ep_up in items:
        fb = os.path.splitext(os.path.basename(ep_up))[0]
        fp = f'{cell_work}/{fb}_flow.npy'
        if os.path.exists(fp):
            if _STREAM:
                dict.__setitem__(flows, date, (lambda _fp=fp: np.load(_fp)))
            else:
                flows[date] = np.load(fp)
    return flows


# STREAMING CHAIN (Gregg 2026-09-12, order agreed; proposed in CARD_TENMIN_BATTERY_20260908 section 7): with
# P3_STREAM_RESID=1 the per-epoch x2 flow fields (~0.5 GB each), the epoch reconstructions and the residuals are
# NOT held in memory for every epoch of the cell; each is loaded (flows, epochs) or spilled to the node-local cell
# work dir and reloaded (residuals) on demand. Every number is computed by the same functions on the same arrays,
# so the output is bit-identical to the in-memory path; only the footprint changes (measured 75-110 GB per
# 10-minute search with ~150 frames held). Default OFF until validated on a cell; the deep fleet is untouched.
_STREAM = os.environ.get('P3_STREAM_RESID') == '1'
_SPILLED = []


class _Lazy(dict):
    """dict of key -> zero-argument loader; item access runs the loader (nothing cached)."""
    def __getitem__(self, k):
        return dict.__getitem__(self, k)()
    def get(self, k, default=None):
        return self[k] if k in self else default
    def items(self):
        return ((k, self[k]) for k in dict.keys(self))
    def values(self):
        return (self[k] for k in dict.keys(self))


def _spill(arr, path):
    np.save(path, arr); _SPILLED.append(path + ('' if path.endswith('.npy') else '.npy'))
    return path + ('' if path.endswith('.npy') else '.npy')


def _cleanup_spills():
    for p in _SPILLED:
        try:
            os.remove(p)
        except OSError:
            pass


import atexit as _atexit
_atexit.register(_cleanup_spills)

_STRIATION_OFF = os.environ.get('P3_STRIATION_OFF') == '1'   # battery variable (Gregg 2026-09-08); production default ON
_REFINE_OFF = os.environ.get('P3_REFINE_OFF') == '1'
WIDEBAND_MEMBER_ADMISSION = os.environ.get('P3_WIDEBAND_MEMBER_ADMISSION', '1') == '1'   # R-GREGG-20261023-WIDEBAND-MEMBER-SEARCH-ADMISSION
SEARCH_TIER_RATIO = float(os.environ.get('P3_SEARCH_TIER_RATIO', '2.0'))   # GREGG 2026-10-30 ("Apply the best correct statistical tool that keeps EQ Peg's burst"; "Do the faster option"): an epoch is refused from the S search when its stage-1 S rms > RATIO x the cell's median (replaces median + SEARCH_TIER_SIGMA x MAD: that threshold followed the other nights' scatter - 21h 2025-08-01 64 MHz searched at 106.5 mJy, 69 MHz refused at 108.2 mJy, EQ Peg's -8.4 sigma burst)
SEARCH_TIER_SIGMA = float(os.environ.get('P3_SEARCH_TIER_SIGMA', '5.0'))   # R-GC10 Layer-2 search tier: 4.0 (Gregg 2026-09-09) -> 5.0 (Gregg 2026-09-13 "Change to MAD 5 for exclusion from transient search")         # battery variable: no per-frame x2 flow refinement (night flow only)


def _mid_hour_elev(lst, ra, dec):
    """Elevation (deg) at the deep frame's mid-hour (LST + 0.5 h) at OVRO: the elevation the deep bright-source band tables were
    derived at (p3s3_curve_derive.elev_at, key 'mid') and are applied at in the conformance (p3s2_conform, P3_TABLE_ELEV=1)."""
    lstdeg = 15.0 * (int(lst[:-1]) + 0.5); lat = np.radians(37.2398)
    hr = np.radians(lstdeg - np.asarray(ra, float)); dr = np.radians(np.asarray(dec, float))
    return np.degrees(np.arcsin(np.sin(dr) * np.sin(lat) + np.cos(dr) * np.cos(lat) * np.cos(hr)))


# SPEED-UP 2026-11-11 (identical products; exopipe_ops/refactor_20261012/plan/STAGE_MAP_20261111.md): the source extraction of
# the per-window detection loop (run_identification_i / _v: PyBDSF on each residual, ~25 s per window at 41 MHz, 30 of the 44
# minutes of a 96-window job) is computed AHEAD in forked processes while the loop itself stays serial and unchanged. A worker
# builds a window's arguments the way the loop builds them and returns the result with a digest of those arguments; the loop
# uses a result only when the digest of the arguments IT is about to pass is the same, the worker saw no error and reached no
# fallback site, and the call changed none of its arguments - otherwise it makes the call itself, exactly as before (and says
# so in the log). What the call printed is replayed at the place of the call. DEEP_IDENT_PROCS=1 (the default) = no look-ahead.
IDENT_PROCS = max(1, int(os.environ.get('DEEP_IDENT_PROCS', '1')))
IDENT_WAIT_S = float(os.environ.get('DEEP_IDENT_WAIT_S', '1200'))    # the loop waits this long for ONE look-ahead result; then
#                                                                      it calls itself and the look-ahead is off for the rest


def _det_epoch_header(hdr0, ebase, scope, em, cd, cadence, d, ot):
    """(hdr, what the DURATION fell back on or None) for window d observed at ot: the detection header the loop passes to
    the identification. No message and no record here - the loop names the fallback itself (WAVE2 B-30) - so the look-ahead
    worker builds its header from this very function."""
    hdr = _det_header(hdr0, scope, em, cd, ot)
    # 2026-09-01 fix: hdr0 is the MASTER header, whose DURATION is the
    # month-scale coverage span. search_i_transients.get_midpoint_time
    # computes DATE-OBS + DURATION/2, which then lands hours off in
    # time-of-day, and the time-based I elevation mask blanks the
    # field (00h Red: fully masked -> rms NaN -> BDSF refused ->
    # fallback 0 peaks, silently, every epoch). Stamp the epoch's own
    # duration. (V is immune: its deep-path mask is zenith geometry.)
    _dur_fb = None                                 # WAVE2 B-30: the same values; the fallback named by the caller
    try:
        _dh = fits.getheader(f'{ebase}/subtracted/{d}_I_sub_{scope}.fits')
        if not _dh.get('DURATION'):
            _dur_fb = 'no DURATION card'
        hdr['DURATION'] = float(_dh.get('DURATION') or (600.0 if cadence == '10min' else 3600.0))
    except Exception:
        _dur_fb = _dur_fb or 'header unreadable or DURATION not a number'
        hdr['DURATION'] = 600.0 if cadence == '10min' else 3600.0
    return hdr, _dur_fb


def _ident_digest(kind, resid, hdr, sstack, zenith_time, master_I, beam, xrefuse):
    """Everything run_identification_i / _v is given for one window."""
    import hashlib
    h = hashlib.md5()
    for a in (resid, sstack, master_I):
        if a is None:
            h.update(b'<none>')
        else:
            a = np.ascontiguousarray(a)
            h.update(f'{a.dtype.str} {a.shape}'.encode()); h.update(a.tobytes())
    h.update(kind.encode()); h.update(hdr.tostring().encode())
    h.update(repr((zenith_time, beam, xrefuse)).encode())
    return h.hexdigest()


def _ident_args(ctx, kind, d):
    """The arguments the detection loop passes for window d, from the loop's own header builder; the digest decides whether
    the look-ahead result may be used."""
    ebase, scope, cadence = ctx['ebase'], ctx['scope'], ctx['cadence']
    hdr, _fb = _det_epoch_header(ctx['hdr0'], ebase, scope, ctx['em'], ctx['cd'], cadence, d, _epoch_time(ebase, d, scope))
    if kind == 'I':
        return np.nan_to_num(ctx['resid_I'][d], nan=0.0), hdr, ctx['ssA_I'].get(d, ctx['sstack_I']), None   # WAVE2 D-ADMIT: its own stack
    zt = sv2.frame_mid_time(fits.getheader(f'{ebase}/subtracted/{d}_V_sub_{scope}.fits')) if cadence == '10min' else None
    return np.nan_to_num(ctx['resid_V'][d], nan=0.0), hdr, None, zt


def _ident_call(kind, resid, master_I, hdr, beam, sstack, zenith_time, xrefuse):
    """The loop's two calls, in one place (the look-ahead worker and the loop make the same call). The V call keeps its
    literal form: deep_step.engine_literals() reads the detection floor (sigma_thresh) from this source line."""
    if kind == 'I':
        rI = resid
        return run_identification_i(rI, master_I, hdr, beam, sstack, refuse_on_extraction_failure=xrefuse)
    rV = resid
    return run_identification_v(rV, master_I, hdr, beam, None, sigma_thresh=5.0,
                                refuse_on_extraction_failure=xrefuse, zenith_time=zenith_time, return_all=True)


def _ident_worker(ctx, job):
    """In a forked process: one window's identification. Returns (status, result, digest of the arguments, what it printed).
    status 'ok' only when the call returned, left its arguments as they were and reached no fallback site (a fallback is a
    RECORD of the search: it must be made once, by the loop's own call); anything else makes the loop call itself."""
    import tempfile
    kind, d = job
    try:                                                         # a fallback site reached here refuses the look-ahead result
        from exopipe.phase3.core import fallback as _fb

        def _site(*a, **k):
            raise RuntimeError('a fallback site was reached in a look-ahead worker')
        _fb.site = _site                                         # this process only (a fork)
    except ImportError:
        pass
    sys.stdout.flush(); sys.stderr.flush()
    tf = tempfile.TemporaryFile()
    keep = os.dup(1), os.dup(2)
    os.dup2(tf.fileno(), 1); os.dup2(tf.fileno(), 2)             # everything the call writes, C level included, in order
    status, result, digest = 'error', None, None
    try:
        try:
            resid, hdr, sstack, zt = _ident_args(ctx, kind, d)
            const = (ctx['master_I'], ctx['beam'], ctx['xrefuse'])
            digest = _ident_digest(kind, resid, hdr, sstack, zt, *const)
            result = _ident_call(kind, resid, ctx['master_I'], hdr, ctx['beam'], sstack, zt, ctx['xrefuse'])
            status = 'ok' if _ident_digest(kind, resid, hdr, sstack, zt, *const) == digest else 'arguments-changed'
        except BaseException as e:                               # a refusal or a failure: the loop makes the call and meets it
            status, result = 'error', repr(e)[:300]
    finally:
        sys.stdout.flush(); sys.stderr.flush()
        os.dup2(keep[0], 1); os.dup2(keep[1], 2); os.close(keep[0]); os.close(keep[1])
    tf.seek(0); out = tf.read(); tf.close()
    return status, result, digest, out


class _IdentAhead(object):
    """The look-ahead of one detection loop. start(jobs): the jobs in the order the loop will ask for them. Each job runs in
    its own forked process (a copy of this one at that moment, so it reads the loop's own objects; at most nproc at a time,
    started in order), writes its result to a file and exits without this process's exit handlers. take() hands the loop a
    result or makes the call. No pool, no queue: a process lives for one job. If a process cannot be started or does not
    answer in IDENT_WAIT_S the look-ahead switches itself off and the loop goes on serially, as before. close() ends it; if
    the loop is left by an exception instead, the exit handler stops the processes and removes the directory."""

    def __init__(self, ctx, nproc, label=''):
        self.ctx, self.nproc, self.label = ctx, nproc, label
        self.jobs, self.index, self.pid, self.alive, self.dir = [], {}, {}, set(), None
        self.next, self.used, self.called, self.off = 0, 0, [], ''

    def start(self, jobs):
        if self.nproc <= 1 or len(jobs) < 2:
            return
        import atexit
        import tempfile
        try:
            import bdsf                                          # noqa: F401  once here, not once in every one-job process
        except Exception:
            pass
        self.jobs = list(jobs)
        self.index = {j: n for n, j in enumerate(self.jobs)}
        self.dir = tempfile.mkdtemp(prefix='ident_ahead_')
        atexit.register(self._abort)
        self._launch()

    def _reap(self):
        for pid in list(self.alive):
            try:
                done, _ = os.waitpid(pid, os.WNOHANG)
            except OSError:
                done = pid
            if done:
                self.alive.discard(pid)

    def _launch(self):
        """Start the next jobs, in order, while fewer than nproc are running."""
        import pickle
        import signal
        self._reap()
        while not self.off and self.next < len(self.jobs) and len(self.alive) < self.nproc:
            n, job = self.next, self.jobs[self.next]
            sys.stdout.flush(); sys.stderr.flush()               # nothing buffered may be written twice
            try:
                pid = os.fork()
            except OSError as e:                                 # no process to be had: the loop goes on serially
                self.off = 'fork failed (%s)' % e
                return
            self.next += 1
            if pid == 0:
                code = 1
                try:
                    signal.signal(signal.SIGTERM, lambda *_a: sys.exit(1))   # so the extractors' own clean-up runs
                    res = _ident_worker(self.ctx, job)
                    path = os.path.join(self.dir, '%d.pkl' % n)
                    with open(path + '.part', 'wb') as fh:
                        pickle.dump(res, fh, protocol=pickle.HIGHEST_PROTOCOL)
                    os.replace(path + '.part', path)
                    code = 0
                finally:
                    os._exit(code)                               # never this process's exit handlers (they remove its work files)
            self.pid[job] = pid
            self.alive.add(pid)

    def _result(self, job):
        """Wait for the job's process (started first if it is not yet) and read its result; ('worker-failed', ...) otherwise."""
        import pickle
        t_end = time.time() + IDENT_WAIT_S
        while job not in self.pid:                               # the processes of earlier jobs still fill the slots
            self._launch()
            if job in self.pid:
                break
            if self.off:
                return 'worker-failed', 'look-ahead off: ' + self.off, None, b''
            if time.time() > t_end:
                self.off = 'no free process in %.0f s' % IDENT_WAIT_S
                return 'worker-failed', self.off, None, b''
            time.sleep(0.05)
        pid = self.pid[job]
        while pid in self.alive:
            self._reap()
            if pid not in self.alive:
                break
            if time.time() > t_end:
                try:
                    os.kill(pid, 9)
                    os.waitpid(pid, 0)
                except OSError:
                    pass
                self.alive.discard(pid)
                self.off = 'no answer in %.0f s' % IDENT_WAIT_S
                return 'worker-failed', self.off, None, b''
            time.sleep(0.02)
        self._launch()                                           # its slot is free: the next job starts before the loop goes on
        try:
            with open(os.path.join(self.dir, '%d.pkl' % self.index[job]), 'rb') as fh:
                return pickle.load(fh)
        except Exception as e:
            return 'worker-failed', repr(e)[:200], None, b''

    def take(self, kind, d, resid, hdr, sstack, zenith_time):
        c = self.ctx
        why = 'not computed ahead'
        if self.dir is not None and (kind, d) in self.index:
            status, result, digest, out = self._result((kind, d))
            if status == 'ok' and digest == _ident_digest(kind, resid, hdr, sstack, zenith_time, c['master_I'], c['beam'], c['xrefuse']):
                sys.stdout.flush(); sys.stderr.flush()
                if out:
                    os.write(1, out)
                self.used += 1
                return result
            why = status if status != 'ok' else 'arguments differ'
        if self.dir is not None:
            self.called.append(f'{kind} {d}: {why}')
        return _ident_call(kind, resid, c['master_I'], hdr, c['beam'], sstack, zenith_time, c['xrefuse'])

    def _abort(self):
        """Stop every process still running and remove the directory (close(), or the exit handler after an exception)."""
        import shutil
        if self.dir is None:
            return
        self._reap()
        for pid in list(self.alive):
            try:
                os.kill(pid, 15)
            except OSError:
                pass
        t_end = time.time() + 10
        while self.alive and time.time() < t_end:
            self._reap()
            time.sleep(0.05)
        for pid in list(self.alive):
            try:
                os.kill(pid, 9)
                os.waitpid(pid, 0)
            except OSError:
                pass
        self.alive.clear()
        shutil.rmtree(self.dir, ignore_errors=True)
        self.dir = None

    def close(self, record=None):
        if self.dir is None:
            return
        import atexit
        self._abort()
        atexit.unregister(self._abort)
        if self.called:                                          # never silent: the speed-up did not hold for these windows
            print(f'  {self.label}: look-ahead source extraction not used for {len(self.called)} of {len(self.jobs)} window '
                  f'searches (made in the loop instead): {"; ".join(self.called[:4])}' + (f' (off: {self.off})' if self.off else ''),
                  flush=True)
        if record:                                               # the attempt's work directory: never published
            import json
            with open(record, 'w') as fh:
                json.dump({'processes': self.nproc, 'jobs': len(self.jobs), 'used': self.used, 'called_in_loop': self.called,
                           'off': self.off}, fh, indent=1)


def _x2_copy(arr, hdr0, path):
    """The x2 FFT-upsampled copy of a Master or an epoch, written for the x2 flow refinement (_batch_flows), its ONLY reader.
    With the refinement off (P3_REFINE_OFF=1: the 10-minute tier) nothing reads it, so it is not made. SPEED-UP 2026-11-11
    (identical products; exopipe_ops/refactor_20261012/plan/STAGE_MAP_20261111.md): it cost 3.8 s per window at 41 MHz for
    EVERY window of the cell in every job, the per-hour job included; the copies went to the attempt's work directory and were
    never published. Returns True when it wrote the file."""
    if _REFINE_OFF or os.path.exists(path):
        return False
    write_up_fits(fft_upsample2(arr), hdr0, path)
    return True


def _bare_v(ebase, scope, dates, searched=True):
    """The epochs of ``dates`` whose V residual was made with nothing subtracted (core/v_state.py). A missing file is left to the gates
    that name it; one whose header cannot be read REFUSES when Stokes V is ``searched``: what was subtracted from it is not known."""
    from exopipe.phase3.core import v_state as _VS
    out = set()
    for d in dates:
        p = f'{ebase}/subtracted/{d}_V_sub_{scope}.fits'
        try:
            if os.path.exists(p) and _VS.bare_file(p):
                out.add(d)
        except _VS.Refusal:
            if searched:
                raise
    return out


def _residual(epoch, master, flow, hdr, cd):
    """×2-upflow refine epoch -> direct subtract master (None: nothing) -> striation clean."""
    up = epoch if _REFINE_OFF else fft_decimate2(apply_flow_field(fft_upsample2(epoch), flow))
    invalid = (up == 0) | ~np.isfinite(up)
    if master is None:
        master = 0.0
    else:
        invalid |= (master == 0)
    if _STRIATION_OFF:
        return np.where(invalid, np.nan, up - master)
    w = WCS(hdr).celestial
    # window = 8 x beam (R-STRIATION-WINDOW-APPROVED-8BEAMS 2026-08-25;
    # supersedes STRIATION_WINDOW_DEG=4.375). BMAJ from the master header.
    _win_deg = 8.0 * float(hdr.get('BMAJ', STRIATION_WINDOW_DEG / 8.0))
    smodel, _ = build_striation_model(np.nan_to_num(up - master), w, invalid,
                                      ra_window_beams=_win_deg / cd,
                                      beam_pix=1.0)
    return np.where(invalid, np.nan, (up - master) - smodel)


_RESID_CTX = {}


def _resid_task(d):
    c = _RESID_CTX
    try:
        m = c['master'][d] if isinstance(c['master'], dict) else c['master']
        return d, _residual(c['epoch'][d], m, c['flows'][d], c['hdr'], c['cd'])
    except Exception:
        return d, None


def _resid_task_spill(d):
    """Streaming variant of _resid_task: the residual is written to the node-local spill dir and its
    path returned (the parent reloads on demand). Same _residual call, same arrays."""
    c = _RESID_CTX
    try:
        m = c['master'][d] if isinstance(c['master'], dict) else c['master']
        r = _residual(c['epoch'][d], m, c['flows'][d], c['hdr'], c['cd'])
        return d, _spill(r, f"{c['spill']}/resid_{c['tag']}_{d}_{os.getppid()}")
    except Exception:
        return d, None


def _build_residuals_mp(epoch, master, flows, hdr, cd, dates, nproc, spill=None, tag=''):
    """Build per-epoch residuals in parallel. Uses fork so the big master +
    flow arrays are shared copy-on-write (not pickled); only the date index is
    passed and the residual returned. Identical output to the serial path.
    spill (streaming): directory to write each residual to; the return is then a
    _Lazy mapping date -> loader instead of date -> array."""
    import multiprocessing as mp
    global _RESID_CTX
    _RESID_CTX = dict(epoch=epoch, master=master, flows=flows, hdr=hdr, cd=cd, spill=spill, tag=tag)
    if spill is not None:
        nproc = max(1, min(nproc, len(dates)))
        try:
            if nproc == 1:
                out = dict(_resid_task_spill(d) for d in dates)
            else:
                with mp.get_context('fork').Pool(nproc) as pool:
                    out = dict(pool.map(_resid_task_spill, dates))
        finally:
            _RESID_CTX = {}
        if any(pth is None for pth in out.values()):
            from exopipe.phase3.core import fallback      # WAVE2 B-30
            fallback.site('fallbacks.SEARCH_RESIDUAL_FALLBACK', f'{tag}: the residual of epoch(s) '
                          f'{sorted(d for d, pth in out.items() if pth is None)} could not be built - not searched',
                          n=sum(1 for pth in out.values() if pth is None))
        for pth in out.values():
            if pth is not None:
                _SPILLED.append(pth)
        lz = _Lazy()
        for d, pth in out.items():
            if pth is not None:
                dict.__setitem__(lz, d, (lambda _p=pth: np.load(_p)))
        return lz
    nproc = max(1, min(nproc, len(dates)))
    try:
        if nproc == 1:
            out = dict(_resid_task(d) for d in dates)
        else:
            with mp.get_context('fork').Pool(nproc) as pool:
                out = dict(pool.map(_resid_task, dates))
    finally:
        _RESID_CTX = {}
    if any(r is None for r in out.values()):
        from exopipe.phase3.core import fallback      # WAVE2 B-30
        fallback.site('fallbacks.SEARCH_RESIDUAL_FALLBACK', f'{tag}: the residual of epoch(s) '
                      f'{sorted(d for d, r in out.items() if r is None)} could not be built - not searched',
                      n=sum(1 for r in out.values() if r is None))
    return {d: r for d, r in out.items() if r is not None}


def _sigma_stack(resids, cell_work, hdr0, tag):
    tmp = []
    for d, r in resids.items():
        tp = f'{cell_work}/ss_{tag}_{d}_{os.getpid()}.fits'   # pid-unique: two searches may share a cell work dir
        fits.writeto(tp, np.nan_to_num(r).astype(np.float32), hdr0, overwrite=True)
        tmp.append(tp)
    ss = build_sigma_stack(tmp) if len(tmp) >= MIN_EPOCHS else None
    for tp in tmp:
        os.remove(tp)
    return ss


def _read_gaul_parents(gaulp):
    """PyBDSF gaul CSV -> [(ra, dec, peak_jy)]. Header is a '# ...' comment
    line (2026-08-30 parsing fix carried from the battery tooling)."""
    ghdr, out = None, []
    for l in (l for l in open(gaulp) if l.strip()):
        if l.startswith('#'):
            f_ = [x.strip() for x in l.lstrip('#').split(',')]
            if ghdr is None and 'RA' in f_:
                ghdr = f_
            continue
        if ghdr:
            rec = dict(zip(ghdr, [x.strip() for x in l.split(',')]))
            try:
                out.append((float(rec['RA']), float(rec['DEC']),
                            float(rec['Peak_flux'])))
            except Exception:
                pass
    return out


_V110_PY = '/opt/devel/pipeline/envs/py38_orca_nkosogor/bin/python3'
_V110_WRAP = ('/lustre/gh/main/exopipe_ops/design/FP_PREDICTION/'
              'fp_gate_redo_wrapper.py')


def _v110_cell_verdicts(lst, scope, base, cell_work, master_I, hdr0, em, cd,
                        v_pending):
    """One frozen-v110 invocation over a cell's post-mstruct V survivors.
    Returns {f'{date}_{ra5}_{dec5}': fp_prediction}. REFUSES (raises) on
    gate failure or unverdicted survivors — no candidate reaches the
    catalog unverdicted (R-ROUND2-RATIFIED)."""
    import csv as _csv
    cat = f'{cell_work}/v110_catalog.csv'
    samp = f'{cell_work}/v110_sample.csv'
    keys = {}
    with open(cat, 'w', newline='') as fc, open(samp, 'w', newline='') as fs:
        wc = _csv.writer(fc); ws = _csv.writer(fs)
        wc.writerow(['cand_id', 'lst', 'band', 'ra', 'dec', 'date'])
        ws.writerow(['cand_id', 'resid_path'])
        i = 0
        for d, keptv, vr_path, hdr, ot, _pm in v_pending:
            for c in keptv:
                cid = f'VD_P3_{lst}_{scope}_{d}_{i:04d}'; i += 1
                ra5 = round(c['coord'].ra.deg, 5)
                de5 = round(c['coord'].dec.deg, 5)
                keys[cid] = f'{d}_{ra5}_{de5}'
                wc.writerow([cid, lst, scope, ra5, de5, d])
                ws.writerow([cid, vr_path])
    outdir = f'{cell_work}/v110_out'
    os.makedirs(outdir, exist_ok=True)
    env = dict(os.environ, FPG_CATDIR=f'{cell_work}/catdir',
               FPG_COADD=os.path.dirname(base),
               FPG_RECON=f'{cell_work}/v110_recon')
    # the in-place wrapper's hash at launch joins the engine child's code fingerprint (the unit record's meta.legacy_code)
    from exopipe.phase3.core.record import inplace_script
    r = subprocess.run([_V110_PY, inplace_script(_V110_WRAP), cat, samp, outdir, 'p3']
                       + list(keys), cwd=os.path.dirname(_V110_WRAP),
                       env=env, capture_output=True, text=True,
                       # 2026-09-11: 4 h was exceeded by the V wideband cells with the most candidates (10h Blue/Full,
                       # 21h Blue: 300-700 peaks x 20-30 epochs), each attempt failing after hours of search; 12 h default
                       timeout=int(os.environ.get('P3_V110_TIMEOUT', '43200')))
    outp = f'{outdir}/V_top100_fp_gate_p3.csv'
    if r.returncode != 0 or not os.path.exists(outp):
        raise RuntimeError(
            f'{lst} {scope}: v110 in-chain stage FAILED rc={r.returncode} '
            f'— REFUSING to catalog unverdicted V survivors. '
            f'stderr tail: {r.stderr[-300:]}')
    verdicts = {}
    for row in _csv.DictReader(open(outp)):
        k = keys.get(row['cand_id'])
        if k:
            verdicts[k] = row.get('fp_prediction', '')
    missing = len(keys) - len(verdicts)
    if missing:
        raise RuntimeError(f'{lst} {scope}: {missing} V survivors left '
                           f'unverdicted by v110 — REFUSING')
    return verdicts


# the residual's provenance a deep search frame carries (2026-10-16, conformant names): the flux scale (SH*), the flux
# correction (FLUX*), the number per LST hour and band (HRSC*) and the final master dewarp (MDW*) - the cards bake / the dewarp
# write on the residual
_PROV_CARD = re.compile(r'^(SH(SCALE|ERR|NSRC|SRCS|METHOD|FREQ|DATE)|FLUX(BND|ABS|CORR|VER|BAKE)|HRSC(ALE|ERR|VER)|MDW[A-Z0-9]*)$')


_WSCI = {}          # weights.csv path -> {night: Science dir} (one read per cell)
_RFREQ = {}         # (residual path, cadence) -> its frames' frequency read from its own source (one lookup)


def _weights_sci_dir(base, night):
    """The night's Phase-2 Science dir from the cell's final co-add record (<base>/coadd_final/weights.csv sci_dir), the
    record the epoch stamp and the wideband member admission read; '' when the night has no row or the file is absent."""
    w = f'{base}/coadd_final/weights.csv'
    if w not in _WSCI:
        if not os.path.exists(w):
            return ''
        with open(w) as f:
            _WSCI[w] = {r['date']: r.get('sci_dir') or '' for r in csv.DictReader(f)}
    return _WSCI[w].get(night, '')


def _residual_frequency(sp, hs, base, d, scope, stokes, cadence, what):
    """The frequency a search frame made from the stage-B residual ``sp`` (header ``hs``) carries, as
    products.write_standard_header's ``freq`` (Gregg 2026-12-11: "a product made from one night's image carries that
    image's own frequency"):
      1. the residual carries the night's own frequency (FREQSRC; v2's epoch_beam_header writes it): carried_frequency;
      2. deep, otherwise (every residual written before 2026-12-11, production's included): read from the residual's OWN
         Phase-2 source - the file its HISTORY names (coadd.own_source_name, R1 amendment #1), found under the night's
         Science dir (weights.csv sci_dir) - by coadd._own_source_freq, the epoch stamp's one definition;
      3. 10min, otherwise (a residual without FREQSRC comes from a stack built before 2026-12-11): the same values read
         the stack chain's way at search time, lib/search/stack_frequency.stack_frequency - a subband stack the night's
         own subband frequency from its archived 10-s frames (phase3_sublst_stack.night_own_frequency), a wideband stack
         the W-weighted mean of its members' (phase3_sublst_wideband.py; WBFREQ + sum(w x (f - c)), as the 12-11 archive
         restamp). Since 2026-12-11 the in-place clv15 stack chain records the frequency on every window (Gregg
         2026-12-11, item 2) and every residual copies the window's header, so step 1 reads it. The full re-search of 9
         LSTs under the envelope rule (Gregg 2026-12-17) needs every earlier night's frame, which refused every cell
         before this step. It never returns None now, so the fallback site fallbacks.SUBLST_FRAME_FREQUENCY_FALLBACK
         (_frame_frequency and the gate's cell check) is a backstop only.
    OwnFrequencyRefused when a deep residual's own source cannot be read (no provenance, no weights.csv row, source not
    found, unreadable, copies disagree): never the band center for a deep frame; and when the frequency found (either way)
    lies outside ``scope``'s own band (products.refuse_out_of_band, the writer's own check, so the gate refuses every epoch
    the writer would)."""
    from exopipe.phase3.core import products as prod
    from exopipe.phase3.lib.masters import coadd as _CO
    if (sp, cadence) in _RFREQ:
        return _RFREQ[(sp, cadence)]
    if 'FREQSRC' in hs:
        return prod.refuse_out_of_band(prod.carried_frequency(hs, what), scope)
    if cadence != 'deep':
        from exopipe.phase3.lib.search import stack_frequency as _SF
        name = os.path.basename(str(base).rstrip('/'))            # the 10-minute tree's <lst>_<scope> directory
        if not name.endswith(f'_{scope}'):
            raise prod.OwnFrequencyRefused(f'{what}: the 10-minute tree directory {base} is not <lst>_{scope} - the '
                                           "night's own frequency cannot be located (no cfg band center)")
        from exopipe.phase3.tenmin_frames import key_date as _night
        f = _SF.stack_frequency(name[:-len(scope) - 1], _night(str(d)), scope, stokes, hs, what)   # key -> night
        _RFREQ[(sp, cadence)] = prod.refuse_out_of_band(f, scope)
        return _RFREQ[(sp, cadence)]
    sci = _weights_sci_dir(base, d[:10])
    if not sci:
        raise prod.OwnFrequencyRefused(f"{what}: its night has no Science dir in {base}/coadd_final/weights.csv, so its own "
                                       f"Phase-2 source cannot be found - REFUSING (no cfg band center)")
    try:
        f, ax, src = _CO._own_source_freq(sp, hs, stokes, what, stokes, sci_dir=sci)   # (lst, fl: its message only)
    except _CO.EpochHeaderRefusal as e:
        raise prod.OwnFrequencyRefused(str(e)) from None
    _RFREQ[(sp, cadence)] = prod.refuse_out_of_band(
        {'RESTFRQ': float(f), 'CRVAL3': float(ax), 'FREQSRC': os.path.basename(src),
         **prod.own_band(fits.getheader(src, memmap=False), what)}, scope)
    return _RFREQ[(sp, cadence)]


def _frame_frequency(sp, hs, base, d, scope, stokes, cadence, what):
    """_residual_frequency for the frame being written; a sub-LST frame whose stack records no frequency (built before
    2026-12-11) is the fallback site fallbacks.SUBLST_FRAME_FREQUENCY_FALLBACK: ruled 'refuse' (Gregg 2026-12-11, item 2:
    stacks carry their own frequency, replacing the band center) refuses the whole sub-LST cell at the input-provenance gate in
    run_deep_cell, before any frame is published (#226 review S1), so the raise here is only a backstop; 'fallback' (the
    parity config) = the band center, counted per published frame (epoch x Stokes) - never silent (B-30)."""
    freq = _residual_frequency(sp, hs, base, d, scope, stokes, cadence, what)
    if freq is None:
        from exopipe.phase3.core import fallback      # WAVE2 B-30
        fallback.site('fallbacks.SUBLST_FRAME_FREQUENCY_FALLBACK', f'{what}: a {cadence} stack records no frequency - the '
                      f'band center ({scope}) stands for the night\'s own')
    return freq


def _archive_frame_header(hdr0, base, d, scope, stokes, em, cd, thermnoi, imgrms,
                          master_file, loo_file, align_file, label, cell_tag, cadence='deep'):
    """Conformant-from-birth header for an ARCHIVED search frame
    (R-CONFORMANT-FROM-BIRTH-INCL-HEADERS, Gregg 2026-09-04; products audit
    rows B-01..B-05). Time block and beam come from the epoch's OWN Stage-1
    subtracted product (never the master's); the 7-item standard is stamped
    by phase3_products.write_standard_header, which declares the degenerate
    FREQ/STOKES axes with WCSAXES=4 (the convention DS9 accepts - the banned
    class is WCSAXES=2 alongside CTYPE3); parent-master provenance is
    RELABELLED (MSTR*), never inherited as this frame's own."""
    from exopipe.phase3.core import products as prod
    from astropy.time import TimeDelta as _TD
    sp = f'{base}/subtracted/{d}_{stokes}_sub_{scope}.fits'
    hs = fits.getheader(sp)
    start, end = hs.get('DATE-OBS'), hs.get('DATE-END')
    if end is None and start is not None and hs.get('DURATION'):
        end = (Time(start) + _TD(float(hs['DURATION']), format='sec')).isot
    if start is None or end is None:
        raise RuntimeError(f'{cell_tag} {d}: no epoch time block in {sp} - '
                           f'REFUSING to write an archive frame without its own time')
    if hs.get('BMAJ') is None:
        raise RuntimeError(f'{cell_tag} {d}: no beam in {sp} - REFUSING')
    h = WCS(hdr0).celestial.to_header()
    h['BUNIT'] = ('Jy/beam', 'Brightness unit')
    h['TELESCOP'] = ('OVRO-LWA', 'Telescope')
    mh = fits.getheader(master_file)
    from exopipe.phase3.core import v_state as _VS
    loo_used = bool(loo_file and os.path.exists(loo_file))
    bare = _VS.bare(hs, sp)
    if bare:                                                   # nothing was subtracted: no parent master to name
        loo_used = False
    extra = {
        'LOOMSTR': (loo_used, 'Differenced against leave-one-out master'),
        'MSTRFILE': (os.path.basename(loo_file if loo_used else master_file)[:68],
                     'Master actually subtracted'),
        'MSTRNSTK': (int(mh.get('NSTACK', 0)), 'Parent master: epochs in stack'),
        'MSTRCOOP': (str(mh.get('COADDOP', ''))[:20], 'Parent master: co-add operator'),
        'MSTRMJD': (float(mh.get('MJD-MID', 0.0)), 'Parent master: midpoint MJD'),
        'MSTRDIG': (str(mh.get('CONSTDIG', 'legacy-no-digest'))[:32], 'Parent master constituent digest (CONSTDIG)'),
        'STRIWIN': (0.0 if _STRIATION_OFF else float(8.0 * em * cd), '[deg] Striation window (8 x beam; 0 = not applied)'),
        'CADENCE': (cadence, 'Frame cadence'),
    }
    if mh.get('HRSCVER'):       # the flux-scale version of the co-add (coadd_numbers.CARD_VER): MSTRDIG names its nights only
        extra['MSTRHRV'] = (str(mh['HRSCVER'])[:68], 'Parent master flux-scale version (HRSCVER)')
    if bare:
        extra = {_k: _v for _k, _v in extra.items() if not _k.startswith('MSTR')}
        extra['MSTRFILE'] = ('none', 'No master subtracted')
        extra['VCOADD'] = _VS.BARE_CARD
    if cadence == '10min':
        # contract step 66 (2026-09-12): the archived 10-minute search frame carries its bin cards from the
        # subtracted frame (bin master name and digest, leave-one-out flag and N, night flux factor)
        for _k, _c in (('BINMSTR', 'central bin master (Coadd/.../10min)'), ('BINLOO', 'subtracted its own leave-one-out bin master'),
                       ('BINNCO', 'constituents of the LOO bin master'), ('BINDIG', 'constituent digest of the bin master'),
                       ('FLUXDC', 'night DC flux factor (no gradient)'), ('PBRATIO', 'PB ratio step (none for per-bin masters)')):
            if hs.get(_k) is not None:
                extra[_k] = (hs.get(_k), _c)
    extra.update({
        'RUNLABEL': (str(label)[:20], 'Search run label'),
        'ORIGIN': ('exopipe phase3_deep search frame', 'Producer'),
    })
    if loo_used:
        extra['LOOEXCL'] = (d, 'Epoch excluded from the LOO master')
    # Conformant names (Gregg 2026-10-16 "Please make all filesnames conformant"): a deep frame is its residual's pixels
    # minus the striation model, so it carries the residual's flux-scale and master-dewarp provenance - the SH*, FLUX* and
    # MDW* cards - and the name tokens they back as the epochs' names do (shflux: SHSCALE; mdewarp: MDWARP). The 10-minute
    # cadence keeps its names until its own rename.
    _ptok = []
    if cadence == 'deep':
        for _k in hs:
            if _PROV_CARD.match(_k):
                extra[_k] = (hs[_k], hs.comments[_k])
        _ptok = (['shflux'] if hs.get('SHSCALE') is not None else []) + (['mdewarp'] if hs.get('MDWARP') is not None else [])
    basis = str(hs.get('TIMEFIX', 'v2-phase2')).replace('v2-', '', 1)
    prod.write_standard_header(
        h, scope=scope, stokes=stokes, start=start, end=end,
        inttime_s=hs.get('INTTIME'), time_basis=basis,
        beam=(float(hs['BMAJ']), float(hs['BMIN']), float(hs.get('BPA', 0.0))),
        ebeam=(float(em * cd), float(em * cd), 0.0),
        thermnoi=thermnoi, imgrms=imgrms, pbcorr=False, dewarped=True,
        aligned=True, alignref=os.path.basename(align_file),
        msub=True, msubfile=os.path.basename(loo_file if loo_used else master_file),
        ssub=not _STRIATION_OFF, p2run=hs.get('P2RUN'), calbp=hs.get('CALBP'),
        lstbin=(int(hs['LSTBIN']) if cadence == '10min' and hs.get('LSTBIN') is not None else None),
        p1run=hs.get('P1RUN'), extra=extra, validate=False,
        # the night's own frequency (Gregg 2026-12-11): _residual_frequency (carried by the residual, else read from its own
        # Phase-2 source for deep; a 10-minute stack built before 2026-12-11: from its archived 10-s frames,
        # lib/search/stack_frequency)
        freq=_frame_frequency(sp, hs, base, d, scope, stokes, cadence, f'{cell_tag} {d}: {os.path.basename(sp)}'))
    if bare:
        h['MSUB'] = (False, 'Master co-add subtracted')
        h.remove('MSUBFILE', ignore_missing=True)
    try:
        h['PRODNAME'] = (prod.build_name(
            scope, stokes, cadence, 'Taper',
            -0.75 if (stokes == 'I' and cadence == 'deep') else 0.0,
            # ('msub' marks a search frame: the archive, install and page steps select by it; what was subtracted: MSTRFILE)
            proc=['dewarped', 'aligned', 'msub'] + ([] if _STRIATION_OFF else ['ssub']) + _ptok,
            lst=cell_tag.split()[0], epoch=start,
            lst_bin=(int(hs.get('LSTBIN')) if cadence == '10min' and hs.get('LSTBIN') is not None else None)),
            'Conformant product name')
    except Exception as _e:   # naming grammar gap -> held for review, never silent
        from exopipe.phase3.core import fallback      # WAVE2 B-30
        fallback.site('fallbacks.SEARCH_PRODNAME_FALLBACK', f'{sp}: build_name refused ({_e}) - the search frame would '
                      f'be named unknown')
        h['PRODNAME'] = ('unknown', f'build_name refused: {str(_e)[:40]}')
    h.add_history(f'{label} {stokes} search frame: {os.path.basename(sp)} '
                  + ('(epoch), no co-add subtracted,' if bare else f'(epoch) minus {extra["MSTRFILE"][0]}')
                  + ' minus striation model')
    return h


def _size_test(c, snr, epoch_bmaj_deg, cd, stokes, resid, bpix, epoch_bmin_deg=None, rule=None, band=None):   # WAVE2 SIZE-RULE: rule, band
    """Gaussian-fit SIZE test (Gregg 2026-09-04): for |local SNR| > 8, remove
    when (fitted FWHM major - its 1-sigma uncertainty) exceeds SIZE_FLOOR_BEAMS x
    the epoch's own beam major axis; flag between SIZE_FLAG_BEAMS and the floor.
    V uses the BDSF-fitted shape recorded at extraction (bmaj_fit_deg, err);
    I uses the catalog photometry fit (Gaussian on the residual stamp) because
    the I extractor records no shape. Failed/missing fit => keep (never veto on
    the fitter's own failure). Returns (size_beams or '', 'remove'|'flag'|'').
    WAVE2 SIZE-RULE (R-GREGG-20261022-ALL-APPROVED-SIZE-GATE-READMISSION-SUBAGENTS): with ``rule`` (the tier's calibration
    product, lib/search/size_rule.Envelope) the ruled rule instead, at EVERY S/N - one Gaussian on the epoch beam's stamp in
    both Stokes, removed above max(1.5, the injected point sources' 99th percentile at the fit's own S/N), ``band`` its class."""
    if rule is not None:                                                                         # WAVE2 SIZE-RULE
        from exopipe.phase3.lib.search import size_rule as _SZ                                  # WAVE2 SIZE-RULE
        return _SZ.engine_test(c, stokes, band, resid, epoch_bmaj_deg, epoch_bmin_deg, cd, rule,   # WAVE2 SIZE-RULE
                               SIZE_SNR_GATE, SIZE_FLAG_BEAMS, AXIS_FLAG)                        # WAVE2 SIZE-RULE
    if not epoch_bmaj_deg or not np.isfinite(epoch_bmaj_deg) or epoch_bmaj_deg <= 0:
        return '', ''
    mj = err = None
    if stokes == 'V':
        mj, err = c.get('bmaj_fit_deg'), c.get('bmaj_fit_err_deg') or 0.0
    else:
        _ph = pc.gaussian_photometry(resid, int(c['pix_x']), int(c['pix_y']), bpix, cd)
        if _ph:
            mj = _ph['fwhm_maj_arcmin'] / 60.0
            err = (_ph.get('fwhm_maj_err_arcmin') or 0.0) / 60.0
    if mj is None or not np.isfinite(mj) or mj <= 0:
        return '', ''
    ratio = float(mj) / float(epoch_bmaj_deg)
    c['size_beams'] = round(ratio, 2)
    # 2026-09-08: keep the Card 9 allowance itself on the row (in beams), so the exact
    # quantity the gate tested - (Maj - 1 sigma)/BMAJ - is reconstructable from the ledger
    if err is not None and np.isfinite(err):
        c['size_err_beams'] = round(float(err) / float(epoch_bmaj_deg), 3)
    # AXIS-RATIO test (Gregg approved 2026-09-05): fitted axis ratio over the epoch
    # beam's own axis ratio; remove > AXIS_REMOVE above 8 sigma, flag AXIS_FLAG-AXIS_REMOVE,
    # nothing below 8 sigma. Measured: every known real (EQ Peg, FI Cnc, J0410 pulses)
    # within 0.70-1.16; gold real p95 1.25; the elongated I-Blue class sits at 2-15.
    _an = None
    try:
        if stokes == 'V':
            _mn = c.get('bmin_fit_deg')
            _ar = float(mj) / float(_mn) if _mn and float(_mn) > 0 else None
        else:
            _ar = float(_ph['axis_ratio']) if _ph and _ph.get('axis_ratio') else None
        if _ar and epoch_bmin_deg and float(epoch_bmin_deg) > 0:
            _an = _ar / (float(epoch_bmaj_deg) / float(epoch_bmin_deg))
            c['axis_norm'] = round(_an, 2)
    except Exception:
        _an = None
    if abs(snr) <= SIZE_SNR_GATE:
        return c['size_beams'], ''
    eff = (float(mj) - float(err if np.isfinite(err) else 0.0)) / float(epoch_bmaj_deg)
    if eff > SIZE_FLOOR_BEAMS:
        return c['size_beams'], 'remove'
    if _an is not None and _an > AXIS_REMOVE:
        return c['size_beams'], 'remove-axis'
    verdict = ''
    if ratio > SIZE_FLAG_BEAMS:
        c['size_flag'] = f'size {SIZE_FLAG_BEAMS}-{SIZE_FLOOR_BEAMS} beams'; verdict = 'flag'
    if _an is not None and _an > AXIS_FLAG:
        c['axis_flag'] = f'axis {AXIS_FLAG}-{AXIS_REMOVE} x beam'; verdict = verdict or 'flag'
    return c['size_beams'], verdict


def _epoch_bmaj(base, d, scope, stokes):
    try:
        return float(fits.getheader(f'{base}/subtracted/{d}_{stokes}_sub_{scope}.fits')['BMAJ'])
    except Exception:
        return None


def _epoch_bmin(base, d, scope, stokes):
    try:
        return float(fits.getheader(f'{base}/subtracted/{d}_{stokes}_sub_{scope}.fits')['BMIN'])
    except Exception:
        return None


_PB_CACHE = {}


def _write_pbcorr_sibling(frame_path, data, hdr, base, scope, cell_tag, d, pbp=None, robust=None):
    """S15.2 lowest-level file (4): the primary-beam-corrected sibling of the
    search frame, from the cell's time-integrated PB map (coadd_final/PB_deep).
    Conformant from birth: the frame's header + PBCORR=True + its own PRODNAME.
    Missing PB map = REFUSAL (a ruled product cannot be silently absent)."""
    # deep: the map of the frame's robust weighting (PB step 2, 2026-10-01: I Robust -0.75 -> PB_deep_R075, V Robust 0 ->
    # PB_deep, or PB_deep_V where the cell has the empirical beam); 10 minutes: the frame's bin PB map (contract step 61/66)
    if pbp is None:
        from exopipe.phase3.lib.masters.pb_apply import cell_pb as _cpb
        pbp = _cpb(f'{base}/coadd_final', scope, robust, str(hdr['STOKES']).strip())      # no default: a V image must not get the I map
    if pbp not in _PB_CACHE:
        if not os.path.exists(pbp):
            from exopipe.phase3.core import fallback      # WAVE2 B-30
            fallback.site('fallbacks.SEARCH_PB_SIBLING_FALLBACK', f'{cell_tag} {d}: PB map {pbp} missing - the pbcorr '
                          f'sibling of {os.path.basename(frame_path)} would not be written (recorded as owed)')
            # 2026-09-04 23:10 UT: 42 of 96 wideband cells have NO PB map at their
            # canonical root (a MASTER-class gap, not a search defect). The search
            # frame is still written; the sibling is RECORDED as owed and generated
            # once the PB maps exist (phase3_pbcorr_masters).
            _rf = f"{os.environ.get('P3_STAGING_ROOT', '.')}/pbcorr_missing_{cell_tag.replace(' ', '_')}.csv"
            with open(_rf, 'a') as _fh:
                _fh.write(f'{cell_tag},{d},{os.path.basename(frame_path)},{pbp}\n')
            print(f'  {cell_tag} {d}: PB map {pbp} MISSING - pbcorr sibling NOT written '
                  f'(recorded in {os.path.basename(_rf)}; master-class gap)', flush=True)
            return None
        _pb = np.squeeze(fits.getdata(pbp)).astype(np.float32)
        _PB_CACHE[pbp] = np.where(_pb > 0.05, _pb, np.nan)
    pb = _PB_CACHE[pbp]
    if pb.shape != data.shape:
        raise RuntimeError(f'{cell_tag} {d}: PB map shape {pb.shape} != frame {data.shape}; REFUSING')
    h = hdr.copy()
    h['PBCORR'] = (True, 'Primary-beam corrected')
    h['PBFILE'] = (os.path.basename(pbp)[:68], 'PB map applied')
    pn = str(hdr.get('PRODNAME', ''))
    h['PRODNAME'] = (pn.replace('_dewarped_', '_pbcorr_dewarped_', 1) if '_dewarped_' in pn else 'unknown',
                     'Conformant product name')
    out = frame_path.replace('_redo_resid_', '_redo_resid_pbcorr_')
    _write_archive_frame(out, data / pb, h, cell_tag, d)
    return out


def _write_sigstack(sstack, hdr0, run_root, lst, scope, stokes, night=None):   # WAVE2 D-ADMIT: night
    """Persist the per-pixel across-epoch noise map (grammar token 'sigstack';
    products audit B-11: built in memory only before 2026-09-04). Archive class
    to be ruled; written under the run root so the gate's input is on disk."""
    if sstack is None:
        return None
    d = f'{run_root}/sigstack'; os.makedirs(d, exist_ok=True)
    p = f'{d}/{lst}_{scope}_{stokes}_sigstack' + (f'_{night}' if night else '') + '.fits'   # WAVE2 D-ADMIT: an admitted night's own
    h = WCS(hdr0).celestial.to_header()
    for k in ('DATE-OBS', 'DATE-END', 'MJD-OBS', 'MJD-MID', 'DURATION', 'INTTIME', 'TIMEFIX',
              'BMAJ', 'BMIN', 'BPA', 'RESTFRQ', 'NSTACK', 'NCOADD', 'COADDOP', 'HRSCVER'):   # HRSCVER: an append checks it
        if k in hdr0:
            h[k] = hdr0[k]
    h['BUNIT'] = ('ratio', 'across-epoch MAD noise / thermal, floored at 1')
    h['PRODUCT'] = ('sigstack', 'Ensemble per-pixel noise-structure map')
    h['STOKES'] = (stokes, 'Stokes parameter')
    if night:                                                              # WAVE2 D-ADMIT
        h['ADMITTED'] = (night, 'the cell\'s searched nights plus this admitted night')
    placement.sweep([p])                # a killed earlier write's temporary file (not modified for an hour)
    with placement.atomic(p) as _t:     # placed: the replaced map's group, mode and ACL, or the directory's rule (core/placement)
        fits.writeto(_t, np.asarray(sstack, dtype=np.float32), h)
    return p


def _archive_root():
    return os.environ.get('P3_ARCHIVE_ROOT', '/lustre/pipeline/exopipe/phase3')   # read at CALL time


def _frame_current(path, hdr):
    """A work search frame kept from an earlier run is reused only when its frequency cards (RESTFRQ, CRVAL3, FREQSRC) are
    the ones this run writes (``hdr``, _archive_frame_header's; a card absent from both is the same); otherwise - written
    before 2026-12-11 with cfg's band center, or from another source - it is written again."""
    if not os.path.exists(path):
        return False
    from exopipe.phase3.lib.masters.coadd import _r1_same
    h = fits.getheader(path, memmap=False)
    for k in ('RESTFRQ', 'CRVAL3'):
        if (k in h) != (k in hdr) or (k in h and not _r1_same(h[k], hdr[k])):
            return False
    return h.get('FREQSRC') == hdr.get('FREQSRC')


def _archive_frame_publish(path, lst, scope, d, stokes, cadence, cell_tag):
    """Write a deep search frame (or its pbcorr sibling) into the ratified archive tree
    {LST}/{date}/{RUN}/{band}/{Stokes}/deep/<PRODNAME>.fits (Gregg 2026-09-09, contract
    steps 0.4/51). Deep cadence only; P3_ARCHIVE_RUN names the generation; P3_ARCHIVE_WRITE=0
    is the only way to search without archiving (scratch, never production). The frame is written by
    _archive_write_merged (the superseded frame's header updated with the search's cards, validated; a refusal
    leaves the archive frame as it was and, its text holding REFUSING, refuses this (cell, Stokes) unit only)."""
    if os.environ.get('P3_ARCHIVE_WRITE') == '0':
        return None
    # 2026-09-12 (contract step 66, Gregg "other recommendations approved"): the 10-minute cadence archives its
    # search frames too, under {LST}/{night}/{RUN}/{band}/{Stokes}/10min/ (the night = the frame key's date part).
    if cadence not in ('deep', '10min'):
        return None
    run = os.environ.get('P3_ARCHIVE_RUN')
    if not run:
        raise RuntimeError(f'{cell_tag} {d}: P3_ARCHIVE_RUN unset - the generation Run directory must be '
                           f'named; REFUSING to write a {cadence} search frame outside the archive (contract 51/66)')
    name = str(fits.getheader(path).get('PRODNAME', '') or '')
    if not name or name == 'unknown':
        raise RuntimeError(f'{cell_tag} {d}: {os.path.basename(path)} has no PRODNAME; REFUSING to archive')
    _night = d[:10]
    dst = f'{_archive_root()}/{lst}/{_night}/{run}/{scope}/{stokes}/{cadence}/{name if name.endswith(".fits") else name + ".fits"}'
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    # An archived frame whose RESTFRQ or CRVAL3 would change is not replaced (2026-12-11: the frame carries its night's own
    # frequency; the archived frames carry cfg's band center, and rewriting archived files is Gregg's decision): REFUSING,
    # this (cell, Stokes) unit only, as the merge's own refusals; a new Run is unaffected
    refuse_archive_frequency_rewrite(path, dst)
    # WAVE2 ARCHIVE-HEADER (the refactor chat's decision (3) of 2026-11-27: never an archive frame with fewer standard cards
    # than the frame it supersedes; case (b) - archived search frames' cards ARE read: the BMAJ gate, archive push/audit
    # content tests, the pages' cutouts): the archive frame is the superseded frame's full header updated with the search's
    # own cards and the work frame's pixels, validated before it is placed; a frame with no predecessor validates or refuses
    _archive_write_merged(path, dst, _archive_predecessor(dst), cell_tag, d)
    return dst


# the cards a header carries for its data layout and checksums, never carried from another file
_STRUCT_CARD = re.compile(r'^(SIMPLE|XTENSION|BITPIX|NAXIS\d*|EXTEND|PCOUNT|GCOUNT|BSCALE|BZERO|BLANK|CHECKSUM|DATASUM|END)$')
# the world coordinate cards, the observer's place and the time reference (fix round 2 item (9) added RADECSYS, OBSGEO-*,
# MJD-OBS and the DATE-OBS / MJDREF time family): a predecessor's card of these the search's frame lacks would mix two coordinate
# systems or two time blocks - never carried, never silently dropped (the merge refuses, naming them)
_WCS_CARD = re.compile(r'^(WCSAXES\w?|WCSNAME\w?|CTYPE\d+\w?|CRVAL\d+\w?|CRPIX\d+\w?|CDELT\d+\w?|CUNIT\d+\w?|CROTA\d+|'
                       r'PC\d+_\d+\w?|CD\d+_\d+\w?|PV\d+_\d+\w?|PS\d+_\d+\w?|LONPOLE\w?|LATPOLE\w?|RADESYS\w?|RADECSYS|'
                       r'EQUINOX\w?|EPOCH|MJDREF\w*|JDREF\w*|DATEREF|RESTFRQ\w?|RESTFREQ|RESTWAV\w?|SPECSYS\w?|SSYSOBS\w?|VELREF|'
                       r'OBSGEO-[XYZBLH]|DATE-OBS|DATE-BEG|DATE-AVG|DATE-END|MJD-OBS|MJD-BEG|MJD-AVG|MJD-END|MJD-MID|TIMESYS|'
                       r'TREFPOS|TREFDIR|TIMEUNIT|PLEPHEM|TSTART|TSTOP)$')


# WAVE2 ARCHIVE-HEADER (the refactor chat's decision (6b) of 2026-11-27, fix round 2 item (8)): the SEARCH-OWNED cards - the
# cards a deep-search engine writes on a search frame from its own measurements, rules and gate values. Never carried from the
# frame an archive frame supersedes: a value the new search does not write is the earlier search's (dropped, named in a HISTORY
# line). Derived from source, checked in as tests/fixtures/search_owned_cards.json (its sources list every commit scanned) and
# re-derived by tests/test_search_archive_header.py. What was scanned:
#   - every committed version of production's deep frame writer: each tracked file named *phase3_deep.py in the repositories
#     /lustre/gh/main/exopipe (exopipe/phase3/phase3_deep.py, 79 commits 2026-08-12 .. 2026-11-17, 68 of them with an archive
#     frame writer, from 2026-09-04) and /lustre/gh/main/exopipe_ops (its 4 copies: the two 2026-11-08 patches, the 2026-09-08
#     staged gate, publish_staging - 7 commits), read with git log --follow and git show per commit; plus v2's writer, this
#     module;
#   - in each version, the archive frame writers _archive_frame_header, _write_pbcorr_sibling and _write_archive_frame: their
#     literal card names, and the write_standard_header arguments _archive_frame_header computes itself (ebeam, imgrms,
#     thermnoi, pbcorr, dewarped, aligned / alignref, msub / msubfile, ssub) - not those it reads from the epoch's Stage-1
#     product (time block, beam, P1RUN, P2RUN, CALBP, LSTBIN), not the cards it copies from that product (SH*, FLUX*, MDW*,
#     BIN*), not the coordinate cards;
#   - those arguments' cards in the standard header (core.products.write_standard_header = phase3_products.write_standard_header;
#     none of its 11 committed versions names a card the newest lacks);
#   less THERMNOI, the frame's noise card (decision (1) of 2026-10-16: "THERMNOI stays the frame's noise card").
# The history adds no card beyond these 26. New: MSTRHRV (2026-12-29), the parent co-add's flux-scale version; VCOADD (2026-12-30),
# a Stokes V frame from which no co-add was subtracted.
SEARCH_OWNED_CARDS = frozenset((
    'BUNIT', 'TELESCOP', 'LOOMSTR', 'LOOEXCL', 'MSTRFILE', 'MSTRNSTK', 'MSTRCOOP', 'MSTRMJD', 'MSTRDIG', 'MSTRHRV', 'STRIWIN',
    'CADENCE', 'VCOADD',
    'RUNLABEL', 'ORIGIN', 'PRODNAME', 'PBCORR', 'PBFILE',                                      # the frame writers' literals
    'EBMAJ', 'EBMIN', 'EBPA', 'IMGRMS', 'DEWARPED', 'ALIGNED', 'ALIGNREF', 'MSUB', 'MSUBFILE', 'SSUB'))   # the standard header's
# the engine's record of each archive frame it wrote (P3_ARCHIVE_RECORD, set by the deep step): the frame it superseded, as used
ARCHIVE_RECORD_COLS = ['archive', 'work_frame', 'predecessor', 'predecessor_cards', 'carried', 'dropped', 'written_utc']


def _archive_predecessor(dst):
    """The archive frame ``dst`` supersedes: the same path relative to the archive root under each directory of
    P3_ARCHIVE_PREDECESSOR_ROOTS (os.pathsep-separated, in order; the deep step's archive_predecessor_roots: the archive root -
    the frame in place -, then this launch's own quarantine round - where the pre-search quarantine moved it -, and in the
    window the production archive in place, read only; never an older round), default the archive root alone. None when no
    directory holds it."""
    root = _archive_root()
    rel = os.path.relpath(dst, root)
    if rel.startswith('..'):
        raise RuntimeError(f'{dst} is not under the archive root {root} - REFUSING')
    for r in [x for x in os.environ.get('P3_ARCHIVE_PREDECESSOR_ROOTS', root).split(os.pathsep) if x]:
        p = os.path.join(r, rel)
        if os.path.exists(p):
            return p
    return None


def merged_archive_header(new, old, old_name):
    """The superseded frame's header ``old`` updated with the search's own cards ``new`` (each card of ``new`` with its value
    and comment; COMMENT and HISTORY lines of ``new`` the old header lacks appended), the cards carried from ``old`` named in
    a HISTORY line. A search-owned card of ``old`` (SEARCH_OWNED_CARDS, and the HRSC* cards of the flux scale) the search's frame
    does not write is dropped, each named in a HISTORY line (dropped_history): its value is the earlier search's. Returns
    (header, carried keywords, dropped keywords).
    Refuses (RuntimeError, naming every one) the cards of ``old`` in _WCS_CARD the search's frame lacks - the world
    coordinate cards, RADECSYS, the observer's place (OBSGEO-*) and the time family (DATE-OBS, MJD-OBS, MJDREF, TIMESYS, ...):
    never carried and never silently dropped, the merged header would mix two coordinate systems or two time blocks."""
    out = fits.Header()
    newkeys = {c.keyword for c in new.cards if c.keyword not in ('COMMENT', 'HISTORY', '')}
    carried, dropped, wcs = [], [], []
    for c in old.cards:
        k = c.keyword
        if _STRUCT_CARD.match(k):
            continue
        if k not in ('COMMENT', 'HISTORY', '') and k not in newkeys:
            if _WCS_CARD.match(k):
                wcs.append(k)
                continue
            if k in SEARCH_OWNED_CARDS or k.startswith('HRSC'):      # the flux scale of the earlier search's Master
                dropped.append(k)
                continue
            carried.append(k)
        out.append(c, end=True)
    if wcs:
        raise RuntimeError(f'{old_name}: the superseded frame carries the coordinate card(s) {" ".join(wcs)} the search\'s '
                           f'frame lacks - the merged header would mix two coordinate systems or time blocks; REFUSING')
    oldtxt = {kw: ({str(v) for v in old.get(kw, [])} if kw in old else set()) for kw in ('COMMENT', 'HISTORY')}
    for c in new.cards:
        k = c.keyword
        if _STRUCT_CARD.match(k) or k == '':
            continue
        if k in ('COMMENT', 'HISTORY'):
            if str(c.value) not in oldtxt[k]:
                (out.add_comment if k == 'COMMENT' else out.add_history)(str(c.value))
            continue
        out[k] = (c.value, c.comment)
    if carried:
        out.add_history('cards carried from the superseded archive frame: ' + ' '.join(carried))
    for k in dropped:                    # one line per card: a HISTORY value over 72 characters is split across cards
        out.add_history(dropped_history(k))
    return out, carried, dropped


def dropped_history(k):
    """The HISTORY line naming a search-owned card of the superseded frame the search did not write (one card, under 72
    characters)."""
    return f'dropped search card {k} of the superseded frame: not written now'


def _archive_record(row):
    """Append one row (ARCHIVE_RECORD_COLS) to the engine's archive record P3_ARCHIVE_RECORD, when the deep step names one:
    the frame each archive frame superseded, as the engine used it (its content test reads it)."""
    p = os.environ.get('P3_ARCHIVE_RECORD')
    if not p:
        return
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'a', newline='') as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        w = csv.writer(fh)
        if fh.tell() == 0:
            w.writerow(ARCHIVE_RECORD_COLS)
        w.writerow([row.get(k, '') for k in ARCHIVE_RECORD_COLS])
        fh.flush()
        os.fsync(fh.fileno())
        fcntl.flock(fh, fcntl.LOCK_UN)


def _archive_write_merged(path, dst, pred, cell_tag, d):
    """Write the archive frame ``dst``: the work frame's pixels with the merged header (merged_archive_header of the
    predecessor ``pred``, or the work frame's own header when there is none), validated at level 'full' on a temporary file
    beside ``dst`` and placed only when valid and when its pixels are the work frame's, bit for bit (core/placement.atomic:
    the replaced frame's group, mode and ACL, or the directory's rule for a new one; the work frame's times, as copy2 gave
    them). Every card of the predecessor is in the written frame, or nothing is placed. A refusal leaves ``dst`` as it was."""
    from exopipe.common.validate_fits_headers import validate_header
    with fits.open(path, memmap=False) as h:
        new, data = h[0].header.copy(), np.array(h[0].data)
    carried, dropped, pcards = [], [], []
    if pred:
        with fits.open(pred, memmap=False, lazy_load_hdus=True) as h:   # never memory-mapped (Lustre)
            old = h[0].header.copy()
        hdr, carried, dropped = merged_archive_header(new, old, f'{cell_tag} {d} {os.path.basename(pred)}')
        pcards = sorted({c.keyword for c in old.cards if not _STRUCT_CARD.match(c.keyword)} - {'COMMENT', 'HISTORY', ''})
        # every card of the predecessor, but its search-owned cards this search does not write (dropped, named above)
        lost = sorted({c.keyword for c in old.cards if not _STRUCT_CARD.match(c.keyword)} - set(hdr.keys()) - SEARCH_OWNED_CARDS)
        if lost:
            raise RuntimeError(f'{cell_tag} {d}: the archive frame would lack card(s) {lost} of the frame it supersedes '
                               f'({pred}) - REFUSING')
    else:
        hdr = new
    placement.sweep([dst])              # a killed earlier write's temporary file (not modified for an hour)
    with placement.atomic(dst) as _tmp:
        fits.writeto(_tmp, data, hdr)
        rep = validate_header(_tmp, level='full')
        if not rep.ok:
            raise RuntimeError(f'{cell_tag} {d}: archive frame header validation FAILED for {os.path.basename(dst)} '
                               f'({"; ".join(rep.errors)[:300]}) - REFUSING to archive')
        with fits.open(_tmp, memmap=False) as h:
            back = np.asarray(h[0].data)
        if back.shape != data.shape or back.dtype != data.dtype or not np.array_equal(back.view(np.uint8), data.view(np.uint8)):
            raise RuntimeError(f'{cell_tag} {d}: the archive frame written for {os.path.basename(dst)} does not hold the work '
                               f'frame\'s pixels bit for bit - REFUSING')
    st = os.stat(path)
    os.utime(dst, ns=(st.st_atime_ns, st.st_mtime_ns))
    _archive_record(dict(archive=dst, work_frame=path, predecessor=pred or '', predecessor_cards=' '.join(pcards),
                         carried=' '.join(carried), dropped=' '.join(dropped),
                         written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
    print(f'  archive {os.path.basename(dst)}: ' + (f'header of the superseded {pred}' + (f', carried {" ".join(carried)}'
                                                                                         if carried else ', nothing carried')
                                                    + (f', dropped {" ".join(dropped)}' if dropped else '')
                                                    if pred else 'no superseded frame (its own header, validated)'),
          flush=True)


def _write_archive_frame(path, data, hdr, cell_tag, d):
    """Atomic write + write-time validation gate (refuses, never warns): the frame is written to a temporary
    file beside ``path`` and its header validated there; only a valid frame is placed (core/placement.atomic:
    the replaced frame's group, mode and ACL, or the directory's rule for a new one). A header that fails
    (RuntimeError, REFUSING) or a placement refusal (PlacementRefusal) leaves ``path`` as it was and no
    temporary file."""
    from exopipe.common.validate_fits_headers import validate_header
    placement.sweep([path])             # a killed earlier write's temporary file (not modified for an hour)
    with placement.atomic(path) as _tmp:
        fits.writeto(_tmp, data.astype(np.float32), hdr)
        rep = validate_header(_tmp, level='standard')
        if not rep.ok:
            raise RuntimeError(f'{cell_tag} {d}: archive frame header validation FAILED '
                               f'({"; ".join(rep.errors)[:300]}) - REFUSING to archive')


def run_deep_cell(lst, scope, label='PROD', included_dates=None, stokes='IV',
                  cadence='deep', nonmember_nights=None):
    """cadence='deep' (hour epochs from the co-add's Stage-1 products) or '10min'
    (frames from tenmin_frames: PB-ratioed, DC-scaled, night-flow-aligned 10-minute
    images minus the Taper Robust 0 master; keys 'YYYY-MM-DDTkk'). Everything after
    the frame source is the same chain (Gregg 2026-09-08: 'identical to deep')."""
    t0 = time.time()
    if cadence not in ('deep', '10min'):
        raise ValueError(f'cadence {cadence!r}: deep or 10min')
    from exopipe.phase3.tenmin_frames import key_date as _kd, tenmin_root as _tr
    if cadence == 'deep':
        _kd = lambda d: d
    os.environ['P3_CADENCE'] = cadence
    global _STRIATION_OFF, _STREAM
    if os.environ.get('P3_STREAM_RESID') is None:
        # 2026-09-12: streaming is the DEFAULT for both cadences. Validated bit-identical at 10 minutes (10h Red,
        # 2 nights: catalog, 1,086 gate-ledger rows, 12 archived frames) and at deep (00h 50MHz, 6 epochs, both
        # Stokes: catalog 81 rows, 2,054 ledger rows, 16 archived frames). P3_STREAM_RESID=0 restores the
        # in-memory path for either cadence.
        _STREAM = True
    if _STREAM:
        print(f'  {lst} {scope}: STREAMING chain (flows/epochs on demand, residuals spilled to {WORKROOT})', flush=True)
    if cadence == '10min':
        # GREGG 2026-09-11 (battery card section 9 approved): 10-minute tier elevation floor 25 deg, both
        # Stokes (deep keeps 20.0 / 19.5). Measured: 25 deg removes 17 / 13 per cent of I / V finals at
        # 0.1 / 0.0 per cent injection cost; 30 deg would cost 9 per cent of the searched area.
        sv2.CONFIG['MIN_ELEVATION'] = float(os.environ.get('P3_TENMIN_MIN_ELEVATION', '25.0'))
        sv2.CONFIG['I_MIN_ELEVATION'] = sv2.CONFIG['MIN_ELEVATION']
        print(f'  {lst} {scope}: 10-minute tier elevation floor {sv2.CONFIG["MIN_ELEVATION"]:.1f} deg (Gregg 2026-09-11)')
    if cadence == 'deep':
        # GREGG 2026-10-06 ("3. (c)", after the 20-25 deg analysis: 32 per cent of Stokes I detections in 12 per cent of the sky
        # above 20 deg): the deep elevation floor moves to 25 deg for both Stokes, as the 10-minute tier (was 20.0 / 19.5)
        sv2.CONFIG['MIN_ELEVATION'] = float(os.environ.get('P3_DEEP_MIN_ELEVATION', '25.0'))
        sv2.CONFIG['I_MIN_ELEVATION'] = sv2.CONFIG['MIN_ELEVATION']
        # the Stokes I DETECTION mask is search_i_transients' own (phase3_pipeline.run_identification_i -> sit.make_masks); the
        # 2026-10-06 change set only the V module, so Stokes I still detected down to 20 deg and lost 20-25 deg only at publish
        # (found by the 2026-10-07 rulings audit) - the floor is now the same in both detection masks
        from exopipe.phase3.lib.search import search_i as _sit
        _sit.CONFIG['MIN_ELEVATION'] = sv2.CONFIG['MIN_ELEVATION']
        print(f'  {lst} {scope}: deep elevation floor {sv2.CONFIG["MIN_ELEVATION"]:.1f} deg, Stokes I and V detection masks (Gregg 2026-10-06)')
    if cadence == '10min' and os.environ.get('P3_STRIATION_10MIN') != '1':
        _STRIATION_OFF = True       # Gregg 2026-09-09: striation model OFF at 10 minutes (battery: FPs x3.6-x10 with it on)
        print(f'  {lst} {scope}: 10-minute cadence - striation model OFF (ruling 2026-09-09)', flush=True)
    # G-03 (ratified 2026-07-14/15; Gregg 2026-09-04: 'There is no pre-blank
    # authorized' - removed for the 5th time, now for BOTH Stokes): A-team is a
    # DOWNSTREAM veto stage (Card 6: six sources, V 3.0 deg / I 5.0 deg), never
    # a pre-detection blank. Both chains search the full sky above 20 deg.
    os.environ['P3_ATEAM_MASK_OFF'] = '1'
    base = f'{coadd_root()}/{lst}_{scope}'
    # BUG FIX (Gregg order 2026-08-29): wideband used the Taper R0 I master
    # here while subtracted/*_I_sub_* is built on the Taper R-0.75 chain
    # (coadd_full_pipeline.py:2681) — the epoch reconstruction I_sub+master
    # was therefore a variant hybrid, planting master-gradient artifacts at
    # source positions and mis-calibrating beam-based tests (it also fed the
    # V search's co-located-I context). R-VARIANT-DOC: I = Taper_Robust-0.75.
    _irob = 'R0' if cadence == '10min' else 'R075'   # 10-minute frames exist only as Robust 0
    mI = f'{base}/coadd_final/I_deep_Taper_{_irob}_{scope}.fits'
    if not os.path.exists(mI):
        # 2026-09-04 (silent-skip variant 4: offloaded flows without inputs):
        # a missing master is an input failure, never a skip - REFUSE.
        raise RuntimeError(f'{lst} {scope}: no deep I master at {mI} — '
                           f'inputs missing or unshipped; REFUSING the silent no-op')
    master_I = _load(mI); hdr0 = fits.getheader(mI); cd = abs(hdr0['CDELT1'])
    # ── MASTER-GENERATION GATE (2026-09-01) ────────────────────────────
    # REFUSES, does not warn. The master-creation policy of 2026-08-25
    # (plain inverse-variance mean, no per-pixel clipping along the epoch
    # axis; LOO masters for N_epochs<=20) was ratified and then NOT applied
    # to the subband masters. Because consumers hardcoded a superseded
    # co-add root, a 255-cell subband V fleet ran for hours against
    # sigma-clipped masters, and 70% of the delivered wideband Stokes I
    # list was built on a superseded or pre-policy basis. The clipped
    # masters carry high spatial structure (Gregg, at the 24 Boo position),
    # so searching them is not a degraded result, it is a wrong one.
    # COADDOP exists precisely so the generations can never be confused.
    # Set P3_ALLOW_OLD_MASTERS=1 only for a deliberate archaeological
    # comparison, never for production. MASTER_GEN: the current generation is
    # ivw-mean-v3 (flat-DC flux scale, R-TILT-REMOVED-NEXTGEN landed 2026-09-08).
    # A run launched on the superseded v2 generation must DECLARE it with
    # P3_MASTER_GEN=ivw-mean-v2 (the fleet launcher sets it; logged per cell).
    MASTER_GEN = os.environ.get('P3_MASTER_GEN', 'ivw-mean-v3')
    _op = hdr0.get('COADDOP')
    print(f'  {lst} {scope}: master generation COADDOP={_op!r} (required {MASTER_GEN!r})', flush=True)
    if _op != MASTER_GEN and os.environ.get('P3_ALLOW_OLD_MASTERS') != '1':
        raise RuntimeError(
            f'{lst} {scope}: REFUSING to search a superseded master. '
            f'{mI} has COADDOP={_op!r}, expected {MASTER_GEN!r} '
            f'(plain-mean + LOO policy, ratified 2026-08-25; flat-DC 2026-08-28). Rebuild the '
            f'cell, or point P3_COADD_ROOT at the current-generation root '
            f'(exopipe_ops/resolve_master_root.sh resolves it).')
    # ── MASTER-MEMBERSHIP GATE (2026-10-07, Gregg "Yes, go") ───────────
    # REFUSES, does not warn. The stage-3 (flux-alignment window) membership ruling of 2026-08-26 was applied in August by side
    # scripts and lost at the 2026-09-10 rebuild; stage 2 is the non-matched metric (canon section 7, 2026-09-05). A deep cell is
    # searched only when its master's member nights satisfy every membership ruling (exopipe.phase3.membership.verify: exclusions,
    # stage 2 with the ruled metric, stage-3 window, night-image and epoch-image checks). Deep cadence only; the 10-minute tier is the
    # snapshot / sub-LST chat's (cross-tier note in the ledger). P3_ALLOW_OLD_MASTERS=1 bypasses it for archaeology, never production.
    if cadence == 'deep' and os.environ.get('P3_ALLOW_OLD_MASTERS') != '1':
        from exopipe.phase3.lib.masters import membership as _MB
        from exopipe.phase3.lib.search import admitted as _ADS             # WAVE2 D-ADMIT: membership read with the admitted nights
        _mv, _mrep = _ADS.verify_master(base, policy=_ADS.policy())        # WAVE2 D-ADMIT, WAVE2 18-MHZ: one verification with the
        #                                                                    step's gate E3 (production: _MB.verify(base))
        _mv = _mv + _MB.verify_products(base)   # membership + what the master must carry (flux scale, PB, dewarp)
        for _x in _mrep:                                                   # WAVE2 D-ADMIT: 'admitted, rebuild pending'
            print(f'  {_x}', flush=True)
        if _mv:
            raise RuntimeError(f'{lst} {scope}: REFUSING to search - the master violates the membership rulings: '
                               + ' | '.join(_mv[:5]) + (f' (+{len(_mv) - 5} more)' if len(_mv) > 5 else ''))
        print(f'  {lst} {scope}: master membership verified against the rulings (stage 2 {_MB.STAGE2_METRIC}, stage-3 window)', flush=True)
    em, en, _, _ = fit_empirical_beam(master_I)
    if not np.isfinite(em) or em <= 0:   # beam fit can fail (e.g. 14h Blue) -> NaN propagates into headers
        print(f'  {lst} {scope}: empirical-beam fit returned NaN; using fallback beam=7px')
        from exopipe.phase3.core import fallback      # WAVE2 B-30
        fallback.site('fallbacks.SEARCH_BEAM_FALLBACK', f'{lst} {scope}: the empirical-beam fit of the I master returned '
                      f'{em} - the search would use a 7-pixel beam')
        em = 7.0; en = 7.0
    beam = em
    ar_max = max(2.0, 1.5 * em / max(en, 1e-3))
    mVp = f'{base}/coadd_final/V_deep_Taper_R0_{scope}.fits'
    if os.path.exists(mVp):
        _opv = fits.getheader(mVp).get('COADDOP')
        if _opv != MASTER_GEN and \
                os.environ.get('P3_ALLOW_OLD_MASTERS') != '1':
            raise RuntimeError(
                f'{lst} {scope}: REFUSING to search a superseded V master. '
                f'{mVp} has COADDOP={_opv!r}, expected {MASTER_GEN!r}.')
    master_V = _load(mVp) if os.path.exists(mVp) else None
    ms_destr, ms_raw = (_mstruct_maps(master_V, mVp, beam)
                        if master_V is not None else (None, None))
    # epoch-product root: the co-add tree (deep) or the 10-minute Stage-1 tree; masters,
    # weights and flows always come from the co-add tree (base)
    ebase = base if cadence == 'deep' else f'{_tr()}/{lst}_{scope}'
    cell_work = f'{WORKROOT}/{lst}_{scope}' + ('' if cadence == 'deep' else '_10min'); os.makedirs(cell_work, exist_ok=True)
    root = os.environ.get('P3_STAGING_ROOT', pc.P.STAGING_ROOT); nwr = 0
    run_root = pc.P.transients_run(root, label, make=True)
    # refusal ledgers (beam gate, sanity gate) live under the RUN root so the
    # fleet ships them (audit R-15: under the input root they were lost on
    # remote nodes and multiplied on lwacalim07); one tag per attempt
    _refdir = f'{run_root}/refusals'; os.makedirs(_refdir, exist_ok=True)
    _refusal_columns(_refdir)
    from exopipe.phase3.lib.search import removal_rules as _RR         # WAVE2 B-02: every removal rule once, in the search
    _b02 = cadence == 'deep' and _RR.search_rules() == 'once-in-search'   # WAVE2 B-02 (step 3a; 'production': none of it)
    _ph = cadence == 'deep' and bool(included_dates)   # PER-HOUR: a deep append, judged by its base's recorded populations
    _ph10 = cadence == '10min' and bool(included_dates)   # PER-HOUR 10-minute: an append (one night's windows), judged by the
    from exopipe.phase3.lib.search import gate_population as _GP   # populations its base attempt recorded (gate_population.csv)
    # PER-HOUR 10-minute, a night OUTSIDE the window Masters (R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS (3): searched as a
    # non-member against the frozen Masters): {night: its alignment rms in mJy}, handed by the step, which holds the evidence
    # (the night's own done tree-entry record; the value of the deep cell's admissions.csv row, whatever that row's verdict).
    # Such a night passes the input-provenance gate and is judged by the Stokes I sanity gates with that value against the
    # median of the build's nights (weights.csv), which it does not enter. Any other use refuses.
    _nm10 = {str(_k): float(_v) for _k, _v in (nonmember_nights or {}).items()}
    if _nm10 and not (_ph10 and all(np.isfinite(_v) and _v > 0 for _v in _nm10.values())
                      and set(_nm10) <= {str(_d)[:10] for _d in included_dates}):
        raise RuntimeError(f'{lst} {scope}: nonmember_nights {_nm10} is for a per-hour 10-minute append of those nights\' own '
                           f'windows, each with a positive alignment rms (cadence {cadence}, included_dates '
                           f'{included_dates}) - REFUSING')
    from exopipe.phase3.lib.search import size_rule as _SZ              # WAVE2 SIZE-RULE (R-GREGG-20261022-ALL-APPROVED-SIZE-GATE-...):
    _szr = _SZ.engine_rule(cadence, lst, stokes)                        # WAVE2 SIZE-RULE: None = production's fixed rule; else the checked
    if _szr is not None:                                                # WAVE2 SIZE-RULE: the rule's floors are its 1.5 / 1.5 - another
        _SZ.check_floors(SIZE_FLOOR_BEAMS, AXIS_REMOVE, 'the engine (P3_SIZE_FLOOR_BEAMS, P3_AXIS_REMOVE)')   # WAVE2 SIZE-RULE: value refuses
    _szm = _SZ.member_window(cadence) if _szr is not None else None     # WAVE2 SIZE-RULE: the fork's member window (deep; 10min: none)
    _SZ.write_run_record(run_root, _szr)                                # WAVE2 SIZE-RULE: calibration product, recorded (one rule per run)
    global _GLED_EXTRA                                                  # WAVE2 SIZE-RULE: the ledger carries the rule's columns
    _GLED_EXTRA = tuple(GLED_COLS_SIZE) if _szr is not None else ()     # WAVE2 SIZE-RULE: under 'envelope' only
    _attempt = time.strftime('%Y%m%dT%H%M%S', time.gmtime())
    # PER-HOUR: an append's base tag - the tag of the base attempt's current refusal rows (gate_population.newest_search_tag,
    # p3s3_merge.py _cur_refusals), read before this append writes any row under its own; its earlier nights' rows are carried
    # under this append's tag (below), because the record's readers keep an attempt's newest tag only
    _base_tag = _GP.newest_search_tag(_refdir, f'{lst}_{scope}') if included_dates else None

    dates = []
    for c in sorted(glob.glob(f'{ebase}/subtracted/*_I_sub_{scope}.fits')):
        m = re.search(r'(\d{4}-\d\d-\d\d(?:T\d\d)?)_I_sub_', os.path.basename(c))
        if m:
            dates.append(m.group(1))
    if len(dates) == 0:
        raise RuntimeError(f'{lst} {scope}: ZERO epochs found — inputs '
                           f'missing/unshipped; REFUSING (a 0-epoch cell '
                           f'is never legitimate)')
    _minE = DEEP_MIN_EPOCHS if cadence == 'deep' else MIN_EPOCHS
    if len(dates) < _minE:
        print(f'  {lst} {scope}: P3-POLICY-SKIP only {len(dates)} epochs (minimum {_minE}, cadence {cadence})'); return 0
    from exopipe.phase3.lib.search import admitted as _ADS                 # WAVE2 D-ADMIT: the nights admitted into this master
    _adm, _adm_bad = _ADS.nights(base, scope, cadence)                     # WAVE2 D-ADMIT ({}, {} under production's reading)
    if _adm:                                                               # WAVE2 D-ADMIT
        print(f'  {lst} {scope}: {len(_adm)} admitted night(s) {sorted(_adm)}, judged against the cell\'s own nights',   # WAVE2 D-ADMIT
              flush=True)
    # ONE FLUX SCALE PER CELL (lib/masters/loo_link.refuse_mix): every night's residual, the V Master, the 10-minute bin Masters and,
    # for an append, the base attempt's stored noise maps carry the flux-scale version of the I Master, or the cell is refused. The
    # maps state the version of the medians recorded with them; medians without a map are of no known version.
    from exopipe.phase3.lib.masters import loo_link as _LK
    _smaps = [f'{run_root}/sigstack/{lst}_{scope}_{_S}_sigstack.fits' for _S in ('I', 'V')] if included_dates else []
    _LK.refuse_mix(f'{lst} {scope}', mI, hdr0, [_p for _p in (
        [f'{ebase}/subtracted/{_d}_{_S}_sub_{scope}.fits' for _d in dates for _S in ('I', 'V')] + [mVp]
        + sorted(glob.glob(f'{ebase}/bin_masters/*.fits')) + _smaps) if os.path.exists(_p)])
    if _smaps and _LK.scale_version(hdr0) and not any(os.path.exists(_p) for _p in _smaps):
        _fmed = _GP.flux_medians(run_root, lst, scope)
        if _fmed:
            raise RuntimeError(f'{lst} {scope}: two flux scales: the Master is of version {_LK.scale_version(hdr0)!r} ({mI}), the '
                               f'medians recorded in {run_root} ({", ".join(_fmed)}) of no stated version (no noise map in '
                               f'sigstack/) - REFUSING')

    mup = f'{cell_work}/master_up2.fits'
    # FLOW-CACHE GENERATION GATE (constituent-generation ruling 2026-08-12, approved
    # 2026-09-05): a flow cache computed against a different master generation is
    # REFUSED (never silently consumed); a legacy cache without a sidecar is recorded
    # as generation-unverified and the sidecar is written after this search.
    import hashlib as _hl, json as _js
    _gen = _hl.md5(np.ascontiguousarray(master_I.astype(np.float32)).tobytes()).hexdigest()
    _gsc = f'{cell_work}/flow_generation.json'
    if os.path.exists(_gsc):
        _g = _js.load(open(_gsc))
        if _g.get('master_md5_data') != _gen:
            raise RuntimeError(f'{lst} {scope}: REFUSING flow cache of another master generation '
                               f'({_g.get("master_md5_data", "?")[:8]} != current {_gen[:8]}; '
                               f'recompute flows against the current master)')
        print(f'  {lst} {scope}: flow cache generation verified ({_gen[:8]})')
    else:
        print(f'  {lst} {scope}: flow cache generation UNVERIFIED (legacy cache, no sidecar) - sidecar written after this search')
    _x2_copy(master_I, hdr0, mup)
    items, epoch_I = [], {}
    _binm = {}
    def _recon_master(d):
        # per-bin masters (Gregg 2026-09-09): a 10-minute frame that was subtracted against its bin
        # master is reconstructed with that bin's central master (BINMSTR), not the deep master
        if cadence != '10min':
            return master_I
        _bm = fits.getheader(f'{ebase}/subtracted/{d}_I_sub_{scope}.fits').get('BINMSTR')
        if not _bm:
            return master_I
        if _bm not in _binm:
            _binm[_bm] = _load(f'{ebase}/bin_masters/{_bm}')
        return _binm[_bm]
    if _STREAM:
        epoch_I = _Lazy()

    def _sub_or_error(_d):                         # the frame's pixels, or the exception reading them raised (re-raised in the
        try:                                       # serial order); the zap and its record stay in this thread, below
            return _read(f'{ebase}/subtracted/{_d}_I_sub_{scope}.fits')
        except Exception as _e:
            return _e
    _ahead = {}                                    # frames read ahead by the threads: at most SEARCH_THREADS held at a time
    for _i, d in enumerate(dates):
        if d not in _ahead:
            _chunk = dates[_i:_i + SEARCH_THREADS]
            _ahead = dict(zip(_chunk, _in_order(_sub_or_error, _chunk, SEARCH_THREADS)))
        _sub = _ahead.pop(d)
        if isinstance(_sub, Exception):
            raise _sub
        ei = _zap(_sub, f'{ebase}/subtracted/{d}_I_sub_{scope}.fits') + _recon_master(d)
        del _sub
        if _STREAM:
            dict.__setitem__(epoch_I, d, (lambda _d=d: _load(f'{ebase}/subtracted/{_d}_I_sub_{scope}.fits') + _recon_master(_d)))
        else:
            epoch_I[d] = ei
        ep_up = f'{cell_work}/ep_{d}_up2.fits'
        _x2_copy(ei, hdr0, ep_up)
        items.append((d, ep_up))
    if _REFINE_OFF:
        print(f'  {lst} {scope}: P3_REFINE_OFF=1 - per-epoch x2 flow refinement SKIPPED (battery variant; night flow only)')
        flows = {d_: None for d_, _p in items}
    else:
        flows = _batch_flows(cell_work, mup, items)
    if not os.path.exists(_gsc):
        # a temporary name unique per call (core/placement.atomic, then placed with the replaced record's group, mode and ACL,
        # or the directory's rule): V and I searches of one cell may run concurrently (2026-09-12 race), so only a temporary
        # file not modified for an hour is a killed writer's leftover (placement.sweep); the dump is not atomic_write_json's
        # (no indent, keys in their order)
        placement.sweep([_gsc])
        with placement.atomic(_gsc) as _t, open(_t, 'w') as _f:
            _js.dump({'master': os.path.basename(mI), 'master_md5_data': _gen,
                      'CONSTDIG': hdr0.get('CONSTDIG', ''), 'written_by': 'phase3_deep', 'n_flows': len(flows)}, _f)
    _noflow = [d for d in dates if d not in flows]   # WAVE2 B-30: the site is after the exclusion gates below
    dates = [d for d in dates if d in flows]
    # (0) drop data_decisions-excluded epochs — the master already excludes them, but the
    # per-epoch residual still exists on disk, so the search would otherwise pull them back
    # in (e.g. vortex night 2025-05-04; mstruct can't catch it — it's not in the master).
    # 10-minute cadence (2026-11-13): the snapshot tiers' scope per night - 'snapshot-gpu' for a GPU-frame night, else 'snapshot'
    # (honors [SNAPSHOT-TIERS-ONLY rows); the deep cadence keeps the default scope (production phase3_deep.py, exopipe 36351ca)
    if cadence == '10min':
        from exopipe.phase3.core.exclusions import refuse_frame_overrides
        from exopipe.phase3.lib.masters.coadd import snapshot_exclusion_test
        refuse_frame_overrides()                   # the cell list and frame root the other 10-minute readers use
        _xtest = snapshot_exclusion_test()
    else:
        _excl = load_exclusions()
        _xtest = lambda _l, _m, _n: is_excluded(_l, _m, _n, _excl)
    _ddrop = [d for d in dates if _xtest(lst, scope, _kd(d))]
    if _ddrop:
        dates = [d for d in dates if d not in _ddrop]
        print(f'  {lst} {scope}: dropped {len(_ddrop)} data_decisions-excluded epoch(s): {_ddrop}')
    # (0-p2) a subband that Phase 2 refused is not searched, nor a band with a refused member (core.exclusions.Admission; approved
    # by Gregg 2026-12-27: no dewarping, wideband images, photometry or search for that subband). An append judges its own
    # epochs only.
    from exopipe.phase3.core.exclusions import Admission as _Adm
    _p2r = _Adm().refusal
    _p2d = {d: _p2r(lst, scope, _kd(d)) for d in dates if not included_dates or d in included_dates}
    _p2d = {d: _w for d, _w in _p2d.items() if _w}
    if _p2d:
        dates = [d for d in dates if d not in _p2d]
        with open(f'{_refdir}/{lst}_{scope}_phase2_excluded.csv', 'a', newline='') as _p2f:
            csv.writer(_p2f, lineterminator='\n').writerows((lst, scope, d, _w, _attempt) for d, _w in sorted(_p2d.items()))
        print(f'  {lst} {scope}: {len(_p2d)} epoch(s) that Phase 2 refused, not searched: {_p2d}')
    if _b02:                                                           # WAVE2 B-02 (step 3c): every night of the cell that
        _ddx = sorted(set(_ddrop) | {d for d in _noflow if _xtest(lst, scope, _kd(d))})   # WAVE2 B-02: data_decisions
        if _ddx:                                                       # WAVE2 B-02: excludes, with a flow or without, recorded -
            with open(f'{_refdir}/{lst}_{scope}_datadecisions_excluded.csv', 'a') as _ddf:   # WAVE2 B-02: the conformance check
                for d in _ddx:                                         # WAVE2 B-02: confirms each is excluded still (a lifted
                    _ddf.write(f'{lst},{scope},{d},{_attempt}\n')      # WAVE2 B-02: exclusion: masters rebuilt, cell re-searched)
    # (0b) NIGHT-IMAGE GATE (Gregg 2026-10-02 "Approved"): one test per night-image, ahead of the search-admission QA
    # below (which keeps its own logic); a night-image the gate failed is refused from BOTH searches, logged per image;
    # a deep cell without the gate record REFUSES (a gate never skips). Deep cadence: the 10-minute tier is the
    # snapshot / sub-LST chat's.
    if cadence == 'deep':
        from exopipe.phase3.lib.masters import night_image_gate as _NG
        try:
            _ngf = _NG.failed_dates(f'{base}/coadd_final')
        except FileNotFoundError:
            raise RuntimeError(f'{lst} {scope}: no {_NG.GATE_FILE} in {base}/coadd_final - the night-image gate '
                               f'(Gregg 2026-10-02) cannot run; REFUSING')
        _ngf = set(_ngf) | _ADS.gate_failures(_adm)[0]                     # WAVE2 D-ADMIT: an admitted night's verdict, admissions.csv
        _ngd = [d for d in dates if _kd(d) in _ngf]
        if _ngd:
            dates = [d for d in dates if d not in _ngd]
            with open(f'{_refdir}/{lst}_{scope}_nightimage_excluded.csv', 'a') as _nf:
                for d in _ngd:
                    _nf.write(f'{lst},{scope},{d},{_attempt}\n')
            print(f'  {lst} {scope}: NIGHT-IMAGE GATE - {len(_ngd)} epoch(s) REFUSED from both searches: {_ngd}')
        # (0c) EPOCH GATE (Gregg 2026-10-04, option B: "Dont force products for crappy nights"): a night whose epoch image
        # fails its content test (coadd_final/epoch_gate.csv, made against THIS cell's current I master) is refused from BOTH
        # searches; a missing or stale record REFUSES the cell (a gate never skips).
        from exopipe.phase3.lib.masters import epoch_gate as _EG
        try:
            _egf = _EG.failed_dates(f'{base}/coadd_final', scope)
        except FileNotFoundError:
            raise RuntimeError(f'{lst} {scope}: no {_EG.GATE_FILE} in {base}/coadd_final - the epoch gate (Gregg 2026-10-04) '
                               f'cannot run; REFUSING')
        _egf = set(_egf) | _ADS.gate_failures(_adm)[1]                     # WAVE2 D-ADMIT: an admitted night's verdict, admissions.csv
        _egd = [d for d in dates if _kd(d) in _egf]
        if _egd:
            dates = [d for d in dates if d not in _egd]
            with open(f'{_refdir}/{lst}_{scope}_epochgate_excluded.csv', 'a') as _ef:
                for d in _egd:
                    _ef.write(f'{lst},{scope},{d},{_attempt}\n')
            print(f'  {lst} {scope}: EPOCH GATE - {len(_egd)} epoch(s) REFUSED from both searches: {_egd}')
    # WAVE2 B-30: epochs without a flow that the gates above do not refuse (data_decisions; deep: night-image, epoch gate)
    _noflow = [d for d in _noflow if not _xtest(lst, scope, _kd(d)) and not _p2r(lst, scope, _kd(d))
               and not (cadence == 'deep' and (_kd(d) in _ngf or _kd(d) in _egf))]
    if _noflow:
        from exopipe.phase3.core import fallback      # WAVE2 B-30
        fallback.site('fallbacks.SEARCH_EPOCH_FLOW_FALLBACK', f'{lst} {scope}: no alignment flow for epoch(s) {_noflow} '
                      f'- they would not be searched', n=len(_noflow))
    # (1) TWO-TIER QUALITY POLICY (Gregg ruling 2026-08-26, supersedes the
    # earlier QA-outlier search drop / G-02): stage-2 QA rejection omits an
    # epoch from the CO-ADD ONLY; every non-data_decisions epoch is still
    # searched. Egregious nights (vortex, large peel errors) are handled by
    # data_decisions via the QA-3 withhold-for-review flow — the old inline
    # drop (motivated by a 79sigma peeling-blowup flooding the list) is now
    # that flow's job, not the search's.
    qa_out = _qa_outlier_dates(lst, scope)
    _qa_note = [d for d in dates if _kd(d) in qa_out]
    if _qa_note:
        print(f'  {lst} {scope}: {len(_qa_note)} coadd-omitted (QA-outlier) epoch(s) '
              f'REMAIN in search per two-tier policy: {_qa_note}')
    skip_I_dates = set()
    # (1b) SEARCH-FRAME SANITY GATE (Gregg NAMED approval 2026-08-29, the
    # narrow resolution of the open whole-image-discard ruling): an epoch
    # whose flux-alignment QA rms exceeds 10x the cell's median epoch rms
    # is numerically broken (over-cleaning class: 19 products measured at
    # 10^5-10^16 Jy/beam, tranche-2a) and is NOT transient-searched. A
    # refusal, logged per image; the only images the search may drop on
    # its own are ones the QA has MEASURED as broken.
    _unm_qa3, _unm_tier = set(), set()   # WAVE2 B-30: epochs the sanity / search-tier gates could not measure
    try:
        import csv as _csv
        _wrows = list(_csv.DictReader(
            open(f'{base}/coadd_final/weights.csv')))
        _wr = {r['date']: float(r['qa3_rms_mjy']) for r in _wrows
               if r.get('qa3_rms_mjy') not in (None, '', 'nan')}
        _fin = sorted(v for v in _wr.values() if np.isfinite(v) and v > 0)
        _nmw = sorted(set(_nm10) & {r['date'] for r in _wrows})            # PER-HOUR 10-minute: a night of the build is no non-member -
        if _nmw:                                                           # EVERY row of the record (with a value or not), and before
            raise RuntimeError(f'{lst} {scope}: night(s) {_nmw} handed as outside the window Masters are in the co-add record '   # the
                               f'{base}/coadd_final/weights.csv - REFUSING')   # minimum-nights branch: the provenance gate exempts them
        if _enough(len(_fin), SANITY_MIN_NIGHTS, f'{lst} {scope}: Stokes I sanity gate, nights with a qa3 rms', perhour=_ph):   # WAVE2 B-30
            _med = _fin[len(_fin) // 2]
            _wr = {**_wr, **_ADS.values(_adm, 'qa3_rms_mjy')}                # WAVE2 D-ADMIT: an admitted night's own value, after the median
            _wr = {**_wr, **_nm10}                                         # the non-member night's own value, after the median
            _unm_qa3 = {d for d in dates if not (_wr.get(_kd(d), 0) > 0)}   # WAVE2 B-30: unmeasured (named after (1e))
            _bad = [d for d in dates
                    if _wr.get(_kd(d), 0) > 10.0 * _med]
            # Stokes I sanity gate at SANITY_I_X (3x, Gregg 2026-09-05: CLEAN-divergence
            # epochs sit at 4-7x; V has no CLEAN step and keeps the 10x gate)
            _badI = [d for d in dates if d not in _bad and _wr.get(_kd(d), 0) > SANITY_I_X * _med]
            if _badI:
                skip_I_dates.update(_badI)
                with open(f'{_refdir}/{lst}_{scope}_sanity_I_excluded.csv', 'a') as _sf:
                    for d in _badI:
                        _sf.write(f'{lst},{scope},{d},{_wr[_kd(d)]:.1f},{_med:.1f},{_attempt}\n')
                print(f'  {lst} {scope}: SANITY GATE (I only) — {len(_badI)} epoch(s) REFUSED from the I search '
                      f'(alignment rms >{SANITY_I_X:.0f}x cell median {_med:.0f} mJy): {_badI}')
            if _bad:
                dates = [d for d in dates if d not in _bad]
                with open(f'{_refdir}/{lst}_{scope}_sanity_excluded.csv', 'a') as _sf:
                    for d in _bad:
                        _sf.write(f'{lst},{scope},{d},{_wr[_kd(d)]:.1f},'
                                  f'{_med:.1f},{_attempt}\n')
                print(f'  {lst} {scope}: SANITY GATE — {len(_bad)} epoch(s) '
                      f'REFUSED from search (alignment rms >10x cell median '
                      f'{_med:.0f} mJy): {_bad}')
    except FileNotFoundError:
        from exopipe.phase3.core import fallback      # WAVE2 B-30
        fallback.site('fallbacks.SEARCH_WEIGHTS_FALLBACK', f'{base}/coadd_final/weights.csv missing - the search-frame '
                      f'sanity gate would not run')
        pass
    # (1c) SEARCH-TIER QUALITY GATE (Gregg 2026-09-09, correcting the reading of the
    # two-tier policy: "we specified a second less stringent threshold for being used
    # for science, but it was still a threshold"; the threshold is the R-GC10 Layer-2
    # search tier: high-rms 4 sigma MAD, no low-side rejection; co-add tier stays 3
    # sigma). Per epoch, either Stokes above median + 4 x 1.4826 x MAD of the cell's
    # stage-1 residual rms (residuals_provisional.csv) REFUSES the epoch from both
    # searches, logged per image. n < 5 nights: gate skips loudly (R-GC10 rider R1).
    # 2026-09-10 (INCIDENT-SEARCH-TIER-GATE-SKIPPED-TABLE-NOT-SHIPPED-AND-STALE): a missing table is a
    # REFUSAL, never a skip; and the table must be THIS generation's - its date set must equal the
    # generation record (weights.csv) - or it is a stale derivative and REFUSES.
    if not os.path.exists(f'{base}/residuals_provisional.csv'):
        raise RuntimeError(f'{lst} {scope}: residuals_provisional.csv missing - the search-tier gate (Gregg '
                           f'2026-09-09, R-GC10 Layer 2) cannot run; REFUSING (never skipped)')
    try:
        import csv as _csv
        _prov = list(_csv.DictReader(open(f'{base}/residuals_provisional.csv')))
        try:
            _wdates = {r['date'] for r in _csv.DictReader(open(f'{base}/coadd_final/weights.csv'))}
        except FileNotFoundError:
            _wdates = None
            from exopipe.phase3.core import fallback      # WAVE2 B-30
            fallback.site('fallbacks.SEARCH_WEIGHTS_FALLBACK', f'{base}/coadd_final/weights.csv missing - the generation '
                          f'check of residuals_provisional.csv would not run')
        _pdates = {r['date'] for r in _prov if r.get('date')}
        if _wdates is not None and _pdates != _wdates:
            raise RuntimeError(f'{lst} {scope}: residuals_provisional.csv is not this generation\'s (table dates '
                               f'{sorted(_pdates ^ _wdates)[:4]} differ from weights.csv) - stale derivative; REFUSING')
        _rmsI = {r['date']: float(r['i_rms_mjy']) for r in _prov if r.get('i_rms_mjy') not in (None, '', 'nan')}
        _rmsV = {r['date']: float(r['v_rms_mjy']) for r in _prov if r.get('v_rms_mjy') not in (None, '', 'nan')}
        _key = _kd
        if cadence == '10min':
            # R-TENMIN-SEARCH-TIER-PER-FRAME (Gregg 2026-09-12 "Per frame is approved"; contract step 56): at 10
            # minutes the admitted unit is the FRAME. Each frame's stage-1 residual (its leave-one-out bin
            # subtraction, subtracted/<key>_<S>_sub) gives an inner rms; the population is every frame of the
            # cell for that Stokes (median + 4 x 1.4826 MAD, no low side; fewer than 5 frames skips loudly);
            # nothing is inherited from the night table (a bad night fails every frame on its own). Either
            # Stokes above threshold refuses the frame from both searches, as at deep.
            from exopipe.phase3.lib.search.identification import inner_rms as _irms
            _rmsI, _rmsV = {}, {}

            def _stage1_rms(_job):                 # one frame: None (no file), a value, or the exception reading it raised
                _fp = f'{ebase}/subtracted/{_job[0]}_{_job[1]}_sub_{scope}.fits'
                if not os.path.exists(_fp):
                    return None
                try:
                    return float(_irms(np.squeeze(fits.getdata(_fp)).astype(float)))
                except Exception as _e:
                    return _e
            _mine = set(included_dates) if _ph10 else None       # PER-HOUR 10-minute: an append reads its own windows' rms only
            _jobs = [(_d, _st) for _d in dates for _st in ('I', 'V') if _mine is None or _d in _mine]
            for (_d, _st), _rv in zip(_jobs, _in_order(_stage1_rms, _jobs, SEARCH_THREADS)):   # applied in the serial order
                if _rv is None:
                    continue
                if isinstance(_rv, Exception):
                    print(f'  {lst} {scope} {_d}: stage-1 rms unreadable ({_rv!r}) - frame keeps no rms')
                elif np.isfinite(_rv) and _rv > 0:
                    (_rmsI if _st == 'I' else _rmsV)[_d] = _rv
            _key = lambda d: d
        # V frames made with NOTHING subtracted (core/v_state.py: the installed V co-adds have another calibration): their stage-1 rms is
        # not that of a residual, so they are neither judged by the V search tier nor part of its population. Stated, never silent;
        # the V sanity gate below judges their search frames
        _vbare = _bare_v(ebase, scope, [d for d in dates if (d in _mine if _ph10 else cadence == '10min' or _kd(d) in _adm)],   # WAVE2 D-ADMIT
                         'V' in stokes)
        _rmsV = {d: x for d, x in _rmsV.items() if d not in _vbare}
        if _vbare:
            print(f'  {lst} {scope}: {len(_vbare)} V frame(s) searched with nothing subtracted (no V co-add of their calibration), not '
                  f'judged by the V search-tier gate: {sorted(_vbare)}')
        _tier = []
        # PER-HOUR 10-minute (R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS (1), (2)): the population of this gate is the cell's
        # frames at search time, so a whole-cell search records it per Stokes (_tgp -> gate_population.csv) and an append is
        # judged by the rows its base recorded (_tfz: none or another rule REFUSES; a night excluded since stays in it - never a
        # recomputed median); the append measures its own windows only, and the earlier frames keep their recorded verdicts
        # (_tcar below). Deep: the population is the Master build's table (residuals_provisional.csv), frozen as it is.
        _tfz, _tgp = {}, []
        if _ph10:
            for _st in ('I', 'V'):
                _tfz[_st] = _GP.frozen_frames(run_root, lst, scope, _GP.TIER_GATES[_st], SEARCH_TIER_RATIO, SEARCH_TIER_MIN,
                                              lambda _n: _xtest(lst, scope, _kd(_n)), f'SEARCH-TIER GATE ({_st})')
                if _tfz[_st].get('excluded_since'):            # listed (R-GREGG-20261214-FROZEN-STATISTICS-KEEP-NIGHTS-EXCLUDED-SINCE-AS-BUILT)
                    print(f'  {lst} {scope}: SEARCH-TIER GATE ({_st}) (append) - frozen population kept as built; night(s) '
                          f'excluded since: {_tfz[_st]["excluded_since"]}')
        for _st, _rm in (('I', _rmsI), ('V', _rmsV)):
            _v = np.array(sorted(x for x in _rm.values() if np.isfinite(x) and x > 0))
            _fz = _tfz.get(_st)
            if _fz is None:                                    # a whole-cell search (and deep), as before
                _tok = _enough(len(_v), SEARCH_TIER_MIN, f'{lst} {scope}: search-tier gate ({_st}), '      # WAVE2 B-30
                               f'{"frames" if cadence == "10min" else "nights"} with a stage-1 rms', count=_st in stokes, perhour=_ph)
            else:                                              # PER-HOUR 10-minute: the recorded outcome - below the minimum the
                _tok = _fz['outcome'] == 'applied'             # skip is counted, as the whole-cell search counted it
                if not _tok:
                    _enough(_fz['n'], SEARCH_TIER_MIN, f'{lst} {scope}: search-tier gate ({_st}) of an append, frames in the base '
                            f'attempt\'s frozen population', count=_st in stokes, perhour=True)
            if cadence == '10min' and not included_dates:      # PER-HOUR 10-minute: the population the appends will be judged by
                _tgp.append(_GP.row(lst, scope, _GP.TIER_GATES[_st], [k for k, x in _rm.items() if np.isfinite(x) and x > 0],
                                    float(np.median(_v)) if _tok else None, SEARCH_TIER_RATIO, SEARCH_TIER_MIN,
                                    'applied' if _tok else 'below-minimum', 'search', _attempt))
            if not _tok:
                print(f'  {lst} {scope}: SEARCH-TIER GATE ({_st}) SKIPPED - only {len(_v) if _fz is None else _fz["n"]} '
                      f'{"frames" if cadence == "10min" else "nights"} with a stage-1 rms (needs {SEARCH_TIER_MIN})')
                continue
            if _fz is None:
                _med = float(np.median(_v)); _mad = float(np.median(np.abs(_v - _med))) * 1.4826
            else:                                              # PER-HOUR 10-minute: the frozen median of an append
                _med = _fz['median']
                print(f'  {lst} {scope}: SEARCH-TIER GATE ({_st}, append) - the base attempt\'s frozen population: {_fz["n"]} '
                      f'frames, median {_med:.6g}; this night: {len(_v)} window(s) with a stage-1 rms')
            _thr = SEARCH_TIER_RATIO * _med                # Gregg 2026-10-30 (was _med + SEARCH_TIER_SIGMA * _mad)
            _rm = {**_rm, **_ADS.values(_adm, f'stage2_{_st.lower()}_rms_mjy')}   # WAVE2 D-ADMIT: an admitted night's own value, after
                                                                           # the threshold (the same provisional-stage metric)
            _judged = dates if not _ph10 else [d for d in dates if d in _mine]   # PER-HOUR 10-minute: its own windows
            if _st == 'V' and _vbare:
                _judged = [d for d in _judged if d not in _vbare]
            for d in _judged:
                if _rm.get(_key(d), 0) > _thr:
                    _tier.append((d, _st, _rm[_key(d)], _thr))
            _unm_tier |= {(d, _st) for d in _judged if not (_rm.get(_key(d), 0) > 0)}   # WAVE2 B-30: named after (1e)
        if _tgp:
            _append_locked(f'{run_root}/{_GP.FILE}', _GP.COLS, _tgp)
        _tcar = []                                             # PER-HOUR 10-minute: the earlier frames' search-tier refusals of the
        if _ph10:                                              # attempt's newest search, written again under this append's tag (the
            _tcar = _GP.carried_refusals(_refdir, f'{lst}_{scope}', 'searchtier',   # record's readers keep an attempt's newest tag)
                                         lambda _k: _k in dates and _k not in _mine, _attempt, base_tag=_base_tag) if _base_tag else []
        # GREGG 2026-09-13 ("this is a mistake. That sounds like the gate for the co-add, not the search!"): the
        # search-tier admission is PER STOKES - an epoch (or 10-minute frame) is refused from the I search on the I
        # stage-1 rms and from the V search on the V rms, never from both on either. Until this fix the deep run
        # refused 472 epochs in 291 cell-Stokes on the other Stokes' rms (EQ Peg 2025-08-01 in six 21h bands).
        _skipI_tier = {d for d, _st, *_ in _tier if _st == 'I'}
        _skipV_tier = {d for d, _st, *_ in _tier if _st == 'V'}
        if _tcar:                                              # PER-HOUR 10-minute (never set by a whole-cell or a deep search)
            with open(f'{_refdir}/{lst}_{scope}_searchtier_excluded.csv', 'a') as _sf:
                for _row in _tcar:
                    _sf.write(','.join(_row) + '\n')
            print(f'  {lst} {scope}: SEARCH-TIER GATE (append) - {len(_tcar)} recorded refusal(s) of earlier frames carried under '
                  f'this attempt\'s tag')
        if _tier:
            with open(f'{_refdir}/{lst}_{scope}_searchtier_excluded.csv', 'a') as _sf:
                for d, _st, _r, _thr in _tier:
                    # the rule before the attempt tag: readers take the LAST column as the tag (sublst_deep_omission.py, photometry_tier_
                    # cutouts), others read columns 0-5 (tier_rule3_*, build_qa_table, verify_tenmin_generation) - 2026-10-30
                    _sf.write(f'{lst},{scope},{d},{_st},{_r:.1f},{_thr:.1f},ratio{SEARCH_TIER_RATIO:g}xmedian,{_attempt}\n')
            print(f'  {lst} {scope}: SEARCH-TIER GATE (per Stokes) - I search refuses {len(_skipI_tier)} epoch(s) {sorted(_skipI_tier)}; '
                  f'V search refuses {len(_skipV_tier)} epoch(s) {sorted(_skipV_tier)} '
                  f'(stage-1 rms > {SEARCH_TIER_RATIO:g} x the cell median of that Stokes)')
            # (an epoch refused by both Stokes stays in dates: its frames are still made; only its search is skipped)
    except FileNotFoundError as _e:
        raise RuntimeError(f'{lst} {scope}: search-tier gate input missing ({_e}); REFUSING')
    skip_I_dates.update({d for d in _skipI_tier if d in dates})      # per-Stokes search-tier refusals, I side (Gregg 2026-09-13)
    # (1c-bis) WIDEBAND MEMBER ADMISSION (R-GREGG-20261023-WIDEBAND-MEMBER-SEARCH-ADMISSION, Gregg 2026-10-23: "Perhaps use the same QA
    # criteria used for assessing if an image is included in the transient search" ... "If a subband is missing the wideband does not
    # get created"): a Red / Green / Blue / Full epoch is searched in a Stokes only when every member subband epoch of the same night
    # passes this search's own admission in that Stokes - present, not excluded, night-image and epoch gates (both Stokes), search tier
    # (that Stokes) - computed on the member cells' records (lib/search/wideband_admission.py). Never a restack with a subset.
    _skipV_wb = set()
    if cadence == 'deep' and WIDEBAND_MEMBER_ADMISSION and scope in _WBA.GROUPS:
        from exopipe.common.phase2_config import SUBBAND_BANDS as _SBB
        from exopipe.phase3.lib.masters import night_image_gate as _NGm, epoch_gate as _EGm
        _wbp = dict(ratio=SEARCH_TIER_RATIO, tier_min=SEARCH_TIER_MIN, sanity_x_both=10.0, sanity_x_i=SANITY_I_X,
                    sanity_min=SANITY_MIN_NIGHTS, beam_ratio=float(os.environ.get('P3_BEAM_GATE_RATIO', '1.5')),
                    beam_min=(10 ** 9 if os.environ.get('P3_BEAM_GATE_OFF') == '1' else BEAM_GATE_MIN_NIGHTS))
        _wbrd = dict(night_failed=_NGm.failed_dates, epoch_failed=_EGm.failed_dates, same_state_v=_same_state_refused_v,
                     excluded=lambda _l, _m, _n: is_excluded(_l, _m, _n, _excl) or bool(_p2r(_l, _m, _n)),
                     beam_area=_WBA.beam_area)
        _wbph = {_kd(d) for d in included_dates} if _ph else None   # PER-HOUR: an append's searched nights - a member night of them
        _recs = {_m: _WBA.member_record(f'{coadd_root()}/{lst}_{_m}', _m, lst, _wbp, _wbrd, perhour=_wbph,   # its tables miss refuses
                                        admitted=_ADS.nights(f'{coadd_root()}/{lst}_{_m}', _m, cadence))   # WAVE2 D-ADMIT: as the member's own search
                 for _m in _WBA.members(scope, _SBB)}
        _wbm = [f'{coadd_root()}/{lst}_{_m}/coadd_final/I_deep_Taper_R075_{_m}.fits' for _m in _recs]
        _LK.refuse_mix(f'{lst} {scope}: wideband members', mI, hdr0, [_p for _p in _wbm if os.path.exists(_p)])   # one flux scale
        _sci = {}
        try:
            _sci = {r['date']: r.get('sci_dir') or '' for r in csv.DictReader(open(f'{base}/coadd_final/weights.csv'))}
        except FileNotFoundError:
            raise RuntimeError(f'{lst} {scope}: coadd_final/weights.csv missing - the wideband member admission cannot find the '
                               f'nights\' images; REFUSING')
        # D-ADMIT: an admitted night is not in the build's weights.csv; its Science dir is the one its admission's image is in
        # (before 2026-12-15 it was looked up in weights.csv only, so every admitted night's wideband image was 'not found' and
        # the night refused from the Red / Green / Blue / Full search in both Stokes - 10h 2026-12-12, the first production hour)
        _admr = dict(_adm)                                                  # WAVE2 D-ADMIT: the admitted nights' rows, with those the
        if _adm_bad:                                                        # WAVE2 D-ADMIT: search refuses (E15): their wbmember reasons
            from exopipe.phase3.lib.masters import admit as _AMr            # are then their images' own, not 'not found' (review)
            _admr.update({_n: _r for _n, _r in _AMr.admitted_rows(base).items() if _n in _adm_bad})   # WAVE2 D-ADMIT
        for _n, _r in _admr.items():                                        # WAVE2 D-ADMIT
            if _n not in _sci:
                _sci[_n] = _WBA.admitted_sci_dir(_r, scope)                 # WAVE2 D-ADMIT
        _ex18 = lambda _n: scope in ('Red', 'Full') and (lst, '18', _n) in _excl
        # PER-HOUR (R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS (1): a new night does not change earlier verdicts, "Agreed."): an
        # append judges its own nights only; the base's verdicts on its earlier nights are carried under the append's tag (the carry
        # block below), never judged again from the members' current records (before 2026-12-15 they were: 10h Full I 2026-12-12
        # refused 2025-01-10, a night its base had searched, and its verify refused the cell)
        _wbn = [_kd(d) for d in dates if not _ph or d in included_dates]
        _imgs = {_n: _WBA.image_findings(lst, scope, _sci.get(_n, ''), _n, _ex18(_n)) for _n in _wbn}
        _wbr = _WBA.refusals(lst, scope, _wbn, _recs, _imgs)
        _wbI = {d for d in dates if (_kd(d), 'I') in _wbr}
        _skipV_wb = {d for d in dates if (_kd(d), 'V') in _wbr}
        if _wbr:
            with open(f'{_refdir}/{lst}_{scope}_wbmember_excluded.csv', 'a') as _wf:
                for (_n, _st), _why in sorted(_wbr.items()):
                    for _m, _r in _why:
                        _wf.write(f'{lst},{scope},{_n},{_st},{_m},{_r.replace(",", ";")},{_attempt}\n')
            print(f'  {lst} {scope}: WIDEBAND MEMBER ADMISSION - I search refuses {len(_wbI)} epoch(s) {sorted(_wbI)}; V search '
                  f'refuses {len(_skipV_wb)} epoch(s) {sorted(_skipV_wb)} (the image or a member subband in it fails the search '
                  f'admission in that Stokes; refusals/{lst}_{scope}_wbmember_excluded.csv)')
        skip_I_dates.update(_wbI)
    # (1d) INPUT-PROVENANCE GATE (2026-09-05, after 02h 36MHz was parked six times on
    # a stale 2025-01-02 product from 2026-08-13 with BMAJ=0 that the 2026-09-02 rebuild
    # never regenerated - the night has no Phase-2 product): an epoch is searched only
    # if its subtracted products are of the current generation, i.e. the epoch is a
    # master constituent OR a current-generation QA-omitted epoch, AND both Stokes
    # headers carry a positive beam. Refused epochs are logged per image, never
    # silently dropped, and never fail the cell.
    if not os.path.exists(f'{base}/coadd_final/weights.csv'):
        from exopipe.phase3.core import fallback      # WAVE2 B-30
        fallback.site('fallbacks.SEARCH_WEIGHTS_FALLBACK', f'{base}/coadd_final/weights.csv missing - the input-provenance '
                      f'gate would not test the epochs\' generation')
    _nofreq = []                  # (night, Stokes) whose sub-LST stack records no own frequency (S1 of the #226 review)
    try:
        _cons = {str(x).split()[-1] for x in hdr0.get('HISTORY', []) if str(x).startswith('COADD constituent')}
        # current-generation record = the FINAL co-add's weights.csv (lists every epoch the
        # final stage handled, omitted ones included); residuals_provisional.csv can be
        # stale (02h 36MHz: it listed 2025-01-02 and lacked the autumn epochs)
        _wcsv = f'{base}/coadd_final/weights.csv'
        _cur = {r['date'] for r in csv.DictReader(open(_wcsv))} if os.path.exists(_wcsv) else None
        _stale = []
        _vref = _same_state_refused_v(base)       # WAVE2 B-03: nights whose V input the masters build refused (same-state)
        _vref = _vref | _ADS.same_state_v(_adm)   # WAVE2 D-ADMIT: an admitted night's same-state V refusal (admissions.csv)
        if cadence == '10min':                    # a night whose 10-minute Stokes V waits, or waited (core/v_state.py): its
            from exopipe.phase3.config import CFG as _CFG        # Stokes I is searched without a V residual
            from exopipe.phase3.core import v_state as _VS
            _vref = _vref | _VS.noted_nights(_CFG.paths.SUBLST_ROOT, lst, waiting_only='V' in stokes)
        # PER-HOUR (R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS (1): a new night does not change earlier verdicts): an append
        # (deep, 10-minute) judges its own nights here; an earlier night keeps its base attempt's verdict - the base's rows of
        # this gate for the nights still listed are written again under this append's tag and those nights leave the list
        # here, as the whole-cell search that wrote them left it. Re-judging them refused 23h Full I/V 2026-12-12 at verify
        # (2025-09-06, searched by the base, refused by the own-frequency rule of 2026-12-11: its Phase-2 copies disagree).
        # The base's verdicts are its records in the run dir: an append run under a copy of the searched attempt holds its
        # gate/image ledgers (written only at the end of a search, below) and its refusal files; a fresh run dir without them
        # (lib/frames/deep_step's frame-only rebuild copies gate_population.csv alone) judges every night, as before (#248 review)
        _sfrz = bool(included_dates) and (_base_tag is not None or any(os.path.exists(f'{run_root}/{_f}')
                                                                      for _f in ('v_deep_ledger.csv', 'v_deep_images.csv')))
        _scar = (_GP.carried_refusals(_refdir, f'{lst}_{scope}', 'stale_input',
                                      lambda _k, _g=set(dates), _i=set(included_dates): _k in _g and _k not in _i, _attempt,
                                      base_tag=_base_tag) if _sfrz and _base_tag else [])
        for d in dates:
            if _sfrz and d not in included_dates:
                continue                          # PER-HOUR: an earlier night - the base's verdict (_scar), not judged again
            _why = ''
            if (_cur is not None and _kd(d) not in _cons and _kd(d) not in _cur and _kd(d) not in _adm   # WAVE2 D-ADMIT: admitted accepted
                    and _kd(d) not in _nm10):                              # PER-HOUR 10-minute: a night with its tree-entry record
                _why = 'not a constituent and absent from the final co-add record (weights.csv)'
                if _kd(d) in _adm_bad:                                     # WAVE2 D-ADMIT
                    _why += f'; {_adm_bad[_kd(d)]}'                        # WAVE2 D-ADMIT
            for _st in ('I', 'V'):
                if _st == 'V' and _kd(d) in _vref and not os.path.exists(f'{ebase}/subtracted/{d}_V_sub_{scope}.fits'):   # WAVE2 B-03
                    continue                      # WAVE2 B-03: no V frame by the build's rule - the V search skips it, I keeps it
                try:
                    _sp = f'{ebase}/subtracted/{d}_{_st}_sub_{scope}.fits'
                    _h = fits.getheader(_sp)
                    if not (float(_h.get('BMAJ') or 0) > 0 and float(_h.get('BMIN') or 0) > 0):
                        _why = (_why + '; ' if _why else '') + f'{_st} product BMAJ/BMIN not positive'
                    from exopipe.phase3.core.products import OwnFrequencyRefused as _OFR
                    try:                      # the night's own frequency (Gregg 2026-12-11): refused here, per epoch, before
                        if _residual_frequency(_sp, _h, ebase, d, scope, _st, cadence,                            # any frame
                                               f'{lst} {scope} {d} {_st}') is None:
                            _nofreq.append((d, _st))      # a sub-LST stack built before 2026-12-11: the cell-level check below
                    except _OFR as _fe:
                        _why = (_why + '; ' if _why else '') + f'{_st} product own frequency: ' + str(_fe).replace('"', "'")
                    except Exception as _fe:
                        _why = (_why + '; ' if _why else '') + (f'{_st} product own frequency unreadable ('
                                                                f'{_fe.__class__.__name__}: ' + str(_fe).replace('"', "'") + ')')
                except Exception as _e:
                    _why = (_why + '; ' if _why else '') + f'{_st} product unreadable'
            if _why:
                _stale.append((d, _why))
        if _scar:                                 # PER-HOUR: the base's refusals of earlier nights, under this append's tag
            dates = [d for d in dates if d not in {r[2] for r in _scar}]
            with open(f'{_refdir}/{lst}_{scope}_stale_input_excluded.csv', 'a', newline='') as _sf:
                csv.writer(_sf, lineterminator='\n').writerows(_scar)
            print(f'  {lst} {scope}: INPUT-PROVENANCE GATE (append) - {len(_scar)} recorded refusal(s) of earlier nights '
                  f'carried under this attempt\'s tag')
        if _stale:
            dates = [d for d in dates if d not in {x[0] for x in _stale}]
            with open(f'{_refdir}/{lst}_{scope}_stale_input_excluded.csv', 'a') as _sf:
                for d, _why in _stale:
                    _sf.write(f'{lst},{scope},{d},"{_why}",{_attempt}\n')
            print(f'  {lst} {scope}: INPUT-PROVENANCE GATE — {len(_stale)} epoch(s) REFUSED from search: {_stale}')
    except Exception as _e:
        raise RuntimeError(f'{lst} {scope}: input-provenance gate could not run ({_e}); REFUSING')
    # the sub-LST frame frequency (Gregg 2026-12-11, item 2): under the ruled 'refuse' a cell with ANY searched night whose stack
    # records no own frequency is refused HERE, before any frame is published (#226 review S1: refusing inside the frame loop
    # left the nights sorted before it published); under 'fallback' (the parity config) nothing happens here - the band
    # center is counted per published frame in _frame_frequency, as before
    # an APPEND (included_dates: the per-hour mode) builds and publishes the listed windows' frames only; the cell's earlier
    # frames are published already and are not rewritten, so only the listed windows' stacks must carry their own frequency
    # (the per-hour trial of 10h 2026-12-12 refused all 34 cells over 286-324 earlier night-Stokes stacks built before
    # 2026-12-11 while the appended night's own stacks carried theirs: RESULT-20261214-PERHOUR-TENMIN-SCRATCH-FIRST-HOUR-TRIAL-10H-2026-12-12)
    _inc = set(included_dates) if included_dates else None
    _nofreq = [x for x in _nofreq if x[0] in dates and (_inc is None or x[0] in _inc)]
    if _nofreq:
        from exopipe.phase3.core import fallback      # WAVE2 B-30
        if fallback.policy('fallbacks.SUBLST_FRAME_FREQUENCY_FALLBACK') == 'refuse':
            fallback.site('fallbacks.SUBLST_FRAME_FREQUENCY_FALLBACK',
                          f'{lst} {scope}: {len(_nofreq)} searched night-Stokes record no own frequency in their {cadence} '
                          f'stack ({sorted(_nofreq)[:6]}) - the whole cell is refused before any frame is written; rebuild '
                          'or stamp those stacks')
    # (1c) BEAM GATE (Gregg approved 2026-09-02, after the 2024-12-24
    # long-baseline dropout diagnosis): an epoch whose fitted-beam AREA
    # (BMAJ*BMIN of its Phase-2 survey-variant product) exceeds
    # P3_BEAM_GATE_RATIO (default 1.5) x the median of the searched epoch
    # set was imaged from degraded uv coverage (long baselines absent) —
    # searching it against a sharp master floods the list with beam-
    # mismatch FPs (10h Blue 2024-12-24: 147 survivors, all vetoes blind
    # to it). Survey-wide audit 2026-09-02: the healthy population ends
    # ~1.4x and the dropout class starts >= 1.8x, so 1.5 sits in the gap
    # (950/20,376 epochs = 4.7% affected; exopipe_ops/beam_audit.py).
    # A REFUSAL, logged per epoch. P3_BEAM_GATE_OFF=1 for archaeology.
    if os.environ.get('P3_BEAM_GATE_OFF') == '1' and cadence == 'deep' and included_dates:   # PER-HOUR: an append with the gate
        from exopipe.phase3.lib.search import gate_population as _GP       # off joins only a base searched with it off - one
        _bfz = _GP.read(run_root, lst, scope, 'beam')                     # rule per attempt (gate_population docstring, READ)
        if _bfz is None or _bfz['outcome'] != 'off':
            raise RuntimeError(f'{lst} {scope}: BEAM GATE of an append - P3_BEAM_GATE_OFF=1, but the base attempt '
                               + ('holds no frozen beam-gate population' if _bfz is None else
                                  f'was searched with the beam gate {_bfz["outcome"]}')
                               + ': an append with the gate off would mix the rules in one attempt; REFUSING')
    if os.environ.get('P3_BEAM_GATE_OFF') != '1':
        _p2 = '/lustre/pipeline/exopipe/phase2'
        _areas = {}
        for d in dates:
            # 2026-09-04 23:10 UT: the Stage-1 subtracted product carries the
            # epoch's own fitted beam (same image family, always shipped with
            # the cell) - read it FIRST; the Phase-2 deep image is the fallback.
            try:
                _hs = fits.getheader(f'{ebase}/subtracted/{d}_I_sub_{scope}.fits')
                if _hs.get('BMAJ') and _hs.get('BMIN'):
                    _areas[d] = float(_hs['BMAJ']) * float(_hs['BMIN'])
                    continue
            except Exception:
                pass
            # 2026-09-04: the Phase-2 deep product carries the 'dewarped' token
            # only in some Science runs (e.g. absent on 2024-12 epochs); the
            # old dewarped-only glob silently found NO header for those epochs
            # and the gate never keyed on them. Match the survey variant with
            # or without the token, prefer the dewarped file when both exist.
            # The tapered image only: until 2026-12-27 '*Taper-*' took the subbands' NoTaper image, which sorts first.
            _g = _WBA.survey_image(_p2, lst, _kd(d), scope)
            if _g:
                try:
                    _h = fits.getheader(_g)
                    _areas[d] = float(_h['BMAJ']) * float(_h['BMIN'])
                except Exception:
                    pass
        _fin = sorted(v for d, v in _areas.items() if d not in _adm)       # WAVE2 D-ADMIT: the cell's nights (production: all)
        # 2026-09-04 (audit R-15): the gate REFUSES instead of failing open -
        # an epoch without a readable beam header cannot be admitted, and a
        # set too small to key the median cannot be searched unguarded.
        _nobeam = [d for d in dates if d not in _areas]
        if _nobeam:
            raise RuntimeError(f'{lst} {scope}: no readable Phase-2 beam header for '
                               f'{_nobeam} - beam gate cannot run; REFUSING')
        _bfz = None                                                        # PER-HOUR (R-GREGG-20261112-PER-HOUR-STEPS-SIX-RULINGS (2)):
        if _ph or _ph10:                                                   # an append (deep, 10-minute) is judged by the population its
            # base attempt recorded (gate_population.csv), never a recomputed one;
            _bfz = _GP.frozen_beam(run_root, lst, scope, float(os.environ.get('P3_BEAM_GATE_RATIO', '1.5')),   # none recorded,
                                   BEAM_GATE_MIN_NIGHTS, lambda _n: _xtest(lst, scope, _kd(_n)),   # another rule: refused (the
                                   remedy=_GP.whole_cell_remedy(lst, scope) if _ph10 else None)
                                                                   # cadence's own exclusion test: at 10 minutes _excl is not set)
            print(f'  {lst} {scope}: BEAM GATE (append) - the base attempt\'s frozen population: {_bfz["n"]} nights, '
                  f'{_bfz["outcome"]}' + (f', median {_bfz["median"]:.6g}' if _bfz['median'] is not None else '')
                  + (f'; recomputed now {len(_fin)} nights' if len(_fin) != _bfz['n'] else '')
                  + (f'; kept as built, night(s) excluded since: {_bfz["excluded_since"]}' if _bfz.get('excluded_since') else ''))
        if _bfz is None:                                                   # PER-HOUR: a whole-cell search, as before
            _bok = _enough(len(_fin), BEAM_GATE_MIN_NIGHTS, f'{lst} {scope}: beam gate, nights with a beam area')   # WAVE2 B-30
        else:                                                              # PER-HOUR: the recorded outcome - below the minimum the
            _bok = _bfz['outcome'] == 'applied'                            # skip is counted, as the whole-cell search counted it
            if not _bok:
                _enough(_bfz['n'], BEAM_GATE_MIN_NIGHTS, f'{lst} {scope}: beam gate of an append, nights in the base attempt\'s '
                        f'frozen population', perhour=True)
        if not _bok:
            # GREGG 2026-09-11 ("Waive the floor. I want a complete Masters set"): a thin cell is
            # SEARCHED with the beam gate skipped LOUDLY (as the search-tier gate does below 5
            # nights, R-GC10 rider), never refused. Every night keeps its readable-beam requirement.
            print(f'  {lst} {scope}: BEAM GATE SKIPPED - only {len(_fin) if _bfz is None else _bfz["n"]} nights with a beam area '   # PER-HOUR
                  f'(needs {BEAM_GATE_MIN_NIGHTS} for the cell median); floor waived, Gregg 2026-09-11; all {len(dates)} '
                  f'epochs searched')
        if _bok:
            _bmed = _fin[len(_fin) // 2] if _bfz is None else _bfz['median']   # PER-HOUR: the frozen median of an append
            _thr = float(os.environ.get('P3_BEAM_GATE_RATIO', '1.5'))
            _bbad = [d for d in dates
                     if _areas.get(d, 0) > _thr * _bmed]
            if _bbad:
                dates = [d for d in dates if d not in _bbad]
                with open(f'{_refdir}/{lst}_{scope}_beam_excluded.csv', 'a') as _bf:
                    for d in _bbad:
                        _bf.write(f'{lst},{scope},{d},'
                                  f'{_areas[d]/_bmed:.2f},{_thr},{_attempt}\n')
                print(f'  {lst} {scope}: BEAM GATE — {len(_bbad)} epoch(s)'
                      f' REFUSED from search (fitted-beam area >{_thr}x '
                      f'cell median): '
                      f'{[(d, round(_areas[d]/_bmed, 2)) for d in _bbad]}')
    if cadence in ('deep', '10min') and not included_dates:            # PER-HOUR: a whole-cell search records its beam-gate
        # population for the appends it will judge (an
        _boff = os.environ.get('P3_BEAM_GATE_OFF') == '1'                  # addition: nothing above reads it)
        _bpop = [] if _boff else [d for d in _areas if d not in _adm]      # WAVE2 D-ADMIT: the nights of _fin (admitted left out)
        _append_locked(f'{run_root}/{_GP.FILE}', _GP.COLS, [_GP.row(
            lst, scope, 'beam', _bpop, None if (_boff or not _bok) else _bmed,
            float(os.environ.get('P3_BEAM_GATE_RATIO', '1.5')), BEAM_GATE_MIN_NIGHTS,
            'off' if _boff else ('applied' if _bok else 'below-minimum'), 'search', _attempt)])
    if included_dates and _base_tag:                                   # PER-HOUR: an append (deep, 10-minute) judges the sanity_V,
        _ckeep = lambda _k, _g=set(dates), _i=set(included_dates): _k in _g and _k not in _i   # daytime, source-extraction and (deep)
        for _cg in ('sanity_V', 'daytime', 'extraction_I', 'extraction_V', 'wbmember'):   # wideband member gates on its own nights
            _crows = _GP.carried_refusals(_refdir, f'{lst}_{scope}', _cg, _ckeep, _attempt, base_tag=_base_tag)   # rows of the
            if _crows:                                                 # nights the gates admit and it does not list are written again
                with open(f'{_refdir}/{lst}_{scope}_{_cg}_excluded.csv', 'a', newline='') as _cf:   # under its tag, every other
                    csv.writer(_cf, lineterminator='\n').writerows(_crows)   # field unchanged - here, before any return
                print(f'  {lst} {scope}: {_cg} (append) - {len(_crows)} recorded refusal(s) of earlier nights carried under '
                      f'this attempt\'s tag')
    if len(dates) == 0:
        raise RuntimeError(f'{lst} {scope}: ZERO flows — REFUSING')
    if len(dates) < _minE:
        print(f'  {lst} {scope}: P3-POLICY-SKIP only {len(dates)} flows (minimum {_minE}, cadence {cadence})'); return 0

    _pop = [d for d in dates if d not in _adm]                             # WAVE2 D-ADMIT: the cell's searched nights
    if included_dates:
        # INCREMENTAL MODE (Gregg 2026-09-13 "Proceed"): every admission gate above ran on the whole cell; only the listed
        # epochs are now built and searched, and their rows/frames are APPENDED to the attempt (run under a copy of the
        # published attempt). The sigma-stack annotation comes from the persisted cell map, not from the subset.
        _inc_missing = [d for d in included_dates if d not in dates]
        dates = [d for d in dates if d in included_dates]
        print(f'  {lst} {scope}: INCREMENTAL - {len(dates)} listed epoch(s) to build and search'
              + (f'; {len(_inc_missing)} listed but not admitted by the gates: {_inc_missing}' if _inc_missing else ''), flush=True)
        if not dates:
            print(f'  {lst} {scope}: INCREMENTAL - nothing admitted; done'); return 0
        if any(d in _adm for d in dates) and any(d not in _adm for d in dates):   # WAVE2 D-ADMIT (eighth review)
            raise RuntimeError(f'{lst} {scope}: INCREMENTAL - admitted night(s) {sorted(d for d in dates if d in _adm)} listed with '   # WAVE2 D-ADMIT
                               f'other night(s) {sorted(d for d in dates if d not in _adm)}: an admitted night is appended alone '   # WAVE2 D-ADMIT
                               f'(its gates and stack take the cell\'s nights) - REFUSING')
    _rdates = _ADS.residual_dates(dates, _pop, _adm)                       # WAVE2 D-ADMIT: = dates, + the cell's nights an admitted
    _ssA_I, _ssA_V = {}, {}                                                # WAVE2 D-ADMIT: night's own stack needs (incremental)
    hdr_ref = _det_header(hdr0, scope, em, cd, None)
    # R-LOO-MASTERS as SEARCH FRAMES (conformance fix 2026-09-03): an epoch
    # is differenced against ITS OWN leave-one-out master where one exists
    # (file existence encodes the ratified per-Stokes [2,20] rule); the
    # central master is the fallback and remains the flow/mstruct/parent
    # reference for all epochs (declared: alignment and structure
    # references stay common across epochs).
    try:
        import csv as _csv2
        _inm = {r['date']: str(r.get('in_master', '')).strip().lower() in ('1', 'true')
                for r in _csv2.DictReader(open(f'{base}/coadd_final/weights.csv'))}
    except FileNotFoundError:
        _inm = {}
        from exopipe.phase3.core import fallback      # WAVE2 B-30
        fallback.site('fallbacks.SEARCH_WEIGHTS_FALLBACK', f'{base}/coadd_final/weights.csv missing - no epoch would be '
                      f'searched against its leave-one-out master')
    def _loo_masters(central, stokes_tag, variant_tag, master_path, _dl=None):   # WAVE2 D-ADMIT: _dl, the dates (default dates)
        out = {}
        _nco = int(fits.getheader(master_path).get('NCOADD', 0) or 0)
        for _d in (dates if _dl is None else _dl):                         # WAVE2 D-ADMIT
            _lp = (f'{base}/coadd_final/loo/'
                   f'{_d}_{stokes_tag}_loo_{variant_tag}_{scope}.fits')
            if cadence == '10min':
                out[_d] = central          # 10-minute frames: central master, no leave-one-out (Gregg 2026-09-08)
                continue
            if not os.path.exists(_lp) and 2 <= _nco <= 20 and _inm.get(_d, False):
                # 2026-09-04 (audit R-19): an in-master epoch of an N<=20 stack
                # without its leave-one-out master is a REFUSAL, never a silent
                # fallback to the central master (the epoch would subtract itself)
                raise RuntimeError(f'{lst} {scope} {_d}: leave-one-out {stokes_tag} master '
                                   f'missing ({_lp}) for an in-master epoch of an '
                                   f'N={_nco} stack; REFUSING')
            if os.path.exists(_lp) and cadence == 'deep':
                # CONSTITUENT-DIGEST REFUSAL (Arch S6 2026-08-12c; R-CONSTITUENT-DIGEST 2026-09-05;
                # landed 2026-09-09 contract step 17): a LOO master is consumed only when its
                # PARENTDG equals the central master's CONSTDIG; a legacy LOO without PARENTDG
                # must at least carry the master's COADDOP. Otherwise REFUSE, never subtract.
                _lh = fits.getheader(_lp)
                _pd = str(_lh.get('PARENTDG', '') or '')
                # 2026-09-11: compare against THIS Stokes' own master (master_path), not hdr0 (the I master):
                # the stacks are per Stokes (R-LOO-PER-STOKES) and a V stack that differs from the I stack has
                # its own CONSTDIG - 02h 55MHz V was parked on a false "stale derivative" refusal.
                _mh_own = fits.getheader(master_path)
                _cd = str(_mh_own.get('CONSTDIG', '') or '')
                if _pd and _cd and _pd != _cd:
                    raise RuntimeError(f'{lst} {scope} {_d}: LOO {stokes_tag} master PARENTDG={_pd} does not '
                                       f'match the {stokes_tag} central master CONSTDIG={_cd} - stale derivative; REFUSING')
                if not _pd and _lh.get('COADDOP') != _mh_own.get('COADDOP'):
                    raise RuntimeError(f'{lst} {scope} {_d}: LOO {stokes_tag} master COADDOP={_lh.get("COADDOP")!r} '
                                       f'!= {stokes_tag} master {_mh_own.get("COADDOP")!r} (no PARENTDG) - stale derivative; REFUSING')
                from exopipe.phase3.lib.masters import loo_link as _LL     # the nights are equal, the flux scale may not be
                _vd = _LL.version_differs(_lh, _mh_own)
                if _vd:
                    raise RuntimeError(f'{lst} {scope} {_d}: LOO {stokes_tag} master HRSCVER={_vd[0]!r} != {stokes_tag} central '
                                       f'master {_vd[1]!r} - another flux scale; REFUSING')
            out[_d] = _load(_lp) if os.path.exists(_lp) else central
        _n = sum(1 for _d in dates if out[_d] is not central)
        if _n:
            print(f'  {lst} {scope}: {_n}/{len(dates)} epochs searched '
                  f'against their leave-one-out {stokes_tag} masters')
        return out
    if 'I' in stokes:
        resid_I = _build_residuals_mp(epoch_I,
                                      _loo_masters(master_I, 'I',
                                                   'Taper_R075', mI, _rdates),   # WAVE2 D-ADMIT: _rdates
                                      flows, hdr_ref, cd, _rdates, NPROC_RESID,   # WAVE2 D-ADMIT (production: dates)
                                      spill=(cell_work if _STREAM else None), tag='I')
        dates = [d for d in dates if d in resid_I]
        _ssI = f'{run_root}/sigstack/{lst}_{scope}_I_sigstack.fits'
        if included_dates and os.path.exists(_ssI):
            sstack_I = np.squeeze(fits.getdata(_ssI)).astype(float); print(f'  {lst} {scope}: INCREMENTAL - sigma-stack I from the persisted cell map')
        else:
            sstack_I = _sigma_stack(_ADS.only(resid_I, _ADS.without(dates, _adm)), cell_work, hdr0, 'I')   # WAVE2 D-ADMIT: the
                                                                           # cell's nights (production: resid_I - the same mapping)
            _write_sigstack(sstack_I, hdr0, run_root, lst, scope, 'I')
    else:
        resid_I, sstack_I = {}, None   # V-only redo (Gregg 2026-08-21): Stokes I is out
    if 'I' in stokes:                                                      # WAVE2 D-ADMIT: each admitted night's own stack (Gregg 2026-10-14)
        _ssA_I = _ADS.stacks(dates, _pop, _adm, resid_I, lambda _r: _sigma_stack(_r, cell_work, hdr0, 'I'),   # WAVE2 D-ADMIT
                             lambda _s, _d: _write_sigstack(_s, hdr0, run_root, lst, scope, 'I', night=_d), f'{lst} {scope} I')
        _pop = [d for d in _pop if d in resid_I]                           # WAVE2 D-ADMIT: a night whose I residual failed leaves
    _rdates = _ADS.residual_dates(dates, _pop, _adm)                       # WAVE2 D-ADMIT: both, as production's dates (eighth review)
    resid_V = {}
    _vown = set(_adm) | _vbare     # WAVE2 D-ADMIT: the epochs outside the cell's V populations: admitted, or nothing subtracted
    # 2026-09-01 fix: honor stokes='I' — the V side previously ran whenever
    # a V master existed, so an I-only extraction silently re-searched V
    # (duplicating the survey-complete V ledger into the new run's dir).
    # 'V' and 'IV' behavior unchanged.
    if master_V is not None and 'V' in stokes:
        epoch_V = _Lazy() if _STREAM else {}
        for d in _rdates:                                                  # WAVE2 D-ADMIT (production: dates)
            vp = f'{ebase}/subtracted/{d}_V_sub_{scope}.fits'
            if os.path.exists(vp):
                _add = 0.0 if d in _vbare else master_V                     # nothing was subtracted: nothing to add back
                if _STREAM:
                    dict.__setitem__(epoch_V, d, (lambda _vp=vp, _add=_add: _load(_vp) + _add))
                else:
                    epoch_V[d] = _load(vp) + _add
        if epoch_V:
            vd = list(dict.keys(epoch_V))
            _mV = _loo_masters(master_V, 'V', 'Taper_R0', mVp, _rdates)     # WAVE2 D-ADMIT: _rdates
            resid_V = _build_residuals_mp(epoch_V,
                                          {d: None if d in _vbare else _mV[d] for d in vd},
                                          flows,   # the builder reads flows[d] for d in vd only (same in both modes)
                                          hdr_ref, cd, vd, NPROC_RESID,
                                          spill=(cell_work if _STREAM else None), tag='V')
    _ssV = f'{run_root}/sigstack/{lst}_{scope}_V_sigstack.fits'
    if included_dates and os.path.exists(_ssV):
        sstack_V = np.squeeze(fits.getdata(_ssV)).astype(float); print(f'  {lst} {scope}: INCREMENTAL - sigma-stack V from the persisted cell map')
    else:
        sstack_V = (_sigma_stack(_ADS.only(resid_V, _ADS.without(dates, _vown)), cell_work, hdr0, 'V')   # WAVE2 D-ADMIT: the
                    if resid_V else None)                                  # cell's nights (production: resid_V - the same mapping)
        _write_sigstack(sstack_V, hdr0, run_root, lst, scope, 'V')
    _ssA_V = _ADS.stacks(dates, _pop, _adm, resid_V, lambda _r: _sigma_stack(_r, cell_work, hdr0, 'V'),   # WAVE2 D-ADMIT
                         lambda _s, _d: _write_sigstack(_s, hdr0, run_root, lst, scope, 'V', night=_d), f'{lst} {scope} V')

    gled_rows, gimg_rows, str_rows = [], [], []
    v_pending, i_pending = [], []
    v_after = {}            # {epoch: the V detections the elevation floor / Jupiter track removed} of epochs with survivors
    _te_v = {}    # WAVE2 B-30: each V epoch's ephemeris time (its vetoes; its candidates' body labels)
    _gimgI = {}   # I image rows by date, completed after the post-loop curve stage
    _fhV, _fhI = {}, {}   # conformant frame headers per date (cutouts inherit them)
    _ahead_id = _IdentAhead({}, IDENT_PROCS, f'{lst} {scope}')    # SPEED-UP 2026-11-11: made here, started before the detection loop
    #                                                               (it must exist when the search-only block below is skipped:
    #                                                               lib/frames/deep_seam wraps that block in `if not frames_only`)
    # ── R-ROUND2-RATIFIED shared per-cell inputs ────────────────────────
    # (1) BDSF parent catalog on the CURRENT I master: parents for the
    # ratified I 2-D curve AND the v110 stage's CATDIR (gate contract
    # name master_R075_{lst}_{scope}.gaul.csv).
    _catdir = f'{cell_work}/catdir'
    os.makedirs(_catdir, exist_ok=True)
    _gaulp = f'{_catdir}/master_R075_{lst}_{scope}.gaul.csv'
    # per-cell lock (2026-09-08): the I and V searches of one cell may run at once and
    # both build this catalog; without the lock one process removed the other's
    # temporary master (10h Blue battery). Second arrival finds the file and skips.
    _glk = open(f'{_catdir}/.gaul.lock', 'w'); fcntl.flock(_glk, fcntl.LOCK_EX)
    # PARENT LIST ON THE ROBUST -0.75 MASTER (Gregg 2026-09-23: "I thought I chose the Robust -0.75 Masters for the source
    # list... The Robust 0 Masters must be used for subtraction of course"). At 10 minutes master_I is the Robust 0 master
    # the frames are subtracted against; the parent catalogue is built on I_deep_Taper_R075 regardless (the file name
    # already said so). Deep I searches the R075 master, so nothing changes there.
    _pm = f'{base}/coadd_final/I_deep_Taper_R075_{scope}.fits'
    if not os.path.exists(_pm):
        raise RuntimeError(f'{lst} {scope}: no Robust -0.75 master {_pm} for the parent catalogue - REFUSING')
    _pdata = master_I if _pm == mI else _load(_pm)
    _phdr = hdr0 if _pm == mI else fits.getheader(_pm)
    # CAT1/CAT2 (R-CAT1-7 2026-08-15; contract step 23, enforced 2026-09-09): a catalog left in
    # the work dir by a previous generation is a STALE derivative - its .gen.json digest must
    # equal the md5 of the master being searched, else it is discarded and rebuilt (never reused).
    if os.path.exists(_gaulp):
        import hashlib as _hl, json as _jsn
        _cur_md5 = _hl.md5(np.ascontiguousarray(_pdata.astype(np.float32)).tobytes()).hexdigest()   # the parent master (R075)
        try:
            _old = _jsn.load(open(_gaulp + '.gen.json')).get('master_md5_data')
        except Exception:
            _old = None
        if _old != _cur_md5:
            print(f'  {lst} {scope}: parent catalog is STALE (digest {str(_old)[:8]} != master {_cur_md5[:8]}) - rebuilding', flush=True)
            for _x in (_gaulp, _gaulp + '.gen.json'):
                try:
                    os.remove(_x)
                except OSError:
                    pass
    if not os.path.exists(_gaulp):
        import bdsf
        _tmpm = f'{cell_work}/_master_tmp_{os.getpid()}.fits'
        fits.PrimaryHDU(data=_pdata.astype(np.float32),
                        header=_det_header(_phdr, scope, (em if _pm == mI else float(_phdr['BMAJ']) / abs(_phdr['CDELT1'])),
                                           abs(_phdr['CDELT1']), None)   # the parent master's own beam
                        ).writeto(_tmpm, overwrite=True)
        try:
            _img = bdsf.process_image(_tmpm, thresh_isl=4.0, thresh_pix=5.0,
                                      quiet=True)
            # placed (core/placement.atomic: the replaced catalog's group, mode and ACL, or the directory's rule); any failure
            # removes the temporary catalog and the temporary master image. A killed earlier write's temporary catalog is
            # removed first (placement.sweep; under the cell's catalogue lock). An extraction that wrote no catalogue refuses
            # here, before any placement (deep_child: refused, gate 'engine'): write_catalog returns False when PyBDSF found no
            # sources (it then writes nothing)
            placement.sweep([_gaulp])
            with placement.atomic(_gaulp) as _t:
                _wrote = _img.write_catalog(outfile=_t, format='csv',
                                            catalog_type='gaul', clobber=True)
                if not _wrote:
                    _ns = len(getattr(_img, 'sources', None) or [])
                    raise RuntimeError(
                        f'{lst} {scope}: parent catalogue not written - '
                        + (f'PyBDSF found no sources in {os.path.basename(_pm)} (thresh_isl 4.0, thresh_pix 5.0)' if _ns == 0
                           else f'PyBDSF did not write the Gaussian list of {os.path.basename(_pm)} ({_ns} sources; '
                                f'write_catalog returned {_wrote!r}, its log says why)')
                        + '; REFUSING')
        finally:
            if os.path.exists(_tmpm):
                os.remove(_tmpm)
        # CAT1 generation stamp (R-CAT1-7 2026-08-15; landed 2026-09-04): md5 of
        # the master DATA payload + extraction record, as a sidecar shipped
        # with the catalog. CAT4 (FITS table) remains a DOC row.
        import hashlib, json
        _md5 = hashlib.md5(np.ascontiguousarray(_pdata.astype(np.float32)).tobytes()).hexdigest()
        json.dump({'master': os.path.basename(_pm), 'master_md5_data': _md5,
                   'COADDOP': _phdr.get('COADDOP'), 'NCOADD': int(_phdr.get('NCOADD', 0) or 0),
                   'thresh_pix': 5.0, 'thresh_isl': 4.0,
                   'note': 'stored floor 5.0 (curve consumers cut S>=25 from stored SNR); CAT3 7.0 floor is a DOC row',
                   'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())},
                  open(_gaulp + '.gen.json', 'w'), indent=1)
    fcntl.flock(_glk, fcntl.LOCK_UN); _glk.close()
    _parents = _read_gaul_parents(_gaulp)
    # (2) I-master structure map: mstruct_I is a RATIFIED I front gate
    # (R-IVETO-POLICY-RATIFIED 2026-08-31: mstruct AND sigma_stack k=5).
    ms_destr_I, _ = _mstruct_maps(master_I, mI, beam)
    # (1e) SANITY GATE per Stokes (Gregg 2026-09-05: 'both steps are Stokes I and V, treated
    # independently'): V epochs whose uniform frame rms exceeds SANITY_I_X x the cell median of
    # the V frames are refused from the V search (I uses the flux-alignment QA rms above)
    skip_V_dates = set()
    _vr, _vmed = {}, None                                              # WAVE2 B-02: read by step 3b below
    _vfz, _vsrow = None, None                                          # PER-HOUR: an append whose base recorded no V median is
    _vb0 = _RR.base_vsanmed(run_root) if (_b02 and included_dates) else None   # WAVE2 B-02: judged by its base's V sanity row -
    if _b02 and included_dates and resid_V and _vb0 is None:           # WAVE2 B-02: 'below-minimum' skips, counted; none / 'applied' refuse. The base's
        from exopipe.phase3.lib.search import gate_population as _GP   # median is read ONCE, outside the try: an unreadable record
        _vfz = _GP.frozen_v_sanity(run_root, lst, scope, SANITY_I_X, SANITY_MIN_NIGHTS)   # refuses, never caught
    _vfz10 = None                                                      # PER-HOUR 10-minute: an append's V frames are judged by the
    if _ph10 and resid_V:                                              # population its base recorded (a 10-minute attempt has no
        _vfz10 = _GP.frozen_frames(run_root, lst, scope, 'v_sanity', SANITY_I_X, SANITY_MIN_NIGHTS,   # frame_noise.csv); outside the
                                   lambda _n: _xtest(lst, scope, _kd(_n)), 'V SANITY GATE')   # try: a refusal, never caught
        if _vfz10.get('excluded_since'):                               # listed (R-GREGG-20261214-FROZEN-STATISTICS-KEEP-NIGHTS-EXCLUDED-SINCE-AS-BUILT)
            print(f'  {lst} {scope}: V SANITY GATE (append) - frozen population kept as built; night(s) excluded since: '
                  f'{_vfz10["excluded_since"]}')
    try:
        _vr = {}
        for _d, _rv in resid_V.items():
            try:
                _vr[_d] = float(sv2.get_uniform_rms(np.nan_to_num(_rv, nan=0.0), sv2.make_masks(hdr0, _rv.shape)[0]))
                if _b02:                                               # WAVE2 B-02 (step 3b): the frame's noise as its IMGRMS card
                    _vr[_d] = _RR.card_value(_vr[_d])                  # WAVE2 B-02: gives it back (removal_rules.card_value)
            except Exception:
                from exopipe.phase3.core import fallback      # WAVE2 B-30
                fallback.site('fallbacks.SEARCH_SANITY_FALLBACK', f'{lst} {scope} {_d}: the V frame rms could not be '
                              f'computed - the epoch would escape the V sanity gate')
                pass
        _vf = sorted(v for _d, v in _vr.items() if np.isfinite(v) and v > 0 and _d not in _vown)   # WAVE2 D-ADMIT: the cell's nights
        if _b02 and included_dates:                                            # WAVE2 B-02 (step 3b): an append is judged with the
            _vb = _vb0                                                         # WAVE2 B-02: V median its base recorded - the cell's
            _ok_v = _vb is not None                                            # WAVE2 B-02: (its own nights are not); none
            if not _ok_v and resid_V:                                          # WAVE2 B-02: recorded - its base's recorded outcome
                _enough(_vfz['n'], SANITY_MIN_NIGHTS, f'{lst} {scope}: Stokes V sanity gate of an append, nights in the base '   # PER-HOUR:
                        f'attempt\'s recorded V population', perhour=True)   # 'below-minimum' (_vfz above): the skip counted, as the base's
        elif _vfz10 is not None:                                               # PER-HOUR 10-minute: the recorded median, or the
            _vb = _vfz10['median']                                             # recorded skip (below the minimum), counted as the
            _ok_v = _vfz10['outcome'] == 'applied'                             # whole-cell search counted it
            print(f"  {lst} {scope}: V SANITY GATE (append) - the base attempt's frozen population: {_vfz10['n']} frames, "
                  + (f"median {_vb * 1e3:.1f} mJy; this night: {len(_vr)} window(s), frame rms / that median: "
                     + ', '.join(f'{_d[-2:]}: {_vr[_d] / _vb:.3f}' for _d in sorted(_vr)) if _ok_v
                     else 'below the minimum, the gate skipped as the whole-cell search skipped it'))
            if not _ok_v:
                _enough(_vfz10['n'], SANITY_MIN_NIGHTS, f'{lst} {scope}: Stokes V sanity gate of an append, frames in the base '
                        f'attempt\'s frozen population', perhour=True)
        else:                                                                  # WAVE2 B-02
            _vb = None                                                         # WAVE2 B-02
            _ok_v = _enough(len(_vf), SANITY_MIN_NIGHTS, f'{lst} {scope}: Stokes V sanity gate, nights with a V frame rms',   # WAVE2 B-30
                            count=bool(resid_V), perhour=_ph)   # an I-only unit (or no V epoch) has no V search for the gate to guard
        if cadence in ('deep', '10min') and not included_dates and resid_V:    # PER-HOUR: a whole-cell search records the V sanity
            # gate's population for the appends it will judge (an addition: nothing reads it here)
            _vfn = [_d for _d, v in _vr.items() if np.isfinite(v) and v > 0 and _d not in _vown]   # WAVE2 D-ADMIT: the nights of _vf
            _vsrow = _GP.row(lst, scope, 'v_sanity', _vfn, _vf[len(_vf) // 2] if _ok_v else None,   # addition: nothing reads it here);
                             SANITY_I_X, SANITY_MIN_NIGHTS, 'applied' if _ok_v else 'below-minimum',   # thin: the recorded outcome
                             'search', _attempt)                       # 'below-minimum' with its n, never an absence; written below
        if _ok_v:                                                              # WAVE2 B-02
            _vmed = _vb if _vb is not None else _vf[len(_vf) // 2]             # WAVE2 B-02
            skip_V_dates = {d for d, v in _vr.items() if v > SANITY_I_X * _vmed and d in dates}   # WAVE2 D-ADMIT: searched nights
            if skip_V_dates:
                with open(f'{_refdir}/{lst}_{scope}_sanity_V_excluded.csv', 'a') as _sf:
                    for d in sorted(skip_V_dates):
                        _sf.write(f'{lst},{scope},{d},{_vr[d]*1e3:.1f},{_vmed*1e3:.1f},{_attempt}\n')
                print(f'  {lst} {scope}: SANITY GATE (V only) — {len(skip_V_dates)} epoch(s) REFUSED from the V search '
                      f'(frame rms >{SANITY_I_X:.0f}x cell median {_vmed*1e3:.0f} mJy): {sorted(skip_V_dates)}')
        skip_V_dates |= {d for d in _skipV_tier if d in resid_V}    # per-Stokes search-tier refusals (Gregg 2026-09-13)
    except Exception as _e:
        from exopipe.phase3.core import fallback      # WAVE2 B-30
        if isinstance(_e, fallback.FallbackRefused):   # WAVE2 B-30: a frame's site above refused (recorded once): raise it
            raise
        print(f'  {lst} {scope}: V sanity gate could not run ({_e})')
        fallback.site('fallbacks.SEARCH_SANITY_FALLBACK', f'{lst} {scope}: the V sanity gate could not run ({_e})')
    else:                                                               # PER-HOUR: the V sanity row only of a gate that ran to the
        if _vsrow is not None:                                          # end, written outside the try (a write failure refuses the
            _GP.append(run_root, [_vsrow])                              # cell; it never drops the gate's refusals above)
    skip_V_dates |= {d for d in _skipV_wb if d in resid_V}          # wideband member admission, V side - outside the V sanity try,
                                                                    # so a sanity failure can never drop it (R-GREGG-20261023-WIDEBAND-MEMBER-SEARCH-ADMISSION)
    if _b02:                                                           # WAVE2 B-02: the DAYTIME GATE per frame (step 3a) - the
        _dfr = _RR.daytime_candidate_frames(lst, scope, ebase, dates, {'I': resid_I, 'V': resid_V},   # WAVE2 B-02: the
                                            {'I': skip_I_dates, 'V': skip_V_dates})   # WAVE2 B-02: conformance's rule, on the frames searched
        _day = _RR.daytime_frames(_dfr)                                # WAVE2 B-02: (Sun up, twilight, no times)
        if _day:                                                       # WAVE2 B-02
            skip_I_dates |= {d for (_st, d) in _day if _st == 'I'}     # WAVE2 B-02: that Stokes' search skips the frame - still
            skip_V_dates |= {d for (_st, d) in _day if _st == 'V'}     # WAVE2 B-02: archived, still in every population
            with open(f'{_refdir}/{lst}_{scope}_daytime_excluded.csv', 'a', newline='') as _df:   # WAVE2 B-02
                _dw = csv.writer(_df, lineterminator='\n')              # WAVE2 B-02: lst, scope, date, Stokes, reason, attempt
                for (_st, d), _why in sorted(_day.items()):            # WAVE2 B-02
                    _dw.writerow([lst, scope, d, _st, _why, _attempt])  # WAVE2 B-02
            print(f'  {lst} {scope}: DAYTIME GATE (B-02) - {len(_day)} frame(s) REFUSED from their search: {sorted(_day)}')   # WAVE2 B-02
    _jskip = []                                                        # WAVE2 B-02: the Jupiter track (step 3a), the master's
    _jtrack = _RR.jupiter_track(lst, f'{base}/coadd_final/weights.csv', skipped=_jskip) if _b02 else []   # WAVE2 B-02: nights
    if _jskip:                                                         # WAVE2 B-02: a co-added night without its position
        from exopipe.phase3.core import fallback                       # WAVE2 B-02
        fallback.site('fallbacks.SEARCH_JUPITER_TRACK_FALLBACK', f'{lst} {scope}: the Jupiter track has no position for '   # WAVE2 B-02
                      f'{len(_jskip)} co-added night(s): {"; ".join(_jskip[:3])} - the track would leave them out', n=len(_jskip))   # WAVE2 B-02
    # WAVE2 B-30: an epoch searched although the sanity / search-tier gates could not measure it - named here, where each
    # Stokes' search set is final (an epoch a gate refused, or without a frame, is not searched and never refuses the cell)
    for _st, _ds in _unmeasured_searched(dates, {'I': skip_I_dates, 'V': skip_V_dates}, {'I': resid_I, 'V': resid_V},
                                         _unm_qa3, _unm_tier).items():
        if _ds:
            from exopipe.phase3.core import fallback      # WAVE2 B-30
            fallback.site('fallbacks.SEARCH_SANITY_FALLBACK', f'{lst} {scope} {_st}: epoch(s) {_ds} would be searched '
                          f'unmeasured (no qa3 rms in weights.csv / no stage-1 {_st} rms)', n=len(_ds))
    # WAVE2 B-02 (step 3b, R-REFACTOR-20261016-B02-CONVENTIONS (1), (3)): ONE noise per frame - the search frame's uniform rms
    # (search_v.get_uniform_rms: the central 1024^2, below 25 deg masked; V: the gate's number above; I: the same statistic, the
    # deep mask being the phase centre's, one per grid; the mask never reaches that box, so it is the frame's IMGRMS card). The
    # bright-source table's noise is NOT this frame noise (rules b02-3d, 2026-11-27): it is the derivation's statistic, the median
    # of |peak / global S/N| over the gate-ledger rows of the cell's admitted nights (removal_rules.table_noise_rms; an appended
    # night: its base's rows, plus its own), computed below once every night is extracted, before the table stage.
    # Recorded in FRAME_NOISE, with the ledgers, for the frames this run processed; the frames carry production's cards.
    _fnz, _tbn, _tpd, _b02s = {'I': {}, 'V': {}}, {}, [], {}          # WAVE2 B-02
    if _b02:                                                           # WAVE2 B-02
        _eep = _RR.engine_elev_epoch()                                 # WAVE2 B-02: the floor's time, as the step passed it
        _efn = _RR.engine_elev_function()                              # WAVE2 B-02: the floor's function, as the step passed it
        _fnz['V'] = {d: (_vr[d] if d in _vr and np.isfinite(_vr[d]) else None) for d in resid_V}   # WAVE2 B-02
        _hm_ = {}                                                      # WAVE2 B-02
        for _d, _ri in resid_I.items():                                # WAVE2 B-02
            _sh = tuple(np.shape(_ri))                                 # WAVE2 B-02
            if _sh not in _hm_:                                        # WAVE2 B-02
                _hm_[_sh] = sv2.make_masks(hdr0, _sh)[0]               # WAVE2 B-02
            _x = float(sv2.get_uniform_rms(np.nan_to_num(_ri, nan=0.0), _hm_[_sh]))   # WAVE2 B-02
            _fnz['I'][_d] = _RR.card_value(_x) if np.isfinite(_x) else None   # WAVE2 B-02
        _ivskip = {d for d in skip_I_dates if 'I' in stokes and d in resid_I}   # WAVE2 B-02: production's per-date loop skips
        _b02s = {'I': {d for d in dates if d in resid_I and d not in skip_I_dates},   # WAVE2 B-02: the V of a night refused
                 'V': {d for d in dates if d in resid_V and d not in skip_V_dates and d not in _ivskip}}   # WAVE2 B-02: from I ('IV')
        _nbase = None                                                  # WAVE2 B-02
        if included_dates:                                             # WAVE2 B-02: an append - its base's population
            _nbase = _RR.base_population(run_root)                     # WAVE2 B-02
            _nb0 = [st for st in ('I', 'V') if _b02s[st] and not (_nbase or {}).get(st)]   # WAVE2 B-02
            if _nb0:                                                   # WAVE2 B-02
                raise RuntimeError(f'{lst} {scope}: INCREMENTAL under the B-02 rules and the attempt\'s {_RR.FRAME_NOISE} holds no '   # WAVE2 B-02
                                   f'population of Stokes {"/".join(_nb0)} (' + ('none: its base was searched before step 3b'   # WAVE2 B-02
                                   if _nbase is None else 'its base admitted no frame of it, or none with a harvested '   # WAVE2 B-02
                                   'ledger row') + ') - the table noise of the cell\'s admitted nights is unknown - REFUSING')   # WAVE2 B-02

    def _b02_tnoise(st, d):                                            # WAVE2 B-02: the table's noise for a searched frame
        x = _tbn.get(st, {}).get('night', {}).get(d)                   # WAVE2 B-02
        if x is None:                                                  # WAVE2 B-02
            raise RuntimeError(f'{lst} {scope} {st} {d}: the bright-source table has no noise (no frame noise in the cell\'s '   # WAVE2 B-02
                               f'searched nights, nor its own) - REFUSING')   # WAVE2 B-02
        if not _RR.table_noise_usable(x):                              # WAVE2 B-02 (decision (2) of 2026-11-27): a NaN would cut
            raise RuntimeError(f'{lst} {scope} {st} {d}: the bright-source table\'s noise is {x!r} Jy, not a positive finite '   # WAVE2 B-02: nothing
                               f'median of |peak / global S/N| (a harvested ledger row with a non-finite peak or global S/N; the '   # WAVE2 B-02
                               f'derivation leaves such a cell out) - REFUSING')   # WAVE2 B-02
        return x                                                       # WAVE2 B-02

    def _b02_psr(st, d, cands, cuts, notes):                           # WAVE2 B-02: every table decision naming a pulsar
        for c_, x_, n_ in zip(cands, cuts, notes):                     # WAVE2 B-02: (step 4's pulsar stage reads them)
            if _RR.names_pulsar(n_):                                   # WAVE2 B-02
                _tpd.append([lst, scope, st, d, *c_['_b02_pos'], int(c_['pix_x']), int(c_['pix_y']), int(bool(x_)), n_])   # WAVE2 B-02
    # (1f) SOURCE-EXTRACTION REFUSAL (Gregg 2026-10-11, 'Agreed': "a crashed image is recorded as refused, with the error,
    # and is not counted as searched. The rest of the cell is searched normally."; ledger
    # FINDING-SEARCH-SWALLOWS-PYBDSF-FAILURES-SILENT-ZERO-CANDIDATES). Deep cadence: PyBDSF failing on a search image raises
    # sv2.SourceExtractionFailed (no zero-source result, no fallback finder); the loop below catches exactly that, writes one
    # row per refused image to refusals/<lst>_<scope>_extraction_<S>_excluded.csv (lst, scope, date, Stokes, reason, attempt,
    # UTC time) and writes NO image row, gate-ledger row or candidate for it - its search frame stays archived (the frame
    # exists for every epoch, Gregg 2026-09-13) - and the cell's other images are searched as before. The 10-minute cadence
    # (sub-LST tier, the snapshot / sub-LST chat's) too since Gregg 2026-11-08 on P14 ("your recommendation": refuse, as the deep
    # tier does; R-GREGG-20261108-P14-REFUSE-10MIN-EXTRACTION-FAILURES; production exopipe fab3131) - before, a failed 10-minute
    # image was counted as searched.
    _xrefuse = cadence in ('deep', '10min')
    _xref = {'I': [], 'V': []}

    def _refuse_extraction(st, d, err):
        _xref[st].append(d)
        with open(f'{_refdir}/{lst}_{scope}_extraction_{st}_excluded.csv', 'a', newline='') as _xf_:
            csv.writer(_xf_, lineterminator='\n').writerow(
                [lst, scope, d, st, f'source extraction failed: {err}', _attempt,
                 time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())])
        print(f'  {lst} {scope} {d}: SOURCE-EXTRACTION GATE - Stokes {st} image REFUSED, not searched '
              f'(source extraction failed: {err})', flush=True)
    # SPEED-UP 2026-11-11: the identifications of the windows this loop will search, computed ahead (see _IdentAhead)
    _ahead_id.ctx = dict(ebase=ebase, scope=scope, cadence=cadence, hdr0=hdr0, em=em, cd=cd, master_I=master_I, beam=beam,
                         resid_I=resid_I, resid_V=resid_V, sstack_I=sstack_I, xrefuse=_xrefuse,
                         ssA_I=_ssA_I)                             # WAVE2 D-ADMIT: an admitted night's own stack, as the loop passes it
    _ahead_jobs = []
    for d in dates:
        _doI = 'I' in stokes and d in resid_I
        if _doI and d not in skip_I_dates:
            _ahead_jobs.append(('I', d))
        if d in resid_V and d not in skip_V_dates and not (_doI and d in skip_I_dates) and not _b02:   # WAVE2 B-02: its V mask
            _ahead_jobs.append(('V', d))                                # time comes from the frame header the loop builds (no look-ahead)
    _ahead_id.start(_ahead_jobs)
    for d in dates:
        ot = _epoch_time(ebase, d, scope)
        hdr, _dur_fb = _det_epoch_header(hdr0, ebase, scope, em, cd, cadence, d, ot)   # the header (2026-09-01: the epoch's own
        if _dur_fb:                                                                   # DURATION) and what it fell back on
            from exopipe.phase3.core import fallback      # WAVE2 B-30
            fallback.site('fallbacks.SEARCH_DURATION_FALLBACK', f'{ebase}/subtracted/{d}_I_sub_{scope}.fits: {_dur_fb} - '
                          f'its DURATION would be {hdr["DURATION"]:.0f} s')
        wcs = WCS(hdr).celestial
        if 'I' in stokes and d in resid_I:
            rI = np.nan_to_num(resid_I[d], nan=0.0)
            # 2026-09-04: ARCHIVE the I search frame (S15.2 lowest-level file
            # (3), non-PSF-matched; residuals-required ruling 2026-07-13;
            # products audit B-10: never written before). Same writer as V.
            ir_dir = (f"{os.environ.get('P3_IRESID_ROOT', run_root + '/iresid')}"
                      f'/{lst}_{scope}')
            os.makedirs(ir_dir, exist_ok=True)
            ir_path = f'{ir_dir}/{d}_I_redo_resid_{scope}.fits'
            _hI, _wI = rI.shape
            _halfI = min(512, _hI // 4, _wI // 4)
            from astropy.stats import mad_std as _madsI
            _rmsI = float(round(float(_madsI(
                rI[_hI//2-_halfI:_hI//2+_halfI, _wI//2-_halfI:_wI//2+_halfI],
                ignore_nan=True)), 9))
            _loo_i = f'{base}/coadd_final/loo/{d}_I_loo_Taper_R075_{scope}.fits'
            _hdr_I = _archive_frame_header(
                hdr0, ebase, d, scope, 'I', em, cd, None, _rmsI, mI, _loo_i, mI,
                label, f'{lst} {scope}', cadence=cadence)
            _fhI[d] = _hdr_I
            if not _frame_current(ir_path, _hdr_I):
                _write_archive_frame(ir_path, rI, _hdr_I, f'{lst} {scope}', d)
            if not _frame_current(ir_path.replace('_redo_resid_', '_redo_resid_pbcorr_'), _hdr_I):
                _write_pbcorr_sibling(ir_path, rI, _hdr_I, base, scope, f'{lst} {scope}', d, robust='R075',
                                      pbp=(f'{ebase}/bin_masters/PB_bin{int(_hdr_I.get("LSTBIN"))}_{scope}.fits' if cadence == '10min' and _hdr_I.get('LSTBIN') is not None else None))
            _archive_frame_publish(ir_path, lst, scope, d, 'I', cadence, f'{lst} {scope}')
            if os.path.exists(ir_path.replace('_redo_resid_', '_redo_resid_pbcorr_')):
                _archive_frame_publish(ir_path.replace('_redo_resid_', '_redo_resid_pbcorr_'), lst, scope, d, 'I', cadence, f'{lst} {scope}')
            # R-IVETO-POLICY-RATIFIED (2026-08-31) as shipped under
            # R-ROUND2-RATIFIED (2026-09-03): front gates = sigma_stack
            # (applied inside run_identification_i, k=SIGMA_THRESHOLD)
            # AND mstruct on the I master; morphology veto RETIRED to
            # annotation; the 2-D dynamic curve applies POST-LOOP (flood
            # keying needs every night's post-front count first).
            if d in skip_I_dates:
                gimg_rows.append([lst, scope, 'I', d, 0, 0, '', '', 0, 0, _elev_floor('I')]); continue
            _xfI = None
            try:
                _allI = _ahead_id.take('I', d, rI, hdr, _ssA_I.get(d, sstack_I), None)   # WAVE2 D-ADMIT: its own stack
            except sv2.SourceExtractionFailed as _xf:
                _xfI = _xf
                _refuse_extraction('I', d, _xf)
        # the I chain continues only for an image whose extraction ran (a refused image has no row anywhere); the
        # header is split, not a 'continue', so the V search of the same epoch still runs in a stokes='IV' search
        if 'I' in stokes and d in resid_I and _xfI is None:
            passed = [c for c in _allI if c['status'] == 'PASS']
            _szb = ((_epoch_bmaj(ebase, d, scope, 'I'), _epoch_bmin(ebase, d, scope, 'I'))   # WAVE2 SIZE-RULE: the epoch beam for
                    if _szr is not None else None)                                        # WAVE2 SIZE-RULE: the rows before the size test
            # 2026-09-04 (audit R-09): every identification-stage rejection is
            # a gate-ledger row (local-SNR floor, sigma_stack, merge)
            for c in _allI:
                if c['status'] != 'PASS':
                    _rsn = str(c['status']).lower()                                       # WAVE2 SIZE-RULE: the reason, named first
                    if _szr is not None:                                                  # WAVE2 SIZE-RULE: judged (the local-SNR
                        _rsn = _SZ.engine_early(c, _rsn, 'I', scope, rI, *_szb, cd, _szr, _szm)   # WAVE2 SIZE-RULE: rows in the fork's
                    gled_rows.append(_gled_row(lst, scope, 'I', d, c, 1,                  # WAVE2 SIZE-RULE: 5-7 sigma pool) or recorded
                                               reason=_rsn,                               # WAVE2 SIZE-RULE
                                               pass_ms=''))
            if _kd(d) in qa_out:                  # two-tier tag, I as well as V (audit R-12)
                for c in passed:
                    c['epoch_qa'] = 'outlier QA'
            _ebI = _epoch_bmaj(ebase, d, scope, 'I')
            _ebI_min = _epoch_bmin(ebase, d, scope, 'I')
            front = []
            for c in passed:
                _s = abs(float(c.get('local_snr', c.get('snr', 0))))
                _mi = float(ms_destr_I[int(c['pix_y']), int(c['pix_x'])])
                c['mstruct_i'] = round(_mi, 3)
                # 2026-09-05: the I gate VALUES were computed but never recorded on the
                # catalog / ledger rows (0 of 4,064 I catalog rows carried mstruct or sstack)
                c['mstruct'] = round(_mi, 2)
                try:
                    c['sstack'] = round(float(_ssA_I.get(d, sstack_I)[int(c['pix_y']), int(c['pix_x'])]), 2)   # WAVE2 D-ADMIT
                except Exception:
                    pass
                if _s < SIGMA_MSTRUCT * max(_mi, 1.0):
                    if _szr is not None:                                                  # WAVE2 SIZE-RULE: measured, recorded
                        _SZ.engine_record(c, 'I', scope, rI, *_szb, cd, _szr)            # WAVE2 SIZE-RULE: (mstruct_I decided)
                    gled_rows.append(_gled_row(lst, scope, 'I', d, c, 1,
                                               reason='mstruct_I',
                                               pass_ms=0))
                    continue
                front.append(c)
            _ik, _iv = pv.apply_veto([dict(c) for c in front], rI,
                                     master_I, hdr, em, cd, wcs, ot,
                                     ar_max=ar_max)
            _itag = {}
            for _c in _ik:
                _itag[(round(_c['coord'].ra.deg, 5),
                       round(_c['coord'].dec.deg, 5))] = ('1', '')
            for _c in _iv:
                _itag[(round(_c['coord'].ra.deg, 5),
                       round(_c['coord'].dec.deg, 5))] = \
                    ('0', _c.get('veto_reason', 'veto'))
            for c in front:
                _t = _itag.get((round(c['coord'].ra.deg, 5),
                                round(c['coord'].dec.deg, 5)),
                               ('', 'not-evaluated'))
                c['morph_pass'], c['morph_reason'] = _t
            # Gaussian-fit SIZE removal above 8 sigma (Gregg 2026-09-04)
            _fr2 = []
            for c in front:
                _s = abs(float(c.get('local_snr', c.get('snr', 0))))
                _sb, _sv = _size_test(c, _s, _ebI, cd, 'I', rI, beam, _ebI_min, rule=_szr, band=scope)   # WAVE2 SIZE-RULE
                if _sv == 'remove-axis':
                    gled_rows.append(_gled_row(lst, scope, 'I', d, c, 0,
                                               reason='axis-ratio', pass_ms=1))
                    continue
                if _sv == 'remove':
                    gled_rows.append(_gled_row(lst, scope, 'I', d, c, 0,
                                               reason='gaussfit-size', pass_ms=1))
                    continue
                _fr2.append(c)
            front = _fr2
            _drI = (_fnz['I'].get(d) or float('nan')) if _b02 else sv2.get_uniform_rms(rI, sv2.make_masks(   # WAVE2 B-02: the
                hdr, rI.shape)[0])                                                        # frame's one noise, computed once (step 3b)
            i_pending.append((d, front, hdr, ot, float(_drI)))
            _gI = [lst, scope, 'I', d, len(passed), len(front), '', '', '', len(_allI), _elev_floor('I')]
            gimg_rows.append(_gI); _gimgI[d] = _gI
        if d in resid_V:
            rV = np.nan_to_num(resid_V[d], nan=0.0)
            # P13 fix (approved 2026-08-21): ARCHIVE the search's own V residual
            # frame — the exact frame detection runs on — with THERMNOI stamped
            # (inner-box MAD, same formula as phase2 get_inner_rms). The FP-gate
            # verdict stage measures on this file.
            vr_dir = (f"{os.environ.get('P3_VRESID_ROOT', run_root + '/vresid')}"
                      f'/{lst}_{scope}')
            os.makedirs(vr_dir, exist_ok=True)
            vr_path = f'{vr_dir}/{d}_V_redo_resid_{scope}.fits'
            _h, _w = rV.shape
            _half = min(512, _h // 4, _w // 4)
            _inner = rV[_h//2-_half:_h//2+_half, _w//2-_half:_w//2+_half]
            from astropy.stats import mad_std as _mads
            _tn = float(round(float(_mads(_inner, ignore_nan=True)), 9))
            # 2026-09-04 conformant-from-birth writer (replaces the master-
            # header copy that gave every frame its master's time block)
            _loo_v = f'{base}/coadd_final/loo/{d}_V_loo_Taper_R0_{scope}.fits'
            _hdr_out = _archive_frame_header(
                hdr0, ebase, d, scope, 'V', em, cd, _tn, _tn, mVp, _loo_v, mI,
                label, f'{lst} {scope}', cadence=cadence)
            _fhV[d] = _hdr_out
            if not _frame_current(vr_path, _hdr_out):
                _write_archive_frame(vr_path, rV, _hdr_out, f'{lst} {scope}', d)
            if not _frame_current(vr_path.replace('_redo_resid_', '_redo_resid_pbcorr_'), _hdr_out):
                _write_pbcorr_sibling(vr_path, rV, _hdr_out, base, scope, f'{lst} {scope}', d, robust='R0',
                                      pbp=(f'{ebase}/bin_masters/PB_bin{int(_hdr_out.get("LSTBIN"))}_{scope}.fits' if cadence == '10min' and _hdr_out.get('LSTBIN') is not None else None))
            _archive_frame_publish(vr_path, lst, scope, d, 'V', cadence, f'{lst} {scope}')
            if os.path.exists(vr_path.replace('_redo_resid_', '_redo_resid_pbcorr_')):
                _archive_frame_publish(vr_path.replace('_redo_resid_', '_redo_resid_pbcorr_'), lst, scope, d, 'V', cadence, f'{lst} {scope}')
            # GREGG 2026-09-13 (decoupling): the search frame is a science product and exists for every epoch of the
            # generation; the search-tier and sanity gates decide only whether it is SEARCHED. Skip detection here.
            if d in skip_V_dates:
                gimg_rows.append([lst, scope, 'V', d, 0, 0, 0, 0, 0, 0, _elev_floor('V')]); continue
            # sstack is INFO-ONLY (quoted on survivors, lines below), NOT a gate
            # (2026-06-23 ruling: mstruct is the sole V gate). Passing None here keeps
            # run_identification_v from filtering on sigma_stack.
            # WRITE FLOOR = 5sigma (Gregg 2026-06-30): retain >=5sigma in the CSV for
            # repeaters/cross-match; the mstruct gate (below) still vetoes structure.
            try:
                # 10-MINUTE V MASK (2026-10-13, M23; Gregg 2026-10-13 approved): a 10-minute window's zenith is not the
                # hour-centre phase centre, so its elevation mask is measured from the zenith at the frame's OWN mid-time
                # (the V subtracted frame's time block); the deep cadence passes None and is unchanged
                _ztV = (sv2.frame_mid_time(fits.getheader(f'{ebase}/subtracted/{d}_V_sub_{scope}.fits'))
                        if cadence == '10min' else None)
                if _b02:                                               # WAVE2 B-02 (step 3b, decision (2)): the deep V mask from
                    _ztV = sv2.frame_mid_time(_fhV[d]) if _eep == 'frame-mid' else None   # WAVE2 B-02: the zenith at the floor's time
                _allV = _ahead_id.take('V', d, rV, hdr, None, _ztV)
            except sv2.SourceExtractionFailed as _xf:
                _refuse_extraction('V', d, _xf); continue
            pV = [c for c in _allV if c['status'] == 'PASS']
            _szb = ((_epoch_bmaj(ebase, d, scope, 'V'), _epoch_bmin(ebase, d, scope, 'V'))   # WAVE2 SIZE-RULE: the epoch beam for
                    if _szr is not None else None)                                        # WAVE2 SIZE-RULE: the rows before the size test
            # 2026-10-17 (the deep chat's removal inventory; Gregg: "all the information to do any additional removal/filtering
            # ... *without* any redo of the search"): every V identification-stage rejection is a gate-ledger row, as the I
            # chain's (audit R-09). search_v names the local-SNR floor REJECT_LOCAL_RMS; the ledger gives it the I chain's name
            for c in _allV:
                if c['status'] != 'PASS':
                    _rsn = ('reject_local_snr' if c['status'] == 'REJECT_LOCAL_RMS'       # WAVE2 SIZE-RULE: the reason, named first
                            else str(c['status']).lower())                                # WAVE2 SIZE-RULE
                    if _szr is not None:                                                  # WAVE2 SIZE-RULE: measured, recorded
                        _rsn = _SZ.engine_early(c, _rsn, 'V', scope, rV, *_szb, cd, _szr)   # WAVE2 SIZE-RULE: (V: no fork members)
                    gled_rows.append(_gled_row(lst, scope, 'V', d, c, 1,
                                               reason=_rsn, pass_ms=''))                  # WAVE2 SIZE-RULE
            # 'outlier QA' tag (Gregg 2026-08-26): candidates from coadd-omitted
            # epochs carry the flag through catalogs to transient review
            if _kd(d) in qa_out:
                for _c in pV:
                    _c['epoch_qa'] = 'outlier QA'
            # R-ROUND2-RATIFIED (Gregg 2026-09-03): gaussfit is RETIRED as a
            # removal — against deep injections it cost 15-20% of faint
            # recoveries for <=10% FP removal. It runs in RECORD mode only:
            # the verdict is annotated for the pages (morph_pass /
            # morph_reason) and every candidate proceeds to mstruct, the
            # sole structure gate. (Supersedes G-09's arms=('gaussfit',)
            # removal; bright_mask and bilobe stay retired as before.)
            _mk, _mv = pv.apply_veto([dict(c) for c in pV], rV, master_I,
                                     hdr, em, cd, wcs, ot,
                                     ar_max=ar_max, arms=('gaussfit',))
            _mtag = {}
            for _c in _mk:
                _mtag[(round(_c['coord'].ra.deg, 5),
                       round(_c['coord'].dec.deg, 5))] = ('1', '')
            for _c in _mv:
                _mtag[(round(_c['coord'].ra.deg, 5),
                       round(_c['coord'].dec.deg, 5))] = \
                    ('0', _c.get('veto_reason', 'veto'))
            for c in pV:
                _t = _mtag.get((round(c['coord'].ra.deg, 5),
                                round(c['coord'].dec.deg, 5)),
                               ('', 'not-evaluated'))
                c['morph_pass'], c['morph_reason'] = _t
            # Gaussian-fit SIZE removal above 8 sigma (Gregg 2026-09-04),
            # against the epoch's own beam (Stage-1 V product header)
            _ebV = _epoch_bmaj(ebase, d, scope, 'V')
            _ebV_min = _epoch_bmin(ebase, d, scope, 'V')
            keptv, vetoed_v = [], []
            for c in pV:
                _s = abs(float(c.get('local_snr', c.get('snr', 0))))
                _sb, _sv = _size_test(c, _s, _ebV, cd, 'V', rV, beam, _ebV_min, rule=_szr, band=scope)   # WAVE2 SIZE-RULE
                if _sv == 'remove-axis':
                    gled_rows.append(_gled_row(lst, scope, 'V', d, c, 0,
                                               reason='axis-ratio', pass_ms=1))
                    continue
                if _sv == 'remove':
                    gled_rows.append(_gled_row(lst, scope, 'V', d, c, 0,
                                               reason='gaussfit-size', pass_ms=''))
                    continue
                keptv.append(c)
            n_after_morph = len(keptv)
            vetoed_ms, vetoed_jup, vetoed_moon = [], [], []
            # (2) mstruct gate + (3) Jupiter veto, quoting mstruct/sstack on survivors
            if keptv and ms_destr is not None:
                # subband scopes map to their band's Jupiter radius
                _b = {'18':'Red','23':'Red','27':'Red','32':'Red','36':'Red',
                      '41':'Green','46':'Green','50':'Green','55':'Green',
                      '59':'Green','64':'Blue','69':'Blue','73':'Blue',
                      '78':'Blue','82':'Blue'}.get(
                          scope.replace('MHz',''), scope)
                jrad = JUPITER_VETO_DEG.get(_b)
                # Card 7a (ratified 2026-08-11): ephemeris positions at the
                # EPOCH's own observation time, not a fixed convention.
                _te = _eph_time(ebase, d, scope, ot)      # WAVE2 B-30: frame mid-time (ruled) | DATE-OBS (production)
                _te_v[d] = _te                            # WAVE2 B-30: the body labels below use the same time
                jup = _body_skycoord('jupiter', _te, _kd(d)) if jrad else None
                moon = _body_skycoord('moon', _te, _kd(d))
                gated, _after_v = [], []                       # _after_v: the B-02 removals the row line counts (v110 keeps)
                for c in keptv:
                    xx, yy = int(c['pix_x']), int(c['pix_y'])
                    snr = abs(float(c.get('local_snr', c.get('snr', 0))))
                    msv = float(ms_destr[yy, xx])
                    # quote the gate measurables on EVERY candidate (parity
                    # ledger needs them on vetoed rows too, not just survivors)
                    c['mstruct'] = round(msv, 2)
                    c['mstruct_raw'] = round(float(ms_raw[yy, xx]), 2)
                    _ssv = _ssA_V.get(d, sstack_V)                                 # WAVE2 D-ADMIT: an admitted night's own stack
                    c['sstack'] = (round(float(_ssv[yy, xx]), 2)
                                   if _ssv is not None else '')
                    if snr < SIGMA_MSTRUCT * max(msv, 1.0):       # mstruct sole gate
                        vetoed_ms.append(c)
                        continue
                    if jrad is not None:
                        jdeg = float(wcs.pixel_to_world(xx, yy).separation(jup).deg)
                        c['jupiter_deg'] = round(jdeg, 2)
                        if jdeg < jrad:                           # Jupiter Red+Full veto
                            vetoed_jup.append(c)
                            continue
                    # Moon 15-arcmin removal, all bands, per-epoch (Card 7c)
                    mdeg = float(wcs.pixel_to_world(xx, yy).separation(moon).deg)
                    c['moon_deg'] = round(mdeg, 2)
                    if mdeg < MOON_VETO_DEG:
                        vetoed_moon.append(c)
                        continue
                    # A-team Card 6 ratified table: six sources, V 3.0 deg
                    adeg = float(min(wcs.pixel_to_world(xx, yy)
                                     .separation(_ATEAM6_COORDS).deg))
                    c['nearest_ateam'] = round(adeg, 2)
                    if adeg < ATEAM_VETO_DEG_V:
                        c['veto_reason'] = 'ateam'
                        # ledger row here: the vetoed_v write-out already ran
                        # (pre-existing gap — ateam rows were silently absent)
                        gled_rows.append(_gled_row(lst, scope, 'V', d, c, 1,
                                                   reason='ateam', pass_ms=1))
                        vetoed_v.append(c)
                        continue
                    if _b02:                                           # WAVE2 B-02 (step 3b): the ELEVATION FLOOR at the frame's
                        _sk = wcs.pixel_to_world(xx, yy)               # WAVE2 B-02: own mid-time, at the catalogue position (the
                        c['_b02_pos'] = (round(float(_sk.ra.deg), 5), round(float(_sk.dec.deg), 5))   # WAVE2 B-02: pixel's, 5
                        _elw = _RR.frame_elevation(lst, *c['_b02_pos'], _fhV[d], epoch=_eep, function=_efn)   # WAVE2 B-02: decimals) - the check's function
                        c['_b02_el'] = _RR.frame_band_elevation(lst, *c['_b02_pos'], _fhV[d], epoch=_eep)   # WAVE2 B-02: the table band's key, the formula
                        if _RR.elevation_reason(*_elw):                # WAVE2 B-02: to 0.6 deg: tests/test_removal_rules.py)
                            c['veto_reason'] = 'elevation'             # WAVE2 B-02
                            c['_gled_i'] = len(gled_rows)              # its ledger row takes its v110 verdict (row line)
                            gled_rows.append(_gled_row(lst, scope, 'V', d, c, 1, reason='elevation', pass_ms=1))   # WAVE2 B-02
                            vetoed_v.append(c)                         # WAVE2 B-02
                            _after_v.append(c)                         # counted by the row line when v110 keeps it
                            continue                                   # WAVE2 B-02
                        c['_b02_key'] = _RR.deep_table_key(c['_b02_el'], _elw[0], epoch=_eep, function=_efn)   # WAVE2 B-02: what chooses the band
                    _jth = None                                        # WAVE2 B-02: the Jupiter track - on any co-added night's
                    if _jtrack:                                        # WAVE2 B-02: Jupiter, at the catalogue's position (the
                        _sk = wcs.pixel_to_world(xx, yy)               # WAVE2 B-02: pixel's, as the conformance and the vetoes
                        _jth = _RR.jupiter_track_hit(round(float(_sk.ra.deg), 5), round(float(_sk.dec.deg), 5), scope,   # WAVE2 B-02:
                                                     _jtrack)          # WAVE2 B-02: above; to 5 decimals, as the catalogue row)
                    if _jth:                                           # WAVE2 B-02
                        c['veto_reason'] = f'jupiter-track:{_jth}'     # WAVE2 B-02
                        c['_gled_i'] = len(gled_rows)                  # its ledger row takes its v110 verdict (row line)
                        gled_rows.append(_gled_row(lst, scope, 'V', d, c, 1, reason=f'jupiter-track:{_jth}', pass_ms=1))   # WAVE2 B-02
                        vetoed_v.append(c)                             # WAVE2 B-02
                        _after_v.append(c)                             # counted by the row line when v110 keeps it
                        continue                                       # WAVE2 B-02
                    gated.append(c)
                keptv = gated
                if keptv and _after_v:                                 # v110 judges them with the epoch's survivors (below)
                    v_after[d] = _after_v
                # RECORD the per-epoch surviving-candidate count on each row (Gregg
                # 2026-06-30: this is a diagnostic, NOT a gate — never silently drop).
                # A high count flags a likely artifact-ridden epoch; the user filters.
                ne = len(keptv)
                for c in keptv:
                    c['n_v_epoch'] = ne
                if ne > MAX_V_PER_EPOCH:
                    print(f'  {lst} {scope} {d}: {ne} gated V candidates -> HIGH COUNT '
                          f'(flagged n_v_epoch, NOT dropped)')
            gate_ran = ms_destr is not None and n_after_morph > 0
            for c in vetoed_ms:
                gled_rows.append(_gled_row(lst, scope, 'V', d, c, 1,
                                           reason='mstruct', pass_ms=0))
            for c in vetoed_jup:
                gled_rows.append(_gled_row(lst, scope, 'V', d, c, 1,
                                           reason='jupiter', pass_ms=1,
                                           jup_veto=1))
            for c in vetoed_moon:
                gled_rows.append(_gled_row(lst, scope, 'V', d, c, 1,
                                           reason='moon', pass_ms=1,
                                           jup_veto=0))
            n_after_ms = n_after_morph - len(vetoed_ms)
            gimg_rows.append([lst, scope, 'V', d, len(pV), n_after_morph,
                              n_after_ms if gate_ran else '',
                              (n_after_ms - len(vetoed_jup)) if gate_ran else '',
                              len(keptv), len(pV), _elev_floor('V')])
            # R-ROUND2-RATIFIED: survivors are NOT final until the frozen
            # v110 gate rules on them — stash for the per-cell verdict
            # stage below (one gate invocation per cell; the archived
            # vr_path frame is what the gate measures on).
            if keptv:
                v_pending.append((d, keptv, vr_path, hdr, ot,
                                  1 if gate_ran else '', ))
    _ahead_id.close(f'{cell_work}/ident_ahead.json')
    if _b02:                                                           # WAVE2 B-02 (step 3b, decision (3), rules b02-3d): the
        _tbrows = [dict(zip(GLED_COLS, r)) for r in gled_rows]         # WAVE2 B-02: table's noise from every gate-ledger row this
        _tbrows += [dict(zip(GLED_COLS, _gled_row(lst, scope, 'I', d_, c, 1))) for d_, front, *_x in i_pending for c in front]   # WAVE2 B-02: run
        _tbrows += [dict(zip(GLED_COLS, _gled_row(lst, scope, 'V', d_, c, 1))) for d_, keptv, *_x in v_pending for c in keptv]   # WAVE2 B-02: writes
        _tbrms = _RR.ledger_rms([{k: ('' if v is None else str(v)) for k, v in r.items()} for r in _tbrows], lst, scope)   # WAVE2 B-02: (the
        _tbn = _RR.table_noise(_tbrms, {st: set(_fnz[st]) for st in ('I', 'V')}, _b02s,   # WAVE2 B-02: rows the I and V stages below
                               {d for d in dates if d not in _adm}, base=_nbase)   # WAVE2 B-02, WAVE2 D-ADMIT: write: one per pending candidate)
        for _st in ('I', 'V'):                                         # WAVE2 B-02
            if _fnz[_st] and _tbn[_st]['median'] is not None:          # WAVE2 B-02
                print(f'  {lst} {scope}: TABLE NOISE (B-02) {_st} - cell median {_tbn[_st]["median"]*1e3:.1f} mJy over '   # WAVE2 B-02
                      f'{_tbn[_st]["n"]} ledger row(s) of ' + (f'the base' if _nbase is not None else   # WAVE2 B-02
                      f'{len(_tbn[_st]["population"])} admitted night(s)'))   # WAVE2 B-02
    # ── I 2-D BRIGHT-PARENT STAGE. The ratified flood-night curve (R25 1.0 nominal / 1.4 on a flood
    # night) was SUPERSEDED on 2026-09-05/06 by the measured per-Stokes per-band table, and flood keying
    # was retired with it (see the table call below): nothing downstream has read a flood classification
    # since. The keying nevertheless survived here as three dead assignments plus a printed line claiming
    # that an uncalibrated tier "falls back to 3x the cell median", which was never applied to anything
    # and which the contract repeated as though it changed 10-minute products. Removed 2026-09-13.
    # GREGG 2026-09-13, on the 10-minute flood threshold: "there is no threshold until we review battery
    # results." There is none, at either cadence: no night is classified and no radius is widened.
    if i_pending:
        from scipy.spatial import cKDTree as _KD
        _pa = np.array(_parents) if _parents else np.zeros((0, 3))

        def _uv(ra_, de_):
            r_, d_ = np.radians(ra_), np.radians(de_)
            return np.stack([np.cos(d_) * np.cos(r_),
                             np.cos(d_) * np.sin(r_), np.sin(d_)], -1)
        _ptree = _KD(_uv(_pa[:, 0], _pa[:, 1])) if len(_pa) else None
        for d_, front, hdr_, ot_, drI_ in i_pending:
            # Ephemeris always-on for I (ratified; omission caught by Gregg
            # 2026-09-04 - Jupiter at 80 sigma on the Blue I pages):
            # Jupiter per band radius + Moon 15 arcmin, per-epoch positions.
            _wI = WCS(hdr_).celestial
            _b = {'18':'Red','23':'Red','27':'Red','32':'Red','36':'Red',
                  '41':'Green','46':'Green','50':'Green','55':'Green',
                  '59':'Green','64':'Blue','69':'Blue','73':'Blue',
                  '78':'Blue','82':'Blue'}.get(scope.replace('MHz',''), scope)
            _jrad = JUPITER_VETO_DEG.get(_b, 0.5)
            _te_ = _eph_time(ebase, d_, scope, ot_)      # WAVE2 B-30: frame mid-time (ruled) | DATE-OBS (production)
            _jup = _body_skycoord('jupiter', _te_, _kd(d_))
            _moon = _body_skycoord('moon', _te_, _kd(d_))
            finals, _after = [], []                    # _after: the epoch's removals by the rules production ran after its row line
                                                       # (elevation floor, Jupiter track, table), which the line counts (option (d))
            for c in front:
                _sky = _wI.pixel_to_world(int(c['pix_x']), int(c['pix_y']))
                c['jupiter_deg'] = round(float(_sky.separation(_jup).deg), 3)
                c['moon_deg'] = round(float(_sky.separation(_moon).deg), 3)
                if c['jupiter_deg'] < _jrad:
                    gled_rows.append(_gled_row(lst, scope, 'I', d_, c, 1,
                                               reason='jupiter', pass_ms=1,
                                               jup_veto=1))
                    continue
                if c['moon_deg'] < MOON_VETO_DEG:
                    gled_rows.append(_gled_row(lst, scope, 'I', d_, c, 1,
                                               reason='moon', pass_ms=1))
                    continue
                # A-team DOWNSTREAM veto, I 5.0 deg, six sources (Card 6;
                # landed 2026-09-04 - the I chain had none)
                _adeg = float(min(_sky.separation(_ATEAM6_COORDS).deg))
                c['nearest_ateam'] = round(_adeg, 2)
                if _adeg < ATEAM_VETO_DEG_I:
                    gled_rows.append(_gled_row(lst, scope, 'I', d_, c, 1,
                                               reason='ateam', pass_ms=1))
                    continue
                if _b02:                                               # WAVE2 B-02 (step 3b): the ELEVATION FLOOR at the frame's
                    c['_b02_pos'] = (round(float(_sky.ra.deg), 5), round(float(_sky.dec.deg), 5))   # WAVE2 B-02: own mid-time, at
                    _elw = _RR.frame_elevation(lst, *c['_b02_pos'], _fhI[d_], epoch=_eep, function=_efn)   # WAVE2 B-02: the catalogue position - the check's
                    c['_b02_el'] = _RR.frame_band_elevation(lst, *c['_b02_pos'], _fhI[d_], epoch=_eep)   # WAVE2 B-02: function; the table band's key, the formula
                    if _RR.elevation_reason(*_elw):                    # WAVE2 B-02
                        gled_rows.append(_gled_row(lst, scope, 'I', d_, c, 1, reason='elevation', pass_ms=1))   # WAVE2 B-02
                        _after.append(c)                               # counted by the row line (production's order)
                        continue                                       # WAVE2 B-02
                    c['_b02_key'] = _RR.deep_table_key(c['_b02_el'], _elw[0], epoch=_eep, function=_efn)   # WAVE2 B-02: what chooses the band
                _jth = (_RR.jupiter_track_hit(round(float(_sky.ra.deg), 5), round(float(_sky.dec.deg), 5), scope, _jtrack)   # WAVE2 B-02:
                        if _jtrack else None)                          # WAVE2 B-02: the track, at the catalogue row's position (the pixel's, 5 decimals)
                if _jth:                                               # WAVE2 B-02
                    gled_rows.append(_gled_row(lst, scope, 'I', d_, c, 1, reason=f'jupiter-track:{_jth}', pass_ms=1))   # WAVE2 B-02
                    _after.append(c)                                   # counted by the row line (production's order)
                    continue                                           # WAVE2 B-02
                cut = False
                if _ptree is not None:
                    _dd, _ii = _ptree.query(_uv(
                        np.array([c['coord'].ra.deg]),
                        np.array([c['coord'].dec.deg])), k=1)
                    _sep_bw = (2 * np.arcsin(_dd[0] / 2) * 180 / np.pi) \
                        / (em * cd)
                    c['parent_jy'] = round(float(_pa[_ii[0], 2]), 3)
                    c['parent_off_beams'] = round(float(_sep_bw), 3)
                    # PER-STOKES, PER-BAND TABLE R(S) (Gregg 2026-09-05/06, supersedes the single
                    # ratified curve R25 1.0/1.4 gamma 0.35; flood keying retired with it):
                    # measured table from exopipe/common/parent_curve_tables.json
                    # phase centre = the master's CRVAL (as gate_inputs.phase_centre): an image-pixel table
                    # measures in direction cosines about it; a sky table ignores it (Gregg 2026-10-01)
                    # ELEVATION-BAND TABLES IN THE SEARCH (Gregg 2026-10-06 "2. yes"): deep, with P3_TABLE_ELEV=1, each candidate
                    # is judged by the band table of its mid-hour elevation, as the conformance judges it (removals ignores elev
                    # otherwise); other cadences unchanged
                    if _b02:                                           # WAVE2 B-02 (step 3b, decision (3)): the inputs the table was
                        _tc, _tn = _table_and_inputs([c], 'I', scope, _pa, _b02_tnoise('I', d_), float(_fhI[d_]['BMAJ']),   # WAVE2 B-02:
                                                     [c['_b02_pos'][0]], [c['_b02_pos'][1]], elev=[c['_b02_el']],   # WAVE2 B-02: derived
                                                     band_elev=[c['_b02_key']],   # WAVE2 B-02: the band (deep_table_key)
                                                     phase_centre=(float(hdr0['CRVAL1']) % 360.0, float(hdr0['CRVAL2'])))   # WAVE2 B-02:
                        _b02_psr('I', d_, [c], _tc, _tn)               # WAVE2 B-02: with - the cell's noise, the frame's beam, the
                        _str_in = (_b02_tnoise('I', d_), float(_fhI[d_]['BMAJ']), True)   # WAVE2 B-02: catalogue position, its frame-mid
                    else:                                              # WAVE2 B-02: elevation; recorded with them, applied (above STR_COLS)
                        _tc, _tn = _table_and_inputs([c], 'I', scope, _pa, max(drI_, 1e-12), em * cd,
                                                     [c['coord'].ra.deg], [c['coord'].dec.deg],
                                                     elev=(_mid_hour_elev(lst, [c['coord'].ra.deg], [c['coord'].dec.deg]) if cadence == 'deep' else None),
                                                     phase_centre=(float(hdr0['CRVAL1']) % 360.0, float(hdr0['CRVAL2'])))
                        _str_in = (drI_, em * cd, cadence != 'deep')   # deep: record-only (2026-10-18, above STR_COLS)
                    str_rows.append(_str_row(lst, scope, 'I', d_, c, _tc[0], _tn[0], *_str_in))
                    if bool(_tc[0]) and _str_in[2]:
                        cut = True; c['table_note'] = _tn[0]
                    elif _tn[0] and not bool(_tc[0]):                  # 2026-10-17: an exemption's note ('table-exempt: ...')
                        c['table_note'] = _tn[0]                       # kept for the gate ledger (a record-only verdict's note is
                                                                       # in search_table_record.csv, as production's)
                if cut:
                    gled_rows.append(_gled_row(lst, scope, 'I', d_, c, 1,
                                               reason='table', pass_ms=1))
                    _after.append(c)
                    continue
                finals.append(c)   # the final=1 ledger row is written after the row-line veto
            # ROW-LINE veto (Gregg 2026-09-05, ratified): >= ROWLINE_MIN I detections of one epoch on
            # one pixel row +/-1 = the CLEAN-divergence stripe -> every final on it removed, ledgered;
            # counted in production's order, the elevation floor's, Jupiter track's and table's removals
            # included (Gregg 2026-12-18 (d); rowline_drop)
            _drop = rowline_drop(finals, _after)
            if _drop:
                _keep = []
                for _i, c in enumerate(finals):
                    if _i in _drop:
                        gled_rows.append(_gled_row(lst, scope, 'I', d_, c, 1, reason='row-line', pass_ms=1))
                    else:
                        _keep.append(c)
                print(f'  {lst} {scope} {d_}: ROW-LINE veto removed {len(_drop)} of {len(finals)} I finals on one pixel row'
                      f' (counted with the epoch\'s {len(_after)} elevation-floor, Jupiter-track and table removal(s))')
                finals = _keep
            for c in finals:
                gled_rows.append(_gled_row(lst, scope, 'I', d_, c, 1, pass_ms=1, final=1))
            if d_ in _gimgI:   # n_after_jupiter (post-body vetoes) and n_final for the I image row
                _gimgI[d_][7] = sum(1 for c in front if c.get('jupiter_deg', 99) >= _jrad and c.get('moon_deg', 99) >= MOON_VETO_DEG)
                _gimgI[d_][8] = len(finals)
            if finals and not GATE_LEDGER_ONLY:
                pc.write_candidates(root, label, finals, resid_I[d_],
                                    master_I, hdr_, lst, d_, scope, 'I',
                                    cadence, em, cd, _te_, frame_hdr=_fhI.get(d_))   # WAVE2 B-30: labels at _te_
                nwr += len(finals)
    # ── IN-CHAIN v110 VERDICT STAGE (R-ROUND2-RATIFIED, Gregg 2026-09-03:
    # V chain = 5sig -> mstruct -> v110 in-chain [MARGINAL reading] ->
    # ephemerides). One frozen-gate invocation over the cell's survivors;
    # fp_prediction in {FP, marginal} REMOVES (reading override
    # P3_V110_READING=strict; escape P3_V110_OFF=1 -> annotate only).
    # The V detections the elevation floor or the Jupiter track removed (B-02) in an epoch with survivors are judged too,
    # after the survivors in the same invocation (one verdict per detection): production judged every detection with v110
    # BEFORE its row line, so the line counts such a detection when v110 keeps it (Gregg 2026-12-18, option (d),
    # production's order). Its verdict goes on its own ledger row only; it stays removed by its rule.
    _v_after = [(d, v_after[d], _vr, hdr, ot, _pm) for d, _k, _vr, hdr, ot, _pm in v_pending if d in v_after]
    verdicts = {}
    if v_pending and os.environ.get('P3_V110_OFF') != '1':
        verdicts = _v110_cell_verdicts(lst, scope, base, cell_work,
                                       master_I, hdr0, em, cd, v_pending + _v_after)
    # Gregg 2026-09-04: FP removed; marginal AND inconclusive RETAINED and
    # LABELLED (fp_prediction on the catalog row). P3_V110_READING=marginal
    # restores the round-2 reading (marginal removed) for comparison only.
    _v110_removes = ({'FP', 'marginal'} if os.environ.get('P3_V110_READING') == 'marginal'
                     else {'FP'})
    for d, keptv, _vr, hdr, ot, _pm in v_pending:
        finals = []
        for c in keptv:
            _vk = f'{d}_{round(c["coord"].ra.deg,5)}_{round(c["coord"].dec.deg,5)}'
            _pred = verdicts.get(_vk, ('' if verdicts else 'gate-off'))
            c['fp_prediction'] = _pred
            if _pred in _v110_removes:
                gled_rows.append(_gled_row(lst, scope, 'V', d, c, 1,
                                           reason=f'v110:{_pred}',
                                           pass_ms=_pm, jup_veto=0))
                continue
            c['_pm'] = _pm
            finals.append(c)   # final=1 ledger row written after the row-line veto
        _vafter = []                                                   # the epoch's elevation-floor / Jupiter-track removals v110
        for c in v_after.get(d, ()):                                   # keeps: counted by the row line; each verdict recorded
            _vk = f'{d}_{round(c["coord"].ra.deg,5)}_{round(c["coord"].dec.deg,5)}'   # on the removal's own ledger row
            c['fp_prediction'] = verdicts.get(_vk, ('' if verdicts else 'gate-off'))
            gled_rows[c['_gled_i']][_GLED_FP] = c['fp_prediction']
            if c['fp_prediction'] not in _v110_removes:
                _vafter.append(c)
        # PER-STOKES, PER-BAND TABLE R(S) for V (Gregg 2026-09-05/06): bright-parent residuals
        # that v110 passes; parents = the cell's I master catalog, S = parent peak / this
        # epoch's V frame global rms (drV_ when recorded, else the cell median)
        _tcut = []                                                     # the epoch's table removals, counted by the row line (d)
        if finals and _parents:
            _pa_v = np.array(_parents)
            _rmsV = float(np.nanmedian([abs(float(c.get('flux', 0))) / abs(float(c.get('global_snr', c.get('snr', 1)) or 1)) for c in finals])) if finals else 0.0
            # phase centre (2026-10-02, INCIDENT-DEEP-V-TABLE-CALL-WITHOUT-PHASE-CENTRE): the deep tables are in the
            # image-pixel metric since 2026-10-01 and refuse without it; the I call above already passed it
            if _b02:                                                   # WAVE2 B-02 (step 3b, decision (3)): the table's
                _tcv, _tnv = _table_and_inputs(finals, 'V', scope, _pa_v, _b02_tnoise('V', d), float(_fhV[d]['BMAJ']),   # WAVE2 B-02: derivation
                                               [c['_b02_pos'][0] for c in finals], [c['_b02_pos'][1] for c in finals],   # WAVE2 B-02:
                                               elev=[c['_b02_el'] for c in finals],   # WAVE2 B-02: inputs (the cell's noise, not the
                                               band_elev=[c['_b02_key'] for c in finals],   # WAVE2 B-02: the band (deep_table_key)
                                               phase_centre=(float(hdr0['CRVAL1']) % 360.0, float(hdr0['CRVAL2'])))   # WAVE2 B-02:
                _b02_psr('V', d, finals, _tcv, _tnv)                   # WAVE2 B-02: median over this epoch's finals)
                _str_in = (_b02_tnoise('V', d), float(_fhV[d]['BMAJ']), True)   # WAVE2 B-02: recorded with them, applied (above STR_COLS)
            else:                                                      # WAVE2 B-02
                _tcv, _tnv = _table_and_inputs(finals, 'V', scope, _pa_v, max(_rmsV, 1e-12), em * cd,
                                               [c['coord'].ra.deg for c in finals], [c['coord'].dec.deg for c in finals],
                                               elev=(_mid_hour_elev(lst, [c['coord'].ra.deg for c in finals], [c['coord'].dec.deg for c in finals])
                                                     if cadence == 'deep' else None),   # elevation-band tables in the search (Gregg 2026-10-06)
                                               phase_centre=(float(hdr0['CRVAL1']) % 360.0, float(hdr0['CRVAL2'])))
                _str_in = (_rmsV, em * cd, cadence != 'deep')          # deep: record-only (2026-10-18, above STR_COLS)
            _keepv = []
            for c, _x, _n in zip(finals, _tcv, _tnv):
                str_rows.append(_str_row(lst, scope, 'V', d, c, _x, _n, *_str_in))
                if bool(_x) and _str_in[2]:
                    c['table_note'] = _n
                    gled_rows.append(_gled_row(lst, scope, 'V', d, c, 1, reason='table', pass_ms=c.get('_pm', ''), jup_veto=0))
                    _tcut.append(c)
                else:
                    if _n and not bool(_x):                            # 2026-10-17: an exemption's note kept for the ledger (a
                        c['table_note'] = _n                           # record-only verdict's note: search_table_record.csv)
                    _keepv.append(c)
            finals = _keepv
        # ROW-LINE veto, V (Gregg 2026-09-05, independent of I): counted in production's order, the table's
        # removals and the elevation floor's and Jupiter track's that v110 keeps included (Gregg 2026-12-18 (d);
        # rowline_drop)
        _drop = rowline_drop(finals, _tcut + _vafter)
        if _drop:
            _keep = []
            for _i, c in enumerate(finals):
                if _i in _drop:
                    gled_rows.append(_gled_row(lst, scope, 'V', d, c, 1, reason='row-line', pass_ms=c.get('_pm', 1)))
                else:
                    _keep.append(c)
            print(f'  {lst} {scope} {d}: ROW-LINE veto removed {len(_drop)} of {len(finals)} V finals on one pixel row'
                  f' (counted with the epoch\'s {len(_tcut) + len(_vafter)} elevation-floor, Jupiter-track and table removal(s))')
            finals = _keep
        for c in finals:
            gled_rows.append(_gled_row(lst, scope, 'V', d, c, 1, pass_ms=c.get('_pm', 1),
                                       jup_veto=0 if c.get('_pm', 1) else '', final=1))
        if finals and not GATE_LEDGER_ONLY:
            pc.write_candidates(root, label, finals, resid_V[d], master_I,
                                hdr, lst, d, scope, 'V', cadence, em, cd,
                                _te_v[d] if d in _te_v else _eph_time(ebase, d, scope, ot),   # WAVE2 B-30: labels at the
                                frame_hdr=_fhV.get(d))                                        # vetoes' time
            nwr += len(finals)
    if _b02:                                                           # WAVE2 B-02 (rules b02-3d): the rows the table's noise was
        _tbchk = _RR.ledger_rms([{k: ('' if v is None else str(v)) for k, v in zip(GLED_COLS, r)} for r in gled_rows], lst, scope)   # WAVE2 B-02:
        _tbdif = sorted((st, d) for st in set(_tbchk) | set(_tbrms) for d in set(_tbchk.get(st, {})) | set(_tbrms.get(st, {}))   # WAVE2 B-02:
                        if sorted(_tbchk.get(st, {}).get(d, [])) != sorted(_tbrms.get(st, {}).get(d, [])))   # WAVE2 B-02: the median of
        if _tbdif:                                                     # WAVE2 B-02: are the rows written (else the record lies)
            raise RuntimeError(f'{lst} {scope}: the gate ledger this run writes differs from the rows its table noise was the median '   # WAVE2 B-02
                               f'of, on {len(_tbdif)} (Stokes, night): {_tbdif[:4]} - REFUSING (nothing written)')   # WAVE2 B-02
    if _b02:                                                           # WAVE2 B-02 (step 3b): the frame noise record of the frames
        _append_locked(f'{run_root}/{_RR.FRAME_NOISE}', _RR.FRAME_NOISE_COLS, _RR.frame_noise_rows(   # WAVE2 B-02: this run
            lst, scope, dates, _fnz, _b02s, _tbn, _vmed, _attempt, framed={'I': set(_fhI), 'V': set(_fhV)},   # WAVE2 B-02: processed
            sanity_x=SANITY_I_X))                                      # WAVE2 B-02
    _append_locked(f'{run_root}/{_RR.TABLE_PULSAR}', _RR.TABLE_PULSAR_COLS, _tpd)   # WAVE2 B-02 (step 3b): none written without one
    if _GLED_EXTRA:                                                     # WAVE2 SIZE-RULE: the ledger with the rule's columns
        _append_locked(f'{run_root}/v_deep_ledger.csv', GLED_COLS + list(_GLED_EXTRA), gled_rows)   # WAVE2 SIZE-RULE
    else:                                                               # WAVE2 SIZE-RULE
        _append_locked(f'{run_root}/v_deep_ledger.csv', GLED_COLS, gled_rows)   # WAVE2 SIZE-RULE: production's line, indented
    _append_locked(f'{run_root}/search_table_record.csv', STR_COLS, str_rows)
    _append_locked(f'{run_root}/v_deep_images.csv', GIMG_COLS, gimg_rows)
    # ZERO-PRODUCT REFUSAL (2026-09-13, CLAUDE.md section 3: "a rebuild that silently no-ops is a bug"
    # and "wrote 0 candidates never produces a done marker"). A run that searched epochs but wrote no
    # image row wrote nothing at all - no ledger row, no frame, no residual - and must NOT print the
    # completion line, because the fleets read that line as proof of a publishable attempt. 07h_Blue
    # Stokes V did exactly this on 2026-09-13: 29 minutes, "124 epochs -> 0 candidates (0 gate-ledger
    # rows, 0 image rows)", the done sentinel, and nothing on disk but two gate records; its worker then
    # adopted the attempt four times before parking the cell. An epoch count of zero is a different and
    # legitimate case (every epoch refused upstream) and still reports normally.
    if dates and not gimg_rows:
        # a run in which source extraction failed on EVERY image it searched writes no image row and is refused here as
        # well (the attempt fails and the fleet retries it): the 2026-10-04 test harness made every PyBDSF call fail
        raise RuntimeError(
            f'{lst} {scope}: REFUSING - {len(dates)} epoch(s) entered the search and NOT ONE image row was '
            f'written, so this run produced no ledger row, no frame and no residual. The completion line is '
            f'withheld. Causes seen: the Stokes loop never ran because no residual of that Stokes reached it. '
            f'Source extraction failed on {len(_xref["I"])} I and {len(_xref["V"])} V image(s) of this run '
            f'(refusals/{lst}_{scope}_extraction_<S>_excluded.csv). '
            f'Re-run this cell with unbuffered output to see which stage dropped them.')
    print(f'  {lst} {scope}: {len(dates)} epochs -> {nwr} candidates  '
          f'({len(gled_rows)} gate-ledger rows, {len(gimg_rows)} image rows)  '
          + (f'(source extraction failed, image REFUSED and not searched: I {len(_xref["I"])}, V {len(_xref["V"])})  '
             if _xrefuse else '')
          + f'({(time.time()-t0)/60:.1f} min)', flush=True)
    return nwr


if __name__ == '__main__':
    lst, scope = _ARGV[1], _ARGV[2]
    label = _ARGV[3] if len(_ARGV) > 3 else 'PROD'
    stokes = _ARGV[4] if len(_ARGV) > 4 else 'IV'
    run_deep_cell(lst, scope, label, stokes=stokes)
