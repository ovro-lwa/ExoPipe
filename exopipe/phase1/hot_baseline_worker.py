import argparse
import csv
import gzip
import sys
import re
import os
import warnings
import hashlib
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import pandas as pd
from casacore.tables import table
import logging
from exopipe.common import pipeline_config as config  # IMPORT CONFIG
from exopipe.phase1 import hot_baseline_step  # the ruled rule (MIN_BASELINE_WAVELENGTHS, LOCAL_WINDOW, LOCAL_SIGMA, RULED)

# --- 1. CONFIGURATION ---
# Loaded from pipeline_config.py
SYSTEM_CONFIG = getattr(config, 'SYSTEM_CONFIG', {})

if not SYSTEM_CONFIG:
    print("WARNING: SYSTEM_CONFIG not found in pipeline_config.py. Mapping will fail.")

# The step's version, in its list file and the MS's record: 2 = flagged samples left out (cutover row 30), the list written
# (<ms>_hot_baselines.csv), errors raise (peel port item 3, Gregg 2026-11-27, ledger PEEL-CHANGES-APPROVED-GREGG-20261127);
# 3 = both tests and their flags from 8.5 wavelengths, the length-local heat-map threshold, the known-bad list flagged at any
# length (Gregg 2026-11-29, ledger PEEL-DECISIONS-6-GREGG-20261129; the rule is in hot_baseline_step's docstring);
# 3.1 = PR #197 review 1's fixes: a correlation with fewer testable baselines than the window refused in both tests (was
# skipped), the amplitude test's lengths stable-sorted as the heat map's, the QA file's lengths at full precision;
# 3.2 = PR #197 review 2's fixes: a robust SD of 0 at a tested baseline is refused in both tests (the amplitude test
# listed every baseline above its local median there, the heat map none); nothing else changes what the step flags.
STEP_VERSION = "hot_baselines 3.2 (2026-11-29)"
# How to re-make a refused MS: the image stage deletes the per-snapshot sets right after the concatenation (unless
# --skip-cleanup), so the MS is made again from setup and peel.
REMAKE = ("re-make it (rerun process_subband's setup and peel stages, then its image stage without --resume_ms: the"
          " image stage deletes the per-snapshot sets right after the concatenation unless --skip-cleanup)")

# --- 2. HELPERS ---
def extract_ant_number(name):
    match = re.search(r'(\d+)', str(name))
    if match: return int(match.group(1))
    return None

def get_ms_id_map(ms_name):
    try:
        t = table(ms_name + "::ANTENNA", ack=False, readonly=True)
        names = t.getcol("NAME")
        t.close()
        id_map = {}
        for row_idx, name in enumerate(names):
            ant_num = extract_ant_number(name)
            if ant_num is not None: id_map[ant_num] = row_idx
        return id_map
    except Exception as e:
        logging.error(f"Failed to load antenna table: {e}")
        return {}

def build_complete_map(ms_id_map):
    """
    Build a DataFrame mapping correlator numbers to hardware info.
    Uses corr_num directly from SYSTEM_CONFIG (verified against wiring spreadsheet)
    rather than inferring it from MS ANTENNA table row indices.
    ms_id_map is still used to verify which antennas are present in the MS.
    """
    if not SYSTEM_CONFIG:
        return pd.DataFrame()
        
    df = pd.DataFrame.from_dict(SYSTEM_CONFIG, orient='index')
    df['ant_num'] = df.index

    # corr_num comes directly from the config now
    # Filter to only antennas that are present in this MS
    ms_ant_nums = set(ms_id_map.keys())
    df = df[df['ant_num'].isin(ms_ant_nums)]
    
    if 'corr_num' not in df.columns:
        # Fallback for old config format without corr_num
        df['corr_num'] = df['ant_num'].map(ms_id_map)
        df = df.dropna(subset=['corr_num'])
        df['corr_num'] = df['corr_num'].astype(int)

    # SNAP board: use from config if available, else compute
    if 'snap' in df.columns:
        df['snap_id_int'] = df['snap']
    else:
        df['snap_id_int'] = (df['corr_num'] // 32) + 1
    df['snap_id'] = df['snap_id_int'].apply(lambda x: f"SNAP-{x:02d}")
    
    df['arx_id'] = df['arx']
    # Support both old ('chan') and new ('pola_chan') field names
    if 'pola_chan' in df.columns:
        df['arx_chan'] = df['pola_chan']
    elif 'chan' in df.columns:
        df['arx_chan'] = df['chan']
    else:
        df['arx_chan'] = 0
    df['display_name'] = df['name']
    return df.set_index('corr_num').sort_index()

def get_antenna_positions(ms_name):
    t = table(ms_name + "::ANTENNA", ack=False, readonly=True)
    pos = t.getcol("POSITION"); t.close()
    return pos

def get_mean_frequency(ms_name):
    t = table(ms_name + "::SPECTRAL_WINDOW", ack=False, readonly=True)
    freqs = t.getcol("CHAN_FREQ"); t.close()
    return np.mean(freqs)

def get_antenna_names(ms_name):
    """The MS's ANTENNA NAME column, one name per antenna row."""
    t = table(ms_name + "::ANTENNA", ack=False, readonly=True)
    try:
        return [str(n) for n in t.getcol("NAME")]
    finally:
        t.close()

C_LIGHT = 299792458.0

def cutoff_length(mean_freq, subband, subband_center_hz, freq_tol_hz, wavelengths):
    """The tests' starting length (m): wavelengths x c / mean_freq, mean_freq being the mean of the MS's CHAN_FREQ (the
    subband's center).  Refused unless mean_freq lies within freq_tol_hz (one channel width) of the subband's center in
    cfg.SUBBAND_FREQ_HZ (hot_baseline_step.step_args gives both): an MS of another subband, or a frequency table that is
    not the subband's, would move the cutoff."""
    mean_freq = float(mean_freq)
    if not (np.isfinite(mean_freq) and abs(mean_freq - subband_center_hz) <= freq_tol_hz):
        raise ValueError(f"the MS's mean channel frequency {mean_freq:.1f} Hz is not within {freq_tol_hz:g} Hz of"
                         f" {subband}'s center {subband_center_hz:.1f} Hz (cfg.SUBBAND_FREQ_HZ): the wrong subband or"
                         " frequency table")
    return float(wavelengths) * C_LIGHT / mean_freq

def get_data_matrix(ms_name, data_col="CORRECTED_DATA", info=None):
    """Per correlation, the antenna x antenna matrices of the mean and the scatter, over the MS rows of each baseline, of
    the channel-mean amplitude of its UNFLAGGED samples, and the number of antennas.

    Flagged samples are left out (cutover row 30: the junk data of already-flagged dead antennas made every live antenna
    look about 26% hot); a baseline with no unflagged sample is NaN, and every statistic over the matrices skips NaN, so it
    changes no other baseline's verdict.  Without flags the matrices are those of the version before (same arithmetic).
    A read error raises: it used to return dummy matrices, so the step ran on nothing without a word.
    info, a dict if given, receives the column read ('column': DATA when data_col is missing, so the fallback is recorded in
    the step's report and list) and the number of unflagged channel-mean values per correlation ('n_values')."""
    t_ant = table(ms_name + "::ANTENNA", ack=False, readonly=True)
    n_ant = t_ant.nrows(); t_ant.close()

    accum_sum = {pol: np.zeros((n_ant, n_ant), dtype=np.float64) for pol in ['XX', 'XY', 'YX', 'YY']}
    accum_sq  = {pol: np.zeros((n_ant, n_ant), dtype=np.float64) for pol in ['XX', 'XY', 'YX', 'YY']}
    accum_cnt = {pol: np.zeros((n_ant, n_ant), dtype=np.int64) for pol in ['XX', 'XY', 'YX', 'YY']}

    t = table(ms_name, ack=False, readonly=True)
    try:
        if data_col not in t.colnames():
            logging.warning(f"Column {data_col} missing, falling back to DATA.")
            data_col = "DATA"
        if info is not None:
            info["column"] = data_col
        chunk_size = 500000
        pol_map = {0:'XX', 1:'XY', 2:'YX', 3:'YY'}

        for start in range(0, t.nrows(), chunk_size):
            end = min(start + chunk_size, t.nrows())
            a1 = t.getcol("ANTENNA1", startrow=start, nrow=end-start)
            a2 = t.getcol("ANTENNA2", startrow=start, nrow=end-start)
            mask = (a1 != a2)
            if not mask.any(): continue
            data = t.getcol(data_col, startrow=start, nrow=end-start)[mask]
            flag = t.getcol("FLAG", startrow=start, nrow=end-start)[mask]
            a1 = a1[mask]; a2 = a2[mask]
            amp = np.abs(data)
            amp[flag] = np.nan                     # flagged samples are left out
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)     # rows with every channel flagged: NaN
                amp_avg = np.nanmean(amp, axis=1)

            for p_idx in range(4):
                pol_name = pol_map[p_idx]; vals = amp_avg[:, p_idx]
                valid = np.isfinite(vals)
                if not valid.any(): continue
                v_a1 = a1[valid]; v_a2 = a2[valid]; v_vals = vals[valid]
                np.add.at(accum_sum[pol_name], (v_a1, v_a2), v_vals)
                np.add.at(accum_sq[pol_name],  (v_a1, v_a2), v_vals**2)
                np.add.at(accum_cnt[pol_name], (v_a1, v_a2), 1)
    finally:
        t.close()
    if info is not None:
        info["n_values"] = {pol: int(accum_cnt[pol].sum()) for pol in accum_cnt}

    mats_mean = {}; mats_std = {}
    for pol in ['XX', 'XY', 'YX', 'YY']:
        cnt = accum_cnt[pol]; s = accum_sum[pol]; ss = accum_sq[pol]
        with np.errstate(invalid='ignore', divide='ignore'):
            mean_mat = s / cnt
            var_mat = (ss / cnt) - (mean_mat ** 2)
            std_mat = np.sqrt(var_mat)
        mean_mat[cnt == 0] = np.nan; std_mat[cnt == 0] = np.nan
        mean_sym = np.copy(mean_mat); std_sym = np.copy(std_mat)
        rows, cols = np.triu_indices(n_ant, k=1)
        mean_sym[cols, rows] = mean_sym[rows, cols]; std_sym[cols, rows] = std_sym[rows, cols]
        mats_mean[pol] = mean_sym; mats_std[pol] = std_sym
    return mats_mean, mats_std, n_ant

def apply_uv_cut(matrix, pos_array, uv_cut_m):
    if uv_cut_m <= 0: return matrix
    dist_mat = np.linalg.norm(pos_array[:, None, :] - pos_array[None, :, :], axis=2)
    matrix[dist_mat < uv_cut_m] = np.nan
    return matrix

def analyze_amp_vs_uv(raw_mean, pos_array, n_ant, *, min_dist_m, sigma_cut, plot_prefix, window_size, evidence=None,
                      local=None):
    """The baselines above the amp-vs-uv envelope, per correlation, over the baselines of at least min_dist_m (m) whose
    antennas are not dead (shorter ones are not tested), sorted by length (a stable sort: equal lengths keep their order
    in the upper triangle): the envelope is the centered rolling median of window_size baselines plus sigma_cut x
    MAD_TO_SD x the same rolling median of each baseline's absolute deviation from its own rolling median (pandas'
    centered window: window_size // 2 baselines before a baseline and the rest after it, so at the two ends of the
    length order it holds only those inside the sort, down to 50 and 51 baselines for 100; at least 10).  A correlation
    with fewer than window_size testable baselines is refused (RuntimeError), not skipped, and so is one with a robust
    SD of 0 at a tested baseline (more than half of the baselines in its centered window equal their own local
    medians), where the envelope would be the local median itself; the error names the correlation and the lengths.
    `evidence` (a dict, optional) receives per listed baseline (lo, hi) its largest amplitude over the envelope:
    (ratio, pol, amplitude, envelope, local median).  `local` (a dict, optional) receives per correlation (local median,
    envelope) as n_ant x n_ant matrices (upper triangle; NaN where the baseline was not tested).  Keyword-only, so that
    a call of the version before (mean_freq fourth) fails loudly."""
    uv_dist_mat = np.linalg.norm(pos_array[:, None, :] - pos_array[None, :, :], axis=2)
    mask = np.triu(np.ones((n_ant, n_ant), dtype=bool), k=1)
    mad_to_sd = hot_baseline_step.MAD_TO_SD
    
    dead_antennas = set()
    check_pol = 'XX' if 'XX' in raw_mean else list(raw_mean.keys())[0]
    valid_amps_all = raw_mean[check_pol][np.isfinite(raw_mean[check_pol])]
    if len(valid_amps_all) > 0:
        global_median = np.nanmedian(valid_amps_all)
        ant_means = np.nanmedian(raw_mean[check_pol], axis=1)
        dead_threshold = 0.20 * global_median
        dead_indices = np.where(ant_means < dead_threshold)[0]
        for idx in dead_indices: dead_antennas.add(idx)

    uv_dists = uv_dist_mat[mask]; rows, cols = np.where(mask)
    local_bad_baselines = set()
    fig, axes = plt.subplots(2, 2, figsize=(18, 12)); axes = axes.flatten()
    pols = ['XX', 'XY', 'YX', 'YY']
    
    for i, pol in enumerate(pols):
        ax = axes[i]; amps = raw_mean[pol][mask]
        valid_mask = np.isfinite(amps)
        curr_dists = uv_dists[valid_mask]; curr_amps = amps[valid_mask]
        curr_rows = rows[valid_mask]; curr_cols = cols[valid_mask]
        
        is_dead_row = np.isin(curr_rows, list(dead_antennas))
        is_dead_col = np.isin(curr_cols, list(dead_antennas))
        is_weak_baseline = (is_dead_row | is_dead_col)
        is_short_baseline = (curr_dists < min_dist_m)
        is_ignored = (is_weak_baseline | is_short_baseline)

        fit_dists = curr_dists[~is_ignored]; fit_amps = curr_amps[~is_ignored]
        ignored_dists = curr_dists[is_ignored]; ignored_amps = curr_amps[is_ignored]

        if len(fit_amps) < window_size:
            plt.close(fig)
            raise RuntimeError(f"amplitude test, {pol}: {len(fit_amps)} testable baselines (finite, from {min_dist_m:.2f} m,"
                               f" no dead antenna), fewer than its window of {window_size}: refused, not skipped")

        sort_idx = np.argsort(fit_dists, kind="stable")
        s_dists = fit_dists[sort_idx]; s_amps = fit_amps[sort_idx]
        df_roll = pd.DataFrame({'amp': s_amps})
        roll_med = df_roll['amp'].rolling(window=window_size, center=True, min_periods=10).median().bfill().ffill()
        abs_diff = (df_roll['amp'] - roll_med).abs()
        roll_mad = abs_diff.rolling(window=window_size, center=True, min_periods=10).median().bfill().ffill()
        zero = roll_mad.values == 0
        if zero.any():
            plt.close(fig)
            raise RuntimeError(f"amplitude test, {pol}: the robust SD is 0 at {int(zero.sum())} of {len(s_amps)} tested"
                               f" baselines, {s_dists[zero].min():.2f} to {s_dists[zero].max():.2f} m long (more than"
                               f" half of the baselines in each one's centered window of {window_size} equal their own"
                               " local medians), so the envelope there would be the local median itself: refused, not"
                               " decided")
        envelope_sorted = roll_med.values + (sigma_cut * mad_to_sd * roll_mad.values)

        bad_mask_sorted = (s_amps > envelope_sorted)
        bad_fit_indices_sorted = np.where(bad_mask_sorted)[0]
        bad_indices_in_fit = sort_idx[bad_fit_indices_sorted]
        all_indices = np.arange(len(curr_dists))
        fit_indices_in_full = all_indices[~is_ignored]
        bad_indices_full = fit_indices_in_full[bad_indices_in_fit]
        
        bad_u = curr_rows[bad_indices_full]; bad_v = curr_cols[bad_indices_full]
        for u, v in zip(bad_u, bad_v): local_bad_baselines.add(tuple(sorted((u, v))))
        env_fit = np.empty(len(fit_amps)); env_fit[sort_idx] = envelope_sorted     # the envelope at each fitted baseline
        med_fit = np.empty(len(fit_amps)); med_fit[sort_idx] = roll_med.values     # and the local median
        if evidence is not None:
            for k, u, v in zip(bad_indices_in_fit, bad_u, bad_v):
                key = tuple(sorted((int(u), int(v))))
                e = (float(fit_amps[k]) / float(env_fit[k]) if env_fit[k] > 0 else float("inf"), pol,
                     float(fit_amps[k]), float(env_fit[k]), float(med_fit[k]))
                if key not in evidence or e[0] > evidence[key][0]:
                    evidence[key] = e
        if local is not None:
            med_m = np.full((n_ant, n_ant), np.nan); env_m = np.full((n_ant, n_ant), np.nan)
            fr, fc = curr_rows[~is_ignored], curr_cols[~is_ignored]
            med_m[fr, fc] = med_fit; env_m[fr, fc] = env_fit
            local[pol] = (med_m, env_m)

        if len(ignored_dists) > 0:
            plot_idx_w = np.arange(len(ignored_dists))
            if len(plot_idx_w) > 20000: plot_idx_w = np.random.choice(plot_idx_w, 20000, replace=False)
            ax.scatter(ignored_dists[plot_idx_w], ignored_amps[plot_idx_w], c='lightgrey', s=1, alpha=0.5)

        plot_idx = np.arange(len(fit_dists))
        if len(plot_idx) > 40000: plot_idx = np.random.choice(plot_idx, 40000, replace=False)
        ax.scatter(fit_dists[plot_idx], fit_amps[plot_idx], c='royalblue', s=1, alpha=0.5)
        ax.plot(s_dists, envelope_sorted, color='lime', lw=2)
        if len(bad_indices_full) > 0:
            ax.scatter(curr_dists[bad_indices_full], curr_amps[bad_indices_full], c='red', s=10, marker='x')
        ax.set_title(f"Pol {pol}"); ax.set_xlabel("Baseline Length (m)"); ax.set_ylabel("Amplitude")

    plt.tight_layout(); plt.savefig(f"{plot_prefix}.png", dpi=150); plt.close()
    return list(local_bad_baselines)

def length_local_z(combined_matrix, dist_m, window):
    """The heat map's length-local statistics: over the finite upper-triangle entries sorted by length (stable sort), the
    centered rolling median of `window` entries (pandas' centered window: window // 2 entries before an entry and the
    rest after it, so at the two ends of the length order it holds only those inside the sort, down to 50 and 51 entries
    for 100; at least 10, else filled from the nearest computed value) and the same rolling median of each entry's
    absolute deviation from its own rolling median (the MAD); z = (value - median) / (MAD_TO_SD x MAD).  The
    arithmetic of the 55-record study's rule L (peel chat, scripts/hot_xyyx_multinight_summary_20261129.py, rules()).
    Returns the n x n matrices (median, MAD, z), NaN outside the tested upper triangle (z is not finite where the MAD
    is 0, which identify_bad_components refuses)."""
    n = combined_matrix.shape[0]
    med_m, mad_m, z_m = (np.full((n, n), np.nan) for _ in range(3))
    iu = np.triu_indices(n, k=1)
    val = combined_matrix[iu]; d = dist_m[iu]
    idx = np.where(np.isfinite(val))[0]
    if len(idx) == 0:
        return med_m, mad_m, z_m
    order = idx[np.argsort(d[idx], kind="stable")]
    s = pd.Series(val[order])
    med = s.rolling(window=window, center=True, min_periods=10).median().bfill().ffill()
    mad = (s - med).abs().rolling(window=window, center=True, min_periods=10).median().bfill().ffill()
    z = ((s - med) / (hot_baseline_step.MAD_TO_SD * mad)).values
    rows, cols = iu[0][order], iu[1][order]
    med_m[rows, cols] = med.values; mad_m[rows, cols] = mad.values; z_m[rows, cols] = z
    return med_m, mad_m, z_m

def identify_bad_components(combined_matrix, dist_m, n_ant, extra_bad_baselines, sigma_cut, threshold_percent, window,
                            short=None, evidence=None):
    """The hot baselines of the heat map and the bad antennas.  A baseline is hot when its value is more than sigma_cut
    robust standard deviations above the median of the `window` baselines nearest in length (length_local_z: z >
    sigma_cut, as in the study); NaN entries are not tested and change no other verdict.
    An antenna is bad when more than (n_ant - 1) x threshold_percent of its baselines are hot or in extra_bad_baselines
    (the amplitude test's list), leaving out those marked in `short` (an n x n bool matrix, optional).  Fewer than
    `window` finite upper-triangle entries are refused (RuntimeError): the length-local threshold needs `window` of
    them.  So is a MAD of 0 at a tested baseline (more than half of the baselines in its centered window equal their
    own local medians), where the threshold would be the local median itself (the study's arithmetic listed nothing
    there); the error names the lengths.  `evidence` (a dict, optional) receives the local median, MAD, threshold
    (median + sigma_cut x MAD_TO_SD x MAD) and z as n x n matrices, the listed-baseline count per antenna and the count
    an antenna must exceed."""
    mask_tri = np.triu(np.ones_like(combined_matrix, dtype=bool), k=1)
    n_tested = int(np.isfinite(combined_matrix[mask_tri]).sum())
    if n_tested < window:
        raise RuntimeError(f"heat map: {n_tested} testable baselines (finite, from the cutoff, not listed by the amplitude"
                           f" test), fewer than its window of {window}: refused, not skipped")
    med_m, mad_m, z_m = length_local_z(combined_matrix, dist_m, window)
    zero = mask_tri & (mad_m == 0)
    if zero.any():
        raise RuntimeError(f"heat map, (XY+YX)/2: the robust SD is 0 at {int(zero.sum())} of {n_tested} tested baselines,"
                           f" {dist_m[zero].min():.2f} to {dist_m[zero].max():.2f} m long (more than half of the"
                           f" baselines in each one's centered window of {window} equal their own local medians), so"
                           " the threshold there would be the local median itself: refused, not decided")
    with np.errstate(invalid='ignore'):
        hot = np.isfinite(z_m) & (z_m > sigma_cut)
    rows, cols = np.where(hot & mask_tri)
    heatmap_bad_baselines = list(zip(rows, cols))
    all_bad_baselines_set = set(heatmap_bad_baselines)
    if extra_bad_baselines:
        for b in extra_bad_baselines: all_bad_baselines_set.add(b)

    all_bad_baselines = list(all_bad_baselines_set)
    ant_counts = {}
    for r, c in all_bad_baselines:
        if short is not None and short[r, c]:
            continue
        ant_counts[r] = ant_counts.get(r, 0) + 1; ant_counts[c] = ant_counts.get(c, 0) + 1

    bad_antennas = set()
    # the denominator is every other antenna (n_ant - 1), whatever the length or the flags of the baselines: a baseline left
    # out of the count (shorter than the cutoff, or with no unflagged sample) stays in it, so the rule errs toward not
    # flagging an antenna
    threshold_count = (n_ant - 1) * threshold_percent
    for ant, count in ant_counts.items():
        if count > threshold_count: bad_antennas.add(ant)

    lines = [f"\n[HOT BASELINE REPORT]", f"  Listed by the tests (heat map and amplitude test): {len(all_bad_baselines)}"]
    if evidence is not None:
        evidence.update(local_median=med_m, local_mad=mad_m,
                        local_threshold=med_m + sigma_cut * hot_baseline_step.MAD_TO_SD * mad_m, z=z_m,
                        antenna_counts={int(a): n for a, n in ant_counts.items()},
                        antenna_threshold_count=float(threshold_count))
    return heatmap_bad_baselines, bad_antennas, lines

def apply_flags_to_ms(ms_name, bad_antennas, bad_baselines):
    """Flag every row of the bad antennas and of the bad baselines (both correlations' samples, all channels).  An error
    raises: it used to be printed and the step went on as if the flags were written."""
    print(f"--> Applying Flags to {ms_name}...")
    t = table(ms_name, readonly=False)
    try:
        nrows = t.nrows()
        bad_pair_set = {tuple(sorted((u, v))) for u, v in bad_baselines if u not in bad_antennas and v not in bad_antennas}
        chunk_size = 1000000 
        for start in range(0, nrows, chunk_size):
            end = min(start + chunk_size, nrows)
            c_a1 = t.getcol("ANTENNA1", startrow=start, nrow=end-start)
            c_a2 = t.getcol("ANTENNA2", startrow=start, nrow=end-start)
            c_mask = np.zeros(end-start, dtype=bool)
            if bad_antennas:
                c_mask |= (np.isin(c_a1, list(bad_antennas)) | np.isin(c_a2, list(bad_antennas)))
            if bad_pair_set:
                N = 100000  # supports up to 100k antennas (was 10000)
                bad_encoded = {u*N + v for u, v in bad_pair_set}
                c_min = np.minimum(c_a1, c_a2); c_max = np.maximum(c_a1, c_a2)
                encoded_chunk = c_min * N + c_max
                c_mask |= np.isin(encoded_chunk, list(bad_encoded))
            if c_mask.any():
                flags = t.getcol("FLAG", startrow=start, nrow=end-start)
                flags[c_mask, :, :] = True
                t.putcol("FLAG", flags, startrow=start, nrow=end-start)
    finally:
        t.close()


STEP_RECORD_KEYWORD = "HOT_BASELINE_FLAGS"


def read_step_record(ms_name):
    """The step's record in the MS's main table, or None: keyword HOT_BASELINE_FLAGS, a short string that starts
    "state=pending" from just before the flags are written and "state=done" once they and the list are complete (with the
    step version, UTC, the rule (_step_rule: the values that decide the flags), the flagged counts, the list's path and
    its sha256).  A concat MS made afresh carries none:
    process_subband's image stage without --resume_ms rebuilds it in the same work dir, next to the earlier list in QA/."""
    t = table(ms_name, ack=False, readonly=True)
    try:
        return str(t.getkeyword(STEP_RECORD_KEYWORD)) if STEP_RECORD_KEYWORD in t.keywordnames() else None
    finally:
        t.close()


def data_column_to_read(ms_name, data_col):
    """The column the step reads: data_col, or DATA when the MS has no data_col (get_data_matrix's fallback), from the
    main table's column names only, so that the MS's record names the column read before any data are read."""
    t = table(ms_name, ack=False, readonly=True)
    try:
        names = t.colnames()
    finally:
        t.close()
    if data_col in names:
        return data_col
    logging.warning(f"Column {data_col} missing, falling back to DATA.")
    return "DATA"


def _step_rule(args_obj, data_column, mean_freq, cut_m):
    """The values that decide which flags the step writes, as one short string for the MS's record: a done record made
    by another step version or with other values is refused (the MS holds another rule's flags).  data_column is the
    column read (data_column_to_read), not the one asked for; mean_freq (Hz) the frequency that sets the cutoff (the mean
    of the MS's CHAN_FREQ: the subband's center) and cut_m the cutoff in meters; the known-bad list by its version and
    the sha256 of its file."""
    a = args_obj
    vals = (("data_column", data_column), ("subband", a.subband),
            ("cutoff_wavelengths", float(a.min_baseline_wavelengths)), ("cutoff_frequency", "center_mean_chan_freq"),
            ("cutoff_frequency_hz", f"{float(mean_freq):.1f}"), ("cutoff_m", f"{float(cut_m):.4f}"),
            ("local_window", int(a.local_window)), ("heatmap_sigma", float(a.sigma)),
            ("mad_to_sd", float(hot_baseline_step.MAD_TO_SD)), ("uv_test", int(bool(a.run_uv))),
            ("uv_sigma", float(a.uv_sigma)), ("bad_antenna_threshold", float(a.threshold)),
            ("antenna_flags", int(bool(a.apply_antenna_flags))), ("baseline_flags", int(bool(a.apply_baseline_flags))),
            ("known_bad_version", a.known_bad.list_version), ("known_bad_sha256", a.known_bad.sha256))
    return ",".join(f"{k}:{v:g}" if isinstance(v, float) else f"{k}:{v}" for k, v in vals)


def _record_fields(record):
    """A record's "key=value; ..." fields as a dict."""
    return dict(f.partition("=")[::2] for f in record.split("; "))


def write_step_record(ms_name, value):
    """Write the step's record into the MS's main table (see read_step_record)."""
    t = table(ms_name, ack=False, readonly=False)
    try:
        t.putkeyword(STEP_RECORD_KEYWORD, value)
    finally:
        t.close()


HOT_BASELINE_CSV_COLUMNS = ["kind", "ant1", "ant2", "name1", "name2", "length_m", "length_wavelengths", "tests",
                            "heatmap_value", "heatmap_local_median", "heatmap_threshold", "uv_pol", "uv_amp",
                            "uv_local_median", "uv_envelope", "known_bad_reason", "hot_baselines", "antenna_threshold_count",
                            "flagged", "note", "ms", "data_column", "step_version", "subband", "cutoff_wavelengths",
                            "cutoff_frequency_hz", "cutoff_m", "local_window", "heatmap_sigma", "uv_sigma",
                            "bad_antenna_threshold", "known_bad_version", "known_bad_sha256"]
# The QA file of every cross baseline's test values (<stem>_hot_baseline_tests.csv.gz): with the local median and the
# threshold of each test, so that a reviewer can recompute every verdict (value > threshold; blank = not tested).
TESTS_CSV_COLUMNS = (["ant1", "ant2", "length_m", "heatmap_value", "heatmap_local_median", "heatmap_threshold"]
                     + [f"uv_{p}_{q}" for p in ("XX", "XY", "YX", "YY") for q in ("amp", "local_median", "threshold")]
                     + ["listed_by", "flagged"])


def write_tests_csv(path, n_ant, dist_m, diag, hm_ev, uv_amp, uv_local, listed_by, flagged, flagged_antennas):
    """The QA file of every cross baseline (TESTS_CSV_COLUMNS), gzip-compressed and written atomically: its length (full
    precision, so that sorting the file by it gives the tests' own order), the
    heat-map value with its local median and threshold, per correlation the amplitude-test value with its local median
    and threshold (blank where not tested), the tests and list that listed it, and whether the step flags it (as a
    listed baseline, or through a bad antenna)."""
    def f(x):
        return "" if not np.isfinite(x) else f"{x:.9g}"
    med, thr = hm_ev.get("local_median"), hm_ev.get("local_threshold")
    tmp = f"{path}.tmp"
    with gzip.open(tmp, "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(TESTS_CSV_COLUMNS)
        for i in range(n_ant):
            for j in range(i + 1, n_ant):
                row = [i, j, repr(float(dist_m[i, j])), f(diag[i, j]),
                       f(med[i, j]) if med is not None else "", f(thr[i, j]) if thr is not None else ""]
                for p in ("XX", "XY", "YX", "YY"):
                    lm = uv_local.get(p)
                    if lm is None or not np.isfinite(lm[0][i, j]):
                        row += ["", "", ""]
                    else:
                        row += [f(uv_amp[p][i, j]), f(lm[0][i, j]), f(lm[1][i, j])]
                fl = (i, j) in flagged or i in flagged_antennas or j in flagged_antennas
                row += [listed_by.get((i, j), ""), "true" if fl else "false"]
                w.writerow(row)
    os.replace(tmp, path)


def write_hot_baseline_csv(path, rows):
    """The step's list: one row per listed baseline (kind=baseline) and per bad antenna (kind=antenna), with the evidence,
    whether the step flagged it and why not, and the provenance (MS, step version, thresholds).  Written atomically."""
    tmp = f"{path}.tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HOT_BASELINE_CSV_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in HOT_BASELINE_CSV_COLUMNS})
    os.replace(tmp, path)

def plot_heatmap(matrix, title, filename, vmin=None, vmax=None, grid_lines=None, axis_ticks=None, axis_labels=None):
    plt.figure(figsize=(14, 12)) 
    cmap = plt.cm.inferno.copy(); cmap.set_bad('lightgrey')
    plot_data = matrix.copy(); mask = np.triu(np.ones_like(plot_data, dtype=bool), k=0); plot_data[mask] = np.nan
    
    if vmin is None:
        valid = plot_data[np.isfinite(plot_data)]
        if len(valid) > 0:
            med = np.nanmedian(valid); mad = np.nanmedian(np.abs(valid - med))
            vmin = med - 5*1.4826*mad; vmax = med + 5*1.4826*mad
            if vmin <= 0: vmin = med / 100.0
    try: norm = colors.LogNorm(vmin=vmin, vmax=vmax); im = plt.imshow(plot_data, origin='lower', cmap=cmap, norm=norm, interpolation='nearest')
    except Exception: im = plt.imshow(plot_data, origin='lower', cmap=cmap)
    
    if grid_lines:
        for l in grid_lines:
            plt.axhline(l, color='white', linestyle='--', alpha=0.5)
            plt.axvline(l, color='white', linestyle='--', alpha=0.5)
    if axis_ticks is not None:
        plt.xticks(axis_ticks, axis_labels, rotation=90, fontsize=8); plt.yticks(axis_ticks, axis_labels, fontsize=8)
    plt.colorbar(im); plt.title(title); plt.tight_layout(); plt.savefig(filename, dpi=150); plt.close()

def plot_diagnosis_figure(matrix, bad_antennas, bad_baselines, filename, uv_baselines=None):
    plot_data = matrix.copy(); mask = np.triu(np.ones_like(plot_data, dtype=bool), k=0); plot_data[mask] = np.nan
    valid = plot_data[np.isfinite(plot_data)]
    if len(valid) > 0:
        med = np.nanmedian(valid); mad = np.nanmedian(np.abs(valid - med))
        vmin = med - 5*1.4826*mad; vmax = med + 5*1.4826*mad
        if vmin <= 0: vmin = 1e-4
    else: vmin, vmax = 1e-4, 1.0
    cmap = plt.cm.inferno.copy(); cmap.set_bad('lightgrey'); norm = colors.LogNorm(vmin=vmin, vmax=vmax)
    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    for i, ax in enumerate(axes):
        ax.imshow(plot_data, origin='lower', cmap=cmap, norm=norm, interpolation='nearest')
        if i == 1:
            if uv_baselines:
                uv_mask = np.zeros_like(plot_data, dtype=bool)
                for u, v in uv_baselines: uv_mask[max(u,v), min(u,v)] = True
                m_over = np.zeros((*plot_data.shape, 4)); m_over[uv_mask] = [1,0,1,1]; ax.imshow(m_over, origin='lower')
            bl_mask = np.zeros_like(plot_data, dtype=bool)
            for u, v in bad_baselines: bl_mask[max(u,v), min(u,v)] = True
            c_over = np.zeros((*plot_data.shape, 4)); c_over[bl_mask] = [0,1,1,1]; ax.imshow(c_over, origin='lower')
            ant_mask = np.zeros_like(plot_data, dtype=bool)
            if bad_antennas:
                b = list(bad_antennas); ant_mask[b, :] = True; ant_mask[:, b] = True
            ant_mask[mask] = False
            l_over = np.zeros((*plot_data.shape, 4)); l_over[ant_mask] = [0.2,1,0.2,1]; ax.imshow(l_over, origin='lower')
    plt.tight_layout(); plt.savefig(filename, dpi=150); plt.close()

def _output_stem(ms_basename):
    """A run never overwrites an earlier run's list or report.  When this directory already holds an earlier run's list or
    report (<ms>_hot_baselines.csv or <ms>_hot_component_report.txt; every run that writes anything writes its report
    first, before its intended list <ms>_hot_baselines.pending.csv), this run's outputs go under <ms>.run<k> (k = 2, 3,
    ...: the first free) and the earlier ones are kept.  Whether the step runs again on an MS is decided by the MS's own
    record (read_step_record), not here.  Returns (stem, k or None)."""
    def taken(stem):
        return any(os.path.exists(f"{stem}{end}") for end in ("_hot_baselines.csv", "_hot_component_report.txt"))
    if not taken(ms_basename):
        return ms_basename, None
    k = 2
    while taken(f"{ms_basename}.run{k}"):
        k += 1
    return f"{ms_basename}.run{k}", k


def _utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _append_to_report(report_path, line):
    """Add a line to this run's report before an error is raised; a failure to write it does not hide that error."""
    try:
        with open(report_path, "a") as f:
            f.write(f"  {line}\n")
    except OSError as e:
        logging.error(f"could not add to {report_path}: {e}")


_RULED_ARGS = (("min_baseline_wavelengths", "MIN_BASELINE_WAVELENGTHS"), ("local_window", "LOCAL_WINDOW"),
               ("sigma", "LOCAL_SIGMA"))


def run_diagnostics(args_obj, logger):
    """The step on one MS: the matrices of its unflagged samples, the amplitude-vs-length test and the heat map (both from
    the cutoff, min_baseline_wavelengths at the subband's center, with length-local thresholds), the known-bad list, the
    report and the QA file of every baseline's test values (<stem>_hot_baseline_tests.csv.gz), then the list as the
    intended flags (<stem>_hot_baselines.pending.csv), the MS's record set to pending, the flags, the list under its name
    (<stem>_hot_baselines.csv) and the record set to done (read_step_record), then the plots.  The MS's own record decides a
    rerun, before any output: an MS whose record is done, made by this step version and rule, is not measured again
    (process_subband --resume_ms: measured again, it would leave the step's own flags out of its statistics and flag more
    each time), and the run writes only a short report saying so; an MS whose record is done but made by another version or
    rule (the MS holds another rule's flags), or pending (a run stopped between the start of its flags and its done record,
    so the MS may hold part of them), is refused: REMAKE says how.  A failure while flagging or plotting is added to
    the report and raises.  Refused before any output: a missing
    argument of step_args; a min_baseline_wavelengths, local_window or sigma other than the ruled one when any flag is
    written; an MS whose mean channel frequency is not its subband's (cutoff_length); a known-bad antenna the MS does not
    have (hot_baseline_step.known_bad_rows); an MS with a correlation that has no unflagged cross-correlation sample.
    Refused before the report, the QA file, the list, the record and any flag: either test with fewer testable
    baselines than the window, or with a robust SD of 0 at a tested baseline (with the amplitude test on, a heat-map
    refusal comes after the amplitude test's plot, <stem>_diagnosis_amp_vs_uv.png, which a rerun overwrites)."""
    logger.info("Starting Hot Baseline Analysis...")
    a = args_obj
    for k in ("min_baseline_wavelengths", "local_window", "sigma", "subband", "subband_center_hz", "freq_tol_hz",
              "known_bad"):
        if getattr(a, k, None) is None:
            raise ValueError(f"{k} is required (hot_baseline_step.step_args gives it)")
    min_wl, window, sigma = float(a.min_baseline_wavelengths), int(a.local_window), float(a.sigma)
    apply_a, apply_b = bool(a.apply_antenna_flags), bool(a.apply_baseline_flags)
    if apply_a or apply_b:
        for arg, name in _RULED_ARGS:
            val, ruled = float(getattr(a, arg)), float(getattr(hot_baseline_step, name))
            if val != ruled:
                raise ValueError(f"{arg} {val:g} is not the ruled {ruled:g} (hot_baseline_step.{name},"
                                 f" {hot_baseline_step.RULED['hot_baseline_step.' + name]}); another value is allowed"
                                 " only when no flag is written")
    ms_basename = os.path.basename(os.path.normpath(a.ms))
    ms_path = os.path.abspath(a.ms)
    mean_freq = get_mean_frequency(a.ms)
    cut_m = cutoff_length(mean_freq, a.subband, a.subband_center_hz, a.freq_tol_hz, min_wl)
    names = get_antenna_names(a.ms)
    known = hot_baseline_step.known_bad_rows(a.known_bad, names)
    stem, k = _output_stem(ms_basename)
    report_path = f"{stem}_hot_component_report.txt"
    # the MS's own record decides a rerun, not an earlier list in this folder (the image stage re-makes the MS beside it)
    col = data_column_to_read(a.ms, a.col)
    rule = _step_rule(a, col, mean_freq, cut_m)
    held = read_step_record(a.ms)
    if held is not None:
        rec = _record_fields(held)
        same = rec.get("step_version") == STEP_VERSION and rec.get("rule") == rule
        skip = rec.get("state") == "done" and same
        if skip:
            note = (f"not rerun: this MS already holds the hot-baseline step's flags, made by this version and rule"
                    f" ({held}); measured again, it would leave them out of its statistics and flag more")
        elif rec.get("state") == "done":
            note = (f"REFUSED: this MS holds flags made by {held}; this run is step_version={STEP_VERSION}; rule={rule};"
                    f" {REMAKE}")
        else:
            note = (f"REFUSED: this MS's hot-baseline record is not done ({held}): a run stopped while writing its flags,"
                    f" so the MS may hold part of them; {REMAKE}")
        with open(report_path, "w") as f:
            f.write("\n".join(["[HOT BASELINE REPORT]", f"  {note}", f"  MS: {ms_path}",
                               f"  Step version: {STEP_VERSION}"]) + "\n")
        if not skip:
            raise RuntimeError(f"{ms_path}: {note}")
        logger.warning(f"Hot-baseline step: {note} (report {report_path})")
        return
    ms_id_map = get_ms_id_map(a.ms)
    df_map = build_complete_map(ms_id_map)
    pos = get_antenna_positions(a.ms)
    rerun = ""
    if k:
        rerun = (f"run {k} in this folder: the earlier runs' outputs here are kept; this MS carries no record of the"
                 " step's flags (a concat made afresh, or an earlier run that stopped before writing any)")
        logger.warning(f"Hot-baseline step: {rerun}; this run's outputs are {stem}_*")

    info = {}
    raw_mean, raw_std, n_ant = get_data_matrix(a.ms, col, info=info)
    col_read = info.get("column", col)
    empty = [p for p in ('XX', 'XY', 'YX', 'YY') if not np.isfinite(raw_mean[p]).any()]
    if empty:
        raise RuntimeError(f"{ms_path}: no unflagged cross-correlation sample in {col_read} {'/'.join(empty)}: the"
                           " hot-baseline step has nothing to measure")
    has_data = np.zeros((n_ant, n_ant), bool)
    for p in raw_mean:
        has_data |= np.isfinite(raw_mean[p])
    uv_amp = {p: raw_mean[p].copy() for p in raw_mean}          # the amplitude test's values, for the QA file
    lam = C_LIGHT / float(mean_freq)
    dist_m = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)

    uv_bad = []
    uv_ev, uv_local = {}, {}
    if a.run_uv:
        uv_bad = analyze_amp_vs_uv(raw_mean, pos, n_ant, min_dist_m=cut_m, sigma_cut=a.uv_sigma,
                                   plot_prefix=f"{stem}_diagnosis_amp_vs_uv", window_size=window, evidence=uv_ev,
                                   local=uv_local)
        for u, v in uv_bad:
            for pol in raw_mean: raw_mean[pol][u, v] = np.nan; raw_mean[pol][v, u] = np.nan
    for pol in raw_mean: raw_mean[pol] = apply_uv_cut(raw_mean[pol], pos, cut_m)   # the heat map from the cutoff too

    diag_matrix = (raw_mean['XY'] + raw_mean['YX']) / 2.0
    # both tests start at the cutoff, so no test lists a shorter baseline; `short` keeps the whole-antenna count to the
    # tests' baselines from the cutoff (Gregg 2026-11-29) whatever is passed in
    short = dist_m < cut_m
    hm_ev = {}
    hm_bad, bad_ants, report = identify_bad_components(diag_matrix, dist_m, n_ant, uv_bad, sigma, a.threshold, window,
                                                       short=short, evidence=hm_ev)
    hm_set = {tuple(sorted((int(u), int(v)))) for u, v in hm_bad}
    uv_set = {tuple(sorted((int(u), int(v)))) for u, v in uv_bad}
    tested = sorted(hm_set | uv_set)
    if any(short[p] for p in tested):
        raise RuntimeError(f"{ms_path}: a test listed a baseline shorter than the cutoff ({cut_m:.2f} m): a bug")
    kb_set = set(known)
    listed = sorted(set(tested) | kb_set)
    bad_set = {int(x) for x in bad_ants}
    kb = a.known_bad
    report += [f"  Cutoff: {min_wl:g} wavelengths = {cut_m:.2f} m at {mean_freq / 1e6:.6f} MHz (the mean of the MS's"
               f" CHAN_FREQ, the subband's center; {a.subband} center in cfg.SUBBAND_FREQ_HZ {a.subband_center_hz / 1e6:.6f}"
               " MHz): both tests start there",
               f"  Thresholds: the median and MAD of the {window} baselines nearest in length; heat map of (XY+YX)/2 above"
               f" median + {sigma:g} x {hot_baseline_step.MAD_TO_SD:g} x MAD, amplitude test above median + {a.uv_sigma:g}"
               f" x {hot_baseline_step.MAD_TO_SD:g} x MAD",
               f"  Known-bad baselines: {len(kb_set)} (list version {kb.list_version}, {kb.ruling}, sha256 {kb.sha256},"
               f" {kb.path}), {sum(1 for p in kb_set if not has_data[p])} of them with no unflagged sample before this"
               f" step, {len(kb_set & set(tested))} also listed by a test",
               f"  Bad antennas: {sorted(bad_set)}", f"  Data column read: {col_read}",
               f"  Antenna rule: more than {hm_ev.get('antenna_threshold_count', float('nan')):g} of its baselines listed"
               f" by the tests ((antennas - 1) x {a.threshold:g}; every other antenna is in the denominator; the"
               " known-bad list does not count)",
               "  Unflagged channel-mean values read: " + ", ".join(f"{q} {v}" for q, v in info.get("n_values", {}).items()),
               f"  MS: {ms_path}", f"  Step version: {STEP_VERSION}"] + ([f"  {rerun}"] if rerun else [])
    with open(report_path, "w") as f: f.write("\n".join(report) + "\n")

    ants_to_flag = bad_ants if apply_a else set()
    base_to_flag = listed if apply_b else []
    listed_by = {p: "+".join(n for n, st in (("heatmap", hm_set), ("uv", uv_set), ("known_bad", kb_set)) if p in st)
                 for p in listed}
    write_tests_csv(f"{stem}_hot_baseline_tests.csv.gz", n_ant, dist_m, diag_matrix, hm_ev, uv_amp, uv_local, listed_by,
                    set(base_to_flag), {int(x) for x in ants_to_flag})

    # one row per listed baseline and per bad antenna (in the work dir's QA/, next to the report)
    prov = dict(ms=ms_path, data_column=col_read, step_version=STEP_VERSION, subband=a.subband,
                cutoff_wavelengths=f"{min_wl:g}", cutoff_frequency_hz=f"{float(mean_freq):.1f}", cutoff_m=f"{cut_m:.4f}",
                local_window=window, heatmap_sigma=f"{sigma:g}", uv_sigma=a.uv_sigma, bad_antenna_threshold=a.threshold,
                known_bad_version=kb.list_version, known_bad_sha256=kb.sha256)

    def with_rerun(note):
        return "; ".join(x for x in (note, rerun) if x)

    def num(m, p):
        return f"{m[p]:.6g}" if m is not None and np.isfinite(m[p]) else ""

    rows = []
    for p in listed:
        ev = uv_ev.get(p)
        by_ant = [x for x in p if x in bad_set] if apply_a else []      # a bad antenna's flags cover every baseline of it
        ants = " and ".join(str(x) for x in by_ant)
        if apply_b:
            note = f"also flagged through bad antenna {ants}" if by_ant else ""
        elif by_ant:
            note = f"flagged: bad antenna {ants} (no baseline flag: baseline flags not applied)"
        else:
            note = "not flagged: baseline flags not applied"
        if p in kb_set and not has_data[p]:
            note = "; ".join(x for x in (note, "no unflagged sample before this step") if x)
        rows.append(dict(kind="baseline", ant1=p[0], ant2=p[1], name1=names[p[0]], name2=names[p[1]],
                         length_m=f"{dist_m[p]:.2f}", length_wavelengths=f"{dist_m[p] / lam:.3f}", tests=listed_by[p],
                         heatmap_value=num(diag_matrix, p), heatmap_local_median=num(hm_ev.get("local_median"), p),
                         heatmap_threshold=num(hm_ev.get("local_threshold"), p),
                         uv_pol=ev[1] if ev else "", uv_amp=f"{ev[2]:.6g}" if ev else "",
                         uv_local_median=f"{ev[4]:.6g}" if ev else "", uv_envelope=f"{ev[3]:.6g}" if ev else "",
                         known_bad_reason=known[p].reason if p in known else "",
                         flagged=str(bool(apply_b or by_ant)).lower(), note=with_rerun(note), **prov))
    for x in sorted(bad_set):
        notes = [] if apply_a else ["not flagged: antenna flags not applied"]
        rows.append(dict(kind="antenna", ant1=x, name1=names[x], hot_baselines=hm_ev.get('antenna_counts', {}).get(x, ""),
                         antenna_threshold_count=f"{hm_ev.get('antenna_threshold_count', float('nan')):.6g}",
                         flagged=str(apply_a).lower(), note=with_rerun("; ".join(notes)), **prov))

    # the list as the intended flags, the record pending, the flags, the list under its name, the record done, then the
    # plots: a failure while flagging leaves the intended list and a pending record (a rerun on this MS is refused); a
    # plotting error leaves the flags, the list and the done record
    pending, final = f"{stem}_hot_baselines.pending.csv", f"{stem}_hot_baselines.csv"
    write_hot_baseline_csv(pending, rows)
    if apply_a or apply_b:
        counts = (f"rule={rule}; baselines={len(base_to_flag)}; known_bad={len(kb_set) if apply_b else 0};"
                  f" antennas={len(ants_to_flag)}; list={os.path.abspath(final)}")
        try:
            write_step_record(a.ms, f"state=pending; step_version={STEP_VERSION}; utc={_utc_now()}; {counts}")
        except Exception as e:
            why = f"FAILED to write the MS's record before the flags ({type(e).__name__}: {e}); no flag was written"
            _append_to_report(report_path, why)
            raise RuntimeError(f"{ms_path}: {why}") from e
        try:
            if ants_to_flag or base_to_flag:
                apply_flags_to_ms(a.ms, ants_to_flag, base_to_flag)
            with open(pending, "rb") as f:
                sha = hashlib.sha256(f.read()).hexdigest()
            os.replace(pending, final)
            write_step_record(a.ms, f"state=done; step_version={STEP_VERSION}; utc={_utc_now()}; {counts};"
                                    f" sha256={sha}")
        except Exception as e:
            why = (f"FAILED while writing the flags ({type(e).__name__}: {e}): the MS may hold part of them, and a rerun"
                   f" on it is refused (its record is not done); {REMAKE}; the intended list is"
                   f" {pending if os.path.exists(pending) else final}")
            _append_to_report(report_path, why)
            raise RuntimeError(f"{ms_path}: {why}") from e
    else:
        os.replace(pending, final)

    try:
        _write_plots(stem, diag_matrix, bad_ants, hm_bad, uv_bad, raw_mean, raw_std, n_ant, df_map)
    except Exception as e:
        why = (f"FAILED in the plots ({type(e).__name__}: {e}), after the flags, the list ({os.path.abspath(final)}) and the"
               " MS's record were written")
        _append_to_report(report_path, why)
        raise RuntimeError(f"{ms_path}: {why}") from e


def _write_plots(stem, diag_matrix, bad_ants, hm_bad, uv_bad, raw_mean, raw_std, n_ant, df_map):
    """The step's diagnostic plots (after the flags and the list)."""
    plot_diagnosis_figure(diag_matrix, bad_ants, hm_bad, f"{stem}_diagnosis_heatmap.png", uv_baselines=uv_bad)
    for pol in ['XX', 'XY', 'YX', 'YY']:
        plot_heatmap(raw_mean[pol], f"Raw Mean {pol}", f"{stem}_heatmap_raw_mean_{pol}.png")
        plot_heatmap(raw_std[pol],  f"Raw Std {pol}",  f"{stem}_heatmap_raw_std_{pol}.png")

    # ARX Ordered Plots
    valid_indices = [i for i in range(n_ant) if i in df_map.index]
    df_sub = df_map.loc[valid_indices].sort_values(by=['arx_id', 'arx_chan'])
    arx_order = df_sub.index.values
    arx_ids = df_sub['arx_id'].values
    arx_bounds = []
    for i in range(len(arx_ids)-1):
        if arx_ids[i] != arx_ids[i+1]: arx_bounds.append(i + 0.5)

    for pol in ['XX', 'XY', 'YX', 'YY']:
        mat = raw_mean[pol]; mat_re = mat[np.ix_(arx_order, arx_order)]
        plot_heatmap(mat_re, f"ARX Ordered {pol}", f"{stem}_heatmap_arx_{pol}.png", grid_lines=arx_bounds)


if __name__ == "__main__":
    P = getattr(config, 'HOT_BASELINE_PARAMS', {})

    parser = argparse.ArgumentParser(
        description="Hot-baseline / bad-antenna diagnostics for a single MS, by the step's rule (hot_baseline_step). "
                    "Writes plots and a report to --out_dir. Does NOT modify the "
                    "MS unless --apply-antenna-flags or --apply-baseline-flags is "
                    "passed.")
    parser.add_argument("ms", help="Path to the MS to analyze")
    parser.add_argument("--subband", required=True,
                        help="The MS's subband label (a key of cfg.SUBBAND_FREQ_HZ, e.g. 50MHz): its center frequency is"
                             " checked against the MS's")
    parser.add_argument("--col", default="CORRECTED_DATA",
                        help="Data column to read (default: CORRECTED_DATA; "
                             "falls back to DATA if missing)")
    parser.add_argument("--out-dir", dest="out_dir", default=None,
                        help="Output directory for plots/report "
                             "(default: ./hot_baseline_<ms_basename>/)")
    parser.add_argument("--no-uv", action="store_true",
                        help="Skip the amp-vs-UV analysis")
    parser.add_argument("--uv-sigma", type=float,
                        default=P.get('uv_sigma', 7.0),
                        help="Sigma threshold for amp-vs-UV outlier detection")
    parser.add_argument("--local-window", type=int, default=hot_baseline_step.LOCAL_WINDOW,
                        help="Both tests' length-local window (default: the ruled hot_baseline_step.LOCAL_WINDOW)")
    parser.add_argument("--sigma", type=float, default=hot_baseline_step.LOCAL_SIGMA,
                        help="Heat-map threshold in robust standard deviations (default: the ruled"
                             " hot_baseline_step.LOCAL_SIGMA)")
    parser.add_argument("--min-baseline-wavelengths", type=float, default=hot_baseline_step.MIN_BASELINE_WAVELENGTHS,
                        help="Both tests and their flags start at this length in wavelengths (default: the ruled"
                             " hot_baseline_step.MIN_BASELINE_WAVELENGTHS)")
    parser.add_argument("--threshold", type=float,
                        default=P.get('bad_antenna_threshold', 0.25),
                        help="Fraction of an antenna's baselines that must be "
                             "hot for the antenna itself to be marked bad")
    parser.add_argument("--apply-antenna-flags", action="store_true",
                        help="Write the FLAG column for antennas marked bad. "
                             "DESTRUCTIVE — modifies the MS in place.")
    parser.add_argument("--apply-baseline-flags", action="store_true",
                        help="Write the FLAG column for hot baselines and the known-bad list. "
                             "DESTRUCTIVE — modifies the MS in place.")
    cli_args = parser.parse_args()

    if not os.path.isdir(cli_args.ms):
        print(f"MS not found: {cli_args.ms}", file=sys.stderr)
        sys.exit(1)
    from exopipe.common import phase2_config as cfg     # exact frequencies (band labels are nominal)
    if cli_args.subband not in cfg.SUBBAND_FREQ_HZ:
        print(f"--subband {cli_args.subband!r} is not one of cfg.SUBBAND_FREQ_HZ", file=sys.stderr)
        sys.exit(1)

    ms_abs = os.path.abspath(cli_args.ms)
    ms_base = os.path.basename(os.path.normpath(ms_abs))
    if ms_base.endswith('.ms'):
        ms_base = ms_base[:-3]
    out_dir = cli_args.out_dir or os.path.abspath(f"hot_baseline_{ms_base}")
    os.makedirs(out_dir, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - [HOT] - %(levelname)s - %(message)s')
    logger = logging.getLogger('hot_baseline')

    class _Args:
        pass
    a = _Args()
    a.ms = ms_abs
    a.col = cli_args.col
    a.subband = cli_args.subband
    a.subband_center_hz = float(cfg.SUBBAND_FREQ_HZ[cli_args.subband]['center'])
    a.freq_tol_hz = float(cfg.CHANNEL_BW_HZ)
    a.run_uv = not cli_args.no_uv
    a.run_heatmap = True
    a.local_window = cli_args.local_window
    a.uv_sigma = cli_args.uv_sigma
    a.sigma = cli_args.sigma
    a.min_baseline_wavelengths = cli_args.min_baseline_wavelengths
    a.threshold = cli_args.threshold
    a.apply_antenna_flags = cli_args.apply_antenna_flags
    a.apply_baseline_flags = cli_args.apply_baseline_flags
    a.known_bad = hot_baseline_step.load_known_bad()

    cwd = os.getcwd()
    os.chdir(out_dir)
    try:
        run_diagnostics(a, logger)
        logger.info(f"Outputs written to: {out_dir}")
    finally:
        os.chdir(cwd)
