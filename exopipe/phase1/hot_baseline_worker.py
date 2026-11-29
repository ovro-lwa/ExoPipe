import argparse
import csv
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
from exopipe.phase1 import hot_baseline_step  # the ruled floor MIN_FLAG_BASELINE_M and its RULED ledger ID

# --- 1. CONFIGURATION ---
# Loaded from pipeline_config.py
SYSTEM_CONFIG = getattr(config, 'SYSTEM_CONFIG', {})

if not SYSTEM_CONFIG:
    print("WARNING: SYSTEM_CONFIG not found in pipeline_config.py. Mapping will fail.")

# The step's version, in its list file: 2 = flagged samples left out (cutover row 30), no flag on a listed baseline shorter
# than hot_baseline_step.MIN_FLAG_BASELINE_M, the list written (<ms>_hot_baselines.csv), errors raise (peel port item 3,
# Gregg 2026-11-27, ledger PEEL-CHANGES-APPROVED-GREGG-20261127).
STEP_VERSION = "hot_baselines 2.4 (2026-11-29)"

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

def analyze_amp_vs_uv(raw_mean, pos_array, n_ant, mean_freq=None, sigma_cut=5.0, plot_prefix="amp_vs_uv", window_size=100,
                      evidence=None):
    """The baselines above the amp-vs-uv envelope.  `evidence` (a dict, optional) receives per listed baseline (lo, hi)
    its largest amplitude over the envelope: (ratio, pol, amplitude, envelope)."""
    uv_dist_mat = np.linalg.norm(pos_array[:, None, :] - pos_array[None, :, :], axis=2)
    mask = np.triu(np.ones((n_ant, n_ant), dtype=bool), k=1)
    min_dist_m = 0.0
    if mean_freq:
        c = 299792458.0; lam = c / mean_freq; min_dist_m = 4.0 * lam
    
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
            ax.text(0.5, 0.5, "Insufficient Data", ha='center'); continue

        sort_idx = np.argsort(fit_dists)
        s_dists = fit_dists[sort_idx]; s_amps = fit_amps[sort_idx]
        df_roll = pd.DataFrame({'amp': s_amps})
        roll_med = df_roll['amp'].rolling(window=window_size, center=True, min_periods=10).median().bfill().ffill()
        abs_diff = (df_roll['amp'] - roll_med).abs()
        roll_mad = abs_diff.rolling(window=window_size, center=True, min_periods=10).median().bfill().ffill()
        envelope_sorted = roll_med.values + (sigma_cut * 1.4826 * roll_mad.values)

        bad_mask_sorted = (s_amps > envelope_sorted)
        bad_fit_indices_sorted = np.where(bad_mask_sorted)[0]
        bad_indices_in_fit = sort_idx[bad_fit_indices_sorted]
        all_indices = np.arange(len(curr_dists))
        fit_indices_in_full = all_indices[~is_ignored]
        bad_indices_full = fit_indices_in_full[bad_indices_in_fit]
        
        bad_u = curr_rows[bad_indices_full]; bad_v = curr_cols[bad_indices_full]
        for u, v in zip(bad_u, bad_v): local_bad_baselines.add(tuple(sorted((u, v))))
        if evidence is not None:
            env_fit = np.empty(len(fit_amps)); env_fit[sort_idx] = envelope_sorted     # the envelope at each fitted baseline
            for k, u, v in zip(bad_indices_in_fit, bad_u, bad_v):
                key = tuple(sorted((int(u), int(v))))
                e = (float(fit_amps[k]) / float(env_fit[k]) if env_fit[k] > 0 else float("inf"), pol,
                     float(fit_amps[k]), float(env_fit[k]))
                if key not in evidence or e[0] > evidence[key][0]:
                    evidence[key] = e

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

def identify_bad_components(combined_matrix, df_map, n_ant, extra_bad_baselines=None, sigma_cut=5.0, threshold_percent=0.10,
                            short=None, evidence=None):
    """The hot baselines of the heatmap (median + sigma_cut MADs over the finite entries; NaN entries are never hot and
    change no other verdict) and the bad antennas (more than threshold_percent of its baselines hot).  `short` (an n x n
    bool matrix, optional): baselines that do not count toward an antenna's verdict (shorter than min_flag_baseline_m: their
    excess is sky, not the antenna).  `evidence` (a dict, optional) receives the heatmap threshold, the hot-baseline count
    per antenna and the count an antenna must exceed."""
    detect_mat = combined_matrix.copy()
    mask_tri = np.triu(np.ones_like(detect_mat, dtype=bool), k=1)
    valid_data = detect_mat[mask_tri & np.isfinite(detect_mat)]
    if len(valid_data) == 0: return [], set(), ["No valid data."]
    
    med = np.nanmedian(valid_data)
    mad = np.nanmedian(np.abs(valid_data - med))
    threshold = med + sigma_cut * 1.4826 * mad
    
    rows, cols = np.where((detect_mat > threshold) & mask_tri)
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
    # out of the count (shorter than the flag floor, or with no unflagged sample) stays in it, so the rule errs toward not
    # flagging an antenna
    threshold_count = (n_ant - 1) * threshold_percent
    for ant, count in ant_counts.items():
        if count > threshold_count: bad_antennas.add(ant)

    lines = [f"\n[HOT BASELINE REPORT]", f"  Total: {len(all_bad_baselines)}"]
    if evidence is not None:
        evidence.update(heatmap_threshold=float(threshold), antenna_counts={int(a): n for a, n in ant_counts.items()},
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


def _step_rule(args_obj, data_column):
    """The values that decide which flags the step writes, as one short string for the MS's record: a done record made
    by another step version or with other values is refused (the MS holds another rule's flags).  data_column is the
    column read (data_column_to_read), not the one asked for."""
    a = args_obj
    vals = (("data_column", data_column), ("min_flag_baseline_m", float(a.min_flag_baseline_m)), ("uv_cut_m", float(a.uv_cut)),
            ("uv_cut_lambda", float(a.uv_cut_lambda)), ("heatmap_sigma", float(a.sigma)), ("uv_test", int(bool(a.run_uv))),
            ("uv_sigma", float(a.uv_sigma)), ("uv_window", int(getattr(a, 'uv_window_size', 100))),
            ("bad_antenna_threshold", float(a.threshold)), ("antenna_flags", int(bool(a.apply_antenna_flags))),
            ("baseline_flags", int(bool(a.apply_baseline_flags))))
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


HOT_BASELINE_CSV_COLUMNS = ["kind", "ant1", "ant2", "length_m", "tests", "heatmap_value", "heatmap_threshold", "uv_pol",
                            "uv_amp", "uv_envelope", "hot_baselines", "antenna_threshold_count", "flagged", "note", "ms",
                            "data_column", "step_version", "uv_sigma", "heatmap_sigma", "bad_antenna_threshold", "uv_cut_lambda",
                            "min_flag_baseline_m"]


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


def run_diagnostics(args_obj, logger):
    """The step on one MS: the matrices of its unflagged samples, the amplitude-vs-length test and the heat map, the
    report, then the list as the intended flags (<stem>_hot_baselines.pending.csv), the MS's record set to pending, the
    flags, the list under its name (<stem>_hot_baselines.csv) and the record set to done (read_step_record), then the
    plots.  The MS's own record decides a rerun, before any output: an MS whose record is done, made by this step version
    and rule, is not measured again (process_subband --resume_ms: measured again, it would leave the step's own flags out
    of its statistics and flag more each time), and the run writes only a short report saying so; an MS whose record is
    done but made by another version or rule (the MS holds another rule's flags), or pending (a run stopped between the
    start of its flags and its done record, so the MS may hold part of them), is refused: re-make it (the image stage
    without --resume_ms concatenates it afresh).  A failure while flagging or plotting is added to the report and raises.
    Refused also: no min_flag_baseline_m; a min_flag_baseline_m other than the ruled
    hot_baseline_step.MIN_FLAG_BASELINE_M when any flag is written; an MS with a correlation that has no unflagged
    cross-correlation sample."""
    logger.info("Starting Hot Baseline Analysis...")
    if getattr(args_obj, 'min_flag_baseline_m', None) is None:
        raise ValueError("min_flag_baseline_m is required (hot_baseline_step.MIN_FLAG_BASELINE_M)")
    min_m = float(args_obj.min_flag_baseline_m)
    apply_a, apply_b = bool(args_obj.apply_antenna_flags), bool(args_obj.apply_baseline_flags)
    ruled = float(hot_baseline_step.MIN_FLAG_BASELINE_M)
    if (apply_a or apply_b) and min_m != ruled:
        ruling = hot_baseline_step.RULED['hot_baseline_step.MIN_FLAG_BASELINE_M']
        raise ValueError(f"min_flag_baseline_m {min_m:g} m is not the ruled {ruled:g} m ({ruling}); another value is"
                         " allowed only when no flag is written")
    ms_basename = os.path.basename(os.path.normpath(args_obj.ms))
    ms_path = os.path.abspath(args_obj.ms)
    stem, k = _output_stem(ms_basename)
    report_path = f"{stem}_hot_component_report.txt"
    # the MS's own record decides a rerun, not an earlier list in this folder (the image stage re-makes the MS beside it)
    col = data_column_to_read(args_obj.ms, args_obj.col)
    rule = _step_rule(args_obj, col)
    held = read_step_record(args_obj.ms)
    if held is not None:
        rec = _record_fields(held)
        same = rec.get("step_version") == STEP_VERSION and rec.get("rule") == rule
        skip = rec.get("state") == "done" and same
        if skip:
            note = (f"not rerun: this MS already holds the hot-baseline step's flags, made by this version and rule"
                    f" ({held}); measured again, it would leave them out of its statistics and flag more")
        elif rec.get("state") == "done":
            note = (f"REFUSED: this MS holds flags made by {held}; this run is step_version={STEP_VERSION}; rule={rule};"
                    " re-make it (process_subband's image stage without --resume_ms concatenates it afresh)")
        else:
            note = (f"REFUSED: this MS's hot-baseline record is not done ({held}): a run stopped while writing its flags,"
                    " so the MS may hold part of them; re-make it (process_subband's image stage without --resume_ms"
                    " concatenates it afresh)")
        with open(report_path, "w") as f:
            f.write("\n".join(["[HOT BASELINE REPORT]", f"  {note}", f"  MS: {ms_path}",
                               f"  Step version: {STEP_VERSION}"]) + "\n")
        if not skip:
            raise RuntimeError(f"{ms_path}: {note}")
        logger.warning(f"Hot-baseline step: {note} (report {report_path})")
        return
    ms_id_map = get_ms_id_map(args_obj.ms)
    df_map = build_complete_map(ms_id_map)
    pos = get_antenna_positions(args_obj.ms)
    mean_freq = get_mean_frequency(args_obj.ms)
    rerun = ""
    if k:
        rerun = (f"run {k} in this folder: the earlier runs' outputs here are kept; this MS carries no record of the"
                 " step's flags (a concat made afresh, or an earlier run that stopped before writing any)")
        logger.warning(f"Hot-baseline step: {rerun}; this run's outputs are {stem}_*")

    info = {}
    raw_mean, raw_std, n_ant = get_data_matrix(args_obj.ms, col, info=info)
    col_read = info.get("column", col)
    empty = [p for p in ('XX', 'XY', 'YX', 'YY') if not np.isfinite(raw_mean[p]).any()]
    if empty:
        raise RuntimeError(f"{ms_path}: no unflagged cross-correlation sample in {col_read} {'/'.join(empty)}: the"
                           " hot-baseline step has nothing to measure")

    uv_bad = []
    uv_ev = {}
    if args_obj.run_uv:
        uv_window = getattr(args_obj, 'uv_window_size', 100)
        uv_bad = analyze_amp_vs_uv(raw_mean, pos, n_ant, mean_freq, args_obj.uv_sigma,
                                    f"{stem}_diagnosis_amp_vs_uv",
                                    window_size=uv_window, evidence=uv_ev)
        for u, v in uv_bad:
            for pol in raw_mean: raw_mean[pol][u, v] = np.nan; raw_mean[pol][v, u] = np.nan

    cut_meters = args_obj.uv_cut
    if args_obj.uv_cut_lambda > 0 and mean_freq:
        lam = 299792458.0 / mean_freq; cut_meters = max(cut_meters, args_obj.uv_cut_lambda * lam)
    if cut_meters > 0:
        for pol in raw_mean: raw_mean[pol] = apply_uv_cut(raw_mean[pol], pos, cut_meters)

    diag_matrix = (raw_mean['XY'] + raw_mean['YX']) / 2.0
    # no flag on a listed baseline shorter than min_flag_baseline_m (its excess is sky, not coupling; Gregg 2026-11-15):
    # it stays in the list and does not count toward its antennas' verdicts; a bad antenna's flags still cover it, and the
    # list says so
    dist_m = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    short = dist_m < min_m
    hm_ev = {}
    hm_bad, bad_ants, report = identify_bad_components(diag_matrix, df_map, n_ant, uv_bad, args_obj.sigma, args_obj.threshold,
                                                       short=short, evidence=hm_ev)
    listed = sorted({tuple(sorted((int(u), int(v)))) for u, v in list(hm_bad) + list(uv_bad)})
    bad_set = {int(a) for a in bad_ants}
    report += [f"  Listed baselines shorter than {min_m:g} m (not flagged): {sum(1 for p in listed if short[p])}",
               f"  Bad antennas: {sorted(bad_set)}", f"  Data column read: {col_read}",
               f"  Antenna rule: more than {hm_ev.get('antenna_threshold_count', float('nan')):g} listed baselines of"
               f" at least {min_m:g} m ((antennas - 1) x {args_obj.threshold:g}; every other antenna is in the denominator)",
               "  Unflagged channel-mean values read: " + ", ".join(f"{q} {v}" for q, v in info.get("n_values", {}).items()),
               f"  MS: {ms_path}", f"  Step version: {STEP_VERSION}"] + ([f"  {rerun}"] if rerun else [])
    with open(report_path, "w") as f: f.write("\n".join(report) + "\n")

    # one row per listed baseline and per bad antenna (in the work dir's QA/, next to the report)
    prov = dict(ms=ms_path, data_column=col_read, step_version=STEP_VERSION, uv_sigma=args_obj.uv_sigma,
                heatmap_sigma=args_obj.sigma, bad_antenna_threshold=args_obj.threshold, uv_cut_lambda=args_obj.uv_cut_lambda,
                min_flag_baseline_m=min_m)
    hm_set = {tuple(sorted((int(u), int(v)))) for u, v in hm_bad}
    uv_set = {tuple(sorted((int(u), int(v)))) for u, v in uv_bad}

    def with_rerun(note):
        return "; ".join(x for x in (note, rerun) if x)

    rows = []
    for p in listed:
        ev = uv_ev.get(p)
        by_base = apply_b and not short[p]
        by_ant = [a for a in p if a in bad_set] if apply_a else []      # a bad antenna's flags cover every baseline of it
        ants = " and ".join(str(a) for a in by_ant)
        why_not = f"shorter than {min_m:g} m" if short[p] else "baseline flags not applied"
        if by_base:
            note = f"also flagged through bad antenna {ants}" if by_ant else ""
        elif by_ant:
            note = f"flagged: bad antenna {ants} (no baseline flag: {why_not})"
        else:
            note = f"not flagged: {why_not}"
        rows.append(dict(kind="baseline", ant1=p[0], ant2=p[1], length_m=f"{dist_m[p]:.2f}",
                         tests="+".join(n for n, s in (("heatmap", hm_set), ("uv", uv_set)) if p in s),
                         heatmap_value=f"{diag_matrix[p]:.6g}" if p in hm_set else "",
                         heatmap_threshold=f"{hm_ev.get('heatmap_threshold', float('nan')):.6g}",
                         uv_pol=ev[1] if ev else "", uv_amp=f"{ev[2]:.6g}" if ev else "",
                         uv_envelope=f"{ev[3]:.6g}" if ev else "", flagged=str(bool(by_base or by_ant)).lower(),
                         note=with_rerun(note), **prov))
    for a in sorted(bad_set):
        n_short = sum(1 for p in listed if short[p] and a in p)
        notes = [] if apply_a else ["not flagged: antenna flags not applied"]
        if n_short:
            notes.append(f"hot_baselines leaves out {n_short} listed baseline{'s' if n_short > 1 else ''}"
                         f" shorter than {min_m:g} m")
        rows.append(dict(kind="antenna", ant1=a, hot_baselines=hm_ev.get('antenna_counts', {}).get(a, ""),
                         antenna_threshold_count=f"{hm_ev.get('antenna_threshold_count', float('nan')):.6g}",
                         flagged=str(apply_a).lower(), note=with_rerun("; ".join(notes)), **prov))

    # the list as the intended flags, the record pending, the flags, the list under its name, the record done, then the
    # plots: a failure while flagging leaves the intended list and a pending record (a rerun on this MS is refused); a
    # plotting error leaves the flags, the list and the done record
    pending, final = f"{stem}_hot_baselines.pending.csv", f"{stem}_hot_baselines.csv"
    write_hot_baseline_csv(pending, rows)
    ants_to_flag = bad_ants if apply_a else set()
    base_to_flag = [p for p in listed if not short[p]] if apply_b else []
    if apply_a or apply_b:
        counts = (f"rule={rule}; baselines={len(base_to_flag)}; antennas={len(ants_to_flag)};"
                  f" list={os.path.abspath(final)}")
        try:
            write_step_record(args_obj.ms, f"state=pending; step_version={STEP_VERSION}; utc={_utc_now()}; {counts}")
        except Exception as e:
            why = f"FAILED to write the MS's record before the flags ({type(e).__name__}: {e}); no flag was written"
            _append_to_report(report_path, why)
            raise RuntimeError(f"{ms_path}: {why}") from e
        try:
            if ants_to_flag or base_to_flag:
                apply_flags_to_ms(args_obj.ms, ants_to_flag, base_to_flag)
            with open(pending, "rb") as f:
                sha = hashlib.sha256(f.read()).hexdigest()
            os.replace(pending, final)
            write_step_record(args_obj.ms, f"state=done; step_version={STEP_VERSION}; utc={_utc_now()}; {counts};"
                                           f" sha256={sha}")
        except Exception as e:
            why = (f"FAILED while writing the flags ({type(e).__name__}: {e}): the MS may hold part of them, and a rerun"
                   " on it is refused (its record is not done); re-make it (the image stage without --resume_ms"
                   f" concatenates it afresh); the intended list is {pending if os.path.exists(pending) else final}")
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
        description="Hot-baseline / bad-antenna diagnostics for a single MS. "
                    "Writes plots and a report to --out_dir. Does NOT modify the "
                    "MS unless --apply-antenna-flags or --apply-baseline-flags is "
                    "passed.")
    parser.add_argument("ms", help="Path to the MS to analyze")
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
    parser.add_argument("--uv-window", type=int,
                        default=P.get('uv_window_size', 100),
                        help="Rolling window size for the amp-vs-UV envelope")
    parser.add_argument("--uv-cut", type=float, default=0.0,
                        help="Hard UV cut in meters (0 = disabled)")
    parser.add_argument("--uv-cut-lambda", type=float,
                        default=P.get('uv_cut_lambda', 0.0),
                        help="UV cut in wavelengths (the larger of this and "
                             "--uv-cut wins)")
    parser.add_argument("--sigma", type=float,
                        default=P.get('heatmap_sigma', 5.0),
                        help="Sigma threshold for heatmap hot-baseline detection")
    parser.add_argument("--threshold", type=float,
                        default=P.get('bad_antenna_threshold', 0.25),
                        help="Fraction of an antenna's baselines that must be "
                             "hot for the antenna itself to be marked bad")
    parser.add_argument("--min-flag-baseline-m", type=float,
                        default=hot_baseline_step.MIN_FLAG_BASELINE_M,
                        help="Listed baselines shorter than this (m) are not flagged (default: the ruled "
                             "hot_baseline_step.MIN_FLAG_BASELINE_M); another value is refused when flags are written")
    parser.add_argument("--apply-antenna-flags", action="store_true",
                        help="Write the FLAG column for antennas marked bad. "
                             "DESTRUCTIVE — modifies the MS in place.")
    parser.add_argument("--apply-baseline-flags", action="store_true",
                        help="Write the FLAG column for hot baselines. "
                             "DESTRUCTIVE — modifies the MS in place.")
    cli_args = parser.parse_args()

    if not os.path.isdir(cli_args.ms):
        print(f"MS not found: {cli_args.ms}", file=sys.stderr)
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
    a.run_uv = not cli_args.no_uv
    a.run_heatmap = True
    a.uv_window_size = cli_args.uv_window
    a.uv_sigma = cli_args.uv_sigma
    a.uv_cut = cli_args.uv_cut
    a.uv_cut_lambda = cli_args.uv_cut_lambda
    a.sigma = cli_args.sigma
    a.threshold = cli_args.threshold
    a.apply_antenna_flags = cli_args.apply_antenna_flags
    a.apply_baseline_flags = cli_args.apply_baseline_flags
    a.min_flag_baseline_m = cli_args.min_flag_baseline_m

    cwd = os.getcwd()
    os.chdir(out_dir)
    try:
        run_diagnostics(a, logger)
        logger.info(f"Outputs written to: {out_dir}")
    finally:
        os.chdir(cwd)
