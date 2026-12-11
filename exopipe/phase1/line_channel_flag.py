"""Line-channel flags: the channels that hold a listed narrow line are flagged before the bad-antenna flags, the calibration
and the peel (requirement of Gregg 2026-12-09, ledger REQ-20261209-V2-PRE-PEEL-LINE-CHANNEL-FLAG-STEP: "We have a more
informed line list for flagging - all multiples of 4 MHz and any other repeat offenders."; resolution ruled 2026-12-11,
R-GREGG-20261211-LINE-FLAGS-NEW-24KHZ-ARCHIVE-COARSE-RFI-SURVEY-CADENCE-PEEL: "Approved. For new data, flag on 24 kHz data;
for archival data, flag the coarse channels.").  Kept free of heavy imports so that it is tested without casacore
(tests/test_line_channel_flag.py).

THE LIST.  One pinned, versioned data file in line_channels/ (LIST_FILE, checked against LIST_SHA256; a missing or changed
file REFUSES the subband), written by the peel chat, which keeps it (cadence and the rule a line must meet to enter:
CUTOVER_READINESS.md, 2026-12-11).  Its rows with in_flag_list == "yes" are flagged; each names one raw channel of the
correlator (subband, channel_0_to_191, channel_center_MHz).  No channel number is written in code.

THE CORRELATOR'S CHANNEL AXIS.  Raw channel g (0-3071 over the 16 subbands; subband i holds 192 i .. 192 i + 191) is centered
at (560 + g) x RAW_CHANNEL_HZ, RAW_CHANNEL_HZ = 196 MHz / 8192 = 23,925.78125 Hz (the MS CHAN_FREQ of raw sets; ledger
UPDATE-20261210-V2-CFG-SUBBAND-FREQ-SURVEY-STOP-AND-ORDER).  The archived night-time sets are averaged over 4 raw channels
from each subband's first (chanbin 4): coarse channel m of subband i holds raw 192 i + 4 m .. + 3, centered at
(560 + 192 i + 4 m + 1.5) x RAW_CHANNEL_HZ, width 95,703.125 Hz (read 2026-12-11 on 20261114_022023_50MHz_averaged.ms:
48 channels, every center on that grid exactly).

THE STEP.  A set's channels are read from its own SPECTRAL_WINDOW (CHAN_FREQ, CHAN_WIDTH): one spectral window, every width
an integer number n of raw channels to within WIDTH_TOLERANCE_HZ (n = 1 for new data at 24 kHz, n = 4 for the archive),
every channel's first raw channel an integer to within GRID_TOLERANCE_HZ.  A set off that grid REFUSES the subband (the list cannot be placed on it).
Every channel holding at least one listed raw channel is flagged in all rows and correlations: FLAG becomes the old flags OR
the line mask; DATA is not changed.  At 24 kHz that is the listed channel itself; on an archived set it is the coarse channel
that holds it (31 of the 768 coarse channels with the 2026-12-11 list; 28 with the 2026-12-09 list).

THE RECORD.  Each set's result (list file, its sha256, the resolution, the flagged channel indices, the raw channels they
hold) goes into the subband's staging record (process_subband.stage_and_calibrate, field 'line_flags')."""
import csv
import hashlib
import os

import numpy as np

from exopipe.common.exclusions import SubbandRefusal     # a refusal here refuses the subband (process_subband records it)

STEP = "line_channel_flag"
LIST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "line_channels")
LIST_FILE = "line_channel_flag_list_20261211.csv"     # the peel chat's list of 2026-12-11 (38 raw channels flagged: the
                                                      # 35 of 2026-12-09 + raw 82, 91, 117 of 50 MHz, Gregg "Agreed.")
LIST_SHA256 = "2fcb9d64d954868dc532fdce50c293390446235e42574dead1381de852374264"
RAW_CHANNEL_HZ = 196e6 / 8192          # 23,925.78125 Hz, one raw correlator channel
RAW_CHANNEL_OFFSET = 560               # raw channel g is centered at (RAW_CHANNEL_OFFSET + g) x RAW_CHANNEL_HZ
RAW_CHANNELS_PER_SUBBAND = 192
N_SUBBANDS = 16
GRID_TOLERANCE_HZ = 6e3                # a channel more than this off the raw grid is refused (the requirement's 6 kHz)
WIDTH_TOLERANCE_HZ = 1.0               # a width must be a whole number of raw channels (MS CHAN_WIDTH is exact: 95,703.125 Hz)
LIST_CENTER_TOLERANCE_HZ = 100.0       # the list's channel_center_MHz has 4 decimals (50 Hz rounding)
FLAG_CHUNK_ROWS = 100000               # rows per read of FLAG


LIST_COLUMNS = ("subband", "channel_0_to_191", "channel_center_MHz", "in_flag_list")   # the columns the step reads


def subband_label(i):
    """The band label of subband i (0-15): its lower edge in MHz, rounded ("13MHz" ... "82MHz")."""
    return f"{round((RAW_CHANNEL_OFFSET + RAW_CHANNELS_PER_SUBBAND * i) * RAW_CHANNEL_HZ / 1e6)}MHz"


def load_list(list_dir=LIST_DIR, list_file=LIST_FILE, sha256=LIST_SHA256):
    """(sorted global raw channels to flag, the file's path, its sha256).  REFUSES a missing file, a file whose sha256 is not
    the pinned one, a file without the columns the step reads, and any row whose in_flag_list is not "yes" or "no", whose
    numbers do not parse, whose channel_center_MHz is not on the raw grid, or whose channel_0_to_191 or subband label
    disagrees with it."""
    path = os.path.join(list_dir, list_file)
    if not os.path.isfile(path):
        raise SubbandRefusal(f"line-channel list {path} is missing", step=STEP)
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    if digest != sha256:
        raise SubbandRefusal(f"line-channel list {path} has sha256 {digest}, not the pinned {sha256}", step=STEP)
    channels = set()
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in LIST_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise SubbandRefusal(f"line-channel list {path} has no column {', '.join(missing)}", step=STEP)
        for n, row in enumerate(reader, start=2):
            what = f"line-channel list {os.path.basename(path)} line {n} ({row['subband']} {row['channel_0_to_191']})"
            if row["in_flag_list"] not in ("yes", "no"):
                raise SubbandRefusal(f"{what}: in_flag_list is {row['in_flag_list']!r}, not yes or no", step=STEP)
            if row["in_flag_list"] != "yes":
                continue
            try:
                hz, k = float(row["channel_center_MHz"]) * 1e6, int(row["channel_0_to_191"])
            except (TypeError, ValueError):
                raise SubbandRefusal(f"{what}: channel_center_MHz or channel_0_to_191 is not a number", step=STEP) from None
            g = int(round(hz / RAW_CHANNEL_HZ - RAW_CHANNEL_OFFSET)) if np.isfinite(hz) else -1
            if not np.isfinite(hz) or abs((RAW_CHANNEL_OFFSET + g) * RAW_CHANNEL_HZ - hz) > LIST_CENTER_TOLERANCE_HZ:
                raise SubbandRefusal(f"{what}: center {hz} Hz is not on the raw channel grid", step=STEP)
            if not 0 <= g < N_SUBBANDS * RAW_CHANNELS_PER_SUBBAND or g % RAW_CHANNELS_PER_SUBBAND != k:
                raise SubbandRefusal(f"{what}: center {hz} Hz is raw channel {g}, not channel {k} of a subband", step=STEP)
            if subband_label(g // RAW_CHANNELS_PER_SUBBAND) != row["subband"]:
                raise SubbandRefusal(f"{what}: center {hz} Hz is in {subband_label(g // RAW_CHANNELS_PER_SUBBAND)}, not "
                                     f"{row['subband']}", step=STEP)
            channels.add(g)
    return sorted(channels), path, digest


def raw_extent(chan_freq, chan_width, tolerance_hz=GRID_TOLERANCE_HZ):
    """Per channel, (first raw channel, number of raw channels) from CHAN_FREQ and CHAN_WIDTH (Hz, one spectral window; an
    ascending or descending axis).  REFUSES a frequency or width that is not finite, a width that is not an integer number
    n of raw channels, a channel whose first raw channel is off the grid, and a channel not averaged from a multiple of n
    raw channels after its subband's first (as the archive's chanbin-4 sets are) or that straddles two subbands."""
    f = np.asarray(chan_freq, dtype=float).ravel()
    w = np.abs(np.asarray(chan_width, dtype=float).ravel())
    if f.size == 0 or f.shape != w.shape:
        raise SubbandRefusal(f"line-channel flag: {f.size} channel frequencies and {w.size} widths", step=STEP)
    if not (np.isfinite(f).all() and np.isfinite(w).all()):
        raise SubbandRefusal("line-channel flag: a channel frequency or width is not a finite number", step=STEP)
    n = np.round(w / RAW_CHANNEL_HZ)
    if (n < 1).any() or (np.abs(n * RAW_CHANNEL_HZ - w) > WIDTH_TOLERANCE_HZ).any():
        raise SubbandRefusal(f"line-channel flag: channel widths {sorted(set(w.tolist()))[:4]} Hz are not whole raw channels"
                             f" of {RAW_CHANNEL_HZ} Hz", step=STEP)
    first = f / RAW_CHANNEL_HZ - RAW_CHANNEL_OFFSET - (n - 1) / 2.0
    g0 = np.round(first)
    off = np.abs(first - g0) * RAW_CHANNEL_HZ
    if (off > tolerance_hz).any():
        j = int(np.argmax(off))
        raise SubbandRefusal(f"line-channel flag: channel {j} at {f[j]} Hz is {off[j]:.0f} Hz off the raw channel grid"
                             f" (tolerance {tolerance_hz} Hz)", step=STEP)
    g0, n = g0.astype(int), n.astype(int)
    bad = ((g0 % RAW_CHANNELS_PER_SUBBAND) % n != 0) | (g0 // RAW_CHANNELS_PER_SUBBAND != (g0 + n - 1) // RAW_CHANNELS_PER_SUBBAND)
    if bad.any():
        j = int(np.flatnonzero(bad)[0])
        raise SubbandRefusal(f"line-channel flag: channel {j} at {f[j]} Hz averages raw channels {g0[j]}..{g0[j] + n[j] - 1},"
                             f" not a block of {n[j]} counted from its subband's first raw channel", step=STEP)
    return g0, n


def channel_mask(chan_freq, chan_width, raw_channels):
    """Boolean mask over the set's channels: True where the channel holds at least one of raw_channels.  Returns
    (mask, {channel index: [raw channels it holds]})."""
    g0, n = raw_extent(chan_freq, chan_width)
    listed = np.asarray(sorted(raw_channels), dtype=int)
    mask = np.zeros(g0.size, dtype=bool)
    held = {}
    for j in range(g0.size):
        inside = listed[(listed >= g0[j]) & (listed < g0[j] + n[j])]
        if inside.size:
            mask[j] = True
            held[j] = [int(x) for x in inside]
    return mask, held


def flag_line_channels(table, ms, raw_channels, chunk_rows=FLAG_CHUNK_ROWS):
    """Flags, in ms's FLAG column, every channel that holds a listed raw channel (all rows and correlations), in chunks of
    chunk_rows rows; FLAG is written only where a chunk gains flags.  table is casacore's table (passed in, so the module
    imports no casacore).  Returns the record: resolution (Hz), number of channels, flagged channel indices, the raw channels
    each holds, visibilities newly flagged.  REFUSES (SubbandRefusal) a set with other than one spectral window or a channel
    axis off the raw grid."""
    with table(os.path.join(ms, "SPECTRAL_WINDOW"), ack=False) as spw:
        if spw.nrows() != 1:
            raise SubbandRefusal(f"line-channel flag: {os.path.basename(ms)} has {spw.nrows()} spectral windows, not 1",
                                 step=STEP)
        chan_freq = np.asarray(spw.getcol("CHAN_FREQ"))[0]
        chan_width = np.asarray(spw.getcol("CHAN_WIDTH"))[0]
    mask, held = channel_mask(chan_freq, chan_width, raw_channels)
    new = 0
    if mask.any():
        with table(ms, ack=False, readonly=False) as t:
            nrow = t.nrows()
            for r0 in range(0, nrow, chunk_rows):
                k = min(chunk_rows, nrow - r0)
                flags = np.asarray(t.getcol("FLAG", startrow=r0, nrow=k))
                gain = int((~flags[:, mask, :]).sum())
                if gain:
                    flags[:, mask, :] = True
                    t.putcol("FLAG", flags, startrow=r0, nrow=k)
                    new += gain
    return {"resolution_hz": float(np.abs(chan_width).max()), "n_channels": int(mask.size),
            "flagged_channels": [int(j) for j in np.flatnonzero(mask)],
            "raw_channels_held": {str(j): v for j, v in held.items()}, "newly_flagged": int(new)}


def list_record(path, digest):
    """The list's part of the staging record."""
    return {"list_file": os.path.basename(path), "list_sha256": digest}
